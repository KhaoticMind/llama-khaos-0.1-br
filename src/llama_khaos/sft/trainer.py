"""Loop de SFT (Supervised Fine-Tuning) a partir de um checkpoint do Modelo Base."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from llama_khaos.model import LlamaConfig, LlamaForCausalLM
from llama_khaos.sft.dataset import (
    SFTExample,
    build_length_grouped_order,
    collate_sft_batch,
    load_sft_examples,
    split_train_val,
)
from llama_khaos.sft.format import format_prompt_for_inference
from llama_khaos.train.optim import build_adamw_optimizer, get_cosine_lr


@dataclass
class SFTConfig:
    """Hiperparâmetros explícitos do ajuste fino (SFT)."""

    base_checkpoint: Path
    sft_parquets: list[Path]
    tokenizer_path: Path = Path("outputs/tokenizers/gigaverbo_00/tokenizer.json")
    output_dir: Path = Path("checkpoints/sft")

    max_seq_len: int = 1_024
    min_instruct_score: int = 4
    max_examples: int | None = None
    max_per_file: list[int] | None = None
    val_ratio: float = 0.02

    # SFT usa LR bem menor que o pré-treino (5e-5 vs. 6e-4) para refinar sem "apagar" o base
    epochs: int = 2
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    max_lr: float = 5e-5
    min_lr: float = 5e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05

    log_interval: int = 10
    eval_interval: int = 100
    eval_max_batches: int = 25
    sample_question: str = "Explique em poucas palavras o que é a fotossíntese."

    seed: int = 42
    device: str = "cuda"
    use_bf16: bool = True

    def to_dict(self) -> dict:
        data = asdict(self)
        data["base_checkpoint"] = str(self.base_checkpoint)
        data["sft_parquets"] = [str(p) for p in self.sft_parquets]
        data["tokenizer_path"] = str(self.tokenizer_path)
        data["output_dir"] = str(self.output_dir)
        return data


@torch.no_grad()
def evaluate_sft_loss(
    model: LlamaForCausalLM,
    val_examples: list[SFTExample],
    batch_size: int,
    max_batches: int,
    pad_id: int,
    device: str,
    autocast_ctx,
) -> float:
    """Mede a loss SFT (apenas nas respostas!) sobre a mesma fatia fixa de validação."""
    model.eval()
    losses: list[float] = []
    for i in range(0, len(val_examples), batch_size):
        if len(losses) >= max_batches:
            break
        batch = val_examples[i : i + batch_size]
        x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
        with autocast_ctx:
            _, loss = model(x, targets=y)
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def _load_base_model(checkpoint_path: Path, device: str) -> tuple[LlamaForCausalLM, LlamaConfig]:
    """Carrega apenas os pesos do Modelo Base (otimizador começa zerado para o SFT)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hf_cfg = ckpt["model_config"]
    model_cfg = LlamaConfig(
        vocab_size=hf_cfg["vocab_size"],
        max_position_embeddings=hf_cfg["max_position_embeddings"],
        hidden_size=hf_cfg["hidden_size"],
        intermediate_size=hf_cfg["intermediate_size"],
        num_hidden_layers=hf_cfg["num_hidden_layers"],
        num_attention_heads=hf_cfg["num_attention_heads"],
        num_key_value_heads=hf_cfg["num_key_value_heads"],
        rms_norm_eps=hf_cfg["rms_norm_eps"],
        rope_theta=hf_cfg["rope_theta"],
        tie_word_embeddings=hf_cfg["tie_word_embeddings"],
    )
    model = LlamaForCausalLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, model_cfg


def _save_sft_checkpoint(
    path: Path,
    model: LlamaForCausalLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    best_val_loss: float,
    model_cfg: LlamaConfig,
    sft_cfg: SFTConfig,
    rng: np.random.Generator,
) -> None:
    """Salva checkpoint SFT atômico (compatível com generate.py, export_gguf.py e --resume)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.part")
    payload = {
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg.to_hf_config_dict(),
        "sft_config": sft_cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
    }
    if sft_cfg.device.startswith("cuda") and torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    torch.save(payload, tmp)
    tmp.replace(path)


def run_sft(sft_cfg: SFTConfig, resume_from: Path | None = None) -> dict:
    """Executa o ajuste fino supervisionado (SFT) a partir do checkpoint base (ou --resume)."""
    torch.manual_seed(sft_cfg.seed)
    if sft_cfg.device.startswith("cuda"):
        torch.cuda.manual_seed(sft_cfg.seed)

    tokenizer = Tokenizer.from_file(str(sft_cfg.tokenizer_path))
    pad_id = tokenizer.token_to_id("<|pad|>")
    end_id = tokenizer.token_to_id("<|end|>")
    if pad_id is None or end_id is None:
        raise ValueError("Tokenizador precisa conter `<|pad|>` e `<|end|>`.")

    examples = load_sft_examples(
        parquet_paths=sft_cfg.sft_parquets,
        tokenizer=tokenizer,
        max_seq_len=sft_cfg.max_seq_len,
        min_instruct_score=sft_cfg.min_instruct_score,
        max_examples=sft_cfg.max_examples,
        max_per_file=sft_cfg.max_per_file,
    )
    train_examples, val_examples = split_train_val(
        examples, val_ratio=sft_cfg.val_ratio, seed=sft_cfg.seed
    )

    model, model_cfg = _load_base_model(sft_cfg.base_checkpoint, sft_cfg.device)
    optimizer = build_adamw_optimizer(
        model,
        lr=sft_cfg.max_lr,
        weight_decay=sft_cfg.weight_decay,
        betas=(0.9, 0.95),
        use_fused=sft_cfg.device.startswith("cuda"),
    )

    rng = np.random.default_rng(sft_cfg.seed)
    global_step = 0
    best_val_loss = float("inf")
    if resume_from is not None:
        if not resume_from.exists():
            raise FileNotFoundError(
                f"Checkpoint SFT para retomada (--resume) não encontrado: {resume_from}"
            )
        ckpt = torch.load(resume_from, map_location=sft_cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if (
            "cuda_rng_state" in ckpt
            and sft_cfg.device.startswith("cuda")
            and torch.cuda.is_available()
        ):
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        print(f"Retomando SFT de {resume_from} (step={global_step}, best_val={best_val_loss:.4f})")

    use_autocast = sft_cfg.use_bf16 and sft_cfg.device.startswith("cuda")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    effective_batch = sft_cfg.micro_batch_size * sft_cfg.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_examples) / effective_batch))
    total_steps = steps_per_epoch * sft_cfg.epochs
    warmup_steps = max(1, int(total_steps * sft_cfg.warmup_ratio))

    sft_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = sft_cfg.output_dir / "sft_metrics.jsonl"

    print(
        f"=== SFT llama-khaos-0.1-br ===\n"
        f"  Base checkpoint: {sft_cfg.base_checkpoint}\n"
        f"  Exemplos SFT:    {len(train_examples):,} treino | {len(val_examples):,} val\n"
        f"  Épocas / Steps:  {sft_cfg.epochs} épocas ({total_steps:,} steps, "
        f"lote efetivo={effective_batch})\n"
        f"  Dispositivo:     {sft_cfg.device} (bf16={use_autocast})"
    )

    last_train_loss = float("nan")
    model.train()

    start_epoch = (global_step // steps_per_epoch) + 1
    skip_steps_in_first_epoch = global_step % steps_per_epoch

    for epoch in range(start_epoch, sft_cfg.epochs + 1):
        order = build_length_grouped_order(
            train_examples, batch_size=sft_cfg.micro_batch_size, rng=rng
        )
        cursor = 0
        if epoch == start_epoch and skip_steps_in_first_epoch > 0:
            cursor = min(len(order), skip_steps_in_first_epoch * effective_batch)
        t0 = time.perf_counter()

        while cursor < len(order):
            lr = get_cosine_lr(
                step=global_step,
                max_lr=sft_cfg.max_lr,
                min_lr=sft_cfg.min_lr,
                warmup_steps=warmup_steps,
                max_steps=total_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            micro_batches: list[list[SFTExample]] = []

            for _ in range(sft_cfg.grad_accum_steps):
                if cursor >= len(order):
                    break
                idxs = order[cursor : cursor + sft_cfg.micro_batch_size]
                cursor += len(idxs)
                micro_batches.append([train_examples[i] for i in idxs])

            n_micro = len(micro_batches)
            for mb in micro_batches:
                x, y = collate_sft_batch(mb, pad_id=pad_id, device=sft_cfg.device)
                with autocast_ctx:
                    _, loss = model(x, targets=y)
                    assert loss is not None
                    scaled = loss / n_micro
                scaled.backward()
                accum_loss += loss.item() / n_micro

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), sft_cfg.grad_clip
            ).item()
            optimizer.step()

            global_step += 1
            last_train_loss = accum_loss

            is_log = (
                global_step % sft_cfg.log_interval == 0
                or global_step == 1
                or global_step == total_steps
            )
            if is_log:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"epoch {epoch}/{sft_cfg.epochs} | step {global_step:5d}/{total_steps} | "
                    f"sft_loss {accum_loss:.4f} | lr {lr:.2e} | grad {grad_norm:.2f} | {dt:.1f}s"
                )
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "step": global_step,
                                "sft_loss": round(accum_loss, 5),
                                "lr": lr,
                                "grad_norm": round(grad_norm, 4),
                            }
                        )
                        + "\n"
                    )

            is_eval = global_step % sft_cfg.eval_interval == 0 or global_step == total_steps
            if is_eval:
                val_loss = evaluate_sft_loss(
                    model=model,
                    val_examples=val_examples,
                    batch_size=sft_cfg.micro_batch_size,
                    max_batches=sft_cfg.eval_max_batches,
                    pad_id=pad_id,
                    device=sft_cfg.device,
                    autocast_ctx=autocast_ctx,
                )
                print(f"  [val_sft] step {global_step:5d} | val_loss {val_loss:.4f}")

                prompt_txt = format_prompt_for_inference(sft_cfg.sample_question)
                p_ids = tokenizer.encode(prompt_txt).ids
                p_tensor = torch.tensor([p_ids], dtype=torch.long, device=sft_cfg.device)
                gen = model.generate(
                    p_tensor, max_new_tokens=50, temperature=0.7, top_k=40, eos_token_id=end_id
                )
                model.train()
                ans = tokenizer.decode(gen[0, len(p_ids) :].tolist()).replace("\n", "\\n")
                print(f"  [chat_sample] P: {sft_cfg.sample_question!r} -> R: {ans!r}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save_sft_checkpoint(
                        sft_cfg.output_dir / "best.pt",
                        model,
                        optimizer,
                        global_step,
                        epoch,
                        best_val_loss,
                        model_cfg,
                        sft_cfg,
                        rng,
                    )
                _save_sft_checkpoint(
                    sft_cfg.output_dir / "latest.pt",
                    model,
                    optimizer,
                    global_step,
                    epoch,
                    best_val_loss,
                    model_cfg,
                    sft_cfg,
                    rng,
                )

    _save_sft_checkpoint(
        sft_cfg.output_dir / "latest.pt",
        model,
        optimizer,
        global_step,
        sft_cfg.epochs,
        best_val_loss,
        model_cfg,
        sft_cfg,
        rng,
    )
    return {
        "final_step": global_step,
        "final_sft_loss": last_train_loss,
        "best_val_loss": best_val_loss,
        "output_dir": str(sft_cfg.output_dir),
    }
