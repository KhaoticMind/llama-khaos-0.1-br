"""Loop principal de pré-treinamento do `llama-khaos-0.1-br` (Etapa 5)."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llama_khaos.model import LlamaConfig, LlamaForCausalLM
from llama_khaos.train.config import PretrainConfig
from llama_khaos.train.dataset import MemmapBatchSampler
from llama_khaos.train.optim import build_adamw_optimizer, get_cosine_lr


@torch.no_grad()
def evaluate_loss(
    model: LlamaForCausalLM,
    val_sampler: MemmapBatchSampler,
    batch_size: int,
    num_batches: int,
    device: str,
    autocast_ctx,
    eval_seed: int = 12345,
) -> float:
    """Calcula a cross-entropy loss média em uma amostra FIXA do conjunto de validação.

    Reiniciar `val_sampler` com `eval_seed` garante que toda avaliação meça
    exatamente os mesmos `num_batches` lotes — eliminando ruído na escolha do `best.pt`.
    """
    model.eval()
    val_sampler.reset(eval_seed)
    losses: list[float] = []
    for _ in range(num_batches):
        x, y = val_sampler.next_batch(batch_size, device=device)
        with autocast_ctx:
            _, loss = model(x, targets=y)
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample_preview(
    model: LlamaForCausalLM,
    tokenizer: Tokenizer | None,
    prompt: str,
    device: str,
    max_new_tokens: int = 40,
) -> str | None:
    """Gera uma amostra curta em pt-BR para acompanhar a evolução qualitativa do modelo."""
    if tokenizer is None:
        return None
    ids = tokenizer.encode(prompt).ids
    if not ids:
        return None
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
    model.train()
    return tokenizer.decode(out[0].tolist())


def save_checkpoint(
    path: Path,
    model: LlamaForCausalLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    model_cfg: LlamaConfig,
    train_cfg: PretrainConfig,
    train_sampler: MemmapBatchSampler,
) -> None:
    """Salva checkpoint atômico (modelo + otimizador + estados RNG + passo)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.part")
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg.to_hf_config_dict(),
        "train_config": train_cfg.to_dict(),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_rng_state": train_sampler.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if train_cfg.device.startswith("cuda") and torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    torch.save(payload, tmp)
    tmp.replace(path)


def pretrain(
    model_cfg: LlamaConfig,
    train_cfg: PretrainConfig,
    resume_from: Path | None = None,
    stop_at_step: int | None = None,
) -> dict:
    """Executa o loop completo de pré-treinamento com bf16, grad_accum e checkpoints."""
    torch.manual_seed(train_cfg.seed)
    if train_cfg.device.startswith("cuda"):
        torch.cuda.manual_seed(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_sampler = MemmapBatchSampler(train_cfg.train_bin, train_cfg.seq_len, seed=train_cfg.seed)
    val_sampler = MemmapBatchSampler(train_cfg.val_bin, train_cfg.seq_len, seed=train_cfg.seed + 1)

    tokenizer = (
        Tokenizer.from_file(str(train_cfg.tokenizer_path))
        if train_cfg.tokenizer_path.exists()
        else None
    )

    model = LlamaForCausalLM(model_cfg).to(train_cfg.device)
    use_fused = train_cfg.device.startswith("cuda")
    optimizer = build_adamw_optimizer(
        model,
        lr=train_cfg.max_lr,
        weight_decay=train_cfg.weight_decay,
        betas=(train_cfg.beta1, train_cfg.beta2),
        use_fused=use_fused,
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume_from is not None:
        if not resume_from.exists():
            raise FileNotFoundError(
                f"Checkpoint para retomada (--resume) não encontrado: {resume_from}"
            )
        ckpt = torch.load(resume_from, map_location=train_cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if "train_rng_state" in ckpt:
            train_sampler.set_state(ckpt["train_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if (
            "cuda_rng_state" in ckpt
            and train_cfg.device.startswith("cuda")
            and torch.cuda.is_available()
        ):
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        print(
            f"[resume] Retomando de {resume_from} no passo {start_step} "
            f"(best_val={best_val_loss:.4f})"
        )

    if train_cfg.compile_model:
        model = torch.compile(model)

    use_autocast = train_cfg.use_bf16 and train_cfg.device.startswith("cuda")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    train_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = train_cfg.output_dir / "metrics.jsonl"

    print(
        f"=== Pré-treinamento llama-khaos-0.1-br ===\n"
        f"  Parâmetros:      {model.count_parameters():,}\n"
        f"  Dispositivo:     {train_cfg.device} (bf16={use_autocast})\n"
        f"  Tokens/step:     {train_cfg.tokens_per_step:,} "
        f"(micro={train_cfg.micro_batch_size} × accum={train_cfg.grad_accum_steps} "
        f"× seq={train_cfg.seq_len})\n"
        f"  Passos:          {start_step} -> {train_cfg.max_steps} "
        f"(~{train_cfg.total_planned_tokens / 1e6:,.1f}M tokens planejados)\n"
        f"  Train / Val bin: {train_sampler.num_tokens / 1e9:.3f}B / "
        f"{val_sampler.num_tokens / 1e9:.3f}B tokens"
    )

    model.train()
    last_train_loss = float("nan")
    t_window = time.perf_counter()
    tokens_window = 0

    end_step = (
        train_cfg.max_steps if stop_at_step is None else min(stop_at_step, train_cfg.max_steps)
    )

    for step in range(start_step, end_step):
        # 1. Atualiza a taxa de aprendizado (warmup linear -> cosine decay)
        lr = get_cosine_lr(
            step=step,
            max_lr=train_cfg.max_lr,
            min_lr=train_cfg.min_lr,
            warmup_steps=train_cfg.warmup_steps,
            max_steps=train_cfg.max_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        # 2. Gradient Accumulation: soma gradientes de vários micro-lotes antes de atualizar pesos
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(train_cfg.grad_accum_steps):
            x, y = train_sampler.next_batch(train_cfg.micro_batch_size, device=train_cfg.device)
            with autocast_ctx:
                _, loss = model(x, targets=y)
                assert loss is not None
                scaled_loss = loss / train_cfg.grad_accum_steps
            scaled_loss.backward()
            accum_loss += loss.item() / train_cfg.grad_accum_steps

        # 3. Gradient Clipping (impede explosão de gradientes) + passo do AdamW
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
        optimizer.step()

        last_train_loss = accum_loss
        tokens_window += train_cfg.tokens_per_step
        next_step = step + 1

        # 4. Log periódico (loss, perplexidade, lr, grad_norm, tok/s, VRAM)
        is_log_step = (
            next_step % train_cfg.log_interval == 0
            or next_step == 1
            or next_step == train_cfg.max_steps
        )
        if is_log_step:
            dt = max(time.perf_counter() - t_window, 1e-6)
            tok_per_sec = tokens_window / dt
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if train_cfg.device.startswith("cuda")
                else 0.0
            )
            ppl = math.exp(min(accum_loss, 20.0))
            print(
                f"step {next_step:6d}/{train_cfg.max_steps} | "
                f"loss {accum_loss:.4f} (ppl {ppl:7.1f}) | "
                f"lr {lr:.2e} | grad {grad_norm:.2f} | "
                f"{tok_per_sec:8,.0f} tok/s | vram {vram_gb:.2f} GiB"
            )
            with log_file.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step": next_step,
                            "train_loss": round(accum_loss, 5),
                            "train_ppl": round(ppl, 2),
                            "lr": lr,
                            "grad_norm": round(grad_norm, 4),
                            "tok_per_sec": round(tok_per_sec, 1),
                            "vram_gib": round(vram_gb, 3),
                        }
                    )
                    + "\n"
                )
            t_window = time.perf_counter()
            tokens_window = 0

        # 5. Avaliação periódica no val.bin (held-out) + amostra gerada em pt-BR
        is_eval_step = (
            next_step % train_cfg.eval_interval == 0 or next_step == train_cfg.max_steps
        )
        if is_eval_step:
            val_loss = evaluate_loss(
                model=model,
                val_sampler=val_sampler,
                batch_size=train_cfg.micro_batch_size,
                num_batches=train_cfg.eval_batches,
                device=train_cfg.device,
                autocast_ctx=autocast_ctx,
                eval_seed=train_cfg.seed + 1,
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            print(f"  [val] step {next_step:6d} | val_loss {val_loss:.4f} (ppl {val_ppl:.1f})")

            preview = sample_preview(model, tokenizer, train_cfg.sample_prompt, train_cfg.device)
            if preview is not None:
                clean_preview = preview.replace("\n", "\\n")
                print(f"  [sample] {clean_preview}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    train_cfg.output_dir / "best.pt",
                    model,
                    optimizer,
                    next_step,
                    best_val_loss,
                    model_cfg,
                    train_cfg,
                    train_sampler,
                )

        # 6. Checkpoint periódico (para retomar caso falte energia ou pause o treino)
        if next_step % train_cfg.save_interval == 0 or next_step == end_step:
            save_checkpoint(
                train_cfg.output_dir / "latest.pt",
                model,
                optimizer,
                next_step,
                best_val_loss,
                model_cfg,
                train_cfg,
                train_sampler,
            )

    return {
        "final_step": end_step,
        "final_train_loss": last_train_loss,
        "best_val_loss": best_val_loss,
        "output_dir": str(train_cfg.output_dir),
    }
