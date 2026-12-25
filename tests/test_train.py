"""Testes unitários da Etapa 5 (100% CPU — sem usar VRAM da GPU)."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from llama_khaos.model import LlamaConfig, LlamaForCausalLM
from llama_khaos.train import (
    MemmapBatchSampler,
    PretrainConfig,
    build_adamw_optimizer,
    get_cosine_lr,
    pretrain,
)
from llama_khaos.train.trainer import evaluate_loss


def test_memmap_sampler_shifts_targets_by_one(tmp_path: Path) -> None:
    arr = np.arange(500, dtype=np.uint16)
    bin_file = tmp_path / "toy.bin"
    arr.tofile(bin_file)

    sampler = MemmapBatchSampler(bin_file, seq_len=16, seed=123)
    x, y = sampler.next_batch(batch_size=4, device="cpu")

    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    # Como os dados são [0, 1, 2, 3, ...], o gabarito y deve ser sempre x + 1
    assert (y == x + 1).all()


def test_cosine_lr_schedule_warmup_peak_and_floor() -> None:
    max_lr, min_lr = 6e-4, 6e-5
    warmup, total = 10, 100

    assert get_cosine_lr(0, max_lr, min_lr, warmup, total) == pytest.approx(max_lr / 10)
    assert get_cosine_lr(9, max_lr, min_lr, warmup, total) == pytest.approx(max_lr)
    assert get_cosine_lr(10, max_lr, min_lr, warmup, total) == pytest.approx(max_lr)
    assert get_cosine_lr(55, max_lr, min_lr, warmup, total) == pytest.approx((max_lr + min_lr) / 2)
    assert get_cosine_lr(100, max_lr, min_lr, warmup, total) == pytest.approx(min_lr)
    assert get_cosine_lr(150, max_lr, min_lr, warmup, total) == pytest.approx(min_lr)


def test_adamw_splits_decay_and_no_decay_params() -> None:
    cfg = LlamaConfig(
        vocab_size=64,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.1, use_fused=False)

    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    # Todos os parâmetros em decay têm ndim >= 2; todos em no_decay (RMSNorm) têm ndim == 1
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim == 1 for p in no_decay_group["params"])
    assert len(no_decay_group["params"]) == 2 * cfg.num_hidden_layers + 1  # 5 RMSNorms


def test_end_to_end_cpu_pretrain_drops_loss_and_resumes(tmp_path: Path) -> None:
    """Prova completa em CPU: loss cai em dados repetitivos e checkpoint retoma certinho."""
    # Sequência previsível repetida [0, 1, 2, ..., 15, 0, 1, 2, ...]
    pattern = np.tile(np.arange(16, dtype=np.uint16), 200)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    pattern.tofile(train_bin)
    pattern.tofile(val_bin)

    model_cfg = LlamaConfig(
        vocab_size=32,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    out_dir = tmp_path / "ckpt"
    train_cfg = PretrainConfig(
        train_bin=train_bin,
        val_bin=val_bin,
        tokenizer_path=tmp_path / "missing.json",
        output_dir=out_dir,
        seq_len=16,
        micro_batch_size=4,
        grad_accum_steps=2,
        max_lr=3e-3,
        min_lr=3e-4,
        warmup_steps=2,
        max_steps=12,
        log_interval=6,
        eval_interval=12,
        eval_batches=2,
        save_interval=12,
        device="cpu",
        use_bf16=False,
    )

    first = pretrain(model_cfg, train_cfg)
    assert first["final_train_loss"] < 2.8  # caiu bem abaixo de ln(32) ≈ 3.47!
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()

    # Retoma por mais 4 steps a partir do latest.pt
    train_cfg.max_steps = 16
    second = pretrain(model_cfg, train_cfg, resume_from=out_dir / "latest.pt")
    assert second["final_step"] == 16
    assert second["final_train_loss"] <= first["final_train_loss"] + 0.5


def test_resume_matches_continuous_run_exactly(tmp_path: Path) -> None:
    """Prova reprodutibilidade: 10 passos contínuos == 5 passos + resume de 5 passos."""
    rng = np.random.default_rng(7)
    data = rng.integers(0, 32, size=4000, dtype=np.uint16)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    data.tofile(train_bin)
    data.tofile(val_bin)

    model_cfg = LlamaConfig(
        vocab_size=32,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )

    def make_cfg(out_dir: Path, max_steps: int, save_interval: int) -> PretrainConfig:
        return PretrainConfig(
            train_bin=train_bin,
            val_bin=val_bin,
            tokenizer_path=tmp_path / "missing.json",
            output_dir=out_dir,
            seq_len=16,
            micro_batch_size=4,
            grad_accum_steps=1,
            max_lr=2e-3,
            min_lr=2e-4,
            warmup_steps=2,
            max_steps=max_steps,
            log_interval=100,
            eval_interval=100,
            eval_batches=2,
            save_interval=save_interval,
            seed=99,
            device="cpu",
            use_bf16=False,
        )

    # Execução contínua de 10 passos
    cont_dir = tmp_path / "cont"
    cont_res = pretrain(model_cfg, make_cfg(cont_dir, max_steps=10, save_interval=10))

    # Execução interrompida no passo 5 (mesmo max_steps=10 -> mesma curva cosine!) e retomada
    split_dir = tmp_path / "split"
    pretrain(model_cfg, make_cfg(split_dir, max_steps=10, save_interval=5), stop_at_step=5)
    split_res = pretrain(
        model_cfg,
        make_cfg(split_dir, max_steps=10, save_interval=10),
        resume_from=split_dir / "latest.pt",
    )

    assert split_res["final_train_loss"] == pytest.approx(cont_res["final_train_loss"], abs=1e-5)
    assert split_res["best_val_loss"] == pytest.approx(cont_res["best_val_loss"], abs=1e-5)

    w_cont = torch.load(cont_dir / "latest.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    w_split = torch.load(split_dir / "latest.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    for k in w_cont:
        assert torch.allclose(w_cont[k], w_split[k], atol=1e-5)


def test_evaluate_loss_is_deterministic_on_fixed_batches(tmp_path: Path) -> None:
    """Garante que `evaluate_loss` avalia sempre a mesma amostra fixa do `val.bin`."""
    data = np.random.default_rng(11).integers(0, 32, size=2000, dtype=np.uint16)
    val_bin = tmp_path / "val.bin"
    data.tofile(val_bin)

    cfg = LlamaConfig(
        vocab_size=32,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    sampler = MemmapBatchSampler(val_bin, seq_len=16, seed=7)

    val1 = evaluate_loss(model, sampler, batch_size=4, num_batches=5, device="cpu",
                         autocast_ctx=nullcontext(), eval_seed=777)
    val2 = evaluate_loss(model, sampler, batch_size=4, num_batches=5, device="cpu",
                         autocast_ctx=nullcontext(), eval_seed=777)
    assert val1 == val2


def test_resume_raises_when_checkpoint_missing(tmp_path: Path) -> None:
    """Passar --resume apontando para arquivo inexistente deve falhar em vez de zerar o treino."""
    data = np.arange(512, dtype=np.uint16) % 32
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    data.tofile(train_bin)
    data.tofile(val_bin)

    model_cfg = LlamaConfig(
        vocab_size=32,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    train_cfg = PretrainConfig(
        train_bin=train_bin,
        val_bin=val_bin,
        tokenizer_path=tmp_path / "missing.json",
        output_dir=tmp_path / "ckpt",
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=2,
        device="cpu",
        use_bf16=False,
    )
    with pytest.raises(FileNotFoundError):
        pretrain(model_cfg, train_cfg, resume_from=tmp_path / "nao_existe.pt")
