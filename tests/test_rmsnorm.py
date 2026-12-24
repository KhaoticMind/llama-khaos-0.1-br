"""Testes unitários da Peça 2: `RMSNorm`."""

from __future__ import annotations

import torch

from llama_khaos.model.rmsnorm import RMSNorm


def test_rmsnorm_preserves_shape_and_param_count() -> None:
    norm = RMSNorm(dim=768, eps=1e-5)
    x = torch.randn(2, 16, 768)
    y = norm(x)

    assert y.shape == x.shape
    assert sum(p.numel() for p in norm.parameters()) == 768


def test_rmsnorm_normalizes_rms_to_one() -> None:
    norm = RMSNorm(dim=768, eps=1e-6)
    x = torch.randn(3, 10, 768) * 50.0  # escala bem grande de propósito
    y = norm(x)

    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_rmsnorm_preserves_bf16_dtype_without_nans() -> None:
    norm = RMSNorm(dim=768, eps=1e-5).to(torch.bfloat16)
    x = torch.randn(2, 8, 768, dtype=torch.bfloat16) * 100.0
    y = norm(x)

    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
