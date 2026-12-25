"""Testes unitários da Peça 5: `LlamaMLP` (SwiGLU)."""

from __future__ import annotations

import torch

from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.mlp import LlamaMLP


def test_mlp_shape_and_exact_param_count() -> None:
    cfg = LlamaConfig()
    mlp = LlamaMLP(cfg)

    x = torch.randn(2, 16, cfg.hidden_size)
    y = mlp(x)

    assert y.shape == x.shape
    # 3 * (768 * 2.048) = 4.718.592 parâmetros exatos por bloco
    assert sum(p.numel() for p in mlp.parameters()) == 4_718_592


def test_mlp_processes_each_token_independently() -> None:
    """Prova que o MLP NÃO mistura tokens entre si: mudar o token 5 não afeta os outros."""
    torch.manual_seed(7)
    cfg = LlamaConfig()
    mlp = LlamaMLP(cfg).eval()

    x1 = torch.randn(1, 10, cfg.hidden_size)
    x2 = x1.clone()
    x2[:, 5, :] = torch.randn(1, cfg.hidden_size)

    with torch.no_grad():
        y1 = mlp(x1)
        y2 = mlp(x2)

    # Todos os tokens exceto o 5 devem permanecer exatamente iguais
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-6)
    assert torch.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-6)
    # Apenas o token 5 mudou
    assert not torch.allclose(y1[:, 5, :], y2[:, 5, :], atol=1e-6)


def test_mlp_preserves_bf16_without_nans() -> None:
    cfg = LlamaConfig()
    mlp = LlamaMLP(cfg).to(torch.bfloat16)

    x = torch.randn(2, 8, cfg.hidden_size, dtype=torch.bfloat16)
    y = mlp(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
