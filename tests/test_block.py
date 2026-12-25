"""Testes unitários da Peça 6: `LlamaBlock` (Bloco Transformer completo)."""

from __future__ import annotations

import torch

from llama_khaos.model.block import LlamaBlock
from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.rope import precompute_rope_cache


def test_block_shape_and_exact_param_count() -> None:
    cfg = LlamaConfig()
    block = LlamaBlock(cfg)
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x = torch.randn(2, 16, cfg.hidden_size)
    y = block(x, cos, sin)

    assert y.shape == x.shape
    # 768 + 1.572.864 + 768 + 4.718.592 = 6.292.992 parâmetros exatos por bloco
    assert sum(p.numel() for p in block.parameters()) == 6_292_992


def test_block_is_strictly_causal() -> None:
    """Alterar tokens futuros (8..15) nunca pode alterar a saída de tokens passados (0..7)."""
    torch.manual_seed(123)
    cfg = LlamaConfig()
    block = LlamaBlock(cfg).eval()
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x1 = torch.randn(1, 16, cfg.hidden_size)
    x2 = x1.clone()
    x2[:, 8:, :] = torch.randn_like(x2[:, 8:, :])

    with torch.no_grad():
        y1 = block(x1, cos, sin)
        y2 = block(x2, cos, sin)

    assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5)
    assert not torch.allclose(y1[:, 8:, :], y2[:, 8:, :], atol=1e-5)


def test_residual_highway_passes_input_through_when_sublayers_are_zero() -> None:
    """Prova a autoestrada residual: se Atenção e MLP devolverem 0, o bloco devolve `x` intacto."""
    cfg = LlamaConfig()
    block = LlamaBlock(cfg).eval()
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    with torch.no_grad():
        block.self_attn.o_proj.weight.zero_()
        block.mlp.down_proj.weight.zero_()
        x = torch.randn(2, 10, cfg.hidden_size)
        y = block(x, cos, sin)

    assert torch.allclose(y, x, atol=1e-6)


def test_block_preserves_bf16_without_nans() -> None:
    cfg = LlamaConfig()
    block = LlamaBlock(cfg).to(torch.bfloat16)
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x = torch.randn(2, 8, cfg.hidden_size, dtype=torch.bfloat16)
    y = block(x, cos, sin)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
