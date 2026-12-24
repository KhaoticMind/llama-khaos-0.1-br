"""Testes unitários da Peça 4: `LlamaAttention` (GQA + RoPE + Causalidade)."""

from __future__ import annotations

import torch

from llama_khaos.model.attention import LlamaAttention, repeat_kv
from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.rope import precompute_rope_cache


def test_attention_shape_and_exact_param_count() -> None:
    cfg = LlamaConfig()
    attn = LlamaAttention(cfg)
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x = torch.randn(2, 16, cfg.hidden_size)
    y = attn(x, cos, sin)

    assert y.shape == x.shape
    # 2*(768*768) + 2*(768*256) = 1.572.864 parâmetros exatos por bloco
    assert sum(p.numel() for p in attn.parameters()) == 1_572_864


def test_repeat_kv_groups_heads_correctly() -> None:
    kv = torch.arange(4 * 2 * 3, dtype=torch.float32).view(1, 4, 2, 3)
    rep = repeat_kv(kv, num_groups=3)
    assert rep.shape == (1, 12, 2, 3)

    # Cabeças 0, 1, 2 devem ser iguais à cabeça KV 0; 3, 4, 5 iguais à KV 1; etc.
    for kv_idx in range(4):
        for offset in range(3):
            assert torch.equal(rep[:, kv_idx * 3 + offset], kv[:, kv_idx])


def test_attention_is_strictly_causal() -> None:
    """Prova que alterar tokens futuros NUNCA altera a saída de tokens passados."""
    torch.manual_seed(42)
    cfg = LlamaConfig()
    attn = LlamaAttention(cfg).eval()
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x1 = torch.randn(1, 16, cfg.hidden_size)
    x2 = x1.clone()
    # Muda completamente a segunda metade da sequência (posições 8..15)
    x2[:, 8:, :] = torch.randn_like(x2[:, 8:, :])

    with torch.no_grad():
        y1 = attn(x1, cos, sin)
        y2 = attn(x2, cos, sin)

    # Posições 0..7 precisam ser idênticas (nenhum vazamento do futuro!)
    assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5)
    # Posições 8..15 mudaram, como esperado
    assert not torch.allclose(y1[:, 8:, :], y2[:, 8:, :], atol=1e-5)


def test_attention_preserves_bf16_without_nans() -> None:
    cfg = LlamaConfig()
    attn = LlamaAttention(cfg).to(torch.bfloat16)
    cos, sin = precompute_rope_cache(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)

    x = torch.randn(2, 12, cfg.hidden_size, dtype=torch.bfloat16)
    y = attn(x, cos, sin)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
