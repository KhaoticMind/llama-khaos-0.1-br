"""Testes unitários da Peça 3: `RoPE`."""

from __future__ import annotations

import torch

from llama_khaos.model.rope import apply_rope, precompute_rope_cache


def test_rope_preserves_shapes_and_bf16_dtype() -> None:
    cos, sin = precompute_rope_cache(max_seq_len=128, head_dim=64)
    q = torch.randn(2, 12, 32, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 4, 32, 64, dtype=torch.bfloat16)

    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert q_rot.dtype == torch.bfloat16
    assert k_rot.dtype == torch.bfloat16


def test_rope_is_pure_rotation_preserving_norm() -> None:
    cos, sin = precompute_rope_cache(max_seq_len=64, head_dim=64)
    q = torch.randn(1, 4, 16, 64)
    k = torch.randn(1, 4, 16, 64)

    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)


def test_rope_dot_product_depends_only_on_relative_distance() -> None:
    """Prova a mágica do RoPE: Q(pos=10)·K(pos=3) == Q(pos=57)·K(pos=50) (distância = 7)."""
    cos, sin = precompute_rope_cache(max_seq_len=64, head_dim=64)
    q_vec = torch.randn(64)
    k_vec = torch.randn(64)

    # Coloca o mesmo vetor q_vec e k_vec em todas as 64 posições
    q = q_vec.view(1, 1, 1, 64).expand(1, 1, 64, 64).clone()
    k = k_vec.view(1, 1, 1, 64).expand(1, 1, 64, 64).clone()

    q_rot, k_rot = apply_rope(q, k, cos, sin)

    score_a = (q_rot[0, 0, 10] * k_rot[0, 0, 3]).sum()
    score_b = (q_rot[0, 0, 57] * k_rot[0, 0, 50]).sum()
    assert torch.allclose(score_a, score_b, atol=1e-5)
