"""RoPE (Rotary Positional Embeddings) compatível com Hugging Face Llama / GGUF.

Aplica rotações 2D dependentes da posição apenas em `Q` e `K` (nunca em `V`).
Usamos exatamente a convenção `rotate_half` do `LlamaRotaryEmbedding` (Hugging Face),
garantindo paridade 1:1 na conversão para GGUF (`llama.cpp`) na Etapa 8.

Não possui parâmetros treináveis: pré-calcula apenas tabelas `cos` e `sin`.
"""

from __future__ import annotations

import torch


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pré-calcula tabelas `cos` e `sin` de shape `[max_seq_len, head_dim]` em `float32`."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) precisa ser par para RoPE.")

    # Frequências decrescentes: pares iniciais giram rápido, pares finais giram devagar.
    half_dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (half_dim_indices / head_dim))  # [head_dim // 2]

    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)  # [max_seq_len]
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]

    # Duplica para combinar com a convenção `rotate_half` do Hugging Face Llama.
    angles = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, head_dim]
    return angles.cos(), angles.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Troca e inverte o sinal da segunda metade: `(x1, x2) -> (-x2, x1)`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica RoPE em `q` e `k` de shape `[batch, num_heads, seq_len, head_dim]`.

    `cos` e `sin` têm shape `[max_seq_len, head_dim]` (ou `[seq_len, head_dim]`).
    """
    seq_len = q.shape[2]
    # Broadcast para `[1, 1, seq_len, head_dim]` no mesmo dtype/device de `q` e `k`.
    cos_slice = cos[:seq_len].to(dtype=q.dtype, device=q.device)[None, None, :, :]
    sin_slice = sin[:seq_len].to(dtype=q.dtype, device=q.device)[None, None, :, :]

    q_rot = (q * cos_slice) + (_rotate_half(q) * sin_slice)
    k_rot = (k * cos_slice) + (_rotate_half(k) * sin_slice)
    return q_rot, k_rot
