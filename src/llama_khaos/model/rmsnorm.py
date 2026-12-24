"""RMSNorm (Root Mean Square Layer Normalization) compatível com Llama.

Normaliza cada vetor de token (`dim = hidden_size`) dividindo pela raiz da média
dos quadrados (RMS) e aplicando uma escala treinável `weight` (sem bias).

A conta interna é feita em `float32` para evitar perda de precisão durante o
treino em `bf16` — exatamente como no `LlamaRMSNorm` do Hugging Face.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Normalização RMS aplicada na última dimensão (`[batch, seq_len, dim]`)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # Começa tudo em 1.0 (identidade) e a rede aprende a escala ideal de cada dimensão.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)

        # Média dos quadrados ao longo dos 768 números de cada token: [batch, seq_len, 1]
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)

        # rsqrt(v) = 1 / sqrt(v); eps evita divisão por zero
        x_normed = x_fp32 * torch.rsqrt(mean_square + self.eps)

        return self.weight * x_normed.to(input_dtype)
