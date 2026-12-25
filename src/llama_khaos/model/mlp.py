"""MLP com SwiGLU compatível 1:1 com `LlamaMLP` do Hugging Face.

Diferente da Atenção (que mistura informações ENTRE tokens), o MLP processa
cada token INDIVIDUALMENTE — expandindo seus 768 números para 2.048, aplicando
um filtro não linear ("portão inteligente" SwiGLU) e comprimindo de volta para 768.

Fórmula:
    SwiGLU(x) = down_proj( SiLU(gate_proj(x)) * up_proj(x) )

Nomes exatos do Hugging Face (todos com bias=False):
    `gate_proj`, `up_proj`, `down_proj`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llama_khaos.model.config import LlamaConfig


class LlamaMLP(nn.Module):
    """Bloco Feed-Forward com ativação SwiGLU no padrão Llama."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        d = config.hidden_size  # 768
        d_ff = config.intermediate_size  # 2.048

        # 3 matrizes sem bias -> 3 * (768 * 2.048) = 4.718.592 parâmetros por bloco.
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transforma cada token individualmente: `[B, T, 768] -> [B, T, 768]`."""
        # 1. `up_proj` gera 2.048 valores candidatos a partir dos 768 números do token.
        # 2. `gate_proj` + SiLU cria 2.048 "portões" suaves que decidem o quanto deixar passar.
        # 3. Multiplicamos posição por posição (`*`): valores bloqueados viram ~0.
        # 4. `down_proj` combina e comprime os 2.048 valores de volta para 768.
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
