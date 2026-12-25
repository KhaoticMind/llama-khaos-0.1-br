"""Bloco Transformer completo compatível 1:1 com `LlamaDecoderLayer` do Hugging Face.

Conecta todas as engrenagens já construídas em 2 linhas legíveis (padrão Pre-Norm):
    1. x = x + self_attn(input_layernorm(x), cos, sin)
    2. x = x + mlp(post_attention_layernorm(x))

Nomes exatos dos submódulos no Hugging Face:
    `input_layernorm`, `self_attn`, `post_attention_layernorm`, `mlp`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from llama_khaos.model.attention import LlamaAttention
from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.mlp import LlamaMLP
from llama_khaos.model.rmsnorm import RMSNorm


class LlamaBlock(nn.Module):
    """Um bloco Transformer completo (Atenção Causal GQA + MLP SwiGLU + residuais)."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = LlamaAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Processa `[batch, seq_len, 768] -> [batch, seq_len, 768]`."""
        # 1. Comunicação entre tokens (Atenção) somada ao atalho residual (`x + ...`)
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)

        # 2. Processamento individual de cada token (MLP) somado ao atalho residual (`x + ...`)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x
