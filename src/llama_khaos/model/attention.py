"""Atenção Causal com GQA (Grouped-Query Attention) + RoPE + SDPA.

Compatível 1:1 com `LlamaAttention` do Hugging Face:
- 4 projeções lineares sem bias: `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- GQA 3:1 no `llama-khaos-0.1-br`: 12 cabeças Q compartilhando 4 cabeças K/V.
- RoPE aplicado apenas em Q e K (nunca em V).
- Atenção causal via `F.scaled_dot_product_attention(..., is_causal=True)`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.rope import apply_rope


def repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Repete cada cabeça K/V `num_groups` vezes para alinhar com as cabeças Q.

    Entrada: `[batch, num_kv_heads, seq_len, head_dim]`
    Saída:   `[batch, num_kv_heads * num_groups, seq_len, head_dim]`
    """
    if num_groups == 1:
        return x
    batch, num_kv_heads, seq_len, head_dim = x.shape
    # Ex. com 4 cabeças KV e 3 grupos: [h0, h1, h2, h3] -> [h0,h0,h0, h1,h1,h1, h2,h2,h2, h3,h3,h3]
    x = x[:, :, None, :, :].expand(batch, num_kv_heads, num_groups, seq_len, head_dim)
    return x.reshape(batch, num_kv_heads * num_groups, seq_len, head_dim)


class LlamaAttention(nn.Module):
    """Bloco de Atenção Causal com GQA no padrão Llama."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_kv_groups

        q_out_dim = self.num_heads * self.head_dim  # 12 * 64 = 768
        kv_out_dim = self.num_kv_heads * self.head_dim  # 4 * 64 = 256

        # Nomes exatos do Hugging Face (`LlamaAttention`), todos com bias=False.
        self.q_proj = nn.Linear(config.hidden_size, q_out_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_out_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_out_dim, bias=False)
        self.o_proj = nn.Linear(q_out_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Executa Atenção Causal com GQA e RoPE.

        Entrada `x`: `[batch, seq_len, hidden_size]`
        Saída:       `[batch, seq_len, hidden_size]`
        """
        batch, seq_len, _ = x.shape

        # 1. Projeta cada token em Q (768), K (256) e V (256)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Quebra em cabeças e coloca a dimensão de cabeças antes de `seq_len`:
        #    [batch, seq_len, heads * 64] -> [batch, heads, seq_len, 64]
        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 3. Aplica RoPE (rotações posicionais) apenas em Q e K
        q, k = apply_rope(q, k, cos, sin)

        # 4. GQA: repete cada cabeça K e V 3× (4 -> 12) para casar com as 12 cabeças Q
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        # 5. Executa a busca (query) da Atenção usando uma função nativa do PyTorch (SDPA).
        #    Para cada token (seq_len) e cada cabeça (12), Q, K e V têm 64 números cada:
        #      a) compara cada Q com todos os K (produto escalar Q·Kᵀ ÷ √64);
        #      b) com `is_causal=True`, bloqueia o futuro (-∞ acima da diagonal);
        #      c) aplica `softmax` para transformar as notas em porcentagens (0%..100%);
        #      d) soma os V posição por posição (elemento a elemento) nessas porcentagens,
        #         devolvendo 1 vetor de 64 números para cada busca Q -> [B, 12, seq_len, 64].
        #    Usamos SDPA em vez de escrever na mão porque o PyTorch ativa FlashAttention na GPU:
        #    mesma matemática exata, muito mais rápido e sem guardar a matriz seq_len×seq_len.
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # 6. Junta as 12 cabeças de volta em 768 e mistura tudo com `o_proj`
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.o_proj(attn_out)
