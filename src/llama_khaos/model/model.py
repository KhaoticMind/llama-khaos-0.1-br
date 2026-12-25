"""Montagem geral do `llama-khaos-0.1-br` compatível 1:1 com Hugging Face `LlamaForCausalLM`.

Este arquivo funciona como o "painel de montagem" legível (no espírito de uma API
de alto nível): conecta todas as peças já construídas e testadas:

    IDs [B, T]
      -> embed_tokens             (Peça 7: IDs -> vetores de 768 números)
      -> 14 × LlamaBlock          (Peça 6: RMSNorm + Atenção GQA/RoPE + MLP SwiGLU)
      -> RMSNorm final            (Peça 2)
      -> lm_head                  (Peça 7: 768 -> 16.384 logits, compartilhado com embed_tokens)

As chaves do `state_dict()` batem 1:1 com `transformers.LlamaForCausalLM` para
exportação limpa em GGUF (`llama.cpp`) na Etapa 8.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llama_khaos.model.block import LlamaBlock
from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.rmsnorm import RMSNorm
from llama_khaos.model.rope import precompute_rope_cache


class LlamaBackbone(nn.Module):
    """Corpo do modelo (`model.*` no Hugging Face): embedding + N blocos + RMSNorm final."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [LlamaBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Tabelas fixas de RoPE (persistent=False: vão para GPU, mas não poluem o state_dict)
        cos, sin = precompute_rope_cache(
            max_seq_len=config.max_position_embeddings,
            head_dim=config.head_dim,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Transforma `[batch, seq_len]` (IDs) -> `[batch, seq_len, hidden_size]`."""
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"seq_len ({seq_len}) excede max_position_embeddings "
                f"({self.config.max_position_embeddings})."
            )

        # 1. Consulta os vetores de embedding para cada ID inteiro
        x = self.embed_tokens(input_ids)

        # 2. Passa sequencialmente por cada um dos 14 Blocos Transformer
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)

        # 3. Normalização final antes da projeção de logits
        return self.norm(x)


class LlamaForCausalLM(nn.Module):
    """Modelo completo `llama-khaos-0.1-br` pronto para pré-treino, SFT e geração."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.model = LlamaBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Inicialização padrão Llama / GPT-2 (antes do weight tying)
        self.apply(self._init_weights)
        self._scale_residual_projections()

        # Weight tying: `lm_head` e `embed_tokens` compartilham exatamente a mesma matriz na memória
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Inicializa pesos lineares e embeddings com distribuição normal (std=0.02)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        """Reduz levemente a escala de `o_proj` e `down_proj` (1 / √(2·N)) para estabilidade."""
        residual_std = 0.02 / math.sqrt(2.0 * self.config.num_hidden_layers)
        for layer in self.model.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Executa forward completo e calcula cross-entropy loss se `targets` for fornecido.

        `targets` pode usar `-100` para posições ignoradas (ex.: `<pad>` e prompt no SFT).
        """
        hidden = self.model(input_ids)  # [batch, seq_len, 768]
        logits = self.lm_head(hidden)  # [batch, seq_len, 16.384]

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def count_parameters(self, unique_only: bool = True) -> int:
        """Conta parâmetros treináveis (evitando contagem dupla com weight tying)."""
        if not unique_only:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Gera novos tokens de forma autoregressiva (1 token por passo)."""
        self.eval()
        generated = input_ids
        max_ctx = self.config.max_position_embeddings

        for _ in range(max_new_tokens):
            ctx = generated[:, -max_ctx:]
            logits, _ = self(ctx)
            next_logits = logits[:, -1, :]  # Olha apenas a última posição

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    top_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    cutoff = top_vals[:, [-1]]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return generated
