"""Configuração central do modelo `llama-khaos-0.1-br`.

Os nomes dos campos seguem o padrão Hugging Face (`LlamaConfig`) para que a
exportação para `LlamaForCausalLM` e GGUF (`llama.cpp`) na Etapa 8 seja 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LlamaConfig:
    """Hiperparâmetros arquiteturais de um modelo compatível com Llama."""

    # Vocabulário e janela de contexto
    vocab_size: int = 16_384
    max_position_embeddings: int = 1_024

    # Dimensões internas dos blocos Transformer
    hidden_size: int = 768
    intermediate_size: int = 2_048
    num_hidden_layers: int = 14

    # Atenção com GQA (12 cabeças Q compartilhando 4 cabeças K/V -> 3:1)
    num_attention_heads: int = 12
    num_key_value_heads: int = 4

    # Estabilidade numérica e RoPE
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0

    # Compartilha a matriz de pesos entre `embed_tokens` e `lm_head`
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) precisa ser divisível por "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) precisa ser múltiplo de "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) precisa ser par para aplicar rotações RoPE em pares."
            )

    @property
    def head_dim(self) -> int:
        """Dimensão de cada cabeça de atenção (768 / 12 = 64)."""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        """Quantas cabeças Q compartilham cada cabeça K/V (12 / 4 = 3)."""
        return self.num_attention_heads // self.num_key_value_heads

    def expected_num_parameters(self) -> int:
        """Calcula a contagem exata teórica de parâmetros treináveis."""
        d = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim

        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * d

        attn_per_layer = 2 * (d * q_dim) + 2 * (d * kv_dim)
        mlp_per_layer = 3 * (d * self.intermediate_size)
        norm_per_layer = 2 * d
        layers_params = self.num_hidden_layers * (attn_per_layer + mlp_per_layer + norm_per_layer)

        final_norm_params = d
        return embed_params + layers_params + final_norm_params + lm_head_params

    def to_hf_config_dict(self) -> dict:
        """Gera dicionário no formato `config.json` do Hugging Face (`LlamaForCausalLM`)."""
        return {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "tie_word_embeddings": self.tie_word_embeddings,
        }
