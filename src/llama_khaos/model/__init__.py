"""Arquitetura modular `llama-khaos-0.1-br` compatível com Llama / Hugging Face / GGUF."""

from llama_khaos.model.attention import LlamaAttention
from llama_khaos.model.block import LlamaBlock
from llama_khaos.model.config import LlamaConfig
from llama_khaos.model.mlp import LlamaMLP
from llama_khaos.model.model import LlamaBackbone, LlamaForCausalLM
from llama_khaos.model.rmsnorm import RMSNorm
from llama_khaos.model.rope import apply_rope, precompute_rope_cache

__all__ = [
    "LlamaAttention",
    "LlamaBackbone",
    "LlamaBlock",
    "LlamaConfig",
    "LlamaForCausalLM",
    "LlamaMLP",
    "RMSNorm",
    "apply_rope",
    "precompute_rope_cache",
]
