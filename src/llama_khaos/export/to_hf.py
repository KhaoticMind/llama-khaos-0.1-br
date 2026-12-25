"""Exportação do checkpoint PyTorch do `llama-khaos-0.1-br` para o formato Hugging Face.

Gera um diretório 100% compatível com `transformers.LlamaForCausalLM` e com o
conversor `convert_hf_to_gguf.py` do `llama.cpp`:
- `config.json`
- `model.safetensors`
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import LlamaConfig as HFLlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM
from transformers import PreTrainedTokenizerFast

from llama_khaos.sft.format import CHAT_TEMPLATE_JINJA


def export_checkpoint_to_hf(
    checkpoint_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    dtype: str = "bf16",
) -> Path:
    """Converte um checkpoint `.pt` nosso para um diretório Hugging Face pronto para GGUF."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizador não encontrado: {tokenizer_path}")

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"dtype inválido: {dtype}. Use 'bf16', 'fp16' ou 'fp32'.")
    torch_dtype = dtype_map[dtype]

    # 1. Empacota o nosso `tokenizer.json` no formato completo do Hugging Face
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path),
        bos_token="<|begin_of_text|>",
        eos_token="<|end_of_text|>",
        pad_token="<|pad|>",
        additional_special_tokens=["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
        chat_template=CHAT_TEMPLATE_JINJA,
    )

    # 2. Carrega nosso checkpoint em CPU e monta o HFLlamaConfig com IDs especiais exatos
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hf_cfg_dict = dict(ckpt["model_config"])
    hf_cfg_dict["bos_token_id"] = hf_tokenizer.bos_token_id
    hf_cfg_dict["eos_token_id"] = hf_tokenizer.eos_token_id
    hf_cfg_dict["pad_token_id"] = hf_tokenizer.pad_token_id
    hf_cfg_dict["dtype"] = str(torch_dtype).replace("torch.", "")

    hf_config = HFLlamaConfig(**hf_cfg_dict)
    hf_model = HFLlamaForCausalLM(hf_config)

    # 3. Carrega nosso state_dict 1:1 (strict=True!) e converte para o dtype desejado
    hf_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    hf_model = hf_model.to(dtype=torch_dtype)

    # 4. Salva tudo em formato padrão `safetensors` + `config.json` + arquivos do tokenizador
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(output_dir, safe_serialization=True)
    hf_tokenizer.save_pretrained(output_dir)
    return output_dir
