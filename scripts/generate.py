"""Script de geração/complementação de texto (Etapa 6) a partir de um checkpoint `.pt`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llama_khaos.model import LlamaConfig, LlamaForCausalLM

DEFAULT_PROMPTS = [
    "A inteligência artificial no Brasil",
    "Bom dia! Hoje o tempo está",
    "O cachorro perseguiu o gato porque",
]


def load_model_from_checkpoint(checkpoint_path: Path, device: str) -> tuple[LlamaForCausalLM, int]:
    """Reconstrói `LlamaConfig` + `LlamaForCausalLM` a partir de um checkpoint salvo."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hf_cfg = ckpt["model_config"]
    model_cfg = LlamaConfig(
        vocab_size=hf_cfg["vocab_size"],
        max_position_embeddings=hf_cfg["max_position_embeddings"],
        hidden_size=hf_cfg["hidden_size"],
        intermediate_size=hf_cfg["intermediate_size"],
        num_hidden_layers=hf_cfg["num_hidden_layers"],
        num_attention_heads=hf_cfg["num_attention_heads"],
        num_key_value_heads=hf_cfg["num_key_value_heads"],
        rms_norm_eps=hf_cfg["rms_norm_eps"],
        rope_theta=hf_cfg["rope_theta"],
        tie_word_embeddings=hf_cfg["tie_word_embeddings"],
    )
    model = LlamaForCausalLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, int(ckpt.get("step", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera texto em pt-BR usando um checkpoint salvo.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/pretrain/latest.pt"),
        help="Caminho para o checkpoint `.pt`.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("outputs/tokenizers/gigaverbo_00/tokenizer.json"),
        help="Caminho para o `tokenizer.json`.",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=DEFAULT_PROMPTS,
        help="Um ou mais prompts iniciais para o modelo continuar.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=40, help="Máximo de tokens gerados.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Controla aleatoriedade (0.0 = guloso/determinístico; 0.7..1.0 = criativo).",
    )
    parser.add_argument(
        "--top-k", type=int, default=40, help="Restringe sorteio aos K mais fortes."
    )
    parser.add_argument("--device", type=str, default="cpu", help="Dispositivo ('cpu' ou 'cuda').")
    parser.add_argument("--seed", type=int, default=42, help="Seed para geração reprodutível.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos_id = tokenizer.token_to_id("<|end_of_text|>")

    model, step = load_model_from_checkpoint(args.checkpoint, args.device)
    print(
        f"Checkpoint: {args.checkpoint} (step={step}, params={model.count_parameters():,}, "
        f"device={args.device})"
    )
    print(f"Config de geração: max_new_tokens={args.max_new_tokens}, "
          f"temperature={args.temperature}, top_k={args.top_k}\n")

    for i, prompt in enumerate(args.prompts, start=1):
        ids = tokenizer.encode(prompt).ids
        input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
        out_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=eos_id,
        )
        full_text = tokenizer.decode(out_ids[0].tolist())
        completion = full_text[len(prompt) :]
        print(f"--- Prompt {i} ---")
        print(f"  Entrada:     {prompt!r}")
        print(f"  Continuação: {completion!r}\n")


if __name__ == "__main__":
    main()
