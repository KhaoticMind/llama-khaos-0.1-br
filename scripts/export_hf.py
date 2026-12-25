"""CLI para exportar um checkpoint `.pt` do `llama-khaos-0.1-br` para Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from llama_khaos.export.to_hf import export_checkpoint_to_hf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporta checkpoint PyTorch para formato Hugging Face (pronto para GGUF)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Caminho para o checkpoint `.pt` (ex.: checkpoints/smoke_cpu_100/latest.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("outputs/tokenizers/gigaverbo_00/tokenizer.json"),
        help="Caminho para o `tokenizer.json` treinado na Etapa 2.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/hf/llama-khaos-0.1-br"),
        help="Diretório de saída no formato Hugging Face.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["bf16", "fp16", "fp32"],
        help="Precisão dos pesos exportados (fp16 ou bf16 são ideais para GGUF).",
    )
    args = parser.parse_args()

    out = export_checkpoint_to_hf(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        dtype=args.dtype,
    )
    print(f"Exportação Hugging Face concluída em: {out}")
    for p in sorted(out.iterdir()):
        size_mb = p.stat().st_size / (1024**2)
        print(f"  - {p.name:28s} ({size_mb:6.2f} MiB)")


if __name__ == "__main__":
    main()
