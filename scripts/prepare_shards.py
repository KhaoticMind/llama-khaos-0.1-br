"""CLI da Etapa 3: tokeniza textos abertos em shards binários `uint16` (`train.bin` e `val.bin`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from llama_khaos.data.prepare_shards import save_shards_metadata, write_split_to_bin


def verify_memmap(path: Path, tokenizer: Tokenizer, label: str) -> None:
    """Smoke test rápido: abre o arquivo via `memmap` e decodifica os primeiros tokens."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    sample_ids = data[:40].tolist()
    preview = tokenizer.decode(sample_ids).replace("\n", "\\n")
    print(f"\n[verify {label}] shape={data.shape} dtype={data.dtype}")
    print(f"  primeiros 40 tokens decodificados: {preview!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokeniza arquivos .parquet/.txt em shards binários uint16 (memmap)."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("outputs/tokenizers/gigaverbo_00/tokenizer.json"),
        help="Caminho para o tokenizer.json treinado na Etapa 2.",
    )
    parser.add_argument(
        "--train-inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Arquivos .parquet/.txt para o split de treino.",
    )
    parser.add_argument(
        "--val-inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Arquivos .parquet/.txt para o split de validação (held-out).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/shards"),
        help="Diretório de saída para train.bin, val.bin e metadata.json.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2048, help="Docs por lote de tokenização."
    )
    parser.add_argument("--text-column", type=str, default="text", help="Coluna de texto.")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    print(f"Tokenizador: {args.tokenizer} (vocab_size={tokenizer.get_vocab_size()})")

    print(f"\n=== Gerando train.bin ({len(args.train_inputs)} arquivo(s)) ===")
    train_stats = write_split_to_bin(
        tokenizer=tokenizer,
        inputs=args.train_inputs,
        output_path=args.output_dir / "train.bin",
        text_column=args.text_column,
        batch_size=args.batch_size,
    )
    print(
        f"[ok] train.bin: {train_stats['docs']:,} docs | "
        f"{train_stats['tokens']:,} tokens ({train_stats['tokens'] / 1e9:.3f}B) | "
        f"{train_stats['size_mib']:.1f} MiB | {train_stats['elapsed_seconds']:.1f}s"
    )

    print(f"\n=== Gerando val.bin ({len(args.val_inputs)} arquivo(s)) ===")
    val_stats = write_split_to_bin(
        tokenizer=tokenizer,
        inputs=args.val_inputs,
        output_path=args.output_dir / "val.bin",
        text_column=args.text_column,
        batch_size=args.batch_size,
    )
    print(
        f"[ok] val.bin: {val_stats['docs']:,} docs | "
        f"{val_stats['tokens']:,} tokens ({val_stats['tokens'] / 1e9:.3f}B) | "
        f"{val_stats['size_mib']:.1f} MiB | {val_stats['elapsed_seconds']:.1f}s"
    )

    meta_path = save_shards_metadata(
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        vocab_size=tokenizer.get_vocab_size(),
        stats={"train": train_stats, "val": val_stats},
    )
    print(f"\nMetadados salvos em {meta_path}")

    verify_memmap(args.output_dir / "train.bin", tokenizer, "train.bin")
    verify_memmap(args.output_dir / "val.bin", tokenizer, "val.bin")


if __name__ == "__main__":
    main()
