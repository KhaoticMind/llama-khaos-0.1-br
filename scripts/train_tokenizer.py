"""CLI para treinar o tokenizador Byte-Level BPE em streaming (pt-BR)."""

from __future__ import annotations

import argparse
from pathlib import Path

from llama_khaos.tokenizer.train_bpe import train_bpe_tokenizer

SAMPLE_SENTENCES = [
    "minha mãe me ama. a minha mãe é uma mãe super legal.",
    "Inteligência artificial aberta e reprodutível em português do Brasil.",
    "O modelo llama-khaos-0.1-br tem ~100 milhões de parâmetros e roda localmente em GGUF.",
]


def evaluate_samples(tokenizer) -> None:
    """Mostra compressão, fertilidade e valida round-trip exato em frases pt-BR."""
    print("\n=== Avaliação rápida em pt-BR ===")
    total_bytes = 0
    total_tokens = 0
    total_words = 0

    for text in SAMPLE_SENTENCES:
        enc = tokenizer.encode(text)
        decoded = tokenizer.decode(enc.ids)
        n_bytes = len(text.encode("utf-8"))
        n_tokens = len(enc.ids)
        n_words = len(text.split())

        total_bytes += n_bytes
        total_tokens += n_tokens
        total_words += n_words

        print(f"\n  Texto:  {text}")
        print(f"  Tokens ({n_tokens}): {enc.tokens}")
        print(f"  Round-trip exato? {decoded == text}")

    print(f"\nResumo: {total_bytes / total_tokens:.2f} bytes/token | "
          f"fertilidade = {total_tokens / total_words:.2f} tokens/palavra")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina um tokenizador Byte-Level BPE em pt-BR.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Lista de arquivos .parquet e/ou .txt para o treino.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tokenizer"),
        help="Diretório onde serão salvos tokenizer.json e metadata.json.",
    )
    parser.add_argument(
        "--vocab-size", type=int, default=16_384, help="Tamanho final do vocabulário."
    )
    parser.add_argument(
        "--min-frequency", type=int, default=2, help="Frequência mínima para merge."
    )
    parser.add_argument(
        "--text-column", type=str, default="text", help="Nome da coluna em .parquet."
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Opcional: limita o número máximo de documentos lidos (útil para smoke tests).",
    )
    args = parser.parse_args()

    print(f"Treinando BPE (vocab_size={args.vocab_size}) com {len(args.inputs)} arquivo(s):")
    for p in args.inputs:
        print(f"  - {p}")

    tokenizer, meta = train_bpe_tokenizer(
        inputs=args.inputs,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        text_column=args.text_column,
        max_docs=args.max_docs,
    )

    print(
        f"\nConcluído em {meta['train_seconds']:.2f}s | "
        f"vocab_size={meta['vocab_size']} | "
        f"salvo em {args.output_dir}/tokenizer.json"
    )
    evaluate_samples(tokenizer)


if __name__ == "__main__":
    main()
