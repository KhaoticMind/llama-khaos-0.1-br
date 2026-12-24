"""Avaliação comparativa e justa entre tokenizadores BPE (pt-BR).

Mede cada tokenizador nos MESMOS conjuntos de teste (fora do treino):
1. Amostra fixa de documentos reais do `gigaverbo-v2` (shard held-out, ex.: 00004).
2. Arquivo curto de sanidade humana (`configs/eval_tokenizer_ptbr.txt`).

Métricas:
- Fertilidade: tokens / palavra (MENOR é melhor).
- Compressão:  bytes UTF-8 / token (MAIOR é melhor).
- Round-trip:  % de textos onde decode(encode(x)) == x (precisa ser 100%).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from llama_khaos.tokenizer.train_bpe import iter_texts_from_files


def measure_corpus(tokenizer: Tokenizer, texts: list[str]) -> dict[str, float]:
    """Calcula fertilidade, compressão e round-trip sobre uma lista de textos."""
    total_bytes = 0
    total_tokens = 0
    total_words = 0
    exact_matches = 0

    for text in texts:
        enc = tokenizer.encode(text)
        decoded = tokenizer.decode(enc.ids)

        total_bytes += len(text.encode("utf-8"))
        total_tokens += len(enc.ids)
        total_words += len(text.split())
        if decoded == text:
            exact_matches += 1

    n = len(texts)
    return {
        "docs": n,
        "bytes": total_bytes,
        "tokens": total_tokens,
        "words": total_words,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else 0.0,
        "tokens_per_word": total_tokens / total_words if total_words else 0.0,
        "roundtrip_pct": 100.0 * exact_matches / n if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara tokenizadores BPE em dados held-out.")
    parser.add_argument(
        "--tokenizers",
        type=Path,
        nargs="+",
        required=True,
        help="Diretórios contendo tokenizer.json (e metadata.json).",
    )
    parser.add_argument(
        "--heldout-parquet",
        type=Path,
        required=True,
        help="Arquivo .parquet held-out (ex.: shard 00004 do gigaverbo-v2).",
    )
    parser.add_argument("--max-docs", type=int, default=5000, help="Docs avaliados do parquet.")
    parser.add_argument(
        "--sanity-file",
        type=Path,
        default=Path("configs/eval_tokenizer_ptbr.txt"),
        help="Arquivo texto curto de sanidade humana.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/tokenizers/eval_comparison.json"),
        help="Onde salvar o resultado em JSON.",
    )
    args = parser.parse_args()

    print(f"Carregando {args.max_docs} docs held-out de {args.heldout_parquet} ...")
    heldout_texts = list(iter_texts_from_files([args.heldout_parquet], max_docs=args.max_docs))
    sanity_texts = [
        line.strip()
        for line in args.sanity_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Pronto: {len(heldout_texts)} docs held-out | {len(sanity_texts)} frases de sanidade.\n")

    results: list[dict] = []
    for tok_dir in args.tokenizers:
        tok_path = tok_dir / "tokenizer.json"
        meta_path = tok_dir / "metadata.json"
        tokenizer = Tokenizer.from_file(str(tok_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        heldout_metrics = measure_corpus(tokenizer, heldout_texts)
        sanity_metrics = measure_corpus(tokenizer, sanity_texts)

        entry = {
            "name": tok_dir.name,
            "path": str(tok_dir),
            "vocab_size": tokenizer.get_vocab_size(),
            "train_seconds": meta.get("train_seconds"),
            "heldout": heldout_metrics,
            "sanity": sanity_metrics,
        }
        results.append(entry)

    header = (
        f"{'Tokenizador':<24} | {'Tempo':>6} | "
        f"{'Tok/Pal (04)':>12} | {'B/Tok (04)':>10} | {'RT (04)':>7} | "
        f"{'Tok/Pal (San)':>13} | {'B/Tok (San)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        t = f"{r['train_seconds']:.1f}s" if r["train_seconds"] is not None else "n/a"
        h = r["heldout"]
        s = r["sanity"]
        print(
            f"{r['name']:<24} | {t:>6} | "
            f"{h['tokens_per_word']:>12.3f} | {h['bytes_per_token']:>10.3f} | "
            f"{h['roundtrip_pct']:>6.1f}% | "
            f"{s['tokens_per_word']:>13.3f} | {s['bytes_per_token']:>11.3f}"
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nResultados salvos em {args.output_json}")


if __name__ == "__main__":
    main()
