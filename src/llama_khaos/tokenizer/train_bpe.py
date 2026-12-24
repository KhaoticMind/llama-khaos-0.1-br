"""Treino de Byte-Level BPE em streaming (formato Hugging Face `tokenizer.json`).

Aceita qualquer combinação de arquivos `.parquet` (com coluna de texto configurável)
e `.txt` em UTF-8 — mantendo o pipeline desacoplado de uma única fonte de dados.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]


def iter_texts_from_files(
    paths: list[Path],
    text_column: str = "text",
    batch_size: int = 4096,
    max_docs: int | None = None,
) -> Iterator[str]:
    """Lê textos em streaming de múltiplos arquivos `.parquet` ou `.txt`."""
    yielded = 0

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

        suffix = path.suffix.lower()
        if suffix == ".parquet":
            pf = pq.ParquetFile(path)
            if text_column not in pf.schema_arrow.names:
                raise ValueError(
                    f"Coluna '{text_column}' não encontrada em {path}. "
                    f"Disponíveis: {pf.schema_arrow.names}"
                )
            for batch in pf.iter_batches(batch_size=batch_size, columns=[text_column]):
                for val in batch.column(0).to_pylist():
                    if isinstance(val, str) and val.strip():
                        yield val
                        yielded += 1
                        if max_docs is not None and yielded >= max_docs:
                            return
        elif suffix == ".txt":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield line
                        yielded += 1
                        if max_docs is not None and yielded >= max_docs:
                            return
        else:
            raise ValueError(f"Formato não suportado: {path} (use .parquet ou .txt).")


def build_byte_level_bpe() -> Tokenizer:
    """Cria um tokenizador Byte-Level BPE vazio (compatível com HF / llama.cpp)."""
    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_bpe_tokenizer(
    inputs: list[Path],
    output_dir: Path,
    vocab_size: int = 16_384,
    min_frequency: int = 2,
    text_column: str = "text",
    max_docs: int | None = None,
) -> tuple[Tokenizer, dict]:
    """Treina o BPE em streaming e salva `tokenizer.json` + `metadata.json`."""
    tokenizer = build_byte_level_bpe()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    t0 = time.perf_counter()
    stream = iter_texts_from_files(inputs, text_column=text_column, max_docs=max_docs)
    tokenizer.train_from_iterator(stream, trainer=trainer)
    elapsed = time.perf_counter() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    tok_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "text_column": text_column,
        "max_docs": max_docs,
        "special_tokens": SPECIAL_TOKENS,
        "inputs": [str(p) for p in inputs],
        "train_seconds": round(elapsed, 2),
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return tokenizer, meta
