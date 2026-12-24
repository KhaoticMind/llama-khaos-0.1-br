"""Converte textos em streaming para arquivos binários `uint16` prontos para `memmap`.

Formato gerado:
    [tokens doc 1...] <EOS> [tokens doc 2...] <EOS> [tokens doc 3...] <EOS> ...

Vantagens:
- Tokenização feita uma única vez antes do treino (GPU nunca espera a CPU).
- `uint16` usa apenas 2 bytes por token (para vocabulários até 65.535).
- Sem corte rígido em `max_seq_len`: o loop de treino pode fatiar 512, 1024 ou 2048
  a partir dos mesmos arquivos binários.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from llama_khaos.tokenizer.train_bpe import iter_texts_from_files


def write_split_to_bin(
    tokenizer: Tokenizer,
    inputs: list[Path],
    output_path: Path,
    eos_token: str = "<|end_of_text|>",
    text_column: str = "text",
    batch_size: int = 2048,
    max_docs: int | None = None,
) -> dict:
    """Tokeniza `inputs` em lotes e grava IDs `uint16` sequencialmente em `output_path`."""
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65_536:
        raise ValueError(
            f"vocab_size={vocab_size} não cabe em uint16 (máx. 65.536). Use uint32."
        )

    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"Token especial '{eos_token}' não encontrado no tokenizador.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".bin.part")

    t0 = time.perf_counter()
    total_docs = 0
    total_tokens = 0
    buffer: list[str] = []

    with tmp_path.open("wb") as out:
        for text in iter_texts_from_files(inputs, text_column=text_column, max_docs=max_docs):
            buffer.append(text)
            if len(buffer) >= batch_size:
                n_tokens = _flush_batch(tokenizer, buffer, eos_id, out)
                total_docs += len(buffer)
                total_tokens += n_tokens
                buffer.clear()

                if total_docs % (batch_size * 25) == 0:
                    elapsed = time.perf_counter() - t0
                    rate = total_tokens / max(elapsed, 1e-6)
                    print(
                        f"  [{output_path.name}] {total_docs:,} docs | "
                        f"{total_tokens / 1e6:,.1f}M tokens | "
                        f"{rate / 1e6:,.2f}M tok/s"
                    )

        if buffer:
            n_tokens = _flush_batch(tokenizer, buffer, eos_id, out)
            total_docs += len(buffer)
            total_tokens += n_tokens
            buffer.clear()

    tmp_path.replace(output_path)
    elapsed = time.perf_counter() - t0
    size_bytes = output_path.stat().st_size
    expected_bytes = total_tokens * 2
    if size_bytes != expected_bytes:
        raise RuntimeError(
            f"Tamanho inesperado em {output_path}: {size_bytes} bytes != {expected_bytes} bytes."
        )

    return {
        "output_path": str(output_path),
        "inputs": [str(p) for p in inputs],
        "docs": total_docs,
        "tokens": total_tokens,
        "dtype": "uint16",
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024**2), 2),
        "eos_token": eos_token,
        "eos_id": eos_id,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": round(total_tokens / max(elapsed, 1e-6)),
    }


def _flush_batch(tokenizer: Tokenizer, texts: list[str], eos_id: int, out) -> int:
    """Codifica um lote em Rust (`encode_batch`), anexa EOS e grava em `uint16`."""
    encodings = tokenizer.encode_batch(texts)
    flat: list[int] = []
    for enc in encodings:
        flat.extend(enc.ids)
        flat.append(eos_id)
    arr = np.asarray(flat, dtype=np.uint16)
    arr.tofile(out)
    return int(arr.size)


def save_shards_metadata(
    output_dir: Path, tokenizer_path: Path, vocab_size: int, stats: dict
) -> Path:
    """Salva o resumo completo dos shards gerados para reprodutibilidade."""
    meta = {
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": vocab_size,
        **stats,
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_path
