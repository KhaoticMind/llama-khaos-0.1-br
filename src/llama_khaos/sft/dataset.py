"""Dataset SFT com filtro de qualidade (`instruct_int_score >= 4`), arrays compactos e bucketing.

Diferente do pré-treinamento (onde fazemos *packing* contínuo de textos), no SFT cada
conversa é um exemplo completo. Para economizar RAM e computação:
- Armazenamos cada exemplo em `np.uint16` (`input_ids`) e `np.int32` (`targets`, que
  precisa guardar `IGNORE_INDEX = -100`), reduzindo ~10x o consumo de RAM vs. listas Python.
- Agrupamos conversas de tamanhos parecidos (*length bucketing*) antes do *padding dinâmico*,
  evitando desperdiçar computação com `<|pad|>` e `-100`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from llama_khaos.sft.format import IGNORE_INDEX, encode_chat_example

SFTExample = tuple[np.ndarray, np.ndarray]


def load_sft_examples(
    parquet_paths: list[Path],
    tokenizer: Tokenizer,
    max_seq_len: int = 1_024,
    min_instruct_score: int = 4,
    max_examples: int | None = None,
    max_per_file: list[int] | None = None,
) -> list[SFTExample]:
    """Lê conversas de `.parquet`, filtra por qualidade/comprimento e compacta em NumPy.

    Se `max_per_file` for fornecido (mesmo tamanho de `parquet_paths`), limita a quantidade
    de exemplos lidos de cada arquivo — útil para balancear subconjuntos (ex.: 70% general,
    20% summarization, 10% rewriting).
    """
    if max_per_file is not None and len(max_per_file) != len(parquet_paths):
        raise ValueError(
            f"max_per_file ({len(max_per_file)}) precisa ter o mesmo tamanho de "
            f"parquet_paths ({len(parquet_paths)})."
        )

    examples: list[SFTExample] = []

    for file_idx, path in enumerate(parquet_paths):
        if not path.exists():
            raise FileNotFoundError(f"Arquivo SFT não encontrado: {path}")

        file_limit = max_per_file[file_idx] if max_per_file is not None else None
        loaded_from_file = 0

        pf = pq.ParquetFile(path)
        cols = ["messages"]
        has_score = "instruct_int_score" in pf.schema_arrow.names
        if has_score:
            cols.append("instruct_int_score")

        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            rows = batch.to_pylist()
            for row in rows:
                if file_limit is not None and loaded_from_file >= file_limit:
                    break
                if has_score:
                    score = row.get("instruct_int_score")
                    if score is None or int(score) < min_instruct_score:
                        continue

                encoded = encode_chat_example(
                    messages=row["messages"],
                    tokenizer=tokenizer,
                    max_seq_len=max_seq_len,
                )
                if encoded is not None:
                    x_ids, y_ids = encoded
                    examples.append(
                        (
                            np.asarray(x_ids, dtype=np.uint16),
                            np.asarray(y_ids, dtype=np.int32),
                        )
                    )
                    loaded_from_file += 1
                    if max_examples is not None and len(examples) >= max_examples:
                        return examples
            if file_limit is not None and loaded_from_file >= file_limit:
                break

    return examples


def split_train_val(
    examples: list[SFTExample],
    val_ratio: float = 0.02,
    seed: int = 42,
) -> tuple[list[SFTExample], list[SFTExample]]:
    """Embaralha de forma determinística e separa treino vs. validação SFT."""
    if len(examples) < 2:
        raise ValueError("São necessários pelo menos 2 exemplos SFT para separar treino e val.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(examples))
    val_size = max(1, int(len(examples) * val_ratio))

    val_examples = [examples[i] for i in indices[:val_size]]
    train_examples = [examples[i] for i in indices[val_size:]]
    return train_examples, val_examples


def build_length_grouped_order(
    examples: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]],
    batch_size: int,
    rng: np.random.Generator,
    bucket_mult: int = 50,
) -> list[int]:
    """Agrupa conversas de tamanhos parecidos (*length bucketing*) preservando aleatoriedade.

    1. Embaralha todos os índices da época;
    2. Divide em "megalotes" de `batch_size * bucket_mult` exemplos e ordena cada um por tamanho;
    3. Fatia em micro-lotes de `batch_size` (conversas quase do mesmo tamanho → menos padding!);
    4. Embaralha a ordem dos micro-lotes para o otimizador ver variedade ao longo da época.
    """
    n = len(examples)
    if n == 0:
        return []

    perm = rng.permutation(n).tolist()
    megabatch_size = max(batch_size, batch_size * bucket_mult)

    micro_batches: list[list[int]] = []
    for start in range(0, n, megabatch_size):
        chunk = perm[start : start + megabatch_size]
        chunk.sort(key=lambda idx: len(examples[idx][0]))
        for b in range(0, len(chunk), batch_size):
            micro_batches.append(chunk[b : b + batch_size])

    batch_order = rng.permutation(len(micro_batches)).tolist()
    return [idx for b_idx in batch_order for idx in micro_batches[b_idx]]


def collate_sft_batch(
    batch: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]],
    pad_id: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alinha conversas de tamanhos diferentes completando com `<|pad|>` e `-100`.

    Usa *padding dinâmico*: alinha apenas até o maior exemplo daquele lote (não até 1.024
    fixo), economizando muita computação em conversas curtas!
    """
    max_len = max(len(x) for x, _ in batch)
    bsz = len(batch)

    x_tensor = torch.full((bsz, max_len), fill_value=pad_id, dtype=torch.long)
    y_tensor = torch.full((bsz, max_len), fill_value=IGNORE_INDEX, dtype=torch.long)

    for i, (x_ids, y_ids) in enumerate(batch):
        n = len(x_ids)
        x_tensor[i, :n] = torch.as_tensor(x_ids, dtype=torch.long)
        y_tensor[i, :n] = torch.as_tensor(y_ids, dtype=torch.long)

    return x_tensor.to(device), y_tensor.to(device)
