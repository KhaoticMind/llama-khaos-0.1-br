"""Dataset SFT com filtro de qualidade (`instruct_int_score >= 4`) e padding dinâmico (`-100`).

Diferente do pré-treinamento (onde fazemos *packing* contínuo de textos), no SFT cada
conversa é um exemplo completo. Para agrupar conversas de tamanhos diferentes em um lote
`[batch, max_len_do_lote]`, completamos:
- `input_ids` com `pad_id` (`<|pad|>`)
- `targets`   com `IGNORE_INDEX = -100` (o modelo nunca paga erro no padding!)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from llama_khaos.sft.format import IGNORE_INDEX, encode_chat_example


def load_sft_examples(
    parquet_paths: list[Path],
    tokenizer: Tokenizer,
    max_seq_len: int = 1_024,
    min_instruct_score: int = 4,
    max_examples: int | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Lê conversas de `.parquet`, filtra por qualidade/comprimento e aplica máscara `-100`."""
    examples: list[tuple[list[int], list[int]]] = []

    for path in parquet_paths:
        if not path.exists():
            raise FileNotFoundError(f"Arquivo SFT não encontrado: {path}")

        pf = pq.ParquetFile(path)
        cols = ["messages"]
        has_score = "instruct_int_score" in pf.schema_arrow.names
        if has_score:
            cols.append("instruct_int_score")

        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            rows = batch.to_pylist()
            for row in rows:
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
                    examples.append(encoded)
                    if max_examples is not None and len(examples) >= max_examples:
                        return examples

    return examples


def split_train_val(
    examples: list[tuple[list[int], list[int]]],
    val_ratio: float = 0.02,
    seed: int = 42,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    """Embaralha de forma determinística e separa treino vs. validação SFT."""
    if len(examples) < 2:
        raise ValueError("São necessários pelo menos 2 exemplos SFT para separar treino e val.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(examples))
    val_size = max(1, int(len(examples) * val_ratio))

    val_examples = [examples[i] for i in indices[:val_size]]
    train_examples = [examples[i] for i in indices[val_size:]]
    return train_examples, val_examples


def collate_sft_batch(
    batch: list[tuple[list[int], list[int]]],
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
        x_tensor[i, :n] = torch.tensor(x_ids, dtype=torch.long)
        y_tensor[i, :n] = torch.tensor(y_ids, dtype=torch.long)

    return x_tensor.to(device), y_tensor.to(device)
