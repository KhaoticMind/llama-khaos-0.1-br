"""Leitura eficiente de mini-lotes `[batch, seq_len]` direto dos shards `uint16` (`memmap`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class MemmapBatchSampler:
    """Amostra lotes `(x, y)` de um arquivo `.bin` (`uint16`) sem carregar tudo na RAM.

    Para cada posição sorteada `i`:
        x = tokens[i     : i + seq_len]        (entrada)
        y = tokens[i + 1 : i + seq_len + 1]    (gabarito deslocado 1 token para a esquerda)
    """

    def __init__(self, bin_path: Path, seq_len: int, seed: int = 42) -> None:
        if not bin_path.exists():
            raise FileNotFoundError(f"Shard binário não encontrado: {bin_path}")
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(
                f"Arquivo {bin_path} tem apenas {len(self.data)} tokens "
                f"(precisa de mais que seq_len + 1 = {seq_len + 1})."
            )
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def get_state(self) -> dict:
        """Retorna o estado interno do gerador aleatório (para retomada exata)."""
        return self.rng.bit_generator.state

    def set_state(self, state: dict) -> None:
        """Restaura o estado interno do gerador aleatório."""
        self.rng.bit_generator.state = state

    def reset(self, seed: int | None = None) -> None:
        """Reinicia o gerador para uma seed fixa (útil na avaliação determinística)."""
        self.rng = np.random.default_rng(self.seed if seed is None else seed)

    @property
    def num_tokens(self) -> int:
        return int(len(self.data))

    def next_batch(
        self,
        batch_size: int,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retorna um par `(x, y)` de tensores `int64` no shape `[batch_size, seq_len]`."""
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)

        x_np = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)

        if str(device).startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)

        return x, y
