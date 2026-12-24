"""Implementação didática de Byte-Level BPE em Python puro.

Objetivo: tornar visível cada passo descrito em `docs/conceitos/06-tokenizador-bpe.md`:
- Vocabulário inicial fixo com os 256 bytes (0..255).
- Pré-tokenização em pedaços (palavras/espaços/pontuação) com contagem de frequência.
- Fusão iterativa do par vizinho mais frequente -> novo ID (256, 257, ...).

Nota: para o tokenizador final de 16k tokens (compatível com Hugging Face / llama.cpp),
usaremos a biblioteca `tokenizers` (Rust), muito mais rápida e já no formato `tokenizer.json`.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Separa palavras (com acentos), números, pontuação e espaços sem perder nenhum byte.
_PRETOKEN_PATTERN = re.compile(r"\s+|\w+|[^\w\s]", flags=re.UNICODE)

Pair = tuple[int, int]
TokenSeq = tuple[int, ...]


@dataclass
class MergeRecord:
    """Registro de uma fusão aprendida durante o treino do BPE."""

    new_id: int
    pair: Pair
    count: int
    bytes_value: bytes


class DidacticBPE:
    """Byte-Level BPE simples e transparente para fins de estudo."""

    def __init__(self) -> None:
        # Os 256 bytes iniciais são fixos e nunca são apagados.
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: list[MergeRecord] = []
        self._merge_ranks: dict[Pair, tuple[int, int]] = {}  # pair -> (ordem, new_id)

    def _split_and_count(self, text: str) -> Counter[TokenSeq]:
        """Divide o texto em pedaços e conta ocorrências únicas em bytes."""
        counts: Counter[TokenSeq] = Counter()
        for piece in _PRETOKEN_PATTERN.findall(text):
            byte_ids = tuple(piece.encode("utf-8"))
            if byte_ids:
                counts[byte_ids] += 1
        return counts

    @staticmethod
    def _count_pairs(word_counts: Counter[TokenSeq]) -> Counter[Pair]:
        """Conta quantas vezes cada par de tokens vizinhos aparece no corpus."""
        pairs: Counter[Pair] = Counter()
        for seq, freq in word_counts.items():
            for i in range(len(seq) - 1):
                pairs[(seq[i], seq[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_sequence(seq: TokenSeq, pair: Pair, new_id: int) -> TokenSeq:
        """Substitui todas as ocorrências não sobrepostas de `pair` por `new_id`."""
        out: list[int] = []
        i = 0
        n = len(seq)
        a, b = pair
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return tuple(out)

    def train(self, text: str, vocab_size: int) -> None:
        """Aprende `vocab_size - 256` merges a partir de `text`."""
        if vocab_size < 256:
            raise ValueError("vocab_size precisa ser >= 256 (os 256 bytes base).")

        word_counts = self._split_and_count(text)
        num_merges = vocab_size - 256

        for step in range(num_merges):
            pair_counts = self._count_pairs(word_counts)
            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            new_id = 256 + step
            new_bytes = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            self.vocab[new_id] = new_bytes
            self.merges.append(
                MergeRecord(new_id=new_id, pair=best_pair, count=best_count, bytes_value=new_bytes)
            )
            self._merge_ranks[best_pair] = (step, new_id)

            # Atualiza apenas as sequências que mudam com esse merge.
            updated: Counter[TokenSeq] = Counter()
            for seq, freq in word_counts.items():
                if len(seq) >= 2 and best_pair[0] in seq and best_pair[1] in seq:
                    seq = self._merge_sequence(seq, best_pair, new_id)
                updated[seq] += freq
            word_counts = updated

    def encode_piece(self, piece: str) -> list[int]:
        """Codifica um único trecho aplicando os merges na mesma ordem em que nasceram."""
        seq: TokenSeq = tuple(piece.encode("utf-8"))
        while len(seq) >= 2:
            # Encontra o par presente com menor índice (regra aprendida primeiro).
            best_pair: Pair | None = None
            best_rank = len(self.merges) + 1
            best_new_id = -1

            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                info = self._merge_ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_new_id = info
                    best_pair = pair

            if best_pair is None:
                break
            seq = self._merge_sequence(seq, best_pair, best_new_id)

        return list(seq)

    def encode(self, text: str) -> list[int]:
        """Codifica uma string inteira em uma lista de IDs."""
        ids: list[int] = []
        for piece in _PRETOKEN_PATTERN.findall(text):
            ids.extend(self.encode_piece(piece))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Reconstrói o texto UTF-8 a partir dos IDs (juntando todos os bytes no final)."""
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def format_token(self, token_id: int) -> str:
        """Exibe o token de forma legível (mostrando bytes crus se não formar UTF-8 válido)."""
        data = self.vocab[token_id]
        try:
            return repr(data.decode("utf-8"))
        except UnicodeDecodeError:
            return f"bytes({list(data)})"
