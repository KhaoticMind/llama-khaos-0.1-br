"""Demo didática: baixa um livro do Project Gutenberg e treina um Byte-Level BPE pequeno."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

from llama_khaos.tokenizer.bpe_didatico import DidacticBPE

BOOK_URL = "https://www.gutenberg.org/cache/epub/55752/pg55752.txt"
BOOK_PATH = Path("data/raw/pg55752.txt")
DEMO_VOCAB_SIZE = 512  # 256 bytes base + 256 merges aprendidos


def ensure_book_downloaded(url: str, dest: Path) -> Path:
    """Baixa o arquivo apenas se ainda não existir localmente."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Baixando {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)
    return dest


def strip_gutenberg_headers(text: str) -> str:
    """Remove cabeçalho e rodapé padrão do Project Gutenberg quando presentes."""
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    start_idx = text.find(start_marker)
    if start_idx != -1:
        newline_idx = text.find("\n", start_idx)
        if newline_idx != -1:
            text = text[newline_idx + 1 :]

    end_idx = text.find(end_marker)
    if end_idx != -1:
        text = text[:end_idx]

    return text.strip()


def show_tokenization(bpe: DidacticBPE, label: str, sentence: str) -> None:
    """Mostra os tokens, IDs e valida se decode(encode(texto)) == texto."""
    ids = bpe.encode(sentence)
    decoded = bpe.decode(ids)
    pieces = [bpe.format_token(i) for i in ids]
    raw_bytes = len(sentence.encode("utf-8"))
    ratio = raw_bytes / len(ids)

    print(f"\n[{label}]")
    print(f"  Texto:   {sentence}")
    print(f"  Tokens:  {' | '.join(pieces)}")
    print(f"  IDs:     {ids}")
    print(f"  Compressão: {raw_bytes} bytes -> {len(ids)} tokens ({ratio:.2f}x)")
    print(f"  Round-trip exato? {decoded == sentence}")


def main() -> None:
    book_file = ensure_book_downloaded(BOOK_URL, BOOK_PATH)
    raw_text = book_file.read_text(encoding="utf-8")
    text = strip_gutenberg_headers(raw_text)

    print(f"Arquivo:    {book_file}")
    print(f"Caracteres: {len(text):,}")
    print(f"Bytes UTF8: {len(text.encode('utf-8')):,}")

    print(f"\nTreinando DidacticBPE até vocab_size={DEMO_VOCAB_SIZE} (256 bytes + 256 merges)...")
    t0 = time.perf_counter()
    bpe = DidacticBPE()
    bpe.train(text, vocab_size=DEMO_VOCAB_SIZE)
    elapsed = time.perf_counter() - t0
    print(f"Concluído em {elapsed:.2f}s | merges aprendidos: {len(bpe.merges)}")

    print("\n=== Primeiros 25 merges aprendidos ===")
    for m in bpe.merges[:25]:
        a = bpe.format_token(m.pair[0])
        b = bpe.format_token(m.pair[1])
        res = bpe.format_token(m.new_id)
        print(f"  ID {m.new_id:3d} ({m.count:6,d}×):  {a} + {b}  ->  {res}")

    print("\n=== Últimos 10 merges aprendidos ===")
    for m in bpe.merges[-10:]:
        a = bpe.format_token(m.pair[0])
        b = bpe.format_token(m.pair[1])
        res = bpe.format_token(m.new_id)
        print(f"  ID {m.new_id:3d} ({m.count:6,d}×):  {a} + {b}  ->  {res}")

    show_tokenization(
        bpe,
        "Sua frase de exemplo",
        "minha mãe me ama. a minha mãe é uma mãe super legal.",
    )

    sample_line = next((line.strip() for line in text.splitlines() if len(line.strip()) > 45), "")
    if sample_line:
        show_tokenization(bpe, "Trecho do livro", sample_line)


if __name__ == "__main__":
    main()
