"""Baixa os arquivos `.parquet` da Wikipedia em português (`wikimedia/wikipedia`, `20231101.pt`).

Os arquivos vão para `data/raw/wikipedia-pt/` (fora do git).
Se o arquivo já existir localmente com tamanho > 0, ele é pulado.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

DATASET_REPO = "wikimedia/wikipedia"
DATASET_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
BASE_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/20231101.pt"
)
TOTAL_SHARDS = 6
DEFAULT_OUTPUT_DIR = Path("data/raw/wikipedia-pt")


def shard_filename(index: int) -> str:
    return f"train-{index:05d}-of-{TOTAL_SHARDS:05d}.parquet"


def download_shard(index: int, output_dir: Path) -> Path:
    """Baixa um único shard `.parquet` de forma atômica (via arquivo `.part`)."""
    if not (0 <= index < TOTAL_SHARDS):
        raise ValueError(f"Shard inválido: {index}. Escolha entre 0 e {TOTAL_SHARDS - 1}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = shard_filename(index)
    dest = output_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        size_mb = dest.stat().st_size / (1024**2)
        print(f"[skip] {dest} já existe ({size_mb:.1f} MiB)")
        return dest

    url = f"{BASE_URL}/{filename}"
    tmp = dest.with_suffix(".parquet.part")
    print(f"[download] {filename} ...")

    req = urllib.request.Request(url, headers={"User-Agent": "llama-khaos-0.1-br/0.1"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)

    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024**2)
    print(f"[ok] {dest} ({size_mb:.1f} MiB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa a Wikipedia pt (20231101.pt) em Parquet.")
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        default=list(range(TOTAL_SHARDS)),
        help="Índices dos shards para baixar (padrão: todos os 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Diretório de destino dos arquivos .parquet.",
    )
    args = parser.parse_args()

    for idx in args.shards:
        download_shard(idx, args.output_dir)


if __name__ == "__main__":
    main()
