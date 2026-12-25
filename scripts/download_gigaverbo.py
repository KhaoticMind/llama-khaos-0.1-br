"""Baixa shards específicos de `Polygl0t/gigaverbo-v2` (subconjunto `edu_high`).

Os arquivos vão para `data/raw/gigaverbo-v2/edu_high/` (fora do git).
Se o arquivo já existir localmente com tamanho > 0, ele é pulado.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

DATASET_REPO = "Polygl0t/gigaverbo-v2"
DATASET_REVISION = "7058ccf19eaeaf4505a96fc7e5305a01fc441fd8"
BASE_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/edu_high"
)
TOTAL_SHARDS = 56
DEFAULT_OUTPUT_DIR = Path("data/raw/gigaverbo-v2/edu_high")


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
        size_gb = dest.stat().st_size / (1024**3)
        print(f"[skip] {dest} já existe ({size_gb:.2f} GiB)")
        return dest

    url = f"{BASE_URL}/{filename}"
    tmp = dest.with_suffix(".parquet.part")
    print(f"[download] {filename} ...")

    req = urllib.request.Request(url, headers={"User-Agent": "llama-khaos-0.1-br/0.1"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)

    tmp.replace(dest)
    size_gb = dest.stat().st_size / (1024**3)
    print(f"[ok] {dest} ({size_gb:.2f} GiB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa shards do Polygl0t/gigaverbo-v2 (edu_high)."
    )
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        default=[0],
        help="Índices dos shards para baixar (ex.: --shards 0 1 2).",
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
