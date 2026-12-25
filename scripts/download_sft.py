"""Baixa subconjuntos selecionados de `Polygl0t/gigaverbo-v2-sft` em revisão fixa (SHA).

Subconjuntos padrão para o `llama-khaos-0.1-br` (foco em pt-BR natural, sem `code`):
- `general`       (3 parquets, ~1,53 GiB)
- `summarization` (1 parquet,  ~234 MiB)
- `rewriting`     (1 parquet,  ~5,9 MiB)

Arquivos vão para `data/raw/gigaverbo-v2-sft/` (fora do git).
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

DATASET_REPO = "Polygl0t/gigaverbo-v2-sft"
DATASET_REVISION = "e58832a5e1c1a14dc3bad844c29ab38cc2d782f3"
BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
DEFAULT_OUTPUT_DIR = Path("data/raw/gigaverbo-v2-sft")

SUBSET_FILES: dict[str, list[str]] = {
    "general": [
        "general/train-00000-of-00003.parquet",
        "general/train-00001-of-00003.parquet",
        "general/train-00002-of-00003.parquet",
    ],
    "summarization": [
        "summarization/train-00000-of-00001.parquet",
    ],
    "rewriting": [
        "rewriting/train-00000-of-00001.parquet",
    ],
}


def download_relpath(relpath: str, output_dir: Path) -> Path:
    """Baixa um arquivo `.parquet` de forma atômica (via `.part`), pulando se já existir."""
    dest = output_dir / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        size_mb = dest.stat().st_size / (1024**2)
        print(f"[skip] {dest} já existe ({size_mb:.1f} MiB)")
        return dest

    url = f"{BASE_URL}/{relpath}"
    tmp = dest.with_suffix(".parquet.part")
    print(f"[download] {relpath} ...")

    req = urllib.request.Request(url, headers={"User-Agent": "llama-khaos-0.1-br/0.1"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)

    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024**2)
    print(f"[ok] {dest} ({size_mb:.1f} MiB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa subconjuntos de Polygl0t/gigaverbo-v2-sft em revisão fixa."
    )
    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=["general", "summarization", "rewriting"],
        choices=list(SUBSET_FILES),
        help="Subconjuntos SFT para baixar (padrão: general, summarization, rewriting).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Diretório local de destino.",
    )
    args = parser.parse_args()

    for subset in args.subsets:
        for relpath in SUBSET_FILES[subset]:
            download_relpath(relpath, args.output_dir)


if __name__ == "__main__":
    main()
