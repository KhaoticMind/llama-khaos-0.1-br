"""CLI para rodar o SFT (Supervised Fine-Tuning) em pt-BR a partir do Modelo Base."""

from __future__ import annotations

import argparse
from pathlib import Path

from llama_khaos.sft.trainer import SFTConfig, run_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa SFT em pt-BR no llama-khaos-0.1-br.")
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        required=True,
        help="Checkpoint `.pt` do Modelo Base pré-treinado.",
    )
    parser.add_argument(
        "--sft-parquets",
        type=Path,
        nargs="+",
        required=True,
        help="Arquivos `.parquet` baixados por scripts/download_sft.py.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("outputs/tokenizers/gigaverbo_00/tokenizer.json"),
        help="Caminho para o `tokenizer.json`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/sft"),
        help="Diretório de saída dos checkpoints SFT.",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Número de épocas SFT.")
    parser.add_argument("--micro-batch-size", type=int, default=4, help="Conversas por micro-lote.")
    parser.add_argument("--grad-accum-steps", type=int, default=8, help="Passos de acumulação.")
    parser.add_argument("--max-lr", type=float, default=5e-5, help="Taxa de aprendizado máxima.")
    parser.add_argument(
        "--min-instruct-score",
        type=int,
        default=4,
        help="Nota mínima `instruct_int_score` (0..5).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Opcional: limita quantidade total de conversas.",
    )
    parser.add_argument(
        "--max-per-file",
        type=int,
        nargs="+",
        default=None,
        help="Opcional: limite por arquivo em --sft-parquets (para balancear subconjuntos).",
    )
    parser.add_argument("--eval-interval", type=int, default=100, help="Passos entre validações.")
    parser.add_argument("--log-interval", type=int, default=10, help="Passos entre logs.")
    parser.add_argument("--device", type=str, default="cuda", help="Dispositivo ('cuda' ou 'cpu').")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Opcional: retoma SFT a partir de um checkpoint `.pt` anterior (ex.: latest.pt).",
    )
    args = parser.parse_args()

    cfg = SFTConfig(
        base_checkpoint=args.base_checkpoint,
        sft_parquets=args.sft_parquets,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_lr=args.max_lr,
        min_lr=args.max_lr * 0.1,
        min_instruct_score=args.min_instruct_score,
        max_examples=args.max_examples,
        max_per_file=args.max_per_file,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        device=args.device,
    )
    summary = run_sft(cfg, resume_from=args.resume)
    print(f"\nSFT finalizado: {summary}")


if __name__ == "__main__":
    main()
