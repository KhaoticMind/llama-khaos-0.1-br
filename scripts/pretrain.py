"""Ponto de entrada legível (CLI) para o pré-treinamento do `llama-khaos-0.1-br`."""

from __future__ import annotations

import argparse
from pathlib import Path

from llama_khaos.model import LlamaConfig
from llama_khaos.train.config import PretrainConfig
from llama_khaos.train.trainer import pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-treinamento do llama-khaos-0.1-br (Etapa 5).")
    parser.add_argument("--smoke-test", action="store_true", help="Roda apenas 50 steps rápidos.")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Total de passos de otimizador."
    )
    parser.add_argument("--warmup-steps", type=int, default=None, help="Passos de warmup linear.")
    parser.add_argument(
        "--micro-batch-size", type=int, default=8, help="Sequências por micro-lote."
    )
    parser.add_argument("--grad-accum-steps", type=int, default=8, help="Passos de acumulação.")
    parser.add_argument("--seq-len", type=int, default=1_024, help="Tamanho da janela de contexto.")
    parser.add_argument("--max-lr", type=float, default=6e-4, help="Taxa de aprendizado máxima.")
    parser.add_argument("--device", type=str, default="cuda", help="Dispositivo ('cuda' ou 'cpu').")
    parser.add_argument("--compile", action="store_true", help="Ativa torch.compile().")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pt para retomar.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/pretrain"),
        help="Diretório de checkpoints e métricas.",
    )
    args = parser.parse_args()

    model_cfg = LlamaConfig()
    train_cfg = PretrainConfig(
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_lr=args.max_lr,
        min_lr=args.max_lr * 0.1,
        device=args.device,
        compile_model=args.compile,
        output_dir=args.output_dir,
    )

    if args.smoke_test:
        train_cfg.max_steps = 50
        train_cfg.warmup_steps = 10
        train_cfg.log_interval = 5
        train_cfg.eval_interval = 25
        train_cfg.eval_batches = 5
        train_cfg.save_interval = 50
        if args.output_dir == Path("checkpoints/pretrain"):
            train_cfg.output_dir = Path("checkpoints/smoke_test")

    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.warmup_steps is not None:
        train_cfg.warmup_steps = args.warmup_steps

    summary = pretrain(model_cfg=model_cfg, train_cfg=train_cfg, resume_from=args.resume)
    print(f"\nTreino finalizado: {summary}")


if __name__ == "__main__":
    main()
