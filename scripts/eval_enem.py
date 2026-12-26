"""CLI para rodar o benchmark ENEM Challenge 0-shot em qualquer modelo Hugging Face.

Exemplo (Modelo Base):
    .venv/bin/python scripts/eval_enem.py \
        --model-dir outputs/hf/llama-khaos-0.1-br-base \
        --output-json outputs/eval/enem_base_0shot.json

Exemplo (depois do SFT, para comparação lado a lado):
    .venv/bin/python scripts/eval_enem.py \
        --model-dir outputs/hf/llama-khaos-0.1-br-sft \
        --output-json outputs/eval/enem_sft_0shot.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llama_khaos.eval.enem import DEFAULT_ENEM_PARQUET, evaluate_enem_0shot


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avalia um modelo Hugging Face no ENEM Challenge (0-shot, log-likelihood)."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Diretório local Hugging Face (ex.: outputs/hf/llama-khaos-0.1-br-base) ou repo HF.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_ENEM_PARQUET,
        help="Caminho local do enem_challenge.parquet (baixa automaticamente se não existir).",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Limite de contexto (padrão: usa max_position_embeddings do modelo).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Opcional: limita quantidade de questões (útil para smoke test rápido).",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Dispositivo ('cuda' ou 'cpu').")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/eval/enem_0shot.json"),
        help="Arquivo JSON para salvar o relatório completo.",
    )
    args = parser.parse_args()

    print(f"=== Benchmark ENEM Challenge (0-shot) ===\n  Modelo: {args.model_dir}\n")
    res = evaluate_enem_0shot(
        model_path=args.model_dir,
        parquet_path=args.parquet,
        max_seq_len=args.max_seq_len,
        max_questions=args.max_questions,
        device=args.device,
        output_json=args.output_json,
    )
    print(
        f"\n=== Resultado Final ({res['num_questions']} questões | {res['elapsed_seconds']}s) ===\n"
        f"  Chute cego (5 alternativas):        {res['random_baseline_pct']:.2f}%\n"
        f"  Baseline 'sempre a mais longa':     {res['longest_choice_baseline_pct']:.2f}%\n"
        f"  Acurácia bruta (`acc`):             {res['acc']:.2f}%\n"
        f"  Acurácia norm (`acc_norm`):         "
        f"{res['acc_norm']:.2f}% ± {res['acc_norm_se']:.2f}%\n"
        f"  Acurácia PMI (`acc_pmi`, s/ viés):  "
        f"{res['acc_pmi']:.2f}% ± {res['acc_pmi_se']:.2f}%\n"
        f"  Acurácia letra (`acc_letter` A..E): "
        f"{res['acc_letter']:.2f}% ± {res['acc_letter_se']:.2f}%\n"
        f"  Truncadas (> {res['max_seq_len']} tok):           "
        f"{res['truncated_questions']} ({res['truncated_pct']:.2f}%)\n"
        f"  Relatório salvo em:                 {args.output_json}"
    )


if __name__ == "__main__":
    main()
