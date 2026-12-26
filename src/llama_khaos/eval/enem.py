"""Avaliação 0-shot no ENEM Challenge (`eduagarcia/enem_challenge`) via log-likelihood.

Funciona com qualquer modelo causal no formato Hugging Face (`AutoModelForCausalLM`),
permitindo comparar de forma 100% justa:
- `llama-khaos-0.1-br` (Base) vs. `llama-khaos-0.1-br` (SFT), e
- modelos abertos de referência em pt-BR (independentemente do tokenizador!).

Métricas calculadas (padrão `lm-evaluation-harness`):
- `acc`:      escolhe a alternativa com maior soma de log-probabilidades.
- `acc_norm`: escolhe a alternativa com maior log-probabilidade dividida pelo número
              de caracteres (evita favorecer artificialmente alternativas muito curtas).
"""

from __future__ import annotations

import json
import math
import shutil
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ENEM_DATASET_REPO = "eduagarcia/enem_challenge"
ENEM_DATASET_REVISION = "e7e3c60c4ac4e628a07793f8ee26b5919022da0e"
ENEM_PARQUET_URL = (
    f"https://huggingface.co/datasets/{ENEM_DATASET_REPO}/resolve/"
    f"{ENEM_DATASET_REVISION}/data/train-00000-of-00001.parquet"
)
DEFAULT_ENEM_PARQUET = Path("data/raw/eval/enem_challenge.parquet")
VALID_KEYS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def download_enem_parquet(dest: Path = DEFAULT_ENEM_PARQUET) -> Path:
    """Baixa o parquet oficial do ENEM Challenge em revisão fixa, se ainda não existir."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    req = urllib.request.Request(ENEM_PARQUET_URL, headers={"User-Agent": "llama-khaos-0.1-br/0.1"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def _score_choices_loglikelihood(
    model: AutoModelForCausalLM,
    tokenizer,
    question: str,
    choices: list[str],
    max_seq_len: int,
    device: str,
) -> tuple[list[float], list[float], bool]:
    """Calcula `(logprob_sum, logprob_norm)` para cada alternativa da questão."""
    prompt = f"Questão: {question.strip()}\nResposta:"
    ctx_ids = tokenizer.encode(prompt, add_special_tokens=False)

    seqs: list[list[int]] = []
    cand_starts: list[int] = []
    cand_char_lens: list[int] = []
    truncated = False

    for raw_choice in choices:
        cand_text = " " + raw_choice.strip()
        cand_ids = tokenizer.encode(cand_text, add_special_tokens=False)
        if not cand_ids:
            cand_ids = [tokenizer.eos_token_id or 0]

        max_ctx = max(1, max_seq_len - len(cand_ids))
        used_ctx = ctx_ids
        if len(used_ctx) > max_ctx:
            # Truncagem pela esquerda: preserva o final do enunciado + alternativa inteira
            used_ctx = used_ctx[-max_ctx:]
            truncated = True

        full = (used_ctx + cand_ids)[:max_seq_len]
        start = max(1, len(full) - len(cand_ids))
        seqs.append(full)
        cand_starts.append(start)
        cand_char_lens.append(max(len(raw_choice.strip()), 1))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), fill_value=pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1

    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        # Deslocamento padrão causal: logits[t] prevê input_ids[t + 1]
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        target_ids = input_ids[:, 1:]
        token_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    raw_scores: list[float] = []
    norm_scores: list[float] = []
    for i, s in enumerate(seqs):
        start_pos = cand_starts[i] - 1  # deslocado em -1 por causa do shift causal
        end_pos = len(s) - 1
        total_lp = float(token_lp[i, start_pos:end_pos].sum().item())
        raw_scores.append(total_lp)
        norm_scores.append(total_lp / cand_char_lens[i])

    return raw_scores, norm_scores, truncated


def evaluate_enem_0shot(
    model_path: str | Path,
    parquet_path: Path = DEFAULT_ENEM_PARQUET,
    max_seq_len: int | None = None,
    max_questions: int | None = None,
    device: str = "cuda",
    output_json: Path | None = None,
) -> dict:
    """Executa avaliação 0-shot completa no ENEM Challenge e retorna o relatório."""
    parquet_path = download_enem_parquet(parquet_path)
    rows = pq.read_table(parquet_path).to_pylist()
    valid_rows = [r for r in rows if r.get("answerKey") in VALID_KEYS]
    if max_questions is not None:
        valid_rows = valid_rows[:max_questions]

    use_bf16 = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype).to(device)
    model.eval()

    model_max_ctx = int(getattr(model.config, "max_position_embeddings", 1024))
    ctx_limit = min(max_seq_len, model_max_ctx) if max_seq_len is not None else model_max_ctx

    correct_raw = 0
    correct_norm = 0
    truncated_questions = 0
    per_year: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "raw": 0, "norm": 0})

    t0 = time.perf_counter()
    for idx, row in enumerate(valid_rows, start=1):
        gold = VALID_KEYS[row["answerKey"]]
        choices = row["choices"]["text"]
        raw_s, norm_s, was_trunc = _score_choices_loglikelihood(
            model=model,
            tokenizer=tokenizer,
            question=row["question"],
            choices=choices,
            max_seq_len=ctx_limit,
            device=device,
        )
        pred_raw = int(max(range(len(raw_s)), key=lambda i: raw_s[i]))
        pred_norm = int(max(range(len(norm_s)), key=lambda i: norm_s[i]))

        year = str(row.get("exam_year", "unknown"))
        per_year[year]["n"] += 1
        if pred_raw == gold:
            correct_raw += 1
            per_year[year]["raw"] += 1
        if pred_norm == gold:
            correct_norm += 1
            per_year[year]["norm"] += 1
        if was_trunc:
            truncated_questions += 1

        if idx % 200 == 0 or idx == len(valid_rows):
            dt = time.perf_counter() - t0
            print(
                f"  [{idx:4d}/{len(valid_rows)}] "
                f"acc={correct_raw / idx * 100:5.2f}% | "
                f"acc_norm={correct_norm / idx * 100:5.2f}% | {dt:5.1f}s"
            )

    elapsed = time.perf_counter() - t0
    n = len(valid_rows)
    acc = correct_raw / max(n, 1)
    acc_norm = correct_norm / max(n, 1)
    se_norm = math.sqrt(acc_norm * (1.0 - acc_norm) / max(n, 1))

    result = {
        "benchmark": "enem_challenge_0shot",
        "dataset_repo": ENEM_DATASET_REPO,
        "dataset_revision": ENEM_DATASET_REVISION,
        "model": str(model_path),
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "max_seq_len": ctx_limit,
        "num_questions": n,
        "truncated_questions": truncated_questions,
        "truncated_pct": round(truncated_questions / max(n, 1) * 100, 2),
        "random_baseline_pct": 20.0,
        "acc": round(acc * 100, 2),
        "acc_norm": round(acc_norm * 100, 2),
        "acc_norm_se": round(se_norm * 100, 2),
        "elapsed_seconds": round(elapsed, 2),
        "per_year": {
            y: {
                "n": d["n"],
                "acc": round(d["raw"] / d["n"] * 100, 2),
                "acc_norm": round(d["norm"] / d["n"] * 100, 2),
            }
            for y, d in sorted(per_year.items())
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result
