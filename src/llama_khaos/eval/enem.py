"""Avaliação 0-shot no ENEM Challenge (`eduagarcia/enem_challenge`) com 4 métricas.

Funciona com qualquer modelo causal no formato Hugging Face (`AutoModelForCausalLM`),
permitindo comparar de forma 100% justa Base vs. SFT e modelos externos em pt-BR:

- `acc`:        maior soma bruta `log P(alt | pergunta)` (tende a favorecer alternativas curtas).
- `acc_norm`:   `log P(alt | pergunta) / len(chars)` (padrão `lm-eval`, pode sofrer viés de
                comprimento quando alternativas corretas são sistematicamente mais longas).
- `acc_pmi`:    `log P(alt | pergunta) - log P(alt | "Resposta:")` (Pointwise Mutual Information:
                cancela o viés de tamanho/fluência prévia da alternativa!).
- `acc_letter`: formato prova real (enunciado + opções A..E juntas), comparando apenas a
                probabilidade do próximo token entre `" A"`, `" B"`, `" C"`, `" D"`, `" E"`.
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
LETTERS = ("A", "B", "C", "D", "E")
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


def _batch_logprobs(
    model: AutoModelForCausalLM,
    seqs: list[list[int]],
    cand_starts: list[int],
    pad_id: int,
    device: str,
) -> list[float]:
    """Calcula a soma de `log P(token)` no trecho `[start, end)` para cada sequência do lote."""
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
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        target_ids = input_ids[:, 1:]
        token_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    totals: list[float] = []
    for i, s in enumerate(seqs):
        start_pos = cand_starts[i] - 1
        end_pos = len(s) - 1
        totals.append(float(token_lp[i, start_pos:end_pos].sum().item()))
    return totals


def _score_question(
    model: AutoModelForCausalLM,
    tokenizer,
    question: str,
    choices: list[str],
    max_seq_len: int,
    device: str,
) -> tuple[list[float], list[float], list[float], list[float], bool]:
    """Retorna `(raw_scores, norm_scores, pmi_scores, letter_scores, was_truncated)`."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prompt_ctx = f"Questão: {question.strip()}\nResposta:"
    ctx_ids = tokenizer.encode(prompt_ctx, add_special_tokens=False)
    prior_ids = tokenizer.encode("Resposta:", add_special_tokens=False)

    seqs_ctx: list[list[int]] = []
    starts_ctx: list[int] = []
    seqs_prior: list[list[int]] = []
    starts_prior: list[int] = []
    char_lens: list[int] = []
    truncated = False

    for raw_choice in choices:
        cand_ids = tokenizer.encode(" " + raw_choice.strip(), add_special_tokens=False)
        if not cand_ids:
            cand_ids = [tokenizer.eos_token_id or 0]

        max_ctx = max(1, max_seq_len - len(cand_ids))
        used_ctx = ctx_ids
        if len(used_ctx) > max_ctx:
            used_ctx = used_ctx[-max_ctx:]
            truncated = True

        full_ctx = (used_ctx + cand_ids)[:max_seq_len]
        seqs_ctx.append(full_ctx)
        starts_ctx.append(max(1, len(full_ctx) - len(cand_ids)))

        full_prior = (prior_ids + cand_ids)[:max_seq_len]
        seqs_prior.append(full_prior)
        starts_prior.append(max(1, len(full_prior) - len(cand_ids)))
        char_lens.append(max(len(raw_choice.strip()), 1))

    # 1) Avalia `log P(alt | pergunta)` e `log P(alt | "Resposta:")` no mesmo lote (10 seqs)
    all_totals = _batch_logprobs(
        model, seqs_ctx + seqs_prior, starts_ctx + starts_prior, pad_id=pad_id, device=device
    )
    raw_scores = all_totals[: len(choices)]
    prior_scores = all_totals[len(choices) :]
    norm_scores = [r / c for r, c in zip(raw_scores, char_lens, strict=True)]
    pmi_scores = [r - p for r, p in zip(raw_scores, prior_scores, strict=True)]

    # 2) Formato prova real (`acc_letter`): mostra A..E juntas e mede P(letra) no último token
    opts_block = "\n".join(f"{LETTERS[i]}) {c.strip()}" for i, c in enumerate(choices))
    mc_prompt = f"Questão: {question.strip()}\n{opts_block}\nResposta:"
    mc_ids = tokenizer.encode(mc_prompt, add_special_tokens=False)
    if len(mc_ids) > max_seq_len - 1:
        mc_ids = mc_ids[-(max_seq_len - 1) :]

    letter_seqs: list[list[int]] = []
    letter_starts: list[int] = []
    for letter in LETTERS:
        l_ids = tokenizer.encode(" " + letter, add_special_tokens=False)
        if not l_ids:
            l_ids = tokenizer.encode(letter, add_special_tokens=False)
        seq = (mc_ids + l_ids)[:max_seq_len]
        letter_seqs.append(seq)
        letter_starts.append(max(1, len(seq) - len(l_ids)))

    letter_scores = _batch_logprobs(
        model, letter_seqs, letter_starts, pad_id=pad_id, device=device
    )
    return raw_scores, norm_scores, pmi_scores, letter_scores, truncated


def evaluate_enem_0shot(
    model_path: str | Path,
    parquet_path: Path = DEFAULT_ENEM_PARQUET,
    max_seq_len: int | None = None,
    max_questions: int | None = None,
    device: str = "cuda",
    output_json: Path | None = None,
) -> dict:
    """Executa avaliação 0-shot completa no ENEM Challenge (acc, acc_norm, acc_pmi, acc_letter)."""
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
    correct_pmi = 0
    correct_letter = 0
    longest_hits = 0
    truncated_questions = 0
    per_year: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "raw": 0, "norm": 0, "pmi": 0, "letter": 0}
    )

    t0 = time.perf_counter()
    for idx, row in enumerate(valid_rows, start=1):
        gold = VALID_KEYS[row["answerKey"]]
        choices = row["choices"]["text"]
        lens = [len(c.strip()) for c in choices]
        if lens[gold] == max(lens):
            longest_hits += 1

        raw_s, norm_s, pmi_s, letter_s, was_trunc = _score_question(
            model=model,
            tokenizer=tokenizer,
            question=row["question"],
            choices=choices,
            max_seq_len=ctx_limit,
            device=device,
        )
        pred_raw = int(max(range(len(raw_s)), key=lambda i: raw_s[i]))
        pred_norm = int(max(range(len(norm_s)), key=lambda i: norm_s[i]))
        pred_pmi = int(max(range(len(pmi_s)), key=lambda i: pmi_s[i]))
        pred_letter = int(max(range(len(letter_s)), key=lambda i: letter_s[i]))

        year = str(row.get("exam_year", "unknown"))
        per_year[year]["n"] += 1
        if pred_raw == gold:
            correct_raw += 1
            per_year[year]["raw"] += 1
        if pred_norm == gold:
            correct_norm += 1
            per_year[year]["norm"] += 1
        if pred_pmi == gold:
            correct_pmi += 1
            per_year[year]["pmi"] += 1
        if pred_letter == gold:
            correct_letter += 1
            per_year[year]["letter"] += 1
        if was_trunc:
            truncated_questions += 1

        if idx % 200 == 0 or idx == len(valid_rows):
            dt = time.perf_counter() - t0
            print(
                f"  [{idx:4d}/{len(valid_rows)}] "
                f"acc={correct_raw / idx * 100:5.2f}% | "
                f"norm={correct_norm / idx * 100:5.2f}% | "
                f"pmi={correct_pmi / idx * 100:5.2f}% | "
                f"letter={correct_letter / idx * 100:5.2f}% | {dt:5.1f}s"
            )

    elapsed = time.perf_counter() - t0
    n = len(valid_rows)
    acc = correct_raw / max(n, 1)
    acc_norm = correct_norm / max(n, 1)
    acc_pmi = correct_pmi / max(n, 1)
    acc_letter = correct_letter / max(n, 1)

    def _se(p: float) -> float:
        return round(math.sqrt(p * (1.0 - p) / max(n, 1)) * 100, 2)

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
        "longest_choice_baseline_pct": round(longest_hits / max(n, 1) * 100, 2),
        "acc": round(acc * 100, 2),
        "acc_norm": round(acc_norm * 100, 2),
        "acc_norm_se": _se(acc_norm),
        "acc_pmi": round(acc_pmi * 100, 2),
        "acc_pmi_se": _se(acc_pmi),
        "acc_letter": round(acc_letter * 100, 2),
        "acc_letter_se": _se(acc_letter),
        "elapsed_seconds": round(elapsed, 2),
        "per_year": {
            y: {
                "n": d["n"],
                "acc": round(d["raw"] / d["n"] * 100, 2),
                "acc_norm": round(d["norm"] / d["n"] * 100, 2),
                "acc_pmi": round(d["pmi"] / d["n"] * 100, 2),
                "acc_letter": round(d["letter"] / d["n"] * 100, 2),
            }
            for y, d in sorted(per_year.items())
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result
