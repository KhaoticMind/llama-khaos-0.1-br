"""Teste unitário rápido do avaliador ENEM 0-shot (100% CPU, sem rede)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llama_khaos.eval.enem import evaluate_enem_0shot
from llama_khaos.export.to_hf import export_checkpoint_to_hf
from llama_khaos.model import LlamaConfig, LlamaForCausalLM
from llama_khaos.tokenizer.train_bpe import SPECIAL_TOKENS


def _make_tiny_tokenizer(tmp_path: Path) -> tuple[Tokenizer, Path]:
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(["Qual é a capital do Brasil? Brasília.\n"], trainer=trainer)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return tok, tok_path


def test_evaluate_enem_0shot_runs_end_to_end_on_tiny_hf_model(tmp_path: Path) -> None:
    """Valida pipeline completo do eval_enem em modelo minúsculo HF e parquet sintético."""
    tok, tok_path = _make_tiny_tokenizer(tmp_path)
    cfg = LlamaConfig(
        vocab_size=tok.get_vocab_size(),
        max_position_embeddings=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    ckpt_path = tmp_path / "tiny.pt"
    torch.save(
        {
            "step": 1,
            "model_config": cfg.to_hf_config_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    hf_dir = export_checkpoint_to_hf(ckpt_path, tok_path, tmp_path / "hf_tiny", dtype="fp32")

    pq_path = tmp_path / "toy_enem.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["2023_1", "2023_2", "2023_3"],
                "exam_year": ["2023", "2023", "2023"],
                "question": [
                    "Qual é a capital do Brasil?",
                    "Pergunta muito longa " * 40,  # testa truncamento pela esquerda
                    "Questão anulada",
                ],
                "choices": [
                    {"text": ["Brasília", "Curitiba", "Recife", "Belém", "Manaus"]},
                    {"text": ["A", "B", "C", "D", "E"]},
                    {"text": ["A", "B", "C", "D", "E"]},
                ],
                "answerKey": ["A", "B", "ANULADO"],
            }
        ),
        pq_path,
    )

    out_json = tmp_path / "enem.json"
    res = evaluate_enem_0shot(
        model_path=hf_dir,
        parquet_path=pq_path,
        device="cpu",
        output_json=out_json,
    )
    assert res["num_questions"] == 2  # a questão ANULADO foi ignorada!
    assert res["truncated_questions"] == 1  # a segunda questão passou de 64 tokens
    assert 0.0 <= res["acc"] <= 100.0
    assert 0.0 <= res["acc_norm"] <= 100.0
    assert 0.0 <= res["acc_pmi"] <= 100.0
    assert 0.0 <= res["acc_letter"] <= 100.0
    assert out_json.exists()
