"""Testes unitários do pipeline SFT (100% CPU — sem usar VRAM)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llama_khaos.model import LlamaConfig, LlamaForCausalLM
from llama_khaos.sft.dataset import collate_sft_batch, load_sft_examples
from llama_khaos.sft.format import IGNORE_INDEX, encode_chat_example
from llama_khaos.sft.trainer import SFTConfig, run_sft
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
    tok.train_from_iterator(
        ["Qual é a capital do Brasil? A capital do Brasil é Brasília.\n"], trainer=trainer
    )
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return tok, tok_path


def test_encode_chat_masks_prompt_and_supervises_only_assistant(tmp_path: Path) -> None:
    tok, _ = _make_tiny_tokenizer(tmp_path)
    messages = [
        {"role": "system", "content": "Você é um assistente útil."},
        {"role": "user", "content": "Qual é a capital do Brasil?"},
        {"role": "assistant", "content": "Brasília."},
    ]
    encoded = encode_chat_example(messages, tok, max_seq_len=256)
    assert encoded is not None
    input_ids, targets = encoded
    assert len(input_ids) == len(targets)

    # Todos os tokens antes da resposta do assistente precisam ser IGNORE_INDEX (-100)
    supervised_ids = [t for t in targets if t != IGNORE_INDEX]
    assert len(supervised_ids) > 0
    assert IGNORE_INDEX in targets

    # Decodificando apenas os tokens supervisionados, deve aparecer a resposta ("Brasília.")
    decoded_supervised = tok.decode(supervised_ids, skip_special_tokens=True).strip()
    assert decoded_supervised == "Brasília."

    # O token `<|end|>` do assistente precisa estar supervisionado para ensinar a parar!
    end_id = tok.token_to_id("<|end|>")
    assert end_id in supervised_ids


def test_encode_chat_drops_conversations_exceeding_max_seq_len(tmp_path: Path) -> None:
    tok, _ = _make_tiny_tokenizer(tmp_path)
    messages = [
        {"role": "user", "content": "Pergunta longa " * 30},
        {"role": "assistant", "content": "Resposta longa " * 30},
    ]
    assert encode_chat_example(messages, tok, max_seq_len=32) is None


def test_collate_sft_batch_uses_dynamic_padding_with_ignore_index(tmp_path: Path) -> None:
    tok, _ = _make_tiny_tokenizer(tmp_path)
    pad_id = tok.token_to_id("<|pad|>")
    assert pad_id is not None

    short_ex = ([1, 2, 3], [-100, 20, 30])
    long_ex = ([1, 2, 3, 4, 5], [-100, -100, 20, 30, 40])
    x, y = collate_sft_batch([short_ex, long_ex], pad_id=pad_id, device="cpu")

    assert x.shape == (2, 5)
    assert y.shape == (2, 5)
    assert x[0, 3:].tolist() == [pad_id, pad_id]
    assert y[0, 3:].tolist() == [IGNORE_INDEX, IGNORE_INDEX]


def test_end_to_end_cpu_sft_filters_score_and_trains_from_base_checkpoint(tmp_path: Path) -> None:
    tok, tok_path = _make_tiny_tokenizer(tmp_path)

    # Cria parquet SFT de teste com 1 exemplo nota baixa (filtrado!) e 8 nota >= 4
    rows_messages = [
        [{"role": "user", "content": "Ruim"}, {"role": "assistant", "content": "Ignorar"}]
    ] + [
        [
            {"role": "user", "content": "Qual é a capital do Brasil?"},
            {"role": "assistant", "content": "Brasília."},
        ]
        for _ in range(8)
    ]
    scores = [2] + [5] * 8
    pq_path = tmp_path / "toy_sft.parquet"
    pq.write_table(
        pa.table({"messages": rows_messages, "instruct_int_score": scores}),
        pq_path,
    )

    loaded = load_sft_examples([pq_path], tok, max_seq_len=128, min_instruct_score=4)
    assert len(loaded) == 8  # o exemplo nota 2 foi filtrado!

    # Salva um checkpoint "base" minúsculo
    model_cfg = LlamaConfig(
        vocab_size=tok.get_vocab_size(),
        max_position_embeddings=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base_model = LlamaForCausalLM(model_cfg)
    base_ckpt = tmp_path / "base.pt"
    torch.save(
        {
            "step": 100,
            "model_config": model_cfg.to_hf_config_dict(),
            "model_state_dict": base_model.state_dict(),
        },
        base_ckpt,
    )

    sft_out = tmp_path / "sft_ckpt"
    sft_cfg = SFTConfig(
        base_checkpoint=base_ckpt,
        sft_parquets=[pq_path],
        tokenizer_path=tok_path,
        output_dir=sft_out,
        max_seq_len=128,
        min_instruct_score=4,
        val_ratio=0.25,
        epochs=3,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_lr=5e-3,
        min_lr=1e-3,
        log_interval=3,
        eval_interval=3,
        device="cpu",
        use_bf16=False,
    )
    res = run_sft(sft_cfg)
    assert res["final_step"] > 0
    assert (sft_out / "best.pt").exists()
    assert (sft_out / "latest.pt").exists()
