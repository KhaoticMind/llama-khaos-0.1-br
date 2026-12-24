"""Testes unitários da Peça 1: `LlamaConfig`."""

from __future__ import annotations

import pytest

from llama_khaos.model.config import LlamaConfig


def test_default_config_matches_100m_budget() -> None:
    cfg = LlamaConfig()
    assert cfg.head_dim == 64
    assert cfg.num_kv_groups == 3
    assert cfg.expected_num_parameters() == 100_685_568


def test_untied_embeddings_adds_lm_head_params() -> None:
    tied = LlamaConfig(tie_word_embeddings=True)
    untied = LlamaConfig(tie_word_embeddings=False)
    assert untied.expected_num_parameters() - tied.expected_num_parameters() == 16_384 * 768


def test_invalid_head_dimensions_raise() -> None:
    with pytest.raises(ValueError, match="divisível"):
        LlamaConfig(hidden_size=770, num_attention_heads=12)

    with pytest.raises(ValueError, match="múltiplo"):
        LlamaConfig(num_attention_heads=12, num_key_value_heads=5)


def test_hf_config_dict_has_llama_fields() -> None:
    hf = LlamaConfig().to_hf_config_dict()
    assert hf["model_type"] == "llama"
    assert hf["architectures"] == ["LlamaForCausalLM"]
    assert hf["hidden_act"] == "silu"
    assert hf["attention_bias"] is False
    assert hf["mlp_bias"] is False
