"""Testes unitários da Peça 7: `LlamaForCausalLM` (modelo completo + paridade HF)."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import LlamaConfig as HFLlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM

from llama_khaos.model import LlamaConfig, LlamaForCausalLM


def test_full_model_exact_100m_parameter_count_and_weight_tying() -> None:
    cfg = LlamaConfig()
    model = LlamaForCausalLM(cfg)

    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.count_parameters() == cfg.expected_num_parameters() == 100_685_568


def test_forward_shapes_and_initial_random_loss() -> None:
    torch.manual_seed(0)
    cfg = LlamaConfig()
    model = LlamaForCausalLM(cfg)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 32))
    targets = torch.randint(0, cfg.vocab_size, (2, 32))

    logits, loss = model(input_ids, targets=targets)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert loss is not None

    # Chute uniforme sobre 16.384 tokens tem cross-entropy teórico ~ ln(16.384) ≈ 9.704
    expected_random_loss = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_random_loss) < 0.35


def test_exact_numerical_parity_with_huggingface_llama() -> None:
    """Prova 1:1 que nossos pesos e logits batem exatamente com `transformers.LlamaForCausalLM`."""
    torch.manual_seed(42)
    # Usa uma config menor para rodar em milissegundos com exatamente a mesma arquitetura!
    cfg = LlamaConfig(
        vocab_size=256,
        max_position_embeddings=64,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    ours = LlamaForCausalLM(cfg).eval()

    hf_cfg = HFLlamaConfig(**cfg.to_hf_config_dict())
    hf_model = HFLlamaForCausalLM(hf_cfg).eval()

    # Carrega o nosso state_dict DIRETO no modelo oficial do Hugging Face (strict=True!)
    missing, unexpected = hf_model.load_state_dict(ours.state_dict(), strict=True)
    assert missing == []
    assert unexpected == []

    input_ids = torch.randint(0, cfg.vocab_size, (2, 20))
    with torch.no_grad():
        our_logits, _ = ours(input_ids)
        hf_logits = hf_model(input_ids).logits

    assert torch.allclose(our_logits, hf_logits, atol=1e-4, rtol=1e-4)


def test_generate_appends_new_tokens() -> None:
    cfg = LlamaConfig(
        vocab_size=128,
        max_position_embeddings=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    out = model.generate(prompt, max_new_tokens=7, temperature=0.0)
    assert out.shape == (1, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requer GPU CUDA")
def test_full_100m_model_gpu_bf16_forward_backward() -> None:
    """Smoke test real na RTX 5060 Ti: forward + backward em bf16 no modelo de 100,7M."""
    cfg = LlamaConfig()
    model = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)

    x = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")

    logits, loss = model(x, targets=y)
    assert logits.dtype == torch.bfloat16
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.model.embed_tokens.weight.grad).all()
