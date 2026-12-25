# 19 — Etapa 4 (Peça 7): `model.py` — O `llama-khaos-0.1-br` completo (`100.685.568` params)

> **Por que este capítulo existe?** Chegou a hora de juntar todas as peças construídas até aqui em um único "painel de montagem" legível — e **provar com testes reais** que a contagem de parâmetros bate até a última unidade, que a GPU roda `forward + backward` em `bf16` e que nossos logits batem **1:1 com o `LlamaForCausalLM` oficial do Hugging Face**!

Arquivo criado: [`src/llama_khaos/model/model.py`](../src/llama_khaos/model/model.py)
Testes unitários: [`tests/test_model.py`](../tests/test_model.py)

---

## 1. A montagem geral (exatamente igual ao desenho ASCII do cap. 02!)

Em `model.py`, separamos o modelo em duas classes limpas para casar **1:1** com o padrão Hugging Face:

1. **`LlamaBackbone` (guardado como `self.model`):**
   - `embed_tokens` (`16.384 × 768`) — transforma cada ID inteiro em um vetor de `768` números
   - `layers` — `nn.ModuleList` com **`14` × `LlamaBlock`** (Peça 6)
   - `norm` — `RMSNorm` final (Peça 2)
   - `rope_cos` e `rope_sin` — tabelas fixas de RoPE (Peça 3) registradas como *buffers* não persistentes (`persistent=False`: vão junto para a GPU no `.to("cuda")`, mas não poluem os pesos salvos!)
2. **`LlamaForCausalLM`:**
   - `self.model = LlamaBackbone(config)`
   - `self.lm_head` (`768 → 16.384`, sem bias) — transforma os vetores finais em logits sobre todo o vocabulário
   - **Weight tying:** `self.lm_head.weight = self.model.embed_tokens.weight` — entrada e saída compartilham **exatamente a mesma matriz na memória**!

```text
  input_ids [B, T]
     │
     ▼  model.embed_tokens        (16.384 × 768)   ◄──┐
  [B, T, 768]                                         │ mesmos pesos
     │                                                │ (weight tying)
     ▼  model.layers[0..13]       (14 × LlamaBlock)   │
  [B, T, 768]                                         │
     │                                                │
     ▼  model.norm                (RMSNorm final)     │
  [B, T, 768]                                         │
     │                                                │
     ▼  lm_head                   (768 -> 16.384)  ───┘
  logits [B, T, 16.384]
```

---

## 2. Três detalhes importantes dentro do `model.py`

1. **Inicialização dos pesos (`_init_weights` e `_scale_residual_projections`):**
   Pesos lineares e embeddings começam com números aleatórios pequenos (`normal(0, 0.02)`). Nas saídas das conexões residuais (`o_proj` e `down_proj`), reduzimos um pouco mais a escala (`0.02 / √(2 × 14)`) para que, somando 14 blocos no início do treino, o sinal não comece grande demais.
2. **Cálculo da `loss` já preparado para Pré-treino e SFT:**
   Quando passamos `targets`, o `forward()` calcula `F.cross_entropy(..., ignore_index=-100)`.
   - No **pré-treinamento**, todos os tokens entram na conta.
   - No **SFT** (Etapa 7), bastará marcar os tokens do prompt com `-100` — e o modelo calcula a *loss* **apenas na resposta**, sem mudar nada no `model.py`!
3. **Teste de sanidade da *loss* inicial:**
   Antes de treinar, um modelo aleatório chuta qualquer um dos `16.384` tokens com probabilidade parecida (`1 / 16.384`). A *cross-entropy* teórica de um chute cego é **`ln(16.384) ≈ 9,704`** — e validamos nos testes que nosso modelo recém-criado nasce exatamente nessa faixa!

---

## 3. A prova mais importante: paridade 1:1 com o Hugging Face!

Em [`tests/test_model.py`](../tests/test_model.py), fazemos o teste definitivo de compatibilidade para a futura exportação **GGUF (`llama.cpp`)**:

1. Criamos o nosso `LlamaForCausalLM` em PyTorch puro.
2. Instanciamos o **`transformers.LlamaForCausalLM`** oficial do Hugging Face com `config.to_hf_config_dict()`.
3. Carregamos o nosso `state_dict()` **direto** no modelo do Hugging Face com `strict=True` (zero chaves faltando, zero chaves sobrando!).
4. Passamos os mesmos `input_ids` pelos dois modelos e verificamos que **os logits de saída são numericamente idênticos!**

Além disso, validamos:
- **Contagem exata:** `model.count_parameters() == 100.685.568`!
- **Smoke test na RTX 5060 Ti:** `forward + backward` completos em `bf16` no modelo de `100,7M`, sem nenhum NaN!

> **Em resumo (1 frase):** o `model.py` monta o `llama-khaos-0.1-br` completo (`100.685.568` parâmetros) ligando `embed_tokens`, `14` blocos Transformer, `RMSNorm` final e `lm_head` compartilhado — com paridade numérica exata (1:1) com o `LlamaForCausalLM` oficial do Hugging Face.

---

**E agora?** **Etapa 4 concluída!** Temos dados tokenizados (`2,215B` tokens em `uint16`) **e** o modelo Llama completo (`100,7M`) validado na GPU. Chegou a hora mais esperada: a **Etapa 5 — Loop de pré-treinamento** (AdamW, warmup + cosine decay, gradient accumulation, checkpointing e ver a *loss* caindo de `~9,70` em português real!).

[← 18 — Peça 6: `block.py`](18-peca-6-block.md) · [Índice](index.md) · **Próximo:** [20 — Etapa 5 (Parte 1): `train/config.py` →](20-treino-1-config.md)
