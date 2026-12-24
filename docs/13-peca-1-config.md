# 13 — Etapa 4 (Peça 1): `config.py` — A ficha técnica do modelo

> **Por que este capítulo existe?** Antes de escrever qualquer camada neural em PyTorch, precisamos centralizar todos os números que definem o **`llama-khaos-0.1-br`** em um único lugar imutável, validado e compatível com Hugging Face / `llama.cpp`.

Arquivo criado: [`src/llama_khaos/model/config.py`](../src/llama_khaos/model/config.py)
Testes unitários: [`tests/test_model_config.py`](../tests/test_model_config.py)

---

## 1. Por que usar os nomes exatos do Hugging Face?

Em vez de inventar nomes próprios como `n_embd` ou `d_model`, usamos os nomes oficiais do **`LlamaConfig`** do Hugging Face (`hidden_size`, `num_hidden_layers`, `max_position_embeddings`, etc.).

Motivo prático: na **Etapa 8**, quando exportarmos o modelo treinado para **`LlamaForCausalLM`** e convertermos para **GGUF** no `llama.cpp`, o método `to_hf_config_dict()` já devolve o `config.json` pronto, sem precisar traduzir nomes!

---

## 2. Cada campo explicado

| Campo | Valor padrão | Para que serve |
| :--- | :---: | :--- |
| `vocab_size` | `16.384` | Quantidade de tokens do nosso BPE nativo em pt-BR (Etapa 2). |
| `max_position_embeddings` | `1.024` | Nossa janela máxima de contexto (`max_seq_len`). |
| `hidden_size` | `768` | Largura do vetor interno de cada token (*residual stream*). |
| `intermediate_size` | `2.048` | Largura interna do MLP SwiGLU (~2,67 × `hidden_size`). |
| `num_hidden_layers` | `14` | Quantos blocos Transformer empilhamos. |
| `num_attention_heads` | `12` | Quantas cabeças de Query (`Q`). Cada uma tem `head_dim = 768 / 12 = 64`. |
| `num_key_value_heads` | `4` | Quantas cabeças de Key/Value (`K/V`) no GQA (`12 / 4 = 3` cabeças `Q` por `K/V`). |
| `rms_norm_eps` | `1e-5` | Um número minúsculo (`0,00001`) somado dentro da raiz do `RMSNorm` só para **nunca dividir por zero**. |
| `rope_theta` | `10.000,0` | A base de frequência dos "ponteiros de relógio" do RoPE (valor clássico do Llama). |
| `tie_word_embeddings` | `True` | Compartilha a mesma matriz de pesos entre `embed_tokens` e `lm_head`. |

---

## 3. Proteções automáticas (`__post_init__`)

Logo ao criar uma `LlamaConfig`, o código valida 3 regras que **precisam** ser verdadeiras para a arquitetura funcionar:

1. `hidden_size` precisa ser divisível por `num_attention_heads` (senão `head_dim` não seria inteiro).
2. `num_attention_heads` precisa ser múltiplo de `num_key_value_heads` (senão não dá para agrupar cabeças `Q` igualmente sobre `K/V`).
3. `head_dim` precisa ser **par** (porque o **RoPE** gira dimensões em pares `(x, y)`!).

Além disso, o método `expected_num_parameters()` calcula a contagem teórica exata (**`100.685.568`**). Quando terminarmos o `model.py` (Peça 7), vamos testar se a contagem real de pesos no PyTorch bate **até a última unidade** com esse número!

---

**E agora?** Com a ficha técnica pronta e testada, vamos escrever a **Peça 2: `rmsnorm.py`** — a nossa primeira camada neural real em PyTorch puro (~15 linhas!).

[← 12 — As 4 peças modernas do Llama](12-pecas-do-llama.md) · [Índice](index.md) · **Próximo:** [14 — Peça 2: `rmsnorm.py` →](14-peca-2-rmsnorm.md)
