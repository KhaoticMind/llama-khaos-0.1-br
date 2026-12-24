# 02 — A conta dos ~100M parâmetros

Antes de escrever código, vale saber **exatamente onde os ~100 milhões de parâmetros moram** dentro de um modelo Llama.

## As peças que têm pesos (parâmetros treináveis)

No padrão Llama, os pesos se dividem em 4 lugares:

1. **Embedding de tokens (`embed_tokens`):** tabela `[vocab_size, d_model]`.
   - O `lm_head` (saída) tem o mesmo formato `[vocab_size, d_model]`.
   - Em modelos pequenos, é comum usar **weight tying** (compartilhar a mesma matriz entre entrada e saída) para economizar parâmetros e regularizar melhor o treino.
2. **Atenção com GQA (`q_proj`, `k_proj`, `v_proj`, `o_proj`):**
   - Com *Grouped-Query Attention* (GQA), há mais cabeças de **Query** (`H_q`) do que de **Key/Value** (`H_kv`).
   - Cada cabeça tem dimensão `head_dim = d_model / H_q`.
   - Pesos por bloco: `2 * (d_model * H_q * head_dim) + 2 * (d_model * H_kv * head_dim)`.
3. **MLP com SwiGLU (`gate_proj`, `up_proj`, `down_proj`):**
   - Diferente de um MLP clássico (2 matrizes), o SwiGLU usa **3 matrizes** entre `d_model` e `intermediate_size`.
   - É aqui que costuma morar a **maior fatia dos parâmetros** do modelo!
   - Pesos por bloco: `3 * (d_model * intermediate_size)`.
4. **RMSNorm:** apenas 1 vetor de escala de tamanho `d_model` por normalização (quase nada no total).

*(Nota: o **RoPE** não tem parâmetros treináveis — é apenas uma rotação trigonométrica aplicada a Q e K.)*

---

## Proposta exata para o `llama-khaos-0.1-br`

Usando um vocabulário enxuto e nativo em pt-BR (`16.384` tokens, múltiplo de 128) e *weight tying*:

| Hiperparâmetro | Valor proposto | Papel |
| :--- | :---: | :--- |
| `vocab_size` | `16.384` | Vocabulário BPE nativo em pt-BR |
| `hidden_size` (`d_model`) | `768` | Largura do vetor de cada token |
| `num_layers` | `14` | Quantidade de blocos Transformer |
| `num_attention_heads` (`H_q`) | `12` | Cabeças de consulta (`head_dim = 64`) |
| `num_key_value_heads` (`H_kv`) | `4` | Cabeças de chave/valor (GQA 3:1) |
| `intermediate_size` | `2.048` | Largura interna do SwiGLU (~2,67 × `d_model`) |
| `tie_word_embeddings` | `True` | Compartilha `embed_tokens` e `lm_head` |

### Conta exata de parâmetros

| Componente | Cálculo | Parâmetros | % do total |
| :--- | :--- | :---: | :---: |
| Embedding (+ `lm_head` compartilhado) | `16.384 × 768` | `12.582.912` | 12,5% |
| Atenção (por bloco) | `2×(768×768) + 2×(768×256)` | `1.572.864` | — |
| MLP SwiGLU (por bloco) | `3 × (768 × 2.048)` | `4.718.592` | — |
| RMSNorm (2 por bloco) | `2 × 768` | `1.536` | — |
| **1 bloco completo** | soma acima | **`6.292.992`** | — |
| **14 blocos** | `14 × 6.292.992` | **`88.101.888`** | 87,5% |
| RMSNorm final | `768` | `768` | <0,01% |
| **TOTAL** | — | **`100.685.568`** | **100%** |

~**100,7M parâmetros** — praticamente cravado no nosso alvo de `0.1B`!

### O que essa tabela nos ensina
- **~66%** dos pesos do modelo inteiro ficam no **MLP (SwiGLU)** (`14 × 4.72M ≈ 66.1M`).
- **~22%** ficam na **Atenção** (`14 × 1.57M ≈ 22.0M`).
- **~12,5%** ficam no **Embedding** (`12.6M`) — por isso um vocabulário enxuto (`16k` em vez de `128k`) libera mais parâmetros para as camadas pensarem em um modelo de 100M.
- Em **`bf16`** (2 bytes por parâmetro), o modelo sozinho ocupa apenas **~201 MB** na VRAM da RTX 5060 Ti (16 GB), deixando muita folga para ativações, gradientes, otimizador AdamW e lotes maiores.

---

Voltar para o [Índice](../index.md) · Anterior: [01 — O que é um LLM (revisão rápida)](01-o-que-e-um-llm.md) · Próximo: [03 — Arquitetura em ASCII](03-arquitetura-em-ascii.md)
