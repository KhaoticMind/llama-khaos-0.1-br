# 03 — A conta dos ~100M parâmetros

> **Por que este capítulo existe?** Agora que o desenho da máquina está na sua frente, podemos abrir cada caixinha e fazer a conta exata de **onde moram os ~100 milhões de parâmetros** — e entender por que escolhemos esses números.

---

## 1. As 4 caixas que guardam pesos treináveis

No padrão Llama, todos os parâmetros se dividem em 4 lugares:

1. **Embedding (`embed_tokens`):** tabela `[vocab_size, d_model]`.
   - O `lm_head` (saída) tem o mesmo tamanho. Usando ***weight tying***, compartilhamos a mesma matriz entre entrada e saída — economizando milhões de parâmetros em um modelo pequeno.
2. **Atenção com GQA (`q_proj`, `k_proj`, `v_proj`, `o_proj`):**
   - Com *Grouped-Query Attention* (GQA), há mais cabeças de **Query** (`H_q`) do que de **Key/Value** (`H_kv`).
   - Cada cabeça tem dimensão `head_dim = d_model / H_q`.
   - Pesos por bloco: `2 * (d_model * H_q * head_dim) + 2 * (d_model * H_kv * head_dim)`.
3. **MLP com SwiGLU (`gate_proj`, `up_proj`, `down_proj`):**
   - Em vez de 2 matrizes (MLP clássico), o SwiGLU usa **3 matrizes** entre `d_model` e `intermediate_size`.
   - É aqui que mora a **maior fatia do modelo**.
   - Pesos por bloco: `3 * (d_model * intermediate_size)`.
4. **RMSNorm:** apenas 1 vetor de escala de tamanho `d_model` por normalização (menos de 0,03% do total).

*(O **RoPE** não entra na conta: não tem pesos treináveis — é apenas uma rotação trigonométrica aplicada a Q e K.)*

---

## 2. Configuração do `llama-khaos-0.1-br`

| Hiperparâmetro | Valor | Papel |
| :--- | :---: | :--- |
| `vocab_size` | `16.384` | Vocabulário BPE nativo em pt-BR (enxuto!) |
| `hidden_size` (`d_model`) | `768` | Largura do vetor de cada token |
| `num_layers` | `14` | Quantidade de blocos Transformer |
| `num_attention_heads` (`H_q`) | `12` | Cabeças de consulta (`head_dim = 64`) |
| `num_key_value_heads` (`H_kv`) | `4` | Cabeças de chave/valor (GQA 3:1) |
| `intermediate_size` | `2.048` | Largura interna do SwiGLU (~2,67 × `d_model`) |
| `tie_word_embeddings` | `True` | Compartilha `embed_tokens` e `lm_head` |

### Conta exata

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

---

## 3. O que esses números nos ensinam

- **~66%** dos pesos do modelo inteiro ficam no **MLP (SwiGLU)** (`≈ 66,1M`).
- **~22%** ficam na **Atenção (GQA)** (`≈ 22,0M`).
- **~12,5%** ficam no **Embedding** (`≈ 12,6M`) — por isso um vocabulário enxuto (`16k` em vez de `128k`) libera mais capacidade para as camadas "pensarem".
- Em **`bf16`** (2 bytes por parâmetro), os pesos do modelo ocupam só **~201 MB** na RTX 5060 Ti (16 GB VRAM), deixando bastante folga para ativações, gradientes e otimizador AdamW.

---

**E agora?** Os *pesos* estão dimensionados. Falta entender as *dimensões dos dados* que passam por dentro dessas caixas durante o treino: o que são **`batch`**, **`seq_len`** e por que `16k` de contexto não é uma boa ideia para começar.

[← 02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md) · [Índice](index.md) · **Próximo:** [04 — `batch`, `seq_len` e o fluxo de shapes →](04-batch-seq-len-e-shapes.md)
