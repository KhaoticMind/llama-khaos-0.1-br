# 18 — Etapa 4 (Peça 6): `block.py` — Montando 1 Bloco Transformer completo

> **Por que este capítulo existe?** Já construímos e testamos cada engrenagem isolada (`config`, `RMSNorm`, `RoPE`, `LlamaAttention` e `LlamaMLP`). Agora vamos **juntar tudo** em um único módulo limpo — o bloco que será repetido **`14` vezes** dentro do `llama-khaos-0.1-br`!

Arquivo criado: [`src/llama_khaos/model/block.py`](../src/llama_khaos/model/block.py)
Testes unitários: [`tests/test_block.py`](../tests/test_block.py)

---

## 1. O bloco inteiro cabe em 2 linhas de código!

Olhando para o desenho do Bloco Transformer em [02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md), o `forward()` do `LlamaBlock` é literalmente a tradução direta daquele diagrama:

```python
x = x + self.self_attn(self.input_layernorm(x), cos, sin)
x = x + self.mlp(self.post_attention_layernorm(x))
```

Visualmente:

```text
  x  [batch, seq_len, 768]
  │
  ├───────────────────────────────┐  (autoestrada residual 1)
  ▼                               │
  input_layernorm (RMSNorm)       │
  │                               │
  ▼                               │
  self_attn (LlamaAttention)      │
  │                               │
  ▼                               │
  (+) ◄───────────────────────────┘  x = x + atenção(norm(x))
  │
  ├───────────────────────────────┐  (autoestrada residual 2)
  ▼                               │
  post_attention_layernorm        │
  │                               │
  ▼                               │
  mlp (LlamaMLP / SwiGLU)         │
  │                               │
  ▼                               │
  (+) ◄───────────────────────────┘  x = x + mlp(norm(x))
  │
  ▼
  saída do bloco [batch, seq_len, 768]
```

---

## 2. Por que somamos `x + ...`? (A "autoestrada residual")

Muita gente olha para `x = x + self.self_attn(...)` e pergunta: **por que somar o `x` original de volta em vez de simplesmente substituir `x = self.self_attn(...)`?**

Pense no `x` como uma **autoestrada principal** (o *residual stream*):
1. **Aprender só o "ajuste" é muito mais fácil:** em vez de cada bloco precisar reconstruir os `768` números do zero, a Atenção e o MLP apenas calculam uma **melhoria/correção** e somam em cima do que já vinha passando. Se um bloco ainda não tem nada útil para acrescentar, basta devolver quase `0` — e o dado original atravessa intacto (`x + 0 = x`)! *(Em [`tests/test_block.py`](../tests/test_block.py), nós até provamos isso zerando `o_proj` e `down_proj` e verificando que a saída é exatamente igual a `x`!)*
2. **Permite empilhar 14 camadas sem "perder o sinal" no treino:** durante o *backpropagation* (quando o erro volta da última camada até a primeira para ajustar os pesos), os sinais conseguem viajar direto pelas somas `+` sem ir morrendo pelo caminho. Sem conexões residuais, treinar redes profundas de 14 ou 80 camadas trava!

### E por que *Pre-Norm* (`RMSNorm` antes) e não *Post-Norm* (`RMSNorm` depois)?
No Transformer original de 2017, a normalização ficava *depois* da soma (`norm(x + attn(x))`), o que "cortava" a autoestrada principal a cada bloco. No padrão **Llama (*Pre-Norm*)**, normalizamos apenas a cópia que entra na Atenção e no MLP (`x + attn(norm(x))`), deixando a autoestrada `x + ... + ...` **100% livre** — o que torna o treinamento bem mais estável!

---

## 3. Nomes compatíveis com Hugging Face e conta exata

Os 4 nomes de atributos dentro do `LlamaBlock` batem **1:1** com o `LlamaDecoderLayer` do Hugging Face (facilitando a exportação GGUF na Etapa 8):

| Atributo | Peça | Parâmetros |
| :--- | :--- | :---: |
| `input_layernorm` | `RMSNorm` (Peça 2) | `768` |
| `self_attn` | `LlamaAttention` (Peça 4) | `1.572.864` |
| `post_attention_layernorm` | `RMSNorm` (Peça 2) | `768` |
| `mlp` | `LlamaMLP` (Peça 5) | `4.718.592` |
| **Total de 1 bloco** | — | **`6.292.992`** |

---

> **Em resumo (1 frase):** o `LlamaBlock` conecta em duas linhas um bloco Transformer completo no padrão *Pre-Norm* do Llama — somando a saída da Atenção Causal e do MLP SwiGLU diretamente sobre uma "autoestrada residual" (`x = x + ...`) para manter o treino estável ao longo das 14 camadas.

---

**E agora?** Só falta **1 única peça** para fecharmos toda a **Etapa 4**: a **Peça 7 (`model.py`)** — a montagem geral ("estilo Keras" legível) que liga `embed_tokens` → `14` × `LlamaBlock` → `RMSNorm final` → `lm_head`, e onde vamos ver a contagem real do PyTorch bater exatamente **`100.685.568` parâmetros**!

[← 17 — Peça 5: `mlp.py`](17-peca-5-mlp.md) · [Índice](index.md) · **Próximo:** [19 — Peça 7: `model.py` →](19-peca-7-model.md)
