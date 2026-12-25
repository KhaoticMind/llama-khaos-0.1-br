# 17 — Etapa 4 (Peça 5): `mlp.py` — O MLP SwiGLU (onde moram ~66% dos parâmetros)

> **Por que este capítulo existe?** Depois que a Atenção (Peça 4) fez os tokens conversarem entre si, cada token precisa **processar, combinar e transformar** a informação que acabou de receber. Quem faz esse trabalho pesado é o **MLP (*Multi-Layer Perceptron*) com SwiGLU**.

Arquivo criado: [`src/llama_khaos/model/mlp.py`](../src/llama_khaos/model/mlp.py)
Testes unitários: [`tests/test_mlp.py`](../tests/test_mlp.py)

---

## 1. Onde o `LlamaMLP` entra na arquitetura?

Olhando de volta para o desenho do Bloco Transformer em [02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md), o `LlamaMLP` é a **segunda metade de cada um dos 14 blocos** — logo depois do segundo `RMSNorm` e antes da segunda soma residual (`+`):

```text
  saída da Atenção + residual  [batch, seq_len, 768]
  │
  ├───────────────────────────────┐  (atalho residual 2)
  ▼                               │
  RMSNorm (post_attn_norm)        │
  │                               │
  ▼                               │
  ┌───────────────────────────┐   │
  │  LlamaMLP — SwiGLU        │   │
  │   • up_proj:   768->2048  │   │
  │   • gate_proj: 768->2048  │   │
  │   • SiLU(gate) * up       │   │
  │   • down_proj: 2048->768  │   │
  └─────────────┬─────────────┘   │
                ▼                 │
               (+) ◄──────────────┘
                │
                ▼
  saída do bloco [batch, seq_len, 768]
```

**Diferença fundamental entre Atenção e MLP:**
- **Atenção:** mistura informações **entre tokens diferentes** (horizontalmente na frase).
- **MLP:** olha **um token por vez**, totalmente isolado dos vizinhos (verticalmente). Em [`tests/test_mlp.py`](../tests/test_mlp.py), nós até provamos isso: se você alterar o token `5`, as saídas dos tokens `0..4` e `6..9` **não mudam nem um décimo de milésimo**!

---

## 2. Por que precisamos de um MLP (e de uma função não linear)?

Sem uma **função não linear** entre as camadas, empilhar 14 multiplicações de matrizes seguidas seria matematicamente equivalente a **1 única multiplicação gigante** — o modelo nunca conseguiria aprender regras complexas da língua portuguesa!

No Llama, o MLP faz **3 coisas** em cima dos `768` números de cada token:
1. **Expande** o espaço de `768` para **`2.048` números** (um "rascunho maior" onde o modelo consegue separar conceitos com mais folga).
2. **Aplica o "portão inteligente" SwiGLU** (a parte não linear!).
3. **Comprime** de volta de `2.048` para **`768` números**, mantendo o shape constante entre as camadas.

---

## 3. O que é `SiLU` e como funciona o "portão" **SwiGLU**?

### O que é `SiLU`?
É uma função matemática suave aplicada número por número (`SiLU(x) = x · sigmoid(x)`):
- Se o número for **muito negativo** (ex.: `-5`), o `SiLU` transforma em **quase `0`** (abafa/desliga).
- Se o número for **positivo** (ex.: `+4`), o `SiLU` deixa passar **quase igual** (`+3,93`).
- Diferente da antiga `ReLU` (que corta duro em `0`), a `SiLU` faz uma curva suave perto do zero, o que ajuda o treino a ser mais estável.

### Como funciona o **SwiGLU** (exemplo com 3 números em vez de 2.048)
Em vez de ter só `up_proj` e `down_proj` (2 matrizes, como nos MLPs antigos), o Llama cria **dois caminhos em paralelo** de `768 → 2.048`:

- **`up_proj(x)`** propõe valores candidatos: ex. `[10, 20, 30]`
- **`gate_proj(x)` + `SiLU`** age como **válvulas/portões** dizendo quanto deixar passar de cada posição: ex. `[0.9, 0.0, 0.5]`
- **Multiplicação posição por posição (`gate * up`):**
  ```text
    up   = [10, 20, 30]
    gate = [0.9, 0.0, 0.5]
           ────────────────
    gate * up = [9.0, 0.0, 15.0]
  ```
  - A 1ª dimensão passou quase inteira (`90%`).
  - A 2ª foi **fechada** pelo portão (`0%`).
  - A 3ª passou pela metade (`50%`).
- Por fim, **`down_proj`** comprime esse resultado filtrado de `2.048` de volta para **`768` números**!

---

## 4. De onde vêm os `4.718.592` parâmetros deste arquivo?

| Camada | Entrada → Saída | Parâmetros (por bloco) |
| :--- | :---: | :---: |
| `gate_proj` | `768 → 2.048` | `1.572.864` |
| `up_proj` | `768 → 2.048` | `1.572.864` |
| `down_proj` | `2.048 → 768` | `1.572.864` |
| **Total (1 bloco)** | — | **`4.718.592`** |
| **Total (14 blocos)** | `14 × 4.718.592` | **`66.060.288`** (**~65,6% do modelo inteiro!**) |

É por isso que na literatura muita gente diz que **a Atenção "roteia" a informação e os MLPs guardam grande parte do "conhecimento" (fatos e padrões)** do modelo!

> **Em resumo (1 frase):** o `LlamaMLP` processa cada token individualmente — expandindo seus `768` números para `2.048`, filtrando o que passa com um portão suave não linear (**SwiGLU**: `SiLU(gate_proj(x)) * up_proj(x)`) e comprimindo de volta para `768` com `down_proj` — concentrando cerca de 66% dos parâmetros do modelo.

---

**E agora?** Já temos **todas as engrenagens** (`config`, `rmsnorm`, `rope`, `attention`, `mlp`) prontas e testadas! Na **Peça 6 (`block.py`)**, vamos juntar `RMSNorm` + `LlamaAttention` + `+` + `RMSNorm` + `LlamaMLP` + `+` para montar **1 Bloco Transformer completo**!

[← 16 — Peça 4: `attention.py`](16-peca-4-attention.md) · [Índice](index.md) · **Próximo:** [18 — Peça 6: `block.py` →](18-peca-6-block.md)
