# 16 — Etapa 4 (Peça 4): `attention.py` — O coração do Llama (GQA + RoPE + Causal)

> **Por que este capítulo existe?** É aqui que tudo o que aprendemos nos capítulos [11](11-atencao-e-o-passado.md) (`Q`, `K`, `V` e máscara causal) e [15](15-peca-3-rope.md) (`RoPE`) vira **código PyTorch real** — exatamente no formato compatível com o `LlamaAttention` do Hugging Face e do `llama.cpp`.

Arquivo criado: [`src/llama_khaos/model/attention.py`](../src/llama_khaos/model/attention.py)
Testes unitários: [`tests/test_attention.py`](../tests/test_attention.py)

---

## 1. Onde `LlamaAttention` entra na arquitetura?

Voltando ao desenho do Bloco Transformer em [02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md), `LlamaAttention` é a **primeira metade de cada um dos 14 blocos** — logo depois do `RMSNorm` de entrada e antes da primeira soma residual (`+`):

```text
  x [batch, seq_len, 768]
  │
  ├───────────────────────────────┐  (atalho residual)
  ▼                               │
  RMSNorm                         │
  │                               │
  ▼                               │
  ┌───────────────────────────┐   │
  │  LlamaAttention (Peça 4)  │   │
  │   1. q_proj, k_proj, v_proj   │
  │   2. Quebra em cabeças    │   │
  │   3. RoPE em Q e K        │   │
  │   4. repeat_kv (4 -> 12)  │   │
  │   5. SDPA causal          │   │
  │   6. Junta cabeças + o_proj   │
  └─────────────┬─────────────┘   │
                ▼                 │
               (+) ◄──────────────┘
```

---

## 2. De onde vêm os `1.572.864` parâmetros deste arquivo?

Dentro de `LlamaAttention`, existem **exatamente 4 camadas lineares** (todas com `bias=False`, padrão Llama):

| Camada | Entrada → Saída | Por que esse tamanho? | Parâmetros |
| :--- | :---: | :--- | :---: |
| `q_proj` | `768 → 768` | `12` cabeças Q × `64` números cada | `589.824` |
| `k_proj` | `768 → 256` | `4` cabeças K × `64` números cada (**GQA!**) | `196.608` |
| `v_proj` | `768 → 256` | `4` cabeças V × `64` números cada (**GQA!**) | `196.608` |
| `o_proj` | `768 → 768` | Mistura o resultado das `12` cabeças de volta em `768` | `589.824` |
| **Total** | — | — | **`1.572.864`** |

Repare que `k_proj` e `v_proj` têm **1/3 do tamanho** de `q_proj` (`256` em vez de `768`) — esse é exatamente o **GQA 3:1** que economiza parâmetros e deixa o **KV Cache 3× menor** no `llama.cpp`!

---

## 3. Rastreando os shapes passo a passo dentro do `forward()`

Acompanhe um lote de entrada `x` com shape **`[batch, seq_len, 768]`** atravessando os 6 passos do código:

```text
  Entrada x:                 [batch, seq_len, 768]

  Passo 1 — Projeções lineares (cria Q, K e V para cada token):
    q = q_proj(x)            [batch, seq_len, 768]
    k = k_proj(x)            [batch, seq_len, 256]
    v = v_proj(x)            [batch, seq_len, 256]

  Passo 2 — Quebrar em cabeças e trocar eixos (cabeças antes de seq_len):
    q                        [batch, 12, seq_len, 64]
    k                        [batch,  4, seq_len, 64]
    v                        [batch,  4, seq_len, 64]

  Passo 3 — Aplicar RoPE (Peça 3) apenas em Q e K (nunca em V!):
    q, k = apply_rope(...)   [batch, 12, seq_len, 64]  e  [batch, 4, seq_len, 64]

  Passo 4 — GQA (`repeat_kv`): cada cabeça K/V é compartilhada por 3 cabeças Q:
    k = repeat_kv(k, 3)      [batch, 12, seq_len, 64]
    v = repeat_kv(v, 3)      [batch, 12, seq_len, 64]

  Passo 5 — Atenção Causal (SDPA / FlashAttention):
    attn_out                 [batch, 12, seq_len, 64]

  Passo 6 — Juntar as 12 cabeças de volta em 768 e aplicar `o_proj`:
    transpose + view         [batch, seq_len, 768]
    o_proj(attn_out)         [batch, seq_len, 768]   ◄── mesmo shape da entrada!
```

### Quatro detalhes que costumam gerar dúvida (e ficam claros aqui!)

1. **O que é `F.scaled_dot_product_attention`? Já vem pronta no PyTorch?**
   **Sim!** É uma função nativa do PyTorch (`torch.nn.functional`) construída especificamente para **executar a busca da Atenção**. Dado `Q` (buscas), `K` (lista de etiquetas) e `V` (lista de conteúdos), ela executa internamente os 4 passos:
   - compara cada `Q` com todos os `K` (`Q · Kᵀ ÷ √64`);
   - com `is_causal=True`, zera o futuro (`-∞` acima da diagonal);
   - transforma as notas em porcentagens (`softmax`);
   - devolve a **soma ponderada dos `V`s** — dando muito mais peso aos `V`s cujos `K`s mais se parecem com `Q`.
   Usamos ela pronta porque na GPU o PyTorch ativa automaticamente kernels fundidos (como **FlashAttention**): **exatamente a mesma matemática**, mas várias vezes mais rápido e sem ocupar VRAM com a matriz gigante `seq_len × seq_len`!

2. **Por que "buscas" no plural — e por que a soma dos `V`s não vira `1` número só?**
   - **Buscas no plural:** existem **`seq_len` buscas por cabeça** (uma para cada token da sequência) **× `12` cabeças** rodando em paralelo. Dentro de cada cabeça, `Q`, `K` e `V` têm **`64` números (*floats*)** (`768 ÷ 12 = 64`), funcionando como 12 "óculos" diferentes olhando aspectos diferentes do token.
   - **Soma posição por posição (elemento a elemento):** para cada busca `Q`, a soma ponderada dos `V`s mantém o mesmo tamanho — **não** vira um único número! Exemplo com 3 números (em vez de 64):
     ```text
       50% × V("cachorro") = 0.5 × [10, 20, 30] = [ 5, 10, 15]
       50% × V("gato")     = 0.5 × [ 2,  4,  6] = [ 1,  2,  3]
                                                   ───────────
       Soma posição por posição                 = [ 6, 12, 18]  (continua com 3 números!)
     ```
     Na cabeça real entram vetores de **`64` números** e sai **1 vetor resultado de `64` números** para cada `Q` — por isso `attn_out` tem exatamente o mesmo shape de `Q`: `[batch, 12, seq_len, 64]`.

3. **Por que `repeat_kv` repete `[h0, h1, h2, h3]` como `[h0, h0, h0, h1, h1, h1, h2, h2, h2, h3, h3, h3]`?**
   Porque temos `12` cabeças de busca (`Q`), mas só `4` cabeças de `K` e `V`. Assim:
   - As cabeças `Q 0, 1, 2` compartilham a cabeça `KV 0`
   - As cabeças `Q 3, 4, 5` compartilham a cabeça `KV 1`
   - As cabeças `Q 6, 7, 8` compartilham a cabeça `KV 2`
   - As cabeças `Q 9, 10, 11` compartilham a cabeça `KV 3`
   *(Usamos `expand` antes do `reshape`, uma operação super leve que não cria pesos extras!)*

4. **Para que serve o `o_proj` no final?**
   As `12` cabeças trabalharam **em paralelo e isoladas** (cada uma cuidou de `64` números sem conversar com as outras `11`). Quando colamos as `12` fatias de volta em `768` números, o **`o_proj`** faz uma mistura final entre elas — permitindo que o que a cabeça `2` descobriu se combine com o que a cabeça `9` descobriu!

---

## 4. Como provamos que a Atenção não "espia o futuro"?

Em [`tests/test_attention.py`](../tests/test_attention.py), escrevemos um teste de causalidade direto:
1. Criamos uma sequência `x1` de `16` tokens e uma cópia `x2`.
2. **Bagunçamos completamente os tokens futuros** (`posições 8..15`) em `x2`, mantendo as posições `0..7` idênticas.
3. Rodamos `attn(x1)` e `attn(x2)`.
4. **Prova:** as saídas das posições **`0..7` são matematicamente idênticas** — confirmando que **nenhuma informação do futuro vaza para o passado!**

> **Em resumo (1 frase):** o `LlamaAttention` transforma cada token em buscas `Q` (`12` cabeças) e chaves/conteúdos `K`/`V` (`4` cabeças compartilhadas via GQA), gira `Q` e `K` com o `RoPE`, executa a busca causal (sem espiar o futuro) em paralelo na GPU via SDPA e reúne as `12` cabeças de volta em `768` números com `o_proj`.

---

**E agora?** A primeira metade do Bloco Transformer está pronta e provada! Vamos construir a segunda metade — **Peça 5 (`mlp.py`)**: o MLP **SwiGLU**, onde moram ~66% dos parâmetros do modelo!

[← 15 — Peça 3: `rope.py`](15-peca-3-rope.md) · [Índice](index.md) · **Próximo:** [17 — Peça 5: `mlp.py` →](17-peca-5-mlp.md)
