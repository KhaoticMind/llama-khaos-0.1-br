# 15 — Etapa 4 (Peça 3): `rope.py` — Ensinando ordem e distância (RoPE)

> **Por que este capítulo existe?** Como vimos no [capítulo 11](11-atencao-e-o-passado.md), a Atenção espalha todos os `seq_len` post-its na mesa ao mesmo tempo. Sem um marcador de posição, ela não saberia diferenciar `"o cachorro mordeu o gato"` de `"o gato mordeu o cachorro"`. O **RoPE** resolve isso aplicando rotações matemáticas fixas em `Q` e `K`.

Arquivo criado: [`src/llama_khaos/model/rope.py`](../src/llama_khaos/model/rope.py)
Testes unitários: [`tests/test_rope.py`](../tests/test_rope.py)

---

## 1. Onde o `RoPE` entra na nossa arquitetura?

Olhando para o desenho do Bloco Transformer em [02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md), o `RoPE` mora **dentro da Atenção**, logo depois de criar `Q` e `K` — e **nunca** encosta em `V`:

```text
  x ──▶ RMSNorm ──▶ q_proj ──▶ Q ──▶ [ RoPE ] ──┐
                ──▶ k_proj ──▶ K ──▶ [ RoPE ] ──┼──▶ Atenção Causal (Q·K / V)
                ──▶ v_proj ──▶ V ───────────────┘
```

- **Zero parâmetros treináveis:** ele não aprende pesos no *backpropagation*.
- Pré-calculamos **uma única vez** as tabelas fixas de `cos` e `sin`, e todos os 14 blocos reutilizam essas mesmas tabelas!

---

## 2. De onde vêm todos esses números (`1.024`, `768`, `12`, `64`, `32`)?

Nada aqui é chute — cada número nasce direto da ficha técnica ([`config.py`](../src/llama_khaos/model/config.py)):

1. Cada token entra na camada com **`768` números** (`hidden_size = 768`).
2. Na Atenção, dividimos esses `768` números igualmente entre **`12` cabeças** (`num_attention_heads = 12`):
   `768 ÷ 12 =` **`64` números por cabeça** (`head_dim = 64`).
3. Não dá para "girar" 1 número sozinho — para girar um ponto em 2D precisamos de **pares `(x, y)`**. Por isso os `64` números de cada cabeça são emparelhados em **`32` pares** (`64 ÷ 2 = 32`):
   ```text
     vetor de 1 cabeça (64 números):
       metade 1:  n[0],  n[1],  n[2],  ..., n[31]
       metade 2:  n[32], n[33], n[34], ..., n[63]

     os 32 pares (padrão Hugging Face `rotate_half`):
       par 0  = (n[0],  n[32])
       par 1  = (n[1],  n[33])
       ...
       par 31 = (n[31], n[63])
   ```
   *(É exatamente por isso que `config.py` exige que `head_dim` seja **par**!)*
4. Como nossa janela máxima tem **`1.024` posições** (`pos = 0, 1, 2, ..., 1.023`), a tabela pré-calculada tem shape **`[1.024, 64]`**: **1 linha para cada posição possível**, com **`64` valores** para multiplicar os `64` números da cabeça.

---

## 3. De onde vêm os valores fixos de `cos` e `sin`? (Não são aleatórios!)

Eles vêm de uma **fórmula matemática determinística** (do artigo original do RoPE, *RoFormer*, adotada por toda a família Llama). São apenas 3 passos em `precompute_rope_cache()`:

### Passo A — Definir quanto cada um dos `32` pares gira a cada token

Cada par `i` (`0` até `31`) recebe uma taxa fixa de rotação por posição:

```text
  taxa[i] = 1 / (10.000 ^ (2i / 64))
```

Veja os números reais que essa fórmula produz quando avançamos **1 token** na sequência (`pos 0 → 1 → 2...`):
- **Par `0`** (`i = 0`): `1 / 10.000⁰ =` **`1,0000`** radiano por token *(muda muito a cada token)*
- **Par `1`** (`i = 1`): `1 / 10.000^(2/64) ≈` **`0,7499`** radiano por token
- **Par `16`** (`i = 16`): `1 / 10.000^(32/64) =` **`0,0100`** radiano por token *(muda em ritmo médio)*
- **Par `31`** (`i = 31`): `1 / 10.000^(62/64) ≈` **`0,000133`** radiano por token *(quase não muda de um token para o vizinho, só acumula ao longo de centenas de tokens)*

**Analogia com um relógio** *(não existe tempo real aqui — é só uma comparação visual!)*: assim como um relógio combina ponteiro de **segundos** (gira rápido), **minutos** (médio) e **horas** (lento), os `32` pares giram em ritmos diferentes **a cada token**. A intenção de ter todas essas velocidades juntas é permitir que o modelo enxergue e aprenda a **distância entre tokens** em todas as escalas — tanto tokens colados (distância `1`) quanto tokens separados por centenas de posições!

*(Por que `10.000`? É a constante `rope_theta = 10_000.0`, escolhida no artigo para criar esse leque suave de ritmos sem que os pares mais lentos deem voltas completas e se repitam dentro da janela de `1.024` tokens.)*

### Passo B — Multiplicar pela posição do token (`p = 0..1.023`)
Para cada posição `p` e cada par `i`, o ângulo de giro é simplesmente:

```text
  ângulo[p, i] = p × taxa[i]
```

- Na **posição `0`**, todos os `32` ângulos são `0` (não gira nada).
- Na **posição `5`**, cada par girou `5 ×` a sua taxa.

### Passo C — Calcular `cos` e `sin` e duplicar (`32 → 64`)
Tiramos `cos(ângulo)` e `sin(ângulo)` (shape `[1.024, 32]`) e concatenamos uma cópia ao lado (`[1.024, 64]`) só para aplicar a rotação nos `64` números da cabeça inteira em **uma única multiplicação paralela** na GPU!

---

## 4. O que "girar" faz na prática com os números?

"Girar um vetor" é só o nome geométrico de multiplicar cada par `(x, y)` pelos números fixos `cos` e `sin` daquela posição:

```text
  novo_x = x * cos - y * sin
  novo_y = x * sin + y * cos
```

Exemplo numérico real com um par `(x = 1,000, y = 0,000)`:
- **Posição `0`** (`cos = 1,000`, `sin = 0,000`) → **`(1,000, 0,000)`**
- **Posição `1`** (suponha `30°`: `cos = 0,866`, `sin = 0,500`) → **`(0,866, 0,500)`**
- **Posição `2`** (`60°`: `cos = 0,500`, `sin = 0,866`) → **`(0,500, 0,866)`**

No código (`apply_rope`), isso vira uma única linha para todos os `32` pares de uma vez:
`x_rot = (x * cos) + (_rotate_half(x) * sin)` — exatamente a convenção do `LlamaRotaryEmbedding` do Hugging Face, garantindo paridade 1:1 com o `llama.cpp` na Etapa 8!

### A propriedade mágica (provada nos testes unitários!)
Em [`tests/test_rope.py`](../tests/test_rope.py), provamos duas coisas na prática:
- **Rotação pura:** o tamanho (norma) de `Q` e `K` **não muda** — só muda a direção.
- **Distância relativa:** comparar um token na posição `10` com outro na posição `3` (distância `7`) produz **exatamente a mesma nota** que comparar a posição `57` com a posição `50` (também distância `7`)!

> **Em resumo (1 frase):** o `RoPE` divide os `64` números de cada cabeça de `Q` e `K` em `32` pares e multiplica cada par por valores fixos e determinísticos de `cos` e `sin` (em velocidades diferentes, como ponteiros de relógio) que dependem da posição do token — sem nenhum parâmetro treinável — para que a Atenção enxergue exatamente a ordem e a distância relativa entre quaisquer dois tokens.

---

**E agora?** Com `config.py`, `rmsnorm.py` e `rope.py` prontos e testados, chegamos à estrela principal: **Peça 4 (`attention.py`)** — a Atenção Causal com GQA (`12 Q / 4 KV`) e SDPA!

[← 14 — Peça 2: `rmsnorm.py`](14-peca-2-rmsnorm.md) · [Índice](index.md) · **Próximo:** [16 — Peça 4: `attention.py` →](16-peca-4-attention.md)
