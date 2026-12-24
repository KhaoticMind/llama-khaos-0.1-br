# 12 — As 4 peças modernas do Llama (GQA, RoPE, RMSNorm e SwiGLU)

> **Por que este capítulo existe?** No capítulo anterior vimos a Atenção clássica. Mas o **Llama** moderno tem 4 escolhas específicas que o deixam mais rápido, mais estável e melhor por parâmetro — e **cada uma delas vai virar um arquivo pequeno e isolado** na Etapa 4!

---

## 1. Multi-Head Attention e GQA (*Grouped-Query Attention*)

Em vez de ter **1 única atenção** olhando a frase de um jeito só, dividimos o vetor de `768` números em **12 cabeças independentes** de dimensão `64` (`12 × 64 = 768`):
- Uma cabeça pode focar em **quem é o sujeito** do verbo.
- Outra cabeça pode focar em **concordância de gênero/número** (`"a"` → `"menina"`).
- Outra pode focar em **pontuação ou fechamento de aspas**.

No final, juntamos as 12 cabeças de volta em `768` e passamos por `o_proj`.

### O que muda no **GQA** (`12 Q` / `4 KV`)?
Na atenção antiga (MHA), cada uma das 12 cabeças tinha sua própria `K` e `V` (`12 Q`, `12 K`, `12 V`).
Na hora de gerar texto (inferência no `llama.cpp`), o modelo guarda os `K` e `V` de todos os tokens passados na memória (**KV Cache**) para não recalcular tudo a cada palavra nova.

Com **GQA (*Grouped-Query Attention*)**:
- Mantemos **12 cabeças de Query (`Q`)** (perguntas ricas e variadas),
- Mas agrupamos de **3 em 3** para compartilhar apenas **4 cabeças de Key (`K`) e 4 de Value (`V`)**!

Resultado: **KV Cache 3× menor**, geração mais rápida no `llama.cpp`, quase nenhuma perda de qualidade — e menos parâmetros gastos na atenção!

---

## 2. RoPE (*Rotary Positional Embeddings*): como o modelo sabe a ordem das palavras?

Olhe para o que fizemos no capítulo anterior: comparamos `Q` com `K` em paralelo. Mas existe um detalhe curioso: **a Atenção, sozinha, não sabe a ordem das palavras!** Para ela, `"o cachorro mordeu o homem"` e `"o homem mordeu o cachorro"` teriam exatamente os mesmos vetores se não colocássemos informação de posição.

Em modelos antigos (como GPT-2), somava-se um vetor fixo de posição na entrada (`pos 0`, `pos 1`, ...).
O **Llama** usa algo muito mais elegante: **RoPE (Embeddings Posicionais Rotativos)**.

A intuição é visual e simples:
- Imagine que pegamos o vetor `Q` (e o vetor `K`) em pares de números `(x, y)` — como **ponteiros de um relógio** 2D.
- Para cada posição `p` na frase (`p = 0, 1, 2, 3...`), **giramos os ponteiros por um ângulo proporcional à posição `p`**!
  - Alguns pares giram **rápido** (capturam distância curta: palavras vizinhas).
  - Outros pares giram **devagar** (capturam distância longa: parágrafos atrás).
- Quando calculamos o produto escalar `Q_rotacionado · K_rotacionado`, a trigonometria faz uma mágica: **o resultado depende apenas da diferença de posição `(p_q - p_k)`** — ou seja, **o quão longe** um token está do outro!

E o melhor:
- **Zero parâmetros treináveis extras** (é pura rotação de seno e cosseno).
- Aplicado apenas em **`Q` e `K`** (nunca em `V`), em todas as camadas.

---

## 3. RMSNorm (*Root Mean Square Normalization*)

Ao passar por 14 camadas seguidas de multiplicações e somas, os números dentro dos vetores podem ficar **gigantes** (explodir) ou **minúsculos** (sumir), travando o treino.

A normalização mantém os vetores sempre numa escala saudável.
- O Transformer antigo usava **`LayerNorm`** (calculava média *e* variância, subtraía a média, dividia pelo desvio padrão e aplicava peso + bias).
- O Llama usa **`RMSNorm`**: pula a etapa da média e apenas divide o vetor pela sua **raiz da média dos quadrados (RMS)**, multiplicando por um vetor treinável `weight` (de tamanho `768`, sem bias).

É **mais simples, mais rápido na GPU** e funciona tão bem quanto (ou melhor que) `LayerNorm`!

---

## 4. MLP com SwiGLU

Depois que a Atenção reuniu contexto de outros tokens, cada token passa individualmente pelo **MLP (*Feed-Forward*)**.

No Llama, em vez de uma única ativação (`ReLU` ou `GELU`), usamos **SwiGLU**:

```text
  SwiGLU(x) = down_proj( SiLU(gate_proj(x)) * up_proj(x) )
```

Pense como um **portão inteligente**:
- `up_proj(x)` projeta o vetor de `768 → 2.048` com informações candidatas.
- `gate_proj(x)` + `SiLU` decide **quanto deixar passar** de cada uma dessas `2.048` dimensões (funcionando como um filtro suave).
- `down_proj` traz o resultado filtrado de volta para `2.048 → 768`.

É por isso que o MLP do Llama tem **3 matrizes** (`gate_proj`, `up_proj`, `down_proj`) — e por isso ele concentra ~**66%** dos parâmetros do modelo, funcionando como grande parte da "memória de conhecimento" da rede!

---

## Mapa final: cada peça vira 1 arquivo limpo na Etapa 4

Agora tudo se encaixa no nosso desenho modular em camadas:

| Conceito | Arquivo em `src/llama_khaos/model/` |
| :--- | :--- |
| Hiperparâmetros (`100,7M`) | `config.py` |
| Normalização `RMSNorm` | `rmsnorm.py` |
| Rotações posicionais `RoPE` | `rope.py` |
| Atenção Causal com `GQA` + `SDPA` | `attention.py` |
| MLP `SwiGLU` | `mlp.py` |
| 1 Bloco Transformer completo | `block.py` |
| Montagem geral ("estilo Keras" legível) | `model.py` |

---

**E agora?** Toda a teoria essencial está na sua mão! Na próxima etapa vamos **implementar cada arquivo acima em PyTorch puro**, verificar que a contagem bate exatamente **`100.685.568` parâmetros**, e provar com testes unitários que shapes e causalidade funcionam perfeitamente!

[← 11 — Como a Atenção "vê" os tokens passados](11-atencao-e-o-passado.md) · [Índice](index.md) · **Próximo:** [13 — Peça 1: `config.py` →](13-peca-1-config.md)
