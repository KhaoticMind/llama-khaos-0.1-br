# 14 — Etapa 4 (Peça 2): `rmsnorm.py` — Mantendo os números sob controle

> **Por que este capítulo existe?** Esta é a nossa **primeira camada neural real em PyTorch puro** (~15 linhas!). Simples, rápida e essencial para que as 14 camadas do Llama consigam treinar sem os números explodirem ou sumirem.

Arquivo criado: [`src/llama_khaos/model/rmsnorm.py`](../src/llama_khaos/model/rmsnorm.py)
Testes unitários: [`tests/test_rmsnorm.py`](../tests/test_rmsnorm.py)

---

## 1. Onde o `RMSNorm` entra na nossa arquitetura?

Olhando de volta para o desenho completo em [02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md), o `RMSNorm` aparece em **3 lugares** no modelo (sempre **antes** da operação pesada — padrão *Pre-Norm*):

```text
  Dentro de cada um dos 14 Blocos Transformer:
    x ──▶ [ RMSNorm (input_norm) ]     ──▶ Atenção Causal ──▶ (+)
       ──▶ [ RMSNorm (post_attn_norm) ] ──▶ MLP SwiGLU     ──▶ (+)

  No final do modelo (depois do Bloco 14):
    saída do Bloco 14 ──▶ [ RMSNorm final ] ──▶ lm_head (logits)
```

Contando tudo: são `2 × 14 + 1 =` **`29` camadas de `RMSNorm`** no modelo inteiro — e mesmo assim todas juntas somam só `29 × 768 =` **`22.272` parâmetros** (~`0,02%` do modelo)!

---

## 2. O que ele faz linha por linha?

Imagine que um token chega com `768` números que, depois de várias multiplicações, ficaram gigantes (tipo `500`, `-300`, `800`). O `RMSNorm` "recalibra o volume" desses `768` números em 4 passos:

1. **Converte para `float32` temporariamente (`x_fp32`):**
   Mesmo treinando o modelo em `bf16` (16 bits), elevar ao quadrado e tirar média em `float32` evita imprecisões numéricas.
2. **Calcula o tamanho típico do vetor (`mean_square`):**
   Eleva cada um dos `768` números ao quadrado e tira a média (`[batch, seq_len, 1]`).
3. **Divide pela raiz (`x_fp32 * rsqrt(mean_square + eps)`):**
   `rsqrt(v)` é simplesmente `1 / √v`. Somamos `eps = 1e-5` (`0,00001`) só para garantir que **nunca haja divisão por zero**. Depois desse passo, a magnitude típica (RMS) dos `768` números vira **`1,0`**.
4. **Volta para o tipo original e multiplica por `self.weight`:**
   `self.weight` é o único parâmetro treinável da camada (um vetor de `768` números que começa tudo em `1,0`). Durante o treino, a rede pode dar um pouco mais de "volume" para algumas das `768` dimensões e menos para outras!

*(Diferença para o antigo `LayerNorm`: o `RMSNorm` pula a subtração da média e não tem `bias` — é mais simples, mais rápido na GPU e padrão oficial de toda a família Llama.)*

> **Em resumo:** o `RMSNorm` normaliza os números entre as camadas para evitar que estourem ou sumam — faz a conta interna em `32 bits` (`float32`) para manter a precisão, converte de volta para `16 bits` (`bf16`) e aplica um vetor `weight` que é aprendido durante o *backpropagation*.

---

**E agora?** A primeira peça de PyTorch está pronta e testada! Vamos para a **Peça 3: `rope.py`** — as rotações posicionais ("ponteiros de relógio") que ensinam a Atenção a saber a ordem e a distância entre os tokens.

[← 13 — Peça 1: `config.py`](13-peca-1-config.md) · [Índice](index.md) · **Próximo:** [15 — Peça 3: `rope.py` →](15-peca-3-rope.md)
