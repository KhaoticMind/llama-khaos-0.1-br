# 01 — O que é um LLM (revisão rápida)

Uma revisão curta e precisa do modelo mental de um LLM no padrão **Llama** (*decoder-only* Transformer).

## 1. X camadas com Atenção + MLP

Um LLM é uma rede neural que empilha `N` blocos idênticos. Cada bloco tem duas engrenagens principais:

- **Atenção causal (Self-Attention):** permite que cada token consulte os tokens **anteriores** (nunca os futuros!) para reunir contexto.
- **MLP / Feed-Forward (SwiGLU no Llama):** uma pequena rede densa aplicada a cada token individualmente, que transforma e combina o que a atenção encontrou.

Em volta delas existem normalizações (`RMSNorm`) e conexões residuais (`+`), que mantêm o fluxo de gradientes estável durante o treinamento.

## 2. Entrada e Saída (o detalhe importante)

- **Entrada:** uma sequência de **até** `max_seq_len` IDs inteiros (pode ser menor!).
  - Shape: `[batch, seq_len]`
- **Saída:** um vetor de tamanho `vocab_size` **para cada posição da entrada** — não apenas para a última.
  - Shape: `[batch, seq_len, vocab_size]`

Como isso é usado em cada fase:
- **No treino:** todas as posições são aproveitadas em paralelo (a posição `0` tenta prever o token `1`; a posição `1`, o token `2`; e assim por diante).
- **Na geração (inferência):** olhamos apenas a **última posição** (`logits[:, -1, :]`) para escolher o próximo token.

Cada número desse vetor de saída é um **logit** (pontuação bruta). Aplicando `softmax`, os logits viram probabilidades que somam `1`.

## 3. Tokens e Embeddings

- Cada item do vocabulário equivale a um **token** com um ID inteiro fixo (ex.: `ID 0` = token especial, `ID 42` = `"ção"`, etc.).
- Dentro do modelo, a primeira camada (**Embedding**) transforma cada ID inteiro em um vetor denso de `d_model` números. É com esses vetores que as camadas fazem conta.

## 4. Tokenização é um passo separado

O tokenizador (no nosso caso, **BPE — Byte Pair Encoding**) é treinado **antes** da rede neural, em um processo independente:

1. Lê um corpus de texto aberto em pt-BR.
2. Parte de bytes/caracteres e vai unindo os pares mais frequentes até atingir o `vocab_size` desejado.
3. Depois disso, fica **congelado**: o modelo só enxerga números.

Um tokenizador nativo em pt-BR representa palavras comuns em português com menos tokens (menor *fertilidade*), aproveitando melhor a janela de contexto e a capacidade do modelo.

---

Voltar para o [Índice](../index.md) · Próximo: [02 — A conta dos ~100M parâmetros](02-conta-dos-100m-parametros.md)
