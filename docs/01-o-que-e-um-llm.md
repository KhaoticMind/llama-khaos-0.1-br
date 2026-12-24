# 01 — O que é um LLM

> **Por que este capítulo existe?** Antes de desenhar caixas ou contar parâmetros, precisamos alinhar o modelo mental mais importante de todo o projeto: um LLM tem uma função surpreendentemente simples.

No padrão **Llama** (um Transformer *decoder-only*), o trabalho da rede neural inteira é um só: **receber uma sequência de tokens e prever qual é o próximo token.**

---

## 1. Uma pilha de blocos com Atenção + MLP

Um LLM empilha `N` blocos quase idênticos. Cada bloco combina duas engrenagens principais:

- **Atenção causal (*Self-Attention*):** permite que cada token consulte apenas os tokens **anteriores** (nunca os futuros) para reunir contexto.
- **MLP / Feed-Forward (*SwiGLU* no Llama):** uma pequena rede densa aplicada a cada token individualmente, que transforma e combina o que a atenção acabou de encontrar.

Em volta delas ficam normalizações (`RMSNorm`) e conexões residuais (`+`), que mantêm o fluxo de gradientes estável durante o treinamento.

## 2. O detalhe que mais confunde: entrada vs. saída

A maioria das pessoas imagina que entra uma frase e sai *apenas uma* previsão no final. Na prática, o modelo devolve **uma previsão para cada posição da entrada**:

- **Entrada:** uma sequência de **até** `max_seq_len` IDs inteiros (pode ser menor).
  - Formato: `[batch, seq_len]`
- **Saída:** um vetor de tamanho `vocab_size` **para cada posição**.
  - Formato: `[batch, seq_len, vocab_size]`

Por que isso é tão esperto?
- **No treino:** aproveitamos **todas as posições em paralelo** (a posição `0` tenta prever o token `1`; a posição `1`, o token `2`; e assim por diante).
- **Na geração (inferência):** olhamos apenas a **última posição** para sortear o próximo token.

Cada número desse vetor de saída é um **logit** (uma pontuação bruta). Aplicando `softmax`, os logits viram probabilidades que somam `1`.

## 3. Tokens, Embeddings e a fronteira com o texto

A rede neural **não sabe ler letras** — ela só multiplica números:

- Cada item do vocabulário é um **token** com um ID inteiro fixo (ex.: `ID 32` = espaço `' '`, `ID 393` = `'mãe'`).
- A primeira camada do modelo (**Embedding**) transforma cada ID inteiro em um vetor denso de `d_model` números. É com esses vetores que as camadas fazem conta.
- Quem transforma texto em IDs é o **tokenizador**, treinado **antes** da rede neural em um processo separado (no nosso caso, **BPE**, que veremos em detalhes no capítulo 06). Depois de treinado, ele fica **congelado**.

---

**E agora?** Sabendo que o modelo é uma pilha de blocos de Atenção + MLP que transforma IDs em logits, vamos **desenhar a máquina inteira** para ver exatamente como essas peças se conectam.

[← 00 — Visão Geral](00-visao-geral.md) · [Índice](index.md) · **Próximo:** [02 — Arquitetura em ASCII →](02-arquitetura-em-ascii.md)
