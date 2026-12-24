# Documentação — llama-khaos-0.1-br

Índice central do projeto, organizado em **pequenos capítulos** para facilitar o estudo passo a passo (de cima para baixo).

## Comece por aqui

- [00 — Visão Geral (O Filme Inteiro)](00-visao-geral.md) — mapa completo do pipeline: dados abertos → tokenizador → pré-treinamento → SFT → GGUF (`llama.cpp`).

## Conceitos Fundamentais

Pedaços curtos e diretos com a teoria por trás de cada decisão do projeto:

1. [01 — O que é um LLM (revisão rápida)](conceitos/01-o-que-e-um-llm.md) — blocos com atenção + MLP, shapes de entrada/saída (`[batch, seq_len]` → `[batch, seq_len, vocab_size]`), logits, embeddings e BPE.
2. [02 — A conta dos ~100M parâmetros](conceitos/02-conta-dos-100m-parametros.md) — de onde vem cada parâmetro no padrão Llama (embeddings, GQA, SwiGLU, RMSNorm) e orçamento proposto para o `llama-khaos-0.1-br`.
3. [03 — Arquitetura em ASCII](conceitos/03-arquitetura-em-ascii.md) — diagrama visual completo das 14 camadas e zoom dentro de 1 bloco Transformer (Atenção vs. MLP).
4. [04 — `batch`, `seq_len` e o fluxo de shapes](conceitos/04-batch-seq-len-e-shapes.md) — o que significa cada dimensão, por que começar com `max_seq_len = 1.024` (e não `16k`) e o shape constante entre camadas.
5. [05 — Exemplo prático: rastreando 3 frases reais](conceitos/05-exemplo-pratico-3-frases.md) — `batch = 3` do início ao fim, padding vs. packing e como o gabarito é a própria entrada deslocada em 1 token.
6. [06 — Como funciona um tokenizador BPE](conceitos/06-tokenizador-bpe.md) — por que subpalavras, algoritmo de merges passo a passo, tokens especiais e vantagem de um BPE nativo em pt-BR.
7. [07 — Dados, Streaming e Shards (`memmap`)](conceitos/07-dados-e-streaming.md) — como treinar BPE e preparar dezenas de GB sem estourar a RAM, usando streaming e shards `uint16`.

## Etapas de Construção

- [Fontes de dados 100% abertas (pt-BR)](dados-abertos.md) — levantamento de datasets e licenças para pré-treinamento e SFT.

- *Etapa 2:* Tokenizador nativo em pt-BR (BPE)
- *Etapa 3:* Pipeline de dados abertos e shards binários
- *Etapa 4:* Arquitetura Llama modular em PyTorch puro
- *Etapa 5:* Loop de pré-treinamento
- *Etapa 6:* Avaliação do modelo base
- *Etapa 7:* SFT (Supervised Fine-Tuning)
- *Etapa 8:* Exportação para Hugging Face → GGUF (`llama.cpp`)
