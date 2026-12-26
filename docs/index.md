# Documentação — llama-khaos-0.1-br

Um guia contínuo, escrito passo a passo, para entender e construir um modelo de linguagem de **~100M parâmetros** em **pt-BR**, compatível com **Llama / GGUF (`llama.cpp`)** e treinado **100% localmente**.

Os capítulos estão numerados em **ordem de leitura**: cada um responde a uma pergunta que o capítulo anterior deixou no ar.

---

## Prólogo

- **[00 — Visão Geral (O Filme Inteiro)](00-visao-geral.md)**
  Antes de dar zoom em qualquer peça, veja o pipeline completo de ponta a ponta em uma única página.

## Parte I — Entendendo a Máquina *(antes de escrever código)*

1. **[01 — O que é um LLM](01-o-que-e-um-llm.md)** — blocos de Atenção + MLP, o que entra e o que sai de verdade, logits e por que a tokenização é um passo separado.
2. **[02 — Arquitetura em ASCII](02-arquitetura-em-ascii.md)** — o desenho completo das 14 camadas e um zoom dentro de 1 bloco Transformer (Atenção vs. MLP).
3. **[03 — A conta dos ~100M parâmetros](03-conta-dos-100m-parametros.md)** — agora que você viu as caixas, exatamente quantos pesos moram em cada uma delas.
4. **[04 — `batch`, `seq_len` e o fluxo de shapes](04-batch-seq-len-e-shapes.md)** — as 3 dimensões que atravessam o modelo, por que começar com `max_seq_len = 1.024` e o contrato constante entre camadas.
5. **[05 — Exemplo prático: rastreando 3 frases reais](05-exemplo-pratico-3-frases.md)** — acompanhando um lote real do início ao fim, *padding* vs. *packing* e como nasce o gabarito.

## Parte II — Do Texto aos Números *(Dados e Tokenizador)*

6. **[06 — Como funciona um tokenizador BPE](06-tokenizador-bpe.md)** — por que o texto vira bytes (`0..255`), por que `<unk>` não existe e como os merges evoluem em pt-BR.
7. **[07 — Dados, Streaming e Shards (`memmap`)](07-dados-e-streaming.md)** — como lidar com dezenas de gigabytes sem estourar a memória RAM e a regra de escala de Chinchilla.
8. **[08 — Fontes de dados 100% abertas (pt-BR)](08-dados-abertos.md)** — catálogo de datasets, licenças, tamanhos reais e estratégia de pré-treinamento + SFT.
9. **[09 — Etapa 2: Construindo e testando o tokenizador (`16.384`)](09-etapa-2-tokenizador.md)** — experimento comparativo entre `gigaverbo-v2` e `wikipedia_pt`, avaliado em 5.000 documentos *held-out*.
10. **[10 — Etapa 3: Shards binários (`uint16` / `memmap`)](10-etapa-3-shards.md)** — `2,215B` tokens de treino + `0,756B` tokens de validação em `5,53 GiB`, e por que `.bin` puro em `uint16`.

## Parte III — Por Dentro do Motor *(Atenção e Peças do Llama)*

11. **[11 — Como a Atenção "vê" os tokens passados](11-atencao-e-o-passado.md)** — RNN (telefone sem fio) e CNN (janelinha) vs. Atenção (mesa inteira), `Q`, `K`, `V` na prática e a máscara causal (`-∞` no futuro).
12. **[12 — As 4 peças modernas do Llama](12-pecas-do-llama.md)** — Multi-Head + **GQA** (`12 Q / 4 KV`), **RoPE** (ponteiros de relógio), **RMSNorm** e **SwiGLU** — o mapa exato dos arquivos da Etapa 4.

## Parte IV — Construindo o Llama Peça por Peça *(Etapa 4)*

13. **[13 — Peça 1: `config.py`](13-peca-1-config.md)** — a ficha técnica do `llama-khaos-0.1-br` (`100.685.568` params), validações e compatibilidade com Hugging Face.
14. **[14 — Peça 2: `rmsnorm.py`](14-peca-2-rmsnorm.md)** — nossa primeira camada neural em PyTorch puro (~15 linhas), mantendo a escala dos vetores estável em `bf16`.
15. **[15 — Peça 3: `rope.py`](15-peca-3-rope.md)** — rotações posicionais sem pesos treináveis (`cos`/`sin`) que ensinam ordem e distância relativa para `Q` e `K`.
16. **[16 — Peça 4: `attention.py`](16-peca-4-attention.md)** — Atenção Causal com GQA (`12 Q / 4 KV`), RoPE, SDPA e prova unitária de causalidade.
17. **[17 — Peça 5: `mlp.py`](17-peca-5-mlp.md)** — MLP SwiGLU (`gate_proj`, `up_proj`, `down_proj`), o "portão inteligente" onde moram ~66% dos parâmetros.
18. **[18 — Peça 6: `block.py`](18-peca-6-block.md)** — 1 Bloco Transformer completo em 2 linhas, a "autoestrada residual" (`x + ...`) e por que *Pre-Norm*.
19. **[19 — Peça 7: `model.py`](19-peca-7-model.md)** — montagem completa do `llama-khaos-0.1-br` (`100.685.568` params), prova de paridade 1:1 com Hugging Face e smoke test em `bf16` na GPU.

## Parte V — Loop de Pré-treinamento *(Etapa 5)*

20. **[20 — Treino 1: `train/config.py`](20-treino-1-config.md)** — a ficha do pré-treinamento, *gradient accumulation* (`65.536` tok/step em 16 GB VRAM) e plano Chinchilla (`~2,0B` tokens).
21. **[21 — Treino 2: `train/dataset.py`](21-treino-2-dataset.md)** — `MemmapBatchSampler` fatiando `(x, y)` direto dos `.bin` em disco, `pin_memory` e `non_blocking`.
22. **[22 — Treino 3: `train/optim.py`](22-treino-3-optim.md)** — AdamW (`decay` 2D vs. `no_decay` nos `RMSNorm`) e a curva *Warmup Linear → Cosine Decay*.
23. **[23 — Treino 4: `train/trainer.py` e Smoke Test](23-treino-4-trainer.md)** — o loop completo (`bf16`, clipping, perplexidade, checkpoints `--resume`) e o primeiro smoke test real em CPU (`100,7M` params).

## Parte VI — Avaliação, Geração e Exportação GGUF *(validado cedo!)*

24. **[24 — Geração de Texto, Decodificação e Limite de Contexto](24-etapa-6-geracao.md)** — `greedy`, `temperature`, `top-k`, o que fica com o `llama.cpp`, por que respeitar `1.024` tokens e evolução real (`1 → 10 → 100` passos).
25. **[25 — Exportação Hugging Face → GGUF e Execução no `llama.cpp`](25-exportacao-hf-e-gguf.md)** — conversão `.pt → safetensors → GGUF` (`192,65 MiB`), fallback limpo do BPE próprio e teste ao vivo no `llama.cpp` (`104,37 tok/s` em CPU!).

## Parte VII — Pipeline de SFT *(Chat e Instruções em pt-BR)*

26. **[26 — SFT 1: `sft/format.py`](26-sft-1-template-e-mascara.md)** — template de chat (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`) e explicação visual da máscara `-100`.
27. **[27 — SFT 2: `download_sft.py` e `sft/dataset.py`](27-sft-2-dados-e-dataset.md)** — `Polygl0t/gigaverbo-v2-sft` em revisão fixa (`general`, `summarization`, `rewriting`), filtro `instruct_int_score >= 4` e *padding dinâmico*.
28. **[28 — SFT 3: `sft/trainer.py` e `scripts/sft.py`](28-sft-3-treino-sft.md)** — ajuste fino a partir do Modelo Base (`lr = 5e-5`), avaliação SFT fixa e plano de comparação **Base vs. SFT**.

## Parte VIII — Treinamento em Escala e Comparação Final *(v1 concluída!)*

- **[29 — Marco A: Resultados do Pré-treinamento Completo (`2B` Tokens)](29-pretreino-resultados.md)** — `12h 41m` na RTX 5060 Ti (`5,44 GiB` VRAM), `val_loss = 2,8681` (`val_ppl = 17,6` | `0,976 BPB`), GGUF `f16` (`192,65 MiB`) e `Q8_0` (`102,08 MiB`) rodando a **`1.387 tok/s`** no `llama.cpp` CUDA!
- **[31 — Marco B: Resultados do SFT e Comparação Final (`Base` vs. `SFT`)](31-sft-resultados-e-comparacao.md)** — `100.000` conversas balanceadas × `2` épocas em `45m 34s` (`val_loss = 1,7737`), comparação lado a lado e GGUF Chat `Q8_0` (`102,08 MiB`) rodando a **`357 tok/s` na CPU**!

## Parte IX — Benchmark em pt-BR *(Base vs. SFT)*

- **[30 — Benchmark ENEM Challenge (`0-shot`) e Auditoria de Viés](30-benchmark-enem.md)** — avaliação reprodutível (`eduagarcia/enem_challenge`, `1.431` questões) com 4 métricas: **Base `acc_pmi = 23,83%`** vs. **SFT `acc_pmi = 23,48%`** (zero *catastrophic forgetting*!) e ganho em `acc_letter` (`17,68% → 19,43%`)!

## Apêndice — Laboratório de Ideias *(pós-v1)*

- **[Experimentos Futuros (`v2` e Mini-Lab `20M`)](experimentos-futuros.md)** — caderno de ideias arquiteturais (Looped Transformer com `RMSNorm` por volta, skip direto de `x0`, residual de 2ª ordem, *Depth-wise RNN*, atenção híbrida, MoE, *reasoning*, *reasoning effort* e visão multimodal) e mapa de escala (`0.3B`–`1B`).
