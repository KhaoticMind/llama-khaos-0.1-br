# AGENTS.md — llama-khaos-0.1-br

Guia de contexto, decisões e diretrizes para este repositório.

## Objetivo

Construir, passo a passo e de forma didática, o **llama-khaos-0.1-br**: um modelo de linguagem de **~0.1B (100M) parâmetros**, nativamente em **pt-BR**, treinado **100% localmente**, com arquitetura **compatível com o padrão Llama** para exportação direta em **GGUF** e execução no **`llama.cpp`**.

Este repositório será **público no GitHub**, portanto código, dados, experimentos e documentação devem priorizar **clareza, reprodutibilidade e rigor técnico**.

## Decisões Confirmadas

- **Nome do projeto/modelo:** `llama-khaos-0.1-br`
- **Escopo de treinamento:** **Pré-treinamento (base) + SFT (ajuste fino para instruções/chat)** em pt-BR.
- **Dados:** **100% abertos e reprodutíveis** (sem datasets privados, sem scraping não documentado; registrar sempre fonte, versão/commit, licença, filtros e estatísticas).
- **Arquitetura:** Padrão **Llama** em PyTorch puro (RMSNorm, RoPE, SwiGLU, GQA, causal self-attention via SDPA), com mapeamento fiel ao formato Hugging Face (`LlamaForCausalLM`) para conversão limpa para GGUF.
  - **Abordagem didática em camadas (top-down):** cada componente vive em seu próprio arquivo pequeno e focado (ex.: `rmsnorm.py`, `rope.py`, `attention.py`, `mlp.py`, `block.py`), e um arquivo principal de montagem (`model.py`) conecta todas as peças de forma explícita e legível — oferecendo uma visão geral clara (no espírito de uma API de alto nível como Keras), sem esconder a engine em PyTorch por baixo dos panos.
- **Ambiente Python:** `.venv` local gerenciado pelo `uv` (sem poluir o Python do sistema; `.venv/` fora do git).
- **Tokenizador:** Nativo em pt-BR (BPE), com vocabulário enxuto e compatível com exportação Hugging Face / `llama.cpp`.
- **Treinamento:** 100% local, aproveitando `bf16` e PyTorch/CUDA.

## Ambiente Local de Referência

- **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
- **CPU:** AMD Ryzen 7 5700X (8 cores / 16 threads)
- **RAM:** 31 GiB
- **Disco disponível (referência inicial):** ~149 GiB livres
- **Sistema:** Linux (Debian)
- **Ferramentas:** Python 3.13.5, `uv`, `git`

## Princípios de Trabalho

1. **Passo a passo e didático:**
   - Explicar o *porquê* de cada decisão matemática, arquitetural e de engenharia antes ou junto da implementação.
   - Avançar uma etapa por vez, validando localmente antes de seguir.
2. **Código claro e objetivo:**
   - Funções pequenas, coesas, tipadas e com nomes explícitos.
   - Comentários focados em intenção, dimensões de tensores e invariantes (evitar ruído óbvio).
   - Configurações de modelo/treino explícitas e versionadas (ex.: arquivos em `configs/` ou dataclasses).
3. **Reprodutibilidade:**
   - Fixar seeds onde aplicável.
   - Registrar hiperparâmetros, fontes de dados, licenças e comandos usados.
   - Garantir que outra pessoa consiga reproduzir o pipeline do zero.
4. **Documentação contínua:**
   - Manter `README.md` e documentos em `docs/` atualizados conforme cada etapa for concluída.
   - Documentar trade-offs e resultados reais (loss, perplexidade, throughput, exemplos de geração).
5. **Higiene do repositório público:**
   - Nunca commitar pesos de modelo, checkpoints grandes, datasets brutos, caches ou segredos.
   - Validar cada módulo com um *smoke test* rápido e barato antes de iniciar execuções longas.
   - Idioma da documentação e explicações: **português do Brasil (pt-BR)**; identificadores de código podem seguir convenção clara e consistente.

## Roadmap

1. **Setup do repositório e ambiente** (`git`, `uv`, PyTorch/CUDA, estrutura de pastas, `.gitignore`, `README.md`).
2. **Tokenizador nativo em pt-BR** (treino BPE em corpus aberto, análise de compressão/fertilidade e formato compatível com HF/GGUF).
3. **Pipeline de dados de pré-treinamento** (download de dados 100% abertos, limpeza, deduplicação, tokenização em shards binários/`memmap`).
4. **Arquitetura Llama (~100M) em PyTorch puro** (implementação modular, contagem exata de parâmetros e testes de shape/causalidade/paridade).
5. **Loop de pré-treinamento** (AdamW, cosine decay + warmup, gradient accumulation, `bf16`, checkpointing e métricas).
6. **Avaliação do modelo base** (validação, perplexidade e testes de geração em pt-BR).
7. **SFT (Supervised Fine-Tuning)** (dataset aberto de instruções em pt-BR, template de chat, mascaramento de loss no prompt e treino).
8. **Exportação e validação GGUF** (conversão para Hugging Face, conversão/quantização para GGUF e execução local no `llama.cpp`).
