# llama-khaos-0.1-br

Construindo, passo a passo e de forma didática, um modelo de linguagem de **~0.1B (100M) parâmetros**, nativamente em **português do Brasil (pt-BR)**, treinado **100% localmente**, com arquitetura compatível com o padrão **Llama** para exportação em **GGUF** e execução no **`llama.cpp`**.

> Projeto aberto para estudo e reprodutibilidade: pré-treinamento (base) + SFT (instruções/chat), utilizando apenas dados 100% abertos.

## Filosofia do Repositório

Aprender **em camadas (top-down)**:

1. **Visão geral:** entenda o fluxo inteiro de ponta a ponta em [`docs/index.md`](docs/index.md) (comece por [`docs/00-visao-geral.md`](docs/00-visao-geral.md)).
2. **Montagem legível:** cada bloco do modelo vive em seu próprio arquivo pequeno (`src/llama_khaos/model/`), e o arquivo principal conecta todas as peças de forma clara e declarativa.
3. **Engine por baixo dos panos:** PyTorch puro, sem caixas-pretas — com mapeamento direto para o formato Hugging Face (`LlamaForCausalLM`) e GGUF (`llama.cpp`).

## Estrutura de Pastas

```text
llama-khaos-0.1-br/
├── configs/                # Configurações explícitas (modelo, pré-treino, SFT)
├── docs/                   # Documentação didática de cada etapa
│   └── 00-visao-geral.md   # Mapa completo do pipeline em camadas
├── scripts/                # Pontos de entrada curtos (verificação, treino, geração)
│   └── check_env.py        # Smoke test do ambiente Python + PyTorch + CUDA
├── src/
│   └── llama_khaos/
│       ├── data/           # Download, limpeza e shards binários
│       ├── export/         # Conversão para Hugging Face / GGUF
│       ├── model/          # Blocos Llama isolados + montagem geral
│       ├── tokenizer/      # Tokenizador BPE nativo em pt-BR
│       └── train/          # Loop de pré-treinamento e SFT
├── tests/                  # Testes unitários rápidos (shapes, causalidade, etc.)
├── AGENTS.md               # Decisões e diretrizes do projeto
└── pyproject.toml          # Dependências e configuração do projeto (uv)
```

## Ambiente Local

Configurado com `.venv` local via [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
uv sync
uv run python scripts/check_env.py
```

Hardware de referência usado no desenvolvimento:
- **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
- **CPU:** AMD Ryzen 7 5700X (8 cores / 16 threads)
- **RAM:** 31 GiB
- **Python:** 3.13.5

## Roadmap

- [x] **Etapa 1:** Setup do repositório, `.venv` local, `docs/00-visao-geral.md` e validação PyTorch/CUDA
- [ ] **Etapa 2:** Tokenizador nativo em pt-BR (BPE compatível com HF/GGUF)
- [ ] **Etapa 3:** Pipeline de dados abertos para pré-treinamento (shards binários/`memmap`)
- [ ] **Etapa 4:** Arquitetura Llama (~100M) modular em PyTorch puro
- [ ] **Etapa 5:** Loop de pré-treinamento (`bf16`, cosine decay, gradient accumulation)
- [ ] **Etapa 6:** Avaliação do modelo base (perplexidade e geração em pt-BR)
- [ ] **Etapa 7:** SFT (Supervised Fine-Tuning) com dataset aberto de instruções em pt-BR
- [ ] **Etapa 8:** Exportação para Hugging Face → GGUF e teste no `llama.cpp`
