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

## Arquitetura Alvo (`~100,7M` parâmetros)

| Hiperparâmetro | Valor | Papel |
| :--- | :---: | :--- |
| `vocab_size` | `16.384` | BPE nativo em pt-BR (`ByteLevel`) |
| `hidden_size` | `768` | Dimensão interna (`d_model`) |
| `num_layers` | `14` | Blocos Transformer (Pre-Norm Llama) |
| `num_attention_heads` / `num_key_value_heads` | `12` / `4` | GQA 3:1 (`head_dim = 64`) |
| `intermediate_size` | `2.048` | MLP SwiGLU |
| `max_seq_len` | `1.024` | Janela de contexto inicial |
| `tie_word_embeddings` | `True` | Compartilha `embed_tokens` e `lm_head` |
| **Total exato** | **`100.685.568`** | **~201 MB em `bf16`** |

## Roadmap

- [x] **Etapa 1:** Setup do repositório, `.venv` local, `docs/00-visao-geral.md` e validação PyTorch/CUDA
- [x] **Etapa 2:** Tokenizador nativo em pt-BR (`16.384`) — ver [`docs/09-etapa-2-tokenizador.md`](docs/09-etapa-2-tokenizador.md) (`4,24 B/tok`, `1,528 tok/palavra`, `100%` round-trip)
- [x] **Etapa 3:** Pipeline de dados abertos para pré-treinamento (`2,215B` tokens treino + `0,756B` validação em `uint16`/`memmap`) — ver [`docs/10-etapa-3-shards.md`](docs/10-etapa-3-shards.md)
- [x] **Etapa 4:** Arquitetura Llama (`100.685.568` parâmetros) modular em PyTorch puro com paridade 1:1 com `transformers.LlamaForCausalLM` — ver [`docs/19-peca-7-model.md`](docs/19-peca-7-model.md)
- [x] **Etapa 5:** Loop de pré-treinamento modular (`bf16`, AdamW, cosine decay, gradient accumulation, checkpoints `--resume`) validado em smoke test CPU — ver [`docs/20-treino-1-config.md`](docs/20-treino-1-config.md) .. [`docs/23-treino-4-trainer.md`](docs/23-treino-4-trainer.md)
- [x] **Etapa 6:** Geração em pt-BR (`scripts/generate.py`), `temperature`/`top-k`/`greedy`, limite de contexto e comparativo `1 → 10 → 100` passos — ver [`docs/24-etapa-6-geracao.md`](docs/24-etapa-6-geracao.md)
- [ ] **Etapa 7:** SFT (Supervised Fine-Tuning) com dataset aberto de instruções em pt-BR (`Polygl0t/gigaverbo-v2-sft`)
- [x] **Etapa 8:** Exportação para Hugging Face → GGUF e validação ao vivo no `llama.cpp` (`192,65 MiB`, `104,37 tok/s` em CPU) — ver [`docs/25-exportacao-hf-e-gguf.md`](docs/25-exportacao-hf-e-gguf.md)
