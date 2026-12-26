# llama-khaos-0.1-br

Construindo, passo a passo e de forma didática, um modelo de linguagem de **~0.1B (100M) parâmetros**, nativamente em **português do Brasil (pt-BR)**, treinado **100% localmente**, com arquitetura compatível com o padrão **Llama** para exportação em **GGUF** e execução no **`llama.cpp`**.

> Projeto aberto para estudo e reprodutibilidade: pré-treinamento (base) + SFT (instruções/chat), utilizando apenas dados 100% abertos.
>
> **Pesos e GGUF no Hugging Face Hub:**
> - **Chat / SFT (pronto para conversar):** [`KhaoticMind/llama-khaos-0.1-br`](https://huggingface.co/KhaoticMind/llama-khaos-0.1-br)
> - **Modelo Base (pré-treino puro, `2B` tokens):** [`KhaoticMind/llama-khaos-0.1-br-base`](https://huggingface.co/KhaoticMind/llama-khaos-0.1-br-base)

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
│       ├── eval/           # Benchmarks em pt-BR (ENEM Challenge 0-shot)
│       ├── export/         # Conversão para Hugging Face / GGUF
│       ├── model/          # Blocos Llama isolados + montagem geral
│       ├── sft/            # Template de chat, máscara -100, bucketing e SFT
│       ├── tokenizer/      # Tokenizador BPE nativo em pt-BR
│       └── train/          # Loop de pré-treinamento e otimizador
├── tests/                  # Testes unitários rápidos (shapes, causalidade, etc.)
├── AGENTS.md               # Decisões e diretrizes do projeto
└── pyproject.toml          # Dependências e configuração do projeto (uv)
```

## Ambiente Local

Configurado com `.venv` local via [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
uv sync --extra data --extra dev
uv run python scripts/check_env.py
```

*(Use `--extra data` para baixar/processar datasets e `--extra dev` para rodar `pytest` e `ruff`.)*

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

## Roadmap *(entregas parciais validadas passo a passo)*

- [x] **Parte I–II:** Setup, `.venv`, tokenizador BPE nativo em pt-BR (`16.384`, `4,24 B/tok`, `100%` round-trip) e shards `uint16`/`memmap` (`2,215B` treino + `0,756B` validação) — [`docs/00`](docs/00-visao-geral.md) .. [`docs/10`](docs/10-etapa-3-shards.md)
- [x] **Parte III–IV:** Arquitetura Llama (`100.685.568` parâmetros) modular em PyTorch puro com paridade 1:1 com `transformers.LlamaForCausalLM` — [`docs/11`](docs/11-atencao-e-o-passado.md) .. [`docs/19`](docs/19-peca-7-model.md)
- [x] **Parte V:** Loop de pré-treinamento modular (`bf16`, AdamW, cosine decay, `resume` determinístico) — validado na RTX 5060 Ti:
  - *Eager* (sem `--compile`): **`31,2k tok/s`**, **`7,82 GiB` VRAM** (~`17,8 h` p/ `2B` tokens)
  - Com `--compile` (Triton/Inductor): **`45k–49k tok/s`**, **`5,44 GiB` VRAM** (~`11–12 h` p/ `2B` tokens) — [`docs/20`](docs/20-treino-1-config.md) .. [`docs/23`](docs/23-treino-4-trainer.md)
- [x] **Parte VI:** Geração (`scripts/generate.py`) + Exportação Hugging Face → GGUF validada ao vivo no `llama.cpp` (`192,65 MiB`, `104,37 tok/s` em CPU) — [`docs/24`](docs/24-etapa-6-geracao.md) .. [`docs/25`](docs/25-exportacao-hf-e-gguf.md)
- [x] **Parte VII:** Pipeline completo de SFT em pt-BR (`Polygl0t/gigaverbo-v2-sft`, máscara `-100`, arrays compactos, *length bucketing*, `--resume`, `chat_template` Jinja2) — [`docs/26`](docs/26-sft-1-template-e-mascara.md) .. [`docs/28`](docs/28-sft-3-treino-sft.md)
- [x] **Parte VIII — Marco A (Modelo Base completo):** Pré-treinamento de **`~2,0B` tokens** concluído em **`12h 41m`** na RTX 5060 Ti (`val_loss = 2,8681`, `val_ppl = 17,6`, `0,976 BPB`) + GGUF Base (`f16` / `Q8_0`, **`1.387 tok/s`** em CUDA no `llama.cpp`) — [`docs/29`](docs/29-pretreino-resultados.md)
- [x] **Parte VIII — Marco B (SFT completo):** `100.000` conversas balanceadas em pt-BR (`70% general`, `20% summarization`, `10% rewriting`) × `2` épocas em **`45m 34s`** (`val_loss = 1,7737`) + GGUF Chat/SFT (`Q8_0`, `102,08 MiB`, **`357 tok/s`** em CPU no `llama-cli`) — [`docs/31`](docs/31-sft-resultados-e-comparacao.md)
- [x] **Parte IX (Benchmark em pt-BR — Base vs. SFT):** ENEM Challenge `0-shot` (`1.431` questões) auditado com 4 métricas — **Base `acc_pmi = 23,83%`** vs. **SFT `acc_pmi = 23,48%`** (zero *catastrophic forgetting*!) e `acc_letter` subindo `17,68% → 19,43%` — [`docs/30`](docs/30-benchmark-enem.md)

## Licença

- **Código-fonte:** [MIT License](LICENSE)
- **Documentação didática (`docs/`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (livre para usar, compartilhar e adaptar com atribuição)
- **Datasets abertos utilizados:** regidos pelas respectivas licenças originais registradas em [`configs/datasets_manifest.json`](configs/datasets_manifest.json) (`Apache-2.0`, `CC-BY-SA-4.0`, etc.)
