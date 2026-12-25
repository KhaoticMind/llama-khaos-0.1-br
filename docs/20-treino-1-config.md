# 20 — Etapa 5 (Parte 1): `train/config.py` — A ficha do pré-treinamento

> **Por que este capítulo existe?** Assim como a arquitetura do modelo começa com [`model/config.py`](13-peca-1-config.md), o pré-treinamento começa com a sua própria ficha técnica: todos os hiperparâmetros explícitos, calculados e versionados em um só lugar.

Arquivo criado: [`src/llama_khaos/train/config.py`](../src/llama_khaos/train/config.py)

---

## 1. O segredo do tamanho do lote: `micro_batch × grad_accum × seq_len`

Para treinar um LLM de forma estável, queremos atualizar os pesos depois de ver um lote grande — no nosso caso, **`65.536` tokens por passo** (`64` sequências de `1.024` tokens).

Se tentássemos colocar `64` sequências de `1.024` tokens de uma só vez na RTX 5060 Ti (16 GB VRAM), a memória estouraria (*OOM — Out of Memory*).

A solução clássica é o **Gradient Accumulation (Acumulação de Gradientes)**:
- Processamos apenas **`micro_batch_size = 8`** sequências por vez na GPU.
- Acumulamos (somamos) os gradientes por **`grad_accum_steps = 8`** micro-rodadas seguidas.
- Só então atualizamos os pesos **1 vez**!

```text
  8 sequências × 8 acumulações × 1.024 tokens = 65.536 tokens por passo real
```

Matematicamente, o resultado é **idêntico** a um lote gigante de `64` sequências — gastando apenas `1/8` da VRAM de ativações!

---

## 2. Cada hiperparâmetro explicado

| Campo | Valor padrão | Para que serve |
| :--- | :---: | :--- |
| `seq_len` | `1.024` | Tamanho da janela de contexto lida do `train.bin` / `val.bin`. |
| `micro_batch_size` | `8` | Quantas sequências entram juntas na GPU em cada passada. |
| `grad_accum_steps` | `8` | Quantas micro-passadas acumulamos antes de atualizar os pesos. |
| `max_lr` / `min_lr` | `6e-4` / `6e-5` | Pico e piso da taxa de aprendizado (*warmup → cosine decay*). |
| `weight_decay` | `0.1` | Pequeno "freio" nos pesos 2D para ajudar a generalizar. |
| `beta1` / `beta2` | `0.9` / `0.95` | Suavização das médias móveis do otimizador AdamW (padrão Llama). |
| `grad_clip` | `1.0` | Teto máximo da norma dos gradientes (evita picos que estragam o treino). |
| `warmup_steps` | `500` | Passos iniciais subindo o `lr` devagar até `max_lr`. |
| `max_steps` | `30.500` | Total de passos planejados (`30.500 × 65.536 ≈ 2,0B` tokens — alvo Chinchilla!). |
| `use_bf16` | `True` | Usa precisão mista `bfloat16` na GPU (mais rápido e metade da memória). |
| `seed` | `42` | Semente fixa para reprodutibilidade. |

> **Em resumo (1 frase):** o `train/config.py` centraliza todos os hiperparâmetros do pré-treinamento — incluindo o truque `micro_batch × grad_accum` para simular lotes de `65.536` tokens dentro de 16 GB de VRAM e o plano de `~2,0B` tokens (Chinchilla).

---

**E agora?** Com as regras do treino definidas, precisamos alimentar o modelo com lotes `(x, y)` direto dos `2,215B` tokens em disco sem estourar a RAM — é o que faz o [`train/dataset.py`](21-treino-2-dataset.md)!

[← 19 — Peça 7: `model.py`](19-peca-7-model.md) · [Índice](index.md) · **Próximo:** [21 — Etapa 5 (Parte 2): `train/dataset.py` →](21-treino-2-dataset.md)
