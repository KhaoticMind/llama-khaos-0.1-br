# 23 — Etapa 5 (Parte 4): `train/trainer.py` — O loop completo e primeiro Smoke Test

> **Por que este capítulo existe?** Este é o "painel principal" do pré-treinamento (no espírito do `model.fit()` do Keras): ele conecta `LlamaForCausalLM`, `MemmapBatchSampler`, `AdamW` e `get_cosine_lr` — adicionando `bf16`, *gradient clipping*, métricas de perplexidade, checkpoints retomáveis e geração de amostras em pt-BR.

Arquivos criados:
- [`src/llama_khaos/train/trainer.py`](../src/llama_khaos/train/trainer.py) — orquestração do loop, avaliação, preview e checkpoints
- [`scripts/pretrain.py`](../scripts/pretrain.py) — CLI legível para rodar na GPU ou CPU (`--smoke-test`, `--resume`)
- [`tests/test_train.py`](../tests/test_train.py) — teste ponta a ponta em CPU provando queda da *loss* e retomada de checkpoint

---

## 1. O que acontece em cada passo (`step`) do `pretrain()`

```text
  1. Calcula `lr` do passo (get_cosine_lr) e aplica no AdamW
         │
         ▼
  2. Repete `grad_accum_steps` vezes:
       • lê micro-lote (x, y) do train.bin (MemmapBatchSampler)
       • forward em `bf16` (autocast na GPU) -> calcula cross-entropy loss
       • `scaled_loss = loss / grad_accum_steps` -> `scaled_loss.backward()`
         │
         ▼
  3. Gradient Clipping (`max_norm = 1.0`) -> trava picos extremos de gradiente
         │
         ▼
  4. `optimizer.step()` -> atualiza os 100.685.568 pesos!
         │
         ▼
  5. Periodicamente: loga `metrics.jsonl`, mede `val_loss` no `val.bin`,
     gera um trecho em pt-BR e salva `best.pt` / `latest.pt` (de forma atômica)
```

---

## 2. Como ler as métricas no terminal (`loss` e **Perplexidade**)

- **`loss` (Cross-Entropy):** quanto menor, melhor.
  - Em um modelo aleatório com `16.384` tokens, o chute cego teórico dá `loss ≈ ln(16.384) ≈ 9,70`.
- **`ppl` (Perplexidade = `e^loss`):** tem uma intuição muito clara — *"entre quantos tokens diferentes o modelo ainda fica em dúvida, em média, a cada posição?"*
  - `ppl ≈ 16.384` → chute completamente cego.
  - `ppl ≈ 100` → já filtrou 99% do vocabulário.
  - `ppl ≈ 15..25` → já gera português fluente e coerente!
- **Avaliação determinística (`val_loss`):** a cada avaliação, `evaluate_loss()` reinicia o amostrador de validação com uma *seed* fixa — assim toda medição avalia **exatamente os mesmos lotes inéditos** do `val.bin`, garantindo que a escolha do `best.pt` reflita melhora real do modelo (e não variação na dificuldade dos textos).
- **Checkpoints (`best.pt` e `latest.pt`):** guardam modelo + estado do otimizador + número do passo + **estados dos geradores aleatórios (`train_rng_state`, `torch_rng_state`, `cuda_rng_state`)**, gravados via arquivo `.part` atômico. Assim, retomar com `--resume checkpoints/pretrain/latest.pt` continua exatamente de onde parou — **sem repetir os lotes já sorteados** (comprovado em `test_resume_matches_continuous_run_exactly`!).

---

## 3. Primeiro Smoke Test real (100% em CPU, `0.00 GiB` VRAM)

Antes de rodar na RTX 5060 Ti (que estava ocupada no momento), executamos um *smoke test* de **5 passos 100% em CPU** (`CUDA_VISIBLE_DEVICES=""`) no modelo real de **`100.685.568` parâmetros** lendo os shards reais (`2,215B` / `0,756B` tokens):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/pretrain.py \
  --device cpu --max-steps 5 --warmup-steps 2 \
  --micro-batch-size 1 --grad-accum-steps 1 --seq-len 128 \
  --output-dir checkpoints/smoke_cpu
```

Resultado real (`22s` totais):

```text
step  1/5 | loss 9.8705 (ppl 19350.9) | lr 3.00e-04 | grad 45.92 |  81 tok/s | vram 0.00 GiB
step  5/5 | loss 9.4831 (ppl 13135.6) | lr 1.95e-04 | grad  5.64 | 100 tok/s | vram 0.00 GiB
[val] step 5 | val_loss 8.9967 (ppl 8076.6)
[sample] A inteligência artificial no Brasil ar outros!\n. que,,,,, Des,,,,mental que e morf,inossa o, a pec.,, mundoinossa,,,,,.,,,
```

Mesmo em apenas **5 passos**:
- A *loss* já começou a cair (`9,87 → 9,48` no treino; **`8,99` / `ppl 8.076`** na validação *held-out* — metade da perplexidade inicial!).
- A primeira amostra gerada já favoreceu tokens super frequentes do português (`que`, `,`, `e`, `o`, `a`, `.`).
- `best.pt`, `latest.pt` e `metrics.jsonl` foram salvos com sucesso.

## 4. Benchmark real na RTX 5060 Ti (`100` passos em `bf16` — `6,55M` tokens)

Com a GPU liberada, rodamos `100` passos na configuração real de pré-treinamento (`micro_batch = 8 × grad_accum = 8 × seq_len = 1.024 = 65.536` tokens/step, `bf16=True`, sem `--compile`):

```bash
.venv/bin/python scripts/pretrain.py \
  --device cuda --max-steps 100 --warmup-steps 20 \
  --micro-batch-size 8 --grad-accum-steps 8 --seq-len 1024 \
  --output-dir checkpoints/smoke_gpu_100
```

| Métrica | 100 passos CPU (`12,8k` tok) | **100 passos RTX 5060 Ti `bf16` (`6,55M` tok)** |
| :--- | :---: | :---: |
| **Tempo total** | `2m 07s` | **`4m 00s`** |
| **Velocidade** | `~130 tok/s` | **`~31.200 tok/s`** (`~240×` mais rápido!) |
| **VRAM de pico** | `0,00 GiB` | **`7,82 GiB`** (de `15,50 GiB`) |
| **`train_loss` final** | `7,6303` (`ppl 2.059`) | **`6,5372` (`ppl 690,4`)** |
| **`val_loss` fixa (*held-out*)** | `7,8834` (`ppl 2.652`) | **`6,5399` (`ppl 692,2`)** |

Com `~31,2k tok/s` (sem `--compile`), o pré-treinamento completo de **`2,0B` tokens** (Chinchilla) fica estimado em **`~17,8 horas`** (`30.500` steps) — e ainda temos `~7,7 GiB` de VRAM sobrando para acelerar com `--compile`!

> **Em resumo (1 frase):** o `train/trainer.py` orquestra o loop completo de pré-treinamento — combinando `bf16`, acumulação de gradientes, *gradient clipping*, avaliação *held-out* fixa, amostras em pt-BR e checkpoints determinísticos — já validado em CPU e a `31,2k tok/s` na RTX 5060 Ti.

---

**E agora?** Vamos entender em detalhes como transformamos os *logits* do modelo em texto real na geração (e como funciona o limite de `1.024` tokens no `llama.cpp`)!

[← 22 — Etapa 5 (Parte 3): `train/optim.py`](22-treino-3-optim.md) · [Índice](index.md) · **Próximo:** [24 — Etapa 6: Geração de Texto, Decodificação e Limite de Contexto →](24-etapa-6-geracao.md)
