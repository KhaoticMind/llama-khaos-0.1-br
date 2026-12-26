# 31 — Marco B: Resultados do SFT em pt-BR e Comparação Final (`Base` vs. `SFT`)

> **Resumo em 1 frase:** O ajuste fino supervisionado (**SFT**) sobre o Modelo Base (`100.000` conversas balanceadas em pt-BR × `2` épocas, `6.126` passos) rodou em **`45m 34s`** na RTX 5060 Ti (`bf16` + *length bucketing*), derrubando `val_loss` continuamente até **`1,7737`**, ensinando o modelo a responder instruções, resumir, reescrever e parar no `<|end|>` **sem apagar o conhecimento do Modelo Base** (`acc_pmi` no ENEM praticamente empatado: `23,83%` vs. `23,48%`) — rodando no `llama.cpp` em `Q8_0` (`102,08 MiB`) a **`357 tok/s` na CPU**!

---

## 1. Receita Executada (Mistura Balanceada de `100.000` Conversas)

A partir do checkpoint final do pré-treino (`checkpoints/pretrain/best.pt`), filtrando apenas exemplos com `instruct_int_score >= 4` e `<= 1.024` tokens, usamos `--max-per-file` para garantir proporção equilibrada entre os 3 subconjuntos de `Polygl0t/gigaverbo-v2-sft`:

- **`70.000` de `general`** (`24k + 23k + 23k` nos 3 shards — `70%`)
- **`20.000` de `summarization`** (`20%`)
- **`10.000` de `rewriting`** (`10%`)

```bash
.venv/bin/python -u scripts/sft.py \
  --base-checkpoint checkpoints/pretrain/best.pt \
  --sft-parquets \
    data/raw/gigaverbo-v2-sft/general/train-00000-of-00003.parquet \
    data/raw/gigaverbo-v2-sft/general/train-00001-of-00003.parquet \
    data/raw/gigaverbo-v2-sft/general/train-00002-of-00003.parquet \
    data/raw/gigaverbo-v2-sft/summarization/train-00000-of-00001.parquet \
    data/raw/gigaverbo-v2-sft/rewriting/train-00000-of-00001.parquet \
  --max-per-file 24000 23000 23000 20000 10000 \
  --epochs 2 --micro-batch-size 8 --grad-accum-steps 4 \
  --max-lr 5e-5 --eval-interval 250 --log-interval 50 \
  --device cuda --output-dir checkpoints/sft
```

### Curva de Validação SFT (`2.000` conversas *held-out*)

Mesmo durante toda a **Época 2**, a `val_loss` continuou caindo monotonicamente — sem sinal de *overfitting*:

| Passo | Época | `val_loss` (SFT) |
| :---: | :---: | :---: |
| `250` | `1 / 2` | `2,0881` |
| `1.000` | `1 / 2` | `1,9261` |
| `2.000` | `1 / 2` | `1,8520` |
| `3.000` | `1 → 2` | `1,8125` |
| `4.500` | `2 / 2` | `1,7883` |
| `5.500` | `2 / 2` | `1,7778` |
| **`6.126`** | **`2 / 2`** | **`1,7737`** *(`final_sft_loss = 1,3256`)* |

- **Duração total:** **`45m 34s`** na RTX 5060 Ti (`bf16`, `98.000` treino / `2.000` val, lote efetivo `32`).

---

## 2. Comparação Lado a Lado: Modelo Base vs. Modelo SFT

Mesmos prompts (`temp = 0,7`, `top_k = 40`, `repetition_penalty = 1,15`, `seed = 42`):

| Tarefa | Pedido do usuário | **Modelo Base** | **Modelo SFT** |
| :--- | :--- | :--- | :--- |
| **Explicação** | *Me explique o que é segurança da informação.* | Emite `<\|end_of_text\|>` imediatamente (trata o ponto final como fim de documento!) | *"A segurança da informação refere-se ao processo de proteção das informações das pessoas contra acesso não autorizado, acesso a dados não autorizados ou violações de dados pessoais. Esta é uma técnica que ajuda os indivíduos a prevenir e combater ameaças à privacidade..."* |
| **Resumo** | *Resuma em uma frase: O Brasil é o maior país da América do Sul, possui uma população superior a 200 milhões de habitantes e tem Brasília como sua capital federal desde 1960.* | Emite `<\|end_of_text\|>` imediatamente | *"O Brasil é o maior país na América Latina, com população superior a 200 milhões de pessoas."* *(parou limpo em `20` tokens com `<\|end\|>`!)* |
| **Reescrita** | *Reescreva a frase a seguir de forma mais formal: A gente precisa terminar esse projeto logo porque o prazo tá acabando.* | Emite `<\|end_of_text\|>` imediatamente | *"A gente quer concluir este projeto assim que terminarmos, porque está chegando o momento de terminar."* *(parou limpo em `20` tokens com `<\|end\|>`!)* |

### Benchmark ENEM `0-shot` (`1.431` questões) — Resumo Base vs. SFT
*(Detalhes completos e auditoria de viés em [`docs/30-benchmark-enem.md`](30-benchmark-enem.md)):*

- **`acc_pmi` (sem viés de tamanho):** **`23,83%` (Base)** → **`23,48%` (SFT)** (`-0,35 pp`, empate técnico dentro da margem `± 1,12%` → **zero *catastrophic forgetting***!).
- **`acc_letter` (gabarito `A..E`):** `17,68%` (Base) → **`19,43%` (SFT)** (`+1,75 pp` de ganho no formato de múltipla escolha!).

---

## 3. Exportação GGUF Final (`f16` / `Q8_0`) e Execução no `llama.cpp`

| Arquivo | Quantização | Tamanho |
| :--- | :---: | :---: |
| `outputs/gguf/llama-khaos-0.1-br-sft-f16.gguf` | `F16` (`16,00 BPW`) | `192,65 MiB` |
| `outputs/gguf/llama-khaos-0.1-br-sft-q8_0.gguf` | `Q8_0` (`8,51 BPW`) | **`102,08 MiB`** |

### Como conversar no `llama-cli` (com `chat_template` Jinja2 embutido!)

```bash
/home/mancha/llama.cpp/build-cuda/bin/llama-cli \
  -m /home/mancha/llama-khaos-0.1-br/outputs/gguf/llama-khaos-0.1-br-sft-q8_0.gguf \
  -ngl 99 \
  -c 1024 -n 200 \
  --temp 0.7 --top-k 40 --repeat-penalty 1.15 \
  -r "<|end|>" \
  -sys "Você é o llama-khaos-0.1-br, um assistente útil que responde em português do Brasil."
```

*(Mesmo com `-ngl 0` **100% na CPU** no Ryzen 7 5700X, o `Q8_0` já rodou ao vivo a **`357,3 tokens/segundo`**!)*

---

## 4. Limitações Honestas da `v1` (e o que vem na `v2`)

1. **Conversas de turno único:** os 3 subconjuntos do `gigaverbo-v2-sft` usados aqui têm `0%` de diálogos multi-turno (`user → assistant` apenas). Embora nosso `sft/format.py` já suporte multi-turno, ensinar diálogos longos exigirá misturar um dataset multi-turno aberto em pt-BR (como **OASST1/2**, Apache 2.0).
2. **Escala de `100M` parâmetros:** português fluente e instruções simples funcionam muito bem, mas ainda há erros factuais e raciocínio limitado — próximos passos de escala e arquitetura estão registrados em [`docs/experimentos-futuros.md`](experimentos-futuros.md).
