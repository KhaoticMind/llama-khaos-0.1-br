# 30 — Benchmark ENEM Challenge (`0-shot`): Modelo Base (e Preparação para Base vs. SFT)

> **Resumo em 1 frase:** Avaliamos o **`llama-khaos-0.1-br` (Modelo Base)** nas **`1.431` questões válidas** do **`eduagarcia/enem_challenge`** (`2009–2023`) em apenas **`26,5 segundos`** na RTX 5060 Ti, atingindo **`28,09% ± 1,19%` (`acc_norm`)** e **`25,58%` (`acc`)** — **`+8,09` pontos percentuais acima do chute cego (`20,0%`)**, superando o acaso em **todos os 11 anos de prova**!

---

## 1. Como funciona a avaliação `0-shot` por *Log-Likelihood*?

Em vez de pedir para o modelo gerar uma letra livre (o que em modelos **base** sem SFT falha muito porque eles continuam a frase em vez de responder "C"), usamos o método padrão da literatura (o mesmo do `lm-evaluation-harness` / *Open Portuguese LLM Leaderboard*):

1. Montamos o enunciado em `0-shot` (sem exemplos extras, cabendo em `99,93%` das questões dentro do nosso contexto de `1.024` tokens):
   ```text
   Questão: <enunciado do ENEM>
   Resposta:
   ```
2. Para cada uma das **5 alternativas** (`A, B, C, D, E`), calculamos a soma das log-probabilidades que o modelo atribui aos tokens daquela alternativa logo após `Resposta:`:
   - **`acc` (acurácia bruta):** escolhe a alternativa com maior soma de log-probabilidades (`Σ log P(token)`).
   - **`acc_norm` (acurácia normalizada — métrica principal):** divide a soma pelo número de caracteres da alternativa, evitando favorecer artificialmente alternativas curtas demais.

### Por que `scripts/eval_enem.py` usa o formato Hugging Face?
O módulo [`src/llama_khaos/eval/enem.py`](../src/llama_khaos/eval/enem.py) e a CLI [`scripts/eval_enem.py`](../scripts/eval_enem.py) carregam qualquer modelo via `AutoModelForCausalLM`. Isso garante comparação **100% justa** (mesmo dataset em revisão fixa, mesmo prompt, mesma métrica) entre:
- `llama-khaos-0.1-br` **Base** vs. **SFT**, e
- outros modelos abertos em pt-BR (independentemente do tokenizador usado por cada um!).

---

## 2. Como rodar o benchmark (Base, SFT ou qualquer modelo HF)

O dataset [`eduagarcia/enem_challenge`](https://huggingface.co/datasets/eduagarcia/enem_challenge) é baixado automaticamente na revisão fixa `e7e3c60c4ac4e628a07793f8ee26b5919022da0e` (`1.432` registros, `1` anulado → **`1.431` questões válidas**).

```bash
# 1) Modelo Base (já executado!)
.venv/bin/python scripts/eval_enem.py \
  --model-dir outputs/hf/llama-khaos-0.1-br-base \
  --device cuda \
  --output-json outputs/eval/enem_base_0shot.json

# 2) Modelo SFT (após concluir o Marco B e exportar para HF!)
.venv/bin/python scripts/eval_enem.py \
  --model-dir outputs/hf/llama-khaos-0.1-br-sft \
  --device cuda \
  --output-json outputs/eval/enem_sft_0shot.json
```

---

## 3. Resultados Reais — Modelo Base (`llama-khaos-0.1-br-base`)

| Modelo | Questões | Truncadas (`>1024`) | Chute cego | `acc` | **`acc_norm`** | Tempo (RTX 5060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Chute aleatório (5 opções)* | `1.431` | — | `20,00%` | `20,00%` | `20,00%` | — |
| **`llama-khaos-0.1-br` (Base)** | **`1.431`** | `1` (`0,07%`) | `20,00%` | **`25,58%`** | **`28,09% ± 1,19%`** | **`26,51 s`** |
| `llama-khaos-0.1-br` (SFT) | `1.431` | *(pendente Marco B)* | `20,00%` | *—* | *—* | *—* |

> **Leitura estatística:** `28,09%` com erro padrão de `±1,19%` está **`~6,8` desvios padrão acima do acaso (`20,0%`)** — prova concreta de que o pré-treino de `2B` tokens em `100M` parâmetros absorveu compreensão real de português e conhecimento de mundo suficiente para distinguir alternativas corretas no ENEM!

### Quebra por ano de prova (`2009–2023`)

| Ano | Questões | `acc` (Base) | `acc_norm` (Base) |
| :---: | :---: | :---: | :---: |
| `2009` | `115` | `21,74%` | `32,17%` |
| `2010` | `117` | `17,09%` | `23,08%` |
| `2011` | `117` | `21,37%` | `29,91%` |
| `2012` | `116` | `25,00%` | `26,72%` |
| `2013` | `108` | `34,26%` | `21,30%` |
| `2014` | `109` | `21,10%` | `33,94%` |
| `2015` | `119` | `25,21%` | `26,89%` |
| `2016` | `244` | `28,28%` | `30,74%` |
| `2017` | `116` | `23,28%` | `21,55%` |
| `2022` | `135` | `33,33%` | `30,37%` |
| `2023` | `135` | `26,67%` | `28,89%` |
| **Total** | **`1.431`** | **`25,58%`** | **`28,09%`** |

---

## Próximo Passo

Rodar o **Marco B (SFT em pt-BR)** sobre `checkpoints/pretrain/best.pt`, exportar `outputs/hf/llama-khaos-0.1-br-sft` e repetir exatamente o comando acima para preencher a linha do **SFT** na tabela comparativa!
