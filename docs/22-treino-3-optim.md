# 22 — Etapa 5 (Parte 3): `train/optim.py` — AdamW e Warmup + Cosine Decay

> **Por que este capítulo existe?** Depois que o modelo erra uma previsão e o *backpropagation* calcula em qual direção mexer cada um dos `100.685.568` pesos, duas perguntas decidem se o treino converge bonito ou desanda: **como atualizar os pesos** (`AdamW`) e **qual o tamanho do passo em cada momento** (`Warmup + Cosine Decay`).

Arquivo criado: [`src/llama_khaos/train/optim.py`](../src/llama_khaos/train/optim.py)
Testes unitários: [`tests/test_train.py`](../tests/test_train.py) (`test_cosine_lr_schedule_warmup_peak_and_floor`, `test_adamw_splits_decay_and_no_decay_params`)

---

## 1. O otimizador **AdamW** (`build_adamw_optimizer`)

O **AdamW** é o padrão de quase todo LLM moderno:
- Mantém duas médias móveis por peso (`beta1 = 0.9`, `beta2 = 0.95`), adaptando o tamanho do passo para cada parâmetro automaticamente.
- Aplica **`weight_decay = 0.1`**: um pequeno "freio" que puxa pesos grandes levemente em direção a zero a cada passo, evitando que o modelo decore ruído e ajudando a generalizar melhor.

### Por que separamos os pesos em 2 grupos (`decay` vs. `no_decay`)?
Nem todo parâmetro deve receber esse freio!
- **Grupo `decay` (`weight_decay = 0.1`):** matrizes 2D (`embed_tokens`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Grupo `no_decay` (`weight_decay = 0.0`):** vetores 1D — no nosso Llama, exatamente os **`29` vetores `RMSNorm.weight`**! Se aplicássemos *weight decay* neles, ficaríamos encolhendo as escalas de normalização sem necessidade.

*(Bônus de velocidade: na GPU ativamos `fused=True`, que atualiza todos os pesos em um único kernel CUDA fundido — bem mais rápido!)*

---

## 2. A curva da taxa de aprendizado (`get_cosine_lr`)

A **taxa de aprendizado (`lr`)** é o "tamanho do passo" que o AdamW dá ao atualizar os pesos. Ela **não fica fixa** durante o treino — segue uma curva em duas fases:

```text
  lr
  6e-4 │        ╱‾‾‾‾╲
       │      ╱        ╲
       │    ╱            ╲
  6e-5 │  ╱                ╲________
       └────────────────────────────▶ step
         0   500            30.500
         warmup    cosine decay
```

1. **Warmup linear (`step 0 .. 499`):** começa bem baixinho e sobe em linha reta até `max_lr = 6e-4`.
   - *Por quê?* No passo `0`, os pesos são aleatórios e os gradientes são enormes e caóticos (no nosso smoke test, o gradiente do passo `1` foi `45,92`!). Começar devagar impede "trancos" que desestabilizam a rede logo na largada.
2. **Cosine Decay (`step 500 .. 30.500`):** desce suavemente em forma de curva cosseno até `min_lr = 6e-5` (10% do pico).
   - *Por quê?* No começo queremos passos largos para aprender rápido; perto do final, passos menores permitem fazer ajustes finos sem "passar do ponto".

> **Em resumo (1 frase):** o `train/optim.py` cria o otimizador **AdamW** aplicando `weight_decay` apenas nas matrizes 2D (poupando os `29` `RMSNorm`) e controla o tamanho de cada passo com **warmup linear seguido de decaimento cosseno**.

---

**E agora?** Todas as peças do treino (`config`, `dataset`, `optim`) estão prontas e testadas! No próximo capítulo ligamos tudo no painel principal: [`train/trainer.py`](23-treino-4-trainer.md) — e vemos o resultado real do nosso primeiro smoke test em CPU!

[← 21 — Etapa 5 (Parte 2): `train/dataset.py`](21-treino-2-dataset.md) · [Índice](index.md) · **Próximo:** [23 — Etapa 5 (Parte 4): `train/trainer.py` e Smoke Test →](23-treino-4-trainer.md)
