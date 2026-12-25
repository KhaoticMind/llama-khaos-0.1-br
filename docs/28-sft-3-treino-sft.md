# 28 — Parte VII (SFT 3): `sft/trainer.py` e `scripts/sft.py` — O Ajuste Fino em Ação

> **Por que este capítulo existe?** Com o template + máscara `-100` (Cap. 26) e os dados filtrados com *padding dinâmico* (Cap. 27), agora montamos o **loop de SFT** — pronto para transformar o nosso **Modelo Base** (depois do pré-treinamento completo na GPU) em um assistente conversacional em pt-BR, e comparar os dois lado a lado!

Arquivos criados:
- [`src/llama_khaos/sft/trainer.py`](../src/llama_khaos/sft/trainer.py) — `SFTConfig`, carregamento do Modelo Base, loop de épocas e avaliação SFT fixa
- [`scripts/sft.py`](../scripts/sft.py) — CLI legível para rodar o SFT sobre qualquer checkpoint base
- [`tests/test_sft.py`](../tests/test_sft.py) — suíte completa em CPU (provando máscara `-100`, filtro `instruct_int_score >= 4`, *padding dinâmico* e execução ponta a ponta)

---

## 1. Quatro diferenças entre Pré-treinamento e SFT

| Aspecto | Pré-treinamento (Parte V) | **SFT (Parte VII)** |
| :--- | :--- | :--- |
| **Ponto de partida** | Pesos aleatórios | **Pesos do Modelo Base (`best.pt`)** — otimizador começa zerado! |
| **Taxa de aprendizado (`max_lr`)** | `6e-4` (passos largos) | **`5e-5` (12× menor!)** para refinar sem "apagar" o português já aprendido |
| **Cálculo da *loss*** | Todos os tokens | **Apenas tokens do `<|assistant|>` + `<|end|>`** (prompt mascarado com `-100`) |
| **Duração** | ~`2,0B` tokens (~30.500 steps) | **1 a 3 épocas** em conversas de alta qualidade (minutos na GPU!) |

---

## 2. Por que rodamos Pré-treino completo → Avaliação Base → SFT → Comparação?

Em vez de misturar tudo de uma vez, fazemos **entregas parciais comparáveis**:

1. **Marco A — Modelo Base (`llama-khaos-0.1-br-base`):**
   Rodamos o pré-treinamento completo na RTX 5060 Ti (`bf16`), medimos `val_loss` / `ppl`, salvamos amostras reais e exportamos o **`.gguf` do Modelo Base**.
2. **Marco B — Modelo SFT (`llama-khaos-0.1-br-chat`):**
   Rodamos [`scripts/sft.py`](../scripts/sft.py) a partir do `best.pt` do Modelo Base, exportamos o **`.gguf` do Modelo SFT** (já com `chat_template` Jinja2 embutido!) e comparamos **lado a lado nos mesmos prompts** o quanto o SFT melhorou (ou alterou) o comportamento do modelo!

### Comandos prontos (para rodar após o pré-treinamento completo)

```bash
# 1. Baixar os 3 subconjuntos pt-BR (general, summarization, rewriting — ~1,73 GiB)
.venv/bin/python scripts/download_sft.py

# 2. Rodar SFT a partir do melhor checkpoint do Modelo Base
.venv/bin/python scripts/sft.py \
  --base-checkpoint checkpoints/pretrain/best.pt \
  --sft-parquets \
    data/raw/gigaverbo-v2-sft/general/train-00000-of-00003.parquet \
    data/raw/gigaverbo-v2-sft/summarization/train-00000-of-00001.parquet \
    data/raw/gigaverbo-v2-sft/rewriting/train-00000-of-00001.parquet \
  --epochs 2 --output-dir checkpoints/sft

# 3. Exportar o modelo SFT para GGUF (já com chat_template!)
.venv/bin/python scripts/export_gguf.py \
  --checkpoint checkpoints/sft/best.pt \
  --hf-dir outputs/hf/llama-khaos-0.1-br-sft \
  --outfile outputs/gguf/llama-khaos-0.1-br-sft-f16.gguf
```

## 3. Smoke Test real de SFT em CPU (`20` passos em `21s`, `0.00 GiB` VRAM)

Antes de rodar em escala, validamos o pipeline SFT inteiro em CPU (`CUDA_VISIBLE_DEVICES=""`) partindo do checkpoint `checkpoints/smoke_gpu_100/latest.pt` sobre `40` exemplos reais do `rewriting` (`2` épocas, `20` passos):

- **`sft_loss`:** `7,3258` → `6,1232` (passo 10) → **`4,8921`** (passo 20)
- **`val_sft`:** **`5,8840`**

### Mudança real de comportamento (antes vs. depois, mesma pergunta e mesma `seed = 42`)

Pergunta formatada com `<|system|>` / `<|user|>` / `<|assistant|>`:
> *"Explique em poucas palavras o que é a fotossíntese."*

- **ANTES do SFT (`smoke_gpu_100`):** gerou **`40/40` tokens sem parar (`<|end|>` = `False`)**:
  `'\nSr\nO que o que se no tempo no objetivo de suas os dos ser com a necessidade de todos o seu ponto. O uma partir da sua época, que o que, com a'`
- **DEPOIS do SFT (`smoke_sft_cpu`, apenas `20` passos!):** gerou **`6/40` tokens e parou sozinho (`<|end|>` = `True`)**:
  `'A pesquisa uma partir.'`

Mesmo em um teste minúsculo de 21 segundos (onde o modelo base ainda não sabe fatos), **o SFT já provou seu efeito**: o modelo aprendeu o formato de turno e aprendeu a emitir **`<|end|>`** na hora de encerrar a resposta!

> **Em resumo (1 frase):** o `sft/trainer.py` carrega os pesos do Modelo Base e refina o modelo com taxa de aprendizado baixa (`5e-5`) apenas sobre as respostas do assistente (`-100` no prompt), salvando checkpoints no mesmo formato compatível com `generate.py` e `export_gguf.py` para compararmos Base vs. SFT lado a lado.

---

**E agora?** **100% do código do pipeline completo está pronto, testado e documentado!** O próximo passo é a **Parte VIII — Treinamento em Escala na RTX 5060 Ti**: pré-treinamento completo do Modelo Base → GGUF Base → SFT → GGUF SFT → comparação final!

[← 27 — SFT 2: Dados e `sft/dataset.py`](27-sft-2-dados-e-dataset.md) · [Índice](index.md)
