# 21 — Etapa 5 (Parte 2): `train/dataset.py` — Lendo lotes `(x, y)` do `memmap`

> **Por que este capítulo existe?** Na [Etapa 3](10-etapa-3-shards.md) gravamos `2,215B` tokens (`4,13 GiB`) em `train.bin` e `0,756B` tokens (`1,41 GiB`) em `val.bin`. Agora precisamos de uma classe pequena e rápida que entregue lotes `(x, y)` de tamanho `[batch, seq_len]` para o modelo — **sem carregar gigabytes na RAM**.

Arquivo criado: [`src/llama_khaos/train/dataset.py`](../src/llama_khaos/train/dataset.py)
Testes unitários: [`tests/test_train.py`](../tests/test_train.py) (`test_memmap_sampler_shifts_targets_by_one`)

---

## 1. Como funciona o `MemmapBatchSampler`?

1. **Abre o `.bin` via `np.memmap(..., dtype=np.uint16, mode="r")`:**
   O sistema operacional mapeia o arquivo do SSD como se fosse um array comum, mas **só lê do disco as páginas exatas que pedirmos**.
2. **Sorteia `batch_size` posições iniciais `s` (com `seed` fixa):**
   Cada posição `s` marca o começo de uma janela dentro dos `2,215B` tokens.
3. **Fatia entrada (`x`) e gabarito (`y`) deslocado em 1 token:**
   ```text
     arquivo train.bin:  [ ..., t[s], t[s+1], t[s+2], ..., t[s+1023], t[s+1024], ... ]
                                  │◄───────── x (1.024 tokens) ────────►│
                                          │◄───────── y (1.024 tokens) ────────►│
   ```
   - `x = data[s : s + seq_len]` → o que entra no modelo
   - `y = data[s + 1 : s + 1 + seq_len]` → o gabarito que o modelo precisa prever em cada posição!
4. **Converte `uint16 → int64`:**
   No disco guardamos em `uint16` (2 bytes) para economizar espaço; na hora de passar para o `nn.Embedding` e `F.cross_entropy`, o PyTorch espera índices `int64` (`torch.long`).

---

## 2. O que fazem `pin_memory()` e `non_blocking=True`?

Quando `device == "cuda"`:
- **`pin_memory()`** coloca o pequeno lote na RAM em uma área "fixada" (que o sistema operacional não move para o *swap*), permitindo que a GPU copie os dados por DMA bem mais rápido.
- **`non_blocking=True`** permite que a transferência CPU → GPU aconteça em paralelo com outros cálculos.
- Quando `device == "cpu"` (como no nosso smoke test em CPU!), o código pula isso automaticamente e funciona sem mudar uma única linha!

> **Em resumo (1 frase):** o `MemmapBatchSampler` sorteia janelas aleatórias diretamente dos arquivos `.bin` em disco via `memmap` e devolve pares `(x, y)` deslocados em exatamente `1` token, sem nunca carregar o corpus inteiro na RAM.

---

**E agora?** Os dados já chegam no formato exato `[batch, seq_len]`. Falta a peça que decide **como e quanto mexer nos `100,7M` pesos** depois de cada erro: o otimizador e a curva de taxa de aprendizado em [`train/optim.py`](22-treino-3-optim.md)!

[← 20 — Etapa 5 (Parte 1): `train/config.py`](20-treino-1-config.md) · [Índice](index.md) · **Próximo:** [22 — Etapa 5 (Parte 3): `train/optim.py` →](22-treino-3-optim.md)
