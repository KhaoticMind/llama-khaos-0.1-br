# 07 — Dados, Streaming e Shards (`memmap`)

> **Por que este capítulo existe?** No teste didático, um único livro coube inteiro na RAM. No treino real de um LLM, lidamos com gigabytes (ou dezenas de gigabytes) de texto — precisamos processar tudo **sem estourar a memória nem o disco**.

---

## 1. Como o BPE lida com muitos gigabytes?

1. **Streaming com tabela de contagem compacta:**
   A biblioteca `tokenizers` (escrita em Rust) lê o corpus aos poucos (via iterador) e guarda na RAM apenas a **contagem das palavras/trechos únicos** — muito menor que o texto bruto repetido.
2. **Amostragem diversa:**
   Para estabilizar um vocabulário enxuto de `16.384` tokens **em um único idioma**, você não precisa ler 100 GB — uma **amostra diversa de ~1–5 GB** já captura praticamente todos os *merges* relevantes (e no capítulo 09 nós *provamos* isso na prática!). Já para vocabulários enormes (`128k–256k`) ou multilíngues, um volume bem maior de dados passa a ser necessário.

## 2. E os dados de treino do LLM? (Shards binários / `memmap`)

Depois que o tokenizador está pronto e congelado, convertemos todo o corpus de pré-treinamento para IDs inteiros uma única vez:

```text
  Gigabytes de texto aberto (pt-BR)
         │
         ▼  leitura em streaming (sem carregar tudo na RAM)
  Tokenizador BPE congelado (texto -> IDs)
         │
         ▼  gravação sequencial em disco
  Shards binários: train_000.bin, train_001.bin, ...  (uint16)
         │
         ▼  memmap (acesso direto em disco pelo SO)
  Loop de treino lê apenas os mini-lotes [batch, seq_len]
```

Como `vocab_size = 16.384` cabe com folga em **`uint16`** (até `65.535`), cada token ocupa apenas **2 bytes** em disco.

## 3. Quanto texto precisamos? (Regra de Chinchilla)

Para um modelo de **~100M parâmetros**:
- **Ponto clássico de referência:** ~`20` tokens por parâmetro ≈ **`2 bilhões` de tokens**.
- **Espaço em disco dos shards `uint16`:** `2B × 2 bytes ≈` **`4 GB`**!

---

**E agora?** Sabendo *quanto* texto precisamos e *como* processá-lo sem estourar a máquina, falta responder: **de onde vêm esses dados 100% abertos e reprodutíveis em pt-BR?**

[← 06 — Como funciona um tokenizador BPE](06-tokenizador-bpe.md) · [Índice](index.md) · **Próximo:** [08 — Fontes de dados 100% abertas (pt-BR) →](08-dados-abertos.md)
