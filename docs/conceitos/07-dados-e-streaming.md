# 07 — Dados, Streaming e Shards (`memmap`)

Um texto pequeno (como um único livro do Project Gutenberg, < 1 MB) cabe inteiro na memória RAM. Mas e quando o treino real envolve **dezenas de gigabytes** de texto em pt-BR?

## 1. O BPE precisa carregar tudo na RAM?

**Não.** Há duas estratégias usadas na prática:

1. **Streaming com contagem de palavras/trechos únicos:**
   Bibliotecas rápidas (como `tokenizers`, escrita em Rust) leem o corpus em pedaços (*chunks*/iterador) e mantêm na RAM apenas uma **tabela de contagem** das palavras/trechos únicos — que ocupa muito menos espaço do que o texto bruto repetido.
2. **Amostragem diversa para o tokenizador:**
   Para aprender um vocabulário de `16.384` tokens, não é necessário ler 100 GB de texto. Uma **amostra aleatória e variada de ~1–5 GB** em pt-BR já estabiliza praticamente todos os *merges* importantes.

## 2. E os dados de treino do LLM? (Shards binários / `memmap`)

Depois que o tokenizador está pronto e congelado, precisamos transformar todo o corpus de pré-treinamento em IDs inteiros:

```text
  Dezenas de GB de texto aberto (pt-BR)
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

Como o nosso vocabulário tem `16.384` tokens (menor que `65.535`), cada token cabe em apenas **2 bytes (`uint16`)**. Isso reduz bastante o espaço em disco e deixa a leitura durante o treino muito rápida.

## 3. Regra de escala (Chinchilla)

Para um modelo de **~100M parâmetros**:
- **Ponto clássico de referência:** ~`20` tokens por parâmetro ≈ **`2 bilhões` de tokens**.
- **Para aprender e validar o pipeline:** começamos muito menor (ex.: 1 livro do Project Gutenberg para ver o BPE funcionando, depois um recorte menor em pt-BR) e só escalamos depois que tudo estiver validado.

---

Voltar para o [Índice](../index.md) · Anterior: [06 — Como funciona um tokenizador BPE](06-tokenizador-bpe.md)
