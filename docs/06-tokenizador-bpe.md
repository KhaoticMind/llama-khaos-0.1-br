# 06 — Como funciona um tokenizador BPE

> **Por que este capítulo existe?** A rede neural só enxerga IDs inteiros. Precisamos de um tradutor fiel, enxuto e eficiente entre **português** e **números** — e no padrão moderno (GPT, Llama, Qwen), esse tradutor é o **BPE (*Byte Pair Encoding*)**.

---

## 1. Por que subpalavras?

- **Só palavras inteiras:** o vocabulário explode (plurais, conjugações em português) e qualquer palavra nova vira **`<unk>`** (*unknown*, token de desconhecido que joga a palavra fora e perde informação).
- **Só letras/bytes:** o vocabulário é minúsculo (`256` símbolos), mas cada frase vira uma sequência longa demais, desperdiçando nossa janela `max_seq_len = 1.024`.
- **Subpalavras (BPE):** o equilíbrio ideal! Palavras comuns viram **1 token** (`"não"`, `"para"`, `"Brasil"`), e palavras raras são divididas em **pedaços reutilizáveis** (`"in" + "constitucional" + "mente"`), **sem nunca precisar de `<unk>`**.

## 2. O que significa "começa com 256 bytes"?

Todo texto no computador (em **UTF-8**) já é gravado como uma fila de **bytes**. Como 1 byte tem **8 bits**, existem exatamente **`256` valores possíveis** (`0` a `255`):

- Caractere de **1 byte** (sem acento) → **1 token**: `'a'` = `[97]`, `'m'` = `[109]`, `' '` = `[32]`
- Caractere de **2 bytes** (acentos do pt-BR) → **2 tokens**: `'ã'` = `[195, 163]`, `'ç'` = `[195, 167]`, `'é'` = `[195, 169]`
- Caractere de **3 bytes** (ex.: `'€'`) → **3 tokens**
- Caractere de **4 bytes** (ex.: emoji `'😀'`) → **4 tokens**

### Por que 2 bytes não exigem 65.536 tokens no início?

Pense nos algarismos de **`0` a `9`**: você só tem **10 símbolos**, mesmo existindo 100 números de dois dígitos (`00..99`). Para escrever **`42`**, você não inventa um símbolo novo — apenas escreve **`4` seguido de `2`**.

No **Byte-Level BPE** é a mesma coisa:
- O vocabulário inicial tem **exatamente `256` tokens** (`0..255`), já fixos pelo padrão UTF-8 — o algoritmo não precisa "descobri-los" e **nunca os apaga**.
- Isoladamente, `195` e `163` não são nenhuma letra (são apenas bytes de controle/continuação do UTF-8). Quando o tokenizador transforma os IDs de volta em texto (`decode`), ele junta os bytes e converte em UTF-8 — e `[195, 163]` sempre volta a ser **`'ã'`**.
- Como o ponto de partida cobre todos os bytes possíveis, **nada se perde e `<unk>` não existe**.

## 3. Como o BPE evolui (passo a passo)

1. **Início:** vocabulário contém os `256` bytes (`0..255`), fixos para sempre.
2. **Conta todos os pares vizinhos** no texto de treino.
3. **Pega o par mais frequente** (ele não entende significado — só conta repetições!) e cria um **novo token no final da tabela** (ID `256`, depois `257`, `258`...).
4. **Repete** até atingir **`vocab_size = 16.384`** (incluindo os tokens especiais reservados).

### Exemplo real do nosso laboratório (`Dom Casmurro`)

Para ver isso acontecendo de verdade, rodamos um BPE didático em Python puro ([`scripts/demo_bpe_gutenberg.py`](../scripts/demo_bpe_gutenberg.py)) até `512` tokens em *Dom Casmurro* (`pg55752.txt`). Veja o que surgiu **sozinho** nos primeiros merges:

```text
  ID 256 ( 4,747×):  'd' + 'e'  ->  'de'
  ID 257 ( 4,743×):  'r' + 'a'  ->  'ra'
  ...
  ID 262 ( 3,305×):  'qu' + 'e' ->  'que'
  ID 263 ( 3,163×):  bytes([195]) + bytes([163])  ->  'ã'   (redescobriu o acento!)
  ...
  ID 269 ( 2,768×):  'ã' + 'o'  ->  'ão'
```

*(E um achado ótimo sobre qualidade de dados: o maior token do livro inteiro foi `'\n             '` — lixo de indentação do `.txt` — e a maior palavra foi `'Capitú'`, com grafia do século XIX. Por isso, para o tokenizador final de `16.384`, precisamos de um corpus moderno, limpo e diverso!)*

No final do treino, o tokenizador salva apenas duas coisas:
- o **vocabulário** (`token -> ID`)
- a lista ordenada de **merges** (as regras de fusão, na ordem em que nasceram)

## 4. Tokens especiais (Pré-treino e SFT)

Além dos pedaços de texto, reservamos alguns IDs fixos de controle:
- **`<|begin_of_text|>` (BOS)** e **`<|end_of_text|>` (EOS)** — delimitam documentos e ensinam o modelo a parar de gerar.
- **`<|pad|>` (PAD)** — completa frases menores no SFT.
- **Tokens de chat (SFT):** `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`.

## 5. Compatibilidade com GGUF / `llama.cpp`

Salvando no formato padrão `tokenizer.json` (biblioteca `tokenizers` / Hugging Face) com *pre-tokenizer* **ByteLevel**, o conversor do `llama.cpp` lê nosso tokenizador diretamente na Etapa 8.

---

**E agora?** Um livro de menos de 1 MB coube inteiro na RAM em segundos. Mas como treinamos um BPE — e depois o próprio LLM — com **dezenas de gigabytes** de texto em pt-BR sem estourar a memória?

[← 05 — Exemplo prático: rastreando 3 frases reais](05-exemplo-pratico-3-frases.md) · [Índice](index.md) · **Próximo:** [07 — Dados, Streaming e Shards (`memmap`) →](07-dados-e-streaming.md)
