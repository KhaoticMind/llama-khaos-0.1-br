# 06 — Como funciona um tokenizador BPE

Antes de qualquer rede neural existir, o texto bruto precisa virar uma lista de **números inteiros (IDs)**. Quem faz essa tradução é o **tokenizador** — e no padrão moderno (GPT, Llama, Qwen), o algoritmo mais usado é o **BPE (*Byte Pair Encoding*)**.

## 1. Por que subpalavras?

- **Só palavras inteiras:** o vocabulário explode (plurais, conjugações em português) e qualquer palavra nova vira **`<unk>`** (*unknown*, token de desconhecido que joga a palavra fora e perde informação).
- **Só letras/bytes:** o vocabulário é minúsculo (`256` símbolos), mas cada frase vira uma sequência longa demais, desperdiçando a janela de contexto (`max_seq_len = 1.024`).
- **Subpalavras (BPE):** o equilíbrio ideal! Palavras muito comuns viram **1 token** (`"não"`, `"para"`, `"Brasil"`), e palavras raras são divididas em **pedaços reutilizáveis** (`"in" + "constitucional" + "mente"`), **sem nunca precisar de `<unk>`**.

## 2. O que significa "começa com 256 bytes"?

Todo texto no computador (em **UTF-8**) é gravado como uma fila de **bytes**. Um byte tem **8 bits**, então só existem **`256` valores possíveis** (`0` a `255`):

- Caractere de **1 byte** (sem acento) → **1 token**: `'a'` = `[97]`, `'m'` = `[109]`, `' '` = `[32]`
- Caractere de **2 bytes** (acentos do pt-BR) → **2 tokens**: `'ã'` = `[195, 163]`, `'ç'` = `[195, 167]`, `'é'` = `[195, 169]`
- Caractere de **3 bytes** (ex.: `'€'`) → **3 tokens**
- Caractere de **4 bytes** (ex.: emoji `'😀'`) → **4 tokens**

### Por que 2 bytes não exigem 65.536 tokens no início?

Pense nos algarismos de **`0` a `9`**: você só tem **10 símbolos**, mesmo existindo 100 números de dois dígitos (`00..99`). Para escrever **`42`**, você não inventa um símbolo novo — apenas escreve **`4` seguido de `2`**.

No **Byte-Level BPE** é a mesma coisa:
- O vocabulário inicial tem **exatamente `256` tokens** (`0..255`), já fixos pelo padrão UTF-8 — o algoritmo não precisa "descobri-los" e **nunca os apaga**.
- Isoladamente, `195` e `163` não são nenhuma letra (são apenas bytes de controle/continuação do UTF-8). Quando o tokenizador transforma os tokens de volta em texto (`decode`), ele junta os bytes e converte em UTF-8 — e `[195, 163]` sempre volta a ser **`'ã'`**.
- Como o ponto de partida cobre todos os bytes possíveis, **nada se perde e `<unk>` não existe**.

## 3. Como o BPE evolui (passo a passo)

1. **Início:** vocabulário contém os `256` bytes (`0..255`), fixos para sempre.
2. **Conta todos os pares vizinhos** no texto de treino.
3. **Pega o par mais frequente** (ele não entende significado — só conta repetições!) e cria um **novo token no final da tabela** (ID `256`, depois `257`, `258`...).
4. **Repete** até atingir o tamanho desejado — no nosso caso, **`vocab_size = 16.384`** (incluindo os tokens especiais reservados).

### Exemplo prático em pt-BR

Considere o texto:
> `"minha mãe me ama. a minha mãe é uma mãe super legal. ela faz todo tipo de comida pra mim. minha mãe é minha companheira e ela faz tudo que eu peço"`

Na memória, em UTF-8, a palavra **`"mãe"`** já chega como `[109, 195, 163, 101]`, ou seja, `m`, `195`, `163`, `e` (`'ã'` = `[195, 163]`, aparecendo **4×** no texto).

O BPE vai fundindo um par vencedor por vez (abaixo, com a palavra `"mãe"` na coluna do meio):

```text
  Início (bytes):       m i n h a  |  m (195 163) e  |  ...  |  e l a  |  f a z
  Merge 256 (m+i):     mi n h a    |  m (195 163) e  |  ...  |  e l a  |  f a z   (5×: minha×4, mim×1)
  Merge 257 (n+h):     mi nh a     |  m (195 163) e  |  ...  |  e l a  |  f a z   (5×: minha×4, companheira×1)
  Merge 258 (195+163): mi nh a     |  m ã e          |  ...  |  e l a  |  f a z   (4×: mãe×4)
  Merge 259 (mi+nh):  minh a       |  m ã e          |  ...  |  e l a  |  f a z   (4×: minha×4)
  Merge 260 (minh+a): minha        |  m ã e          |  ...  |  e l a  |  f a z   (4×: minha×4)
  Merge 261 (m+ã):    minha        |  mã e           |  ...  |  e l a  |  f a z   (4×: mãe×4)
  Merge 262 (mã+e):   minha        |  mãe            |  ...  |  e l a  |  f a z   (4×: mãe×4)
```

No final:
- **Os 256 bytes originais continuam lá** (como rede de segurança).
- **Palavras frequentes** viram 1 token inteiro: `["minha"]`, `["mãe"]`, `["ela"]`, `["faz"]`.
- **Palavras raras** ficam quebradas em pedaços menores: ex. `["pe", "ç", "o"]`.
- *(Num corpus grande de verdade em pt-BR, até `"companheira"` e `"peço"` aparecem milhares de vezes e viram 1 ou 2 tokens.)*

O arquivo final do tokenizador guarda só duas coisas:
- o **vocabulário** (`token -> ID`)
- a lista ordenada de **merges** (as regras de fusão, na ordem em que nasceram)

## 4. Tokens especiais (Pré-treino e SFT)

Além dos pedaços de texto, reservamos alguns IDs fixos para controle:

- **`<|begin_of_text|>` (BOS):** marca o início de uma sequência.
- **`<|end_of_text|>` (EOS):** marca o fim de um documento (separa textos no *packing* e ensina o modelo a parar de gerar).
- **`<|pad|>` (PAD):** completa frases menores no SFT.
- **Tokens de chat (SFT):** `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>` — deixam claro onde termina a pergunta e onde começa a resposta.

## 5. Por que um BPE nativo em pt-BR?

- **Menor fertilidade** (menos tokens por palavra em português).
- **Mais contexto útil** dentro de `max_seq_len = 1.024`.
- **Acentos e morfologia** (`ã`, `ç`, `é`, `-ção`, `-mente`, `-ando`) viram tokens naturais logo nos primeiros merges.

## 6. Compatibilidade com GGUF / `llama.cpp`

Salvando no formato padrão `tokenizer.json` (biblioteca `tokenizers` / Hugging Face) com *pre-tokenizer* **ByteLevel** e `vocab_size = 16.384`, o conversor do `llama.cpp` lê nosso tokenizador diretamente na Etapa 8.

---

Voltar para o [Índice](../index.md) · Anterior: [05 — Exemplo prático: rastreando 3 frases reais](05-exemplo-pratico-3-frases.md) · Próximo: [07 — Dados, Streaming e Shards (`memmap`)](07-dados-e-streaming.md)
