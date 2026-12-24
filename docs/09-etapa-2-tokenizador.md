# 09 — Etapa 2: Construindo e testando o tokenizador (`16.384`)

> **Por que este capítulo existe?** Em vez de escolher o corpus do tokenizador no "achismo", desenhamos um experimento simples, justo e reprodutível — avaliando 4 candidatos exatamente nos mesmos dados **fora do treino (*held-out*)**.

---

## 1. Configuração comum

- **Algoritmo:** Byte-Level BPE (`tokenizers` / Rust, em streaming)
- **Vocabulário:** `16.384` tokens (`min_frequency = 2`)
- **Tokens especiais:** `<|begin_of_text|>`, `<|end_of_text|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`
- **Scripts para reproduzir:**
  - Downloads: [`scripts/download_gigaverbo.py`](../scripts/download_gigaverbo.py) e [`scripts/download_wikipedia.py`](../scripts/download_wikipedia.py)
  - Treino: [`scripts/train_tokenizer.py`](../scripts/train_tokenizer.py)
  - Avaliação: [`scripts/eval_tokenizers.py`](../scripts/eval_tokenizers.py)

## 2. Os 4 experimentos

| Experimento | Fontes de treino | Tamanho comprimido |
| :--- | :--- | :---: |
| **A (`gigaverbo_00`)** | `Polygl0t/gigaverbo-v2` `edu_high` — shard `00000` | `1,19 GiB` |
| **B (`gigaverbo_00_01_02`)** | `Polygl0t/gigaverbo-v2` `edu_high` — shards `00000..00002` | `3,54 GiB` |
| **C (`wikipedia_pt`)** | `wikimedia/wikipedia` `20231101.pt` — 6 shards | `1,47 GiB` |
| **D (`gigaverbo_00_01_02_wiki`)** | B + C combinados (9 arquivos `.parquet`) | `5,01 GiB` |

## 3. Como avaliamos (*held-out* e teste de sanidade)

Usamos dois conjuntos que **nenhum** dos 4 tokenizadores viu no treino:

1. **5.000 documentos reais (*held-out*)** de `Polygl0t/gigaverbo-v2` `edu_high` — shard **`00004`**. É daqui que vem a força estatística da comparação: testar em texto inédito evita premiar quem só "decorou" o próprio corpus.
2. **Teste de sanidade humana (20 frases)** em português moderno ([`configs/eval_tokenizer_ptbr.txt`](../configs/eval_tokenizer_ptbr.txt)). Mesmo com boas médias matemáticas, sempre conferimos **com os próprios olhos** se o tokenizador funciona no dia a dia — acentos (`ã`, `ç`, `é`, `õ`), perguntas estilo chat, números, pontuação e termos técnicos — garantindo que nada estranho está acontecendo.

### O que significa cada métrica (e por que ela importa)?

- **Fertilidade (`Tok/Pal` — tokens por palavra): *menor é melhor*.**
  Imagine uma frase de **100 palavras**. Com `1,5 tok/pal`, ela ocupa **150 tokens**; com `2,5 tok/pal`, ocupa **250 tokens**. Quanto menos tokens uma palavra gasta, **mais texto cabe dentro da janela de contexto (`max_seq_len = 1.024`)** e menos trabalho a GPU tem para ler e gerar a mesma resposta.
- **Compressão (`B/Tok` — bytes por token): *maior é melhor*.**
  Mede quanto texto real (em bytes UTF-8) cabe dentro de cada token. Sem BPE (byte a byte), seria `1,00 B/tok`. Um valor de **`4,24 B/tok`** significa que, em média, cada token comprime mais de **4 bytes** de português — mais eficiência por token!
- **Round-trip (`RT`): precisa ser `100%`.**
  É o teste de integridade: codificamos o texto em IDs e decodificamos de volta (`decode(encode(texto)) == texto`). Se for `100%`, temos garantia de que **nenhuma letra, acento ou símbolo se perdeu** na ida e volta.

## 4. Resultados reais

| Tokenizador | Tempo | Tok/Pal (`00004`) | B/Tok (`00004`) | RT (`00004`) | Tok/Pal (San) | B/Tok (San) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gigaverbo_00`** | **`65,9s`** | **`1,528`** | **`4,240`** | `100,0%` | **`1,502`** | **`3,940`** |
| **`gigaverbo_00_01_02`** | `178,6s` | `1,529` | `4,238` | `100,0%` | `1,502` | `3,940` |
| `wikipedia_pt` | `82,0s` | `1,628` | `3,979` | `100,0%` | `1,581` | `3,742` |
| `gigaverbo_00_01_02_wiki` | `251,4s` | `1,538` | `4,211` | `100,0%` | `1,512` | `3,913` |

## 5. O que os dados provaram

1. **Para `16.384` tokens em pt-BR, 1 shard (`1,19 GiB`) do `gigaverbo-v2` `edu_high` já saturou as estatísticas:** triplicar para `3,54 GiB` (`00+01+02`) empatou tecnicamente (`1,528` vs. `1,529` tok/palavra no *held-out*; idêntico `1,502` nas frases de sanidade).
   - *Atenção à escala:* isso vale para um vocabulário **enxuto em um único idioma** (`16k`). Em projetos maiores — por exemplo, um tokenizador de **`256.000` tokens** (16× mais vagas!) ou multilíngue — um corpus pequeno não tem diversidade suficiente: as últimas vagas acabariam preenchidas com erros de digitação e trechos raros. Nesses casos, precisa-se sim de **muito mais dados** (dezenas de GB bem balanceados).
2. **Wikipedia sozinha gastou ~6,5% mais tokens por palavra** (`1,628` vs. `1,528`), pois o vocabulário enciclopédico gasta vagas com títulos e nomes próprios raros.
3. **Misturar Wikipedia ao tokenizador piorou levemente** (`1,529` → `1,538`). Assim, a **Wikipedia fica reservada para o pré-treinamento** (onde ela ensina *fatos*), não para o tokenizador.
4. **Decisão:** adotar **`gigaverbo_00`** (ou `gigaverbo_00_01_02`, empate técnico) — **`~4,24 bytes/token`** e **`100%` de round-trip exato** em pt-BR moderno!

*(Nota visual: o símbolo `Ġ` exibido pelo `ByteLevel` representa um espaço `' '` antes do token — comportamento padrão compatível com GPT-2/Llama.)*

---

**E agora?** Com o tokenizador validado e congelado, estamos prontos para a **Etapa 3** (converter o corpus de pré-treinamento em shards binários `uint16`/`memmap`) e depois mergulhar **por dentro da Atenção** antes de escrever o Llama em PyTorch puro!

[← 08 — Fontes de dados 100% abertas (pt-BR)](08-dados-abertos.md) · [Índice](index.md) · **Próximo:** [10 — Etapa 3: Shards binários (`uint16` / `memmap`) →](10-etapa-3-shards.md)
