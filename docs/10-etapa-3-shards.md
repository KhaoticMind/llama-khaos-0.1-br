# 10 — Etapa 3: Shards binários (`uint16` / `memmap`)

> **Por que este capítulo existe?** No treino de um LLM, a GPU não pode ficar parada esperando a CPU ler `.parquet` e tokenizar texto. Aqui convertemos todo o corpus em **IDs inteiros uma única vez**, deixando tudo pronto para leitura instantânea no pré-treinamento.

---

## 1. Como funciona o pipeline

Usamos o tokenizador vencedor da Etapa 2 (`outputs/tokenizers/gigaverbo_00/tokenizer.json`, `16.384` tokens):

```text
  .parquet (streaming) -> encode_batch (Rust) -> anexa <|end_of_text|> (EOS) -> .bin (uint16)
```

- **Treino (`data/shards/train.bin`):** `gigaverbo-v2 edu_high` (`00000`, `00001`, `00002`) + `wikimedia/wikipedia` (`20231101.pt`, 6 shards)
- **Validação *held-out* (`data/shards/val.bin`):** `gigaverbo-v2 edu_high` (`00004`) — nunca entra no treino
- **Metadados (`data/shards/metadata.json`):** contagem exata de docs, tokens, `eos_id`, fontes e taxa de processamento
- **Scripts:** [`src/llama_khaos/data/prepare_shards.py`](../src/llama_khaos/data/prepare_shards.py) e [`scripts/prepare_shards.py`](../scripts/prepare_shards.py)

---

## 2. Resultados reais gerados

| Split | Fontes | Documentos | Tokens exatos | Tamanho (`uint16`) | Tempo | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`train.bin`** | `gigaverbo-v2 edu_high` (`00, 01, 02`) + `wikipedia-pt` (6 shards) | `2.039.359` | **`2.215.439.736` (`2,215B`)** | `4.225,6 MiB` (`4,13 GiB`) | `550,7s` | `4,02M tok/s` |
| **`val.bin`** (*held-out*) | `gigaverbo-v2 edu_high` (`04`) | `299.337` | **`755.843.739` (`0,756B`)** | `1.441,7 MiB` (`1,41 GiB`) | `221,0s` | `3,42M tok/s` |

- **`2,215B` tokens de treino** cravam praticamente no ponto ótimo de **Chinchilla** (`~20 tokens/parâmetro ≈ 2,0B`) para os **`100,7M`** parâmetros do `llama-khaos-0.1-br`!
- Smoke test via `np.memmap(..., dtype=np.uint16, mode="r")` confirmou decodificação íntegra dos primeiros tokens em ambos os arquivos.

---

## 3. Três decisões importantes (dúvidas comuns)

### Por que **não** cortar os documentos em `1.024` tokens aqui?
Gravamos um **fluxo contínuo** de tokens, com `<|end_of_text|>` (EOS) separando um documento do outro:
```text
  [tokens doc 1...] <EOS> [tokens doc 2...] <EOS> [tokens doc 3...] <EOS> ...
```
- Se um artigo da Wikipedia tem `3.000` tokens, **não jogamos nada fora**.
- Quem fatia em janelas exatas de `1.024` tokens é o **loop de treino** (Etapa 5), usando `x = tokens[i : i + 1024]` e `y = tokens[i + 1 : i + 1025]`.
- Se amanhã quisermos treinar com `512` ou **`2.048`** tokens de contexto, **não precisamos retokenizar nada** — os mesmos arquivos servem!

### Por que **não** usar um vocabulário de `64k` (`65.536`, limite do `uint16`)?
No nosso modelo de `~100M` parâmetros (`d_model = 768` e *weight tying*), aumentar o vocabulário rouba parâmetros diretamente das camadas Transformer:

| `vocab_size` | Tabela de embedding (`vocab × 768`) | % do orçamento de `100M` | O que sobra para os blocos |
| :---: | :---: | :---: | :---: |
| **`16.384` (16k)** | **`12,6M` params** | **`12,5%`** | **`88,1M` (14 blocos)** |
| `32.768` (32k) | `25,2M` params | `25,0%` | `75,5M` (12 blocos) |
| **`65.536` (64k)** | **`50,3M` params** | **`50,0%`!** | **~`50,3M` (só 8 blocos!)** |

Além disso, um vocabulário de `64k` deixa a projeção final (`lm_head` + `softmax`) **4× mais cara** e faz tokens raros aparecerem poucas vezes durante o treino. Em modelos gigantes (ex.: Llama 3 8B), `128k` é uma fração pequena de `8 bilhões` — em `100M` focado em pt-BR, **`16.384`** é o ponto ideal.

### Por que `.bin` puro em vez de `.npy` ou `pickle`?
O arquivo `.bin` contém **apenas os inteiros `uint16` enfileirados** (2 bytes por token, sem cabeçalho):
1. **Zero overhead de serialização:** podemos ir dando *append* direto no disco durante o streaming, sem saber o tamanho final antes.
2. **Abertura instantânea com `np.memmap`:** o loop de treino lê qualquer fatia `[batch, seq_len]` direto do disco sem carregar bilhões de tokens na RAM.
3. **Simples e seguro:** ao contrário de `pickle`, são só números crus — fáceis de inspecionar e portáveis entre linguagens.

---

Voltar para o [Índice](index.md) · Anterior: [09 — Etapa 2: Construindo e testando o tokenizador](09-etapa-2-tokenizador.md) · **Próximo:** [11 — Como a Atenção "vê" os tokens passados →](11-atencao-e-o-passado.md)
