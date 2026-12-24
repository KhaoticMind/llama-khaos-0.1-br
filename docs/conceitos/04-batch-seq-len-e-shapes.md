# 04 — `batch`, `seq_len` e o fluxo de shapes

Uma explicação direta das três dimensões que acompanham o modelo o tempo todo: **`batch`**, **`seq_len`** e **`d_model` (768)**.

## 1. A entrada é mesmo 2D: `[batch, seq_len]`

- **`batch` (`batch_size`):** quantas **sequências independentes** o modelo lê **em paralelo em uma única passada** (ex.: `batch = 8` significa 8 trechos de texto processados juntos na GPU).
  - *Atenção:* não é o número de passos/iterações de treino — esse número se chama `steps` (ou número de lotes no epoch).
- **`seq_len`:** quantos **tokens** existem em cada sequência daquele lote (sempre `≤ max_seq_len`, a **janela de contexto**).
  - No pré-treinamento, costumamos empacotar todos os exemplos do lote com `seq_len = max_seq_len`.

## 2. Por que **não** começar com `seq_len = 16k`?

É comum confundir `vocab_size = 16.384` (tamanho do dicionário) com `max_seq_len` (tamanho da janela de contexto).

Para treinar um modelo de 100M do zero localmente, **`seq_len = 16.384` é muito grande**, porque a atenção clássica compara **todos os tokens entre si**: o custo cresce com **`seq_len²`**.

| `max_seq_len` | Em relação a `1.024` | Custo da atenção (`seq_len²`) |
| :---: | :---: | :---: |
| `512` | 0,5× | 0,25× (super rápido para testes) |
| **`1.024`** | **1×** | **1× (excelente ponto de partida!)** |
| `2.048` | 2× | 4× (bom para uma 2ª fase) |
| `16.384` | 16× | **256×** (inviável para começar) |

Começar com **`max_seq_len = 1.024`** deixa o treino rápido e leve na RTX 5060 Ti (16 GB VRAM), e já comporta parágrafos longos e exemplos completos de SFT.

## 3. Tabela de Embedding vs. entrada da Camada 1

- `[16.384, 768]` é a **tabela de pesos** guardada dentro do `embed_tokens` (um vetor de `768` números para cada um dos `16.384` tokens possíveis).
- Essa tabela inteira **não** entra na Camada 1. O `embed_tokens` apenas *consulta* os IDs que vieram em `[batch, seq_len]` e devolve seus vetores.
- Portanto, o que **entra na Camada 1** tem shape: **`[batch, seq_len, 768]`**.

## 4. O "contrato" entre as camadas: sempre `[batch, seq_len, 768]`

Você entendeu exatamente certo: dentro das 14 camadas, **todas** as entradas e saídas mantêm o mesmo formato:

```text
  entrada (IDs inteiros):        [batch, seq_len]
         │
         ▼  embed_tokens  (consulta na tabela [16.384, 768])
  entra na Camada 1:             [batch, seq_len, 768]
         │
         ▼  Camada 1  (Atenção -> MLP)
  sai da Camada 1:               [batch, seq_len, 768]
         │
         ▼  ... (Camadas 2 a 13) ...
         │
         ▼  Camada 14 (Atenção -> MLP)
  sai da Camada 14:              [batch, seq_len, 768]
         │
         ▼  RMSNorm final + lm_head  (768 -> 16.384)
  saída (logits):                [batch, seq_len, 16.384]
```

Esse fluxo com shape constante `[batch, seq_len, 768]` é chamado de **residual stream**: é graças a ele que podemos empilhar 14 blocos idênticos (ou 80 em modelos gigantes) sem mudar a interface entre eles.

---

Voltar para o [Índice](../index.md) · Anterior: [03 — Arquitetura em ASCII](03-arquitetura-em-ascii.md) · Próximo: [05 — Exemplo prático: rastreando 3 frases reais](05-exemplo-pratico-3-frases.md)
