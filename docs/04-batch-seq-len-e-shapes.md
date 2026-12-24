# 04 — `batch`, `seq_len` e o fluxo de shapes

> **Por que este capítulo existe?** No capítulo anterior dimensionamos os *pesos* fixos do modelo. Agora precisamos entender as dimensões dos *dados* que viajam por ele a cada passo de treino: **`batch`**, **`seq_len`** e **`d_model` (768)**.

---

## 1. A entrada é uma matriz 2D: `[batch, seq_len]`

- **`batch` (`batch_size`):** quantas **sequências independentes** o modelo lê **em paralelo em uma única passada** (ex.: `batch = 8` = 8 trechos processados juntos na GPU).
  - *Cuidado:* `batch` não é o número de iterações do treino — esse número se chama `steps`.
- **`seq_len`:** quantos **tokens** existem em cada sequência daquele lote (sempre `≤ max_seq_len`, a **janela de contexto**).

## 2. Por que **não** começar com `seq_len = 16k`?

É muito comum confundir `vocab_size = 16.384` (tamanho do dicionário) com `max_seq_len` (janela de contexto).

A atenção compara **todos os tokens entre si**, então seu custo cresce com **`seq_len²`**:

| `max_seq_len` | Em relação a `1.024` | Custo da atenção (`seq_len²`) |
| :---: | :---: | :---: |
| `512` | 0,5× | 0,25× (ótimo para *smoke tests*) |
| **`1.024`** | **1×** | **1× (nosso ponto de partida)** |
| `2.048` | 2× | 4× (opção para uma 2ª fase) |
| `16.384` | 16× | **256×** (inviável para começar localmente) |

Começar com **`max_seq_len = 1.024`** mantém o treino rápido e confortável na RTX 5060 Ti (16 GB VRAM) — e já comporta parágrafos longos e conversas de SFT.

## 3. Tabela de Embedding vs. entrada da Camada 1

Um erro mental bem comum é pensar que `[16.384, 768]` entra inteiro na Camada 1:

- `[16.384, 768]` é apenas a **tabela de consulta** guardada dentro do `embed_tokens` (um vetor de `768` números para cada token possível).
- O `embed_tokens` busca **só os IDs que vieram na entrada** `[batch, seq_len]`.
- Portanto, o que realmente **entra na Camada 1** tem shape: **`[batch, seq_len, 768]`**.

## 4. O "contrato" entre as camadas: sempre `[batch, seq_len, 768]`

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

Esse fluxo com shape constante `[batch, seq_len, 768]` é chamado de **residual stream**: é graças a ele que conseguimos empilhar 14 blocos iguais (ou 80 em modelos gigantes) sem mudar a interface entre eles.

---

**E agora?** Chega de letras abstratas (`batch`, `seq_len`): vamos testar esse entendimento acompanhando **3 frases reais** atravessando a rede inteira!

[← 03 — A conta dos ~100M parâmetros](03-conta-dos-100m-parametros.md) · [Índice](index.md) · **Próximo:** [05 — Exemplo prático: rastreando 3 frases reais →](05-exemplo-pratico-3-frases.md)
