# 05 — Exemplo prático: rastreando 3 frases reais

Vamos acompanhar um lote (`batch = 3`) de ponta a ponta para fixar cada shape sem nenhuma dúvida.

## 1. As 3 frases (simplificando 1 palavra = 1 token)

```text
  frase 0:  "bom dia mamae"                  (3 tokens)
  frase 1:  "ola, como vc vai?"              (4 tokens)
  frase 2:  "o saldo de sua conta é 100.000" (7 tokens)
```

Na hora de montar a matriz 2D `[3, seq_len]`, as frases precisam ter o mesmo comprimento. Há duas estratégias:

- **Padding (preencher com `<pad>`):** completa frases menores até `seq_len` e ignora os `<pad>` no cálculo da loss. Muito usado no **SFT**, onde cada conversa é um exemplo isolado.
- **Packing (empacotamento):** junta vários textos separados por `<eos>` (fim de documento) e fatia em blocos cheios de tamanho exato `seq_len`. Muito usado no **pré-treinamento** para não desperdiçar GPU processando `<pad>`.

## 2. Os shapes passo a passo

```text
  1. Entrada (IDs inteiros)
     [3, seq_len]
     └── 3 frases × seq_len tokens cada

  2. Depois do embed_tokens
     [3, seq_len, 768]
     └── cada token virou um vetor interno de 768 números

  3. Dentro dos 14 blocos (Atenção -> MLP)
     [3, seq_len, 768]  ->  [3, seq_len, 768]
     └── o formato NUNCA muda; apenas o conteúdo dos vetores fica mais rico

  4. Depois do RMSNorm final + lm_head (768 -> 16.384)
     [3, seq_len, 16.384]
     └── para cada frase e cada posição, uma pontuação (logit)
         para cada um dos 16.384 tokens possíveis como PRÓXIMO token
```

## 3. Como o modelo sabe o que prever? (deslocamento de 1 token)

Na frase 0 (`"bom dia mamae <eos>"`), o gabarito (`target`) é a própria entrada deslocada **1 posição para a esquerda**:

| Posição | O que a atenção causal deixa ver | O que o modelo tenta prever |
| :---: | :--- | :--- |
| `0` | `["bom"]` | `"dia"` |
| `1` | `["bom", "dia"]` | `"mamae"` |
| `2` | `["bom", "dia", "mamae"]` | `"<eos>"` |

Tudo isso acontece **em paralelo** numa única passada — por isso o treino de Transformers é tão eficiente em GPU.

---

Voltar para o [Índice](../index.md) · Anterior: [04 — `batch`, `seq_len` e o fluxo de shapes](04-batch-seq-len-e-shapes.md) · Próximo: [06 — Como funciona um tokenizador BPE](06-tokenizador-bpe.md)
