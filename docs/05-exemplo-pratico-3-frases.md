# 05 — Exemplo prático: rastreando 3 frases reais

> **Por que este capítulo existe?** É aqui que as dimensões `batch`, `seq_len` e `768` param de ser abstratas e viram um filme concreto na sua cabeça.

Imagine um lote com **`batch = 3`** frases (simplificando 1 palavra = 1 token por enquanto):

```text
  frase 0:  "bom dia mamae"                  (3 tokens)
  frase 1:  "ola, como vc vai?"              (4 tokens)
  frase 2:  "o saldo de sua conta é 100.000" (7 tokens)
```

---

## 1. Como alinhar frases de tamanhos diferentes?

Para formar a matriz 2D `[3, seq_len]`, todas as linhas precisam ter o mesmo comprimento. Há duas estratégias:

- **Padding (preencher com `<pad>`):** completa frases curtas até `seq_len` e ignora os `<pad>` no cálculo da loss. Muito usado no **SFT**, onde cada conversa é um exemplo separado.
- **Packing (empacotamento):** junta vários textos separados por `<eos>` (fim de documento) e fatia em blocos cheios de tamanho exato `seq_len`. Muito usado no **pré-treinamento** para não desperdiçar GPU processando `<pad>`.

## 2. Rastreando os shapes passo a passo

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

## 3. De onde vem o gabarito? (deslocamento de 1 token)

Na frase 0 (`"bom dia mamae <eos>"`), não precisamos rotular nada à mão — o gabarito (`target`) é a própria entrada deslocada **1 posição para a esquerda**:

| Posição | O que a atenção causal deixa ver | O que o modelo tenta prever |
| :---: | :--- | :--- |
| `0` | `["bom"]` | `"dia"` |
| `1` | `["bom", "dia"]` | `"mamae"` |
| `2` | `["bom", "dia", "mamae"]` | `"<eos>"` |

Tudo isso acontece **em paralelo** em uma única passada — por isso o treino de Transformers escala tão bem em GPU.

---

**E agora?** Até aqui fingimos que *"1 palavra = 1 token"*. Mas como é que texto de verdade — com acentos, pontuação e palavras raras em pt-BR — vira esses números inteiros? Entramos na **Parte II**.

[← 04 — `batch`, `seq_len` e o fluxo de shapes](04-batch-seq-len-e-shapes.md) · [Índice](index.md) · **Próximo:** [06 — Como funciona um tokenizador BPE →](06-tokenizador-bpe.md)
