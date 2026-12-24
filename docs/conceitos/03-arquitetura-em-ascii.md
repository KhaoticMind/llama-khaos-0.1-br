# 03 — Arquitetura em ASCII (Onde a Atenção e o MLP entram)

Um mapa visual completo do **`llama-khaos-0.1-br`** mostrando **como as camadas se empilham** e **onde a Atenção entra em relação ao MLP**.

## 1. O modelo inteiro (de baixo para cima)

```text
  IDs de entrada: [batch, seq_len]
         │
         ▼
  ┌──────────────────────────────┐
  │  embed_tokens                │  (16.384 × 768)   ◄──┐
  │  ID inteiro -> vetor d=768   │                      │ weight tying
  └──────────────┬───────────────┘                      │ (mesmos pesos!)
                 │ [batch, seq_len, 768]                │
                 ▼                                      │
  ┌──────────────────────────────┐                      │
  │  Bloco Transformer 1         │                      │
  ├──────────────────────────────┤                      │
  │  Bloco Transformer 2         │                      │
  ├──────────────────────────────┤                      │
  │             ...              │  (14 blocos iguais)  │
  ├──────────────────────────────┤                      │
  │  Bloco Transformer 14        │                      │
  └──────────────┬───────────────┘                      │
                 │ [batch, seq_len, 768]                │
                 ▼                                      │
  ┌──────────────────────────────┐                      │
  │  RMSNorm final               │  (768)               │
  └──────────────┬───────────────┘                      │
                 │                                      │
                 ▼                                      │
  ┌──────────────────────────────┐                      │
  │  lm_head (linear)            │  (768 × 16.384)   ───┘
  │  vetor d=768 -> logits       │
  └──────────────┬───────────────┘
                 │
                 ▼
  Logits: [batch, seq_len, 16.384]
```

## 2. Zoom dentro de 1 Bloco Transformer (Llama Pre-Norm)

No padrão Llama, a **Atenção sempre vem antes do MLP**, e cada um tem seu próprio `RMSNorm` antes e sua própria conexão residual (`+`) depois:

```text
  x  [batch, seq_len, 768]
  │
  ├──────────────────────────────┐   (residual 1: "atalho")
  ▼                              │
  ┌──────────────────────────┐   │
  │  RMSNorm (input_norm)    │   │
  └────────────┬─────────────┘   │
               ▼                 │
  ┌──────────────────────────┐   │
  │  Atenção Causal (GQA)    │   │
  │   • Q: 12 cabeças (d=64) │◄──┼── RoPE entra em Q e K
  │   • K:  4 cabeças (d=64) │   │
  │   • V:  4 cabeças (d=64) │   │
  │   • máscara causal       │   │
  │   • o_proj -> 768        │   │
  └────────────┬─────────────┘   │
               │                 │
               ▼                 │
              (+) ◄──────────────┘   soma residual
               │
               ├──────────────────┐  (residual 2: "atalho")
               ▼                  │
  ┌──────────────────────────┐    │
  │  RMSNorm (post_attn_norm)│    │
  └────────────┬─────────────┘    │
               ▼                  │
  ┌──────────────────────────┐    │
  │  MLP SwiGLU              │    │
  │   • gate_proj: 768->2048 │    │
  │   • up_proj:   768->2048 │    │
  │   • SiLU(gate) * up      │    │
  │   • down_proj: 2048->768 │    │
  └────────────┬─────────────┘    │
               │                  │
               ▼                  │
              (+) ◄───────────────┘  soma residual
               │
               ▼
  saída do bloco [batch, seq_len, 768]
  (que vira o "x" do próximo bloco!)
```

## 3. A intuição: Atenção vs. MLP

Uma forma bem simples de lembrar o papel de cada metade dentro do bloco:

- **Atenção (comunicação *entre* tokens):** olha **horizontalmente** na frase. Cada token pergunta aos tokens anteriores o que é relevante e traz essa informação para si.
- **MLP (processamento *de cada* token):** olha **verticalmente**, um token por vez (sem enxergar os vizinhos). Ele combina e transforma não-linearmente aquilo que a atenção acabou de coletar.

Em cada uma das **14 camadas**, o ciclo se repete:
**reúne contexto (Atenção) → digere/transforma (MLP) → soma no fluxo principal (`+`).**

---

Voltar para o [Índice](../index.md) · Anterior: [02 — A conta dos ~100M parâmetros](02-conta-dos-100m-parametros.md) · Próximo: [04 — `batch`, `seq_len` e o fluxo de shapes](04-batch-seq-len-e-shapes.md)
