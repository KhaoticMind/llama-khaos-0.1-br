# 02 — Arquitetura em ASCII

> **Por que este capítulo existe?** No capítulo anterior vimos que um LLM empilha blocos de Atenção + MLP. Antes de fazer qualquer conta, nada substitui **enxergar o desenho inteiro** e ver exatamente onde cada peça entra.

Este é o mapa completo do **`llama-khaos-0.1-br`**.

---

## 1. O modelo inteiro (de cima para baixo)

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

## 2. Zoom dentro de 1 Bloco Transformer (Llama *Pre-Norm*)

No padrão Llama, a **Atenção sempre vem antes do MLP**. Cada um recebe seu próprio `RMSNorm` **antes** e uma soma residual (`+`) **depois**:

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

- **Atenção (comunicação *entre* tokens):** olha **horizontalmente** na frase. Cada token pergunta aos tokens anteriores o que é relevante e traz esse contexto para si.
- **MLP (processamento *de cada* token):** olha **verticalmente**, um token por vez (sem ver os vizinhos). Ele combina e transforma de forma não linear aquilo que a atenção acabou de coletar.

Em cada uma das **14 camadas**, o ciclo se repete:
**reúne contexto → digere/transforma → soma no fluxo principal (`+`).**

---

**E agora?** Olhando para essas caixas (`embed_tokens`, `Atenção`, `MLP`, `RMSNorm`), surge a pergunta natural: **de onde exatamente vêm os ~100 milhões de parâmetros?**

[← 01 — O que é um LLM](01-o-que-e-um-llm.md) · [Índice](index.md) · **Próximo:** [03 — A conta dos ~100M parâmetros →](03-conta-dos-100m-parametros.md)
