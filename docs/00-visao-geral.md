# 00 — Visão Geral (O Filme Inteiro)

Antes de mergulhar em matrizes, gradientes e kernels CUDA, vale enxergar o sistema inteiro em **uma única página**.

O objetivo do **`llama-khaos-0.1-br`** é construir um LLM de **~100M parâmetros** em pt-BR que funciona exatamente como um Llama moderno — capaz de ser salvo em **GGUF** e executado no **`llama.cpp`**.

---

## 1. O Pipeline de Ponta a Ponta

```mermaid
flowchart LR
    A["Dados abertos<br/>(pt-BR)"] --> B["Tokenizador BPE<br/>(texto -> IDs)"]
    B --> C["Shards binários<br/>(memmap)"]
    C --> D["Pré-treinamento<br/>(próximo token)"]
    D --> E["Modelo Base<br/>(~100M params)"]
    E --> F["SFT<br/>(instruções/chat)"]
    F --> G["Exportação<br/>(HF -> GGUF)"]
    G --> H["llama.cpp<br/>(execução local)"]
```

Cada caixa acima vira uma etapa independente, testável e documentada.

---

## 2. Como Organizamos a Complexidade em 3 Camadas

Em vez de misturar conceitos de alto nível com matemática de baixo nível no mesmo arquivo, separamos o projeto em 3 camadas:

| Camada | Pergunta que responde | Onde fica |
| :--- | :--- | :--- |
| **1. Visão geral** | *O que o sistema faz e em que ordem?* | `docs/` e `scripts/` |
| **2. Orquestração** | *Como os dados entram, como o modelo é montado e treinado?* | `src/llama_khaos/model/model.py`, `src/llama_khaos/train/`, `src/llama_khaos/data/` |
| **3. Engine (PyTorch puro)** | *Como cada peça funciona por dentro?* | `rmsnorm.py`, `rope.py`, `attention.py`, `mlp.py`, `block.py` |

A montagem do modelo (`model.py`) foi pensada para ser tão clara quanto uma API declarativa (no espírito de um Keras): você vê as peças sendo empilhadas e conectadas, e pode abrir o arquivo de qualquer peça quando quiser dar *zoom*.

---

## 3. Anatomia de um Modelo Llama (~100M)

Um Llama é uma sequência simples de transformações sobre IDs de tokens:

```text
IDs de entrada: [batch, seq_len]
   │
   ▼
Embedding (vocabulário -> vetores de dimensão d_model)
   │
   ▼
┌────────────────────────────────────┐
│  Bloco Transformer (repetido N×)   │
│   1. RMSNorm                       │
│   2. Atenção Causal (GQA + RoPE)   │
│   3. Soma residual (+ entrada)     │
│   4. RMSNorm                       │
│   5. MLP com SwiGLU                │
│   6. Soma residual (+ entrada)     │
└────────────────────────────────────┘
   │
   ▼
RMSNorm final
   │
   ▼
Cabeça linear (lm_head: vetores -> logits sobre o vocabulário)
```

A função do modelo inteiro é uma só: **receber uma sequência de tokens e prever a distribuição de probabilidade do próximo token.**

---

## 4. Pré-treinamento vs. SFT

- **Pré-treinamento (Base):** o modelo lê grandes volumes de texto aberto em pt-BR e aprende gramática, fatos, estilo e coerência prevendo sempre o próximo token.
- **SFT (Supervised Fine-Tuning):** o *mesmo* modelo continua treinando, mas agora em pares de *pergunta → resposta* (com template de chat), e a **loss é calculada apenas na resposta** — ensinando o modelo a seguir instruções em vez de apenas continuar textos.

---

## 5. Como Validamos o Entendimento

A cada etapa concluída:
1. Criamos o módulo pequeno e isolado.
2. Rodamos um teste rápido (ex.: `check_env.py`, testes de shape, causalidade, loss caindo em um micro-batch).
3. Registramos métricas e decisões reais em `docs/`.
