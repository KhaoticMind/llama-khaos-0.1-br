# 00 — Visão Geral (O Filme Inteiro)

Antes de mergulhar em matrizes, gradientes e código, vale enxergar o sistema inteiro em **uma única página**.

O objetivo do **`llama-khaos-0.1-br`** é construir um modelo de linguagem de **~100M parâmetros**, nativamente em **português do Brasil (pt-BR)**, seguindo a arquitetura padrão **Llama** — ou seja, pronto para ser exportado em **GGUF** e executado diretamente no **`llama.cpp`**.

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

## 2. Por que organizar em 3 camadas?

Estudar um LLM pode ficar confuso rápido se misturarmos a visão do processo com matemática de baixo nível no mesmo lugar. Por isso, este repositório é separado em 3 camadas:

| Camada | Pergunta que responde | Onde fica |
| :--- | :--- | :--- |
| **1. Visão geral** | *O que o sistema faz e em que ordem?* | `docs/` e `scripts/` |
| **2. Orquestração** | *Como os dados entram, como o modelo é montado e treinado?* | `src/llama_khaos/model/model.py`, `train/`, `data/` |
| **3. Engine (PyTorch puro)** | *Como cada peça funciona por dentro?* | `rmsnorm.py`, `rope.py`, `attention.py`, `mlp.py`, `block.py` |

A montagem principal do modelo foi pensada para ser tão clara quanto uma API declarativa (no espírito de um Keras): você vê as camadas sendo empilhadas e conectadas, e pode abrir o arquivo de qualquer peça quando quiser dar *zoom*.

---

## 3. Pré-treinamento vs. SFT

Ao longo do projeto, o **mesmo modelo** passa por duas fases de treino:

- **Pré-treinamento (Modelo Base):** lê grandes volumes de texto aberto em pt-BR e aprende gramática, fatos, estilo e coerência tentando prever sempre o próximo token.
- **SFT (*Supervised Fine-Tuning*):** continua treinando a partir do modelo base, agora em pares de *pergunta → resposta* com template de chat. A diferença é que a **loss é calculada apenas na resposta** — ensinando o modelo a seguir instruções em vez de apenas continuar textos.

---

## 4. Como validamos cada passo

A cada etapa concluída:
1. Criamos o módulo pequeno e isolado.
2. Rodamos um teste rápido e objetivo (verificação de GPU, shapes, métricas em dados *held-out*, loss caindo em um micro-batch).
3. Registramos decisões e números reais aqui em `docs/`.

---

**E agora?** Com o mapa inteiro na cabeça, vamos começar pela base: afinal, o que existe dentro de um LLM e o que exatamente entra e sai dele?

[Índice](index.md) · **Próximo:** [01 — O que é um LLM →](01-o-que-e-um-llm.md)
