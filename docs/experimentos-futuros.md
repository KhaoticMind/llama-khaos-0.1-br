# Laboratório de Ideias — Experimentos Futuros (`v2` e Mini-Lab `20M`)

> **Objetivo deste documento:** registrar ideias arquiteturais e de escala que surgiram durante o desenvolvimento do `llama-khaos-0.1-br` para testarmos **depois** de concluir a v1 (pré-treino + SFT + GGUF de `100M`).

---

## 1. Metodologia do Mini-Lab `20M`

Antes de gastar 12 horas (ou créditos de nuvem) numa arquitetura nova, a regra de ouro de pesquisa é testar em escala reduzida e controlada:

- **Tamanho de bancada:** **`~20M` parâmetros** (ex.: `hidden_size = 384`, `num_hidden_layers = 8..10`, `vocab_size = 16.384`).
- **Orçamento de tokens (Chinchilla `20×`):** **`~400M` tokens** (usando exatamente o mesmo `train.bin` e o mesmo `val.bin` fixo!).
- **Tempo estimado na RTX 5060 Ti (`bf16` + `--compile`):** **~25 a 40 minutos por experimento**.
- **Critério de comparação justa:** mesma `seed`, mesmos lotes de validação (`val_loss` e `val_ppl` fixos), medindo **perplexidade por FLOP** e **perplexidade por parâmetro**.

---

## 2. Fila de Experimentos Arquiteturais (`experiments/`)

### Experimento 0 — *Baseline* (`llama-khaos-20m` padrão)
- Nossa arquitetura Llama atual (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, residual simples `x + f(x)`).
- Serve de régua para saber se cada ideia abaixo realmente ganha da arquitetura clássica.

### Experimento 1 — *Looped Transformer* com `k` fixo *(inspirado em Dory 1/2, Inkling 2 Mini e MobileLLM)*
- **Ideia:** dividir a rede em **entrada + bloco central em loop fixo (`k = 2` ou `k = 3`) + saída**, reutilizando os mesmos pesos no miolo para multiplicar a profundidade lógica sem aumentar o número de parâmetros físicos.
  - Exemplo na escala `100M` (`14` camadas físicas): `2` entrada + `10` meio (`×2`) + `2` saída = **`24` camadas lógicas** (ou `3 + 8×3 + 3 = 30` camadas lógicas!).
- **Consciência da volta (parâmetro extra):**
  - **Opção A (*Loop Embedding*):** somar `loop_emb[volta]` (`hidden_size` números por volta) ao vetor `x`.
  - **Opção B (`RMSNorm` separado por volta — preferida para GGUF!):** compartilhar as matrizes pesadas (`Q/K/V/O` e `MLP`, `99,9%` dos pesos), mas dar a cada volta os **seus próprios `RMSNorm`** (`< 0,05%` de params extras). Permite que cada volta enfatize canais diferentes **e ainda permite "desenrolar" (*unroll*) o loop em camadas sequenciais na exportação para rodar 100% nativo no `llama.cpp` oficial!**
- **Hipótese a medir:** melhora de `val_loss` com mesmo número de parâmetros vs. custo extra de ~`1,7×`–`2,5×` em FLOPs.

### Experimento 2 — Link direto da entrada `x0` para camadas ocultas *(estilo `modded-nanogpt` / U-Net)*
- **Ideia:** sem loop — misturar o embedding inicial `x0` diretamente na entrada de cada camada (ou de camadas selecionadas):
  ```python
  x = a * x + b * x0
  ```
- **Custo:** apenas **2 escalares aprendíveis por camada** e quase zero FLOPs extras.
- **Hipótese a medir:** convergência mais rápida (*gradient highway* direto para o embedding) e melhor preservação de detalhes finos (pontuação, números, grafia) nas camadas profundas.
- **Trade-off:** sai do formato padrão Llama no `llama.cpp`.

### Experimento 3 — Conexão residual de 2ª ordem (`L → L+1` e `L → L+2`)
- **Ideia:** cada camada `L+2` recebe explicitamente uma combinação ponderada da saída da camada anterior (`L+1`) e da retrasada (`L`):
  ```python
  entrada = w1 * x_{L+1} + w2 * x_L
  ```
- **Hipótese a medir:** controle explícito entre o estado mais "cru" (`L`) e o mais processado (`L+1`), funcionando como um integrador numérico de 2ª ordem (*DenseFormer* / *Leapfrog*).
- **Trade-off:** custo quase zero no PyTorch, mas sai do formato padrão Llama no `llama.cpp`.

### Experimento 4 — *Depth-wise RNN* (GRU compartilhada ao longo das camadas)
- **Ideia:** adicionar um estado oculto `s` ("caderno de rascunho") gerenciado por uma **mini-GRU com pesos compartilhados** por todas as camadas:
  ```text
  Camada 0 ──► [GRU compartilhada] ──(s0)──► Camada 1 ──► [GRU compartilhada] ──(s1)──► ...
  ```
- **Por que é diferente do `+` residual:** a GRU tem portões de **escrever e apagar** (lápis + borracha), permitindo limpar informação intermediária já usada em vez de só somar tudo no mesmo vetor.
- **Vantagem na GPU:** como a recorrência acontece ao longo das `N` camadas (e **não** dos `1.024` tokens), os tokens continuam **100% paralelos na GPU**!

### Experimento 5 — Atenção Híbrida (*Sliding Window* + *Full Attention*)
- **Ideia:** intercalar camadas de janela local (ex.: janela de `512` tokens) com camadas esporádicas de atenção global, inspirada em Gemma/Qwen modernos.
- **Objetivo principal:** destravar treinos com **contexto maior (`4.096` ou `8.192` tokens)** dentro dos `16 GB` de VRAM da RTX 5060 Ti.

### Experimento 6 — *Mixture-of-Experts* (MoE) no MLP
- **Ideia:** manter `Attention (Q/K/V/O)` compartilhada e substituir o `MLP` de cada camada por `Router (Linear + Softmax) → Top-K` de `N` MLPs (opcionalmente + 1 *Shared Expert* fixo).
- **Nota:** mais indicado para escalas maiores (`>= 300M–1B` totais), mas vale um protótipo didático no mini-lab para estudar *load balancing loss* na prática.

---

## 3. Mapa de Escala Futura (além do `0.1B`)

Referência prática baseada na RTX 5060 Ti (16 GB) e em créditos do Google Colab:

| Modelo alvo | Tokens (Chinchilla) | Hardware sugerido | Tempo estimado | Observações |
| :---: | :---: | :--- | :---: | :--- |
| **`0.1B`** *(atual)* | `2B` | RTX 5060 Ti (local) | ~11–12 h | Ponto doce local (`5,44 GiB` VRAM) |
| **`0.3B`** | `6B` | RTX 5060 Ti (local) **ou** Colab H100 | ~4–5 d *(local)* / ~9 h *(H100)* | Cabe em 1 única sessão de H100 (~160 créditos) |
| **`0.5B`** | `10B` | Colab H100 | ~20–25 h | Cabe em ~360–450 créditos, mesmo código PyTorch |
| **`1.0B`** | `20B` | Colab TPU v6e-1 *(ou cluster 4–8× H100)* | ~75–85 h *(TPU v6e-1)* | ~310–350 créditos na TPU v6e-1 (requer port para PyTorch/XLA ou JAX) |
