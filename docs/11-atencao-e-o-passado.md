# 11 — Como a Atenção "vê" os tokens passados (Q, K, V e Máscara Causal)

> **Por que este capítulo existe?** Os dados estão prontos em `uint16` (`2,215B` tokens!). Antes de escrever a primeira linha do modelo Llama em PyTorch, precisamos entender **o coração do Transformer**: como um token consegue olhar para trás na frase e descobrir o que importa.

---

## 1. O problema antes dos Transformers: como funcionava uma RNN?

Antes de 2017 — ano em que pesquisadores do Google publicaram o famoso artigo científico [*"Attention Is All You Need"*](https://arxiv.org/abs/1706.03762), que inventou a arquitetura **Transformer** — a forma mais comum de ler texto com redes neurais era a **RNN (*Recurrent Neural Network* — Rede Neural Recorrente)**.

Para entender a limitação dela, imagine a frase completa abaixo:

> **`"O cachorro perseguiu o gato porque ele estava com fome."`**

Uma RNN lê essa frase **uma palavra por vez**, em fila. Ela não tem um caderno onde guarda todas as palavras anteriores — ela só tem **um único post-it de tamanho fixo** (uma lista fixa de números, chamada de *estado oculto*, que funciona como a "memória de curto prazo" da rede).

A cada palavra nova, a RNN tenta **escrever a informação nova em cima do que já estava no mesmo post-it**, tentando manter um resumo do passado junto com a palavra atual:

```text
  Passo 1: lê "O"          ──▶ escreve [resumo 1] no post-it
  Passo 2: lê "cachorro"   ──▶ mistura com [resumo 1]  ──▶ reescreve [resumo 2]
  Passo 3: lê "perseguiu"  ──▶ mistura com [resumo 2]  ──▶ reescreve [resumo 3]
  Passo 4: lê "o"          ──▶ mistura com [resumo 3]  ──▶ reescreve [resumo 4]
  Passo 5: lê "gato"       ──▶ mistura com [resumo 4]  ──▶ reescreve [resumo 5]
  Passo 6: lê "porque"     ──▶ mistura com [resumo 5]  ──▶ reescreve [resumo 6]
  Passo 7: lê "ele"        ──▶ mistura com [resumo 6]  ──▶ reescreve [resumo 7]
```

Percebe o problema? Quando a RNN chega em **`"ele"`** (ou, pior ainda, na 500ª palavra de um texto), ela já escreveu **dezenas ou centenas de vezes uma em cima da outra no mesmo post-it** — no final fica difícil distinguir com clareza o que estava lá por baixo!

Isso causava **dois problemas enormes**:
1. **Esquecimento ("telefone sem fio"):** quanto mais longa a frase, mais o começo vai se borrando e se perdendo.
2. **Impossível paralelizar na GPU:** para calcular o passo `7` (`"ele"`), a RNN *precisava* esperar terminar o `6`, que esperava o `5`, que esperava o `4`... desperdiçando o poder paralelo das GPUs modernas.

*(Outra tentativa da época eram as **CNNs — Redes Convolucionais**, famosas em imagens: elas conseguiam rodar em paralelo, mas funcionavam como olhar a frase por uma **janelinha pequena**, enxergando só 3 ou 5 palavras vizinhas de cada vez — difícil de conectar um sujeito lá no começo do parágrafo com um verbo no final.)*

---

## 2. A virada da Atenção: olhar a mesa inteira de uma vez

A **Self-Attention (Auto-Atenção)** resolve os dois problemas com uma ideia genial: **em vez de reescrever um único post-it em fila, colocamos todas as palavras da frase sobre a mesa e deixamos cada palavra consultar diretamente qualquer palavra anterior!**

Voltando à mesma frase:
> **`"O cachorro perseguiu o gato porque ele estava com fome."`**

Quando o modelo processa **`"ele"`**, ele precisa descobrir: *quem é "ele"? O cachorro ou o gato?*
Na Atenção, **`"ele"`** olha diretamente para `"O"`, `"cachorro"`, `"perseguiu"`, `"o"`, `"gato"`, `"porque"` — **sem telefone sem fio** e **em paralelo para todas as palavras da frase ao mesmo tempo**!

---

## 3. Como a Atenção funciona de verdade (`Q`, `K` e `V`)

Lembra que cada token entra na camada como um vetor de **`768` números**?
Antes de comparar os tokens entre si, o modelo passa cada token por **3 projeções lineares diferentes** (`q_proj`, `k_proj`, `v_proj` — cada uma é só uma multiplicação de matrizes com pesos que a rede aprende durante o treino).

Assim, **cada token ganha 3 papéis** ao mesmo tempo:

- **`Q` (*Query* — o que eu procuro):** representa a "pergunta" daquele token.
  - Ex.: o vetor `Q` de **`"ele"`** aprende a procurar *"qual sujeito masculino apareceu antes?"*.
- **`K` (*Key* — minha etiqueta):** representa como aquele token se "anuncia" para os outros.
  - Ex.: o vetor `K` de **`"cachorro"`** e de **`"gato"`** se anunciam como *"sou um substantivo masculino/animal"*.
- **`V` (*Value* — o conteúdo que eu entrego):** representa a informação útil daquele token que vale a pena copiar se alguém prestar atenção nele.

### A conta acontecendo na prática (olhando só para a palavra `"ele"`)

Vamos acompanhar exatamente o que acontece quando calculamos o novo vetor de **`"ele"`**:

**Passo 1 — Medir afinidade (`Q · K`):**
Pegamos a pergunta **`Q("ele")`** e fazemos o **produto escalar** (multiplicar número por número e somar tudo) com a etiqueta **`K`** de cada palavra anterior.
- Quanto mais parecidos os vetores `Q` e `K`, **maior** o número resultante (afinidade alta).
- Resultado: **1 pontuação bruta** para cada palavra anterior!

```text
  Q("ele") · K("O")         =  0.2
  Q("ele") · K("cachorro")  =  4.1   <-- combinou muito!
  Q("ele") · K("perseguiu") =  0.8
  Q("ele") · K("o")         =  0.1
  Q("ele") · K("gato")      =  3.5   <-- combinou bastante!
  Q("ele") · K("porque")    =  0.4
  Q("ele") · K("ele")       =  1.0
```

**Passo 2 — Escalar (`÷ √head_dim`):**
Dividimos essas pontuações por `√64 = 8`. Isso evita que os números fiquem grandes demais antes do próximo passo (o que travaria o aprendizado dos gradientes).

**Passo 3 — Virar porcentagens (`softmax`, depois da máscara causal):**
O `softmax` transforma essas pontuações em **pesos entre `0%` e `100%`** que somam exatamente `100%` (e a máscara causal garante `0%` para tudo que vem *depois* de `"ele"`):

```text
  pesos de atenção de "ele":
    "O"         ->   2%
    "cachorro"  ->  52%   ◄── maior atenção!
    "perseguiu" ->   5%
    "o"         ->   2%
    "gato"      ->  30%   ◄── segunda maior atenção!
    "porque"    ->   3%
    "ele"       ->   6%
    ("estava", "com", "fome" -> 0%, bloqueados pela máscara causal)
```

**Passo 4 — Misturar os conteúdos (`pesos × V`):**
Agora montamos o **novo vetor de `"ele"`** fazendo uma **média ponderada** dos vetores `V` de cada palavra:

```text
  novo_vetor("ele") = 0.02 * V("O")
                    + 0.52 * V("cachorro")
                    + 0.05 * V("perseguiu")
                    + 0.02 * V("o")
                    + 0.30 * V("gato")
                    + 0.03 * V("porque")
                    + 0.06 * V("ele")
```

Olha o que aconteceu: **antes da Atenção**, `"ele"` era um pronome genérico que não sabia a quem se referia. **Depois da Atenção**, o vetor de `"ele"` foi atualizado misturando `52%` do conteúdo de `"cachorro"` e `30%` do conteúdo de `"gato"` — agora o MLP e as próximas camadas *sabem* de quem a frase está falando!

*(E isso não acontece só para `"ele"` — a GPU faz essa mesma conta para **todas as palavras da frase ao mesmo tempo**, usando multiplicação de matrizes!)*

---

## 4. Como a atenção "vê" o passado — e NUNCA espia o futuro (Máscara Causal)

Como estamos treinando o modelo para **prever o próximo token**, uma palavra **não pode colar olhando as palavras que vêm depois dela**!

Veja a matriz `seq_len × seq_len` de pontuações para a frase `"O cachorro correu"`:

```text
                       K (tokens que podem ser consultados)
                        "O"     "cachorro"   "correu"
  Q ("O")         [   pontuação     -∞          -∞     ]
  Q ("cachorro")  [   pontuação   pontuação     -∞     ]
  Q ("correu")    [   pontuação   pontuação   pontuação ]
```

Antes de aplicar o `softmax`, nós **substituímos todo o triângulo acima da diagonal principal por `-∞` (menos infinito)**:
- Como `e^(-∞) = 0`, depois do `softmax` o peso para qualquer token futuro vira **exatamente `0%`**!
- `"O"` só enxerga `"O"`.
- `"cachorro"` enxerga `"O"` e `"cachorro"`.
- `"correu"` enxerga `"O"`, `"cachorro"` e `"correu"`.

É **isso** que significa **"Atenção Causal"**: o presente só pode depender do **passado** (causa → efeito), nunca do futuro — e mesmo assim toda a matriz é calculada **de uma só vez em paralelo na GPU**!

*(No PyTorch moderno, usamos `F.scaled_dot_product_attention(..., is_causal=True)` — o famoso **SDPA / FlashAttention** — que faz esses 4 passos em um kernel CUDA fundido, muito mais rápido e sem precisar guardar a matriz gigante `seq_len × seq_len` inteira na VRAM!)*

---

**E agora?** Entendemos o coração da Atenção (`Q`, `K`, `V` e máscara causal). Mas ainda faltam **4 detalhes cruciais** que transformam um Transformer genérico de 2017 em um **Llama moderno**:
1. Por que dividir a atenção em várias **cabeças** — e por que **GQA (`12 Q / 4 KV`)**?
2. Se tudo é calculado em paralelo, como o modelo sabe a **ordem das palavras** (**RoPE**)?
3. O que fazem **RMSNorm** e **SwiGLU**?

Vamos abrir essas 4 peças no próximo capítulo!

[← 10 — Etapa 3: Shards binários (`uint16` / `memmap`)](10-etapa-3-shards.md) · [Índice](index.md) · **Próximo:** [12 — As 4 peças modernas do Llama →](12-pecas-do-llama.md)
