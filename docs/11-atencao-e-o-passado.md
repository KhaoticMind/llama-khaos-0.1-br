# 11 — Como a Atenção "vê" os tokens passados (Q, K, V e Máscara Causal)

> **Por que este capítulo existe?** Os dados estão prontos em `uint16` (`2,215B` tokens!). Antes de escrever a primeira linha do modelo Llama em PyTorch, precisamos entender **o coração do Transformer**: como um token consegue olhar para trás na frase e descobrir o que importa.

---

## 1. O problema antes dos Transformers: como funcionava uma RNN?

Antes de 2017 (*"Attention Is All You Need"*), a forma mais famosa de ler texto com redes neurais era a **RNN (*Recurrent Neural Network* — Rede Neural Recorrente)**.

Imagine tentar ler um livro inteiro **passando um único post-it de memória** de palavra em palavra:

```text
  RNN (leitura sequencial — "telefone sem fio"):

  "O" ──▶ [memória 1] ──▶ "cachorro" ──▶ [memória 2] ──▶ ... ──▶ "ele" ──▶ [memória 8]
```

Uma RNN lê **um token por vez**, em fila. Para entender a 500ª palavra, tudo o que ela sabe sobre a 1ª palavra precisou sobreviver espremido dentro daquele único vetor de memória.

Isso causava **dois problemas enormes**:
1. **Esquecimento (gargalo de memória):** quanto mais longa a frase, mais a informação antiga se perdia no "telefone sem fio".
2. **Impossível paralelizar na GPU:** para calcular a palavra `10`, a RNN *precisava* esperar terminar a `9`, que esperava a `8`... desperdiçando o poder paralelo das GPUs modernas.

*(Outra tentativa da época eram as **CNNs — Redes Convolucionais**, famosas em imagens: elas conseguiam rodar em paralelo, mas funcionavam como olhar a frase por uma **janelinha pequena**, enxergando só 3 ou 5 palavras vizinhas de cada vez — difícil de conectar um sujeito lá no começo do parágrafo com um verbo no final.)*

---

## 2. A virada da Atenção: olhar a mesa inteira de uma vez

A **Self-Attention (Auto-Atenção)** resolve os dois problemas com uma ideia genial: **em vez de passar um post-it em fila, colocamos todos os tokens sobre a mesa e deixamos cada token consultar diretamente qualquer token anterior!**

Pense na frase em português:
> `"O cachorro perseguiu o gato porque ele estava com fome."`

Quando o modelo chega na palavra **`"ele"`**, ele precisa descobrir: *quem é "ele"? O cachorro ou o gato?*
Na Atenção, **`"ele"`** olha diretamente para `"cachorro"`, `"perseguiu"`, `"gato"`, `"porque"`... sem passar por nenhum telefone sem fio, e **em paralelo para todas as palavras da frase ao mesmo tempo**!

---

## 3. O que são `Q`, `K` e `V`? (A analogia da biblioteca)

Para cada token (que já virou um vetor de `768` números), o modelo cria **3 versões especializadas** dele mesmo usando 3 matrizes lineares (`q_proj`, `k_proj`, `v_proj`):

- **`Q` (*Query* — Pergunta / Consulta):** *"O que eu estou procurando agora?"*
  - Ex.: o token **`"ele"`** faz uma pergunta do tipo: *"estou procurando um ser vivo masculino citado antes que possa sentir fome"*.
- **`K` (*Key* — Chave / Etiqueta):** *"O que eu tenho para oferecer se alguém me procurar?"*
  - Ex.: **`"cachorro"`** e **`"gato"`** carregam etiquetas do tipo: *"sou um animal, sujeito/objeto da frase"*.
- **`V` (*Value* — Valor / Conteúdo):** *"Se você decidir prestar atenção em mim, aqui está a informação que eu te entrego."*

### Como `Q`, `K` e `V` funcionam em 4 passos simples

1. **Comparar cada `Q` com todas as `K`s (produto escalar `Q · Kᵀ`):**
   Mede o quanto a pergunta de um token "combina" com a etiqueta de cada outro token. Resultado: uma **tabela `seq_len × seq_len`** de pontuações brutas.
2. **Escalar por `1 / √head_dim`:**
   Só divide por `√64 = 8` para os números não ficarem grandes demais (evitando que o `softmax` trave os gradientes).
3. **Aplicar a Máscara Causal + `softmax`:**
   Zera a atenção para o **futuro** e transforma cada linha em **pesos percentuais que somam `100%`** (ex.: `"ele"` dá `55%` de atenção para `"cachorro"`, `30%` para `"gato"`, `15%` distribuídos no resto).
4. **Misturar os `V`s usando esses pesos (`pesos × V`):**
   O novo vetor de `"ele"` vira uma **média ponderada** dos conteúdos (`V`) dos tokens em que ele prestou mais atenção! Agora `"ele"` carrega dentro de si o contexto de `"cachorro"` e `"gato"`.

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
