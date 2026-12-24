# 11 — Como a Atenção "vê" os tokens passados (Q, K, V e Máscara Causal)

> **Por que este capítulo existe?** Os dados estão prontos em `uint16` (`2,215B` tokens!). Antes de escrever a primeira linha do modelo Llama em PyTorch, precisamos entender **o coração do Transformer**: como um token consegue olhar para trás na sequência e descobrir o que importa.

---

## 1. O problema antes dos Transformers: 1 único post-it (RNN)

Antes de 2017 — ano em que pesquisadores do Google publicaram o famoso artigo científico [*"Attention Is All You Need"*](https://arxiv.org/abs/1706.03762), que inventou a arquitetura **Transformer** — a forma mais comum de processar sequências com redes neurais era a **RNN (*Recurrent Neural Network* — Rede Neural Recorrente)**.

Para entender a limitação dela, pense na sequência abaixo (para simplificar a leitura, vamos imaginar 1 palavra = 1 token):

> **`"O cachorro perseguiu o gato porque ele estava com fome."`**

Uma RNN lê essa sequência **um token por vez**, em fila. Ela não tem um caderno onde guarda cada token separado — ela só tem **um único post-it de tamanho fixo** (uma lista fixa de números, chamada de *estado oculto*).

A cada novo token, a RNN tenta **escrever a informação nova em cima do que já estava no mesmo post-it**, tentando manter um resumo do passado junto com o token atual:

```text
  Passo 1: lê "O"          ──▶ escreve [resumo 1] no post-it
  Passo 2: lê "cachorro"   ──▶ escreve em cima de [resumo 1] ──▶ [resumo 2]
  Passo 3: lê "perseguiu"  ──▶ escreve em cima de [resumo 2] ──▶ [resumo 3]
  Passo 4: lê "o"          ──▶ escreve em cima de [resumo 3] ──▶ [resumo 4]
  Passo 5: lê "gato"       ──▶ escreve em cima de [resumo 4] ──▶ [resumo 5]
  Passo 6: lê "porque"     ──▶ escreve em cima de [resumo 5] ──▶ [resumo 6]
  Passo 7: lê "ele"        ──▶ escreve em cima de [resumo 6] ──▶ [resumo 7]
```

Percebe o problema? Quando a RNN chega em **`"ele"`** (ou, pior ainda, no 500º token de um texto), ela já escreveu **dezenas ou centenas de vezes uma em cima da outra no mesmo post-it** — no final fica difícil distinguir com clareza o que estava lá por baixo!

Isso causava **dois problemas enormes**:
1. **Esquecimento:** quanto mais longa a sequência, mais o começo vai ficando borrado.
2. **Impossível paralelizar na GPU:** para calcular o passo `7` (`"ele"`), a RNN *precisava* esperar terminar o `6`, que esperava o `5`, que esperava o `4`...

*(Outra tentativa da época eram as **CNNs — Redes Convolucionais**, famosas em imagens: elas rodavam em paralelo, mas funcionavam como olhar a sequência por uma **janelinha pequena**, enxergando só poucos tokens vizinhos de cada vez — difícil de conectar um sujeito lá no começo do parágrafo com um verbo no final.)*

---

## 2. A virada da Atenção: `seq_len` post-its na mesa

A **Self-Attention (Auto-Atenção)** resolve os dois problemas mudando a regra do jogo:

**Em vez de 1 único post-it sobrescrito o tempo todo, agora temos `seq_len` post-its espalhados sobre a mesa em cada camada — 1 post-it próprio para cada token!**

Nenhum token apaga nem escreve em cima do outro. Voltando à mesma frase:
> **`"O cachorro perseguiu o gato porque ele estava com fome."`**

Quando o modelo processa o token **`"ele"`**, ele precisa descobrir: *quem é "ele"? O cachorro ou o gato?*
Na Atenção, **`"ele"`** olha diretamente para os post-its de `"O"`, `"cachorro"`, `"perseguiu"`, `"o"`, `"gato"` e `"porque"` — **sem nada sobrescrito** e **para todos os tokens da sequência ao mesmo tempo na GPU**!

---

## 3. Como funciona a busca (`Q`, `K` e `V`)

Em cada camada, cada um dos **`seq_len`** tokens na mesa ganha **3 papéis** (pense como 3 campos no seu post-it):

- **`Q` (*Query* — Busca):** *"O que eu estou procurando nos tokens anteriores?"*
  - Ex.: o `Q` de **`"ele"`** procura um sujeito masculino citado antes.
- **`K` (*Key* — Etiqueta):** *"Como eu posso ser encontrado se outro token me procurar?"*
  - Ex.: o `K` de **`"cachorro"`** e de **`"gato"`** anunciam *"sou um substantivo masculino / animal"*.
- **`V` (*Value* — Conteúdo):** *"Se você decidir prestar atenção em mim, aqui está a informação que eu te entrego."*

Assim, em cada camada, temos **uma fila de tamanho `seq_len` para `Q`**, **uma fila de tamanho `seq_len` para `K`** e **uma fila de tamanho `seq_len` para `V`** (um trio para cada token da sequência).

### A busca acontecendo em 3 passos simples (olhando para `"ele"`)

1. **Comparar `Q` com os `K` anteriores (dar notas de compatibilidade):**
   O token **`"ele"`** pega a sua busca **`Q("ele")`** e compara com a etiqueta **`K`** de cada token anterior na mesa. Quem combina mais ganha uma nota maior:
   - `"cachorro"` → nota alta (combinou muito!)
   - `"gato"` → nota boa (também combinou!)
   - `"O"`, `"perseguiu"`, `"o"`, `"porque"` → notas baixas

2. **Bloquear o futuro e transformar em porcentagens:**
   Zeramos qualquer token que venha *depois* de `"ele"` (para o modelo não colar) e transformamos as notas em **porcentagens que somam `100%`**:
   ```text
     atenção de "ele":
       "O"         ->   2%
       "cachorro"  ->  52%   ◄── maior foco!
       "perseguiu" ->   5%
       "o"         ->   2%
       "gato"      ->  30%   ◄── segundo maior foco!
       "porque"    ->   3%
       "ele"       ->   6%
       ("estava", "com", "fome" -> 0%, bloqueados por estarem no futuro)
   ```

3. **Misturar os conteúdos (`V`) nessas proporções:**
   O novo significado do token **`"ele"`** passa a ser uma mistura ponderada dos conteúdos (`V`) dos tokens em que ele prestou atenção:
   ```text
     novo "ele" = 52% do conteúdo de "cachorro"
                + 30% do conteúdo de "gato"
                + ... (restante distribuído)
   ```

Antes da Atenção, `"ele"` era um pronome genérico. Depois da Atenção, o post-it de `"ele"` carrega o contexto de `"cachorro"` e `"gato"` — e a GPU faz essa busca para **todos os `seq_len` tokens ao mesmo tempo**!

> **Duas dúvidas muito comuns aqui:**
> - **Quantos tokens de `V` ele escolhe?** Ele **não** faz um corte fixo (tipo "só os 2 maiores") — ele mistura **todos os tokens anteriores e a si mesmo**. Quem parece "escolhido" apenas recebeu uma porcentagem alta (`52%`, `30%`), enquanto tokens irrelevantes ficam perto de `0%`. Misturar todos suavemente é essencial para a rede conseguir ajustar os pesos aos poucos durante o treino.
> - **Quem decide onde prestar atenção?** **O próprio treinamento!** No início os pesos são aleatórios e a atenção é bagunçada. A cada erro na previsão do próximo token, o treino ajusta como cada token gera `Q`, `K` e `V` — e regras de português (pronomes, concordância, contexto) emergem **sozinhas**, sem ninguém programar nada à mão.

---

## 4. Como a Atenção garante que ninguém espia o futuro (Máscara Causal)

Como estamos treinando o modelo para **prever o próximo token**, um token **nunca pode olhar os tokens que vêm depois dele**.

Quando todos os `seq_len` tokens comparam seus `Q` com todos os `seq_len` `K`, nasce uma **tabela `seq_len × seq_len`** de notas. Veja o exemplo curto para `"O cachorro correu"`:

```text
                       K (tokens que podem ser consultados)
                        "O"     "cachorro"   "correu"
  Q ("O")         [     nota        -∞          -∞   ]
  Q ("cachorro")  [     nota       nota         -∞   ]
  Q ("correu")    [     nota       nota        nota  ]
```

Antes de transformar as notas em porcentagens, colocamos **`-∞` (menos infinito)** em todo o triângulo acima da diagonal:
- Na conta que converte notas em porcentagens (`softmax`), `-∞` vira **exatamente `0%`**.
- `"O"` só enxerga `"O"`.
- `"cachorro"` enxerga `"O"` e `"cachorro"`.
- `"correu"` enxerga `"O"`, `"cachorro"` e `"correu"`.

É isso que significa **Atenção Causal**: cada token só vê o **passado e a si mesmo**, nunca o futuro — mantendo todo o cálculo paralelo na GPU!

> **Por baixo dos panos (detalhe matemático opcional):**
> Na implementação em PyTorch, cada token entra como um vetor de `768` números e gera `Q`, `K` e `V` via 3 matrizes treináveis (`q_proj`, `k_proj`, `v_proj`). As notas de compatibilidade vêm do produto escalar `Q · Kᵀ`, divididas por `√head_dim` (`√64 = 8`) para manter a estabilidade numérica, seguidas da máscara causal, `softmax` e multiplicação por `V`. Usamos `F.scaled_dot_product_attention(..., is_causal=True)` (SDPA / FlashAttention), que executa tudo isso em um kernel CUDA fundido sem precisar guardar a tabela `seq_len × seq_len` inteira na VRAM.

---

**E agora?** Entendemos o coração da Atenção (`seq_len` post-its, busca `Q/K/V` e máscara causal). Mas ainda faltam **4 peças modernas** que fazem o Llama brilhar: **GQA**, **RoPE**, **RMSNorm** e **SwiGLU** — vamos vê-las no próximo capítulo!

[← 10 — Etapa 3: Shards binários (`uint16` / `memmap`)](10-etapa-3-shards.md) · [Índice](index.md) · **Próximo:** [12 — As 4 peças modernas do Llama →](12-pecas-do-llama.md)
