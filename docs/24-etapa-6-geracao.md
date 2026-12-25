# 24 — Etapa 6: Geração de Texto, Decodificação e Limite de Contexto

> **Por que este capítulo existe?** O modelo treina prevendo *logits* (pontuações para os `16.384` tokens do vocabulário). Mas como esses números viram texto contínuo em português? Aqui explicamos **Greedy Decoding**, **Temperature**, **Top-k**, o que fica no nosso código vs. no **`llama.cpp`**, por que respeitamos o limite de **`1.024`** tokens de contexto — e mostramos a evolução real do `llama-khaos-0.1-br` de **1 → 10 → 100 passos** em CPU!

Arquivos envolvidos:
- [`src/llama_khaos/model/model.py`](../src/llama_khaos/model/model.py) — método `LlamaForCausalLM.generate()`
- [`scripts/generate.py`](../scripts/generate.py) — CLI para carregar qualquer checkpoint `.pt` e gerar continuações

---

## 1. Como funciona a geração (1 token por vez)

Gerar texto é um loop simples chamado de **geração autoregressiva**:

```text
  1. Prompt entra no modelo: "Bom dia! Hoje o tempo"
  2. Modelo devolve logits -> olhamos apenas a ÚLTIMA posição (16.384 notas)
  3. Escolhemos 1 próximo token (ex.: " está")
  4. Grudamos no final: "Bom dia! Hoje o tempo está"
  5. Repetimos até bater `max_new_tokens` ou gerar `<|end_of_text|>` (EOS)
```

---

## 2. Como escolher o próximo token? (`Greedy`, `Temperature`, `Top-k`)

Em cada passo, o modelo entrega **`16.384` pontuações brutas (*logits*)** — uma para cada token possível. Existem 3 controles clássicos para decidir qual token escolher (todos implementados em `LlamaForCausalLM.generate()`):

### 1. **Greedy Decoding (`temperature = 0.0`)**
- Escolhe **sempre o token #1** de maior pontuação (`torch.argmax`).
- **Prós:** 100% determinístico (mesmo prompt → sempre a mesma resposta).
- **Contras:** costuma ficar travado em repetições ou frases "sem graça".

### 2. **Temperature (`temperature > 0.0`)**
Antes de transformar os *logits* em probabilidades (`softmax`), dividimos todas as notas por `temperature` (`logits = logits / T`):

| Valor de `T` | Efeito nas probabilidades | Comportamento na prática |
| :---: | :--- | :--- |
| **`T = 0.0`** | *Greedy* (100% no #1) | Totalmente determinístico. |
| **`T < 1.0`** *(ex.: `0.5`)* | Aumenta a vantagem dos favoritos | Mais conservador, previsível e focado. |
| **`T = 1.0`** | Probabilidades originais | Equilíbrio padrão. |
| **`T > 1.0`** *(ex.: `1.2`)* | Achata as diferenças | Mais criativo — mas pode começar a viajar/errar. |

### 3. **Top-k (`top_k = 40`)**
Mesmo com temperatura boa, existem milhares de tokens absurdos com `0,001%` de chance cada — somados, eles ainda podem ser sorteados por azar e estragar uma frase inteira.
- O **`top_k = 40`** mantém apenas os **`40` tokens mais prováveis** e zera (`-∞`) os outros `16.344` antes do sorteio (`torch.multinomial`).
- Assim o modelo continua variado e natural, sem nunca sortear lixo da cauda longa!

---

## 3. Nosso código agora vs. o que fica com o `llama.cpp` depois

É super importante separar **o que está dentro do modelo** do **que é responsabilidade do motor de inferência**:

- **Agora (em PyTorch, para testar checkpoints durante o treino):**
  `temperature`, `top_k`, `argmax`/`multinomial` e o loop de geração estão em **`LlamaForCausalLM.generate()`** ([`model.py`](../src/llama_khaos/model/model.py)) e na CLI [`scripts/generate.py`](../scripts/generate.py).
- **Depois (na Etapa 8, rodando o `.gguf` no `llama.cpp`):**
  O arquivo **GGUF** guarda **apenas os pesos e a configuração** do modelo — ele só sabe receber tokens e devolver *logits*. Todo o processo de amostragem (`--temp`, `--top-k`, `--top-p`, *repeat penalty*), o **KV Cache** e o loop de geração passam a ser responsabilidade do próprio **`llama.cpp`**!

---

## 4. Posso aumentar a janela de contexto para `> 1.024` no `llama.cpp`?

Aqui vale separar **limite físico** de **limite de aprendizado**:

1. **Fisicamente, os pesos de `Q`, `K` e `V` (`q_proj`, `k_proj`, `v_proj`) NÃO têm `1.024` em lugar nenhum!** Eles são matrizes `768 → 768` e `768 → 256` aplicadas a cada token.
2. **Em tempo de execução, quem controla o tamanho é o `llama.cpp`:** quando você passa `-c 512` ou `-c 1024`, ele aloca o **KV Cache** nesse tamanho e calcula o RoPE dinamicamente.
3. **Por que NÃO devemos passar `-c 4096` se treinamos só em `1.024`?**
   Porque durante todo o treino os "ponteiros" do **RoPE** só giraram entre as posições **`0` e `1.023`**. Se o `llama.cpp` gerar ângulos inéditos na posição `2.000`, a conta até roda matematicamente — mas o modelo nunca aprendeu a interpretar essas posições e a qualidade despenca (começa a repetir lixo).

**Resumo prático:**
- Qualquer contexto **`≤ 1.024`** (ex.: `-c 512`, `-c 1024`) funciona perfeitamente no `llama.cpp`.
- Se quisermos **`2.048`** no futuro, basta fazer uma 2ª fase curta de pré-treinamento com `max_position_embeddings = 2.048` — reutilizando os **mesmos arquivos `train.bin` / `val.bin`** sem retokenizar nada!

---

## 5. Evolução real em CPU: `1` → `10` → `100` passos (`0.00 GiB` VRAM)

Rodamos o modelo real de **`100.685.568` parâmetros** 100% em CPU para enxergar o aprendizado nascendo passo a passo:

> **Por que os tokens aumentam de `128` em `128` aqui?**
> Limitamos de propósito (`--micro-batch-size 1 --grad-accum-steps 1 --seq-len 128` → `1 × 1 × 128 = 128` tokens/passo) **apenas** para o *smoke test* em CPU rodar em ~2 minutos! No **pré-treinamento real na RTX 5060 Ti**, o padrão é `8 × 8 × 1.024 =` **`65.536` tokens por passo** (**512× mais tokens em cada único step**).

### O que significam `train_loss`, `val_loss` e `Perplexidade` na tabela abaixo?

- **Como a *Cross-Entropy Loss* é calculada (`loss = -ln(p)`):**
  Para cada token do gabarito, olhamos a probabilidade `p` que o modelo atribuiu à resposta certa (depois do `softmax`) e aplicamos **`-ln(p)`**:
  - `p = 100%` (`1,0`) → `-ln(1,0) = 0,00` *(acerto perfeito)*
  - `p = 50%` (`0,5`) → `-ln(0,5) = 0,69` *(erro baixo)*
  - `p = 10%` (`0,1`) → `-ln(0,1) = 2,30` *(erro médio)*
  - `p = 1 / 16.384` *(chute cego)* → `-ln(1/16.384) = 9,70` *(nosso ponto de partida!)*
- **`train_loss`:** a média de `-ln(p)` nos textos que o modelo **está estudando** (`train.bin`).
- **`val_loss` (*held-out*):** a média de `-ln(p)` em textos **inéditos que ele NUNCA viu no treino** (`val.bin`, shard `00004`). Funciona como uma **"prova surpresa"**: se `train_loss` continua caindo mas `val_loss` começa a subir, é sinal de que o modelo está só decorando (*overfitting*) em vez de aprender português de verdade!
- **Perplexidade (`ppl = e^loss`, usando a constante de Euler `e ≈ 2,718`):**
  Como a *loss* usa logaritmo natural (`ln`), elevar `e` à `loss` simplesmente desfaz o logaritmo e traduz o erro para uma unidade intuitiva: **"em média, o modelo fica na dúvida entre `K` tokens possíveis"** (como jogar um **dado equilibrado de `K` lados**!).
  - `ppl ≈ 16.384` → chute totalmente cego entre todos os tokens.
  - `ppl ≈ 2.652` *(nosso teste de 100 passos em CPU)* → já eliminou mais de `83%` da dúvida na prova inédita!
  - `ppl ≈ 15..25` → costuma indicar boa fluência local em português para um modelo de `100M` *(mas perplexidade baixa sozinha não garante ausência de erros factuais ou coerência em textos longos — por isso sempre avaliamos também lendo amostras reais!)*.

| Experimento | Tokens vistos | Tempo (CPU) | `train_loss` | `val_loss` (*held-out*) | Perplexidade (`val`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Passo 1** (início) | `128` | — | `9,8705` | — | `~19.350` *(train)* |
| **10 passos** | `1.280` | `33s` | `9,1181` | `8,8002` | `6.635,7` |
| **100 passos** | `12.800` | `2m 07s` | **`7,6303`** | **`7,8834`** | **`2.652,8`** |

### Comparando o que ele gerou (mesmo prompt, `temperature = 0.8`, `top_k = 40`)

**Prompt:** `'A inteligência artificial no Brasil'`
- **Com `10` passos (`1.280` tokens):**
  `', a,,.,,,,. a A,, a/, a. do,, o) a a. a, mundo, Sim, a, o., a,'`
  *(Aprendeu que vírgula, ponto e artigos existem muito em português — ainda cheio de vírgulas repetidas.)*
- **Com `100` passos (`12.800` tokens):**
  `', a com\n e que sua que um no a A os uma\n osse do e do de uma o\n\n a. um uma mas o\n de a\n o do em se\n'`
  *(A `train_ppl` caiu ~**9,4×** do passo 1 para o 100 (`19.350 → 2.059`), e a `val_ppl` caiu ~**2,5×** entre 10 e 100 passos (`6.635 → 2.652`): as vírgulas repetitivas sumiram e surgiram conectivos e palavras reais em pt-BR como `com`, `sua`, `uma`, `mas`, `em`, `se` e quebras de parágrafo `\n\n`!)*

*(Lembrete de escala: `12.800` tokens ainda são apenas **`0,0006%`** dos `2.000.000.000` tokens do pré-treinamento real na RTX 5060 Ti — mas já provam que o motor inteiro está aprendendo na direção certa!)*

> **Em resumo (1 frase):** a geração transforma *logits* em texto um token por vez usando `greedy`, `temperature` e `top-k` (em `model.py` agora e no `llama.cpp` depois), respeitando a janela de `1.024` tokens em que o RoPE foi treinado — e mesmo em 100 passos na CPU a perplexidade de validação já caiu ~2,5× em relação aos 10 passos.

---

**E agora?** Antes mesmo do treino longo na GPU, já validamos o caminho completo até o destino final do projeto: **exportar o `llama-khaos-0.1-br` para Hugging Face → GGUF e rodar ao vivo no `llama.cpp`** no próximo capítulo!

[← 23 — Etapa 5 (Parte 4): `train/trainer.py` e Smoke Test](23-treino-4-trainer.md) · [Índice](index.md) · **Próximo:** [25 — Exportação Hugging Face → GGUF e Execução no `llama.cpp` →](25-exportacao-hf-e-gguf.md)
