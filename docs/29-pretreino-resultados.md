# 29 — Marco A: Resultados do Pré-treinamento Completo (`2B` Tokens)

> **Resumo em 1 frase:** O pré-treinamento completo do **`llama-khaos-0.1-br`** (`100.685.568` parâmetros, `~2,0B` tokens em pt-BR) terminou em **`12h 41m 18s`** na RTX 5060 Ti (`bf16` + `--compile`, `5,44 GiB` VRAM), atingindo **`val_loss = 2,8681` (`val_ppl = 17,6` | `~0,976 bits/byte`)** e rodando no `llama.cpp` em `Q8_0` (`102,08 MiB`) a **`1.387 tok/s`** em CUDA.

---

## 1. Configuração Executada

Comando reproduzível rodado 100% localmente na RTX 5060 Ti (16 GB):

```bash
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u scripts/pretrain.py \
  --device cuda --compile \
  --output-dir checkpoints/pretrain 2>&1 | tee checkpoints/pretrain/train.log
```

| Parâmetro / Recurso | Valor real medido |
| :--- | :---: |
| **Parâmetros exatos** | `100.685.568` |
| **Passos / Tokens vistos** | `30.500` steps / **`1.998.848.000` tokens (`~2,0B`)** |
| **Lote efetivo** | `65.536` tokens/step (`micro=8 × accum=8 × seq=1024`) |
| **Precisão / Compilação** | `bf16` + `torch.compile` (Triton/Inductor) |
| **Throughput típico** | `41k – 49k tok/s` *(média efetiva ~`43,7k tok/s` incluindo validações)* |
| **Pico de VRAM** | **`5,44 GiB`** *(estável do passo 10 ao 30.500)* |
| **Duração total** | **`12h 41m 18s`** (`exit code 0`, zero NaNs/spikes) |

---

## 2. Curva de Evolução na Validação Inédita (*Held-out*)

Todas as `122` avaliações de validação foram medidas sempre na **mesma amostra fixa** do `val.bin` (shard `00004` do `gigaverbo-v2 edu_high`, nunca visto no treino). O cálculo de *bits-per-byte* (`BPB`) usa a compressão real do nosso tokenizador (`4,240 bytes/token`): `BPB = val_loss / (ln(2) × 4,240)`.

| Passo | Tokens vistos | `val_loss` | `val_ppl` (`e^loss`) | `BPB` (*bits/byte*) |
| :---: | :---: | :---: | :---: | :---: |
| `250` | `0,016B` | `5,3998` | `221,4` | `1,837` |
| `1.000` | `0,066B` | `3,9218` | `50,5` | `1,334` |
| `2.000` | `0,131B` | `3,5598` | `35,2` | `1,211` |
| `4.000` | `0,262B` | `3,3385` | `28,2` | `1,136` |
| `7.500` | `0,492B` | `3,1803` | `24,1` | `1,082` |
| `12.000` | `0,786B` | `3,0806` | `21,8` | `1,048` |
| `15.500` | `1,016B` | `3,0154` | `20,4` | `1,026` |
| `20.000` | `1,311B` | `2,9529` | `19,2` | `1,005` |
| `25.000` | `1,638B` | `2,8997` | `18,2` | `0,987` |
| **`30.500`** | **`1,999B`** | **`2,8681`** | **`17,6`** | **`0,976`** |

- **`train_loss` final (passo `30.500`):** `2,6968` (`train_ppl = 14,8`, com lotes chegando a `ppl 12,4`).
- **Ausência de *overfitting*:** `val_loss` caiu monotonicamente até o último passo (`30.500`), quebrando a marca de **`1,00 bit/byte`** em textos inéditos em pt-BR!

---

## 3. Amostras Reais do Modelo Base Final (`best.pt`, passo `30.500`)

### Amostra em *greedy* puro (`temp = 0`) no final do treino
> *"A inteligência artificial no Brasil é o principal meio de aprendizado do mundo.*
> *Pesquisadores de universidades brasileiras têm pesquisado a questão para entender o assunto e identificar como o desenvolvimento de tecnologias é impactado pela inteligência artificial no país."*

### Rodada padronizada de 5 frases (`temp = 0,7`, `top_k = 40`, `repeat_penalty = 1,15`, `seed = 42`)

1. **`O Brasil é o maior país da América do Sul e`**
   > O Brasil é o maior país da América do Sul e abriga a maioria dos países com o maior Índice de Desenvolvimento Humano (IDH). O país tem uma população estimada em 28.000 habitantes, com um PIB per capita de R$ 130.314,18. Em 2008, o IDH do Brasil era de 0,76

2. **`A fotossíntese é o processo pelo qual as plantas`**
   > A fotossíntese é o processo pelo qual as plantas realizam a conversão de energia em biomassa. As plantas conseguem produzir substâncias que são utilizadas para produzir energia, como a glicose e a frutose. A fotossíntopatita é uma planta que pode ser usada como fertilizante. Para isso ela utiliza o CO2 (CO2) para gerar energia para

3. **`Em 1822, Dom Pedro I proclamou`**
   > Em 1822, Dom Pedro I proclamou a República no Brasil, mas a guerra em 1823 foi uma das maiores vitórias militares da história do país. Em 1825, o Imperador D. Pedro II, que havia sido cônsul de Portugal na Hungria, invadiu o território brasileiro e derrotou as forças imper

4. **`Para fazer um bom café coado em casa, o primeiro passo é`**
   > Para fazer um bom café coado em casa, o primeiro passo é procurar pela loja do seu bairro. A loja não tem preço e pode ser comprada de qualquer lugar da cidade ou até mesmo do exterior, mas se você quiser comprar uma loja de produtos, por exemplo, poderá encontrar lojas de alimentos e bebidas com preços mais acessíveis no comércio tradicional e em sua residência

5. **`A programação de computadores consiste em`**
   > A programação de computadores consiste em uma grande variedade de funções, como por exemplo a de banco de dados e o comando de entrada e saída, que podem ser implementados de várias maneiras. Por exemplo: o computador é um dispositivo de armazenamento de dados (BD), enquanto o sistema de arquivos e diretórios de um sistema operacional

### Análise honesta dos resultados do Modelo Base
- **O que está muito bom:** português fluente, pontuação limpa, vocabulário técnico real (*conversão de energia em biomassa*, *glicose e frutose*, *CO2*, *IDH 0,76*, *banco de dados*, *entrada e saída*, *sistema de arquivos e diretórios*).
- **Limitações esperadas de `100M` parâmetros (base):** erros factuais e mistura de entidades (*"população de 28.000"*, *"proclamou a República"*, *"cônsul na Hungria"*). Além disso, como ainda é um **modelo base** (sem SFT), ele apenas **continua textos** no estilo da Wikipédia/web em vez de responder perguntas como assistente.

---

## 4. Exportação GGUF (`f16` e `Q8_0`) e Benchmark no `llama.cpp`

Geramos os dois arquivos GGUF do Modelo Base final:

| Arquivo | Quantização | Tamanho | Tempo de quantização |
| :--- | :---: | :---: | :---: |
| `outputs/gguf/llama-khaos-0.1-br-base-f16.gguf` | `F16` (`16,00 BPW`) | `192,65 MiB` | — |
| `outputs/gguf/llama-khaos-0.1-br-base-q8_0.gguf` | `Q8_0` (`8,51 BPW`) | **`102,08 MiB`** | `288 ms` |

### Execução validada ao vivo no `llama.cpp` (CUDA, RTX 5060 Ti)

> **Dica importante (`-no-cnv`):** como o GGUF já carrega o `chat_template` Jinja2 preparado para o SFT, use **`-no-cnv`** ao rodar o **Modelo Base** para desativar o modo conversa e avaliar continuação pura de texto!

```bash
/home/mancha/llama.cpp/build-cuda/bin/llama-completion \
  -no-cnv \
  -m /home/mancha/llama-khaos-0.1-br/outputs/gguf/llama-khaos-0.1-br-base-q8_0.gguf \
  -ngl 99 -c 1024 -n 80 \
  --temp 0.7 --top-k 40 --repeat-penalty 1.15 --seed 42 \
  -p "A fotossíntese é o processo pelo qual as plantas"
```

- **Tempo de carga:** `80,38 ms`
- **Prompt eval:** `693,14 tok/s`
- **Geração (`eval`):** **`1.387,43 tokens/segundo`** (`0,72 ms/token`!)
- **Saída real:**
  > *"A fotossíntese é o processo pelo qual as plantas e os animais obtêm energia de luz solar, absorvem luz do Sol e transformam a matéria orgânica em produtos úteis para o crescimento do vegetal. Os vegetais possuem um sistema radicular que funciona como um filtro para a luz solar..."*

---

## Próximo Passo — Marco B (SFT em pt-BR)

Com o Modelo Base validado e exportado, seguimos para o **SFT** sobre `checkpoints/pretrain/best.pt` para ensinar o modelo a conversar, seguir instruções e parar no `<|end|>`!
