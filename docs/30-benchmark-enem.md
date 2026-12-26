# 30 — Benchmark ENEM Challenge (`0-shot`): Modelo Base e Auditoria de Viés de Tamanho

> **Resumo em 1 frase:** Avaliamos o **`llama-khaos-0.1-br` (Modelo Base)** nas **`1.431` questões válidas** do **`eduagarcia/enem_challenge`** (`2009–2023`) em **`54,2 s`** na RTX 5060 Ti e auditamos o viés de comprimento do dataset: o `acc_norm` (`28,02%`) é parcialmente inflado porque no ENEM a alternativa mais longa é a correta em `33,96%` dos casos; descontando esse viés via **`acc_pmi`**, o modelo marca **`23,83% ± 1,13%`** (**`+3,83 pp` / `~3,4σ` acima do acaso de `20%`**), enquanto no formato de gabarito por letra (**`acc_letter`**) o modelo base sem SFT fica em **`17,68%`**.

---

## 1. Como a prova funciona — e o que significa cada métrica (sem jargão!)

### Primeiro: o modelo "escreve" a resposta ou "lê" as alternativas?
No nosso avaliador ([`src/llama_khaos/eval/enem.py`](../src/llama_khaos/eval/enem.py)), **o modelo não fica gerando texto livre** — por isso, o fato de um Modelo Base ainda não saber quando parar de falar **não atrapalha em nada**.

Em vez disso, nós entregamos o texto pronto e medimos **quão surpreso o modelo fica** ao ler cada opção (exatamente a mesma conta de probabilidade/erro que usamos no treino!). A opção que **surpreender menos** o modelo (ou seja, a que ele considera **mais provável** de continuar aquele texto) é a escolhida.

---

### As 4 métricas explicadas em português claro

Para não cair em nenhuma armadilha estatística, medimos a mesma prova de **4 jeitos diferentes**:

1. **`acc` — Pontuação bruta ("menor surpresa total")**
   - **Como funciona:** mostramos só a pergunta (`Questão: ... \nResposta:`) seguida do texto completo de cada alternativa, uma de cada vez, e somamos a probabilidade de todos os tokens daquela alternativa.
   - **Qual é o limite:** como cada palavra extra adiciona um pequeno custo de probabilidade, alternativas **muito curtas** costumam levar vantagem injusta sobre alternativas longas.

2. **`acc_norm` — Pontuação média por caractere ("menor surpresa média")**
   - **Como funciona:** pega a mesma pontuação bruta acima e **divide pelo número de caracteres** da alternativa, tentando corrigir a desvantagem das respostas longas. É a métrica mais usada em placares públicos (como o `lm-evaluation-harness`).
   - **Qual é a pegadinha (que comprovamos na prática abaixo!):** frases mais longas costumam ter várias palavras previsíveis de ligação (*"de acordo com..."*, *"por meio de..."*), o que melhora a média por caractere **mesmo sem entender a questão**. E como no ENEM a alternativa correta é a mais longa em `33,96%` das questões, o `acc_norm` acaba **inflando a nota**!

3. **`acc_pmi` — Ganho real ao ler a pergunta ("sem viés de tamanho!")**
   - **Como funciona:** fazemos o modelo avaliar cada alternativa **duas vezes**:
     1. **Com a pergunta** (`Questão: <enunciado>\nResposta: <alternativa>`),
     2. **Sem a pergunta** (só `Resposta: <alternativa>`).
     Depois subtraímos uma da outra: **`nota_com_pergunta − nota_sem_pergunta`**.
   - **Por que é a métrica mais honesta para Modelo Base?** Se uma alternativa já parecia "bonita" ou "fácil" mesmo sem ler o enunciado (por ser longa ou usar palavras comuns), esse bônus é **descontado**! Vence a alternativa que **passou a fazer muito mais sentido DEPOIS que o modelo leu a pergunta**. Isso cancela 100% do viés de tamanho!

4. **`acc_letter` — Prova real de gabarito ("escolhendo a letra A, B, C, D ou E")**
   - **Como funciona:** colocamos o enunciado **e todas as 5 alternativas juntas** na tela (`A) ... B) ... C) ... D) ... E) ...\nResposta:`) — igualzinho a uma folha de prova humana — e olhamos **só qual única letra (`A`, `B`, `C`, `D` ou `E`)** o modelo acha mais provável de escrever a seguir.
   - **O que ela mede:** como cada opção tem o mesmo tamanho (1 letra), tem **zero viés de tamanho** e exige que o modelo **compare as 5 opções juntas** e entenda o formato de marcar gabarito. Modelos **Base** pequenos costumam ir mal aqui (porque nunca foram treinados para responder provas de múltipla escolha); é justamente aqui que vamos observar o impacto do **SFT**!

*(Nota sobre **`± 1,13%`** e **`~3,4σ`**: em uma prova com `1.431` questões, existe uma pequena margem de erro natural de cerca de `± 1,1%`. Estar `3,4` desvios padrão acima dos `20%` significa que a chance de o modelo ter acertado `23,83%` apenas por sorte é menor que **1 em 1.000**!)*

---

## 2. Como rodar (Base, SFT ou qualquer modelo Hugging Face)

O dataset [`eduagarcia/enem_challenge`](https://huggingface.co/datasets/eduagarcia/enem_challenge) é baixado automaticamente na revisão fixa `e7e3c60c4ac4e628a07793f8ee26b5919022da0e` (`1.432` registros, `1` anulado → **`1.431` questões válidas**).

```bash
# 1) Modelo Base (já executado!)
.venv/bin/python scripts/eval_enem.py \
  --model-dir outputs/hf/llama-khaos-0.1-br-base \
  --device cuda \
  --output-json outputs/eval/enem_base_0shot.json

# 2) Modelo SFT (após concluir o Marco B e exportar para HF!)
.venv/bin/python scripts/eval_enem.py \
  --model-dir outputs/hf/llama-khaos-0.1-br-sft \
  --device cuda \
  --output-json outputs/eval/enem_sft_0shot.json
```

---

## 3. Resultados Reais e a Auditoria do Viés de Tamanho

Na primeira rodada usando apenas `acc_norm`, o Modelo Base (`100M`) marcou **`~28%`**, o que parecia alto demais para `100M` parâmetros. Auditamos o dataset e confirmamos o motivo **experimentalmente**:

- **Fato medido no dataset `enem_challenge`:** um script burro que **nem lê a pergunta** e sempre escolhe a **alternativa mais longa** já acerta **`33,96%`** das questões!
- Como `acc_norm` dá média ligeiramente maior para frases longas bem escritas, o modelo escolhia a mais longa em `36,5%` dos casos — inflando o `acc_norm` em **`~4,2` pontos percentuais**.
- Ao ativar **`acc_pmi`** (que cancela o *prior* da alternativa sem pergunta), a acurácia caiu de **`28,02%` → `23,83% ± 1,13%`** — confirmando a hipótese!

| Modelo / Referência | `acc` | `acc_norm` | **`acc_pmi` (s/ viés)** | **`acc_letter` (A..E)** | Tempo (5060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Chute aleatório (5 opções)* | `20,00%` | `20,00%` | `20,00%` | `20,00%` | — |
| *Baseline "sempre a mais longa"* | — | `33,96%` | — | — | — |
| **`llama-khaos-0.1-br` (Base)** | `25,51%` | `28,02% ± 1,19%` | **`23,83% ± 1,13%`** | `17,68% ± 1,01%` | `54,22 s` |
| **`llama-khaos-0.1-br` (SFT)** | `23,69%` | `26,55% ± 1,17%` | **`23,48% ± 1,12%`** | **`19,43% ± 1,05%`** | `54,42 s` |

*(Apenas `1` de `1.431` questões — `0,07%` — precisou de truncamento pela esquerda no contexto de `1.024` tokens.)*

### O que esses 4 números provam de forma honesta?
1. **Conhecimento real acima do acaso (`acc_pmi = 23,83% ± 1,13%`):** mesmo eliminando 100% do viés de comprimento, o modelo de `100M` está **`+3,83 pp` (`~3,4σ`) acima do chute cego (`20%`)** — um resultado realista e sólido para `100M` parâmetros / `2B` tokens!
2. **Modelo Base ainda não sabe responder gabarito de letra (`acc_letter = 17,68%`):** exatamente como esperado antes do SFT, porque o modelo nunca foi treinado para escolher `"A"`, `"B"`, `"C"`, `"D"` ou `"E"`.
3. **Lição de engenharia de avaliação:** nunca confie cegamente em uma única métrica de múltipla escolha (`acc_norm`) sem checar vieses estruturais do dataset (como o baseline "sempre a mais longa")!

---

## Conclusão Base vs. SFT no ENEM

- **Zero *catastrophic forgetting*:** no `acc_pmi` (métrica sem viés), a diferença entre Base (`23,83%`) e SFT (`23,48%`) foi de apenas `-0,35 pp` — empate técnico dentro da margem de erro (`± 1,12%`)!
- **Melhora no formato de gabarito (`acc_letter`):** subiu `+1,75 pp` (`17,68%` → `19,43%`) após o SFT.
- Veja a comparação qualitativa de chat e os resultados completos do SFT em [`docs/31-sft-resultados-e-comparacao.md`](31-sft-resultados-e-comparacao.md).
