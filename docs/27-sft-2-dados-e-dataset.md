# 27 — Parte VII (SFT 2): `scripts/download_sft.py` e `sft/dataset.py` — Dados e Padding Dinâmico

> **Por que este capítulo existe?** No SFT, **qualidade vale muito mais que quantidade**: poucos milhares de conversas bem escritas em português rendem muito mais do que milhões de diálogos ruins. Aqui definimos como baixar os dados com versão fixa, filtrar por `instruct_int_score` e montar lotes com *padding dinâmico*.

Arquivos criados:
- [`scripts/download_sft.py`](../scripts/download_sft.py) — download reprodutível de `Polygl0t/gigaverbo-v2-sft` em revisão fixa (`e58832a5e1c1a14dc3bad844c29ab38cc2d782f3`)
- [`src/llama_khaos/sft/dataset.py`](../src/llama_khaos/sft/dataset.py) — carregamento, filtro de qualidade, separação treino/validação e *padding dinâmico*

---

## 1. Quais subconjuntos escolhemos (e por quê)?

O **`Polygl0t/gigaverbo-v2-sft`** tem 12 categorias (`general`, `summarization`, `rewriting`, `code`, `math`, `function_call`, etc.).
Para um modelo enxuto de **`100,7M` parâmetros**, deixamos `code` de fora por enquanto e focamos em **português natural**:

| Subconjunto | Arquivos `.parquet` | Tamanho | Conversas totais | `score >= 4` e `<= 1.024` tok | O que ensina |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`general`** | `3` | `1,49 GiB` | `1.235.976` | **`1.012.321`** | Conversa geral, explicações, P&R em pt-BR |
| **`summarization`** | `1` | `234,2 MiB` | `128.669` | **`109.890`** | Resumir textos de forma clara e objetiva |
| **`rewriting`** | `1` | `5,9 MiB` | `29.150` | **`29.150`** *(100%!)* | Reescrever e melhorar clareza em português |
| **TOTAL** | **`5`** | **`1,73 GiB`** | **`1.393.795`** | **`1.151.361`** | **`794,5M`** tokens totais (**`431,6M`** filtrados `<= 1.024`) — SHA-256 em [`datasets_manifest.json`](../configs/datasets_manifest.json) |

### O que é o `instruct_score` / `instruct_int_score`?
Os criadores do `gigaverbo-v2-sft` passaram cada diálogo por um classificador de qualidade que atribuiu uma nota de **`0` a `5`**:
- `instruct_score` = nota decimal (ex.: `4,34`).
- `instruct_int_score` = nota inteira arredondada (`4` ou `5`).

Em `load_sft_examples()`, aplicamos **dois filtros automáticos**:
1. **`instruct_int_score >= 4`:** mantém apenas diálogos de alta qualidade.
2. **`len(tokens) <= 1.025` (`max_seq_len + 1`):** mantém apenas conversas que cabem **inteiras** na nossa janela de `1.024` tokens, sem cortar nenhuma resposta no meio!

---

## 2. Padding Dinâmico (`collate_sft_batch`)

Diferente do pré-treinamento (onde juntávamos documentos contínuos sem `<|pad|>`), no SFT cada conversa tem um tamanho diferente — ex.: conversa A tem `180` tokens e conversa B tem `310` tokens.

Para colocar ambas no mesmo tensor `[batch, len]`:
- Em vez de preencher tudo até `1.024` (desperdiçando GPU!), fazemos ***padding dinâmico***: alinhamos apenas até o **maior exemplo daquele lote** (`310` tokens!).
- Na **entrada (`x`)**, os espaços extras recebem o ID de **`<|pad|>`**.
- No **gabarito (`y`)**, os espaços extras recebem **`-100`** (`IGNORE_INDEX`), então o modelo nunca é cobrado por prever `<|pad|>`.

```text
  Conversa A (curta):   [ tok_1, tok_2, tok_3, <|pad|>, <|pad|> ]   (x)
                        [  -100,  ans1, <end>,    -100,    -100 ]   (y)

  Conversa B (maior):   [ tok_1, tok_2, tok_3,   tok_4,   tok_5 ]   (x)
                        [  -100,  -100,  ans1,    ans2,   <end> ]   (y)
```

> **Em resumo (1 frase):** `download_sft.py` e `sft/dataset.py` baixam os subconjuntos em português natural do `gigaverbo-v2-sft` em revisão fixa, filtram apenas conversas nota `>= 4` que cabem em `1.024` tokens e montam lotes com *padding dinâmico* protegido por `-100`.

---

**E agora?** Com o template/máscara (Cap. 26) e os dados filtrados (Cap. 27) prontos, falta só o **motor de treino do SFT** — carregando o Modelo Base pré-treinado, refinando com taxa de aprendizado baixa e preparando a comparação **Modelo Base vs. Modelo SFT** no [Cap. 28](28-sft-3-treino-sft.md)!

[← 26 — SFT 1: `sft/format.py`](26-sft-1-template-e-mascara.md) · [Índice](index.md) · **Próximo:** [28 — SFT 3: `sft/trainer.py` e `scripts/sft.py` →](28-sft-3-treino-sft.md)
