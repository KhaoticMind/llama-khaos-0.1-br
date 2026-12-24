# Fontes de Dados 100% Abertas (pt-BR)

Catálogo de datasets abertos e reprodutíveis avaliados para o **`llama-khaos-0.1-br`**.

> Antes de baixar qualquer dataset para o pipeline final, sempre registramos o repositório exato, revisão/commit, licença e filtros aplicados.

## Pré-treinamento (Base)

| Dataset | Licença | Papel / Observações |
| :--- | :--- | :--- |
| **`HuggingFaceFW/fineweb-2`** (`por_Latn`) | ODC-By v1.0 | Texto web moderno com filtragem específica por idioma. Permite **streaming** para baixar apenas a fatia desejada. |
| **`wikimedia/wikipedia`** (`pt`) | CC BY-SA 4.0 | Artigos enciclopédicos limpos e com boa densidade factual em português. |
| **`Polygl0t/gigaverbo-v2`** | Apache 2.0\* | Hospeda os `.parquet` reais (~**320B tokens**), já limpos e particionados por qualidade (`edu_high`, `edu_medium`, `edu_low`, `nsfw`). O subconjunto **`edu_high`** tem **56 arquivos Parquet** (`70,96 GiB` no total, média de **~1,27 GiB** cada; o primeiro tem `1,19 GiB`). \*Cada subfonte agregada mantém sua própria licença. |
| **Project Gutenberg** (`pg55752.txt`) | Domínio público | Usado apenas como *smoke test* didático do BPE (`data/raw/pg55752.txt`, fora do git). |

## SFT (Instruções / Chat)

| Dataset | Licença | Papel / Observações |
| :--- | :--- | :--- |
| **`Polygl0t/gigaverbo-v2-sft`** | Apache 2.0 | Dataset aberto de instruções/SFT em português (~**4,4–4,7 GB**, ~4M linhas / ~2,1B tokens). |
| **`dominguesm/Canarim-Instruct-PTBR-Dataset`** | CC-BY-NC | Opção conhecida em pt-BR para estudo/uso não comercial. |

## Estratégia em 2 Fases

1. **Validação rápida:** `wikimedia/wikipedia` (`pt`) + amostra em streaming do `fineweb-2` (`por_Latn`) para treinar o tokenizador `16.384` e validar o loop de pré-treinamento.
2. **Escala Chinchilla (~2B tokens):** ampliar a fatia em streaming do `fineweb-2` (`por_Latn`) e, ao final, executar o SFT com `Polygl0t/gigaverbo-v2-sft`.

---

Voltar para o [Índice](index.md)
