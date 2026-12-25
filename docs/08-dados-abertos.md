# 08 — Fontes de dados 100% abertas (pt-BR)

> **Por que este capítulo existe?** Uma das regras do `llama-khaos-0.1-br` é ser **100% aberto e reprodutível**: nenhuma fonte privada, nenhum scraping sem documentação. Aqui registramos as fontes públicas avaliadas, suas licenças e seus tamanhos reais.

---

## 1. Pré-treinamento (Base)

| Dataset | Licença | Tamanho real / Observações |
| :--- | :--- | :--- |
| **`Polygl0t/gigaverbo-v2`** (`edu_high`) | Apache 2.0\* | Hospeda os `.parquet` reais (~**320B tokens** no total). O subconjunto **`edu_high`** tem **56 arquivos Parquet** (`70,96 GiB` no total, média de **~1,27 GiB** cada; o primeiro tem `1,19 GiB`). Já vem limpo, deduplicado e filtrado por qualidade educacional e baixa toxicidade. \*Cada subfonte agregada mantém sua própria licença. |
| **`wikimedia/wikipedia`** (`20231101.pt`) | CC BY-SA 4.0 | **6 arquivos Parquet (`1,47 GiB` no total)**. Ótima densidade factual em português (história, ciência, geografia, entidades brasileiras). |
| **`HuggingFaceFW/fineweb-2`** (`por_Latn`) | ODC-By v1.0 | **~246–276 GB** só em português (~9–10 TB no multilíngue completo). Excelente referência aberta, mas grande demais para baixar inteiro em um disco local sem streaming. |
| **Project Gutenberg** (`pg55752.txt`) | Domínio público | Usado apenas como laboratório didático do BPE (`data/raw/pg55752.txt`, fora do git). |

### Colunas úteis do `Polygl0t/gigaverbo-v2`
Cada `.parquet` traz: `text`, `source`, `subset`, `id` (MD5), `token_count`, `edu_score` / `edu_int_score` e `toxic_score` / `toxic_int_score`.

## 2. SFT (Instruções / Chat)

| Dataset | Licença | Tamanho real / Observações |
| :--- | :--- | :--- |
| **`Polygl0t/gigaverbo-v2-sft`** | Apache 2.0 | **~4,4–4,7 GB** (~4M linhas / ~2,1B tokens), da mesma linhagem aberta (*Tucano*). |
| **`dominguesm/Canarim-Instruct-PTBR-Dataset`** | CC-BY-NC | Opção conhecida em pt-BR para estudo/uso não comercial. |

## 3. Estratégia escolhida e reprodutibilidade

- **Versões fixadas por commit SHA + SHA-256:** em vez de depender de `resolve/main`, os scripts `scripts/download_gigaverbo.py` e `scripts/download_wikipedia.py` baixam de **revisões fixas** no Hugging Face, e todos os commits, licenças e checksums SHA-256 dos shards usados estão versionados em [`configs/datasets_manifest.json`](../configs/datasets_manifest.json).
- **Para o pré-treinamento:** usar `Polygl0t/gigaverbo-v2` (`edu_high`) como espinha dorsal + `wikimedia/wikipedia` (`pt`) para reforçar fatos e escrita formal.
- **Para o SFT:** usar `Polygl0t/gigaverbo-v2-sft`.
- **Para o tokenizador:** *testar com dados reais* se a Wikipedia ajuda ou atrapalha — é exatamente o que fazemos no próximo capítulo!

---

**E agora?** Chegou a hora de sair da teoria e **medir**: qual corpus produz o melhor tokenizador `16.384` para o `llama-khaos-0.1-br`?

[← 07 — Dados, Streaming e Shards (`memmap`)](07-dados-e-streaming.md) · [Índice](index.md) · **Próximo:** [09 — Etapa 2: Construindo e testando o tokenizador →](09-etapa-2-tokenizador.md)
