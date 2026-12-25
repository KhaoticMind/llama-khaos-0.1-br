# 25 — Exportação Hugging Face → GGUF e Execução no `llama.cpp`

> **Por que este capítulo existe?** Desde o dia 1 o nosso objetivo era construir um modelo **100% compatível com o padrão Llama** para rodar localmente em **GGUF no `llama.cpp`**. Validar esse caminho *antes* do pré-treinamento longo na GPU garante que não existe nenhuma surpresa de formato escondida no final do projeto!

Arquivos criados:
- [`src/llama_khaos/export/to_hf.py`](../src/llama_khaos/export/to_hf.py) — converte nosso checkpoint `.pt` para o formato padrão Hugging Face (`safetensors` + `config.json` + `tokenizer.json`)
- [`scripts/export_hf.py`](../scripts/export_hf.py) — CLI para gerar apenas a pasta Hugging Face
- [`scripts/export_gguf.py`](../scripts/export_gguf.py) — CLI completa: `.pt` → Hugging Face → `.gguf` usando o conversor oficial do `llama.cpp`

---

## 1. O caminho completo em 2 passos

```text
  checkpoint PyTorch (.pt)
         │
         ▼  [1/2] export_checkpoint_to_hf()  (strict=True!)
  Diretório Hugging Face
    • config.json
    • model.safetensors   (192,06 MiB em fp16)
    • tokenizer.json + tokenizer_config.json
         │
         ▼  [2/2] convert_hf_dir_to_gguf()   (llama.cpp oficial)
  Arquivo único GGUF
    • llama-khaos-0.1-br-smoke100-f16.gguf   (192,65 MiB)
         │
         ▼
  llama.cpp (`llama-completion` / `llama-cli`)
```

---

## 2. O detalhe importante do nosso tokenizador BPE próprio no `llama.cpp`

Ao testar a conversão real com `/home/mancha/llama.cpp/convert_hf_to_gguf.py`, descobrimos um detalhe técnico super valioso (e que teria virado dor de cabeça se tivéssemos deixado para o último dia!):

1. **Dependência `sentencepiece`:** o conversor de Llama do `llama.cpp` tenta procurar um `tokenizer.model` (SentencePiece) primeiro antes de cair para o modo **Byte-Level BPE** (estilo Llama 3 / GPT-2). Para isso funcionar sem erro de importação, adicionamos `sentencepiece` às dependências `data` do `pyproject.toml`.
2. **Hash do pré-tokenizador BPE (`tokenizer.ggml.pre`):** o `llama.cpp` reconhece o pré-tokenizador de modelos famosos do Hugging Face por uma tabela fixa de hashes SHA-256. Como treinamos um **tokenizador BPE próprio em pt-BR** (usando `ByteLevel` padrão GPT-2), o nosso hash não está nessa lista!
3. **Solução limpa (sem editar o `llama.cpp`):** em [`scripts/export_gguf.py`](../scripts/export_gguf.py), criamos uma subclasse mínima (`KhaosLlamaModel(LlamaModel)`) que informa `"gpt-2"` como fallback limpo quando o hash não é conhecido — mantendo o seu clone local do `llama.cpp` 100% intocado!

---

## 3. Validação real de ponta a ponta (modelo de 100 passos em CPU!)

Convertemos o checkpoint `checkpoints/smoke_cpu_100/latest.pt` e rodamos **ao vivo** no `llama.cpp` (em CPU com `-ngl 0`, sem tocar na GPU):

```bash
# 1. Converter .pt -> HF -> GGUF (F16)
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/export_gguf.py \
  --checkpoint checkpoints/smoke_cpu_100/latest.pt \
  --hf-dir outputs/hf/smoke_cpu_100 \
  --outfile outputs/gguf/llama-khaos-0.1-br-smoke100-f16.gguf \
  --outtype f16

# 2. Rodar direto no llama.cpp (CPU)
CUDA_VISIBLE_DEVICES="" /home/mancha/llama.cpp/build-cuda/bin/llama-completion \
  -m outputs/gguf/llama-khaos-0.1-br-smoke100-f16.gguf \
  -ngl 0 -c 1024 -n 40 --temp 0.8 --top-k 40 --seed 42 \
  -p "A inteligência artificial no Brasil"
```

### Resultado real medido no `llama-completion`

| Métrica | Valor real |
| :--- | :---: |
| **Tamanho do `.gguf` (`F16`)** | **`192,65 MiB`** |
| **Tempo de carregamento** | **`70,67 ms`** |
| **Prompt eval (`5` tokens)** | **`220,75 tokens/s`** |
| **Geração (CPU, `-ngl 0`)** | **`104,37 tokens/s`** |
| **Janela de contexto (`n_ctx`)** | `1.024` |

Saída gerada (com apenas 100 passos de treino — o objetivo aqui era validar **arquitetura + pesos + tokenizador pt-BR + GGUF + `llama.cpp`** de ponta a ponta!):
```text
A inteligência artificial no Brasil da
 se um que
 que a
 de
 uma mas
 mais um um ...
```

*(Na rodada final, depois do pré-treinamento completo + SFT, também poderemos gerar versões quantizadas como `Q8_0` ou `Q4_K_M` usando `llama-quantize`, reduzindo o modelo para ~60–110 MiB!)*

> **Em resumo (1 frase):** o pipeline `export_hf.py` + `export_gguf.py` converte qualquer checkpoint `.pt` do `llama-khaos-0.1-br` em um arquivo `.gguf` nativo de `192,65 MiB` (resolvendo automaticamente o pré-tokenizador BPE próprio em pt-BR) que já carrega em `70 ms` e roda a `104 tokens/s` só na CPU dentro do `llama.cpp`.

---

**E agora?** O pipeline inteiro de **pré-treinamento → avaliação → GGUF → `llama.cpp`** está 100% provado! Falta apenas construir a camada de **SFT (chat/instruções em pt-BR)** com o `Polygl0t/gigaverbo-v2-sft` e, quando a RTX 5060 Ti liberar, rodar o treino real em escala!

[← 24 — Etapa 6: Geração de Texto, Decodificação e Limite de Contexto](24-etapa-6-geracao.md) · [Índice](index.md) · **Próximo:** [26 — SFT 1: `sft/format.py` (Template e Máscara `-100`) →](26-sft-1-template-e-mascara.md)
