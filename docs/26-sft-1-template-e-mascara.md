# 26 — Parte VII (SFT 1): `sft/format.py` — Template de Chat e a Máscara `-100`

> **Por que este capítulo existe?** Um modelo base pré-treinado sabe *continuar* textos em português, mas ainda não sabe *conversar* (se você perguntar *"Qual a capital do Brasil?"*, ele pode continuar com outra pergunta!). O **SFT (*Supervised Fine-Tuning*)** ensina o modelo a agir como assistente — e tudo começa pelo **template de chat** e pelo **mascaramento da *loss* com `-100`**!

Arquivo criado: [`src/llama_khaos/sft/format.py`](../src/llama_khaos/sft/format.py)
Testes unitários: [`tests/test_sft.py`](../tests/test_sft.py)

---

## 1. O Template de Chat (reaproveitando os tokens da Etapa 2)

Lá na Etapa 2, antes mesmo de treinar o BPE, nós já reservamos 7 tokens especiais fixos no vocabulário de `16.384` tokens. Agora eles entram em ação para dar estrutura clara a qualquer conversa:

```text
<|begin_of_text|><|system|>
Você é um assistente útil e direto em português do Brasil.<|end|>
<|user|>
Qual é a capital do Brasil?<|end|>
<|assistant|>
A capital do Brasil é Brasília.<|end|>
<|end_of_text|>
```

Também salvamos esse mesmo template em formato **Jinja2 (`CHAT_TEMPLATE_JINJA`)** dentro de [`src/llama_khaos/export/to_hf.py`](../src/llama_khaos/export/to_hf.py) — assim, quando exportarmos o modelo SFT para GGUF, o **`llama.cpp`** reconhece automaticamente o formato de chat!

---

## 2. O que é o `-100` (Mascaramento da *Loss*)?

No **pré-treinamento**, o modelo pagava erro em **todos** os tokens da janela.
No **SFT**, isso seria um desperdício: não queremos que o modelo gaste capacidade tentando adivinhar o que o *usuário* vai perguntar — queremos que ele aprenda **100% a dar boas respostas como `<|assistant|>`** e saber a hora certa de parar (`<|end|>`).

Na função `F.cross_entropy(..., ignore_index=-100)` do PyTorch (já configurada no nosso [`model.py`](../src/llama_khaos/model/model.py)), **`-100` é um código padrão que significa "pule esta posição — não cobre erro aqui!"**. Como todo ID real do vocabulário está entre `0` e `16.383`, `-100` nunca colide com nenhum token.

Veja exatamente o que `encode_chat_example()` produz:

```text
  Entrada (x):   <|user|>  Qual   a   capital  do  Brasil?  <|end|>  <|assistant|>  Brasília  .      <|end|>
  Gabarito (y):    -100    -100  -100  -100   -100  -100     -100     Brasília        .       <|end|>  -100
                   ▲────────────── ignorado na loss! ──────────────▲  ▲──── SÓ COBRA ERRO AQUI! ────▲
```

- **A Atenção continua lendo tudo** (`<|system|>` + `<|user|>`) — senão o modelo não saberia o que foi perguntado!
- **A *loss* só cobra erro** a partir do primeiro token da resposta do `<|assistant|>` até o `<|end|>` final (funcionando inclusive em conversas com vários turnos de ida e volta!).
- Se uma conversa for maior que `max_seq_len + 1` (`1.025` tokens), `encode_chat_example()` **descarta a conversa inteira** em vez de cortar a resposta no meio (o que ensinaria o modelo a parar de falar no meio de uma frase!).

> **Em resumo (1 frase):** o `sft/format.py` transforma conversas `system/user/assistant` no template de chat do `llama-khaos-0.1-br` e marca todo o prompt com `-100` nos `targets`, garantindo que o modelo leia a pergunta inteira mas só ajuste os pesos nas respostas do assistente.

---

**E agora?** Com o formato de chat e a máscara `-100` prontos, vamos montar a segunda peça do SFT: o downloader com commit SHA fixado do `Polygl0t/gigaverbo-v2-sft` (`general`, `summarization`, `rewriting` — sem `code`) e o dataset com filtro `instruct_int_score >= 4` em [`27 — SFT 2: sft/dataset.py`](27-sft-2-dados-e-dataset.md)!

[← 25 — Exportação Hugging Face → GGUF e Execução no `llama.cpp`](25-exportacao-hf-e-gguf.md) · [Índice](index.md) · **Próximo:** [27 — SFT 2: Dados e `sft/dataset.py` →](27-sft-2-dados-e-dataset.md)
