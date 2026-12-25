"""Formatação de chat e mascaramento de loss (`-100`) para SFT em pt-BR.

Usa exatamente os tokens especiais já reservados no nosso tokenizador (Etapa 2):
    <|begin_of_text|>
    <|system|>...<|end|>
    <|user|>...<|end|>
    <|assistant|>...<|end|>
    <|end_of_text|>

Regra de ouro do SFT:
- Tokens de `<|system|>` e `<|user|>` entram na entrada (`input_ids`) para o modelo ler,
  mas recebem `IGNORE_INDEX = -100` nos `targets` -> a loss NÃO cobra erro no prompt!
- Apenas os tokens gerados pelo `<|assistant|>` (incluindo `<|end|>`) têm IDs reais nos
  `targets` -> 100% do aprendizado foca em responder bem e saber a hora de parar!
"""

from __future__ import annotations

from tokenizers import Tokenizer

IGNORE_INDEX = -100

ROLE_TO_TOKEN = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}

# Template Jinja2 equivalente para `tokenizer_config.json` / `llama.cpp` (modo chat!)
CHAT_TEMPLATE_JINJA = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|system|>\n{{ message['content'] }}<|end|>\n"
    "{% elif message['role'] == 'user' %}<|user|>\n{{ message['content'] }}<|end|>\n"
    "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}<|end|>\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def encode_chat_example(
    messages: list[dict[str, str]],
    tokenizer: Tokenizer,
    max_seq_len: int = 1_024,
) -> tuple[list[int], list[int]] | None:
    """Converte uma conversa `messages` em `(input_ids, targets)` já deslocados em 1 token.

    Retorna `None` se a conversa:
    - não tiver nenhuma resposta de `assistant` válida;
    - exceder `max_seq_len + 1` tokens (evitando cortar respostas no meio).
    """
    bos_id = tokenizer.token_to_id("<|begin_of_text|>")
    eos_id = tokenizer.token_to_id("<|end_of_text|>")
    end_id = tokenizer.token_to_id("<|end|>")
    nl_ids = tokenizer.encode("\n", add_special_tokens=False).ids

    if bos_id is None or eos_id is None or end_id is None:
        raise ValueError("Tokenizador não possui os tokens especiais de chat esperados.")

    tokens: list[int] = [bos_id]
    # `loss_mask[i] == True` indica que o modelo DEVE ser cobrado por prever `tokens[i]`.
    loss_mask: list[bool] = [False]

    has_assistant = False
    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = msg.get("content", "")
        if role not in ROLE_TO_TOKEN or not isinstance(content, str):
            continue

        role_id = tokenizer.token_to_id(ROLE_TO_TOKEN[role])
        if role_id is None:
            raise ValueError(f"Token especial '{ROLE_TO_TOKEN[role]}' ausente no tokenizador.")

        header = [role_id, *nl_ids]
        body = tokenizer.encode(content.strip(), add_special_tokens=False).ids
        footer = [end_id, *nl_ids]

        is_assistant = role == "assistant"
        if is_assistant and body:
            has_assistant = True

        # O cabeçalho `<|assistant|>\n` é dado ao modelo como gatilho (não cobrado na loss);
        # o corpo da resposta + `<|end|>` são cobrados para o modelo aprender o que dizer e parar!
        tokens.extend(header)
        loss_mask.extend([False] * len(header))

        tokens.extend(body)
        loss_mask.extend([is_assistant] * len(body))

        tokens.extend(footer)
        loss_mask.extend([is_assistant] * len(footer))

    tokens.append(eos_id)
    loss_mask.append(False)

    # Rejeita conversas sem resposta ou maiores que a janela de contexto (sem truncar resposta!)
    if not has_assistant or len(tokens) > max_seq_len + 1:
        return None

    # Deslocamento de 1 token (exatamente igual ao pré-treinamento):
    # na posição `i`, o modelo vê `tokens[0..i]` e tenta prever `tokens[i + 1]`.
    input_ids = tokens[:-1]
    targets = [
        tok if should_learn else IGNORE_INDEX
        for tok, should_learn in zip(tokens[1:], loss_mask[1:], strict=True)
    ]

    if all(t == IGNORE_INDEX for t in targets):
        return None

    return input_ids, targets


def format_prompt_for_inference(
    user_message: str,
    system_message: str = "Você é um assistente útil e direto em português do Brasil.",
) -> str:
    """Formata uma pergunta no mesmo template usado no SFT, pronta para o modelo responder."""
    return (
        f"<|begin_of_text|><|system|>\n{system_message.strip()}<|end|>\n"
        f"<|user|>\n{user_message.strip()}<|end|>\n"
        f"<|assistant|>\n"
    )
