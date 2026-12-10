"""Constrained generation for JSON number values."""

from typing import Any

from .tree import get_top_tokens


def update_number_state(
    token_text: str,
    number_state: str,
) -> tuple[bool, str, str]:
    """Validate decoded token text against the JSON number FSM.

    Args:
        token_text: Decoded token text.
        number_state: Current number FSM state.

    Returns:
        A tuple ``(is_valid, new_state, left_text)``.
    """
    left_text = ""
    complete_states = {"ZERO", "INTEGER", "DECIMAL", "EXPONENT_DIGITS"}

    # A structural delimiter marks end-of-number. We do not consume it.
    if number_state in complete_states:
        stripped = token_text.strip()
        if stripped and stripped[0] in ",}":
            tail = stripped[1:]
            # Allow only structural JSON delimiter tails (no value content).
            if tail == "" or all(ch in " \t\r\n,}]" for ch in tail):
                return True, "END", ""

    for char in token_text:
        if number_state == "START":
            if char == "-":
                number_state = "SIGN"
            elif char == "0":
                number_state = "ZERO"
            elif char in "123456789":
                number_state = "INTEGER"
            else:
                return False, number_state, ""

        elif number_state == "SIGN":
            if char == "0":
                number_state = "ZERO"
            elif char in "123456789":
                number_state = "INTEGER"
            else:
                return False, number_state, ""

        elif number_state == "ZERO":
            if char == ".":
                number_state = "DECIMAL_POINT"
            elif char in "eE":
                number_state = "EXPONENT"
            else:
                return False, number_state, ""

        elif number_state == "INTEGER":
            if char in "0123456789":
                continue
            if char == ".":
                number_state = "DECIMAL_POINT"
            elif char in "eE":
                number_state = "EXPONENT"
            else:
                return False, number_state, ""

        elif number_state == "DECIMAL_POINT":
            if char in "0123456789":
                number_state = "DECIMAL"
            else:
                return False, number_state, ""

        elif number_state == "DECIMAL":
            if char in "0123456789":
                continue
            if char in "eE":
                number_state = "EXPONENT"
            else:
                return False, number_state, ""

        elif number_state == "EXPONENT":
            if char in "+-":
                number_state = "EXPONENT_SIGN"
            elif char in "0123456789":
                number_state = "EXPONENT_DIGITS"
            else:
                return False, number_state, ""

        elif number_state == "EXPONENT_SIGN":
            if char in "0123456789":
                number_state = "EXPONENT_DIGITS"
            else:
                return False, number_state, ""

        elif number_state == "EXPONENT_DIGITS":
            if char in "0123456789":
                continue
            return False, number_state, ""

    return True, number_state, left_text


def get_valid_number_token(
    model: Any,
    logits: list[float],
    number_state: str,
) -> tuple[int, str, str] | None:
    """Return the highest-logit token that keeps the number FSM valid.

    Args:
        model: Language model used to decode token IDs.
        logits: Model logits for the full vocabulary.
        number_state: Current number FSM state.

    Returns:
        The selected token candidate, or ``None`` when none are valid.
    """
    k = 100
    vocab_size = len(logits)

    while True:
        top_tokens = get_top_tokens(logits, k)
        for token_id in top_tokens:
            token_text = model.decode([token_id])
            is_valid, new_state, left_text = update_number_state(
                token_text,
                number_state,
            )
            if is_valid:
                return token_id, new_state, left_text

        if k == vocab_size:
            return None
        k = min(k * 2, vocab_size)


def generate_number(
    model: Any,
    input_ids: list[int],
    prompt_text: str,
) -> tuple[str | None, list[int]]:
    """Generate a constrained JSON number literal.

    Args:
        model: Language model used for logits/decoding.
        input_ids: Current input token IDs.
        prompt_text: Original prompt text for error reporting.

    Returns:
        The generated number literal and updated input IDs.
    """
    number_state = "START"
    number_tokens: list[int] = []
    number_steps = 0
    max_number_steps = 64

    while number_state != "END" and number_steps < max_number_steps:
        logits = model.get_logits_from_input_ids(input_ids)
        selected = get_valid_number_token(model, logits, number_state)
        if selected is None:
            break

        token_id, number_state, _left_text = selected
        number_steps += 1
        if number_state == "END":
            # Delimiter token is only a stop signal.
            break

        number_tokens.append(token_id)
        input_ids.append(token_id)

    if number_state != "END":
        print("Error: Number generation did not finish")
        print(
            "Generated number:",
            repr(model.decode(number_tokens)),
        )
        print(f"Prompt: {prompt_text}")
        return None, input_ids

    return model.decode(number_tokens), input_ids
