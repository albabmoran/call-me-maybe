"""Constrained generation for JSON string values."""

from typing import Any

from .tree import get_top_tokens


def update_string_state(
    token_text: str,
    string_state: str,
    hex_count: int,
    expected_tail: str = "",
) -> tuple[bool, str, int, str]:
    """Validate decoded token text against JSON string FSM state.

    Accepts closing quotes and also tokens that include a valid structural tail
    after the closing quote. The tail is not consumed as string content.

    Args:
        token_text: Decoded token text.
        string_state: Current string FSM state.
        hex_count: Number of hex digits consumed in a unicode escape.
        expected_tail: Canonical JSON tail expected after the string.

    Returns:
        A tuple ``(is_valid, new_state, new_hex_count, left_text)``.
    """
    for i, char in enumerate(token_text):
        if string_state == "START":
            if char == '"':
                string_state = "IN_STRING"
            else:
                return False, string_state, hex_count, ""

        elif string_state == "IN_STRING":
            if char == '"':
                tail = token_text[i + 1:]
                pure_close = tail == ""
                prefix_tail = expected_tail.startswith(tail)
                prefix_expected = tail.startswith(expected_tail)
                tail_after_expected = tail[len(expected_tail):].strip() == ""
                prefix_tail_trimmed = expected_tail.startswith(tail.rstrip())
                tail_after_trim = tail[len(tail.rstrip()):].strip() == ""
                if (
                    pure_close
                    or prefix_tail
                    or (prefix_expected and tail_after_expected)
                    or (prefix_tail_trimmed and tail_after_trim)
                ):
                    string_state = "END"
                    return True, string_state, hex_count, ""
                return False, string_state, hex_count, ""

            if char == "\\":
                string_state = "ESCAPE"
            elif ord(char) < 0x20:
                return False, string_state, hex_count, ""

        elif string_state == "ESCAPE":
            if char not in '"\\/bfnrtu':
                return False, string_state, hex_count, ""
            if char == "u":
                string_state = "UNICODE"
                hex_count = 0
            else:
                string_state = "IN_STRING"

        elif string_state == "UNICODE":
            if char not in "0123456789abcdefABCDEF":
                return False, string_state, hex_count, ""
            hex_count += 1
            if hex_count == 4:
                string_state = "IN_STRING"
                hex_count = 0

    return True, string_state, hex_count, ""


def get_valid_string_tokens(
    model: Any,
    logits: list[float],
    string_state: str,
    hex_count: int,
    expected_tail: str = "",
) -> list[tuple[int, str, int, str]]:
    """Return FSM-valid string tokens among top logits candidates.

    Args:
        model: Language model used to decode token IDs.
        logits: Model logits for the full vocabulary.
        string_state: Current string FSM state.
        hex_count: Number of hex digits consumed in a unicode escape.
        expected_tail: Canonical JSON tail expected after the string.

    Returns:
        Valid token candidates as ``(token_id, state, hex_count, left_text)``.
    """
    k = 100
    vocab_size = len(logits)

    while k <= vocab_size:
        top_tokens = get_top_tokens(logits, k)
        valid_tokens: list[tuple[int, str, int, str]] = []

        for token_id in top_tokens:
            token_text = model.decode([token_id])
            is_valid, new_state, new_hex_count, left_text = (
                update_string_state(
                    token_text,
                    string_state,
                    hex_count,
                    expected_tail,
                )
            )
            if is_valid:
                valid_tokens.append(
                    (token_id, new_state, new_hex_count, left_text)
                )

        if valid_tokens:
            return valid_tokens

        if k == vocab_size:
            break
        k = min(k * 2, vocab_size)

    return []


def select_string_token(
    valid_tokens: list[tuple[int, str, int, str]],
    logits: list[float],
) -> tuple[int, str, int, str] | None:
    """Pick the highest-logit valid string token candidate.

    Args:
        valid_tokens: FSM-valid string token candidates.
        logits: Model logits for the full vocabulary.

    Returns:
        The selected token candidate, or ``None`` when none are valid.
    """
    if not valid_tokens:
        return None
    return max(valid_tokens, key=lambda token: logits[token[0]])


def has_degenerate_repetition(text: str) -> bool:
    """Detect clear runaway repetition loops.

    This is a safety net to avoid hangs. It is not a semantic correction.

    Args:
        text: Candidate string content.

    Returns:
        ``True`` when the text shows a clear degenerate repetition loop.
    """
    n = len(text)
    if n < 24:
        return False
    # 4+ repeats of a meaningful chunk (clear loop)
    max_size = min(80, n // 4)
    for size in range(3, max_size + 1):
        chunk = text[-size:]
        if chunk.strip() and text.endswith(chunk * 4):
            return True
    # 3+ repeats of a longer chunk in a long string
    if n >= 36:
        max_size3 = min(80, n // 3)
        for size in range(8, max_size3 + 1):
            chunk = text[-size:]
            if chunk.strip() and text.endswith(chunk * 3):
                return True
    return False


def extract_json_string_literal(decoded: str) -> str:
    """Extract a JSON string literal from decoded text.

    Args:
        decoded: Decoded string token text.

    Returns:
        A JSON string literal containing only the string value.
    """
    literal = decoded
    if not literal.startswith('"'):
        literal = '"' + literal
    # Keep only the JSON string literal when a structural tail is present.
    if '"' in literal[1:]:
        end_q = 1
        escaped = False
        while end_q < len(literal):
            ch = literal[end_q]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                end_q += 1
                break
            end_q += 1
        literal = literal[:end_q]
    if not literal.endswith('"'):
        literal = literal + '"'
    return literal


def generate_string(
    model: Any,
    input_ids: list[int],
    prompt_text: str,
    expected_tail: str,
) -> tuple[str | None, list[int]]:
    """Generate a constrained JSON string literal.

    Args:
        model: Language model used for logits/encoding/decoding.
        input_ids: Current input token IDs.
        prompt_text: Original prompt text for error reporting.
        expected_tail: Canonical JSON tail expected after the string.

    Returns:
        The generated JSON string literal and updated input IDs.
    """
    string_state = "IN_STRING"
    hex_count = 0
    max_tokens = 96
    generated_tokens = 0
    value_tokens: list[int] = model.encode('"')[0].tolist()

    while string_state != "END" and generated_tokens < max_tokens:
        logits = model.get_logits_from_input_ids(input_ids)
        valid = get_valid_string_tokens(
            model,
            logits,
            string_state,
            hex_count,
            expected_tail,
        )
        selected = select_string_token(valid, logits)
        if selected is None:
            print(
                "Error: No valid string token for prompt: "
                f"{prompt_text}"
            )
            return None, input_ids

        token_id, next_state, next_hex_count, _left_text = selected

        # Safety net only: prevent clear runaway loops (avoid hang).
        if string_state == "IN_STRING" and next_state != "END":
            prospective = model.decode(value_tokens + [token_id])
            inner = (
                prospective[1:]
                if prospective.startswith('"')
                else prospective
            )
            if '"' in inner:
                inner = inner[:inner.find('"')]
            if has_degenerate_repetition(inner):
                print(
                    "Error: Degenerate string loop detected for prompt: "
                    f"{prompt_text}"
                )
                return None, input_ids

        string_state = next_state
        hex_count = next_hex_count
        value_tokens.append(token_id)
        input_ids.append(token_id)
        generated_tokens += 1

    if string_state != "END":
        print(
            "Error: Incomplete string generation for prompt: "
            f"{prompt_text}"
        )
        return None, input_ids

    literal = extract_json_string_literal(model.decode(value_tokens))
    return literal, input_ids
