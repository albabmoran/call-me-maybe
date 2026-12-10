"""Constrained generation for JSON boolean values."""

from typing import Any

from .tree import build_token_tree, generate_from_tree


def tokenize_boolean(model: Any) -> dict[str, list[int]]:
    """Tokenize boolean literals for constrained generation.

    Args:
        model: Language model exposing an ``encode`` method.

    Returns:
        Mapping from boolean literal to token IDs.
    """
    bool_tokens: dict[str, list[int]] = {"true": [], "false": []}
    for boolean in bool_tokens:
        ids = model.encode(boolean)
        bool_tokens[boolean] = ids[0].tolist()
    return bool_tokens


def generate_boolean(
    model: Any,
    input_ids: list[int],
    prompt_text: str,
) -> tuple[str | None, list[int]]:
    """Generate a constrained boolean literal.

    Args:
        model: Language model used for logits/decoding.
        input_ids: Current input token IDs.
        prompt_text: Original prompt text for error reporting.

    Returns:
        The generated boolean literal and updated input IDs.
    """
    bool_tokens = tokenize_boolean(model)
    bool_tree = build_token_tree(bool_tokens)
    generated: list[int] = []
    is_complete = generate_from_tree(model, input_ids, generated, bool_tree)
    bool_text = model.decode(generated).strip()
    if not is_complete or bool_text not in ("true", "false"):
        print(
            "Error: Incomplete boolean generation for prompt: "
            f"{prompt_text}"
        )
        return None, input_ids
    return bool_text, input_ids
