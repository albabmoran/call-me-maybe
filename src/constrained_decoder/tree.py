"""Token-tree utilities for constrained token generation."""

from typing import Any

import numpy as np


def build_token_tree(tokens_glossary: dict[str, list[int]]) -> dict[Any, Any]:
    """Build a prefix tree from token sequences.

    Args:
        tokens_glossary: Mapping from token name to token ID sequence.

    Returns:
        A nested dictionary representing the token prefix tree.
    """
    tree: dict[Any, Any] = {}
    for ids in tokens_glossary.values():
        current = tree
        for token_id in ids:
            if token_id not in current:
                current[token_id] = {}
            current = current[token_id]
        current[None] = True
    return tree


def get_valid_tokens(
    gen_tokens: list[int],
    tree: dict[Any, Any],
) -> tuple[list[int], bool]:
    """Return valid next token IDs from a token-prefix tree.

    The tree maps token IDs to child nodes. A ``None`` key marks the end of a
    complete sequence.

    Args:
        gen_tokens: Token IDs generated so far.
        tree: Token prefix tree.

    Returns:
        A tuple containing valid next token IDs and whether the current
        sequence is already complete.
    """
    if not gen_tokens:
        valid_tokens = [tok for tok in tree.keys() if tok is not None]
        is_complete = None in tree
        return valid_tokens, is_complete

    current: Any = tree
    for token in gen_tokens:
        if not isinstance(current, dict) or token not in current:
            return [], False
        current = current[token]

    if not isinstance(current, dict):
        return [], False

    is_complete = None in current
    valid_tokens = [tok for tok in current.keys() if tok is not None]
    return valid_tokens, is_complete


def select_token(valid_tokens: list[int], logits: list[float]) -> int | None:
    """Select the highest-logit token among valid token IDs.

    Args:
        valid_tokens: Token IDs allowed by the constraint.
        logits: Model logits for the full vocabulary.

    Returns:
        The selected token ID, or ``None`` when no valid token exists.
    """
    if not valid_tokens:
        return None

    logits_array = np.array(logits, dtype=float)
    mask = np.zeros(len(logits_array), dtype=bool)
    mask[valid_tokens] = True
    logits_array[~mask] = -np.inf
    return int(np.argmax(logits_array))


def get_top_tokens(logits: list[float], k: int) -> Any:
    """Return indices of top-k logits in descending score order.

    Args:
        logits: Model logits for the full vocabulary.
        k: Number of top candidates to return.

    Returns:
        Token indices sorted from highest to lowest logit.
    """
    logits_array = np.array(logits)
    top_index = np.argpartition(logits_array, -k)[-k:]
    top_index = top_index[np.argsort(logits_array[top_index])[::-1]]
    return top_index.tolist()


def generate_from_tree(
    model: Any,
    input_ids: list[int],
    generated_tokens: list[int],
    tree: dict[Any, Any],
) -> bool:
    """Generate tokens following a constrained prefix tree.

    Appends selected token IDs to ``generated_tokens`` and ``input_ids``.

    Args:
        model: Language model exposing logits and tokenization helpers.
        input_ids: Current input token IDs.
        generated_tokens: Token IDs generated for the current value.
        tree: Token prefix tree constraining valid sequences.

    Returns:
        ``True`` when a complete sequence was reached, otherwise ``False``.
    """
    valid_tokens, is_complete = get_valid_tokens(generated_tokens, tree)
    while not is_complete and valid_tokens:
        logits = model.get_logits_from_input_ids(input_ids)
        chosen_token = select_token(valid_tokens, logits)
        if chosen_token is None:
            break
        generated_tokens.append(chosen_token)
        input_ids.append(chosen_token)
        valid_tokens, is_complete = get_valid_tokens(generated_tokens, tree)
    return is_complete
