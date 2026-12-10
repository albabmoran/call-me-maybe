"""Parameter-name constrained generation helpers."""

from typing import Any

from ..models import ParamDef
from .tree import build_token_tree, generate_from_tree


def tokenize_parameters(
    model: Any,
    parameters: dict[str, ParamDef],
) -> dict[str, list[int]]:
    """Tokenize parameter names for constrained selection.

    Args:
        model: Language model exposing an ``encode`` method.
        parameters: Function parameter schema mapping.

    Returns:
        Mapping from parameter name to token IDs.
    """
    param_tokens: dict[str, list[int]] = {}
    for param in parameters.keys():
        ids = model.encode(f'"{param}"')
        param_tokens[param] = ids[0].tolist()
    return param_tokens


def generate_parameter_name(
    model: Any,
    input_ids: list[int],
    remaining_params: dict[str, ParamDef],
) -> tuple[str | None, list[int], list[int]]:
    """Generate one constrained parameter name.

    Args:
        model: Language model used for logits and tokenization.
        input_ids: Current input token IDs.
        remaining_params: Parameters not yet generated.

    Returns:
        Selected parameter name, generated tokens, and updated input IDs.
    """
    param_tokens = tokenize_parameters(model, remaining_params)
    param_tree = build_token_tree(param_tokens)
    param_gen_tokens: list[int] = []
    is_complete = generate_from_tree(
        model,
        input_ids,
        param_gen_tokens,
        param_tree,
    )

    selected_name = None
    for name, tokens in param_tokens.items():
        if param_gen_tokens == tokens:
            selected_name = name
            break

    if not is_complete or selected_name is None:
        return None, param_gen_tokens, input_ids
    return selected_name, param_gen_tokens, input_ids
