"""Function-name constrained generation helpers."""

from typing import Any

from ..models import FunctionDef
from .tree import generate_from_tree


def tokenize_functions(
    model: Any,
    functions: list[FunctionDef],
) -> dict[str, list[int]]:
    """Tokenize function names for constrained selection.

    Args:
        model: Language model exposing an ``encode`` method.
        functions: Available function definitions.

    Returns:
        Mapping from function name to token IDs.
    """
    func_tokens: dict[str, list[int]] = {}
    for function in functions:
        ids = model.encode(f'"{function.name}"')
        func_tokens[function.name] = ids[0].tolist()
    return func_tokens


def generate_function_name(
    model: Any,
    input_ids: list[int],
    func_tree: dict[Any, Any],
) -> tuple[list[int], bool]:
    """Generate a constrained function name token sequence.

    Args:
        model: Language model used for logits.
        input_ids: Current input token IDs.
        func_tree: Prefix tree of valid function-name token sequences.

    Returns:
        Generated function-name tokens and completion status.
    """
    func_gen_tokens: list[int] = []
    is_complete = generate_from_tree(
        model,
        input_ids,
        func_gen_tokens,
        func_tree,
    )
    return func_gen_tokens, is_complete


def select_function_definition(
    generated_tokens: list[int],
    func_tokens: dict[str, list[int]],
    functions: list[FunctionDef],
) -> FunctionDef | None:
    """Resolve generated function tokens to a function definition.

    Args:
        generated_tokens: Generated function-name token IDs.
        func_tokens: Mapping from function names to token sequences.
        functions: Available function definitions.

    Returns:
        The matching function definition, or ``None``.
    """
    selected_name = None
    for name, tokens in func_tokens.items():
        if generated_tokens == tokens:
            selected_name = name
            break
    if selected_name is None:
        return None
    for func in functions:
        if func.name == selected_name:
            return func
    return None
