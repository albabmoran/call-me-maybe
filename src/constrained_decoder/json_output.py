"""JSON object construction and output helpers."""

import json
from pathlib import Path
from typing import Any

from ..models import FunctionDef, ParamDef, ValueType
from .string_value import extract_json_string_literal


def parse_generated_value(param: ParamDef, raw_t: str) -> Any:
    """Parse a generated JSON literal into a Python value.

    Args:
        param: Parameter schema definition.
        raw_t: Raw decoded literal text.

    Returns:
        The parsed Python value.

    Raises:
        ValueError: If the literal cannot be parsed for the schema type.
    """
    text = raw_t.strip()
    if param.type == ValueType.string or param.type == ValueType.str:
        literal = extract_json_string_literal(text)
        try:
            value = json.loads(literal)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid generated JSON string: {error}"
            ) from error
        if not isinstance(value, str):
            raise ValueError("decoded JSON string is not a string")
        return value

    if param.type == ValueType.number or param.type == ValueType.integer:
        number_text = text.strip()
        number_literal = number_text.strip('"')
        if param.type == ValueType.integer:
            try:
                return int(number_literal)
            except ValueError as error:
                raise ValueError(
                    f"invalid number literal: {number_literal!r}"
                ) from error
        else:
            try:
                return float(number_literal)
            except ValueError as error:
                raise ValueError(
                    f"invalid number literal: {number_literal!r}"
                ) from error

    bool_text = text.strip()
    if bool_text == "true":
        return True
    if bool_text == "false":
        return False
    raise ValueError(f"invalid boolean literal: {bool_text!r}")


def create_json_object(
    prompt: str,
    f_name: FunctionDef,
    function_tokens: list[int],
    param_token_lists: list[list[int]],
    type_token_lists: list[list[int]],
    decode_tokens: Any,
) -> dict[str, Any]:
    """Convert generated token sequences into a final JSON object.

    Args:
        prompt: Original user prompt.
        f_name: Selected function schema.
        function_tokens: Generated function-name token IDs.
        param_token_lists: Generated parameter-name token ID sequences.
        type_token_lists: Generated parameter-value token ID sequences.
        decode_tokens: Callable that decodes token IDs into text.

    Returns:
        A JSON-serializable dictionary for the function call.

    Raises:
        ValueError: If a generated value cannot be parsed.
    """
    result: dict[str, Any] = {
        "prompt": prompt,
        "name": decode_tokens(function_tokens).strip('"'),
        "parameters": {},
    }

    for index, param_tokens in enumerate(param_token_lists):
        param_name = decode_tokens(param_tokens).strip('"')
        raw_value = decode_tokens(type_token_lists[index])
        try:
            result["parameters"][param_name] = parse_generated_value(
                f_name.parameters[param_name],
                raw_value,
            )
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            raise ValueError(
                "invalid generated value for parameter "
                f"'{param_name}': {error}"
            ) from error

    return result


def dump_json(output_path: Path, data: list[dict[str, Any]]) -> None:
    """Write generated function-call objects to a JSON file.

    Args:
        output_path: Destination JSON file path.
        data: Function-call objects to serialize.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
