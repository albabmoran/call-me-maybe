"""Constrained decoder that generates schema-valid function-call JSON."""

from pathlib import Path
from typing import Any

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]

from ..models import FunctionDef, ParamDef, PromptDef, ValueType
from .boolean_value import generate_boolean
from .function_name import (
    generate_function_name,
    select_function_definition,
    tokenize_functions,
)
from .json_output import create_json_object, dump_json
from .number_value import generate_number
from .parameter_name import generate_parameter_name
from .string_value import generate_string
from .tree import build_token_tree


class ConstrainedDecoder:
    """Generate schema-valid function calls with constrained decoding."""

    def __init__(
        self,
        functions: list[FunctionDef],
        prompts: list[PromptDef],
        output: Path,
        model: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        """Initialize decoder state and run generation.

        Args:
            functions: Available function schemas.
            prompts: Prompts to convert into function calls.
            output: Path where generated JSON is written.
            model: Hugging Face model name used by the local LLM SDK.
        """
        self.functions = functions
        self.prompts = prompts
        self.output_path = output
        self.model = Small_LLM_Model(model_name=model)
        self.func_tokens = tokenize_functions(self.model, self.functions)
        self.func_tree: dict[Any, Any] = build_token_tree(self.func_tokens)
        self.json: list[dict[str, Any]] = []
        self.run()

    def get_functions(self) -> str:
        """Render available function signatures for the prompt context.

        Returns:
            A text block describing available functions.
        """
        lines: list[str] = []
        for function in self.functions:
            params = ", ".join(
                f"{name}: {param.type.value}"
                for name, param in function.parameters.items()
            )
            lines.append(
                f"{function.name}({params}) - {function.description}"
            )
        return "\n".join(lines) + ("\n" if lines else "")

    def get_context(self, prompt: str, all_functions: str) -> str:
        """Build the prompt context with schema info and generic examples.

        Args:
            prompt: User request to solve.
            all_functions: Rendered function signatures.

        Returns:
            The full prompt context passed to the model.
        """
        instructions = [
            "Select the correct function and extract parameter values "
            "from the user request.",
            "Return only JSON matching the schema.",
            "For regex parameters, use a general regex pattern, not "
            "literal matches from the text.",
            "",
            "Examples:",
            "User request: Greet Alice",
            'Assistant: {"name":"fn_greet","parameters":{"name":"Alice"}}',
            "User request: Replace all vowels in 'hello' with asterisks",
            (
                "Assistant: "
                '{"name":"fn_substitute_string_with_regex","parameters":'
                '{"source_string":"hello","regex":"[aeiouAEIOU]",'
                '"replacement":"*"}}'
            ),
            "",
            "Available functions:",
            all_functions,
            "User request:",
            prompt,
            "Assistant: ",
        ]
        return "\n".join(instructions)

    def encode_text(self, text: str) -> Any:
        """Encode text into token IDs.

        Args:
            text: Text to encode.

        Returns:
            Token IDs produced by the model tokenizer.
        """
        return self.model.encode(text)[0].tolist()

    def decode_tokens(self, tokens: list[int]) -> Any:
        """Decode token IDs into text.

        Args:
            tokens: Token IDs to decode.

        Returns:
            Decoded text.
        """
        return self.model.decode(tokens)

    def append_literal(
        self,
        current_text: str,
        literal: str,
    ) -> tuple[str, list[int]]:
        """Append a literal to canonical JSON text and re-encode it.

        Args:
            current_text: Canonical JSON text built so far.
            literal: Literal text to append.

        Returns:
            Updated canonical text and its encoded token IDs.
        """
        new_text = current_text + literal
        return new_text, self.encode_text(new_text)

    def generate_value(
        self,
        input_ids: list[int],
        current_text: str,
        param: ParamDef,
        prompt_text: str,
        expected_tail: str,
    ) -> tuple[str | None, list[int], str]:
        """Generate a parameter value according to schema type.

        Args:
            input_ids: Current input token IDs.
            current_text: Canonical JSON text built so far.
            param: Parameter schema definition.
            prompt_text: Original prompt text for error reporting.
            expected_tail: Canonical JSON tail expected after the value.

        Returns:
            A tuple with the generated literal, updated input IDs, and updated
            canonical JSON text.
        """
        if param.type == ValueType.boolean:
            bool_text, input_ids = generate_boolean(
                self.model,
                input_ids,
                prompt_text,
            )
            if bool_text is None:
                return None, input_ids, current_text
            current_text, input_ids = self.append_literal(
                current_text,
                bool_text,
            )
            return bool_text, input_ids, current_text

        if param.type == ValueType.string or ValueType.str:
            current_text, input_ids = self.append_literal(current_text, '"')
            literal, input_ids = generate_string(
                self.model,
                input_ids,
                prompt_text,
                expected_tail,
            )
            if literal is None:
                return None, input_ids, current_text
            current_text, input_ids = self.append_literal(
                current_text,
                literal[1:],
            )
            return literal, input_ids, current_text

        number_text, input_ids = generate_number(
            self.model,
            input_ids,
            prompt_text,
        )
        if number_text is None:
            return None, input_ids, current_text
        current_text, input_ids = self.append_literal(
            current_text,
            number_text,
        )
        return number_text, input_ids, current_text

    def process_prompt(self, prompt: PromptDef, all_functions: str) -> None:
        """Generate one function-call JSON object for a prompt.

        Args:
            prompt: Prompt item to process.
            all_functions: Rendered function signatures.
        """
        context = self.get_context(prompt.prompt, all_functions)
        current_text = context + '{"name": '
        input_ids = self.encode_text(current_text)

        func_gen_tokens, _ = generate_function_name(
            self.model,
            input_ids,
            self.func_tree,
        )
        selected_func = select_function_definition(
            func_gen_tokens,
            self.func_tokens,
            self.functions,
        )
        if selected_func is None:
            print(
                "Error: Could not complete function name for prompt: "
                f"{prompt.prompt}"
            )
            return

        current_text, input_ids = self.append_literal(
            current_text,
            self.decode_tokens(func_gen_tokens) + ', "parameters": {',
        )

        remaining_params = selected_func.parameters.copy()
        param_gen_tokens: list[list[int]] = []
        type_gen_tokens: list[list[int]] = []

        if not remaining_params:
            current_text, input_ids = self.append_literal(current_text, "}}")

        while remaining_params:
            param_name, p_tokens, input_ids = generate_parameter_name(
                self.model,
                input_ids,
                remaining_params,
            )
            if param_name is None:
                print(
                    "Error: Could not complete parameter name for prompt: "
                    f"{prompt.prompt}"
                )
                return
            param_gen_tokens.append(p_tokens)
            current_text, input_ids = self.append_literal(
                current_text,
                self.decode_tokens(p_tokens),
            )

            current_text, input_ids = self.append_literal(current_text, ": ")
            is_last_param = len(remaining_params) == 1
            expected_tail = "}}" if is_last_param else ", "
            param_def = selected_func.parameters[param_name]

            literal, input_ids, current_text = self.generate_value(
                input_ids=input_ids,
                current_text=current_text,
                param=param_def,
                prompt_text=prompt.prompt,
                expected_tail=expected_tail,
            )
            if literal is None:
                return
            type_gen_tokens.append(self.encode_text(literal))

            del remaining_params[param_name]
            fixed_text = ", " if remaining_params else "}}"
            current_text, input_ids = self.append_literal(
                current_text,
                fixed_text,
            )

        try:
            result = create_json_object(
                prompt.prompt,
                selected_func,
                func_gen_tokens,
                param_gen_tokens,
                type_gen_tokens,
                self.decode_tokens,
            )
        except ValueError as error:
            print(
                "Error: Could not build JSON for prompt: "
                f"{prompt.prompt}: {error}"
            )
            return

        self.json.append(result)

    def run(self) -> None:
        """Run constrained decoding for each prompt and export results."""
        all_functions = self.get_functions()
        for prompt in self.prompts:
            self.process_prompt(prompt, all_functions)
        dump_json(self.output_path, self.json)
