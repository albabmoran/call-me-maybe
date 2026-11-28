from pathlib import Path
from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDef, PromptDef
import json


class ConstrainedDecoder:
    def __init__(self, functions: list[FunctionDef], prompts: list[PromptDef],
                 output: Path, model: str = "Qwen/Qwen3-0.6B") -> None:
        self.functions = functions
        self.prompts = prompts
        self.output_path = output
        self.model = Small_LLM_Model(model_name=model)
        self.context: str = ""
        self.run()

    def get_functions(self) -> str:
        funcs_text: list[str] = []
        for function in self.functions:
            function_text = [
                f"Function: {function.name}",
                f"Description: {function.description}",
                "Parameters:"
            ]
            for name, param in function.parameters.items():
                function_text.append(f"- {name}: {param.type.value}")
            funcs_text.append('\n'.join(function_text))

        return "\n\n".join(funcs_text)

    def get_context(self, prompt: str, all_functions: str) -> None:
        instructions = [
            "You are a function calling assistant.",
            "",
            "Your task is to analyse the user's request and select the most "
            "appropriate",
            "function from the available functions.",
            "",
            "You must identify the required parameters and their values.",
            "",
            "You must only select functions from the available functions.",
            "You must use the exact parameter names and types defined for "
            "each function.",
            "",
            "Return only a valid JSON object with the following structure:",
            "{",
            '    "prompt": "original user request",',
            '    "name": "selected_function_name",',
            '    "parameters": {',
            '        "parameter_name": parameter_value',
            "    }",
            "}",
            "",
            "Do not include any additional text or explanations.",
            "",
            "Available functions:",
            "",
            all_functions,
            "",
            "User request:",
            "",
            prompt,
            "",
            "Generate the function name and parameters using this"
            " JSON structure:",
            "",
            "{",
            f'    "prompt": "{prompt}",',
            '    "name":'
        ]

        self.context = "\n".join(instructions)

    def run(self) -> None:
        all_functions = self.get_functions()
        # for prompt in self.prompts:
        self.get_context(self.prompts[0].prompt, all_functions)

        self.test()

    def test(self) -> None:
        ids = self.model.encode(self.context)
        input_ids = ids[0].tolist()
        logits = self.model.get_logits_from_input_ids(input_ids)
        # result = self.model.decode(input_ids)
        vocab = self.model.get_path_to_vocab_file()

        top_tokens = sorted(
            enumerate(logits),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        print(top_tokens)
        with open(vocab, "r", encoding="utf-8") as file:
            data = json.load(file)
        id_to_token = {token_id: token for token, token_id in data.items()}
        for token_id, score in top_tokens:
            print(id_to_token[token_id], score)
            print(self.model.decode([token_id]))
