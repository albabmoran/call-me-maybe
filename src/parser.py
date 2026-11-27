import argparse
from pathlib import Path
from typing import TypeVar
from .models import FunctionDef, PromptDef
from pydantic import ValidationError, BaseModel
import json
import sys

ModelType = TypeVar("ModelType", bound=BaseModel)


class Parser:
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser(description="Function "
                                              "Calling Tool")
        self.functions: list[FunctionDef] = []
        self.prompts: list[PromptDef] = []
        self.output: Path
        self.add_args()
        self.validate()

    def add_args(self) -> None:
        self.parser.add_argument("--functions_definition", type=Path,
                                 default="data/input/"
                                 "functions_definition.json")
        self.parser.add_argument("--input", type=Path,
                                 default="data/input/"
                                 "function_calling_tests.json")
        self.parser.add_argument("--output", type=Path,
                                 default="data/output/"
                                 "function_calls.json")

    @staticmethod
    def load_parse_json(
        filepath: Path, model: type[ModelType]
    ) -> list[ModelType]:
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                data = json.load(file)
            return [model(**entry) for entry in data]
        except OSError as e:
            sys.exit(f"ERROR: file ({filepath}) does not exist: {e}")
        except ValidationError as e:
            sys.exit(f"ERROR: pydantic error at file ({filepath}): {e}")
        except json.JSONDecodeError as e:
            sys.exit(f"ERROR: unknown format at file ({filepath}): {e}")

    def validate(self) -> None:
        args = self.parser.parse_args()

        try:
            self.functions = self.load_parse_json(args.functions_definition,
                                                  FunctionDef)
            self.prompts = self.load_parse_json(args.input, PromptDef)

            if self.functions == []:
                raise ValueError("ERROR: empty file "
                                 f"({args.functions_definition})")
            if self.prompts == []:
                raise ValueError(f"ERROR: empty file ({args.input})")
        except ValueError as e:
            sys.exit(f"{e}")
        self.output = args.output
