"""CLI argument parsing and JSON input validation."""

import argparse
import json
import sys
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionDef, PromptDef

ModelType = TypeVar("ModelType", bound=BaseModel)


class Parser:
    """Parse CLI arguments and load/validate input JSON files."""

    def __init__(self) -> None:
        """Initialize argument parser state and validate inputs."""
        self.parser = argparse.ArgumentParser(
            description="Function Calling Tool"
        )
        self.functions: list[FunctionDef] = []
        self.prompts: list[PromptDef] = []
        self.output: Path
        self.add_args()
        self.validate()

    def add_args(self) -> None:
        """Register command-line arguments."""
        self.parser.add_argument(
            "--functions_definition",
            type=Path,
            default=Path("data/input/functions_definition.json"),
        )
        self.parser.add_argument(
            "--input",
            type=Path,
            default=Path("data/input/function_calling_tests.json"),
        )
        self.parser.add_argument(
            "--output",
            type=Path,
            default=Path("data/output/function_calls.json"),
        )

    @staticmethod
    def load_parse_json(
        filepath: Path,
        model: type[ModelType],
    ) -> list[ModelType]:
        """Load and validate a JSON list using a Pydantic model.

        Args:
            filepath: Path to the JSON file.
            model: Pydantic model used to validate each entry.

        Returns:
            A list of validated model instances.
        """
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                data = json.load(file)
            return [model(**entry) for entry in data]
        except OSError as error:
            sys.exit(f"ERROR: file ({filepath}) does not exist: {error}")
        except ValidationError as error:
            sys.exit(f"ERROR: pydantic error at file ({filepath}): {error}")
        except json.JSONDecodeError as error:
            sys.exit(f"ERROR: unknown format at file ({filepath}): {error}")

    def validate(self) -> None:
        """Parse CLI args, load inputs, and validate non-empty content."""
        args = self.parser.parse_args()

        try:
            self.functions = self.load_parse_json(
                args.functions_definition,
                FunctionDef,
            )
            self.prompts = self.load_parse_json(args.input, PromptDef)

            if self.functions == []:
                raise ValueError(
                    "ERROR: empty file "
                    f"({args.functions_definition})"
                )
            if self.prompts == []:
                raise ValueError(f"ERROR: empty file ({args.input})")
        except ValueError as error:
            sys.exit(f"{error}")
        self.output = args.output
