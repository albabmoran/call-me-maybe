"""Command-line entry point for constrained function calling."""

import time

from .constrained_decoder import ConstrainedDecoder
from .parser import Parser


def main() -> None:
    """Parse inputs, run constrained decoding, and write output JSON."""
    parser = Parser()
    ConstrainedDecoder(parser.functions, parser.prompts, parser.output)


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    end = time.perf_counter()
    elapsed = end - start
    print(f"\033[92mExecution time: {elapsed:.4f} seconds\033[0m")
