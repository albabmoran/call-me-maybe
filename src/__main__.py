from .parser import Parser

from .constrained_decoding import ConstrainedDecoder


def main() -> None:
    parser = Parser()
    # print(f"functions:\n{parser.functions}\n\nprompts:\n{parser.prompts}"
    #      f"\n\noutput_path:\n{parser.output}")

    ConstrainedDecoder(parser.functions, parser.prompts, parser.output)


if __name__ == "__main__":
    main()
