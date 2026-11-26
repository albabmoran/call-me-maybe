from .parser import Parser


def main() -> None:
    parser = Parser()
    print(f"functions:\n{parser.functions}\n\nprompts:\n{parser.prompts}"
          f"\n\noutput_path:\n{parser.output}")


if __name__ == "__main__":
    main()
