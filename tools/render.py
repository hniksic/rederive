"""Print Rederive expressions as they appear on the worksheet, without simplifying."""

import sys

from rederive.display import DisplayOptions, render
from rederive.syntax import DeriveSyntaxError, ParseState, parse_expression


def main(expressions: list[str]) -> None:
    usage = "Usage: .venv/bin/python tools/render.py 'INT(1/(x^4+x+1),x)' ..."
    if not expressions:
        raise SystemExit(usage)
    if expressions[0] in ("-h", "--help"):
        print(usage)
        return
    for i, text in enumerate(expressions):
        try:
            node = parse_expression(text, ParseState()).node
        except DeriveSyntaxError as error:
            message = error.message or f"Expected {error.expected}"
            raise SystemExit(f"{text}\n{' ' * error.offset}^ {message}") from None
        if i:
            print()
        for line in render(node, DisplayOptions()).lines:
            print(line.rstrip())


if __name__ == "__main__":
    main(sys.argv[1:])
