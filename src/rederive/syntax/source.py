"""Preprocessing of author lines and math and demonstration files.

The parser takes `str`; decoding is up to the caller.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field

from rederive.syntax.names import GLYPH_LETTERS


@dataclass(frozen=True)
class Source:
    """Derive text prepared for parsing. All spans index `text`."""

    text: str
    annotations: Mapping[int, str] = field(default_factory=dict, repr=False)
    """For a file, the annotation of each expression line that has one, keyed by where
    the line starts in `text`."""
    comments: Mapping[int, tuple[str, ...]] = field(default_factory=dict, repr=False)
    """For a file, every annotation line between each expression line and the one
    before it, in order, keyed likewise. A demonstration shows them all; as an
    annotation only the last counts."""

    @classmethod
    def from_line(cls, text: str) -> Source:
        """The author line: no comments or splices."""
        return cls(lettered(text))

    @classmethod
    def from_file(cls, text: str) -> Source:
        """A math or demonstration file's decoded text, prepared for reading.

        The steps run in this order, each on the result of the one before:

        1. cut the text at the DOS end marker, Ctrl-Z;
        2. normalize CR LF, CR and LF line ends to LF;
        3. join each line ending in `~` to the next, on raw characters, so that a line
           Derive broke inside a name, a number, a string or an escape is whole again;
        4. expand the `\\x7fXXXX` escapes, but for the double quote's (see
           `QUOTE_ESCAPE`);
        5. classify the lines: a line starting with `;` is an annotation, which applies
           to the next expression line (a later one before it replaces it) and is
           blanked; in any other line a `;` outside strings and square brackets starts a
           comment, which is cut off;
        6. write the glyphs that begin a name as letters (see `lettered`).

        Strings are tracked on the joined line, so a `;` in a string that a wrap split
        is still data. Blank lines remain, so `source_lines` finds each expression
        line, `annotations` holds the annotation of each, and `comments` every
        annotation line above it.
        """
        body = text.partition(END_MARKER)[0]
        body = body.replace("\r\n", "\n").replace("\r", "\n").replace("~\n", "")
        body, comments = _classify_lines(unescaped(body))
        return cls(
            text=lettered(body),
            annotations={start: lines[-1] for start, lines in comments.items()},
            comments=comments,
        )


#: Derive 6's escape for a character outside ASCII: DEL and four hex digits, so that
#: `\x7f2211` is U+2211, the summation sign. Its math files and worksheets use it.
_ESCAPE = re.compile("\x7f([0-9A-Fa-f]{4})")

#: The escape of a double quote, which Derive 6 writes for one inside a string:
#: `"say \x7f0022hi\x7f0022"` is the string `say "hi"`. It is left for the lexer, which
#: reads it in a string (see `string_text`), since a bare quote would end the string;
#: the writer writes a quote in a string so too.
QUOTE_ESCAPE = "\x7f0022"


def string_text(written: str) -> str:
    """The text of a string written `written` between its quotes: each `QUOTE_ESCAPE`
    the quote it stands for."""
    return written.replace(QUOTE_ESCAPE, '"')


def unescaped(text: str) -> str:
    """`text` with each Derive 6 escape replaced by the character it stands for.

    An escape for a control character or a surrogate is left as it is: neither can
    stand in a line of Derive text. So is `QUOTE_ESCAPE`, for the lexer to read.
    """
    return _ESCAPE.sub(_decoded, text) if "\x7f" in text else text


def _decoded(found: re.Match[str]) -> str:
    character = chr(int(found[1], 16))
    if character == '"' or unicodedata.category(character) in ("Cc", "Cs"):
        return found[0]
    return character


#: A string, or a glyph directly before a digit and not after a letter.
_STRING_OR_GLYPH = re.compile(
    rf'"[^"\n]*"?|(?<![^\W\d])(?P<glyph>[{"".join(GLYPH_LETTERS)}])(?=[0-9])'
)


def lettered(text: str) -> str:
    """`text` with the glyph of a constant or function that begins a name, as the glyph
    of pi does in `π0(x) := x`, replaced by the letter it looks like.

    Those are the glyphs directly before a digit, except in strings. Derive doesn't
    write a product or a call so: it puts a blank or a sign between the factors and an
    argument in parentheses. The text keeps its length.
    """
    return _STRING_OR_GLYPH.sub(
        lambda found: GLYPH_LETTERS[found[0]] if found["glyph"] else found[0], text
    )


#: End-of-file marker of a DOS text file. Every file the original wrote has one, and
#: anything after it is ignored.
END_MARKER = "\x1a"


#: What starts an annotation line, and a comment after an expression.
COMMENT = ";"


def _classify_lines(text: str) -> tuple[str, dict[int, tuple[str, ...]]]:
    """Blank annotation lines and cut comments, keeping the annotations
    for each expression under the offset where its line starts in the result.
    """
    lines = []
    offset = 0
    annotations = {}
    pending: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith(COMMENT):
            pending.append(string_text(stripped[len(COMMENT) :].strip()))
            line = ""
        else:
            if stripped and pending:
                annotations[offset] = tuple(pending)
                pending = []
            line = line[: _comment_start(line)]
        lines.append(line)
        offset += len(line) + 1
    return "\n".join(lines), annotations


def _comment_start(line: str) -> int:
    """Where the comment of an expression line starts, or its length if it has none.

    A `;` inside a string is data, and one inside square brackets separates the rows of
    a matrix.
    """
    in_string = False
    depth = 0
    for index, char in enumerate(line):
        if char == '"':
            in_string = not in_string
        elif in_string:
            continue
        elif char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char == COMMENT and not depth:
            return index
    return len(line)
