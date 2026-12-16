"""Styled text: the prose of a worksheet, between its expressions.

A Derive for Windows worksheet holds text objects, word-processor text that Derive gives
no number. One is held as `Prose`: a sequence of paragraphs, each with its layout
(alignment, indentation, whether it is a bullet item) and its text as runs of one style
each. The style is what a terminal can show of a word processor's: bold, italic,
underline, superscript and subscript, a color, and whether the text is larger than the
rest. A run's text may hold tabs, which advance to the next tab stop, and line breaks,
which start a new line within the paragraph.

Indentation is measured in tab stops. `indent` is where every line of the paragraph
starts, and `hang` how many stops further left its first line starts, as in a numbered
or bulleted item whose text lines up after the number.

A math file holds a paragraph as a string (see `rederive.model.worksheet`), whose
content is a small subset of HTML, read and written here:

* inline, `<b>`, `<i>`, `<u>`, `<sup>`, `<sub>` and `<font color=#rrggbb size=+1>`, the
  size only saying the text is larger; and `<br>` for a line break;
* at the start of the paragraph, `<p align=center indent=2 hang=1>` with only the
  attributes that differ from the default, and `<li>` for a bullet item;
* the entities `&quot;` (a Derive string can't hold a double quote), `&amp;`, `&lt;`,
  `&gt;` and `&Tab;`.

Only an exact known tag or entity is markup: any other `<`, `>` or `&` is text, so that
prose such as `x < 3` or `a & b` needs no escaping, and is written only where the reader
would misread it. A closing tag without an opening one is dropped, and a tag left open
ends with the paragraph, so a malformed string loses no text.

The Author line takes text in the same subset, a row per paragraph (`typed`,
`typed_paragraphs`). No string holds it there, so a double quote is typed and shown as
it is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class Align(StrEnum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class Script(StrEnum):
    """Whether text is raised or lowered."""

    NONE = ""
    SUPER = "sup"
    SUB = "sub"


@dataclass(frozen=True)
class Style:
    """How a run of text looks. `color` is `#rrggbb`, or None for the default."""

    bold: bool = False
    italic: bool = False
    underline: bool = False
    script: Script = Script.NONE
    color: str | None = None
    larger: bool = False


PLAIN = Style()


@dataclass(frozen=True)
class Run:
    """Text of one style. Tabs are `\\t`, and a line break inside the paragraph `\\n`."""

    text: str
    style: Style = PLAIN


@dataclass(frozen=True)
class Paragraph:
    """A paragraph: its runs and its layout. No runs is an empty line."""

    runs: tuple[Run, ...] = ()
    align: Align = Align.LEFT
    indent: int = 0
    hang: int = 0
    bullet: bool = False

    @property
    def text(self) -> str:
        """The paragraph's text, without its styles."""
        return "".join(run.text for run in self.runs)


@dataclass(frozen=True)
class Prose:
    """A text object: its paragraphs, in order."""

    paragraphs: tuple[Paragraph, ...]

    @property
    def text(self) -> str:
        """The text without its styles, a line per paragraph."""
        return "\n".join(paragraph.text for paragraph in self.paragraphs)


def joined(runs: list[Run] | tuple[Run, ...]) -> tuple[Run, ...]:
    """`runs` with adjacent runs of the same style made one, and empty ones dropped."""
    merged: list[Run] = []
    for run in runs:
        if not run.text:
            continue
        if merged and merged[-1].style == run.style:
            merged[-1] = Run(merged[-1].text + run.text, run.style)
        else:
            merged.append(run)
    return tuple(merged)


def trimmed(paragraphs: list[Paragraph] | tuple[Paragraph, ...]) -> Prose | None:
    """The paragraphs without the empty ones at either end, or None if no text is left.

    A paragraph of blanks is empty too. Empty paragraphs between others are kept: they
    are blank lines, which matter to how the text is laid out.
    """
    filled = [index for index, each in enumerate(paragraphs) if each.text.strip()]
    if not filled:
        return None
    return Prose(tuple(paragraphs[filled[0] : filled[-1] + 1]))


#: Derive's own characters for its constants and functions, which version 5's font and
#: version 6 write in the Private Use Area, as prose shows them; the control characters
#: and those that take no room, which prose drops, as a row of text has no use for them;
#: and DEL, which prose shows as the glyph code page 437 has for it, rather than as the
#: start of the escape a math file reads it as.
_GLYPHS = str.maketrans(
    {
        **{chr(code): None for code in range(0x20) if chr(code) not in "\t\n"},
        "\x7f": "⌂",
        "­": None,
        "​": None,
        "‌": None,
        "‍": None,
        "﻿": None,
        "": "e",
        "": "i",
        "": "π",
        "": "γ",
        "": "Γ",
        "": "ζ",
    }
)


def readable(text: str) -> str:
    """`text` from one of Derive's files as prose shows it: Derive's own characters as
    the letters they stand for, and the characters that show nothing dropped."""
    return text.translate(_GLYPHS)


# -- the HTML subset --------------------------------------------------------------------

#: The inline tags the reader knows.
_INLINE = re.compile(
    r"</?(?:b|i|u|sup|sub)>|</font>|<br>|<font(?: color=#[0-9a-fA-F]{6}| size=\+1)*>"
)

#: The tags that may start a paragraph.
_PARAGRAPH = re.compile(r"<p((?: (?:align=(?:left|center|right)|indent=\d+|hang=\d+))*)>")
_ITEM = re.compile(r"<li>")

#: The entities the reader knows.
_ENTITY = re.compile(r"&(quot|amp|lt|gt|Tab);")
_ENTITIES = {"quot": '"', "amp": "&", "lt": "<", "gt": ">", "Tab": "\t"}

#: What the reader takes for markup in the body of a paragraph.
_MARKUP = re.compile(f"{_INLINE.pattern}|{_ENTITY.pattern}")

_ATTRIBUTE = re.compile(r"(\w+)=(\S+)")
_COLOR = re.compile(r"color=(#[0-9a-fA-F]{6})")


def markup(paragraph: Paragraph, quotes: bool = True) -> str:
    """`paragraph` as the content of a math file's string, in the HTML subset; without
    `quotes`, with its double quotes as they are, as the Author line shows it."""
    attributes = []
    if paragraph.align is not Align.LEFT:
        attributes.append(f" align={paragraph.align}")
    if paragraph.indent:
        attributes.append(f" indent={paragraph.indent}")
    if paragraph.hang:
        attributes.append(f" hang={paragraph.hang}")
    out = [f"<p{''.join(attributes)}>"] if attributes else []
    if paragraph.bullet:
        out.append("<li>")
    #: The tags open, outermost first, each with its closing tag.
    open_tags: list[tuple[str, str]] = []
    for run in joined(paragraph.runs):
        wanted = _tags(run.style)
        kept = 0
        while kept < min(len(open_tags), len(wanted)) and open_tags[kept] == wanted[kept]:
            kept += 1
        out.extend(closing for _, closing in reversed(open_tags[kept:]))
        out.extend(opening for opening, _ in wanted[kept:])
        open_tags = wanted
        out.append(_escaped(run.text, quotes))
    out.extend(closing for _, closing in reversed(open_tags))
    return "".join(out)


def typed(text: Prose) -> str:
    """`text` as the Author line shows it to be edited: a row per paragraph, in the HTML
    subset, its double quotes as they are."""
    return "\n".join(markup(paragraph, quotes=False) for paragraph in text.paragraphs)


def typed_paragraphs(rows: str) -> tuple[Paragraph, ...]:
    """The paragraphs of text typed on the Author line, one per row (see `typed`)."""
    return tuple(paragraph_of(row) for row in rows.split("\n"))


def _tags(style: Style) -> list[tuple[str, str]]:
    """The tags that give text `style`, outermost first."""
    tags = []
    if style.bold:
        tags.append(("<b>", "</b>"))
    if style.italic:
        tags.append(("<i>", "</i>"))
    if style.underline:
        tags.append(("<u>", "</u>"))
    if style.color is not None or style.larger:
        color = "" if style.color is None else f" color={style.color.lower()}"
        size = " size=+1" if style.larger else ""
        tags.append((f"<font{color}{size}>", "</font>"))
    if style.script is not Script.NONE:
        tags.append((f"<{style.script}>", f"</{style.script}>"))
    return tags


def _escaped(text: str, quotes: bool = True) -> str:
    """`text` in the HTML subset: a tab and a line break always written as markup, a
    quote too with `quotes`, and `<` and `&` only where the reader would take them for
    markup."""
    out = []
    for at, character in enumerate(text):
        if character == '"' and quotes:
            out.append("&quot;")
        elif character == "\t":
            out.append("&Tab;")
        elif character == "\n":
            out.append("<br>")
        elif character == "&" and _ENTITY.match(text, at):
            out.append("&amp;")
        elif character == "<" and (
            _INLINE.match(text, at) or _PARAGRAPH.match(text, at) or _ITEM.match(text, at)
        ):
            out.append("&lt;")
        else:
            out.append(character)
    return "".join(out)


def paragraph_of(written: str) -> Paragraph:
    """The paragraph a math file's string holds, in the HTML subset (see `markup`)."""
    align, indent, hang = Align.LEFT, 0, 0
    at = 0
    found = _PARAGRAPH.match(written)
    if found is not None:
        for name, value in _ATTRIBUTE.findall(found.group(1)):
            if name == "align":
                align = Align(value)
            elif name == "indent":
                indent = int(value)
            elif name == "hang":
                hang = int(value)
        at = found.end()
    bullet = _ITEM.match(written, at) is not None
    if bullet:
        at += len("<li>")
    depth = {"b": 0, "i": 0, "u": 0, "sup": 0, "sub": 0}
    fonts: list[tuple[str | None, bool]] = []
    runs: list[Run] = []

    def style() -> Style:
        color = next((color for color, _ in reversed(fonts) if color), None)
        script = (
            Script.SUPER if depth["sup"] else Script.SUB if depth["sub"] else Script.NONE
        )
        return Style(
            bold=bool(depth["b"]),
            italic=bool(depth["i"]),
            underline=bool(depth["u"]),
            script=script,
            color=color,
            larger=any(larger for _, larger in fonts),
        )

    for token in _MARKUP.finditer(written, at):
        runs.append(Run(written[at : token.start()], style()))
        at = token.end()
        text = token.group()
        if token.group(1) is not None:
            runs.append(Run(_ENTITIES[token.group(1)], style()))
        elif text == "<br>":
            runs.append(Run("\n", style()))
        elif text.startswith("<font"):
            color = _COLOR.search(text)
            hue = None if color is None else color.group(1).lower()
            fonts.append((hue, "size" in text))
        elif text == "</font>":
            if fonts:
                fonts.pop()
        elif text.startswith("</"):
            name = text[2:-1]
            depth[name] = max(0, depth[name] - 1)
        else:
            depth[text[1:-1]] += 1
    runs.append(Run(written[at:], style()))
    return Paragraph(joined(runs), align, indent, hang, bullet)

