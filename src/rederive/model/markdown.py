"""Writing the worksheet as a Markdown document with LaTeX math, for reading elsewhere.

The document is written for renderers such as GitHub, Jupyter, Obsidian and Pandoc, and
is never read back. Each entry gets its number, its annotation as a line of text when
the annotations are saved, and the expression as a `$$` display block, each a paragraph
of its own:

    **\\#3:**

    Simp(\\#2)

    $$
    \\frac{1}{3}
    $$

A string standing alone is a paragraph of text instead of a formula. So is each
paragraph of prose, the text of a Derive for Windows worksheet, which has no number: in
bold and italics where it has them, a bullet item as an item of a list, and a line
break as one. The rest of its styling, and its layout, is left out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from rederive.display import DisplayOptions, write_latex
from rederive.model.expr import Kind, Node
from rederive.model.prose import Paragraph, Prose

SUFFIX = ".md"

#: Characters that Markdown, or the math in it, may read as markup anywhere in a line.
_MARKUP = re.compile(r"([\\`*_\[\]<>#|~$&])")

#: What makes a line start a list or a rule, or turns it into a heading's underline: a
#: marker at the start, possibly after a number, and then a blank or nothing.
_LEADING = re.compile(r"^(\d*)([-+=.)])(?=\s|$)")


def write(entries: Iterable[tuple[int, str | None, Node, DisplayOptions] | Prose]) -> str:
    """The document for `entries`, each a number, an annotation or None, a tree and the
    options it is drawn with, or prose."""
    paragraphs: list[str] = []
    for entry in entries:
        if isinstance(entry, Prose):
            paragraphs.extend(
                _paragraph(each) for each in entry.paragraphs if each.text.strip()
            )
            continue
        number, annotation, node, options = entry
        paragraphs.append(rf"**\#{number}:**")
        if annotation is not None:
            paragraphs.append(escaped(annotation))
        if node.kind is Kind.STRING:
            paragraphs.append(escaped(str(node.value)))
        else:
            paragraphs.append(f"$$\n{write_latex(node, options)}\n$$")
    return "\n\n".join(paragraphs) + "\n"


def escaped(text: str) -> str:
    """`text` as a paragraph that Markdown shows as it is."""
    text = _MARKUP.sub(r"\\\1", " ".join(text.split()))
    return _LEADING.sub(r"\1\\\2", text)


def _paragraph(paragraph: Paragraph) -> str:
    """A paragraph of prose in Markdown: a line of the paragraph per line, ended by a
    backslash where another follows, and its bold and italic text marked."""
    lines: list[list[str]] = [[]]
    for run in paragraph.runs:
        for at, line in enumerate(run.text.split("\n")):
            if at:
                lines.append([])
            core = " ".join(line.split())
            if not core:
                lines[-1].append(" " if line else "")
                continue
            marker = ("**" if run.style.bold else "") + ("*" if run.style.italic else "")
            text = _MARKUP.sub(r"\\\1", core)
            lead = " " if line[0].isspace() else ""
            trail = " " if line[-1].isspace() else ""
            lines[-1].append(f"{lead}{marker}{text}{marker[::-1]}{trail}")
    written = [" ".join("".join(line).split()) for line in lines]
    written = [line for line in written if line]
    if written:
        written[0] = _LEADING.sub(r"\1\\\2", written[0])
    bullet = "- " if paragraph.bullet else ""
    return bullet + "\\\n".join(written)
