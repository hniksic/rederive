"""Demonstrations: files that Transfer Demo steps through, a step per key.

A demonstration is a sequence of moves, each appending something to the history. A move
that computes ends a step: the app shows the result and waits for a key, while the menu
band shows the step's comment. `Session.next_step` makes the moves up to the next
computation and returns it for the app to run; the moves after the last computation are
made when the demonstration is stepped past it, so no text of the file is lost.

A script (`.dmo`) is a math file whose comments are text for the reader. Derive 6.10
runs one with File > Load > Demo File this way: each expression is authored and
simplified, and the `;` lines since the expression before it are shown together on the
status line, joined by a space, a bare `;` adding nothing. A line that is only a
string is no comment: it becomes an entry of its own, which is not simplified and has
no step of its own, but is appended with the expression after it.

A plot gallery, Derive for DOS's PLOT2D.MTH and the like, is a math file of captions,
each a string line, and expressions: each expression is plotted, with the caption, or
the `;` line above it, on the band.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rederive.model import worksheet
from rederive.model.prose import readable
from rederive.syntax import Source, source_lines
from rederive.syntax.source import string_text


class Action(StrEnum):
    """What a step does with the expression it computes."""

    SIMPLIFY = "Simplify"
    APPROXIMATE = "Approximate"
    PLOT = "Plot"


@dataclass(frozen=True)
class Shown:
    """An expression appended without being computed: a string line of a script."""

    text: str


@dataclass(frozen=True)
class Computed:
    """An expression appended and then computed by `action`, while the band shows
    `comment`."""

    text: str
    comment: str = ""
    action: Action = Action.SIMPLIFY


Move = Shown | Computed


@dataclass(frozen=True)
class Computation:
    """What a step computes: `action` applied to the expression `request` names."""

    request: str
    action: Action


@dataclass
class Demonstration:
    """A demonstration in progress, the one object the app steps through.

    End runs the remaining steps without waiting, stopping at the last computation, and
    Esc pauses; `at` lets naming the same file again resume rather than restart it.
    """

    path: Path
    moves: tuple[Move, ...]
    #: What a step does with its expression: Simplify, or Plot for a gallery.
    action: Action = Action.SIMPLIFY
    #: The next move to make.
    at: int = 0
    #: Whether End was pressed, so that steps run without waiting until the last.
    running: bool = False
    #: The comment of the step last made, shown on the menu band.
    comment: str = ""

    @property
    def plotting(self) -> bool:
        """Whether a step is drawn rather than simplified."""
        return self.action is Action.PLOT

    @property
    def done(self) -> bool:
        """Whether every move has been made."""
        return self.at >= len(self.moves)

    @property
    def ahead(self) -> bool:
        """Whether a move that computes remains."""
        return any(isinstance(move, Computed) for move in self.moves[self.at :])


def script(text: str, action: Action = Action.SIMPLIFY) -> tuple[Move, ...]:
    """The moves of a script, or of a gallery if `action` is Plot.

    A demonstration is read as a math file is (`Source.from_file`), and a comment is
    shown as prose is (`readable`), so the pi Derive 6 writes in one shows as `π`.

    In a gallery, a string line is the caption of the expression below it, and a step
    has the caption or, in its place, the `;` line just above the expression.

    Takes text rather than a path so a downloaded demonstration can run without being
    saved first.
    """
    source = Source.from_file(text)
    moves: list[Move] = []
    comments: list[str] = []
    caption = ""
    for start, stop in source_lines(source):
        line = source.text[start:stop].strip()
        if action is Action.PLOT:
            if worksheet.string_line(line):
                caption = string_text(line[1:-1]).strip()
                continue
            comment = readable(source.annotations.get(start) or caption)
            moves.append(Computed(line, comment, action))
            caption = ""
            continue
        comments += source.comments.get(start, ())
        if worksheet.string_line(line):
            moves.append(Shown(line))
            continue
        comment = " ".join(readable(each) for each in comments if each)
        moves.append(Computed(line, comment, action))
        comments = []
    return tuple(moves)
