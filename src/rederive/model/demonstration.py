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

A Derive for Windows worksheet (`.dfw`) is a document its reader works through by hand,
which Derive has no way to run. It is stepped through here, showing Rederive's own
answers: its state block is restored first, as loading it does, then its objects are
appended in order, a text as prose. An expression Derive computed from one before it,
annotated `Simp(#n)` or `Approx(#n)` (or `Simp(#n')`, from part of #n), or `Simp(User)`
after a typed #n, is Derive's saved answer: it is replaced by Rederive's Simplify or
Approximate of #n, computed where the saved answer stood. Every other expression is
appended as it is, since there is nothing to compute it from. A worksheet without such
a saved answer, as tutorials that only tell the reader what to do are, has every
expression that computes something computed by the demonstration's own action instead.
There is no comment: the worksheet's text is on screen.

A worksheet may also be a long manual with plots in it. A `Pick` names one of its
expressions, and a demonstration given picks shows only those, in the order given, each
computed by its action under the pick's caption. What such an expression calls is often
defined only in the state block, which isn't shown, so a pick also names the definitions
to show before it (see `picked_moves`), and may have a note, a text that explains it
and stays on screen with it. A 3D plot that reads only from one side, as the
worksheet's reader would have turned it to, has a pick that says where it is looked at
from; a 2D plot that the default framing would cut off, one that says what part of the
plane it shows; and a plot that means something only over another, as a shaded region
of a Venn diagram does over its circles, one that says it is drawn over the picture.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from rederive.model import dfw, worksheet
from rederive.model.prose import Prose, readable, typed_paragraphs
from rederive.plot.protocol import Camera, Frame
from rederive.syntax import Source, source_lines
from rederive.syntax.source import string_text

if TYPE_CHECKING:
    from rederive.model.session import LoadReport


class Action(StrEnum):
    """What a step does with the expression it computes."""

    SIMPLIFY = "Simplify"
    APPROXIMATE = "Approximate"
    PLOT = "Plot"


@dataclass(frozen=True)
class Pick:
    """An expression of a worksheet to show: its `number` there, the `caption` the menu
    band has while it is shown, the names whose definitions are shown before it, the
    ones used by others first, the `camera` its 3D plot is looked at from, if not from
    where the window's camera stands, the `frame` its 2D plot is shown in, if not the
    window's, whether its plot is drawn `over` the picture rather than in place of it
    (for these three, see `Add`), and a `note` that explains it.

    The note is a text appended before the definitions, which it introduces, a paragraph
    per line, as typed on the Author line (see `prose.typed_paragraphs`). Unlike the
    caption, which the band shows only until the next step, it stays on screen with the
    expression and the plot."""

    number: int
    caption: str = ""
    definitions: tuple[str, ...] = ()
    camera: Camera | None = None
    note: str = ""
    frame: Frame | None = None
    over: bool = False


@dataclass(frozen=True)
class Defined:
    """A definition from a worksheet's state block, shown to explain the expression after
    it."""

    text: str


@dataclass(frozen=True)
class Shown:
    """An expression appended without being computed: a string line of a script, or an
    expression of a worksheet, with its `annotation` and its `number` there."""

    text: str
    annotation: str | None = None
    number: int | None = None


@dataclass(frozen=True)
class Computed:
    """An expression appended and then computed by `action`, while the band shows
    `comment`; of a worksheet, with its `annotation` and its `number` there. A plot is
    looked at from `camera` and shown in `frame`, if it has them, and drawn `over` the
    picture if it says."""

    text: str
    comment: str = ""
    action: Action = Action.SIMPLIFY
    annotation: str | None = None
    number: int | None = None
    camera: Camera | None = None
    frame: Frame | None = None
    over: bool = False


@dataclass(frozen=True)
class Recomputed:
    """Derive's saved answer in a worksheet, `saved`, replaced by `action` applied to the
    expression numbered `source` there.

    `saved` is appended as it is if that expression could not be read."""

    source: int
    action: Action
    saved: dfw.Expression


Move = Defined | Shown | Computed | Recomputed | dfw.Text


@dataclass(frozen=True)
class Computation:
    """What a step computes: `action` applied to the expression `request` names.

    `replaces` is the number in the worksheet of the saved answer the result replaces,
    if any, so that an annotation naming that answer names the result instead. `camera`
    is where a plot is looked at from and `frame` what part of the plane it shows, if
    its move says, and `over` whether it is drawn over the picture.
    """

    request: str
    action: Action
    replaces: int | None = None
    camera: Camera | None = None
    frame: Frame | None = None
    over: bool = False


@dataclass
class Demonstration:
    """A demonstration in progress, the one object the app steps through.

    End runs the remaining steps without waiting, stopping at the last computation, and
    Esc pauses; `at` lets asking for the same demonstration again (see `repeats`) resume
    rather than restart it.
    """

    path: Path
    moves: tuple[Move, ...]
    #: What the file held that could not be taken as it was, in the words of Load.
    report: LoadReport
    #: What a step does with its expression, unless a saved answer says: Simplify,
    #: Approximate if asked for, or Plot for a gallery.
    action: Action = Action.SIMPLIFY
    #: The picks it was started with, if it shows only those of a worksheet.
    picks: tuple[Pick, ...] = ()
    #: Whether a line is read as typed on the Author line, as a script's is, rather than
    #: as loading reads a worksheet's.
    typed: bool = True
    #: The next move to make.
    at: int = 0
    #: Whether End was pressed, so that steps run without waiting until the last.
    running: bool = False
    #: The comment of the step last made, shown on the menu band.
    comment: str = ""
    #: The computation of the step last made, while its text is still being read and it
    #: has not been run.
    pending: Computation | None = None
    #: The number in the history of each expression of a worksheet appended so far, by
    #: its number in the worksheet; a saved answer's is that of the result replacing it.
    renamed: dict[int, int] = field(default_factory=dict)
    #: The numbers in the worksheet of the expressions kept as strings, unreadable.
    kept: set[int] = field(default_factory=set)

    @property
    def plotting(self) -> bool:
        """Whether a step is drawn rather than simplified."""
        return self.action is Action.PLOT

    def repeats(self, path: Path, action: Action, picks: Sequence[Pick]) -> bool:
        """Whether the file `path`, run with `action` and `picks`, is this demonstration.

        The same file can be run in more than one way: a worksheet as a whole, or as a
        gallery of its picked plots.
        """
        return (self.path, self.action, self.picks) == (path, action, tuple(picks))

    @property
    def done(self) -> bool:
        """Whether every move has been made."""
        return self.at >= len(self.moves)

    @property
    def ahead(self) -> bool:
        """Whether a move that computes remains."""
        return any(
            isinstance(move, (Computed, Recomputed)) for move in self.moves[self.at :]
        )


def script(text: str, action: Action = Action.SIMPLIFY) -> tuple[Move, ...]:
    """The moves of a script, or of a gallery if `action` is Plot.

    A demonstration is read as a math file is (`Source.from_file`), and a comment is
    shown as prose is (`readable`), so the pi Derive 6 writes in one shows as `π`.

    In a gallery, a string line is the caption of the expression below it, and a step
    has the caption or, in its place, the `;` line just above the expression.

    A hidden definition (see `worksheet`) is no move: the session makes it before the
    first step (see `hidden`).

    Takes text rather than a path so a downloaded demonstration can run without being
    saved first.
    """
    source = Source.from_file(text)
    moves: list[Move] = []
    comments: list[str] = []
    caption = ""
    for start, stop in source_lines(source):
        if source.annotations.get(start) == worksheet.HIDDEN:
            continue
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


def hidden(text: str) -> list[str]:
    """The lines of a script that are hidden definitions, which are no moves of it."""
    source = Source.from_file(text)
    return [
        source.text[start:stop].strip()
        for start, stop in source_lines(source)
        if source.annotations.get(start) == worksheet.HIDDEN
    ]


#: Derive's annotation of an answer computed from an expression of the worksheet, or
#: from part of it: the command, and the expression's number.
_DERIVED = re.compile(r"\s*(Simp|Approx)\(#(\d+)'?\)\s*")

#: Derive's annotation of an answer it computed from the expression typed just before it,
#: which names that expression by the word for a typed one rather than by its number,
#: sometimes with a digit or a prime: `Simp(User)`, `Approx(User)`, `Simp(User3)`.
_FROM_TYPED = re.compile(r"\s*(Simp|Approx)\(([^\W\d_]+)\d*'?\)\s*")

#: The action of each command `_DERIVED` and `_FROM_TYPED` name.
_ACTIONS = {"Simp": Action.SIMPLIFY, "Approx": Action.APPROXIMATE}


def _possible_source(previous: dfw.Expression, saved: dfw.Expression) -> bool:
    """Could the typed line before an unnumbered answer be its source?

    The original input may have been deleted. In poly_roots.dfw several
    Approx(User) answers now follow a NotationDigits setting. Recomputing
    that line in their place loses the roots. A definition simplified or
    approximated still defines the same name.
    """
    if worksheet.string_line(previous.text) or dfw.setting_of(previous.text):
        return False
    defined = _DEFINED.match(previous.text)
    if defined is None:
        return True
    result = _DEFINED.match(saved.text)
    return result is not None and result[1] == defined[1]


def worksheet_moves(
    sheet: dfw.Worksheet, computes: Callable[[str], bool], action: Action
) -> tuple[Move, ...]:
    """The moves of a worksheet, whose saved answers are recomputed, or else whose
    expressions are computed by `action` where `computes` says that they compute
    something.

    A saved answer is recomputed only from an expression before it, the one its
    annotation names; one naming an expression that is missing, or comes later, is
    appended as it is. An answer annotated as computed from a typed expression,
    `Simp(User)`, is one of the expression just before it, text aside, as it is in Derive
    6's worksheets, and is appended as it is if that expression was not typed
    or could not have produced the answer (see `_possible_source`). Where
    saved answers are recomputed, an expression that has none is not computed: it is a
    definition or a step of setup the worksheet's author never simplified, and
    simplifying a definition can change it.
    """
    derived: dict[int, tuple[int, Action]] = {}
    orphaned = False
    seen: set[int] = set()
    previous: dfw.Expression | None = None
    for index, found in enumerate(sheet.objects):
        if not isinstance(found, dfw.Expression):
            continue
        named = _DERIVED.fullmatch(found.annotation)
        if named is not None and int(named.group(2)) in seen:
            derived[index] = (int(named.group(2)), _ACTIONS[named.group(1)])
        typed = _FROM_TYPED.fullmatch(found.annotation)
        if (
            typed is not None
            and dfw.typed(typed.group(2))
            and previous is not None
            and previous.typed
        ):
            if _possible_source(previous, found):
                derived[index] = (previous.number, _ACTIONS[typed.group(1)])
            else:
                orphaned = True
        seen.add(found.number)
        previous = found
    moves: list[Move] = []
    for index, found in enumerate(sheet.objects):
        if isinstance(found, dfw.Text):
            moves.append(found)
        elif index in derived:
            moves.append(Recomputed(*derived[index], found))
        elif not derived and not orphaned and computes(found.text):
            moves.append(
                Computed(
                    found.text,
                    action=action,
                    annotation=found.annotation,
                    number=found.number,
                )
            )
        else:
            moves.append(Shown(found.text, found.annotation, found.number))
    return tuple(moves)


def picked_moves(
    sheet: dfw.Worksheet, picks: Sequence[Pick], action: Action
) -> tuple[Move, ...]:
    """The moves that show only `picks` of a worksheet, each computed by `action`.

    A pick's note is appended first, as a text of the worksheet is, then the definitions
    it names, taken from the state block, each once, and then its expression. Nothing
    else of the worksheet is appended, and every other definition is in force without
    being shown, as the state block, restored before the first step, defines every name
    the worksheet does. An expression or a definition the worksheet doesn't have is
    passed over, and a pick whose expression it doesn't have with its note.
    """
    numbered = {
        found.number: found
        for found in sheet.objects
        if isinstance(found, dfw.Expression)
    }
    defined = {
        head.group(1): line
        for line in sheet.state
        if line is not None and (head := _DEFINED.match(line)) is not None
    }
    moves: list[Move] = []
    for pick in picks:
        found = numbered.get(pick.number)
        if found is None:
            continue
        if pick.note:
            moves.append(dfw.Text(Prose(typed_paragraphs(pick.note))))
        for name in pick.definitions:
            line = defined.pop(name, None)
            if line is not None:
                moves.append(Defined(line))
        moves.append(
            Computed(
                found.text,
                pick.caption,
                action,
                found.annotation,
                found.number,
                pick.camera,
                pick.frame,
                pick.over,
            )
        )
    return tuple(moves)


#: The name a line of the state block defines, before its parameters if it has any.
_DEFINED = re.compile(r"\s*(\w+)\s*(?:\([^()]*\)\s*)?:=")
