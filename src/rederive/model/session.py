"""The Algebra session: the numbered history and the selection within it.

Pure Python, with no Textual and no key names. The UI translates key presses into calls
on `Session` and paints the result; it never calls the math engine itself.

The engine is the one thing a session takes from outside. The five calls that can be
expensive go through `runner` and are awaited, so the program can keep drawing while one
runs; what does the waiting differs by platform (a thread on the desktop, an event on a
web page). Everything else is cheap and goes to `engine.client`, which holds no
mathematics, so the app process can draw a worksheet without importing sympy. Commands
that compute are coroutines; all other commands are ordinary calls.

An answer is appended only after its call returns, so a call that fails or is aborted
leaves the worksheet unchanged.

The session owns the parse state (so `InputMode`, `CaseMode` and definitions carry to
later lines), the settings (which an authored `Name := Value` writes to, like an Options
dialog does), and each entry's render, made once when the entry is authored. It also
owns the values, function bodies and variable domains the lines define, since every
engine command needs them. `Session.context` bundles those with the settings for the
engine.

The Declare commands are thin: each writes the expression the user could have typed and
authors it, as the original does, so there is only one path into the symbol table.

Renders are never remade. Changing the times operator or display format affects only
later expressions; entries already on screen keep the look they had when entered, as in
the original. An entry edited in place (see `edit`) is entered anew, and is drawn as
one entered now.

Entries leave the history only through `remove`, which keeps them in `removed` for
`unremove`. Any engine command empties that buffer; `move_block` only rearranges, so it
leaves the buffer alone.

Manage commands that need no engine live here too: `renumber` restores label sequence
after removing and unremoving, `annotate` edits an entry's origin, and `order_list`
reads the variable order list, which the engine receives through the context.

`substitute` does need the engine. It always works on the whole entry, however little is
highlighted, because the substitution happens inside the entry and there is no part to
splice an answer back into.

`solve` bypasses `_command`, because `_command` appends exactly one entry while soLve
appends one per solution (possibly none). Like Substitute it works on the whole entry.
It also owns `arbitrary`, the counter for `@k` values, which advances past every one
that reaches the worksheet and never goes back, except with an undo that takes the
entries holding them away, and `integers`, the counter for the arbitrary integers `@n1`,
`@n2`, ..., which works the same way.

Undo and redo return the whole session, settings included, to how a command found it
or left it; see `rederive.model.undo`. Which file it is saved to is not part of that.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from rederive import library, platform
from rederive.display import DisplayOptions, Layout, Region, render
from rederive.display.prose import MARGIN, ProseLayout, lay_out

# Only the client half of the engine is imported, under the name `engine`, so that an
# accidental `engine.simplify` fails to resolve. The one place that needs the computing
# half imports it separately, in `_computing_here`.
from rederive.engine import client as engine
from rederive.engine.replacing import same_expression
from rederive.model import (
    data,
    demonstration,
    dfw,
    markdown,
    pdf,
    printout,
    state,
    worksheet,
)
from rederive.model.demonstration import (
    Action,
    Computation,
    Computed,
    Defined,
    Demonstration,
    Pick,
    Recomputed,
)
from rederive.model.expr import VARIADIC, Kind, Node, parameter_names, variable_key
from rederive.model.prose import Paragraph, Prose, trimmed, typed, typed_paragraphs
from rederive.model.settings import DEFAULTS, FIELDS, PLOT_PREFERENCES, Settings
from rederive.model.undo import Snapshot
from rederive.syntax import (
    PARSING_SETTINGS,
    ClearWhat,
    Declaration,
    DeriveSyntaxError,
    DomainDeclaration,
    FunctionDeclaration,
    InputMode,
    Language,
    ParseResult,
    ParseState,
    SettingDeclaration,
    Source,
    VariableDeclaration,
    is_name,
    parse_expression,
    reserved,
    source_lines,
    write_expression,
    write_source,
    written,
)
from rederive.syntax.layout import laid_out
from rederive.syntax.names import PRIME_MARK, SETTINGS, YIELDING_FUNCTIONS
from rederive.syntax.state import NameBinding, fold

#: A route into an entry's selection tree: indices into `Region.children`,
#: empty for the whole expression.
Route = tuple[int, ...]
Rect = tuple[int, int, int, int]

#: What the status line says about a line the user wrote.
AUTHORED = "User"

#: How a declaration spells the domain operator and an infinite bound. The parser reads
#: either spelling; these are the ones the original writes.
DOMAIN_OPERATOR = ":ε"
INFINITY = "∞"

#: The name behind that glyph, as a tree carries it.
_INFINITE = "inf"

#: The Declare Variable menu's word for a variable declared without a domain, and the
#: interval menu's two words for intervals without a name of their own.
VALUE = "Value"
ALL = "All"
INTERVAL = "Interval"

#: What the first save of a worksheet read with plots or embedded objects says.
UNSAVED_OBJECTS = "plots and embedded objects are not saved"

#: A reference to a numbered entry, in an expression or an annotation like `Simp(#3)`.
LABEL = re.compile(r"#(\d+)")

#: An arbitrary value, as written by soLve or by Simplify of an authored `SOLVE`. The
#: session scans every entry for these so its counter never reuses one.
ARBITRARY = re.compile(r"@(\d+)")

#: An arbitrary integer, as written by soLve for a family of solutions, which the
#: session scans for in the same way.
INTEGER = re.compile(r"@n(\d+)")

#: What reading a line of a file may raise when the line can't be read. Besides syntax
#: errors, among them nesting too deep, that is running out of stack on what follows,
#: such as drawing the expression, where a platform gives less of it.
UNREADABLE = (DeriveSyntaxError, RecursionError)

#: Maps a label number to its replacement, or to None to leave it unchanged.
Rename = Callable[[int], int | None]

#: One engine command. All take the same three arguments and return an awaitable
#: answer, so `_command` can run any of them without knowing which.
Command = Callable[[Node, "engine.Context", ParseState], Awaitable["engine.Result"]]


class Unfactored(Exception):
    """Factor was asked for a matrix amount and made no product of matrices; the message
    says why. Nothing was appended, and nothing the command's programs did was done."""


class Uneditable(Exception):
    """What is highlighted can't be edited in place; the message says why."""


#: Why an edit can't start: nothing is highlighted, or the expression's text reads as
#: something else under the current settings (see `Session._reading`).
NOTHING_TO_EDIT = "No expression to edit"
UNREADABLE_ENTRY = "Expression #{number} reads differently under the current settings"


class Runner(Protocol):
    """The engine calls that can be expensive.

    Everything else the session asks the engine (is a tree a quotient, what is its main
    variable, how is it written) is a cheap tree walk and stays a direct call. These
    five convert to sympy, and conversion alone can hang: `10^10^10` never finishes
    being built.

    They are awaited so the session needn't care where the waiting happens.
    `remote.RemoteEngine` runs each in a thread blocking on a pipe to a child process,
    which is what makes Esc work in the app; `_Here` computes in-process, for tests and
    direct callers; and an implementation without threads or processes can resolve
    them from an event.

    `progress`, if set, is called with each text a running command's `DISPLAY` or
    `WRITE` shows, as it shows it, and whether it is a `DISPLAY`'s. A runner that
    computes on a thread calls it from that thread.
    """

    progress: Callable[[str, bool], None] | None

    async def simplify(
        self, node: Node, context: engine.Context, state: ParseState | None = ...
    ) -> engine.Result: ...

    async def factor(
        self,
        node: Node,
        context: engine.Context,
        amount: engine.Amount = ...,
        variables: Sequence[str] = ...,
    ) -> engine.Result: ...

    async def expand(
        self,
        node: Node,
        context: engine.Context,
        amount: engine.Amount = ...,
        variables: Sequence[str] = ...,
    ) -> engine.Result: ...

    async def solve(
        self,
        node: Node,
        context: engine.Context,
        variables: Sequence[str] = ...,
        bounds: tuple[Node, Node] | None = ...,
    ) -> tuple[engine.Result, ...]: ...

    async def expression_variables(
        self, node: Node, context: engine.Context | None = ..., written: bool = ...
    ) -> tuple[str, ...]: ...

    async def relation_of(
        self, node: Node, context: engine.Context | None = ...
    ) -> str | None: ...

    async def plot_form(
        self,
        node: Node,
        context: engine.Context,
        state: ParseState | None = ...,
    ) -> engine.PlotForm: ...


class _Here:
    """The engine computing in this process, behind the five awaitable calls.

    These coroutines never suspend, so a session computing this way cannot be aborted:
    there is no moment for an Esc to arrive. That is why the app uses a proxy instead.
    """

    def __init__(self, computing: Any) -> None:
        self._engine = computing
        self.progress: Callable[[str, bool], None] | None = None

    async def simplify(
        self, node: Node, context: engine.Context, state: ParseState | None = None
    ) -> engine.Result:
        with _counted_steps(), engine.reporting(self.progress):
            return self._engine.simplify(node, context, state)

    async def factor(
        self,
        node: Node,
        context: engine.Context,
        amount: engine.Amount = engine.Amount.RATIONAL,
        variables: Sequence[str] = (),
    ) -> engine.Result:
        with _counted_steps():
            return self._engine.factor(node, context, amount, variables)

    async def expand(
        self,
        node: Node,
        context: engine.Context,
        amount: engine.Amount = engine.Amount.RATIONAL,
        variables: Sequence[str] = (),
    ) -> engine.Result:
        with _counted_steps():
            return self._engine.expand(node, context, amount, variables)

    async def solve(
        self,
        node: Node,
        context: engine.Context,
        variables: Sequence[str] = (),
        bounds: tuple[Node, Node] | None = None,
    ) -> tuple[engine.Result, ...]:
        with _counted_steps():
            return self._engine.solve(node, context, variables, bounds)

    async def expression_variables(
        self, node: Node, context: engine.Context | None = None, written: bool = False
    ) -> tuple[str, ...]:
        return self._engine.expression_variables(node, context, written)

    async def relation_of(
        self, node: Node, context: engine.Context | None = None
    ) -> str | None:
        return self._engine.relation_of(node, context)

    async def plot_form(
        self,
        node: Node,
        context: engine.Context,
        state: ParseState | None = None,
    ) -> engine.PlotForm:
        # The step limit needs no report: a simplification past it is given up for the
        # points.
        return self._engine.plot_form(node, context, state)


def _is_setting(node: Node) -> bool:
    """Whether `node` assigns a setting a value, or its default (`Name :=`)."""
    target = node.children[0]
    return (
        len(node.children) <= 2
        and target.kind is Kind.NAME
        and str(target.value) in SETTINGS
    )


#: The step limit of a session that computes in its own process (see
#: `Session.step_limit`). It is far above what any finishing program takes, since
#: generating and selecting over lists of ten thousand points or running a loop a
#: hundred thousand times are ordinary: it only ends a program that never would.
STEP_LIMIT = 10_000_000


@contextmanager
def _counted_steps() -> Iterator[None]:
    """Report a command that ran out of program steps as an engine failure, which the
    session and its callers handle like any other."""
    try:
        yield
    except engine.StepLimitExceeded as exceeded:
        raise engine.EngineStepLimit(str(exceeded)) from None


def _computing_here() -> Runner:
    """The in-process engine, for a session given no proxy.

    This is the only place the session layer imports the computing half, and it does
    so lazily, when a session is made rather than when this module is imported. That
    import pulls in sympy (some four hundred modules), which is why the app passes a
    `RemoteEngine` instead and its UI process never loads sympy. Tests and direct
    callers use this.

    `_Here` only wraps the module in awaitables; the module's own functions stay
    ordinary, since the worker process calls them directly.
    """
    from rederive.engine import computing

    return _Here(computing)


@dataclass(frozen=True)
class Bounds:
    """An interval as a declaration writes it: two bounds, each open or closed.

    The bounds are text, as held by a data entry field. The default is the whole real
    line, which is what the original's bounds screen starts with. An infinite bound is
    always open, since a variable cannot be declared infinite (manual section 4.10).
    """

    low: str = f"-{INFINITY}"
    high: str = INFINITY
    closed_low: bool = False
    closed_high: bool = False

    @property
    def text(self) -> str:
        """The interval in standard notation, as `(0, ∞)`."""
        opening = "[" if self.closed_low and not _is_infinite(self.low) else "("
        closing = "]" if self.closed_high and not _is_infinite(self.high) else ")"
        return f"{opening}{self.low}, {self.high}{closing}"


#: The bounds each interval menu word stands for. `All` is absent because the whole
#: line is written as no interval at all.
NAMED_INTERVALS: dict[str, Bounds] = {
    "Positive": Bounds("0", INFINITY),
    "Negative": Bounds(f"-{INFINITY}", "0"),
    "nonpoSitive": Bounds(f"-{INFINITY}", "0", closed_high=True),
    "nonneGative": Bounds("0", INFINITY, closed_low=True),
}


@dataclass(frozen=True)
class Entry:
    """One numbered line of the history: what was authored, and how it looks.

    `text` is the expression in author notation, written back from its tree rather than
    as typed: `x (x + 1)` is held as `x*(x+1)` and `(NOT p) OR (q AND r)` as
    `NOT p OR q AND r`. `node`'s spans index this text, so a subexpression can be
    extracted and spliced back. What the user sees is `layout`, drawn from the same tree.

    `annotation` is the entry's origin, as shown in the status line: `User` for an
    authored line, `Simp(#3)` for a Simplify of entry 3, and `Simp(#3')` when only the
    highlighted part of entry 3 was simplified.
    """

    number: int
    text: str
    node: Node
    layout: Layout
    annotation: str = AUTHORED
    exact: Node | None = None
    """The exact value behind the line, when its numbers show less than all of it; None
    when the line is all there is.

    An answer shows its decimals only to `NotationDigits` digits: one third simplified
    under Decimal notation, or approximated, shows as `0.3333333333`, and `2.75!`
    approximated as `4.422988410`. The line keeps the value the command computed, and
    later commands compute with it, as in Derive 6. Derive 6.10 shows this whatever the
    notation and whichever command made the answer:

    * `3·#n`, for #n one third shown as `0.3333333333`, simplifies to 1, not to
      `0.9999999999`, both for one third approximated under Rational notation and for
      one third simplified under Decimal notation.
    * `#n - 4.42298841`, for #n `2.75!` approximated and shown as `4.422988410`, is not
      0, under Rational notation and under Decimal. Derive answers 1147/3313300000000,
      the distance from 4.42298841 to the rational 1172375/265064 its approximation
      is; Rederive's rational differs (see `engine.approximation`), and so does its
      residue.
    * A line naming #n shows #n's decimals and computes with its value: the line above
      reads `4.422988410 - 4.42298841`, and `3·#n` reads `3·0.3333333333`. So does
      Rederive (see `_entering`).

    The value is also what the line draws: its numerals show the value's own digits,
    and a trailing zero among them is drawn, as Derive draws `4.422988410`, its tenth
    digit being 0 (see `DisplayOptions.computed`). Where no value stands behind a
    numeral, the numeral is the number it spells and its trailing zeros are redundant:
    Derive 6.10 draws a typed `[2.50, 1.000000000, 4.422988410]` as `[2.5, 1,
    4.42298841]`, and holds it so, as its worksheet file shows. This is decided numeral
    by numeral: with #2 the approximation above, Derive draws a typed `[#2, 2.50,
    1.000000000, 4.422988410]` as `[4.422988410, 2.5, 1, 4.42298841]`, and `#2 + 2.50`
    as `4.422988410 + 2.5`. So a typed line is read with its numerals as the numbers
    they spell, while the tree a label stands for keeps the engine's spellings (see
    `_parse`).

    Only a reference carries the value. Calculus Differentiate on an answer shown as
    `4.422988410·x` makes a line Derive 6.10 draws `d/dx (4.42298841·x)`, whose
    derivative is 442298841/100000000: the line holds the decimals shown, with no value
    behind them, and Rederive's Calculus and Build lines do the same. F3 copies an
    answer's text, `4.422988410·x`, to the author line, where it is typed text.

    A worksheet file holds only what is shown, so the value does not survive a save.
    Derive 6.10 writes each line as text in both its formats, `4.422988410` and
    `3*(0.3333333333)` in a `.mth` file and the same strings in a `.dfw` file, which
    have no room for a rational. Read back, a line is the decimals it showed: Derive
    draws the loaded answer as `4.42298841`, even from a `.dfw` file, which keeps its
    `Approx(User)` annotation, and a line computed from it computes with the decimals.
    Rederive saves and reads back the same way, so `3·#n` gives 1 before a save and
    `0.9999999999` after. Writing the value instead would change the file Derive reads:
    1172375/265064 shows as that ratio under Rational notation. Computing with what is
    shown instead would lose what the command computed at every step that names an
    answer, and differ from Derive while the worksheet is open, which is where the
    work is done.

    None for a line typed or read from a file that names no entry with a value behind
    it, and for an answer whose text is its value, as one simplified under Rational
    notation.
    """
    digits: int | None = None
    """The significant digits the engine wrote the line's decimals to, for an answer;
    None for a line read from text, which draws its decimals to `NotationDigits`.

    An answer draws the digits it was written to (see `engine.Result.digits`). Derive 6
    answers `APPROX(1/3, 30)` with thirty threes and `APPROX(1/3, 100)` with a hundred,
    while `NotationDigits` stays 10 and `APPROX(1/3)` shows ten. Any other line draws
    its decimals to `NotationDigits`, as Derive 6 draws a typed numeral of a hundred
    threes as `0.3333333333`, and `3·#n`, for #n the thirty threes, as
    `3·0.3333333333`. A line that is only text is drawn so too: an answer saved and
    read back, or edited (see `exact`).
    """

    @property
    def value(self) -> Node:
        """The tree a later command computes with."""
        return self.node if self.exact is None else self.exact

    @property
    def height(self) -> int:
        return self.layout.height

    def rows(self, width: int) -> int:
        """How many rows the entry takes on a pane `width` columns wide."""
        return self.layout.height


@dataclass(frozen=True)
class Note:
    """An entry of prose: a text object of a Derive for Windows worksheet, or the text
    a math file holds as one.

    It has no number, as in Derive, so the expressions around it are numbered as if it
    weren't there, and no expression can name it. Nor does it have an annotation or a
    tree: no command computes with it. It is selected as a whole, and Remove, moVe and
    Unremove take it along with the expressions around it. The user writes one on the
    Author line (see `author_text`), and edits one in place (see `edit_text`).

    Prose wraps, so how it looks depends on the width of the pane: `layout` lays it out
    for one, in from its left edge by `MARGIN`, and keeps the layout for the next time.
    """

    prose: Prose
    _layouts: dict[int, ProseLayout] = field(
        default_factory=dict, compare=False, repr=False
    )

    def layout(self, width: int) -> ProseLayout:
        """The note on a pane `width` columns wide, past its margin."""
        laid = self._layouts.get(width)
        if laid is None:
            laid = self._layouts[width] = lay_out(self.prose, max(1, width - MARGIN))
        return laid

    def rows(self, width: int) -> int:
        """How many rows the note takes on a pane `width` columns wide."""
        return self.layout(width).height


#: What the history holds: expressions, numbered, and prose, which is not.
Item = Entry | Note


@dataclass(frozen=True)
class Editing:
    """An expression being edited in place: an entry, or the part of it highlighted
    when the edit started.

    The target is fixed then. The highlight moves on while the line is typed, so that
    other expressions can be copied onto it, and the edit still replaces what it
    started on.

    `path` leads to the part through the entry's tree, as indices of children; it is
    empty for the whole entry. Splicing keeps the edited text one operand where the part
    was, so the same path leads to it in the edited entry.

    `state` is what the line is read under: the session's, or a copy that reads the
    entry's text back as the entry (see `Session._reading`).
    """

    entry: Entry
    route: Route
    path: tuple[int, ...]
    state: ParseState = field(compare=False, repr=False)

    @property
    def whole(self) -> bool:
        return not self.path

    @property
    def part(self) -> Node:
        """The subexpression being edited, as the entry shows it."""
        return _at(self.entry.node, self.path)

    @property
    def text(self) -> str:
        """The text the line starts with, sliced from the entry's own."""
        if self.whole:
            return self.entry.text
        part = self.part
        return self.entry.text[part.start : part.end]


@dataclass(frozen=True)
class EditingText:
    """A text being edited in place: the one highlighted when the edit started.

    As with `Editing`, the target is fixed then, while the highlight moves on.
    """

    note: Note

    @property
    def text(self) -> str:
        """The text the line starts with: a row per paragraph, in the HTML subset."""
        return typed(self.note.prose)


#: The width a pane is taken to have where none is given, as for paging in a test.
WIDTH = 80


class Session:
    """The expression history plus the selection cursor over it.

    The selection is an entry index plus a route into that entry's render; an empty
    route selects the whole entry. Every navigation method returns whether the
    selection moved, so the UI can beep if not.

    Several whole entries can be highlighted at once (`extend`, `extend_to`, `toggle`,
    `select_all`), for Delete, Cut, Copy and Paste to act on together. `selected` stays
    the cursor, the one entry every other command acts on, and `extra` holds the rest.
    Setting `selected`, as every ordinary move of the highlight does, highlights that
    entry alone again.

    Navigation follows the render rather than the parse, because in the original you
    select what you see: `a + b - c` offers three terms, and `SIN(x + 1)` offers its
    argument but never its name.

    Stepping into a node returns to the operand last selected under it rather than the
    first one. Only one expression keeps that memory at a time; see `_preferred`.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        runner: Runner | None = None,
        step_limit: int | None = -1,
    ) -> None:
        self.settings = settings if settings is not None else Settings()
        #: Runs the five expensive engine calls. Defaults to in-process computation,
        #: which can't be interrupted; the app passes a proxy to a child process so
        #: computations can be aborted and their resource use capped.
        self.runner: Runner = runner if runner is not None else _computing_here()
        #: How many program steps a command may take, or None for no limit (see
        #: `engine.Context.step_limit`). By default a session computing in-process,
        #: which nothing can interrupt, has `STEP_LIMIT`, and one given a runner none.
        self.step_limit = (
            (STEP_LIMIT if runner is None else None) if step_limit == -1 else step_limit
        )
        self.state = ParseState()
        self.entries: list[Item] = []
        #: The end of a multiple selection that stays put while Shift moves the
        #: cursor, or None until a Shift key or click sets it.
        self.anchor: int | None = None
        #: The entries highlighted besides `selected`, by index. Only whole entries are
        #: highlighted together, so `route` is empty while this holds any.
        self.extra: frozenset[int] = frozenset()
        self.selected = None
        self.route = ()
        #: The operand last selected under each node of the explored expression, keyed
        #: by route; stepping in returns there. It belongs to `_preferred_owner` only,
        #: and stepping into another expression discards it.
        self._preferred: dict[Route, int] = {}
        self._preferred_owner: Entry | None = None
        #: The file this session was last saved to or read from, if any.
        self.file: Path | None = None
        #: The files that are this session's own, which a save replaces without asking:
        #: those it wrote, and the math files it loaded. Not every `file` is: a file
        #: merged, a data file, or the math file named after a Derive for Windows
        #: worksheet was never the worksheet's. See `owns`.
        self.owned: set[Path] = set()
        #: The file the history was last loaded or merged from, if any. A worksheet
        #: read from a binary file has no `file`, as it is saved elsewhere, but a `LOAD`
        #: in it still looks beside it.
        self.source: Path | None = None
        #: What the last Remove took out, for an Unremove to put back.
        self.removed: list[Item] = []
        #: Whether what `removed` holds was taken out by `delete_highlighted`, which
        #: renumbers, so that putting it back renumbers too.
        self.renumbered = False
        #: What the lines so far have defined, for the engine to substitute.
        self.assignments: dict[str, Node] = {}
        self.functions: dict[str, engine.Definition] = {}
        self.domains: dict[str, engine.Domain] = {}
        #: What each file a `LOAD` line loaded defined, by the file's name as the line
        #: writes it, so that a save knows those definitions are the line's.
        self.loaded: dict[str, _Definitions] = {}
        #: The variable order list `Manage Ordering` writes, most main first.
        self.order: tuple[str, ...] = engine.ORDER_LIST
        #: The next free `@k` for soLve's arbitrary values. It only increases, but for an
        #: undo: solving `x = x` three times gives `@1`, `@2` and `@3`.
        self.arbitrary = 1
        #: The next free number of an arbitrary integer `@n1`, kept as `arbitrary` is.
        self.integers = 1
        #: The state of `RANDOM`'s generator, which each draw steps; a session starts
        #: from the same state, so it draws reproducibly until seeded.
        self.random = engine.RANDOM_START
        self._next_number = 1
        #: Whether a file or a paste is being read, which is lexed in Word mode whatever
        #: its lines assign to `InputMode`; see `_in_word_mode`.
        self._reading_file = False
        #: The files being read, innermost last, as one loads another: a `LOAD` looks
        #: beside the innermost first, and loads none of them again.
        self._loading: list[Path] = []
        #: Whether the worksheet read last had plots or embedded objects, which a save
        #: says once that it leaves out.
        self._unsaved_objects = False
        #: What the last command has to say on the message line beyond its answer: the
        #: last text a program's `WRITE` wrote, or what a `LOAD` could not find or
        #: take. The app takes it with `take_notice`.
        self.notice: str | None = None
        #: The files a `LOAD` could not find, since the app last took them with
        #: `take_unfound`; a browser tab says how to supply them.
        self.unfound: list[str] = []
        self.settings.watch(self._settings_changed)
        self._settings_changed(PARSING_SETTINGS)

    def copy(self) -> "Session":
        """A copy of this session, for the new half of a split window.

        The copies share the settings, which are global rather than per-window, and the
        runner. Everything else is copied, so the histories diverge from here on, down
        to label numbers.

        Entries themselves are shared, which is safe because they are never mutated
        (annotating replaces the entry in the list).
        """
        other = Session(self.settings, self.runner, self.step_limit)
        other.state = _copied(self.state)
        other.entries = list(self.entries)
        other.selected = self.selected
        other.route = self.route
        other.anchor = self.anchor
        other.extra = self.extra
        other.file = self.file
        other.owned = set(self.owned)
        other.source = self.source
        other.removed = list(self.removed)
        other.renumbered = self.renumbered
        other.assignments = dict(self.assignments)
        other.functions = dict(self.functions)
        other.domains = dict(self.domains)
        other.loaded = dict(self.loaded)
        other.order = self.order
        other.arbitrary = self.arbitrary
        other.integers = self.integers
        other.random = self.random
        other._next_number = self._next_number
        return other

    def discard(self) -> None:
        """Unsubscribe from the settings; called when the session's window closes.

        A session mirrors three settings into its parse state and stays subscribed until
        then.
        """
        self.settings.unwatch(self._settings_changed)

    # -- undoing -----------------------------------------------------------

    def snapshot(self) -> Snapshot:
        """The state an undo would return to, as of now (see `rederive.model.undo`).

        `file`, `source` and `owned` are left out, as are the messages waiting to be
        taken and the memory of the operand last selected.
        """
        return Snapshot(
            entries=tuple(self.entries),
            removed=tuple(self.removed),
            renumbered=self.renumbered,
            state=_copied(self.state),
            assignments=dict(self.assignments),
            functions=dict(self.functions),
            domains=dict(self.domains),
            loaded=dict(self.loaded),
            order=self.order,
            arbitrary=self.arbitrary,
            integers=self.integers,
            random=self.random,
            next_number=self._next_number,
            unsaved_objects=self._unsaved_objects,
            settings={
                setting: value
                for setting, value in self.settings.values().items()
                if setting not in PLOT_PREFERENCES
            },
            selected=self.selected,
            route=self.route,
            anchor=self.anchor,
            extra=self.extra,
        )

    def return_to(self, snapshot: Snapshot) -> None:
        """Put back `snapshot`, settings included (see `rederive.model.undo`).

        The settings go back through `Settings`, so every watcher hears of them as of
        any change: the other sessions mirror them into their parse states, and the
        screen repaints for a color. The snapshot holds the notation with the precision,
        so the precision brings no notation of its own. Entries keep the renders they
        were made with, as they do when a display setting changes, so a restored entry
        looks as it did.
        """
        self.entries = list(snapshot.entries)
        self.removed = list(snapshot.removed)
        self.renumbered = snapshot.renumbered
        self.state = _copied(snapshot.state)
        self.assignments = dict(snapshot.assignments)
        self.functions = dict(snapshot.functions)
        self.domains = dict(snapshot.domains)
        self.loaded = dict(snapshot.loaded)
        self.order = snapshot.order
        self.arbitrary = snapshot.arbitrary
        self.integers = snapshot.integers
        self.random = snapshot.random
        self._next_number = snapshot.next_number
        self._unsaved_objects = snapshot.unsaved_objects
        self.selected = snapshot.selected
        self.route = snapshot.route
        self.anchor = snapshot.anchor
        self.extra = snapshot.extra
        self.settings.apply(snapshot.settings)

    # -- authoring ---------------------------------------------------------

    def author(self, text: str) -> Entry:
        """Parse `text`, append it as a new entry, and select it as a whole.

        Raises `DeriveSyntaxError` and appends nothing if the line doesn't parse. Nothing
        is simplified: an expression is inert until the user acts on it (R-HIST1), and
        label numbers only increase (R-HIST2).

        The entry shows the parsed expression rather than the typed spelling; see
        `_redrawn`.

        Declarations take effect before the line is drawn, so a typed
        `DisplayFormat := Compressed` prints itself compressed, as in the original.

        A line with a trailing `=` is entered as its `showvalue` parse, uncomputed. To
        compute the value, use the `show_value` command.
        """
        result, exact = self._authored(text)
        return self._append(result.source.text, result.node, AUTHORED, exact)

    def author_text(self, text: str) -> Note | None:
        """Append `text`, typed on the Author line, as an entry of prose, and select it.

        Each row of `text` is a paragraph, in the HTML subset (see
        `rederive.model.prose`). Empty paragraphs at either end are dropped, and if no
        text is left, nothing is appended and this returns None.
        """
        found = trimmed(typed_paragraphs(text))
        return None if found is None else self._note(found)

    def _authored(
        self, text: str, state: ParseState | None = None
    ) -> tuple[ParseResult, Node | None]:
        """Parse `text` as an author line, and apply what the line declares.

        This is all of authoring except the append, shared so that a line with a trailing
        `=` declares and defines exactly what it would without it, and an edited line
        what it would as a new one. It also returns the line's exact value (see
        `_entering`).

        `state` reads the line in place of the session's own, as an edited line is read
        (see `Editing`); what the line declares goes to the session's.
        """
        result, exact = self._entering(text, state)
        result = self._redrawn(result, state)
        performed = _on_input(result.node, result.declarations)
        self._refuse_invalid_settings(result.node)
        for declaration in performed:
            self.declare(declaration)
        self._define(result.node if exact is None else exact, result.declarations)
        report = self._perform_loads(result.node)
        if report:
            self.notice = str(report)
        return result, exact

    def _parse(
        self, text: str, shown: bool = False, state: ParseState | None = None
    ) -> ParseResult:
        """`text` parsed, each `#3` in it replaced by expression 3: its exact value, or
        with `shown`, what it shows (see `Entry.exact`). `state` reads it in place of
        the session's own.

        `text` is typed, or read from a file, so its own numerals are the numbers they
        spell, `2.50` read as `2.5`, while expression 3 keeps its spellings.
        """

        def entries(number: int) -> Node | None:
            entry = self.numbered(number)
            return None if entry is None else entry.node if shown else entry.value

        state = self.state if state is None else state
        return parse_expression(text, state, entries, typed=True)

    def _entering(
        self, text: str, state: ParseState | None = None
    ) -> tuple[ParseResult, Node | None]:
        """`text` parsed as a line to enter, and its exact value, or None if that is the
        same.

        As in Derive, the line shows what the entries it names show, and computes with
        their exact values: in Decimal notation, `3*#3` where #3 shows `0.333333` shows
        `3*0.333333`, and simplifies to 1.
        """
        exact = self._parse(text, state=state).node
        shown = self._parse(text, shown=True, state=state)
        return shown, None if _same_tree(shown.node, exact) else exact

    def _refuse_invalid_settings(self, node: Node) -> None:
        """Refuse a typed line that assigns a setting a value it doesn't take.

        A mistyped value must not pass silently: `Angle := 30` is refused with
        `Invalid value for Angle`. Only a value written out is checked here, a word, a
        number, a vector or a name without a value; the value of an expression is checked
        when the line is simplified.
        """
        for found in _defining(node):
            if found.kind is not Kind.ASSIGN or not _is_setting(found):
                continue
            if len(found.children) == 1 or found.value != ":=":
                continue
            setting = str(found.children[0].value)
            value = found.children[1]
            if value.kind not in (Kind.NAME, Kind.NUMBER, Kind.VECTOR):
                continue
            if value.kind is Kind.NAME and str(value.value) in self.assignments:
                # A variable holding a value, as `Trigonometry := trig_` restores one.
                continue
            if setting == state.ORDER:
                written = write_expression(value)
                valid = (
                    value.kind is Kind.VECTOR
                    and self._assigned_order(written) is not None
                )
            elif setting in FIELDS:
                valid = Settings().assign(setting, str(value.value))
            else:
                continue
            if not valid:
                raise DeriveSyntaxError(
                    value.start, "value", message=f"Invalid value for {setting}"
                )

    def shows_value(self, text: str, editing: Editing | None = None) -> bool:
        """Whether `text` is an author line typed with a trailing `=`, or with
        `editing`, a whole expression edited to one.

        Parsing is cheap, so the app asks this to decide whether entering the line is a
        plain append or a computation to run as a separate task.

        Raises `DeriveSyntaxError` if `text` doesn't parse, as entering it would.
        """
        if editing is not None and not editing.whole:
            return False
        state = self.state if editing is None else editing.state
        return self._parse(text, state=state).node.kind is Kind.SHOWVALUE

    def unfinished(self, text: str, editing: Editing | None = None) -> bool:
        """Whether `text` is the start of an expression, still to be continued.

        It is if parsing runs out of input: an unclosed bracket, a trailing operator.
        A trailing `:=` is too, although it parses as a definition with no value, since
        a laid-out definition continues on the next row. A mistake before the end, or a
        blank line, is not unfinished, since typing more can't fix it. The author line
        uses this to continue on a new row rather than refuse the line, and so does the
        line `editing` an expression, which reads it as the edit does.
        """
        if not text.strip():
            return False
        if text.rstrip().endswith(":="):
            return True
        try:
            self._parse(text, state=None if editing is None else editing.state)
        except DeriveSyntaxError as error:
            return error.offset >= len(text)
        return False

    async def show_value(self, text: str) -> Entry:
        """Enter `text`, whose trailing `=` asks for its value beside it.

        `2^3=` enters `2^3 = 8` (manual section 3.1): the typed expression equated to its
        simplified form. The parser returns the trailing `=` as a `showvalue` node, which
        this turns into the equation.

        This is separate from `author` because the value must be computed, and all
        computation goes through the runner. `author` never computes. A line without a
        trailing `=` is simply authored, so this handles any author line.

        The entry is annotated as authored, since the user typed the `=`.

        Raises `DeriveSyntaxError` and appends nothing if the line doesn't parse.
        """
        line, node, exact = await self._valued(text)
        return self._append(line, node, AUTHORED, exact)

    async def _valued(
        self, text: str, state: ParseState | None = None
    ) -> tuple[str, Node, Node | None]:
        """The line `show_value` enters for `text`, read under `state` (by default the
        session's): its text, its tree and its exact value."""
        result, exact = self._authored(text, state)
        if result.node.kind is not Kind.SHOWVALUE:
            return result.source.text, result.node, exact
        shown = result.node.children[0]
        computed = shown if exact is None else exact.children[0]
        answer = await self._ran(
            lambda context: self.runner.simplify(computed, context, self.state)
        )
        line, node = self._equated(shown, answer.node)
        if exact is not None or answer.value is not None:
            value = answer.node if answer.value is None else answer.value
            exact = self._equated(computed, value)[1]
        return line, node, exact

    def _equated(self, shown: Node, value: Node) -> tuple[str, Node]:
        """`shown = value` as one expression, its text and its tree, the tree's spans
        indexing the text, which highlighting requires."""
        return written(Node(Kind.REL, 0, 0, (shown, value), "="))

    def _redrawn(
        self, result: ParseResult, state: ParseState | None = None
    ) -> ParseResult:
        """`result` written back out from its tree and read again.

        As in the original, the worksheet shows the expression rather than the typed line:
        `(NOT p) OR (q AND r)` becomes `NOT p OR q AND r`, without unneeded parentheses.
        Nothing is reordered (`q OR p` stays `q OR p`); writing is the inverse of parsing,
        not a normal form.

        It is reparsed so the tree's spans index the entry's text, which lets a
        subexpression be copied out and spliced back.

        Reparsing uses the state from before the line's declarations are applied, or
        `InputBase := 16` would come back as twenty-two. If the round trip changes the
        tree, the typed line is kept, since faithfulness beats tidiness. `state` reads it
        in place of the session's own, as it read the line.
        """
        try:
            written = parse_expression(
                write_expression(result.node), self.state if state is None else state
            )
        except DeriveSyntaxError:
            return result
        return written if _same_tree(written.node, result.node) else result

    def record(self, setting: str) -> Entry:
        """Append the `Name := Value` a settings change records.

        The expression is built rather than parsed, because the settings have already
        changed: `InputBase := 7` would not lex in base seven.
        """
        return self._append(
            self.settings.assignment(setting), self.settings.assignment_node(setting)
        )

    def restore_defaults(self, record: bool = True) -> list[Entry]:
        """Put every state variable back to its factory default, as `Options Defaults`
        does, appending the `Name := default` each change records unless not `record`.

        These are the settings Derive saves with a worksheet, the variable order list
        among them, and the ones Rederive recognizes without acting on; not the
        colors, nor the options of the screens. An entry is appended only for a setting
        that was not at its default.
        """
        entries = []
        for setting in _STATE_VARIABLES:
            if setting == state.ORDER:
                if self.order != engine.ORDER_LIST:
                    self.order = engine.ORDER_LIST
                    if not record:
                        continue
                    space = "" if self.settings["DisplayFormat"] == "Compressed" else " "
                    listed = f",{space}".join(engine.ORDER_LIST)
                    text = f"{setting}{space}:={space}[{listed}]"
                    node = parse_expression(text, self.state).node
                    entries.append(self._append(text, node))
                continue
            default = DEFAULTS[setting]
            if self.settings[setting] == default:
                # Already there, perhaps because restoring the precision brought it.
                continue
            self.settings.apply({setting: default})
            if record:
                entries.append(self.record(setting))
        return entries

    @property
    def pristine(self) -> bool:
        """Whether nothing has happened in this worksheet: no expressions, none removed
        to bring back, and nothing defined or declared."""
        return not (
            self.entries
            or self.removed
            or self.assignments
            or self.functions
            or self.domains
        )

    def _append(
        self,
        text: str,
        node: Node,
        annotation: str = AUTHORED,
        exact: Node | None = None,
        digits: int | None = None,
    ) -> Entry:
        entry = Entry(
            self._next_number,
            text,
            node,
            render(node, self._drawing(exact, digits)),
            annotation,
            exact,
            digits,
        )
        self._next_number += 1
        self._minted(text)
        self.entries.append(entry)
        self.selected = len(self.entries) - 1
        self.route = ()
        return entry

    def _minted(self, text: str) -> None:
        """Put the arbitrary-value counter past every `@k` this entry carries, and the
        arbitrary-integer counter past every `@nk`.

        This applies to every entry, not just soLve's, because a typed `SOLVE` mints them
        through Simplify, and a loaded worksheet carries whatever its session minted. The
        counter never decreases, so no two arbitrary values in a worksheet collide; an
        undo puts it back only with the entries and definitions it was advanced for.
        """
        for found in ARBITRARY.finditer(text):
            self.arbitrary = max(self.arbitrary, int(found.group(1)) + 1)
        for found in INTEGER.finditer(text):
            self.integers = max(self.integers, int(found.group(1)) + 1)

    def _define(self, node: Node, declarations: Iterable[Declaration]) -> None:
        """Record what a line defines: a value, a function body, or a domain.

        The parse state knows which names are taken, but their meaning lives only in the
        tree, so this is what carries `x := 5` to later commands. Settings are not
        variables: `Notation := Mixed` defines nothing, and `declarations` identifies
        them.

        Entering a line performs only what the line is, or what an element of a vector
        it is says, as in Derive: `[a := 1, b := 5]` assigns both, but programs never
        start on input, so neither `PROG(x := 3)` nor `2*(c := 3)` assigns anything until
        it is simplified (see `_defining`).
        """
        settings = {
            declaration.setting
            for declaration in declarations
            if isinstance(declaration, SettingDeclaration)
        }
        held = self._held
        for found in _defining(node):
            taken = held.make(found, settings)
            if taken is not None:
                # Taking the value of a library variable away takes the library's too.
                self.state.withdraw([taken])

    @property
    def _held(self) -> _Definitions:
        """The session's definitions, its own tables held together: making a definition
        in it makes it in the session, without declaring anything."""
        return _Definitions(self.functions, self.assignments, self.domains)

    def _perform(self, result: engine.Result) -> None:
        """Perform what a command did while computing: the assignments, definitions and
        declarations its programs made, each with its final value.

        `A1(u, x) := (A2(x) := u)` simplifies `A1(y^2, y)` to `A2(y) := y^2` and defines
        `A2`, so `A2(3)` is 9 afterwards, as in Derive.
        """
        for node in result.performed:
            self._performed(node)

    def _performed(self, node: Node) -> None:
        """Perform one assignment, definition or declaration, with what it declares."""
        if node.kind is Kind.FUNDEF:
            self._held.define(node)
            head = node.children[0]
            has_body = len(node.children) > 1
            self.state.declare(
                FunctionDeclaration(
                    str(node.value),
                    parameter_names(head),
                    has_body,
                    head.value == VARIADIC,
                )
            )
        elif node.kind is Kind.DOMAIN:
            declared = engine.domain_of_node(node)
            if declared is not None:
                self.domains[declared[0]] = declared[1]
                domain = str(node.value)
                self.state.declare(DomainDeclaration(declared[0], domain))
        elif _is_setting(node):
            cleared = len(node.children) == 1
            value = "" if cleared else write_expression(node.children[1])
            self.declare(SettingDeclaration(str(node.children[0].value), value))
        else:
            taken = self._held.assign(node)
            if taken is not None:
                self.state.withdraw([taken])
            target = node.children[0]
            if target.kind is Kind.NAME:
                has_value = len(node.children) > 1
                self.state.declare(VariableDeclaration(str(target.value), has_value))

    def declare(self, declaration: Declaration) -> bool:
        """Apply one declaration: a setting to the settings, the rest to the state.

        A setting goes to the settings, which mirror it back to the parse state, so an
        invalid value can't leave the two disagreeing about, say, the input base. The
        mirroring is repeated here because the settings report only changes.

        Returns False for a setting that changed nothing because Rederive doesn't have
        it or the value is not one of its choices, which a file's load report counts.
        `DisplaySteps` is recognized but has no effect, as Rederive shows no steps.
        """
        if isinstance(declaration, SettingDeclaration):
            taken = self._set(declaration.setting, declaration.value)
            self._settings_changed(frozenset({declaration.setting}))
            return taken
        self.state.declare(declaration)
        return True

    def _set(self, setting: str, value: str) -> bool:
        """Assign a setting, and say whether it took."""
        if setting == state.ORDER:
            if not value.strip():
                self.order = engine.ORDER_LIST
                return True
            order = self._assigned_order(value)
            if order is not None:
                self.order = order
            return order is not None
        return self.settings.assign(setting, value)

    @property
    def options(self) -> DisplayOptions:
        """The display options the settings currently call for."""
        return DisplayOptions(
            times=str(self.settings["TimesOperator"]),
            compressed=self.settings["DisplayFormat"] == "Compressed",
            output_base=self.settings.base("OutputBase"),
            notation_digits=int(self.settings["NotationDigits"]),
        )

    def _drawing(self, exact: Node | None, digits: int | None = None) -> DisplayOptions:
        """The display options for an entry with the exact value `exact` behind it, or
        None, and whose decimals the engine wrote to `digits` digits, or None:
        `computed` exactly when there is a value (see `Entry.exact`), and the decimals
        drawn to `digits` where it is given (see `Entry.digits`)."""
        options = replace(self.options, computed=exact is not None)
        if digits is None:
            return options
        return replace(options, notation_digits=digits)

    def _settings_changed(self, changed: frozenset[str]) -> None:
        """Mirror the three settings that affect lexing into the parse state.

        While a file or a paste is read, it is lexed in Word mode whatever its lines
        assign to `InputMode`; see `_in_word_mode`.
        """
        for setting in changed & PARSING_SETTINGS:
            if setting == "InputMode" and self._reading_file:
                continue
            value = str(self.settings[setting])
            self.state.declare(SettingDeclaration(setting, value))

    # -- commands ----------------------------------------------------------

    @property
    def context(self) -> engine.Context:
        """Everything an engine command's answer may depend on."""
        return engine.Context.from_settings(
            self.settings,
            order=self.order,
            arbitrary_index=self.arbitrary,
            integer_index=self.integers,
            random_state=self.random,
            domains=self.domains,
            assignments=self.assignments,
            functions=self.functions,
            step_limit=self.step_limit,
            withdrawn=self.state.withdrawn,
        )

    async def simplify(self, request: str) -> Entry:
        """Append the simplified form of the expression `request` names."""
        return await self._command(request, "Simp", self.runner.simplify)

    async def approx(self, request: str) -> Entry:
        """Append the approximated form of the expression `request` names.

        This simplifies it in Approximate precision, at `PrecisionDigits` digits, as
        `APPROX` applied to it would; otherwise it behaves exactly like Simplify. Unlike
        the argument of an `APPROX` call, the expression is the whole one, so an
        equation keeps its form: `2 = 2` stays `2 = 2`.
        """

        def run(
            node: Node, context: engine.Context, state: ParseState
        ) -> Awaitable[engine.Result]:
            approximate = context.with_precision(engine.Precision.APPROXIMATE)
            return self.runner.simplify(node, approximate, state)

        return await self._command(request, "Approx", run)

    async def factor(
        self,
        request: str,
        amount: engine.Amount = engine.Amount.RATIONAL,
        variables: Sequence[str] = (),
    ) -> Entry:
        """Append the factored form of the expression `request` names.

        `amount` is how far to factor and `variables` lists the factorization variables in
        the order chosen; otherwise it behaves exactly like Simplify.

        Raises `Unfactored` and appends nothing if `amount` is a matrix amount and the
        expression has no such factorization.
        """

        def run(
            node: Node, context: engine.Context, state: ParseState
        ) -> Awaitable[engine.Result]:
            return self.runner.factor(node, context, amount, variables)

        return await self._command(request, "Fctr", run)

    async def expand(
        self,
        request: str,
        amount: engine.Amount = engine.Amount.RATIONAL,
        variables: Sequence[str] = (),
    ) -> Entry:
        """Append the expanded form of the expression `request` names.

        `variables` lists the expansion variables in the order chosen, and `amount` is how
        far a denominator is factored for partial fractions; otherwise it behaves exactly
        like Simplify.
        """

        def run(
            node: Node, context: engine.Context, state: ParseState
        ) -> Awaitable[engine.Result]:
            return self.runner.expand(node, context, amount, variables)

        return await self._command(request, "Expd", run)

    async def solve(
        self,
        request: str,
        variables: Sequence[str] = (),
        bounds: tuple[str, str] | None = None,
    ) -> list[Entry]:
        """Append one entry per solution of the expression `request` names.

        Two roots give two entries, a system gives one holding the solution vector, and no
        solutions give none, which the UI reports with a message. Entries are returned in
        order, and the last one is selected.

        Unlike Simplify, soLve acts on the whole entry even if part is highlighted, since
        a solution can't be spliced back into the rest. `variables` lists what to solve
        for, in the order chosen, and `bounds` is the pair of expressions Approximate
        precision asks for.

        Raises `DeriveSyntaxError` and appends nothing if `request` or a bound doesn't
        parse.
        """
        entry, target = self._requested(request)
        interval = (
            None
            if bounds is None
            else (self._parse(bounds[0]).node, self._parse(bounds[1]).node)
        )
        # Like every engine command, this empties the unremove buffer.
        self.removed = []
        source = AUTHORED if entry is None else f"#{entry.number}"
        results = await self.runner.solve(
            target if entry is None else entry.value,
            self.context,
            variables,
            interval,
        )
        for result in results:
            self._perform(result)
        return [
            self._append(
                result.text,
                result.node,
                f"Solve({source})",
                result.value,
                result.digits,
            )
            for result in results
        ]

    async def solve_variables(self, request: str) -> tuple[str, ...]:
        """The variables soLve would offer for what `request` names.

        `variables` won't do, because soLve acts on the whole entry rather than the
        highlighted part. And when the expression simplifies to one with no variables, as
        `x/x = 1` does, the variables it was written in are listed, since there is still
        a question to answer about each.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        _, target = self._requested(request)
        return await self.runner.expression_variables(target, self.context, written=True)

    def equations(self, request: str) -> int:
        """The number of equations in the system `request` names, or zero if not a system.

        This decides how many variables soLve asks for: E times for a system of E
        equations in more than E variables, and at most once for a scalar.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        _, target = self._requested(request)
        return engine.equations_in(target)

    async def substitute(
        self, request: str, values: Mapping[str, str], simplified: bool = False
    ) -> Entry:
        """Append what `request` names with a value written in for each variable.

        `values` maps variable names to replacements; a blank one (Enter on the offered
        name) leaves that variable alone. Substitution is simultaneous, so `y` for `x`
        and `x` for `y` swaps them.

        Nothing is simplified, by design: `a*x^2 + b*x + c` with 2, 3 and 5 written in
        becomes `3*2^2 + 5*2 + c`, for the user to inspect before simplifying. With
        Ctrl-Enter (`simplified`), only the simplified result is appended; see
        `_substituted`.

        Raises `DeriveSyntaxError` and appends nothing if `request` or a value doesn't
        parse.
        """
        entry, target = self._requested(request)
        replacements = [
            (Node(Kind.NAME, 0, 0, (), name), self._parse(text).node)
            for name, text in values.items()
            if text.strip()
        ]
        return await self._substituted(target, replacements, entry, simplified)

    async def substitute_part(
        self, request: str, value: str, simplified: bool = False
    ) -> Entry:
        """Append the entry `request` names with the highlighted part replaced.

        Every structural match of the part in the entry is replaced: substituting for
        `t^3` leaves `t^6` alone. A blank value replaces nothing.

        The result derives from the whole entry, so unlike Simplify of a part, the
        annotation has no quote.

        Raises `DeriveSyntaxError` and appends nothing if `request` or `value` doesn't
        parse.
        """
        entry, target = self._requested(request)
        part = self._highlighted_in(entry)
        replacements = (
            []
            if part is None or not value.strip()
            else [(part, self._parse(value).node)]
        )
        return await self._substituted(target, replacements, entry, simplified)

    def substitutes_part(self, request: str) -> bool:
        """Whether a Substitute for what `request` names would replace a part.

        This decides the prompts: one question with no default for a highlighted part,
        or one per variable for a whole expression.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        entry, _ = self._requested(request)
        return self._highlighted_in(entry) is not None

    def target(self, request: str) -> Node:
        """The expression a command for `request` would act on.

        Factor and Expand need it before prompting, to decide which variables to offer
        and whether to ask at all.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        return self.named_target(request)[0]

    def named_target(self, request: str) -> tuple[Node, str]:
        """That expression, and what an annotation calls it.

        The name is `#3` for a whole entry, `#3'` for its highlighted part, and `User` for
        typed text. Build and the Calculus commands use it in their annotations.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        entry = self._labelled(request)
        if entry is None:
            return self._parse(request).node, AUTHORED
        part = self._highlighted_in(entry)
        if part is None:
            return entry.node, f"#{entry.number}"
        return part, f"#{entry.number}'"

    def is_variable(self, text: str) -> bool:
        """Whether `text` is a single variable name and nothing else.

        This validates the Calculus variable fields (differentiation, integration or sum
        index variable). It needn't occur in the expression, since differentiating by an
        absent name legitimately gives zero, but it must be a name not already standing
        for something else.
        """
        try:
            node = parse_expression(text, self.state).node
        except DeriveSyntaxError:
            return False
        return node.kind is Kind.NAME and self._is_variable(str(node.value))

    async def build(self, node: Node, annotation: str, simplified: bool = False) -> Entry:
        """Append a built expression, unsimplified, as Build leaves it.

        `node` is assembled from resolved operands, so its spans index nothing; it is
        written out and read back to give the entry proper spans.

        `simplified` means Ctrl-Enter on the operator menu's `Done`; see `_derived`.
        """
        return await self._derived(node, annotation, simplified)

    async def calculus(
        self,
        head: str,
        prefix: str,
        request: str,
        arguments: Sequence[str],
        simplified: bool = False,
    ) -> Entry:
        """Append `HEAD(u, ...)` over what `request` names, unsimplified.

        The Calculus commands compute nothing: `Calculus Differentiate` leaves a `DIF`
        for a later Simplify to evaluate. So one method serves all seven, given the head
        to write and the annotation prefix.

        `arguments` follow the expression, in the head's order, with omitted ones left
        out. As in the original, the annotation names only the expression and the
        variable: `Dif(#1,x)` says nothing about the order.

        Raises `DeriveSyntaxError` and appends nothing if `request` or an argument doesn't
        parse.
        """
        target, source = self.named_target(request)
        parsed = [self._parse(text).node for text in arguments]
        name = Node(Kind.NAME, 0, 0, (), head)
        call = Node(Kind.CALL, 0, 0, (name, target, *parsed))
        variable = arguments[0] if arguments else ""
        return await self._derived(call, f"{prefix}({source},{variable})", simplified)

    async def _derived(
        self, node: Node, annotation: str, simplified: bool = False
    ) -> Entry:
        """Append a tree built rather than computed, written out and read back.

        Like every command that appends an answer, this empties the unremove buffer.

        With Ctrl-Enter (`simplified`), the simplified result is appended after it and
        returned. As in Derive 6, its annotation wraps the command's rather than naming
        the entry before it: `Simp(Dif(#1,x))` is the evaluated derivative of entry 1.
        """
        self.removed = []
        result = engine.replace(node, (), self.state)
        entry = self._append(result.text, result.node, annotation)
        if not simplified:
            return entry
        return await self._answered(
            result.node, self.runner.simplify, f"Simp({annotation})"
        )

    async def variables(self, request: str) -> tuple[str, ...]:
        """The variables Factor or Expand would offer for what `request` names.

        Most main first, as in the original, which asks nothing when there are fewer
        than two.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        return await self.runner.expression_variables(self.target(request), self.context)

    async def relation(self, request: str) -> str | None:
        """The relation operator of what `request` names once evaluated, or None.

        Plot asks this alongside `variables`: `IM(u = v)` is a call as written but an
        equation once evaluated, and the equation is what gets drawn.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        return await self.runner.relation_of(self.target(request), self.context)

    async def plot_form(self, request: str) -> engine.PlotForm:
        """What plotting what `request` names draws, and how (see `PlotForm`).

        The expression is simplified first, as Derive plots it, or approximated if it
        has no variable, and what its programs assign or define is done for the session,
        as by Simplify; nothing is appended.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        target = self.target(request)
        return await self._ran(
            lambda context: self.runner.plot_form(target, context, self.state)
        )

    def decomposes(self, request: str) -> bool:
        """Whether what `request` names is a number, which Factor just decomposes.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        return engine.decomposes(self.target(request))

    def written_as_ratio(self, request: str) -> bool:
        """Whether what `request` names is a quotient, which Expand asks about.

        Raises `DeriveSyntaxError` when `request` does not parse.
        """
        return engine.written_as_ratio(self.target(request))

    async def _command(self, request: str, prefix: str, run: Command) -> Entry:
        """Run one engine command on what `request` names, and append the answer.

        A bare `#3` is entry 3. If that entry is selected with only part highlighted, the
        part alone is transformed and the rest copied around it, and the annotation gets
        a quote. Any other text is transformed as an expression in its own right and
        annotated as the user's.

        Raises `DeriveSyntaxError` and appends nothing if `request` doesn't parse.
        """
        entry = self._labelled(request)
        node = self._parse(request).node if entry is None else entry.value
        # Deriving an expression empties the unremove buffer, as in the original.
        self.removed = []
        if entry is None:
            return await self._answered(node, run, f"{prefix}({AUTHORED})")
        if self._highlighted_in(entry) is not None:
            return await self._answered_part(entry, run, prefix)
        return await self._answered(node, run, f"{prefix}(#{entry.number})")

    def _labelled(self, request: str) -> Entry | None:
        """The entry a bare `#3` names, or None if `request` is anything else.

        A command on it acts on that entry, and its annotation names it: `Simp(#3)`.
        """
        found = LABEL.fullmatch(request.strip())
        return None if found is None else self.numbered(int(found.group(1)))

    def _requested(self, request: str) -> tuple[Entry | None, Node]:
        """The entry `request` labels (or None), and the whole expression to act on.

        Substitution works on the whole entry even when part is highlighted: the part
        says what to replace, not where.
        """
        entry = self._labelled(request)
        return entry, self._parse(request).node if entry is None else entry.node

    def _highlighted_in(self, entry: Entry | None) -> Node | None:
        """The part of `entry` the selection has highlighted, if it has one.

        Only the selected entry can have a highlighted part; any other entry is named
        whole.
        """
        if entry is None or entry is not self.selected_entry or not self.route:
            return None
        return self.selected_node

    async def _substituted(
        self,
        node: Node,
        replacements: Sequence[engine.Replacement],
        entry: Entry | None,
        simplified: bool = False,
    ) -> Entry:
        """Append `node` with `replacements` written into it, unsimplified.

        `entry` is the source, for the annotation; None means text typed at the prompt.

        With Ctrl-Enter (`simplified`), the substituted expression is simplified and only
        the result appended, annotated `Simp(Sub(#1))`, as in Derive 6.
        """
        # Like every engine command, this empties the unremove buffer.
        self.removed = []
        result = engine.replace(node, replacements, self.state)
        source = AUTHORED if entry is None else f"#{entry.number}"
        annotation = f"Sub({source})"
        if not simplified:
            return self._append(result.text, result.node, annotation)
        return await self._answered(
            result.node, self.runner.simplify, f"Simp({annotation})"
        )

    async def _answered(self, node: Node, run: Command, annotation: str) -> Entry:
        result = await self._answer(node, run)
        return self._append(
            result.text, result.node, annotation, result.value, result.digits
        )

    async def _answer(self, node: Node, run: Command) -> engine.Result:
        """Run `run` on `node`, and make a definition it simplifies with its answer."""
        result = await self._ran(lambda context: run(node, context, self.state))
        answer = result.exact
        if (
            node.kind is Kind.FUNDEF
            and answer.kind is Kind.FUNDEF
            and answer.value == node.value
        ):
            # A definition simplified is made with the simplified body, as an
            # assignment simplified stores the simplified value.
            self._held.define(answer)
        return result

    async def _answered_part(self, entry: Entry, run: Command, prefix: str) -> Entry:
        """`entry` again, with the highlighted part of it transformed.

        The answer is spliced into the entry's text and the whole line read again, as
        the entry reads (see `_reading`), so the new entry's spans index its text. An
        entry that reads as something else under every state tried has the answer put in
        its tree instead, which is written out whole.
        """
        part = self.selected_node
        assert part is not None
        result = await self._ran(lambda context: run(part, context, self.state))
        annotation = f"{prefix}(#{entry.number}')"
        state = self._reading(entry, result.node)
        path = _path_to(entry.node, part)
        if state is None and path is not None:
            text, node = written(_replaced(entry.node, path, result.node))
        else:
            text, node = self._spliced(entry, part, result.text, state)
        return self._append(text, node, annotation)

    async def _ran(
        self, run: Callable[[engine.Context], Awaitable[engine.Result]]
    ) -> engine.Result:
        """Run one engine command in the session's context, and perform what its
        programs did.

        A `LOAD` the command evaluates ends it, naming the file it needs (see
        `Result.needs`): the file is looked for and loaded as `LOAD` loads (see
        `_loaded`), and the command runs again knowing the outcome, so that the
        definitions loaded are in force for the rest of the program. Each text a
        `DISPLAY` showed becomes a string entry, before the answer; a command that fails
        or is aborted keeps those it showed before, as the output the user watched. The
        notice is what a `LOAD` could not find or take, else the last text a `WRITE`
        wrote.

        Raises `Unfactored` for a Factor that did nothing (see `Result.unfactored`):
        like a command that fails, it keeps what it showed and nothing else.
        """
        self.notice = None
        loads: dict[str, bool] = {}
        shown: list[str] = []
        listening = getattr(self.runner, "progress", None)

        def heard(text: str, displayed: bool) -> None:
            if displayed:
                shown.append(text)
            if listening is not None:
                listening(text, displayed)

        self._listen(heard)
        try:
            while True:
                shown.clear()
                result = await run(replace(self.context, loads=dict(loads)))
                if result.needs is None:
                    break
                found, report = self._loaded(result.needs)
                loads[result.needs] = found
                if report:
                    self.notice = str(report)
        except engine.EngineError:
            for text in shown:
                self._kept(text, AUTHORED)
            raise
        finally:
            self._listen(listening)
        if result.unfactored is not None:
            for text in result.displayed:
                self._kept(text, AUTHORED)
            raise Unfactored(result.unfactored)
        self._perform(result)
        if result.random is not None:
            self.random = result.random
        for text in result.displayed:
            self._kept(text, AUTHORED)
        if result.written is not None and self.notice is None:
            self.notice = result.written
        return result

    def _listen(self, listener: Callable[[str, bool], None] | None) -> None:
        """Have the runner pass a running command's texts to `listener`, where it
        can."""
        if hasattr(self.runner, "progress"):
            self.runner.progress = listener

    def take_unfound(self) -> list[str]:
        """The files a `LOAD` could not find since this was last asked (see
        `unfound`), each named once."""
        unfound, self.unfound = self.unfound, []
        return unfound

    def take_notice(self) -> str | None:
        """What the last command has to say beyond its answer, if anything (see
        `notice`); it is said once."""
        notice, self.notice = self.notice, None
        return notice

    def _spliced(
        self, entry: Entry, part: Node, fragment: str, state: ParseState | None = None
    ) -> tuple[str, Node]:
        """`entry`'s text with `fragment` written where `part` stands, and read back
        under `state`, by default the session's (see `_splice`)."""
        text = self._splice(entry, part, fragment, state)
        return text, parse_expression(text, self.state if state is None else state).node

    def _splice(
        self, entry: Entry, part: Node, fragment: str, state: ParseState | None = None
    ) -> str:
        """`entry`'s text with `fragment` written where `part` stands, as read under
        `state`, by default the session's.

        Missing parentheses would change the meaning, so the parenthesized splice is the
        fallback. Extra ones are harmless but end up in saved files, and the slot often
        has parentheses already: the highlighted sum in `(5*x - 3*x + 1)^7` sits inside a
        pair the line keeps. So the bare splice is used whenever it parses to the same
        expression, checked by parsing rather than guessed from precedence. Either way
        the fragment is one operand where the part was, in the tree as in the text.

        `fragment` may name entries, `#3`, which are read as a typed line reads them.

        Some parts can't be parenthesized, as the interval of a domain declaration, and
        are spliced bare.

        Raises `DeriveSyntaxError` if neither splice parses, with the offset in the
        parenthesized one.
        """
        fenced = entry.text[: part.start] + f"({fragment})" + entry.text[part.end :]
        bare = entry.text[: part.start] + fragment + entry.text[part.end :]
        try:
            node = self._parse(fenced, shown=True, state=state).node
        except DeriveSyntaxError as error:
            try:
                self._parse(bare, shown=True, state=state)
            except DeriveSyntaxError:
                raise error from None
            return bare
        try:
            plain = self._parse(bare, shown=True, state=state).node
        except DeriveSyntaxError:
            return fenced
        return bare if same_expression(plain, node) else fenced

    # -- editing -----------------------------------------------------------
    #
    # An expression is edited in place, as in Derive 6: the highlighted entry, or only
    # the highlighted part of it, is replaced by what the user types. The entry keeps
    # its label and its place, takes a render with the display settings now in force,
    # and is the user's from then on, annotated `User`. Its line is entered as if typed
    # on a new line at that moment: an edited `a := 3` assigns a its new value, for
    # the lines authored afterwards, and the expressions after it are not computed
    # again, as an entry removed leaves what it defined in effect. A text is edited
    # whole, and replaced in its place by the text typed.

    def start_edit(self) -> Editing | EditingText:
        """Start editing the highlighted expression, or the highlighted part of it, or
        the highlighted text.

        The head of a definition is edited with the definition.

        Raises `Uneditable` when nothing is highlighted, and when the entry's text no
        longer reads as the entry (see `_reading`): offering it would offer another
        expression.
        """
        entry = self.selected_entry
        if entry is None:
            note = self.selected_note
            if note is None:
                raise Uneditable(NOTHING_TO_EDIT)
            return EditingText(note)
        path: tuple[int, ...] | None = ()
        route = self.route
        part = self.selected_node
        if route and part is not None and part.kind is Kind.PARAMS:
            # The head of a definition is no expression of its own, and is edited with
            # the definition.
            route = ()
        elif route:
            path = None if part is None else _path_to(entry.node, part)
        state = self._reading(entry)
        if path is None or state is None:
            raise Uneditable(UNREADABLE_ENTRY.format(number=entry.number))
        return Editing(entry, route, path, state)

    def edit_rect(
        self, editing: Editing | EditingText
    ) -> tuple[int, Rect | None] | None:
        """Where what `editing` edits is drawn: the entry's index, and the rectangle in
        its render, as `selection_rect` gives it, or None for the whole of a text, whose
        rows depend on the width it is laid out to; None once the entry is gone."""
        if isinstance(editing, EditingText):
            index = self._index_of_item(editing.note)
            return None if index is None else (index, None)
        index = self._index_of_item(editing.entry)
        if index is None:
            return None
        region = editing.entry.layout.at(editing.route)
        return None if region is None else (index, region.rect)

    def _index_of_item(self, item: Item) -> int | None:
        """Where `item` itself, not one equal to it, is in the history, if it is."""
        return next((at for at, each in enumerate(self.entries) if each is item), None)

    def edit_layout(self, editing: Editing, before: str = "") -> str:
        """The text `editing` starts with, laid out on rows (see
        `highlighted_layout`)."""
        entry = editing.entry
        return laid_out(entry.text, editing.part, before, entry.node)

    def edit(self, editing: Editing, text: str) -> Entry | None:
        """Replace what `editing` edits by `text`, and select the entry.

        Returns the edited entry, or None when `text` reads as what it replaces, which
        leaves the entry as it was, its annotation and its exact value (see
        `Entry.exact`) included: an entry shown in decimals would otherwise become the
        decimals shown. The unremove buffer is kept, as authoring keeps it.

        Raises `DeriveSyntaxError` and changes nothing if `text` doesn't read, with the
        offset in `text`.
        """
        line = self._edited_line(editing, text)
        if line is None:
            return None
        result, exact = self._authored(line, editing.state)
        return self._replace(editing.entry, result.source.text, result.node, exact)

    async def edit_shown(self, editing: Editing, text: str) -> Entry:
        """Replace the expression `editing` edits by `text`, whose trailing `=` asks
        for its value beside it, as `show_value` enters it."""
        return self._replace(editing.entry, *await self._valued(text, editing.state))

    async def edit_simplified(self, editing: Editing, text: str) -> Entry:
        """Replace what `editing` edits by `text` simplified, and select the entry.

        This is Derive 6's Simplify button in the edit line, and Ctrl-Enter's
        counterpart on the Author line, which enters a line and then simplifies it. So
        the line is entered first, as `edit` enters it, defining what it defines, and
        then the edited part is simplified and put in its place, or the whole entry
        replaced by its simplified form. A part is put in as a part `Simplify` puts it
        in, and the line entered again. An abort leaves the line entered unsimplified,
        as the Author line leaves it. Unchanged text is simplified all the same.

        Like every engine command, this empties the unremove buffer.
        """
        edited = self.edit(editing, text)
        entry = editing.entry if edited is None else edited
        self.removed = []
        if editing.whole:
            result = await self._answer(entry.value, self.runner.simplify)
            return self._replace(
                entry, result.text, result.node, result.value, result.digits
            )
        # An edited part is computed with the exact values of the entries it names. An
        # unchanged one is computed as shown, as `Simplify` computes a part.
        tree = entry.node if edited is None else entry.value
        part = _at(tree, editing.path)
        result = await self._ran(
            lambda context: self.runner.simplify(part, context, self.state)
        )
        state = self._reading(entry, result.node) or editing.state
        line = self._splice(entry, _at(entry.node, editing.path), result.text, state)
        authored, exact = self._authored(line, state)
        return self._replace(entry, authored.source.text, authored.node, exact)

    def edit_text(self, editing: EditingText, text: str) -> Note | None:
        """Replace the text `editing` edits by `text`, read as `author_text` reads it,
        and select it.

        Returns the new entry, or None when `text` holds the paragraphs the text had, or
        no text at all, either of which leaves the text as it was. The unremove buffer
        is kept, as authoring keeps it.

        Raises `KeyError` when the text is no longer in the history.
        """
        paragraphs = typed_paragraphs(text)
        if paragraphs == editing.note.prose.paragraphs:
            return None
        found = trimmed(paragraphs)
        if found is None or found == editing.note.prose:
            return None
        index = self._index_of_item(editing.note)
        if index is None:
            raise KeyError(editing.note)
        note = Note(found)
        self.entries[index] = note
        self.selected = index
        self.route = ()
        return note

    def _edited_line(self, editing: Editing, text: str) -> str | None:
        """The entry's line with `text` in place of what `editing` edits, or None if it
        reads as the entry did.

        Raises `DeriveSyntaxError` if the line doesn't read, with the offset in `text`.
        """
        if editing.whole:
            node = self._parse(text, shown=True, state=editing.state).node
            return None if _same_tree(node, editing.entry.node) else text
        part = editing.part
        try:
            line = self._splice(editing.entry, part, text, editing.state)
            node = self._parse(line, shown=True, state=editing.state).node
        except DeriveSyntaxError as error:
            # The parenthesized splice is the one that failed, `text` starting a
            # character past the part's start. An error outside `text`, in a line that
            # reads without it, is put at its end.
            at = max(0, min(error.offset - part.start - 1, len(text)))
            raise DeriveSyntaxError(at, error.expected, message=error.message) from error
        return None if _same_tree(node, editing.entry.node) else line

    def _replace(
        self,
        entry: Entry,
        text: str,
        node: Node,
        exact: Node | None,
        digits: int | None = None,
    ) -> Entry:
        """Put the user's `text` in place of `entry`, under its label, and select it.

        Raises `KeyError` when `entry` is no longer in the history.
        """
        index = next((at for at, item in enumerate(self.entries) if item is entry), None)
        if index is None:
            raise KeyError(entry.number)
        edited = replace(
            entry,
            text=text,
            node=node,
            layout=render(node, self._drawing(exact, digits)),
            annotation=AUTHORED,
            exact=exact,
            digits=digits,
        )
        self._minted(text)
        self.entries[index] = edited
        self.selected = index
        self.route = ()
        return edited

    def _reading(self, entry: Entry, *more: Node) -> ParseState | None:
        """A parse state that reads `entry`'s text back as `entry`, or None if none
        that `_reading_back` tries does."""
        return self._reading_back(entry.text, entry.node, *more)

    def _reading_back(
        self, text: str, expected: Node, *more: Node
    ) -> ParseState | None:
        """A parse state that reads `text` back as `expected`, or None if none that
        this tries does.

        The text was written under the state the tree was made in, which the lines
        since may have changed. In Word mode `foo*bar` is two names, and in Character
        mode six letters; under `CaseMode := Sensitive` `R + r` is two names, and
        otherwise r twice; a function cleared since is called no longer. Read under the
        current state, text offered for editing or spliced into would then come back as
        another expression. So the names of the tree, and of `more` that is to be
        spliced into it, are declared on a copy of the state as what they are in it,
        as the user may declare them. First the variables whose spelling alone reads as
        something else, as a name of several letters does in Character mode, are
        declared variables. Failing that, so are all the variables the state doesn't
        know, and the names used as variables that it knows as functions, and the
        functions called that it doesn't know are declared functions.

        No declaration helps a numeral written in another input base, which then reads
        as another number.
        """
        if _reads_back(text, expected, self.state):
            return self.state
        trees = (expected, *more)
        heads = {
            id(node.children[0])
            for tree in trees
            for node in _subtrees(tree)
            if node.kind in (Kind.CALL, Kind.APPLY, Kind.FUNCPOW)
        }
        called = {
            str(node.value).rstrip(PRIME_MARK)
            for tree in trees
            for node in _subtrees(tree)
            if node.kind is Kind.NAME and id(node) in heads
        }
        variables = {
            str(node.value)
            for tree in trees
            for node in _subtrees(tree)
            if node.kind is Kind.NAME and id(node) not in heads
        }
        known = {name: self.state.resolve(name) for name in variables | called}
        unknown = sorted(name for name in variables if known[name] is None)
        misread = [name for name in unknown if not self._reads_as(name)]
        uncalled = sorted(
            name for name in called if known[name] is None or not known[name].is_function
        )
        functions = sorted(
            name
            for name in variables
            if known[name] is not None and known[name].is_function
        )
        attempts = (
            [VariableDeclaration(name) for name in misread],
            [VariableDeclaration(name) for name in unknown + functions]
            + [FunctionDeclaration(name) for name in uncalled],
        )
        for declarations in attempts:
            state = _copied(self.state)
            for declaration in declarations:
                state.declare(declaration)
            if _reads_back(text, expected, state):
                return state
        return None

    def _reads_as(self, name: str) -> bool:
        """Whether `name` alone reads as that name."""
        try:
            node = parse_expression(name, self.state).node
        except UNREADABLE:
            return False
        return node.kind is Kind.NAME and node.value == name

    # -- declaring ---------------------------------------------------------
    #
    # Every Declare command writes the expression the user could have typed and authors
    # it, as the original does (the manual gives the equivalent line for each). So
    # nothing here touches the symbol table, domains or definitions directly.

    def declare_domain(self, name: str, kind: str, bounds: Bounds | None = None) -> Entry:
        """Author `x :ε Real (0, ∞)`: the domain of one variable.

        `kind` is Integer, Real, Complex, Vector, Set or Logical (or the older
        Nonscalar), and `bounds` the interval, allowed
        only for the first two. The name `default` sets the fallback domain for
        undeclared variables.
        """
        interval = "" if bounds is None else f" {bounds.text}"
        return self.author(f"{name} {DOMAIN_OPERATOR} {kind}{interval}")

    def declare_value(self, name: str, value: str = "") -> Entry:
        """Author `area := π r^2`, or `area :=` to take the value away."""
        return self.author(f"{name} :={_after(value)}")

    def declare_function(self, name: str, definition: str) -> Entry:
        """Author `HYP(a, b) := √(a^2 + b^2)` from a definition or a body.

        A definition of `name`, a line with an assignment at the top, is taken as
        written, head and all, so the line `function_definition` offers defines the
        function again as it was, and editing its head changes the parameters. It is
        read under the state that reads that line back, as an edited line is. A
        definition of another name is refused.

        Any other line is the body, and its variables become the parameters, most main
        first; the manual recommends an authored definition when their order or number
        matters. A body with no variables yields a plain value assignment like `q :=
        5`, as in the original.

        Raises `DeriveSyntaxError` when the line does not parse, or defines another
        name.
        """
        defined = self._defined_function(name)
        reading = None if defined is None else defined[1]
        if definition.strip():
            parsed = self._parse(definition, state=reading)
            if parsed.node.kind in (Kind.FUNDEF, Kind.ASSIGN):
                if not self._defines(name, parsed, reading):
                    raise DeriveSyntaxError(
                        parsed.node.start,
                        "definition",
                        message=f"Not a definition of {name}",
                    )
                result, exact = self._authored(definition, reading)
                return self._append(result.source.text, result.node, AUTHORED, exact)
        variables = self.definition_variables(definition)
        return self.declare_arbitrary(name, variables, definition)

    def _defines(
        self, name: str, parsed: ParseResult, state: ParseState | None
    ) -> bool:
        """Whether the definition `parsed`, read under `state`, defines `name`.

        It does when `name` refers to what it defines once it is made, so the session's
        case rules apply: under `CaseMode := Insensitive`, `HYP(x) :=` is a definition
        of `hyp` unless the session has another `hyp`.
        """
        node = parsed.node
        if node.kind is Kind.FUNDEF:
            defined = str(node.value)
        elif node.children[0].kind is Kind.NAME:
            defined = str(node.children[0].value)
        else:
            return False
        state = _copied(self.state if state is None else state)
        for declaration in parsed.declarations:
            state.declare(declaration)
        found = state.lookup(name)
        return found is not None and found == state.lookup(defined)

    def declare_arbitrary(
        self, name: str, variables: Sequence[str], definition: str = ""
    ) -> Entry:
        """Author `F(x, y) :=`: a function with parameters and no body.

        The original calls this an arbitrary function. With no parameters, the line is
        just `g :=`.
        """
        head = f"{name}({', '.join(variables)})" if variables else name
        return self.author(f"{head} :={_after(definition)}")

    def declare_vector(self, elements: Sequence[str]) -> Entry:
        """Author `[1, 2, x]`, one element per answer collected."""
        return self.author(_vector(elements))

    def declare_matrix(self, rows: Sequence[Sequence[str]]) -> Entry:
        """Author `[[1, 2], [3, 4]]`: a vector of rows, each of the same width."""
        return self.author(_vector([_vector(row) for row in rows]))

    # -- what the Declare screens open on ----------------------------------

    def declared_as(self, name: str) -> str:
        """The Declare Variable menu word matching `name`'s current declaration.

        That is its declared domain, `Value` if declared without one, or `Real` (the
        implicit domain) if undeclared.
        """
        known = self.state.variables.get(self._canonical(name))
        if known is None:
            return str(engine.DomainKind.REAL)
        return known.domain or VALUE

    def declared_interval(self, name: str) -> str:
        """The interval menu word matching `name`'s domain.

        `All` if there is no interval, the interval's name if it has one, or `Interval`
        for unnamed bounds.
        """
        domain = self.domains.get(self._canonical(name))
        if domain is None or not domain.has_interval:
            return ALL
        bounds = self.bounds_of(name)
        for word, named in NAMED_INTERVALS.items():
            if named == bounds:
                return word
        return INTERVAL

    def bounds_of(self, name: str) -> Bounds:
        """The bounds the Declare Variable Interval screen opens on.

        The variable's own interval if it has one, else the whole real line.
        """
        domain = self.domains.get(self._canonical(name))
        if domain is None or not domain.has_interval:
            return Bounds()
        low, high = domain.low, domain.high
        return Bounds(
            f"-{INFINITY}" if low is None else _bound_text(low),
            INFINITY if high is None else _bound_text(high),
            domain.closed_low,
            domain.closed_high,
        )

    def function_definition(self, name: str) -> str:
        """The line the Declare Function value line offers for `name`: the definition
        of the function the session defines by that name, head and all, written to
        read back as that definition (see `declare_function`).

        Empty when the session defines no function by that name. So it is empty for a
        pre-defined function, the utility library's included, which is no definition
        of the session's. It is empty too when no state reads the definition back (see
        `_reading_back`), as its text would then define another function.
        """
        found = self._defined_function(name)
        return "" if found is None or found[1] is None else found[0]

    def _defined_function(self, name: str) -> tuple[str, ParseState | None] | None:
        """The definition of the function named `name` the session defines, written,
        and the state that reads it back as the definition, if any.

        None if the session defines no function `name`.
        """
        canonical = self._canonical(name)
        definition = self.functions.get(canonical)
        if definition is None or canonical not in self.state.functions:
            # A name declared a variable since keeps its definition, but is no function.
            return None
        tree = definition.tree(canonical)
        text = write_expression(tree)
        return text, self._reading_back(text, tree)

    # -- what the Declare screens will take --------------------------------

    def declarable(self, name: str) -> bool:
        """Whether `name` may be declared.

        It must be a single name, multi-character even in Character input mode (so this is
        a lexical check, not a parse), and not a pre-defined function or constant, which
        can't be redeclared (manual sections 4.10 and 4.12).

        Names are case-distinct, so another spelling of a built-in's name (`perm`
        beside `PERM`) may be declared. Names the session itself defined may be
        redeclared, which is how `Declare Variable` turns a user function back into a
        variable and vice versa.
        """
        if not is_name(name):
            return False
        return not reserved(name, function=True)

    def _is_the_users(self, name: str) -> bool:
        """Whether `name` is one the session's own lines declared."""
        return name in self.state.functions or name in self.state.variables

    def _canonical(self, name: str) -> str:
        """The recorded form of a name typed on a Declare line, regardless of case."""
        return self.state.lookup(name) or name

    def reads(self, text: str) -> None:
        """Raise `DeriveSyntaxError` unless `text` is an expression.

        Used by commands that collect expressions one at a time, so each vector element
        is checked as it is entered.
        """
        self._parse(text)

    def is_bound(self, text: str) -> bool:
        """Whether `text` is something an interval bound may say.

        Like the original, this accepts a number or an infinity: `-5`, `1/2` and `2.5`,
        but not `a + 1`.
        """
        try:
            node = parse_expression(text, self.state).node
        except DeriveSyntaxError:
            return False
        return _is_bound(node)

    def definition_variables(self, definition: str) -> tuple[str, ...]:
        """The variables in `definition`, most main first.

        `Declare Function` uses these as the parameters. Variables with assigned values
        count, since they are still written as variables; constants and function names
        don't.

        Raises `DeriveSyntaxError` when `definition` does not parse.
        """
        if not definition.strip():
            return ()
        node = self._parse(definition).node
        return engine.main_order(
            (
                str(found.value)
                for found in _subtrees(node)
                if found.kind is Kind.NAME and self._is_variable(str(found.value))
            ),
            self.order,
        )

    def _is_variable(self, name: str) -> bool:
        """Whether `name` is free to be a variable, or is a pre-defined name."""
        known = self.state.resolve(name)
        return known is None or not (
            known.is_function or known.is_constant or known.is_keyword_operator
        )

    # -- removing ----------------------------------------------------------

    def numbered(self, number: int) -> Entry | None:
        """The entry labelled `number`, or None when the history holds no such.

        Labels don't correspond to positions after removing and unremoving, so they are
        looked up.
        """
        return next(
            (
                entry
                for entry in self.entries
                if isinstance(entry, Entry) and entry.number == number
            ),
            None,
        )

    def remove(self, first: int, last: int) -> int:
        """Take out the block `first` and `last` delimit, and say how many went.

        The labels delimit a physically contiguous block, which needn't be numerically
        contiguous, since unremove can put entries out of order. Either end may come
        first; the same label twice removes one entry. Prose within the block goes with
        it.

        The removed entries replace the unremove buffer. Labels are not reused and
        nothing is renumbered, except that taking out the last expression restarts
        labels at 1, as emptying the history does in the original (a restored entry
        whose label was taken since gets a fresh one). Definitions made by the removed
        lines remain in effect.

        The selection moves to the entry now in the block's place, or to the last entry
        if the block was at the end.

        Raises `KeyError` when either label names no entry.
        """
        start = self._index_of(first)
        stop = self._index_of(last)
        return self._remove_span(min(start, stop), max(start, stop))

    def remove_highlighted(self) -> int:
        """Take out the highlighted entry, as `remove` does, and say how many went.

        This is how prose, which has no label, is removed on its own.
        """
        if self.selected is None:
            return 0
        return self._remove_span(self.selected, self.selected)

    def delete_highlighted(self) -> int:
        """Take out every highlighted entry whole, however little of it is highlighted,
        and renumber, as Derive 6's Delete does; say how many went.

        They go to the unremove buffer together, in the order they stood, as `remove`
        puts a block there, and `unremove` puts them back and renumbers again, so that
        a worksheet whose labels Delete kept in sequence stays so.
        """
        count = self._remove_at(self.selection)
        if count:
            self.renumber()
            self.renumbered = True
        return count

    def _remove_span(self, start: int, stop: int) -> int:
        """Take out the entries from index `start` to `stop`; see `remove`."""
        return self._remove_at(range(start, stop + 1))

    def _remove_at(self, indices: Iterable[int]) -> int:
        """Take out the entries at `indices`, which need not be adjacent, as `remove`
        takes out a block; the selection moves to the entry now in the first one's
        place."""
        taken = set(indices)
        if not taken:
            return 0
        self.renumbered = False
        self.removed = [item for at, item in enumerate(self.entries) if at in taken]
        self.entries[:] = [
            item for at, item in enumerate(self.entries) if at not in taken
        ]
        if not any(isinstance(entry, Entry) for entry in self.entries):
            self._next_number = 1
        first = min(taken)
        self.selected = min(first, len(self.entries) - 1) if self.entries else None
        self.route = ()
        return len(self.removed)

    def unremove(self, before: int | None = None) -> int:
        """Put the removed expressions back, and say how many came.

        They go before the entry labelled `before`; None (typing `end` in the field)
        appends them at the end.

        The buffer is kept, so a block can be restored repeatedly. A restored entry keeps
        its label if free and gets a fresh one otherwise, so labels stay unique. The next
        authored entry is numbered past every label in the history. What
        `delete_highlighted` took out is put back renumbering, as it was taken out.

        The selection moves to the entry the block went before, or to the last restored
        entry if they went at the end.

        Raises `KeyError` when `before` names no entry.
        """
        at = len(self.entries) if before is None else self._index_of(before)
        return self._unremove_at(at, before is None)

    def unremove_highlighted(self) -> int:
        """Put the removed expressions back before the highlighted entry, as `unremove`
        does, and say how many came.

        This is how they go before prose, which has no label to name.
        """
        if self.selected is None:
            return self.unremove()
        return self._unremove_at(self.selected, False)

    def _unremove_at(self, at: int, at_end: bool) -> int:
        """Put the removed expressions back at index `at`; see `unremove`."""
        taken = {entry.number for entry in self.entries if isinstance(entry, Entry)}
        restored = [self._relabelled(entry, taken) for entry in self.removed]
        self.entries[at:at] = restored
        self._next_number = max(self._next_number, max(taken, default=0) + 1)
        if self.renumbered:
            self.renumber()
        following = at + len(restored)
        self.selected = following - 1 if at_end else following
        self.route = ()
        return len(restored)

    def _index_of(self, number: int) -> int:
        """The index of the entry labelled `number`."""
        for index, entry in enumerate(self.entries):
            if isinstance(entry, Entry) and entry.number == number:
                return index
        raise KeyError(number)

    def _relabelled(self, entry: Item, taken: set[int]) -> Item:
        """`entry` under its own label, or under a fresh one when that is taken.

        `taken` holds labels in use, including ones restored so far, and gains the label
        assigned. After an emptied history restarts from 1, a fresh label can itself be
        taken, so taken ones are skipped. Prose has no label to keep.
        """
        if isinstance(entry, Note):
            return entry
        if entry.number in taken:
            while self._next_number in taken:
                self._next_number += 1
            entry = replace(entry, number=self._next_number)
            self._next_number += 1
        taken.add(entry.number)
        return entry

    # -- moving ------------------------------------------------------------

    def move_block(self, before: int | None, first: int, last: int) -> int:
        """Put the block `first` and `last` delimit in front of `before`.

        None (typing `end` in the field) moves it to the end. The block is delimited as
        in `remove`.

        Entries keep their labels, leaving them out of sequence for `renumber`. The
        unremove buffer is untouched.

        A destination inside the block does nothing, silently, as in the original.
        Otherwise the highlight moves to the entry the block went before, or to the last
        moved entry if they went at the end.

        Returns how many entries moved (zero in the no-op case).

        Raises `KeyError` when any of the three labels names no entry.
        """
        start = self._index_of(first)
        stop = self._index_of(last)
        return self._move_span(before, min(start, stop), max(start, stop))

    def move_highlighted(self, before: int | None) -> int:
        """Put the highlighted entry in front of `before`, as `move_block` does, and say
        how many entries moved.

        This is how prose, which has no label, is moved on its own.

        Raises `KeyError` when `before` names no entry.
        """
        if self.selected is None:
            return 0
        return self._move_span(before, self.selected, self.selected)

    def _move_span(self, before: int | None, start: int, stop: int) -> int:
        """Put the entries from index `start` to `stop` in front of `before`; see
        `move_block`."""
        at = len(self.entries) if before is None else self._index_of(before)
        if start <= at <= stop:
            return 0
        block = self.entries[start : stop + 1]
        del self.entries[start : stop + 1]
        if at > stop:
            at -= len(block)
        self.entries[at:at] = block
        self.selected = len(self.entries) - 1 if before is None else at + len(block)
        self.route = ()
        return len(block)

    # -- managing ----------------------------------------------------------

    def renumber(self) -> None:
        """Label the entries 1, 2, 3 ... in the order they physically sit.

        This fixes the sequence after `moVe`, `Remove` and `Unremove`. References to moved
        labels in annotations are updated, as the manual promises "provided the numbers
        are preceded by the # character".

        Renders are kept, and the selection stays put, since relabeling changes no
        expression's shape. Prose has no label, and keeps none.

        The next authored entry is numbered one past the new last label.
        """
        numbered = [entry for entry in self.entries if isinstance(entry, Entry)]
        if not numbered:
            return
        moved = {
            entry.number: number
            for number, entry in enumerate(numbered, start=1)
            if entry.number != number
        }
        self._next_number = len(numbered) + 1
        if not moved:
            return
        labels = iter(range(1, len(numbered) + 1))
        self.entries = [
            entry
            if isinstance(entry, Note)
            else replace(
                entry,
                number=next(labels),
                annotation=_rewrite_annotation(entry.annotation, moved.get),
            )
            for entry in self.entries
        ]

    def copied(self) -> str | None:
        """The text Ctrl-C copies of the highlighted entries, or None when nothing is
        highlighted.

        The entries are written in the order they stand, a blank row between each two,
        so that `paste_items` reads them back as they were, here or in another session.
        An expression is laid out on rows as the Author line lays it out (see
        `highlighted_layout`), its first row at the left edge and the others indented;
        of an expression highlighted alone, only the highlighted part is written. Prose
        is written as a math file writes it, a quoted string per paragraph in the HTML
        subset, the paragraphs on consecutive rows.
        """
        indices = self.selection
        pieces: list[str] = []
        for index in indices:
            item = self.entries[index]
            if isinstance(item, Note):
                records = worksheet.text_records(item.prose)
                pieces.append("\n".join(record.text for record in records))
            elif len(indices) == 1:
                layout = self.highlighted_layout()
                if layout is None:
                    return None
                pieces.append(layout)
            else:
                pieces.append(laid_out(item.text, item.node, "", item.node))
        return "\n\n".join(pieces) if pieces else None

    def paste_items(self, text: str) -> list[str | Prose]:
        """What `text`, as `copied` writes it or as typed, holds to paste: the text of
        each expression, and each piece of prose.

        A row at the left edge starts an expression, and an indented row continues the
        one above it, as does a row after an expression still `unfinished` (an open
        bracket, a trailing operator). A row that is a single string is a paragraph of
        prose, as in a math file; consecutive ones are the paragraphs of one text,
        which a blank row ends. Blank rows mean nothing else. Indentation common to all
        the rows is not counted.

        Whether an expression is unfinished is read in Word input mode, as `paste`
        reads it.
        """
        items: list[str | Prose] = []
        rows: list[str] | None = None
        paragraphs: list[Paragraph] | None = None

        def close() -> None:
            nonlocal rows, paragraphs
            if rows is not None:
                items.append("\n".join(rows))
            if paragraphs is not None:
                items.append(Prose(tuple(paragraphs)))
            rows = paragraphs = None

        def unfinished(rows: list[str]) -> bool:
            with self._in_word_mode():
                return self.unfinished("\n".join(rows))

        for row in textwrap.dedent(text).splitlines():
            row = row.rstrip()
            if not row:
                if paragraphs is not None:
                    close()
                continue
            indented = row[0].isspace()
            if rows is not None and (indented or unfinished(rows)):
                rows.append(row)
                continue
            paragraph = None if indented else worksheet.paragraph_in(row)
            if paragraph is None:
                close()
                rows = [row]
                continue
            if paragraphs is None:
                close()
                paragraphs = []
            paragraphs.append(paragraph)
        close()
        return items

    def pastes_values(self, text: str) -> bool:
        """Whether an expression `text` pastes has a trailing `=`, asking for its value,
        which only `paste_value` computes. One that doesn't read doesn't. It is read in
        Word input mode, as `paste` reads it."""
        with self._in_word_mode():
            for item in self.paste_items(text):
                if isinstance(item, str):
                    try:
                        if self.shows_value(item):
                            return True
                    except DeriveSyntaxError:
                        pass
        return False

    def paste(self, text: str) -> list[Item]:
        """Enter what `text` holds (see `paste_items`) before the first highlighted
        entry, as Derive 6 pastes an expression, and renumber; see `_pasting`.

        Each expression is entered as typed on the Author line, a trailing `=` making
        it the `showvalue` that `author` enters, except that it is read in Word input
        mode whatever the session's, as a file is (see `_in_word_mode`). What Rederive
        copies writes every product out, so a run of letters in it is one name, and it
        reads the same whatever mode the session it is pasted into is in: `COLLATZ(27)`
        names `COLLATZ`, not seven letters. A pasted `InputMode` assignment sets the
        session's mode, which applies once the paste is done, not to the entries pasted
        after it.

        Raises `DeriveSyntaxError`, entering nothing at all, if any expression doesn't
        parse.
        """
        with self._in_word_mode(), self._pasting() as pasted:
            items = self.paste_items(text)
            for item in items:
                pasted.append(
                    self._note(item) if isinstance(item, Prose) else self.author(item)
                )
        return pasted

    async def paste_value(self, text: str) -> list[Item]:
        """Enter what `text` holds as `paste` does, in Word input mode, computing the
        value of each expression with a trailing `=` beside it (see `show_value`)."""
        with self._in_word_mode(), self._pasting() as pasted:
            items = self.paste_items(text)
            for item in items:
                pasted.append(
                    self._note(item)
                    if isinstance(item, Prose)
                    else await self.show_value(item)
                )
        return pasted

    @contextmanager
    def _pasting(self) -> Iterator[list[Item]]:
        """Collect the entries appended inside into the list given, and then move them
        in front of the first highlighted entry; see `_placed`.

        If anything fails, the session goes back to how it was before, the definitions
        and declarations of the lines entered so far included, and the error goes on.
        """
        indices = self.selection
        before = self.entries[indices[0]] if indices else None
        undo = self.snapshot()
        pasted: list[Item] = []
        try:
            yield pasted
        except BaseException:
            self.return_to(undo)
            raise
        pasted[:] = self._placed(pasted, before)

    def _placed(self, pasted: list[Item], before: Item | None) -> list[Item]:
        """Move `pasted`, just appended, in front of `before`, renumber, and highlight
        them together, the cursor on the last.

        With nothing to go before, they stay at the end, and nothing is renumbered.
        Their place is taken in the order of the entries, so they are numbered again in
        that order, as `renumber` numbers them, and the annotations naming them follow.
        """
        if not pasted:
            return []
        moved = {id(item) for item in pasted}
        if before is not None:
            self.entries = [item for item in self.entries if id(item) not in moved]
            at = next(at for at, item in enumerate(self.entries) if item is before)
            self.entries[at:at] = pasted
        indices = [at for at, item in enumerate(self.entries) if id(item) in moved]
        if before is not None:
            self.renumber()
        self.selected = indices[-1]
        self.route = ()
        if len(indices) > 1:
            self.anchor = indices[0]
            self.extra = frozenset(indices[:-1])
        return [self.entries[index] for index in indices]

    def annotate(self, number: int, annotation: str) -> None:
        """Say where the entry labelled `number` came from.

        This edits the same field as the automatic `User` and `Simp(#3)`, shown in the
        status line and written by `Transfer Save Derive`. Nothing is appended and the
        selection does not move.

        Raises `KeyError` when `number` names no entry.
        """
        index = self._index_of(number)
        entry = self.entries[index]
        assert isinstance(entry, Entry)
        self.entries[index] = replace(entry, annotation=annotation.strip())

    def _assigned_order(self, value: str) -> tuple[str, ...] | None:
        """The order list `VariableOrder := value` assigns, or None if `value` is not
        one. Quoted names are names, `"dx"`, and a repeated name counts once, at its
        first place."""
        written = value.strip().removeprefix("[").removesuffix("]")
        words = written.replace(worksheet.QUOTE, " ").replace(",", " ").split()
        return self.order_list(" ".join(dict.fromkeys(words)))

    def order_list(self, text: str) -> tuple[str, ...] | None:
        """The variable order list `text` spells, or None when it is not one.

        The words are variable names separated by spaces or commas, canonicalized as in
        an expression, so `X` becomes `x` unless `CaseMode := Sensitive`. A word that is
        not a variable name, or a repeated variable, rejects the whole line. An empty
        line gives an empty list, ordering all variables alphabetically.

        The original stores whatever is typed (`q 2 + w` verbatim), but reproducing that
        would be a bug, not fidelity.
        """
        names: list[str] = []
        for word in text.replace(",", " ").split():
            if not self.declarable(word) or self.state.is_function(word):
                return None
            name = self.state.canonical_variable(word)
            if name in names:
                return None
            names.append(name)
        return tuple(names)

    # -- files -------------------------------------------------------------

    def save(self, path: Path, first: int | None = None, last: int | None = None) -> int:
        """Write the history to `path`, and say how many entries went.

        `first` and `last` bound the label numbers written (the Range option); by
        default the whole history is written. Annotations and line length follow the
        `Transfer Save Options` settings.

        Entries are written from their trees, so `x (x + 1)` is saved as `x*(x+1)`, as in
        the original. Prose is written as `worksheet` describes, and so are the hidden
        definitions, which a whole history is written with (see `hidden`).

        The notice says how many hidden definitions were written, if any.
        """
        records = self._records(first, last)
        platform.current().storage().write(path, self._file_text(records))
        self.file = path
        self.owned.add(worksheet.absolute(path))
        block = list(self._block(first, last))
        notices = []
        hidden = sum(record.annotation == worksheet.HIDDEN for record in records)
        if hidden:
            expressions = sum(isinstance(entry, Entry) for entry in block)
            saved = [_counted(hidden, "hidden definition")]
            if expressions:
                saved.insert(0, _counted(expressions, "expression"))
            notices.append(f"Saved {' and '.join(saved)}")
        if self._unsaved_objects:
            self._unsaved_objects = False
            notices.append(UNSAVED_OBJECTS)
        if notices:
            self.notice = "; ".join(notices)
        return len(block)

    def written(self, first: int | None = None, last: int | None = None) -> str:
        """The file `save` would write, without writing it anywhere.

        A browser puts the same text in a shared link, so a worksheet reads identically
        from either.
        """
        return self._file_text(self._records(first, last))

    def _records(self, first: int | None, last: int | None) -> list[worksheet.Record]:
        """The history as a file's records: an expression each, with its note, and a
        paragraph of prose each; and after the whole history, a hidden definition each.

        A block of the history is written without hidden definitions, as it is not the
        worksheet the definitions are hidden from.
        """
        # A cleared function can still be defined on the page. It will
        # be in force again when the next expression is read back, and
        # in insensitive mode F can take the name of the variable f.
        functions = {fold(name) for name in self.state.functions}
        records: list[worksheet.Record] = []
        for entry in self._block(first, last):
            if isinstance(entry, Note):
                records.extend(worksheet.text_records(entry.prose))
            else:
                functions.update(
                    fold(str(node.value))
                    for node in _defining(entry.node)
                    if node.kind is Kind.FUNDEF
                )
                text = _saved_expression(entry.node, functions)
                records.append(worksheet.Record(text, self._noted(entry)))
        if first is None and last is None:
            records += [
                worksheet.hidden_record(_saved_expression(tree, functions))
                for tree in self.hidden()
            ]
        return records

    def hidden(self) -> list[Node]:
        """The trees of the hidden definitions: those in force that no entry of the
        history makes, as a save writes them.

        A definition is hidden when reading the history's entries into a session of
        their own would not leave it in force as it is here (see `_page`): an entry
        since removed made it, perhaps over the definition of an entry still there, or
        a file loaded by a `LOAD` line since removed, or a program, or a worksheet's
        state; or an entry made it that a later one on the page overrides, as after
        moving entries. Written after the entries and read after them, the hidden
        definitions are what is in force once a save is read back.

        Only what is in force counts: a function's definition where the name is a
        function, and a variable's value and domain where it is a variable. Neither a
        definition the same as the pre-defined library's, which every session has, nor
        a variable declared without a value, which holds nothing, is hidden.
        """
        return self._hidden(self._page()[0]).trees()

    def _page(self) -> tuple[_Definitions, dict[str, list[Node]]]:
        """The definitions the history's entries make, read in order into a session
        that has none, and the trees that make each name's, in order.

        An entry makes what entering it makes (see `_define`), and a `LOAD` line also
        what its file defined when the line loaded it (see `loaded`). Nothing is parsed,
        computed or loaded.
        """
        page = _Definitions()
        making: dict[str, list[Node]] = {}
        for entry in self.entries:
            if not isinstance(entry, Entry):
                continue
            for found in _defining(entry.value):
                name = _defined_by(found)
                if name is None or (found.kind is Kind.ASSIGN and _is_setting(found)):
                    continue
                page.make(found)
                making.setdefault(name, []).append(found)
            for call in _load_calls(entry.node):
                loaded = self.loaded.get(str(call.children[1].value))
                if loaded is None:
                    continue
                page.take(loaded)
                for tree in loaded.trees():
                    name = _defined_by(tree)
                    if name is not None:
                        making.setdefault(name, []).append(tree)
        return page, making

    def _hidden(self, page: _Definitions) -> _Definitions:
        """The session's definitions in force that `page`, the definitions the history
        makes, does not hold as they are here (see `hidden`).

        A variable's value and domain go together: where either is hidden, both are,
        so that the value read back does not take away the domain declared after it.
        """
        hidden = _Definitions()
        for name, definition in self.functions.items():
            if name not in self.state.functions or _same_definition(
                definition, page.functions.get(name)
            ):
                continue
            if self._library_function(name, definition):
                continue
            hidden.functions[name] = definition
        for name in dict.fromkeys([*self.assignments, *self.domains]):
            if name in self.state.functions:
                continue
            value, domain = self.assignments.get(name), self.domains.get(name)
            if _same_part(value, page.assignments.get(name)) and _same_domain(
                domain, page.domains.get(name)
            ):
                continue
            if domain is None and self._library_value(name, value):
                continue
            if value is not None:
                hidden.assignments[name] = value
            if domain is not None:
                hidden.domains[name] = domain
        return hidden

    def _library_function(self, name: str, definition: engine.Definition) -> bool:
        """Whether the pre-defined library, in force for `name`, defines the function
        so, perhaps with its parameters named otherwise (see `_renamed_definition`)."""
        if name in self.state.withdrawn or name not in library.FUNCTIONS:
            return False
        if name in library.COMPUTED:
            return False
        return _renamed_definition(definition, engine.library_definition(name))

    def _library_value(self, name: str, value: Node | None) -> bool:
        """Whether the pre-defined library, in force for `name`, gives the variable
        `value`."""
        if name in self.state.withdrawn or name not in library.VARIABLES:
            return False
        return _same_part(value, engine.library_definition(name).body)

    def _file_text(self, records: Iterable[worksheet.Record]) -> str:
        """Records as a math file, laid out the way the save settings ask for.

        With the State option, the file starts with the settings, one `Name := Value`
        record each, in the order Derive 6 writes them, so that reading the file back
        restores them before reading the entries, as in Derive.
        """
        if self.settings["SaveState"] == "Save":
            records = [*self._setting_records(), *records]
        return worksheet.write(
            records,
            length=int(self.settings["SaveLength"]),
            annotations=self.settings["SaveAnnotation"] == "Save",
        )

    def _setting_records(self) -> list[worksheet.Record]:
        """The settings as the records of a file, a radix by its name where it has
        one."""
        records = []
        for setting in _SAVED_SETTINGS:
            if setting == state.ORDER:
                value = "[" + ", ".join(self.order) + "]"
            else:
                held = self.settings[setting]
                value = _RADIX_NAMES.get(held, str(held)) if setting in _RADICES else held
            records.append(worksheet.Record(f"{setting} := {value}"))
        return records

    def _block(self, first: int | None, last: int | None) -> Iterator[Item]:
        """The entries a save writes: the label numbers `first` to `last`.

        Prose goes with the expression after it, which it usually introduces, or with
        the one before it at the end of the history.
        """
        if first is None and last is None:
            yield from self.entries
            return
        owners: list[Entry | None] = []
        owner: Entry | None = None
        for entry in reversed(self.entries):
            if isinstance(entry, Entry):
                owner = entry
            owners.append(owner)
        owners.reverse()
        owner = None
        for entry, after in zip(self.entries, owners, strict=True):
            if isinstance(entry, Entry):
                owner = entry
            label = entry if isinstance(entry, Entry) else after or owner
            if label is None:
                continue
            if (first is None or label.number >= first) and (
                last is None or label.number <= last
            ):
                yield entry

    @staticmethod
    def _noted(entry: Entry) -> str | None:
        """What to write above `entry`; a line the user wrote needs nothing."""
        return None if entry.annotation == AUTHORED else entry.annotation

    def save_source(
        self,
        path: Path,
        language: Language,
        first: int | None = None,
        last: int | None = None,
    ) -> int:
        """Write the history to `path` as `language` source, and say how many went.

        The same records as `save`, in another notation. Range and the annotation option
        apply, but line length doesn't, since no target language minds long lines.
        Annotations go after the language's comment marker, and so does prose, a line of
        it each.
        """
        entries = list(self._block(first, last))
        comment = f"{language.comment} "
        text = worksheet.write(
            [
                worksheet.Record(_commented(entry.prose, comment))
                if isinstance(entry, Note)
                else worksheet.Record(
                    write_source(entry.node, language), self._noted(entry)
                )
                for entry in entries
            ],
            length=None,
            annotations=self.settings["SaveAnnotation"] == "Save",
            comment=comment,
        )
        platform.current().storage().write(path, text)
        self.file = path
        self.owned.add(worksheet.absolute(path))
        return len(entries)

    def save_markdown(
        self, path: Path, first: int | None = None, last: int | None = None
    ) -> int:
        """Write the history to `path` as a Markdown document, and say how many went.

        The same entries as `save`, each typeset in LaTeX as the screen draws it, with
        its number, and prose as Markdown text; see `markdown`. Range and the annotation
        option apply.
        """
        entries = list(self._block(first, last))
        annotations = self.settings["SaveAnnotation"] == "Save"
        text = markdown.write(
            (
                entry.prose
                if isinstance(entry, Note)
                else (
                    entry.number,
                    self._noted(entry) if annotations else None,
                    entry.node,
                    self._drawing(entry.exact, entry.digits),
                )
                for entry in entries
            ),
        )
        platform.current().storage().write(path, text)
        self.file = path
        self.owned.add(worksheet.absolute(path))
        return len(entries)

    def print_document(self, path: Path, chosen: Sequence[int] | None = None) -> int:
        """Write the history to `path` as a PDF document to print, and say how many
        entries went.

        Every entry, or those at the indices `chosen`, as `printout_pages` lays them
        out. `file` is not updated, since a printout is not the worksheet and can't be
        read back.
        """
        document = printout.document(self.printout_pages(chosen), path.stem)
        platform.current().storage().export(path, document, printout.MEDIA_TYPE)
        self.owned.add(worksheet.absolute(path))
        return len(self.entries) if chosen is None else len(chosen)

    def print_pages(
        self,
        done: Callable[[str], None],
        chosen: Sequence[int] | None = None,
        preview: bool = False,
    ) -> None:
        """Print the history, or the entries at the indices `chosen`, through the
        environment's print dialog, with a preview first if `preview`. How it went is
        reported to `done`."""
        title = self.file.stem if self.file is not None else "Rederive"
        pages = self.printout_pages(chosen)
        platform.current().print_pages(pages, title, preview, done)

    def printout_pages(self, chosen: Sequence[int] | None = None) -> list[pdf.Page]:
        """The pages of every entry, or those at the indices `chosen`, drawn as the
        screen draws them on pages as the print options lay them out, with expressions
        too wide for a page broken into lines; see `printout`."""
        if chosen is None:
            entries = list(self.entries)
        else:
            entries = [self.entries[index] for index in sorted(chosen)]
        annotations = self.settings["PrintAnnotation"] == "Print"
        return printout.pages(
            (
                entry.prose
                if isinstance(entry, Note)
                else (
                    entry.number,
                    self._noted(entry) if annotations else None,
                    entry.node,
                    self._drawing(entry.exact, entry.digits),
                )
                for entry in entries
            ),
            printout.Page(
                str(self.settings["PrintPaper"]),
                self.settings["PrintOrientation"] == "Landscape",
                int(self.settings["PrintSize"]),
            ),
        )

    def save_state(self, path: Path) -> None:
        """Write every system control setting to `path`, and the order list.

        `file` is not updated, since a state file is not the worksheet.
        """
        platform.current().storage().write(path, self.state_written())

    def state_written(self) -> str:
        """The state file `save_state` would write, without writing it anywhere.

        The settings counterpart of `written`: a browser tab stores its settings as the
        text a file would hold.
        """
        return state.write(self.settings, self.order)

    def load_state(self, path: Path) -> int:
        """Apply the settings in `path`, and say how many lines would not take.

        The order list is restored too. It is validated here rather than in the file
        reader, because what counts as a variable name depends on the symbol table, and
        an invalid one counts as a refused line.

        The history is unchanged: existing entries keep their renders, and only new
        ones reflect the new settings.
        """
        refused, ordering = state.read(worksheet.text_of(path), self.settings)
        if ordering is None:
            return refused
        names = self.order_list(ordering)
        if names is None:
            return refused + 1
        self.order = names
        return refused

    def load(self, path: Path) -> LoadReport:
        """Replace the history with the expressions in `path`.

        Numbering restarts at one, as in the original. Existing definitions remain
        (clearing them is a separate command), and the file's definitions are applied as
        it is read.

        Returns what could not be taken as it was, for the message line.

        The file is read before the history is cleared, so a bad path loses nothing.

        A Derive for Windows worksheet loads too; see `_read_worksheet`.

        A math file loaded is the session's own (see `owns`), saved again without a
        question, but not a Derive for Windows worksheet, which is saved elsewhere.
        """
        contents = worksheet.read(path)
        self.entries = []
        self.selected = None
        self.route = ()
        self._next_number = 1
        report = self._read(path, contents)
        if not isinstance(contents, dfw.Worksheet):
            self.owned.add(worksheet.absolute(path))
        return report

    def owns(self, path: Path) -> bool:
        """Whether `path` is a file this session wrote or loaded as its worksheet,
        which a save may replace without asking.

        A file merged is not: the worksheet didn't come from it, and replacing a
        fragment with the whole worksheet is worth a question. Nor is a data or utility
        file, or a demonstration.
        """
        return worksheet.absolute(path) in self.owned

    def merge(self, path: Path) -> LoadReport:
        """Append the expressions in `path` to the history.

        Numbering continues, and a line means what it would mean typed at that point, as
        in DOS Derive: a `#3` in it names the session's entry 3. Derive and Rederive save
        an expression with its references replaced, so a file whose expressions have
        them was written by hand, to go with the session it is merged into. The labels in
        annotations were written with the file and name its lines, so they are renamed to
        the numbers those lines get here.
        """
        return self._read(path, worksheet.read(path))

    def load_utility(self, path: Path) -> LoadReport:
        """Take the definitions in `path` without showing them.

        A utility file is a library whose definitions should become available, not
        appear on screen. Nothing is appended, numbering is unchanged, and `file` keeps
        naming the current worksheet. A line that doesn't parse is reported by the name
        it would have defined. Its settings apply, and a `LOAD` line in it loads its file
        in turn; other expressions, such as a string serving as a caption, are left out.

        The file is read in Word input mode (see `reading_file`), and a line may call a
        function defined further down (see `_defining_ahead`).

        Of a Derive for Windows worksheet, the definitions taken are those its session
        had when it was saved, and its settings are left alone.
        """
        contents = worksheet.read(path)
        report = LoadReport()
        if isinstance(contents, dfw.Worksheet):
            lines = [
                line
                for line in contents.state
                if line is None or dfw.setting_of(line) is None
            ]
            with self._reading_worksheet():
                restored = self._restore(lines)
            report.unreadable = restored.not_restored
            report.refused = restored.refused
            report.ignored = restored.ignored
            return report
        source = Source.from_file(contents, str(path))
        lines = [source.text[start:stop].strip() for start, stop in source_lines(source)]
        with self.reading_file(path), self._defining_ahead(lines):
            for line in lines:
                try:
                    result = parse_expression(line, self.state)
                except UNREADABLE:
                    refused = self._refused_in(line)
                    if refused is not None:
                        report.refused += refused
                    else:
                        report.unreadable.append(_defined_name(line))
                    continue
                declarations = _on_input(result.node, result.declarations)
                report.ignored += self._declared(declarations)
                self._define(result.node, result.declarations)
                report.extend(self._perform_loads(result.node))
        return report

    def _perform_loads(self, node: Node) -> LoadReport:
        """Load the files an entered line names, if it is a `LOAD` of a string, or a
        vector of nothing else, and say what could not be found or taken.

        A `LOAD` anywhere else, or of anything but a string, loads when the line is
        simplified.

        What each file defined is kept in `loaded`, as the definitions of the line.
        """
        report = LoadReport()
        for call in _load_calls(node):
            written = str(call.children[1].value)
            before = self._held.copy()
            report.extend(self._loaded(written)[1])
            self.loaded[written] = self._held.since(before)
        return report

    def _loaded(self, written: str) -> tuple[bool, LoadReport]:
        """Do what `LOAD(written)` does: load the file the string names, as a utility
        file, and say whether one was found, and what of it could not be taken.

        Where the file is looked for is up to `worksheet.located`: beside the file
        being read, if any, and the current worksheet's, among other places. A file
        already being read, as by a file that loads itself, is not read again; that is
        no failure. Nothing is ever fetched from elsewhere.
        """
        near = [self._loading[-1].parent] if self._loading else []
        for known in (self.file, self.source):
            if known is not None:
                near.append(known.parent)
        path = worksheet.located(written, near)
        report = LoadReport()
        if path is None:
            return False, self._unfound(report, written)
        if any(worksheet.same_file(path, other) for other in self._loading):
            return True, report
        try:
            report.extend(self.load_utility(path))
        except OSError:
            return False, self._unfound(report, written)
        return True, report

    def _unfound(self, report: LoadReport, written: str) -> LoadReport:
        """Add the file `LOAD(written)` could not find to `report`, and to `unfound`."""
        name = worksheet.file_name(written)
        report.missing.append(name)
        if name not in self.unfound:
            self.unfound.append(name)
        return report

    @contextmanager
    def reading_file(
        self, path: Path | None = None, typed: bool = False
    ) -> Iterator[None]:
        """Read what happens inside as a file.

        `path` is the file read, if any, beside which a `LOAD` in it looks first.

        As in Derive 6, a file (a utility file, a worksheet) is read in Word input mode
        from its first line to its last, whatever the session's mode: SOLVE.MTH uses `xk`
        as one variable, not `x*k`. A line that assigns `InputMode` sets the session's
        mode, which applies once the file is read, not to the lines after it. In DOS
        Derive 4.11 it governs the lines after it; following Derive 6 instead is the
        maintainer's decision: Rederive reads Derive 6's files, and Derive 6 misreads a
        DOS file that relies on the switch as well.

        A demonstration's steps are `typed`: as in Derive, each is read as if typed on
        the Author line, in the session's mode, which a step that assigns `InputMode`
        changes for the steps after it.
        """
        if path is not None:
            self._loading.append(path)
        try:
            if typed:
                yield
            else:
                with self._in_word_mode():
                    yield
        finally:
            if path is not None:
                self._loading.pop()

    @contextmanager
    def _reading_worksheet(self) -> Iterator[None]:
        """Read Derive's saved notation, both the state and the displayed lines.

        A line may have used a variable before a function took its name. The
        saved state already knows the function when even the first line is read.
        """
        with self.reading_file():
            restoring, self.state.restoring = self.state.restoring, True
            try:
                yield
            finally:
                self.state.restoring = restoring

    @contextmanager
    def _in_word_mode(self) -> Iterator[None]:
        """Lex what happens inside in Word input mode, whatever the session's mode,
        as a file and a paste are read.

        A line inside that assigns `InputMode` sets the session's mode, which applies
        once this is over, not to the lines after it. The session's mode is back in
        force afterwards, however this is left.
        """
        reading = self._reading_file
        self._reading_file = True
        self.state.declare(SettingDeclaration("InputMode", str(InputMode.WORD)))
        try:
            yield
        finally:
            self._reading_file = reading
            if not reading:
                setting = str(self.settings["InputMode"])
                self.state.declare(SettingDeclaration("InputMode", setting))

    @contextmanager
    def _defining_ahead(self, lines: Iterable[str]) -> Iterator[None]:
        """Declare the functions `lines` define while they are read.

        A line may then call a function defined further down the file, which Derive
        would read as a product. A function whose definition is not read is declared no
        longer afterwards.
        """
        functions = dict(self.functions)
        bindings = self._predeclared(
            line for line in lines if (head := _head(line)) and head[1] is not None
        )
        # A forward declaration lets f(x) parse as a call, but must not
        # turn an earlier f - 1 into f(-1). The actual declaration replaces
        # this temporary FunctionInfo and permits signed bare arguments.
        for name, binding in bindings.items():
            if binding.function is None:
                info = self.state.functions[name]
                self.state.functions[name] = replace(info, forward=True)
        try:
            yield
        finally:
            for name, binding in bindings.items():
                if self.functions.get(name) is functions.get(name):
                    self.state.rebind(binding)

    def load_data(self, path: Path) -> int:
        """Append the matrices in `path`, and say how many blocks would not read.

        As in the original, data is appended rather than replacing the history. A block
        containing a non-number is skipped and counted.
        """
        skipped = 0
        for block, annotation in data.blocks(worksheet.text_of(path)):
            try:
                result, exact = self._authored(data.matrix(block))
            except (ValueError, DeriveSyntaxError):
                skipped += 1
                continue
            self._append(result.source.text, result.node, annotation or AUTHORED, exact)
        self.file = path
        return skipped

    # -- demonstrations ----------------------------------------------------

    def begin_demonstration(
        self,
        path: Path,
        contents: str | dfw.Worksheet,
        action: Action = Action.SIMPLIFY,
        picks: Sequence[Pick] = (),
    ) -> Demonstration:
        """Start the demonstration `contents`, read from `path`: a script, or a gallery
        if `action` is Plot, or a Derive for Windows worksheet, whose expressions without
        a saved answer `action` computes (see `rederive.model.demonstration`). With
        `picks`, only those of a worksheet's expressions are shown, and `action` computes
        each.

        The history is not cleared: the steps are appended to it. A worksheet's state
        block is restored here, before any step, as loading it restores it, and saving
        afterwards is as after loading it (see `_read_from`). So are a script's hidden
        definitions made before any step, which are no steps.
        """
        report = LoadReport()
        if not isinstance(contents, dfw.Worksheet):
            moves = demonstration.script(contents, action)
            hidden = demonstration.hidden(contents)
            with self.reading_file(path), self._defining_ahead(hidden):
                for line in hidden:
                    self._made_hidden(line, report)
            return Demonstration(path, moves, report, action, tuple(picks))
        with self._reading_worksheet():
            restored = self._restore(contents.state)
            if picks:
                moves = demonstration.picked_moves(contents, picks, action)
            else:
                moves = demonstration.worksheet_moves(contents, self._computes, action)
        report.not_restored = restored.not_restored
        report.refused = restored.refused
        report.ignored = restored.ignored
        report.plots = contents.plots
        report.embedded = contents.embedded
        self._read_from(path, contents)
        return Demonstration(path, moves, report, action, tuple(picks), typed=False)

    def _computes(self, text: str) -> bool:
        """Whether a line of a worksheet, as the session would now read it, computes
        something: it reads, and is no definition, declaration or string, nor a vector of
        nothing else."""
        try:
            node = self._parse(text).node
        except UNREADABLE:
            return False
        return any(
            found.kind not in (Kind.ASSIGN, Kind.FUNDEF, Kind.DOMAIN, Kind.STRING)
            for found in _defining(node)
            if found.kind is not Kind.VECTOR or not found.children
        )

    def next_step(self, demo: Demonstration) -> Computation | None:
        """Make `demo`'s moves up to its next computation, and return that, or None
        once every move is made.

        A line of a script is read as if typed on the Author line, in the session's input
        mode (see `reading_file`); one that doesn't parse is passed over rather than
        stopping the demonstration, there being no line to correct. A line of a
        worksheet is read as loading it reads it, and one that doesn't parse is kept as
        a string, as there, and computes nothing.
        """
        while not demo.done:
            move = demo.moves[demo.at]
            demo.at += 1
            if isinstance(move, dfw.Text):
                self._note(move.prose)
                continue
            if isinstance(move, Defined):
                self._shown_definition(move.text)
                continue
            if isinstance(move, Recomputed):
                source = demo.renamed.get(move.source)
                if source is not None and move.source not in demo.kept:
                    demo.comment = ""
                    request = f"#{source}"
                    return Computation(request, move.action, move.saved.number)
                saved = move.saved
                self._demonstrated(demo, saved.text, saved.annotation, saved.number)
                continue
            if demo.typed:
                try:
                    with self.reading_file(demo.path, typed=True):
                        number = self.author(move.text).number
                except DeriveSyntaxError:
                    continue
            else:
                assert move.annotation is not None and move.number is not None
                number = self._demonstrated(demo, move.text, move.annotation, move.number)
            if isinstance(move, Computed) and number is not None:
                demo.comment = move.comment
                return Computation(
                    f"#{number}",
                    move.action,
                    camera=move.camera,
                    frame=move.frame,
                    over=move.over,
                )
        return None

    def _shown_definition(self, line: str) -> None:
        """Append a definition of a worksheet's state block as an entry.

        It is read as `_restore` read it, which has reported it if it doesn't parse.
        """
        if dfw.missing_value(line):
            return
        with self._reading_worksheet():
            try:
                self._entered(line)
            except UNREADABLE:
                pass

    def _demonstrated(
        self, demo: Demonstration, text: str, annotation: str, number: int
    ) -> int | None:
        """Append the expression numbered `number` in `demo`'s worksheet, as loading the
        worksheet appends it, and return its number here, or None if it was kept as a
        string."""
        annotation = AUTHORED if dfw.typed(annotation) else annotation
        demo.renamed[number] = self._next_number
        with self._reading_worksheet():
            try:
                self._entered(text, annotation, demo.renamed.get)
            except UNREADABLE:
                kept = self._kept(text, annotation, demo.renamed.get)
                demo.kept.add(number)
                refused = self._refused_in(text)
                if refused is not None:
                    demo.report.refused += refused
                else:
                    demo.report.strings.append(kept.number)
                return None
        return demo.renamed[number]

    async def compute_step(self, demo: Demonstration, computation: Computation) -> Entry:
        """Simplify or approximate, as `computation` says, the expression it names.

        It is computed as a line of `demo`'s file, so that a `LOAD` evaluated in it
        looks beside the file.
        """
        run = self.approx if computation.action is Action.APPROXIMATE else self.simplify
        with self.reading_file(demo.path, typed=True):
            entry = await run(computation.request)
        if computation.replaces is not None:
            demo.renamed[computation.replaces] = entry.number
        return entry

    def _read(self, path: Path, contents: str | dfw.Worksheet) -> LoadReport:
        """Append what `path` holds, and report what could not be taken as it was.

        As in Derive, a line that doesn't parse is kept as a string, so that it can be
        corrected and entered again, and the rest of the file is read. It keeps its
        number, so the labels and annotations that refer to the lines after it still
        mean what they meant. The file is read in Word input mode (see `reading_file`),
        and a line may call a function defined further down (see `_defining_ahead`).

        The paragraphs of a text, strings annotated as `worksheet` describes, are one
        entry of prose, which takes no number. A string annotated otherwise, or not at
        all, is an expression, as a caption in Derive's own files is. A hidden definition
        is made without being shown (see `_made_hidden`).
        """
        self.source = path
        if isinstance(contents, dfw.Worksheet):
            report = self._read_worksheet(contents)
            self._read_from(path, contents)
            return report
        source = Source.from_file(contents, str(path))
        offset = self._next_number - 1
        rename = (lambda number: number + offset) if offset else None
        report = LoadReport()
        lines = {
            start: source.text[start:stop].strip() for start, stop in source_lines(source)
        }
        #: The text being read, as the paragraphs of the entry that holds it.
        text: list[Paragraph] | None = None
        with self.reading_file(path), self._defining_ahead(lines.values()):
            for start, line in lines.items():
                written = source.annotations.get(start, AUTHORED)
                paragraph = (
                    worksheet.paragraph_in(line)
                    if written in (worksheet.TEXT, worksheet.MORE_TEXT)
                    else None
                )
                if paragraph is not None:
                    if text is not None and written == worksheet.MORE_TEXT:
                        text.append(paragraph)
                        self.entries[-1] = Note(Prose(tuple(text)))
                    else:
                        text = [paragraph]
                        self._note(Prose(tuple(text)))
                    continue
                text = None
                if written == worksheet.HIDDEN and self._made_hidden(line, report):
                    continue
                annotation = _annotation(written)
                try:
                    result = self._entered(line, annotation, rename, loads=True)
                except UNREADABLE:
                    kept = self._kept(line, annotation, rename)
                    refused = self._refused_in(line)
                    if refused is not None:
                        report.refused += refused
                    else:
                        report.strings.append(kept.number)
                    continue
                report.ignored += result.ignored
                report.extend(result.loaded)
        self.file = path
        return report

    def _made_hidden(self, line: str, report: LoadReport) -> bool:
        """Make the hidden definition a file's `line` holds, as loading a utility file
        makes one, and say whether the line was one.

        A line that defines nothing is not, though annotated as one, as the user may
        annotate an entry so: it is read as an entry. A line that doesn't parse is a
        definition not restored if it has a definition's head.
        """
        try:
            result = parse_expression(line, self.state)
        except UNREADABLE:
            refused = self._refused_in(line)
            if refused is not None:
                report.refused += refused
                return True
            if _head(line) is None:
                return False
            report.not_restored.append(_defined_name(line))
            return True
        if not _defines_only(result.node):
            return False
        report.ignored += self._declared(_on_input(result.node, result.declarations))
        self._define(result.node, result.declarations)
        return True

    def _read_from(self, path: Path, sheet: dfw.Worksheet) -> None:
        """Name the file the history is saved to after reading the worksheet `sheet`
        from `path`, and note whether saving leaves out its plots and embedded objects.

        The worksheet is saved as a math file, never over the binary original: one named
        as a math file leaves the name to be given at the next save.
        """
        self.source = path
        binary_math = path.suffix.lower() == worksheet.SUFFIX
        self.file = None if binary_math else path.with_suffix(worksheet.SUFFIX)
        self._unsaved_objects = bool(sheet.plots or sheet.embedded)

    def _read_worksheet(self, sheet: dfw.Worksheet) -> LoadReport:
        """Append a Derive for Windows worksheet, and restore the state it saved.

        The state block is read first (`_restore`), so that the expressions parse knowing
        the names and settings in effect when they were written. Its expressions are then
        read like a math file's, and each text object becomes an entry of prose, which
        takes no number, as in Derive. A label in an annotation names an expression of
        the worksheet by its number there, which is the number it gets here when the
        worksheet is loaded, and not when it is merged into a history.

        The state block is the session as it was saved, after everything shown was
        entered, so it has the last word, as when the original opens a worksheet: it is
        applied again after the expressions, overriding what they define. A name they
        define that the saved session no longer had is forgotten, unless a line of the
        state block could not be read, as it might have defined that name.

        The report counts the lines of the state block not restored and the settings it
        assigns that changed nothing; none of it is shown.
        """
        report = LoadReport()
        renamed: dict[int, int] = {}
        shown: set[str] = set()
        with self._reading_worksheet():
            restored = self._restore(sheet.state)
            for found in sheet.objects:
                if isinstance(found, dfw.Text):
                    self._note(found.prose)
                    continue
                annotation = AUTHORED if found.typed else found.annotation
                renamed[found.number] = self._next_number
                try:
                    result = self._entered(found.text, annotation, renamed.get)
                except UNREADABLE:
                    kept = self._kept(found.text, annotation, renamed.get)
                    refused = self._refused_in(found.text)
                    if refused is not None:
                        report.refused += refused
                    else:
                        report.strings.append(kept.number)
                    continue
                shown |= _declared_names(result.declarations)
            self._reapply(restored)
        if not restored.not_restored:
            for name in shown - restored.names:
                self._forget(name)
        report.not_restored = restored.not_restored
        report.refused += restored.refused
        report.ignored = restored.ignored
        report.plots = sheet.plots
        report.embedded = sheet.embedded
        return report

    def _restore(self, lines: Iterable[str | None]) -> _Restored:
        """Apply the lines of a worksheet's state block, and say how that went.

        The setting lines are applied first, though they come last, so that `CaseMode`
        and `InputBase` govern how the other lines read, as they did when the worksheet
        was saved. Then every name the other lines define is declared, so that a line
        may use a function defined further down: the lines are sorted by name, so the
        order of the definitions is lost. Then the lines are applied in order, and those
        that failed are tried again while a pass makes progress. A name whose line is
        still refused at the end is declared no longer.

        A line that couldn't be decoded is not restored, and is reported without a name.
        The position of a plot's cross, `hCross := ...` and the like, is plot state, not
        a variable: it is passed over. The lines read as Derive displayed them, with a
        product of a function's name and an operand, `k x`, a product whatever `k` is
        (see `ParseState.restoring`).

        Derive saves the definitions of the utility files it loaded by itself along with
        the user's. One of a function that is built in here is passed over, as the
        built-in computes the same (see `_derives_own`); any other definition of a
        built-in may be the user's, so it is refused and reported.
        """
        restored = _Restored()
        definitions: list[str] = []
        for line in lines:
            if line is None:
                restored.not_restored.append(None)
            elif dfw.missing_value(line):
                # Report the lost state and let any definition in the history stand.
                restored.not_restored.append(_defined_name(line))
            elif _PLOT_STATE.match(line):
                continue
            elif dfw.setting_of(line) is not None:
                if not self._restored(line, restored):
                    restored.ignored += 1
            else:
                definitions.append(line)
        bindings = self._predeclared(definitions)
        pending = definitions
        while True:
            failed = [line for line in pending if not self._restored(line, restored)]
            if not failed or len(failed) == len(pending):
                break
            pending = failed
        for line in failed:
            built_in = _built_in_defined(line)
            if built_in is not None:
                if not _derives_own(built_in, line):
                    restored.refused.append(built_in)
            else:
                restored.not_restored.append(_defined_name(line))
        for name, binding in bindings.items():
            if name not in restored.names:
                self.state.rebind(binding)
        return restored

    def _refused_in(self, line: str) -> list[str] | None:
        """The built-ins whose definitions keep a file's `line` from being read, or None
        if it fails for another reason.

        A file may not redefine a built-in, so such a definition is refused. In a vector
        of definitions only the refused ones are: the others are made, as their own
        lines would be, and the built-ins are those the vector tried to define.
        """
        built_in = _built_in_defined(line)
        if built_in is not None:
            return [built_in]
        elements = _vector_elements(line)
        if elements is None:
            return None
        refused = []
        readable = []
        for element in elements:
            try:
                readable.append(parse_expression(element, self.state))
            except UNREADABLE:
                built_in = _built_in_defined(element)
                if built_in is None:
                    return None
                refused.append(built_in)
        for result in readable:
            self._declared(_on_input(result.node, result.declarations))
            self._define(result.node, result.declarations)
        return refused

    def _restored(self, line: str, restored: _Restored) -> bool:
        """Apply one line of a state block, and say whether it parsed."""
        try:
            parsed = parse_expression(line, self.state)
        except UNREADABLE:
            return False
        restored.ignored += self._apply(parsed)
        restored.applied.append(parsed)
        restored.names |= _declared_names(parsed.declarations)
        return True

    def _predeclared(self, lines: Iterable[str]) -> dict[str, NameBinding]:
        """Declare the names `lines` define, and return their bindings from before.

        Only the head of each line is looked at: `NAME(p1, p2) :=` declares a function,
        `name :=` a variable. A name that may not be declared, such as a built-in
        function's, is left alone.
        """
        bindings: dict[str, NameBinding] = {}
        for line in lines:
            head = _head(line)
            if head is None or not self.declarable(head[0]):
                continue
            spelling, parameters = head
            name = self.state.bound_name(spelling)
            if parameters is None:
                declaration: Declaration = VariableDeclaration(name, has_value=True)
            else:
                declaration = FunctionDeclaration(
                    name,
                    tuple(self.state.bound_name(each) for each in parameters),
                    has_body=True,
                )
            bindings.setdefault(name, self.state.binding(name))
            self.state.declare(declaration)
        return bindings

    def _reapply(self, restored: _Restored) -> None:
        """Apply again what `_restore` applied, without parsing it again."""
        for applied in restored.applied:
            self._apply(applied)

    def _apply(self, applied: ParseResult) -> int:
        """Apply a line of a state block, and return how many settings it assigned that
        changed nothing."""
        ignored = self._declared(_on_input(applied.node, applied.declarations))
        self._define(applied.node, applied.declarations)
        return ignored

    def _declared(self, declarations: Iterable[Declaration]) -> int:
        """Apply `declarations`, and say how many were settings that changed nothing."""
        return sum(not self.declare(declaration) for declaration in declarations)

    def _forget(self, name: str) -> None:
        """Undo every definition and declaration of `name`."""
        self.assignments.pop(name, None)
        self.functions.pop(name, None)
        self.domains.pop(name, None)
        self.state.rebind(NameBinding(name, None, None))

    def _note(self, text: Prose) -> Note:
        """Append `text` as an entry of prose, and select it."""
        note = Note(text)
        self.entries.append(note)
        self.selected = len(self.entries) - 1
        self.route = ()
        return note

    def _kept(self, text: str, annotation: str, rename: Rename | None = None) -> Entry:
        """Append a line of a file that can't be read as a string holding its text.

        This is what Derive does, so that the line can be corrected and entered again.
        A double quote in it becomes a single one, so that the text reads as one string.
        """
        if rename is not None:
            annotation = _rewrite_annotation(annotation, rename)
        value = text.replace(worksheet.QUOTE, "'")
        written = f"{worksheet.QUOTE}{value}{worksheet.QUOTE}"
        node = Node(Kind.STRING, 0, len(written), (), value)
        return self._append(written, node, annotation)

    def _entered(
        self,
        text: str,
        annotation: str = AUTHORED,
        rename: Rename | None = None,
        loads: bool = False,
    ) -> _Entered:
        """Append one line of a file as an entry, with the labels of its annotation
        renamed.

        The line is redrawn like an authored line, normalizing hand-written files; files
        this program wrote come back unchanged. With `loads`, a `LOAD` line loads its
        file as it does when typed, so that the lines after it know what it defines.
        """
        state = self.state
        try:
            result, exact = self._entering(text)
        except DeriveSyntaxError:
            if state.restoring or not state.functions:
                raise
            # A later answer to an earlier line can still mention y as a
            # variable even after y(x) has been defined. Try the same
            # rules as before the definition, preserving calls such as
            # y^2(t) elsewhere on the line.
            state = replace(
                state,
                functions={
                    name: replace(info, forward=True)
                    for name, info in state.functions.items()
                },
            )
            result, exact = self._entering(text, state)
        if rename is not None:
            annotation = _rewrite_annotation(annotation, rename)
        result = self._redrawn(result, state)
        ignored = self._declared(_on_input(result.node, result.declarations))
        self._define(result.node if exact is None else exact, result.declarations)
        loaded = self._perform_loads(result.node) if loads else LoadReport()
        self._append(result.source.text, result.node, annotation, exact)
        return _Entered(result.declarations, ignored, loaded)

    # -- clearing ----------------------------------------------------------

    def clear_expressions(self) -> None:
        """Empty the history, and start the numbering again at one.

        Definitions remain; the manual treats the four clear commands as separate. The
        unremove buffer is emptied too.
        """
        self.entries = []
        self.removed = []
        self.selected = None
        self.route = ()
        self._next_number = 1

    def clear_variables(self) -> None:
        """Forget every value and domain a line has assigned, and the variables of the
        pre-defined library.

        The assigning expressions stay on screen, but a `v` that stood for 7 becomes a
        free variable again.
        """
        self.assignments.clear()
        self.domains.clear()
        self.state.clear(ClearWhat.VARIABLES)

    def clear_functions(self) -> None:
        """Forget every function a line has defined, and the functions of the
        pre-defined library, which do not come back until a new session.

        Names are removed from the symbol table too, so a later `F(3)` reads as `f*3`, as
        in the original.
        """
        self.functions.clear()
        self.state.clear(ClearWhat.FUNCTIONS)

    def clear_hidden(self) -> int:
        """Forget the hidden definitions, those a save writes as hidden (see `hidden`),
        and say how many there were.

        Each name with one is given what the history's entries make of it, as reading
        a save of the history back into a new session would: an entry's definition
        that a removed one overrode is in force again, from the entry's own tree, and a
        name no entry defines is no longer defined, so that the library's definition
        of it is in force again if it has one. Nothing is parsed, computed or loaded.
        """
        page, making = self._page()
        hidden = self._hidden(page)
        names = dict.fromkeys([*hidden.assignments, *hidden.domains, *hidden.functions])
        for name in names:
            self._forget(name)
            self.state.reinstate([name])
            for tree in making.get(name, ()):
                self._performed(tree)
        return len(hidden.trees())

    def clear_all(self) -> None:
        """Clear expressions, variables and functions."""
        self.clear_expressions()
        self.clear_variables()
        self.clear_functions()

    # -- selection ---------------------------------------------------------

    @property
    def selected(self) -> int | None:
        """The index of the highlighted entry, or None when nothing is highlighted.

        This is the cursor: with several entries highlighted, it is the one that every
        command but Delete, Cut, Copy and Paste acts on. Setting it highlights that
        entry alone, so that every ordinary move of the highlight leaves a multiple
        selection.
        """
        return self._selected

    @selected.setter
    def selected(self, index: int | None) -> None:
        self._selected = index
        self.anchor = None
        self.extra = frozenset()

    @property
    def route(self) -> Route:
        """The path to the highlighted part of the cursor's entry, empty for all of it.

        Highlighting a part highlights that entry alone.
        """
        return self._route

    @route.setter
    def route(self, route: Route) -> None:
        self._route = route
        if route:
            self.anchor = None
            self.extra = frozenset()

    @property
    def selection(self) -> list[int]:
        """The indices of every highlighted entry, in the order they stand; empty when
        nothing is highlighted."""
        if self._selected is None:
            return []
        count = len(self.entries)
        return sorted(at for at in {self._selected, *self.extra} if 0 <= at < count)

    def collapse(self) -> None:
        """Highlight the cursor's entry alone, as a question about it is asked."""
        self.selected = self._selected

    def extend(self, move: Callable[[], object]) -> bool:
        """Move the cursor by `move`, one of the `move_` methods, and highlight every
        entry from the anchor to where it went, as Shift with a key that moves the
        highlight does; say whether the selection changed.

        The anchor is set where the cursor starts if there is none yet. A highlighted
        subexpression is first widened to its whole entry, as only whole entries are
        highlighted together, and entries highlighted one by one (`toggle`) give way to
        the range.
        """
        if self._selected is None:
            return False
        before = (self._selected, self.route, self.extra)
        anchor = self._selected if self.anchor is None else self.anchor
        self.route = ()
        move()
        assert self._selected is not None
        low, high = sorted((anchor, self._selected))
        self.anchor = anchor
        self.extra = frozenset(range(low, high + 1)) - {self._selected}
        return (self._selected, self.route, self.extra) != before

    def extend_to(self, index: int) -> bool:
        """Highlight every entry from the anchor to entry `index`, which becomes the
        cursor, as Shift-click does; see `extend`."""
        if not 0 <= index < len(self.entries):
            return False
        if self._selected is None:
            return self.select_entry(index)
        return self.extend(lambda: self.select_entry(index))

    def toggle(self, index: int) -> bool:
        """Add entry `index` to the highlight, or take it out, as Ctrl-click does; say
        whether the selection changed.

        An entry added becomes the cursor and the anchor. Taking out the cursor's entry
        moves the cursor to the nearest entry still highlighted, the one below on a
        tie; the only highlighted entry is not taken out. A highlighted subexpression is
        widened to its whole entry.
        """
        if not 0 <= index < len(self.entries):
            return False
        if self._selected is None:
            return self.select_entry(index)
        chosen = set(self.selection)
        if index not in chosen:
            self.route = ()
            self.extra = frozenset(chosen)
            self._selected = self.anchor = index
            return True
        if len(chosen) == 1:
            return False
        chosen.discard(index)
        if index == self._selected:
            self._selected = min(chosen, key=lambda at: (abs(at - index), at < index))
            self.anchor = self._selected
        self.extra = frozenset(chosen - {self._selected})
        return True

    def select_all(self) -> bool:
        """Highlight every entry, leaving the cursor where it is, or on the last entry
        if nothing was highlighted; say whether the selection changed."""
        if not self.entries:
            return False
        before = (self._selected, self.route, self.extra)
        cursor = len(self.entries) - 1 if self._selected is None else self._selected
        self.selected = cursor
        self.route = ()
        self.extra = frozenset(range(len(self.entries))) - {cursor}
        return (self._selected, self.route, self.extra) != before

    @property
    def selected_item(self) -> Item | None:
        """The highlighted entry, expression or prose, or None when nothing is."""
        if self.selected is None:
            return None
        return self.entries[self.selected]

    @property
    def selected_entry(self) -> Entry | None:
        """The highlighted expression, or None when nothing is, or prose."""
        item = self.selected_item
        return item if isinstance(item, Entry) else None

    @property
    def selected_note(self) -> Note | None:
        """The highlighted prose, or None when nothing is, or an expression."""
        item = self.selected_item
        return item if isinstance(item, Note) else None

    @property
    def selected_region(self) -> Region | None:
        """The region the route points at, or None when nothing is selected."""
        entry = self.selected_entry
        if entry is None:
            return None
        return entry.layout.at(self.route)

    @property
    def selected_node(self) -> Node | None:
        """The selected subexpression, which an operation would act on."""
        region = self.selected_region
        return region.node if region is not None else None

    @property
    def highlighted_text(self) -> str | None:
        """The highlighted text, sliced from the entry's own text.

        That is the whole entry or the selected subexpression's span. Slicing rather
        than reprinting the node preserves the exact spelling. None when nothing is
        selected.
        """
        entry = self.selected_entry
        if entry is None:
            return None
        node = self.selected_node
        if node is None or not self.route:
            return entry.text
        return entry.text[node.start : node.end]

    def highlighted_layout(self, before: str = "") -> str | None:
        """The highlighted text laid out on rows, for editing.

        `before` is the text it follows; see `layout.laid_out`. None when nothing is
        selected.
        """
        entry = self.selected_entry
        if entry is None:
            return None
        node = self.selected_node if self.route else entry.node
        if node is None:
            return None
        return laid_out(entry.text, node, before, entry.node)

    def selection_rect(self) -> Rect | None:
        """The rectangle to invert, in the selected entry's own render.

        Coordinates index the entry's `layout.lines`; the work area offsets them.
        """
        region = self.selected_region
        return region.rect if region is not None else None

    def _siblings(self) -> tuple[Region, ...]:
        """The regions the selection sits among, empty at the top level."""
        entry = self.selected_entry
        if entry is None or not self.route:
            return ()
        parent = entry.layout.at(self.route[:-1])
        return parent.children if parent is not None else ()

    def _descend(self, route: Route) -> bool:
        """Step from `route` into the operand last selected there, else the first one.

        Fails on a node without operands.

        Like the original, there is one memory rather than one per entry, so stepping
        into another expression forgets the first. Moving past an expression as a whole
        is not stepping in and keeps the memory.
        """
        entry = self.selected_entry
        if entry is None:
            return False
        region = entry.layout.at(route)
        if region is None or not region.children:
            return False
        self._owns(entry)
        self.route = route + (self._preferred.get(route, 0),)
        return True

    def _owns(self, entry: Entry) -> None:
        """Point the operand memory at `entry`, forgetting another entry's."""
        if self._preferred_owner is not entry:
            self._preferred = {}
            self._preferred_owner = entry

    def _remember(self) -> None:
        """Remember the current operand as the one to return to in its parent."""
        self._preferred[self.route[:-1]] = self.route[-1]

    # -- navigation --------------------------------------------------------

    def select_entry(self, index: int) -> bool:
        """Select entry `index` as a whole, clamped to the history."""
        if not self.entries:
            return False
        index = max(0, min(index, len(self.entries) - 1))
        moved = index != self.selected or bool(self.route)
        self.selected = index
        self.route = ()
        return moved

    def select_at(self, index: int, row: int, column: int) -> bool:
        """Select what entry `index` draws at that cell of its render.

        A click on another entry selects it whole; further clicks and arrows pick parts.

        Within the selected entry, a click moves one level toward its target, as Right
        and Down do. So clicking the `x` of `(x + 1)/y` selects the numerator, and the
        next click the `x`, making terms of a long sum easy to hit. A click in a different
        branch selects that branch where the two diverge, and a click on an enclosing node
        (the `+` belongs to the sum, not to either term) goes back out to it.

        A cell no subexpression covers, including the label, selects the whole entry.
        Prose is only ever selected whole.
        """
        if not 0 <= index < len(self.entries):
            return False
        entry = self.entries[index]
        if index != self.selected or isinstance(entry, Note):
            return self.select_entry(index)
        pointed = entry.layout.route_at(row, column)
        if pointed is None:
            return self.select_entry(index)
        # The common prefix decides the step: down if the cell is inside the selection,
        # across if the routes diverge.
        shared = 0
        for mine, theirs in zip(self.route, pointed):
            if mine != theirs:
                break
            shared += 1
        route = pointed if shared == len(pointed) else pointed[: shared + 1]
        if route == self.route:
            return False
        self._owns(entry)
        self.route = route
        if route:
            self._remember()
        return True

    def jump(self, number: int) -> bool:
        """Select the entry labelled `number`, and say whether one was found.

        A missing label (removed, or below where numbering now starts) selects the entry
        with the smallest label above it. So `0` selects the first entry, and a label
        past the last finds nothing, which the original refuses too.

        Lookup is by label, not position, which matters when unremove has left labels
        out of order.

        Jumping to the already selected entry keeps the highlighted subexpression; any
        other entry is selected whole. Prose has no label, and is never jumped to.
        """
        above = {
            index: entry.number
            for index, entry in enumerate(self.entries)
            if isinstance(entry, Entry) and entry.number >= number
        }
        if not above:
            return False
        index = min(above, key=above.__getitem__)
        if index != self.selected:
            self.select_entry(index)
        return True

    def move_up(self) -> bool:
        """Previous entry, or one level up towards the whole expression."""
        if self.selected is None:
            return False
        if self.route:
            self.route = self.route[:-1]
            return True
        return self.select_entry(self.selected - 1)

    def move_down(self) -> bool:
        """Next entry, or one level down into the operands.

        Only from a whole expression does this move to the next entry; inside one it goes
        deeper and stops at a leaf.
        """
        if self.selected is None:
            return False
        if self.route:
            return self._descend(self.route)
        return self.select_entry(self.selected + 1)

    def move_right(self) -> bool:
        """Into the expression, or on to the next operand.

        On a whole expression either horizontal arrow steps in. Inside, this stops at
        the last operand, without wrapping or climbing out.
        """
        if self.selected_entry is None:
            return False
        if not self.route:
            return self._descend(())
        if self.route[-1] + 1 >= len(self._siblings()):
            return False
        self.route = self.route[:-1] + (self.route[-1] + 1,)
        self._remember()
        return True

    def move_left(self) -> bool:
        """Into the expression, or back to the previous operand.

        On a whole expression this steps in, like `move_right`. Inside, it stops at the
        first operand.
        """
        if self.selected_entry is None:
            return False
        if not self.route:
            return self._descend(())
        if self.route[-1] == 0:
            return False
        self.route = self.route[:-1] + (self.route[-1] - 1,)
        self._remember()
        return True

    def move_first_sibling(self) -> bool:
        """The first operand at this depth, or the first entry from a whole one."""
        if self.selected is None:
            return False
        if not self.route:
            return self.move_first_entry()
        moved = self.route[-1] != 0
        self.route = self.route[:-1] + (0,)
        self._remember()
        return moved

    def move_last_sibling(self) -> bool:
        """The last operand at this depth, or the last entry from a whole one."""
        if self.selected is None:
            return False
        if not self.route:
            return self.move_last_entry()
        last = len(self._siblings()) - 1
        moved = self.route[-1] != last
        self.route = self.route[:-1] + (last,)
        self._remember()
        return moved

    def move_first_entry(self) -> bool:
        return self.select_entry(0)

    def move_last_entry(self) -> bool:
        return self.select_entry(len(self.entries) - 1)

    def move_page_up(self, rows: int, width: int = WIDTH) -> bool:
        """Select the expression at the top of a pane of `rows` by `width`.

        A page is measured in rows, not entries, since tall expressions fill a pane
        faster. An expression too tall to share the pane is a page of its own, so the
        highlight still moves by one entry. Prose takes the rows it is wrapped on in a
        pane of that width.
        """
        if self.selected is None:
            return False
        first, _ = self._pane(rows, width)
        return self._page_to(first if first < self.selected else self.selected - 1)

    def move_page_down(self, rows: int, width: int = WIDTH) -> bool:
        """Select the expression at the bottom of a pane of `rows` by `width`.

        If the highlight is already there, the pane scrolls to the farthest entry that
        still fits on screen together with the current one.
        """
        if self.selected is None:
            return False
        _, last = self._pane(rows, width)
        if last > self.selected:
            return self._page_to(last)
        return self._page_to(self._paneful_below(rows, width))

    def _page_to(self, index: int) -> bool:
        """Select entry `index` whole, unless the page had nowhere to go.

        At the end of the history nothing moves, including the route, so a highlighted
        subexpression stays highlighted.
        """
        assert self.selected is not None
        index = max(0, min(index, len(self.entries) - 1))
        if index == self.selected:
            return False
        return self.select_entry(index)

    def _pane(self, rows: int, width: int) -> tuple[int, int]:
        """The first and last entries a pane of `rows` by `width` holds.

        As in the original, the selected expression is at the bottom with as much
        history above it as fits. When the top of the history is reached, the rest of the
        pane is filled downward, leaving the highlight above the bottom edge.
        """
        assert self.selected is not None
        entries = self.entries
        first = last = self.selected
        used = entries[first].rows(width)
        while first > 0 and used + 1 + entries[first - 1].rows(width) <= rows:
            first -= 1
            used += 1 + entries[first].rows(width)
        if first == 0:
            while last + 1 < len(entries) and (
                used + 1 + entries[last + 1].rows(width) <= rows
            ):
                last += 1
                used += 1 + entries[last].rows(width)
        return first, last

    def _paneful_below(self, rows: int, width: int) -> int:
        """The farthest entry below the selected one that fits on the pane with it.

        At least the next entry, whatever its height, so paging never gets stuck.
        """
        assert self.selected is not None
        entries = self.entries
        index = self.selected
        used = entries[index].rows(width)
        while index + 1 < len(entries) and (
            index == self.selected or used + 1 + entries[index + 1].rows(width) <= rows
        ):
            index += 1
            used += 1 + entries[index].rows(width)
        return index


def _copied(state: ParseState) -> ParseState:
    """A copy of `state` whose declarations are its own, for another session or for
    an undo to return to."""
    return replace(
        state,
        functions=dict(state.functions),
        variables=dict(state.variables),
        _index={},
        _index_stamp=(-1,),
    )


def _is_infinite(bound: str) -> bool:
    """Whether a bound is an infinity, however it was spelled."""
    return bound.lstrip("+-").strip().lower() in (INFINITY, _INFINITE)


def _after(text: str) -> str:
    """What follows `:=` on a definition line; empty text clears the definition."""
    return f" {text.strip()}" if text.strip() else ""


def _vector(elements: Sequence[str]) -> str:
    return "[" + ", ".join(elements) + "]"


def _is_bound(node: Node) -> bool:
    """Whether `node` is something an interval bound may say."""
    if node.kind is Kind.NAME:
        return str(node.value) == _INFINITE
    if node.kind is Kind.UNOP and node.value in ("-", "+"):
        return all(_is_bound(child) for child in node.children)
    return engine.decomposes(node)


def _bound_text(node: Node) -> str:
    """A bound as a data entry field shows it: on one line, infinity as a glyph.

    A bound is only a number or an infinity, so one line suffices: a fraction is
    written `1/2`.
    """
    if node.kind is Kind.UNOP and node.value in ("-", "+"):
        return str(node.value) + _bound_text(node.children[0])
    if node.kind is Kind.NAME and str(node.value) == _INFINITE:
        return INFINITY
    return write_expression(node)


def _commented(text: Prose, comment: str) -> str:
    """`text` as lines of comment, a line of it each, without its styles."""
    lines = []
    for paragraph in text.paragraphs:
        for line in paragraph.text.split("\n"):
            lines.append(f"{comment}{line.expandtabs()}".rstrip())
    return "\n".join(lines)


def _saved_expression(node: Node, functions: set[str]) -> str:
    """Protect variable names that could take the next sign as a function
    argument. After y(x) is defined, write (y) - 1 and (y)^2 + 1, leaving
    y(-1) and y^2(t) alone. Use the spans of the newly written expression,
    since an answer need not have come from text at all."""
    text, tree = written(node)
    if not functions or (" + " not in text and " - " not in text):
        return text
    parts: list[str] = []
    start = 0
    pending = [tree]
    while pending:
        part = pending.pop()
        if text.startswith((" + ", " - "), part.end):
            name = part
            if part.kind is Kind.BINOP and part.value == "^":
                name = part.children[0]
            if name.kind is Kind.NAME and fold(str(name.value)) in functions:
                parts.append(text[start : name.start])
                parts.append(f"({text[name.start : name.end]})")
                start = name.end
        pending.extend(reversed(part.children))
    parts.append(text[start:])
    return "".join(parts)


def _rewrite_annotation(annotation: str, rename: Rename) -> str:
    """`annotation` with every label it refers to renamed by `rename`."""

    def renamed(found: re.Match[str]) -> str:
        number = rename(int(found.group(1)))
        return found.group(0) if number is None else f"#{number}"

    return LABEL.sub(renamed, annotation)


@dataclass
class _Definitions:
    """Definitions by name, as a session holds them: function bodies, values and
    domains.

    The session's own tables are held as one (see `Session._held`), and so are the
    definitions its history's entries make in a session of their own (see
    `Session._page`), and those a file's `LOAD` made.

    A name declared a variable keeps a function's definition it had, which is no
    longer in force; so does a name defined a function keep its value. Which of the two
    the name is, the parse state says.
    """

    functions: dict[str, engine.Definition] = field(default_factory=dict)
    assignments: dict[str, Node] = field(default_factory=dict)
    domains: dict[str, engine.Domain] = field(default_factory=dict)

    def make(self, found: Node, settings: Iterable[str] = ()) -> str | None:
        """Make the definition `found`, the tree of an assignment, a function's
        definition or a domain declaration; another tree defines nothing.

        Returns the name whose value an empty assignment took away, which takes away
        the library's value too, or None.
        """
        match found.kind:
            case Kind.ASSIGN:
                return self.assign(found, settings)
            case Kind.FUNDEF:
                self.define(found)
            case Kind.DOMAIN:
                declared = engine.domain_of_node(found)
                if declared is not None:
                    self.domains[declared[0]] = declared[1]
        return None

    def assign(self, node: Node, settings: Iterable[str] = ()) -> str | None:
        """`x := 5` gives x a value; `x :=` with nothing after it takes it away, and
        is the name returned.

        Either way an earlier domain declaration is overridden, so after `z :epsilon
        Complex` and `z :=`, `z` is an undeclared, real variable again. A string is a
        variable too, `"a1" := 25`, apart from the name `a1`. An assignment of a setting
        in `settings` assigns no variable.
        """
        name = _assigned_name(node)
        if name is None or name in settings:
            return None
        self.domains.pop(name, None)
        if len(node.children) > 1:
            self.assignments[name] = node.children[1]
            return None
        self.assignments.pop(name, None)
        return name

    def define(self, node: Node) -> None:
        """`F(x) := x^2` gives F a body; `F(x) :=` leaves F a function without one.

        A call of a function without a body stands, with its omitted arguments filled in
        from the parameters. An empty definition of a built-in that yields to
        definitions gives the name back to the built-in instead.
        """
        name = str(node.value)
        definition = engine.Definition.of(node)
        if definition.body is None and name in YIELDING_FUNCTIONS:
            self.functions.pop(name, None)
        else:
            self.functions[name] = definition

    def take(self, other: _Definitions) -> None:
        """Make the definitions `other` holds, over these."""
        self.functions.update(other.functions)
        for name, value in other.assignments.items():
            self.domains.pop(name, None)
            self.assignments[name] = value
        self.domains.update(other.domains)

    def since(self, before: _Definitions) -> _Definitions:
        """The definitions made since these were `before`: each name's that is not the
        one it had then."""
        return _Definitions(
            _changed(before.functions, self.functions),
            _changed(before.assignments, self.assignments),
            _changed(before.domains, self.domains),
        )

    def copy(self) -> _Definitions:
        return _Definitions(
            dict(self.functions), dict(self.assignments), dict(self.domains)
        )

    def trees(self) -> list[Node]:
        """The trees that make these definitions, by name in the order of `_by_name`:
        a variable's value and then its domain, which a value would take away, and a
        function's definition.

        The order is that of the names alone, not of when they were defined, so that
        a session read back from these trees gives the same trees again. It doesn't
        change what they define: a definition is looked up when it is called, and a
        file's line may call a function defined further down.
        """
        trees = []
        names = {*self.assignments, *self.domains, *self.functions}
        for name in sorted(names, key=_by_name):
            value, domain = self.assignments.get(name), self.domains.get(name)
            if value is not None:
                trees.append(_assignment_tree(name, value))
            declared = None if domain is None else _domain_tree(name, domain)
            if declared is not None:
                trees.append(declared)
            if name in self.functions:
                trees.append(self.functions[name].tree(name))
        return trees


def _by_name(name: str) -> tuple[str, str]:
    """What orders definitions by `name`: the name with case ignored, and then as it is
    spelled, an order that is the same whether case is significant or not."""
    return name.casefold(), name


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of `after` that are not those of `before`, by identity: a definition
    made again is a new one, even when it is the same."""
    return {
        name: value for name, value in after.items() if before.get(name) is not value
    }


def _assigned_name(node: Node) -> str | None:
    """The variable an assignment `x := ...` gives a value or takes it away from, or
    None for an update or an element assignment, which change a value when a program
    runs."""
    target = node.children[0]
    if node.value != ":=" or target.kind not in (Kind.NAME, Kind.STRING):
        return None
    return variable_key(target)


def _defined_by(node: Node) -> str | None:
    """The name a definition tree defines, of a variable, a function or a domain, or
    None if it defines none; a setting's is a name too."""
    match node.kind:
        case Kind.ASSIGN:
            return _assigned_name(node)
        case Kind.FUNDEF:
            return str(node.value)
        case Kind.DOMAIN:
            declared = engine.domain_of_node(node)
            return None if declared is None else declared[0]
    return None


def _variable_target(name: str) -> Node:
    """The tree of variable `name`, a string variable by its text in quotes (see
    `variable_key`)."""
    if name.startswith('"'):
        return Node(Kind.STRING, 0, 0, value=name[1:-1])
    return Node(Kind.NAME, 0, 0, value=name)


def _assignment_tree(name: str, value: Node) -> Node:
    """The tree of `name := value`."""
    return Node(Kind.ASSIGN, 0, 0, (_variable_target(name), value), ":=")


def _domain_tree(name: str, domain: engine.Domain) -> Node | None:
    """The tree of the declaration of `domain` for `name`, as `domain_of_node` reads
    it, or None for a domain no declaration names."""
    if domain.kind is engine.DomainKind.UNKNOWN:
        return None
    children = [_variable_target(name)]
    if domain.low is not None and domain.high is not None:
        brackets = ("[" if domain.closed_low else "(") + (
            "]" if domain.closed_high else ")"
        )
        children.append(
            Node(Kind.INTERVAL, 0, 0, (domain.low, domain.high), brackets)
        )
    return Node(Kind.DOMAIN, 0, 0, tuple(children), str(domain.kind))


def _same_definition(
    one: engine.Definition | None, other: engine.Definition | None
) -> bool:
    """Whether two function definitions, or their absence, are the same."""
    if one is None or other is None:
        return one is other
    count = len(one.names)
    return (
        one.names == other.names
        and one.variadic == other.variadic
        and _same_part(one.body, other.body)
        and all(_same_part(one.default(at), other.default(at)) for at in range(count))
    )


def _renamed_definition(one: engine.Definition, other: engine.Definition) -> bool:
    """Whether the function definition `one` is `other` with its parameters named
    otherwise: the same once each parameter of `one` takes the name of `other`'s at its
    place, in the body and the defaults.

    The renaming must not capture a name: where a name in `one` other than a parameter
    is the name of a parameter of `other`, renaming would make it that parameter, and
    the two are not the same. A parameter that is a string keeps its name.
    """
    count = len(one.names)
    if count != len(other.names) or one.variadic != other.variadic:
        return False
    renamed: dict[str, str] = {}
    for mine, theirs in zip(one.names, other.names, strict=True):
        if mine.startswith('"') or theirs.startswith('"'):
            if mine != theirs:
                return False
        elif renamed.setdefault(mine, theirs) != theirs:
            return False
    return _same_part(one.body, other.body, renamed) and all(
        _same_part(one.default(at), other.default(at), renamed) for at in range(count)
    )


def _same_domain(one: engine.Domain | None, other: engine.Domain | None) -> bool:
    """Whether two domains, or their absence, are the same."""
    if one is None or other is None:
        return one is other
    return (
        one.kind == other.kind
        and one.closed_low == other.closed_low
        and one.closed_high == other.closed_high
        and _same_part(one.low, other.low)
        and _same_part(one.high, other.high)
    )


def _same_part(
    one: Node | None, other: Node | None, renamed: Mapping[str, str] | None = None
) -> bool:
    """Whether two trees, or their absence, mean the same (see `_same_tree`)."""
    if one is None or other is None:
        return one is other
    return _same_tree(one, other, renamed)


@dataclass
class _Restored:
    """What `Session._restore` did with a worksheet's state block.

    `applied` holds the parse of each line applied, and `names` are the names those
    lines define or declare. `not_restored` has the name each line that couldn't be
    decoded or parsed would have defined, or None where that is not known, except for
    the definitions of built-ins, whose names are in `refused` unless the definition is
    Derive's own. `ignored` counts the settings assigned that changed nothing.
    """

    applied: list[ParseResult] = field(default_factory=list)
    names: set[str] = field(default_factory=set)
    not_restored: list[str | None] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    ignored: int = 0


@dataclass(frozen=True)
class _Entered:
    """What `Session._entered` did with a line: its declarations, how many of them were
    settings that changed nothing, and what the files it loaded could not give."""

    declarations: tuple[Declaration, ...]
    ignored: int
    loaded: LoadReport


@dataclass
class LoadReport:
    """What reading a file could not take as it was, for the message line.

    `strings` are the numbers of the entries that hold a line that couldn't be read,
    kept as a string. `not_restored` and `unreadable` hold, for each line of a
    worksheet's state block that couldn't be restored and each line of a utility file
    that couldn't be read, the name it would have defined, or None if that is not
    known. `refused` names the built-ins the file defined, whose definitions were
    refused, since no file may redefine one; on Load and Merge such a line is kept as a
    string all the same. A worksheet's state block may hold Derive's own definition of
    one, which is not reported. `ignored` counts the settings assigned that changed
    nothing, `missing` names the files a `LOAD` could not find, and `plots` and
    `embedded` count the plots and embedded objects of a worksheet, which are left out.
    """

    strings: list[int] = field(default_factory=list)
    not_restored: list[str | None] = field(default_factory=list)
    unreadable: list[str | None] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    ignored: int = 0
    missing: list[str] = field(default_factory=list)
    plots: int = 0
    embedded: int = 0

    def __bool__(self) -> bool:
        return bool(
            self.strings
            or self.not_restored
            or self.unreadable
            or self.refused
            or self.ignored
            or self.missing
            or self.plots
            or self.embedded
        )

    def extend(self, other: LoadReport) -> None:
        """Add what `other` reports, as when several files are read in turn."""
        self.strings += other.strings
        self.not_restored += other.not_restored
        self.unreadable += other.unreadable
        self.refused += other.refused
        self.ignored += other.ignored
        self.missing += other.missing
        self.plots += other.plots
        self.embedded += other.embedded

    def __str__(self) -> str:
        """The report as one sentence, of the parts that have something to say."""
        parts = []
        if self.strings:
            counted = _counted(len(self.strings), "line")
            numbers = _at_most_five([f"#{number}" for number in self.strings])
            parts.append(f"{counted} kept as strings ({numbers})")
        if self.not_restored:
            counted = _counted(len(self.not_restored), "definition")
            parts.append(_named(f"{counted} not restored", self.not_restored))
        if self.unreadable:
            counted = _counted(len(self.unreadable), "line")
            parts.append(_named(f"{counted} not readable", self.unreadable))
        if self.refused:
            refused = f"{len(self.refused)} refused as built-in"
            parts.append(_named(refused, self.refused))
        if self.ignored:
            parts.append(f"{_counted(self.ignored, 'setting')} ignored")
        if len(self.missing) == 1:
            parts.append(f"{self.missing[0]} could not be found")
        elif self.missing:
            counted = _counted(len(self.missing), "file")
            parts.append(_named(f"{counted} could not be found", self.missing))
        if self.plots or self.embedded:
            counts = ((self.plots, "plot"), (self.embedded, "embedded object"))
            left = [_counted(count, noun) for count, noun in counts if count]
            parts.append(f"{' and '.join(left)} not loaded")
        return "; ".join(parts)


def _load_calls(node: Node) -> list[Node]:
    """The `LOAD` calls entering `node` performs: those of a `LOAD` of a string, or of a
    vector of nothing else."""
    if _is_load(node):
        return [node]
    if node.kind is Kind.VECTOR and node.children:
        if all(_is_load(child) for child in node.children):
            return list(node.children)
    return []


def _is_load(node: Node) -> bool:
    """Whether `node` is `LOAD` of a string."""
    return (
        node.kind is Kind.CALL
        and str(node.children[0].value) == "LOAD"
        and len(node.children) == 2
        and node.children[1].kind is Kind.STRING
    )


def _annotation(written: str) -> str:
    """The annotation of an entry read from a file: the user's, `User`, where it says
    the user typed the line in any of Derive's languages, else as written."""
    return AUTHORED if dfw.typed(written) else written


def _counted(count: int, noun: str) -> str:
    """`count` with `noun`: `1 line`, `2 lines`."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _at_most_five(items: Sequence[str]) -> str:
    """The first five of `items` in a list, and `...` if there are more."""
    return ", ".join([*items[:5], "..."] if len(items) > 5 else items)


def _named(text: str, names: Sequence[str | None]) -> str:
    """`text`, followed by the known `names` in parentheses."""
    known = [name for name in names if name is not None]
    return f"{text} ({_at_most_five(known)})" if known else text


#: The head of a definition line: `NAME(p1, p2) :=` or `name :=`. A parameter may have a
#: default, `j_ := 0`, of which only the name matters here.
_FUNCTION_HEAD = re.compile(r"\s*([^\W\d]\w*\??)\s*\(([^()]*)\)\s*:=")
_VARIABLE_HEAD = re.compile(r"\s*([^\W\d]\w*\??)\s*:=")
_PARAMETER = re.compile(r"\s*([^\W\d]\w*\??)\s*(?:(?::=|\u2254).*)?")


def _head(line: str) -> tuple[str, tuple[str, ...] | None] | None:
    """The name a definition line defines, and its parameters if it is a function's.

    None if the line has no head of either kind.
    """
    found = _FUNCTION_HEAD.match(line)
    if found is not None:
        parameters = []
        for written in found.group(2).split(",") if found.group(2).strip() else ():
            parameter = _PARAMETER.fullmatch(written)
            if parameter is None:
                return None
            parameters.append(parameter.group(1))
        return found.group(1), tuple(parameters)
    found = _VARIABLE_HEAD.match(line)
    return None if found is None else (found.group(1), None)


def _defined_name(line: str) -> str | None:
    """The name a line would define, for reporting a line that couldn't be read."""
    head = _head(line)
    return None if head is None else head[0]


def _vector_elements(line: str) -> list[str] | None:
    """The texts of the elements of a line that is a vector, `[u, v, ...]`, split at
    its top-level commas, or None if the line is no vector."""
    if not (line.startswith("[") and line.endswith("]")):
        return None
    elements = []
    depth = 0
    quoted = False
    start = 1
    for at, character in enumerate(line[1:-1], 1):
        if character == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif character == "," and depth == 0:
            elements.append(line[start:at].strip())
            start = at + 1
    if depth or quoted:
        return None
    elements.append(line[start:-1].strip())
    return elements


def _built_in_defined(line: str) -> str | None:
    """The built-in a line that couldn't be read defines, if it defines one.

    A file may not redefine a built-in (`reserved`), so such a line is refused.
    """
    head = _head(line)
    if head is None:
        return None
    name, parameters = head
    return name if reserved(name, function=parameters is not None) else None


def _derives_own(name: str, line: str) -> bool:
    """Whether `line`, a definition of the built-in `name`, is the one in Derive's own
    utility files, perhaps with its parameters named otherwise.

    Only the whole definition tells: a state block has no mark of where a line came
    from, and a user may define a function of the same name and parameters.
    """
    definitions = library.BUILT_IN.get(name)
    if not definitions:
        return False
    saved = _read_definition(line)
    return saved is not None and any(
        known is not None and _renamed_definition(saved, known)
        for known in map(_read_definition, definitions)
    )


def _read_definition(line: str) -> engine.Definition | None:
    """The definition of a built-in function that `line` would make, or None if it
    doesn't read as one.

    The parser refuses the name of a built-in, so the line is read as the definition of
    a free name, in a state of its own: no name of the session bears on it.
    """
    head = _FUNCTION_HEAD.match(line)
    if head is None:
        return None
    state = ParseState(input_mode=InputMode.WORD)
    try:
        node = parse_expression("definition_" + line[head.end(1) :], state).node
    except UNREADABLE:
        return None
    return engine.Definition.of(node) if node.kind is Kind.FUNDEF else None


#: The settings a file saved with the State option starts with, in Derive 6's order.
_SAVED_SETTINGS = (
    "Precision PrecisionDigits Notation NotationDigits Branch Exponential Logarithm"
    " Trigonometry Trigpower Angle CaseMode VariableOrder OutputBase InputBase InputMode"
    " DisplayFormat TimesOperator"
).split()

#: The state variables `Options Defaults` restores, in the order a saved state lists
#: them: precision before notation, since restoring one restores the other.
_STATE_VARIABLES = (
    *_SAVED_SETTINGS,
    "DisplaySteps",
    "ArrowKeyMode",
)

#: The radix settings, and the names of the radices that have one.
_RADICES = frozenset({"OutputBase", "InputBase"})
_RADIX_NAMES = {2: "Binary", 8: "Octal", 10: "Decimal", 16: "Hexadecimal"}

#: A line of a state block that saves where a plot's cross was.
_PLOT_STATE = re.compile(r"\s*[hvxyz]Cross\s*:=")


def _declared_names(declarations: Iterable[Declaration]) -> set[str]:
    """The names `declarations` define or declare; settings aren't names."""
    return {
        declaration.name
        for declaration in declarations
        if isinstance(
            declaration, (VariableDeclaration, FunctionDeclaration, DomainDeclaration)
        )
    }


def _reads_back(text: str, node: Node, state: ParseState) -> bool:
    """Whether `text` reads as `node` under `state`."""
    try:
        return _same_tree(parse_expression(text, state).node, node)
    except UNREADABLE:
        return False


def _same_tree(one: Node, other: Node, renamed: Mapping[str, str] | None = None) -> bool:
    """Whether two trees mean the same, ignoring spans and spelling.

    Nodes compare unequal when they cover different text, as every rewritten line
    does, and `x y` and `x*y` are the same expression. A numeral's digits do count,
    since `0FF` and `255` are equal only in one base.

    With `renamed`, each name in `one` it has is compared as the name it maps to, and
    a name in `one` it doesn't have must not be one it maps to: `one` with the names
    renamed would have it in two roles that `other` tells apart.

    The trees are walked with a stack of their pairs of nodes, not by recursion, so
    trees of any depth compare.
    """
    renamed = renamed or {}
    targets = set(renamed.values())
    pending = [(one, other)]
    while pending:
        one, other = pending.pop()
        one_label, one_children = _shape(one)
        other_label, other_children = _shape(other)
        if renamed and one.kind is Kind.NAME:
            name = str(one.value)
            if name in renamed:
                one_label = (one.kind, renamed[name], None)
            elif name in targets:
                return False
        if one_label != other_label or len(one_children) != len(other_children):
            return False
        pending.extend(zip(one_children, other_children))
    return True


def _shape(node: Node) -> tuple[tuple, tuple[Node, ...]]:
    """What a node of `node`'s kind compares by, and its children, normalized as the
    writer normalizes them.

    A bare application becomes a call and `|u|` becomes `ABS(u)`, as the writer
    writes them. A numeral keeps its digits, the one surface spelling that carries
    meaning beyond the value.
    """
    kind, children = node.kind, node.children
    if kind is Kind.APPLY:
        kind = Kind.CALL
    elif kind is Kind.ABS:
        kind = Kind.CALL
        children = (Node(Kind.NAME, 0, 0, (), "ABS"), *children)
    surface = node.surface if kind is Kind.NUMBER else None
    return (kind, node.value, surface), children


def _path_to(root: Node, part: Node) -> tuple[int, ...] | None:
    """The indices of children that lead from `root` to `part`, or None if it isn't
    in `root`'s tree.

    A highlighted part is found as itself, else as the node of its kind spanning the
    same text.
    """
    for same in (
        lambda node: node is part,
        lambda node: (
            (node.kind, node.start, node.end) == (part.kind, part.start, part.end)
        ),
    ):
        path = _path_where(root, same)
        if path is not None:
            return path
    return None


def _path_where(node: Node, found: Callable[[Node], bool]) -> tuple[int, ...] | None:
    """The path from `node` to the first node, outermost first, that is `found`."""
    if found(node):
        return ()
    for index, child in enumerate(node.children):
        path = _path_where(child, found)
        if path is not None:
            return (index, *path)
    return None


def _at(root: Node, path: tuple[int, ...]) -> Node:
    """The node `path` leads to from `root`."""
    for index in path:
        root = root.children[index]
    return root


def _replaced(root: Node, path: tuple[int, ...], part: Node) -> Node:
    """`root` with `part` in place of the node `path` leads to."""
    if not path:
        return part
    first, *rest = path
    children = list(root.children)
    children[first] = _replaced(children[first], tuple(rest), part)
    return replace(root, children=tuple(children))


def _subtrees(node: Node) -> Iterator[Node]:
    """`node` and everything under it.

    A definition need not be the whole line: `[x := 1, y := 2]` defines both.
    """
    yield node
    for child in node.children:
        yield from _subtrees(child)


def _on_input(node: Node, declarations: Iterable[Declaration]) -> list[Declaration]:
    """The `declarations` of an entered line that entering it performs: a setting is
    assigned only where `_defining` finds its assignment, and not by one inside a
    function body or a program, which happens when that runs."""
    settings = {
        str(found.children[0].value)
        for found in _defining(node)
        if found.kind is Kind.ASSIGN and found.children[0].kind is Kind.NAME
    }
    return [
        declaration
        for declaration in declarations
        if not isinstance(declaration, SettingDeclaration)
        or declaration.setting in settings
    ]


def _defines_only(node: Node) -> bool:
    """Whether entering `node` defines or declares something and does nothing else:
    it is a definition, or a vector of nothing else."""
    return all(
        found.kind in (Kind.ASSIGN, Kind.FUNDEF, Kind.DOMAIN)
        for found in _defining(node)
        if found.kind is not Kind.VECTOR or not found.children
    )


def _defining(node: Node) -> Iterator[Node]:
    """The subtrees of `node` that entering it performs: `node` itself, or each element
    of a vector it is, at any depth of vectors. A trailing `=` asks for the value of what
    it follows, which is entered all the same.

    Nothing else is performed on input: not an assignment inside a function body, which
    happens when the function is called, nor one inside a `PROG`, an `IF`, a call or an
    operand, which happens when the expression is simplified.
    """
    if node.kind is Kind.SHOWVALUE:
        yield from _defining(node.children[0])
        return
    yield node
    if node.kind is Kind.VECTOR:
        for child in node.children:
            yield from _defining(child)
