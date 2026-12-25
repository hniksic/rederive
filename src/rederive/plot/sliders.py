"""The names in a plot window: which are variables, and the sliders of the others.

In a window each name is a variable or a number, for every plot there. A variable is
what the expressions holding it are drawn over, and stands on an axis or is a parameter.
A number has a slider, and is as if it had been assigned with `:=`. `Roles` keeps which
is which. How a new name starts is guessed from the expressions (see `model.plotting`),
and the user changes it by putting another name on an axis, which gives a slider to the
one that was there.

The value is a further argument of the plot's compiled closure, so moving a slider only
samples again. What a slider is, how far a drag or a key moves it and what may be typed
into its fields are decided here, for both backends, which only draw the sliders and
sample the plots.

A window shows one slider per name that is a number in some plot (see `Sliders.sync`).
It remembers the roles of names, and the ranges and values of sliders, that no plot has
now, until it is cleared, so an expression removed and plotted again looks as it did.

A drag moves a slider many times while one sampling runs. A new job for a plot makes the
answer of the one running useless, so a plot that asked for a sampling at every move
would show none until the drag paused. `Sliders.pursue` has the window ask for the next
one only once the last was drawn, at the value the slider has by then.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from rederive.engine.boundary import Allowed
from rederive.model.expr import Node
from rederive.plot import forms
from rederive.plot.model import (
    AXES,
    NAME_WIDTH,
    PARAMETERS,
    Plot,
    axis_names,
    ends,
    entered,
)
from rederive.plot.protocol import PARAMETRIZED, PlotKind

if TYPE_CHECKING:
    from rederive.model.plotting import Plotted

__all__ = [
    "ADD_PARAMETER",
    "ARROW",
    "FAST",
    "FIELDS",
    "POLAR_NAMES",
    "VARIABLES",
    "VARIABLES_SCOPE",
    "Choice",
    "Roles",
    "Slider",
    "Sliders",
    "Sliding",
    "VariableRow",
    "tagged",
]

#: The range and the value a slider starts with, where nothing is declared: 1 rather
#: than 0, so that `a*x^2` and `SIN(m*x)` show something on the first picture.
LOW, HIGH = -5.0, 5.0
START = 1.0

#: How many steps a slider's range has, but for an Integer variable's, which moves in
#: whole numbers, and how many steps a key moves it with Shift.
STEPS = 100
FAST = 10

#: The most steps of an Integer variable's track, far more than it has pixels. On a wider
#: range a step of the track is several whole numbers, and a step of a key still one.
MOST_STEPS = 1_000_000

#: The fields of a slider, as the backends name them.
FIELDS = ("value", "low", "high")

#: The sign of a menu after a name, and the titles of the separate role controls.
ARROW = "▾"
ADD_PARAMETER = "+ Add parameter"
VARIABLES = "variables.open"
VARIABLES_SCOPE = (
    "Changes apply immediately to this plot window. "
    "Plots that share a variable change together."
)

#: What stands before the names of the two polar coordinates in the toolbar.
POLAR_NAMES = ("angle: ", "distance: ")

#: Why a typed value is refused, for a variable with a declaration.
UNDECLARED = "{name} is not declared to take the value {value}"


@dataclass
class Slider:
    """One slider: the ends of its range and its value, and what its variable may be."""

    allowed: Allowed
    low: float
    high: float
    value: float

    @classmethod
    def of(cls, allowed: Allowed) -> Slider:
        """A new slider, over the variable's declared interval, or ten wide from its
        one bound."""
        low, high = allowed.low, allowed.high
        if math.isinf(low) and math.isinf(high):
            low, high = LOW, HIGH
        elif math.isinf(low):
            low = high - (HIGH - LOW)
        elif math.isinf(high):
            high = low + (HIGH - LOW)
        made = cls(allowed, low, high, START)
        made._tighten()
        if not (made.low <= START <= made.high and allowed.holds(START)):
            made.value = made.at(0)
        return made

    @property
    def name(self) -> str:
        return self.allowed.name

    @property
    def steps(self) -> int:
        """How many steps the track has from one end of the range to the other."""
        if self.allowed.integer:
            return int(min(self.high - self.low, MOST_STEPS))
        return STEPS if self.high > self.low else 0

    @property
    def position(self) -> int:
        """The step nearest the value, which a typed value need not be on."""
        if not self.steps:
            return 0
        return round((self.value - self.low) / (self.high - self.low) * self.steps)

    def at(self, position: int) -> float:
        """The value at a step, or at the next one inward for an end that the variable
        doesn't take, such as 0 for a Positive one."""
        steps = self.steps
        position = min(max(position, 0), steps)
        value = self._ruled(position)
        if steps > 1 and not self.allowed.holds(value):
            value = self._ruled(1 if position == 0 else steps - 1)
        return value

    def nudged(self, count: int) -> float:
        """The value `count` steps on, or the end of the range before that."""
        steps = self.steps
        if not steps:
            return self.value
        if self.allowed.integer:
            return min(max(self.value + count, self.low), self.high)
        place = (self.value - self.low) / (self.high - self.low) * steps
        if abs(place - round(place)) < 1e-6:
            return self.at(round(place) + count)
        if not 0 < place + count < steps:
            return self.at(0 if count < 0 else steps)
        return self._neat(self.value + count * (self.high - self.low) / steps)

    def typed(self, field: str, number: float) -> str:
        """Take a number typed into one of the `FIELDS`, or say why not.

        The range never leaves the declared interval, and moves the value along where
        it would be outside. A value typed outside the range widens it.
        """
        if not math.isfinite(number):
            return forms.NOT_NUMBERS
        if field == "value":
            if not self.allowed.holds(number):
                return UNDECLARED.format(name=self.name, value=entered(number))
            self.value = number
            self.low, self.high = min(self.low, number), max(self.high, number)
            return ""
        ends = (number, self.high) if field == "low" else (self.low, number)
        if ends[1] <= ends[0]:
            return forms.BACKWARDS
        trial = replace(self, low=ends[0], high=ends[1])
        trial._tighten()
        if trial.high <= trial.low:
            return forms.BACKWARDS
        self.low, self.high = trial.low, trial.high
        self.hold()
        return ""

    def hold(self) -> None:
        """Keep the value in the range and the declared interval."""
        if self.value < self.low:
            self.value = self.at(0)
        elif self.value > self.high:
            self.value = self.at(self.steps)
        elif not self.allowed.holds(self.value):
            self.value = self.at(self.position)

    def texts(self) -> tuple[str, str, str]:
        """What the `FIELDS` show."""
        return (entered(self.value, self.high - self.low), *ends(self.low, self.high))

    def _tighten(self) -> None:
        """Keep the range within what the variable may take, its ends whole numbers it
        does take for an Integer one."""
        allowed = self.allowed
        low, high = max(self.low, allowed.low), min(self.high, allowed.high)
        if allowed.integer:
            low, high = float(math.ceil(low)), float(math.floor(high))
            low += not allowed.holds(low)
            high -= not allowed.holds(high)
        if high < low:
            # A declaration that allows nothing, such as Integer (0, 1), says nothing.
            self.allowed = Allowed(self.name)
            low, high = LOW, HIGH
        self.low, self.high = low, high

    def _ruled(self, position: int) -> float:
        """The number at a step, the ends exactly as they are."""
        if position <= 0:
            return self.low
        if position >= self.steps:
            return self.high
        value = self.low + position * (self.high - self.low) / self.steps
        return float(round(value)) if self.allowed.integer else self._neat(value)

    def _neat(self, value: float) -> float:
        """`value` without the digits that only rounding put there, far below a step,
        so that a tenth from 1 is 1.1 and zero is zero."""
        step = (self.high - self.low) / self.steps
        return round(value, 8 - math.floor(math.log10(step))) + 0.0


class Roles:
    """What each name is in one window: a variable or a number.

    `axes` says on which axis a variable is, counted from 0, horizontal first and the
    vertical one last, where that is known: a parameter is on none, and what a plain
    expression is drawn over is horizontal wherever equations have it. `turned` says the
    same of polar coordinates, whose axes are the angle and the distance, but only for
    what the user put there.
    """

    def __init__(self) -> None:
        self.variables: set[str] = set()
        self.numbers: set[str] = set()
        self.axes: dict[str, int] = {}
        self.turned: dict[str, int] = {}

    def copy(self) -> Roles:
        """The same roles, to be changed apart from these."""
        other = Roles()
        other.variables, other.numbers = set(self.variables), set(self.numbers)
        other.axes, other.turned = dict(self.axes), dict(self.turned)
        return other

    def learn(self, names: Iterable[str], plotted: Plotted) -> set[str]:
        """Take the roles that `plotted`, a reading of an expression in `names`, gives
        them. Returns the names that were variables and are numbers now."""
        changed = {
            name
            for name in names
            if name in plotted.sliders and name in self.variables
        }
        self._number(plotted.sliders)
        self.variables |= set(names) - self.numbers
        for name, at in plotted.places.items():
            if name in self.variables:
                self.axes.setdefault(name, at)
        return changed

    def turned_in(self, names: Sequence[str]) -> tuple[str, str]:
        """Those of `names` that the user made the angle and the distance, or ""."""
        angle, distance = (
            next((name for name in names if self.turned.get(name) == at), "")
            for at in (0, 1)
        )
        return angle, distance

    def put(self, name: str, at: int, plots: Sequence[Plot], polar: bool) -> set[str]:
        """Put `name` on axis `at`, in the place of the names that share an expression
        of `plots` with it there, which become numbers; or if `name` is on another axis,
        exchange them. Returns the names whose role or axis changed."""
        sharing = [plot for plot in plots if name in plot.names]
        gone, before = self.axis_changes(name, at, sharing)
        places = self.turned if polar else self.axes
        if name in self.variables and before:
            for other in gone:
                places[other] = min(before)
        else:
            self._take_over(name, gone)
        # In the plane, an expression alone says nothing about where equations have it.
        axial = [plot for plot in sharing if plot.on_axes]
        if polar or any(len(plot.on_axes) > 2 or plot.equated for plot in axial):
            places[name] = at
        return {name, *gone}

    @staticmethod
    def axis_changes(
        name: str, at: int, sharing: Sequence[Plot]
    ) -> tuple[set[str], set[int]]:
        """The names that give way and the other axes that currently hold `name`."""
        gone = {plot.gives_way(name, at) for plot in sharing} - {None, "", name}
        before = {
            axis
            for plot in sharing
            for axis, one in enumerate(plot.on_axes)
            if one == name
        } - {at}
        return gone, before

    def replace(self, name: str, other: str) -> set[str]:
        """Make `name` a variable in the place of the parameter `other`, "" for none,
        which becomes a number. Returns the names whose role changed."""
        gone = {other} - {"", name}
        self._take_over(name, gone)
        return {name, *gone}

    def demote(self, name: str) -> set[str]:
        """Give a parameter a slider throughout the window."""
        self._number({name})
        return {name}

    def free(self, at: int, plots: Sequence[Plot]) -> set[str]:
        """Make the names on axis `at` numbers, and return them."""
        gone = {plot.on_axes[at] for plot in plots if at < len(plot.on_axes)} - {""}
        self._number(gone)
        return gone

    def _take_over(self, name: str, gone: Collection[str]) -> None:
        """Make `name` a variable, on the axes that the names `gone` had, and those
        numbers."""
        for places in (self.axes, self.turned):
            for other in sorted(gone):
                if other in places:
                    places[name] = places[other]
        self._number(gone)
        self.numbers.discard(name)
        self.variables.add(name)

    def _number(self, names: Iterable[str]) -> None:
        """Make `names` numbers, which are on no axis."""
        for name in names:
            self.variables.discard(name)
            self.numbers.add(name)
            self.axes.pop(name, None)
            self.turned.pop(name, None)


@dataclass(frozen=True)
class Choice:
    """A line of the menu of an axis or a parameter: a name to put there, as the menu
    writes it, and whether it is there now."""

    name: str
    label: str
    checked: bool = False
    detail: str = ""
    enabled: bool = True
    separated: bool = False


@dataclass(frozen=True)
class VariableRow:
    """One role or group of editable values in the Variables editor."""

    label: str
    action: tuple[str, int, int] = ("", 0, 0)
    choices: tuple[Choice, ...] = ()
    fields: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    slider: str = ""


def tagged(names: str, choosing: bool, end: str = ":") -> str:
    """What a name before fields reads: with the sign of a menu if it has one, or else
    with `end`."""
    return f"{names} {ARROW}".strip() if choosing else f"{names}{end}"


class Sliders:
    """The sliders of one window, in the order they first appeared, and the roles of
    its names."""

    def __init__(self) -> None:
        self.roles = Roles()
        #: Every slider the window had since it was cleared, and those it shows.
        self._known: dict[str, Slider] = {}
        self._held: dict[str, Slider] = {}
        #: The name of the slider the keys move: the one last moved or clicked.
        self.selected = ""
        #: Plots being sampled, by identity, and whether a slider moved meanwhile.
        self._asked: dict[int, bool] = {}
        #: Cache the result of trying a name in a place until the names change.
        #: Reading all the affected expressions can take long.
        self.previews: dict[tuple[str, int | str], frozenset[str] | None] = {}

    def __iter__(self) -> Iterator[Slider]:
        return iter(self._held.values())

    def __len__(self) -> int:
        return len(self._held)

    def __getitem__(self, name: str) -> Slider:
        return self._held[name]

    def __contains__(self, name: str) -> bool:
        return name in self._held

    def sync(self, plots: Sequence[Plot]) -> set[str]:
        """Show a slider for every name that is one in `plots` and no others, and give
        the plots their values. Returns the names of sliders whose value had to change.

        A slider keeps its range and value, also while no plot has it, unless the
        variable's declaration changed, which it then follows.
        """
        wanted: dict[str, Allowed] = {}
        for plot in plots:
            for name in plot.options.sliders:
                allowed = _declared(plot, name)
                known = wanted.get(name)
                wanted[name] = allowed if known is None else _both(known, allowed)
        moved = set()
        for name, allowed in wanted.items():
            known = self._known.get(name)
            made = Slider.of(allowed)
            if known is None:
                self._known[name] = made
            elif known.allowed != made.allowed:
                made.value, before = known.value, known.value
                made.hold()
                self._known[name] = made
                if made.value != before:
                    moved.add(name)
        self._held = {name: one for name, one in self._known.items() if name in wanted}
        if self.selected not in self._held:
            self.following()
        living = {id(plot) for plot in plots}
        self._asked = {key: on for key, on in self._asked.items() if key in living}
        for plot in plots:
            self.fill(plot)
        return moved

    def fill(self, plot: Plot) -> None:
        """Give a plot the values its sliders have now."""
        plot.slider_values = tuple(self._held[name].value for name in plot.options.sliders)

    def select(self, name: str) -> None:
        """Make a slider the one the keys move."""
        if name in self._held:
            self.selected = name

    def following(self) -> None:
        """Select the slider after the selected one, around the end. That one may be
        gone, its name now on an axis, so that putting the selected name on the axis
        again and again goes through all of them."""
        names = list(self._known)
        at = names.index(self.selected) + 1 if self.selected in names else 0
        onward = (*names[at:], *names[:at])
        self.selected = next((name for name in onward if name in self._held), "")

    def clear(self) -> None:
        """Forget all sliders and what the names are."""
        self.roles = Roles()
        self._known, self._held, self._asked = {}, {}, {}
        self.selected = ""

    def said(self, name: str) -> str:
        """The name with its value, as in `a := 2`."""
        return f"{name} := {self._known[name].texts()[0]}"

    def move(self, name: str, value: float) -> bool:
        """Set and select a slider, saying whether its value changed."""
        self.select(name)
        slider = self._held.get(name)
        if slider is None or slider.value == value:
            return False
        slider.value = value
        return True

    # -- sampling ----------------------------------------------------------

    def asked(self, plot: Plot) -> None:
        """Note that a sampling of `plot` was asked for."""
        self._asked[id(plot)] = False

    def pursue(self, plot: Plot) -> bool:
        """Whether to sample `plot` now, a slider of it having moved. If not, it is
        being sampled, and `landed` says to sample it again."""
        self.fill(plot)
        if id(plot) not in self._asked:
            return True
        self._asked[id(plot)] = True
        return False

    def landed(self, plot: Plot) -> bool:
        """Note that the sampling of `plot` last asked for is done. Returns whether a
        slider moved since, so that it has to be sampled again."""
        return self._asked.pop(id(plot), False)

    # -- what a picture says -------------------------------------------------

    def lines(self, plots: Iterable[Plot]) -> tuple[str, ...]:
        """The values of the sliders of `plots`, such as `a := 2, b := 0.5`, for a
        picture that leaves the window: as many to a line as a plot's name is long."""
        shown = {name for plot in plots for name in plot.options.sliders}
        lines: list[str] = []
        for slider in self:
            if slider.name not in shown:
                continue
            said = self.said(slider.name)
            if lines and len(lines[-1]) + len(said) + 2 <= NAME_WIDTH:
                lines[-1] += f", {said}"
            else:
                lines.append(said)
        return tuple(lines)


class Sliding:
    """What a plot window of either backend does with its sliders and the names on its
    axes.

    The window has `plots`, `polar` coordinates or not, a `session` and a `number`, and
    reads typed text in `_state` and `_context`. It draws the sliders in `_show_sliders`,
    the names on its axes and of its parameters in `_show_names`, puts back the text of
    a field in `_restore_slider`, evaluates an expression in `_evaluated`, samples a plot
    anew, after a slider of it moved, with `_start(plot, slid=True)`, and says things
    with `say`, the last of them kept in `_message`. Its menus are of the `axis_choices`
    and the `parameter_choices`.
    """

    sliders: Sliders

    #: How many axes the window has.
    axis_count = 2

    #: Whether plots are being added and removed `together`, and the names on the axes
    #: changed meanwhile.
    _together = _stale = False

    #: What was last said about names that got sliders (see `note`).
    _noted = ""

    def slider_handlers(self) -> dict[str, Callable[[], None]]:
        """The handlers of the sliders' keys, by control name."""
        return {
            "slider.next": self.next_slider,
            "slider.swap": self._vary_slider,
            "slider.down": lambda: self.nudge_slider(-1),
            "slider.up": lambda: self.nudge_slider(1),
            "slider.down.fast": lambda: self.nudge_slider(-FAST),
            "slider.up.fast": lambda: self.nudge_slider(FAST),
        }

    def _sync_sliders(self) -> None:
        """Have the sliders and the names the plots have, after the plot list
        changed."""
        self._slid(self.sliders.sync(self.plots))
        self._renamed()

    def _renamed(self) -> None:
        """Show the names on the axes and of the parameters, and what they can be, after
        the plots or their coordinates changed."""
        self._stale = self._together
        if not self._together:
            self.sliders.previews.clear()
            self._show_names()
            self._show_variables()

    @contextmanager
    def together(self) -> Iterator[None]:
        """Have the plots added and removed meanwhile show the names once, at the end:
        what they can be takes a reading of every expression."""
        outer, self._together = self._together, True
        try:
            yield
        finally:
            self._together = outer
            if self._stale:
                self._renamed()

    def _slid(self, names: Collection[str]) -> None:
        """Draw the sliders, and the plots that have one of `names` at its new value."""
        self._show_sliders()
        self._show_variables()
        for plot in self.plots:
            if set(names) & set(plot.options.sliders) and self.sliders.pursue(plot):
                self._start(plot, slid=True)

    def select_slider(self, name: str) -> None:
        """Make a slider the one the keys move."""
        self.sliders.select(name)
        self._show_sliders()

    def next_slider(self) -> None:
        """`S`: select the next slider."""
        self.sliders.following()
        self._show_sliders()

    def slide(self, name: str, position: int) -> None:
        """Move a slider to a step of its track."""
        if name in self.sliders:
            self._move(name, self.sliders[name].at(position))

    def nudge_slider(self, count: int) -> None:
        """`,` and `.`: move the selected slider by some steps."""
        name = self.sliders.selected
        if name:
            self._move(name, self.sliders[name].nudged(count))

    def _move(self, name: str, value: float) -> None:
        self._slid({name} if self.sliders.move(name, value) else ())

    def type_slider(self, name: str, field: str, text: str) -> None:
        """Take what was typed into a slider's field: an expression such as `π/2`.

        Like the window's other fields, it is parsed with the last plot's parse state
        and evaluated where the plots are sampled. What is no number the slider can have
        is refused, and the field shows what it did.
        """
        self.sliders.select(name)
        nodes = forms.parsed((text,), self._state)
        if nodes is None:
            self._restore_slider(name, field)
            self.say(forms.SLIDER_EXPRESSIONS.format(name=name))
            return
        self._evaluated(
            (self.number, "slider", name, field),
            nodes[0],
            lambda number: self._typed_slider(name, field, number),
        )

    def _typed_slider(self, name: str, field: str, number: float) -> None:
        """Give a slider the number typed for it, or say why not."""
        if name not in self.sliders:
            return
        slider = self.sliders[name]
        before = slider.value
        trouble = slider.typed(field, number)
        self._slid({name} if slider.value != before else ())
        if trouble:
            self._restore_slider(name, field)
            self.say(trouble)

    # -- the names on the axes ---------------------------------------------

    def names_on_axes(self) -> tuple[tuple[str, ...], ...]:
        """The names on each axis, or in polar coordinates those of the angle and of the
        distance."""
        return axis_names(self.plots, self.axis_count)

    def axis_choices(self, at: int) -> tuple[Choice, ...]:
        """The menu of axis `at`: the names there, those on other axes, which exchange
        places with them, and the sliders. It is empty if it would change nothing."""
        there = {
            plot.on_axes[at]
            for plot in self.plots
            if at < len(plot.on_axes) and plot.on_axes[at]
        }
        names = self.names_on_axes()
        elsewhere = [name for each in names for name in each if name not in names[at]]
        candidates = dict.fromkeys(
            (*elsewhere, *(slider.name for slider in self.sliders))
        )
        offered = []
        for name in candidates:
            if not self._fits(name, at):
                continue
            extra = self._preview(name, at, self._putting(name, at))
            if extra is not None:
                detail = self._placing_detail(name, at, there, extra)
                offered.append(Choice(name, name, detail=detail))
        held = {name for plot in self.plots for name in plot.names}
        if self._freed(at) and AXES[at] not in held:
            offered.append(Choice(AXES[at], "Reset axis", detail=_as_sliders(there)))
        if not offered:
            return ()
        current = [name for name in names[at] if name in there]
        return (*self._current_choices(current), *offered)

    def _placing_detail(
        self, name: str, at: int, there: set[str], extra: frozenset[str]
    ) -> str:
        """Include sliders created in other plots besides those leaving this axis."""
        sharing = [plot for plot in self.plots if name in plot.names]
        gone, before = Roles.axis_changes(name, at, sharing)
        if name in self.sliders.roles.variables and before:
            detail = self._exchange_detail(at, gone, before)
            if extra:
                detail += " and " + _as_sliders(extra, verb="use")
            return detail
        if gone or extra:
            return _as_sliders(gone | extra)
        return "Add to this axis" if there else "Use on this axis"

    def _exchange_detail(self, at: int, gone: set[str], before: set[int]) -> str:
        """Name whole axes only when each has just one variable to exchange."""
        if not gone:
            return "Move here from another axis"
        axes = self.names_on_axes()
        if len(before) == 1 and len(gone) == len(axes[at]) == 1:
            (other,) = before
            if len(axes[other]) == 1:
                if self.axis_count == 3:
                    return f"Swap {AXES[at].upper()} and {AXES[other].upper()} axes"
                return "Swap coordinates" if self.polar else "Swap axes"
        return f"Swap with {forms.named(sorted(gone))}"

    def axis_menu(self, at: int) -> tuple[Choice, ...]:
        """The quick choices under an axis or polar coordinate."""
        choices = list(self.axis_choices(at))
        if not choices:
            return ()
        # Separate the axes from the sliders, but don't fence in a lone current name.
        for i, choice in enumerate(choices):
            if choice.name in self.sliders:
                if i > 1 or (i == 1 and not choices[0].checked):
                    choices[i] = replace(choice, separated=True)
                break
        return self._quick_menu(self._axis_heading(at), tuple(choices))

    def parameter_menu(self, plot: Plot | None, which: int) -> tuple[Choice, ...]:
        """The quick choices under one parameter name."""
        if plot is None or not 0 <= which < len(plot.parameters):
            return ()
        choices = self.parameter_choices(plot, which) or self._current_choices(
            (plot.parameters[which],)
        )
        return self._quick_menu(self._parameter_heading(plot, which), choices)

    def add_parameter_menu(self, plot: Plot | None) -> tuple[Choice, ...]:
        """Offer to turn a point into a curve or a space curve into a surface."""
        choices = self.add_parameter_choices(plot)
        return self._quick_menu("Add parameter", choices) if choices else ()

    def _quick_menu(
        self, heading: str, choices: tuple[Choice, ...]
    ) -> tuple[Choice, ...]:
        """Surround the choices with their heading and a way to edit all roles."""
        return (
            Choice("", heading, enabled=False),
            replace(choices[0], separated=True),
            *choices[1:],
            Choice(VARIABLES, "Variables...", separated=True),
        )

    def _current_choices(self, names: Sequence[str]) -> tuple[Choice, ...]:
        """Mark the names already in this role, one check per name."""
        return tuple(Choice(name, name, checked=True, enabled=False) for name in names)

    def _parameter_heading(self, plot: Plot, which: int) -> str:
        """Number the parameters only on a surface that has two."""
        if len(plot.parameters) == 1:
            return "Parameter"
        return ("First parameter", "Second parameter")[which]

    def _axis_heading(self, at: int) -> str:
        """Name the coordinate even when no variable stands there."""
        if self.polar:
            return ("Angle", "Distance")[at]
        if self.axis_count == 3:
            return f"{AXES[at].upper()} axis"
        return ("Horizontal axis", "Vertical axis")[at]

    def axis_title(self, at: int, names: str) -> str:
        """Title of a 3D axis menu beside the box fields."""
        axis = AXES[at]
        title = axis.upper()
        return f"{title}: {names}" if names and names != axis else title

    def parameter_choices(self, plot: Plot | None, which: int) -> tuple[Choice, ...]:
        """The menu of a parameter of `plot`, by its place: the other names the plot
        holds that can be variables, and whether it can become a slider."""
        names = () if plot is None else plot.parameters
        if not 0 <= which < len(names):
            return ()
        there = names[which]
        offered = []
        for name in plot.names:
            if name not in self.sliders:
                continue
            change = partial(Roles.replace, name=name, other=there)
            extra = self._preview(name, there, change)
            if extra is not None:
                offered.append(Choice(name, name, detail=_as_sliders(extra | {there})))
        if len(names) == 2:
            text = f"Draw a curve with a slider for {there}"
            offered.append(Choice("", text, separated=True))
        return (*self._current_choices((there,)), *offered) if offered else ()

    def add_parameter_choices(
        self, plot: Plot | None, *, only: bool = False
    ) -> tuple[Choice, ...]:
        """Sliders that can be promoted without replacing a parameter of the target.

        The displayed ranges identify the target when it has parameters. A point with
        slider coordinates has no range fields, so consider it here too.
        """
        targets = [
            one
            for one in self.plots
            if (not only or one is plot)
            and not one.on_axes
            and (not one.parameters or (one is plot and len(one.parameters) < _room(one)))
        ]
        full = {
            name
            for one in self.plots
            if one.parameters and len(one.parameters) >= _room(one)
            for name in one.names
        }
        offered = []
        for slider in self.sliders:
            name = slider.name
            if name in full or not any(name in one.names for one in targets):
                continue
            extra = self._preview(name, "", partial(Roles.replace, name=name, other=""))
            if extra is None:
                continue
            surface = plot is not None and plot.parameters and name in plot.names
            detail = "Draw a surface" if surface else "Draw a curve"
            if extra:
                detail += " and " + _as_sliders(extra, verb="use")
            offered.append(Choice(name, name, detail=detail))
        return tuple(offered)

    def choose_parameter(self, plot: Plot | None, which: int, name: str) -> None:
        """Apply a choice from a parameter's range menu."""
        if plot is None or not any(
            choice.name == name and not choice.checked
            for choice in self.parameter_choices(plot, which)
        ):
            return
        other = plot.parameters[which]
        if name:
            self.put_parameter(name, other)
        else:
            self._change(partial(Roles.demote, name=other))

    def add_parameter(self, plot: Plot | None, name: str) -> None:
        """Apply a choice from the Add parameter menu."""
        if any(choice.name == name for choice in self.add_parameter_choices(plot)):
            self.put_parameter(name, "")

    def variables_sections(self) -> tuple[tuple[str, tuple[VariableRow, ...]], ...]:
        """Describe the live editor using the same choices as the quick menus."""
        axes = tuple(
            VariableRow(
                self._axis_heading(at), ("axis", at, 0),
                self.axis_choices(at) or self._current_choices(names),
            )
            for at, names in enumerate(self.names_on_axes())
        )
        sliders = tuple(
            VariableRow(
                slider.name, fields=("Value", "Minimum", "Maximum"),
                values=slider.texts(), slider=slider.name,
            )
            for slider in self.sliders
        )
        sections = [("Axes", axes), ("Sliders", sliders)]
        for index, plot in enumerate(self.plots):
            parameters = plot.parameters
            ranged = parameters
            if plot.kind is PlotKind.POLAR:
                ranged = ("Distance" if plot.curve.angle else "Angle",)
            rows = [
                VariableRow(
                    self._parameter_heading(plot, which), ("parameter", index, which),
                    self.parameter_choices(plot, which) or self._current_choices((name,)),
                )
                for which, name in enumerate(parameters)
            ]
            if ranged:
                limits = plot.limits if self.axis_count == 3 else (plot.trange,)
                rows.append(VariableRow(
                    "Ranges", ("ranges", index, 0),
                    fields=tuple(
                        f"{name} {end}" for name in ranged for end in ("from", "to")
                    ),
                    values=tuple(
                        text
                        for at, pair in enumerate(limits)
                        for text in ends(*pair, plot.spelled[2 * at : 2 * at + 2])
                    ),
                ))
            added = self.add_parameter_choices(plot, only=True)
            if added:
                rows.append(VariableRow("Add parameter", ("add", index, 0), added))
            if rows:
                sections.append((plot.named, tuple(rows)))
        return tuple(sections)

    def edit_variable_choice(self, action: str, at: int, which: int, name: str) -> None:
        """Check the editor's choice against the roles still available in the window."""
        if action == "axis" and 0 <= at < self.axis_count:
            if any(one.name == name and one.enabled for one in self.axis_choices(at)):
                self.put(name, at)
        elif 0 <= at < len(self.plots):
            plot = self.plots[at]
            if action == "parameter":
                self.choose_parameter(plot, which, name)
            elif action == "add" and any(
                one.name == name for one in self.add_parameter_choices(plot, only=True)
            ):
                self.add_parameter(plot, name)

    def edit_variable_ranges(self, index: int, texts: Sequence[str]) -> None:
        """Parse bounds in the chosen plot's worksheet and resample that plot."""
        if not 0 <= index < len(self.plots):
            return
        plot = self.plots[index]
        names = plot.parameters
        if not names and self.axis_count == 2 and plot.kind in PARAMETRIZED:
            names = (plot.parameter,)
        if not names or len(texts) != 2 * len(names):
            return
        bounds = forms.parsed(texts, plot.state)
        if bounds is None:
            self.say(forms.PARAMETER_EXPRESSIONS.format(parameter=forms.named(names)))
            self._show_variables()
            return
        plot.bounds = bounds
        self._start(plot)

    def _show_variables(self) -> None:
        """Refresh an open Variables editor."""

    def axis_label(self, at: int) -> str:
        """Label a variable-free 2D axis when it still has choices."""
        return self._axis_heading(at) if self.axis_choices(at) else ""

    def _fits(self, name: str, at: int) -> bool:
        """Whether some plot can have `name` on axis `at`."""
        return any(
            name in plot.names and plot.gives_way(name, at) is not None
            for plot in self.plots
        )

    def _preview(
        self, name: str, place: int | str, change: Callable[[Roles], set[str]]
    ) -> frozenset[str] | None:
        """Extra sliders if `name` takes this place, or None if a plot forbids it."""
        known = self.sliders.previews
        if (name, place) not in known:
            known[name, place] = self.session.extra_sliders(self.number, change, name)
        return known[name, place]

    def _putting(self, name: str, at: int) -> Callable[[Roles], set[str]]:
        """What putting `name` on axis `at` changes in the roles."""
        return lambda roles: roles.put(name, at, self.plots, self.polar)

    def _freed(self, at: int) -> bool:
        """Whether the axis can do without a variable: something is on it, and every
        plot that has a variable there still has one to be drawn over, or says what its
        height is without any, as `y = a` does."""
        found = [
            plot for plot in self.plots if at < len(plot.on_axes) and plot.on_axes[at]
        ]
        return not self.polar and bool(found) and all(plot.spare(at) for plot in found)

    def put(self, name: str, at: int) -> None:
        """Put a name on an axis, as its menu does. The axis's own name, which no plot
        holds, leaves the axis without a variable."""
        if any(name in plot.names for plot in self.plots):
            if self._fits(name, at):
                self._change(self._putting(name, at), name)
        elif self._freed(at):
            self._change(lambda roles: roles.free(at, self.plots))

    def put_parameter(self, name: str, other: str) -> None:
        """Draw over `name` in the place of the parameter `other`, "" for none."""
        self._change(lambda roles: roles.replace(name, other), name)

    def _change(self, change: Callable[[Roles], set[str]], first: str = "") -> None:
        """Change what names are and draw the plots so, or say which plot can't have
        `first` as a variable."""
        label = self.session.settle(self.number, change, first)
        if label is not None:
            self.say(forms.FIXED.format(label=label, name=first))

    def _vary_slider(self) -> None:
        """Choose the selected slider's usual axis, or resolve parameter choices."""
        name = self.sliders.selected
        if not name or any(self._fits(name, at) for at in range(self.axis_count)):
            self.swap_slider()
            return
        plot = self._ranged_plot()
        choices = self._parameter_destinations(plot, name)
        if len(choices) > 1:
            self._show_parameter_destinations(name, choices)
        elif choices:
            self.put_parameter(name, choices[0].name)
        else:
            self.swap_slider()

    def _parameter_destinations(self, plot: Plot | None, name: str) -> tuple[Choice, ...]:
        """Destinations for the selected slider among the displayed parameter ranges."""
        if plot is None or name not in plot.names:
            return ()
        choices = tuple(
            Choice(parameter, f"Replace parameter {parameter}")
            for which, parameter in enumerate(plot.parameters)
            if any(
                one.name == name and not one.checked
                for one in self.parameter_choices(plot, which)
            )
        )
        if any(one.name == name for one in self.add_parameter_choices(plot)):
            return (*choices, Choice("", "Add parameter"))
        return choices

    def _vary_parameter(self, name: str, other: str) -> None:
        """Apply a parameter destination picked after pressing V."""
        choices = self._parameter_destinations(self._ranged_plot(), name)
        if any(one.name == other for one in choices):
            self.put_parameter(name, other)

    def _ranged_plot(self) -> Plot | None:
        """The plot the parameter range fields are about."""
        return None

    def _show_parameter_destinations(self, name: str, choices: Sequence[Choice]) -> None:
        """Ask where to put a slider when V has several possible destinations."""
        raise NotImplementedError

    def swap_slider(self, name: str = "") -> None:
        """For `V`, put the selected slider on the horizontal axis or make it a parameter.

        That is the angle in polar coordinates, or the distance for a name that can't be
        the angle. A name that only parametric plots hold takes the place of the first
        parameter, or none where their shape has room for one more.
        """
        name = name or self.sliders.selected
        if name not in self.sliders:
            return
        self.sliders.select(name)
        for at in range(self.axis_count):
            if self._fits(name, at):
                self.put(name, at)
                return
        other = ""
        for plot in self.plots:
            if name in plot.names and len(plot.parameters) >= _room(plot):
                other = other or plot.parameters[0]
        self.put_parameter(name, other)

    def note(self, names: Sequence[str]) -> None:
        """Say that the variables `names` have sliders now, or with none, no longer say
        what was said of others."""
        before, self._noted = self._noted, forms.slid(names) if names else ""
        if self._noted or (before and self._message == before):
            self.say(self._noted)

    def _show_sliders(self) -> None:
        raise NotImplementedError

    def _show_names(self) -> None:
        raise NotImplementedError

    def _restore_slider(self, name: str, field: str) -> None:
        raise NotImplementedError

    def _evaluated(self, key: Any, node: Node, done: Callable[[float], None]) -> None:
        raise NotImplementedError


def _as_sliders(names: Collection[str], verb: str = "Use") -> str:
    """Describe the sliders a change of variables would create."""
    subject = forms.named(sorted(names))
    what = "a slider" if len(names) == 1 else "sliders"
    return f"{verb} {what} for {subject}"


def _room(plot: Plot) -> int:
    """How many parameters the shape of a parametric plot can have."""
    spatial = plot.kind in PARAMETERS
    return max(PARAMETERS.values()) if spatial or plot.kind is PlotKind.POINTS else 1


def _declared(plot: Plot, name: str) -> Allowed:
    """What `plot`'s worksheet declares `name` to be."""
    source = plot.source
    if source is not None and source.subject is not None:
        for allowed in source.subject.allowed:
            if allowed.name == name:
                return allowed
    return Allowed(name)


def _both(one: Allowed, other: Allowed) -> Allowed:
    """What two plots, whose worksheets may declare a name differently, both allow; or
    the later one's where they have nothing in common."""
    if one == other:
        return one
    low = max(one.low, other.low)
    high = min(one.high, other.high)
    both = Allowed(
        one.name,
        one.integer or other.integer,
        low,
        high,
        all(each.closed_low for each in (one, other) if each.low == low),
        all(each.closed_high for each in (one, other) if each.high == high),
    )
    empty = high < low or (high == low and not both.holds(low))
    return other if empty else both
