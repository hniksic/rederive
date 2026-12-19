"""The sliders of a plot window: their ranges, steps and values, and what moves them.

A variable a plot isn't drawn over has a slider in its window, which gives it a value.
The value is a further argument of the plot's compiled closure, so moving a slider only
samples again. What a slider is, how far a drag or a key moves it and what may be typed
into its fields are decided here, for both backends, which only draw the sliders and
sample the plots.

A window has one slider per name, for every plot that has the name as a slider. It
appears with the first such plot and goes with the last (see `Sliders.sync`).

A drag moves a slider many times while one sampling runs. A new job for a plot makes the
answer of the one running useless, so a plot that asked for a sampling at every move
would show none until the drag paused. `Sliders.pursue` has the window ask for the next
one only once the last was drawn, at the value the slider has by then.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rederive.engine.boundary import Allowed
from rederive.model.expr import Node
from rederive.plot import forms
from rederive.plot.model import NAME_WIDTH, Plot, ends, entered

__all__ = ["FAST", "FIELDS", "Slider", "Sliders", "Sliding"]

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


class Sliders:
    """The sliders of one window, in the order they appeared."""

    def __init__(self) -> None:
        self._held: dict[str, Slider] = {}
        #: The name of the slider the keys move: the one last moved or clicked.
        self.selected = ""
        #: Plots being sampled, by identity, and whether a slider moved meanwhile.
        self._asked: dict[int, bool] = {}

    def __iter__(self) -> Iterator[Slider]:
        return iter(self._held.values())

    def __len__(self) -> int:
        return len(self._held)

    def __getitem__(self, name: str) -> Slider:
        return self._held[name]

    def __contains__(self, name: str) -> bool:
        return name in self._held

    def sync(self, plots: Sequence[Plot]) -> set[str]:
        """Have a slider for every name that is one in `plots` and no others, and give
        the plots their values. Returns the names of sliders whose value had to change.

        A slider keeps its range and value as long as some plot has it, unless the
        variable's declaration changed, which it then follows.
        """
        wanted: dict[str, Allowed] = {}
        for plot in plots:
            for name in plot.options.sliders:
                allowed = _declared(plot, name)
                known = wanted.get(name)
                wanted[name] = allowed if known is None else _both(known, allowed)
        self._held = {name: one for name, one in self._held.items() if name in wanted}
        moved = set()
        for name, allowed in wanted.items():
            known = self._held.get(name)
            made = Slider.of(allowed)
            if known is None:
                self._held[name] = made
            elif known.allowed != made.allowed:
                made.value, before = known.value, known.value
                made.hold()
                self._held[name] = made
                if made.value != before:
                    moved.add(name)
        if self.selected not in self._held:
            self.selected = next(iter(self._held), "")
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
        """Select the slider after the selected one, around the end."""
        names = list(self._held)
        if names:
            self.selected = names[(names.index(self.selected) + 1) % len(names)]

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
        """The values of the sliders of `plots`, such as `a = 2, b = 0.5`, for a picture
        that leaves the window: as many to a line as a plot's name is long."""
        shown = {name for plot in plots for name in plot.options.sliders}
        lines: list[str] = []
        for slider in self:
            if slider.name not in shown:
                continue
            said = f"{slider.name} = {slider.texts()[0]}"
            if lines and len(lines[-1]) + len(said) + 2 <= NAME_WIDTH:
                lines[-1] += f", {said}"
            else:
                lines.append(said)
        return tuple(lines)


class Sliding:
    """What a plot window of either backend does with its sliders.

    The window has `plots`, a `session` and a `number`, reads typed text in `_state` and
    `_context`, and keeps the plot its menu is about in `_pointed`. It draws the sliders
    in `_show_sliders` and puts back the text of a field in `_restore_slider`, evaluates
    an expression in `_evaluated`, samples a plot anew, after a slider of it moved, with
    `_start(plot, slid=True)`, opens a form in `_ask_variables` and says things with
    `say`.
    """

    sliders: Sliders

    def slider_handlers(self) -> dict[str, Callable[[], None]]:
        """The handlers of the sliders' keys and of `Variables...`, by control name."""
        return {
            "plot.variables": self.choose_variables,
            "slider.next": self.next_slider,
            "slider.down": lambda: self.nudge_slider(-1),
            "slider.up": lambda: self.nudge_slider(1),
            "slider.down.fast": lambda: self.nudge_slider(-FAST),
            "slider.up.fast": lambda: self.nudge_slider(FAST),
        }

    def _sync_sliders(self) -> None:
        """Have the sliders the plots have, after the plot list changed."""
        self._slid(self.sliders.sync(self.plots))

    def _slid(self, names: Collection[str]) -> None:
        """Draw the sliders, and the plots that have one of `names` at its new value."""
        self._show_sliders()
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

    def choose_variables(self) -> None:
        """The menu's `Variables...`: type the names of the variables to draw a plot's
        expression over, the others becoming sliders."""
        plot = self._pointed
        if plot is None or plot.source is None:
            return
        form = forms.varying(plot.source.label or plot.source.text, plot.choices)
        self._ask_variables(plot, form, ", ".join(plot.source.drawn_over))

    def _chosen(self, plot: Plot, typed: str) -> None:
        """Draw a plot over the variables typed for it, or say why not."""
        trouble = self.session.redraw(self.number, plot, typed)
        if trouble:
            self.say(trouble)

    def _show_sliders(self) -> None:
        raise NotImplementedError

    def _restore_slider(self, name: str, field: str) -> None:
        raise NotImplementedError

    def _evaluated(self, key: Any, node: Node, done: Callable[[float], None]) -> None:
        raise NotImplementedError

    def _ask_variables(self, plot: Any, form: forms.Form, text: str) -> None:
        raise NotImplementedError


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
