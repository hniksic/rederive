"""Window operations common to the Qt and browser adapters.

Adapters create their own plot records and detach their drawing objects in
_take_out. The window decides what survives replacement, which fields follow
which plot, and when edits or searches change the box.
"""

from collections.abc import Sequence
from typing import Any

from rederive.engine.context import Angle
from rederive.plot import actions, forms, view
from rederive.plot.model import (
    PALETTE,
    PAPER_PALETTE,
    SOLID_PALETTE,
    SOLID_PAPER,
    TURN_SPELLED,
    Plot,
    Surface,
    ends,
    kept_ranges,
    turns,
)
from rederive.plot.protocol import PARAMETRIZED


class Window:
    _counter = 0

    def find(self, worksheet: int, label: str) -> Any:
        for plot in self.plots:
            if plot.worksheet == worksheet and plot.label == label:
                return plot
        return None

    def _visible(self) -> list[Any]:
        """The ordered legend and slider sources for a saved picture."""
        return [plot for plot in self.plots if plot.visible]

    def _replace(self, plot: Plot, existing: Any, again: bool) -> int:
        """Assign a color and return the insertion index after detaching the old row."""
        self._state, self._context = plot.state, plot.context
        if existing is None:
            palette, paper = (
                (SOLID_PALETTE, SOLID_PAPER)
                if isinstance(plot, Surface)
                else (PALETTE, PAPER_PALETTE)
            )
            index = self._counter % len(palette)
            plot.color, plot.paper = palette[index], paper[index]
            self._counter += 1
            return len(self.plots)
        plot.color, plot.paper = existing.color, existing.paper
        at = self.plots.index(existing)
        self._take_out(existing)
        return at if again else len(self.plots)

    def _detach(self, plot: Any) -> None:
        """Invalidate outstanding samples before a replacement can occupy this row."""
        plot.generation += 1
        self.sliders.landed(plot)
        self.plots.remove(plot)
        if self._pointed is plot:
            self._pointed = None

    def _parameter_plot(self, selected: Any) -> Any:
        """Prefer the selected visible plot, then the last visible one with a range."""

        def ranged(plot: Any) -> bool:
            return (
                bool(plot.parameters)
                if isinstance(plot, Surface)
                else plot.kind in PARAMETRIZED
            )

        if selected is not None and selected.visible and ranged(selected):
            return selected
        return next((p for p in reversed(self.plots) if p.visible and ranged(p)), None)


class FlatWindow(Window):
    def _reread(self, plot: Plot) -> None:
        """A new coordinate system starts with one turn in the worksheet unit."""
        plot.reread(self.polar)
        plot.trange, plot.bounds = turns(plot.context, 1)[0], None
        plot.spelled = TURN_SPELLED

    def _prepare(self, plot: Plot, again: bool) -> tuple[int, bool]:
        existing = self.find(plot.worksheet, plot.label)
        shown = True
        self.degrees = plot.context.angle is Angle.DEGREE
        plot.reread(self.polar)
        plot.trange = turns(plot.context, 1)[0]
        if again and existing is not None:
            shown = existing.visible
            plot.connected = existing.connected
            plot.point_size = existing.point_size
            if existing.parameters == plot.parameters:
                plot.trange, plot.spelled = existing.trange, existing.spelled
        return self._replace(plot, existing, again), shown


class SolidWindow(Window):
    _selected: Surface | None = None

    def _prepare(self, plot: Surface, again: bool) -> int:
        existing = self.find(plot.worksheet, plot.label)
        if existing is None:
            plot.wire = self.wired
        else:
            if again:
                plot.hidden = existing.hidden
            plot.wire = existing.wire
            plot.ranges, plot.spelled = kept_ranges(existing, plot, again)
            if existing.implicit and plot.implicit:
                plot.reach = existing.reach
        selected = existing is not None and existing is self._selected
        at = self._replace(plot, existing, again)
        if again and selected:
            self._selected = plot
        return at

    def _detach(self, plot: Any) -> None:
        super()._detach(plot)
        if self._selected is plot:
            self._selected = None

    def _ranged(self) -> Any:
        return self._parameter_plot(self._selected)

    def _shown(self) -> list[str]:
        """The box as its fields show it: the low and high end of each axis in turn."""
        spans, exact = self._current(), self._spelled
        return [
            text
            for at, span in enumerate(spans)
            for text in ends(*span, exact[2 * at : 2 * at + 2])
        ]

    def _parse_box(self, texts: Sequence[str]) -> Any:
        """A new edit supersedes any outstanding answer, even on a syntax error."""
        self._edit += 1
        if len(texts) == 6 and not all(texts):
            self.view_all()
            return None
        bounds = forms.parsed(texts, self._state) if len(texts) == 6 else None
        if bounds is None:
            self._show_box()
            self.say(forms.BOX_EXPRESSIONS)
        return bounds

    def _edited_box(
        self, edited: Sequence[bool], pairs: Sequence[tuple[float, str]]
    ) -> None:
        """Commit a complete valid edit, including the exact spellings, or none of it."""
        values = [value for value, _ in pairs]
        trouble = forms.bounded(values)
        if trouble:
            self._show_box()
            self.say(trouble)
            return
        self._spelled = tuple(pairs)
        x0, x1, y0, y1, z0, z1 = values
        self.reframe((x0, x1), (y0, y1), (z0, z1), edited)

    def reframe(
        self,
        xrange: tuple[float, float],
        yrange: tuple[float, float],
        zrange: tuple[float, float],
        edited: Sequence[bool] | None = None,
    ) -> None:
        """Apply a box typed into the tool row.

        `edited` says which axes were typed into, as `forms.edited` does; without it,
        an axis is edited if it differs from the box shown, up to the rounding of the
        fields.

        A typed box overrides autoscaling from then on, so later plots don't reframe
        it. An edited x or y is also the typed floor (see `view.floored`) from then
        on. In a pane of surfaces only an edited z fixes the box, since x and y are the
        floor; with a shape in the pane, any edit fixes the whole box as typed.
        Unedited fields change nothing, so the autoscaled box isn't frozen by typing
        elsewhere.

        Surfaces are evaluated anew over a floor that moved, and implicit surfaces over
        a box that moved, as `_rebox` says.
        """
        typed = (xrange, yrange, zrange)
        if edited is None:
            shown = self._current()
            edited = [not forms.alike(one, was) for one, was in zip(typed, shown)]
        if not any(edited):
            self._show_box()
            return
        if edited[0]:
            self.xdomain = xrange
        if edited[1]:
            self.ydomain = yrange
        if self._spatial() or edited[2]:
            self._fixed = typed
        self._rebox()

    def view_all(self) -> None:
        """Fit the box to the plots, undoing a typed one.

        Each implicit surface shown is searched for first (see `surface.reach`), from
        the box the other plots give, and the box is fitted once all are found; an
        implicit surface is not searched for otherwise, so a new one keeps the box.
        """
        self._fixed = None
        self._search += 1
        self._seeking = [plot for plot in self.plots if plot.implicit and plot.visible]
        if not self._seeking:
            self._rebox()
            return
        heights, shapes, implicit = self._measured()
        start = view.boxed(
            self.xdomain,
            self.ydomain,
            heights,
            shapes,
            implicit=[view.UNREACHED] * len(implicit),
        )
        assert start is not None
        for plot in list(self._seeking):
            self._seek(plot, start.spans, self._search)

    def scale_box(self, factor: float) -> None:
        """Double or halve the box on every axis about its center, as if typed into
        the fields, so it holds through later plots and View all undoes it. A box the
        numbers can't hold is refused (see `view.scaled`)."""
        box = view.scaled(self._current(), factor)
        if box is None:
            self.say(actions.unscaled(factor))
            return
        x, y, z = box
        self._spelled = ()
        self._edit += 1
        self.reframe(x, y, z, (True, True, True))
