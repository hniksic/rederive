"""The sliders of a Qt plot window and the menus of its axis names.

`plot.sliders` says what a slider is and where a drag, a key or a typed number takes it.
The panel draws one row per slider, under the picture of a 2D or a 3D window. It also
says what stands in the menu of an axis or a parameter, which drops from the name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from rederive.plot import evaluate
from rederive.plot.model import offset_ticks
from rederive.plot.qt import theme
from rederive.plot.qt.sheets import pressed
from rederive.plot.sliders import (
    FAST,
    FIELDS,
    SWAP,
    SWAP_HINT,
    Choice,
    Slider,
    Sliders,
    Sliding,
    tagged,
)

__all__ = ["NamedAxis", "NameButton", "Panel", "SlidingWindow"]

#: The height of a row, and how many the panel shows before it scrolls, so that a
#: formula with many coefficients leaves room for its picture.
ROW = 28
MOST_ROWS = 5

#: The width of a slider's fields.
FIELD_WIDTH = 72


def _filled(
    menu: Any, choices: Sequence[Choice], picked: Callable[[str], None]
) -> None:
    """Fill a menu of names, calling `picked` with the one chosen."""
    menu.clear()
    for choice in choices:
        action = menu.addAction(choice.label, partial(picked, choice.name))
        action.setCheckable(choice.checked)
        action.setChecked(choice.checked)


class NameButton(QtWidgets.QToolButton):
    """The names of an axis or a parameter in a toolbar, which drop the menu of those
    that can take their place. Without any, it is a mere word.

    `offered` gives the menu as it opens, and `picked` takes the name chosen. `lead`
    stands before the names.
    """

    def __init__(
        self,
        offered: Callable[[], Sequence[Choice]],
        picked: Callable[[str], None],
        lead: str = "",
    ) -> None:
        super().__init__()
        self.setObjectName(theme.NAMING)
        self.setAutoRaise(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self._menu = QtWidgets.QMenu(self)
        self._menu.aboutToShow.connect(lambda: _filled(self._menu, offered(), picked))
        self._offered, self._lead = offered, lead

    def show_names(self, names: str, end: str = ":") -> None:
        """Show `names`, followed by `end` where they have no menu."""
        choosing = bool(self._offered())
        self.setMenu(self._menu if choosing else None)
        self.setEnabled(choosing)
        self.setText(self._lead + tagged(names, choosing, end))


class NamedAxis(pg.AxisItem):
    """An axis of the plane whose label is the names on it, which drop their menu."""

    def __init__(
        self,
        edge: str,
        offered: Callable[[], Sequence[Choice]],
        picked: Callable[[str], None],
    ) -> None:
        super().__init__(edge)
        self.enableAutoSIPrefix(False)
        self._offered, self._picked = offered, picked
        self.menu = QtWidgets.QMenu()

    def tickStrings(self, values: Any, scale: float, spacing: float) -> list[str]:
        # AxisItem omits both endpoint labels if they extend outside its
        # bounds, so each visible tick must stand on its own.
        labels = offset_ticks(values, spacing, relative=False)
        if labels is not None:
            return labels
        return super().tickStrings(values, scale, spacing)

    def show_names(self, names: str, bare: bool = False) -> None:
        """Label the axis with `names`, and with the sign of a menu if they have one,
        but not where the picture leaves the window, `bare`."""
        choosing = not bare and bool(self._offered())
        self.setLabel(tagged(names, choosing, ""))
        cursor = QtCore.Qt.CursorShape.PointingHandCursor
        self.label.setCursor(cursor) if choosing else self.label.unsetCursor()

    def mouseClickEvent(self, event: Any) -> None:
        """Drop the menu on a click on the label. Any other click is the view's."""
        on = self.label.isVisible() and self.label.mapRectToParent(
            self.label.boundingRect()
        ).contains(event.pos())
        if not on or event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseClickEvent(event)
            return
        choices = self._offered()
        if choices:
            event.accept()
            _filled(self.menu, choices, self._picked)
            self.menu.popup(event.screenPos().toPoint())


class _Name(QtWidgets.QLabel):
    """The name in front of a slider, which a click on selects the slider."""

    clicked = QtCore.Signal()

    def mousePressEvent(self, ev: Any) -> None:
        self.clicked.emit()
        ev.accept()


class _Row:
    """The widgets of one slider: its name, its value, its track between the ends of
    its range, and the button that puts its name on the horizontal axis."""

    def __init__(self, owner: Any, name: str) -> None:
        self.name = _Name(f"{name} :=")
        self.name.clicked.connect(partial(owner.select_slider, name))
        self.fields: dict[str, Any] = {}
        #: What the fields show, and what was typed into one and is being evaluated.
        self.shown: dict[str, str] = {}
        self._sent: dict[str, str] = {}
        for field in FIELDS:
            edit = theme.field(FIELD_WIDTH)
            # As the window's other fields, it takes the keys only when clicked, or by
            # Tab from another.
            edit.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            edit.editingFinished.connect(partial(self._edited, owner, name, field))
            # The number takes the place of what was typed, and the keys are the
            # window's again.
            edit.returnPressed.connect(edit.clearFocus)
            self.fields[field] = edit
        self.track = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.track.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.track.setPageStep(FAST)
        self.track.valueChanged.connect(partial(owner.slide, name))
        self.track.sliderPressed.connect(partial(owner.select_slider, name))
        self.swap = QtWidgets.QToolButton()
        self.swap.setText(SWAP)
        self.swap.setToolTip(SWAP_HINT.format(name=name))
        self.swap.setAutoRaise(True)
        self.swap.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.swap.clicked.connect(lambda: owner.swap_slider(name))

    @property
    def widgets(self) -> tuple[Any, ...]:
        """The widgets in the order they stand."""
        value, low, high = (self.fields[field] for field in FIELDS)
        return (self.name, value, low, self.track, high, self.swap)

    def _edited(self, owner: Any, name: str, field: str) -> None:
        """Hand over what was typed, if anything was, and once: leaving a field
        untouched leaves its number as it is, digits the field doesn't show and all."""
        text = self.fields[field].text()
        if text not in (self.shown[field], self._sent.get(field)):
            self._sent[field] = text
            owner.type_slider(name, field, text)

    def show(self, slider: Slider, selected: bool) -> None:
        """Show the slider as it is, leaving alone a field being typed into."""
        self.shown, self._sent = dict(zip(FIELDS, slider.texts(), strict=True)), {}
        for field, text in self.shown.items():
            self.fields[field].present(text)
        held = self.track.blockSignals(True)
        self.track.setRange(0, slider.steps)
        self.track.setValue(slider.position)
        self.track.blockSignals(held)
        color = theme.ACCENT if selected else theme.TEXT
        self.name.setStyleSheet(f"color: {color}; background: transparent;")

    def restore(self, field: str) -> None:
        """Put back what a field showed before it was typed into."""
        self._sent = {}
        self.fields[field].setText(self.shown[field])


class Panel(QtWidgets.QScrollArea):
    """The rows of a window's sliders, hidden while it has none."""

    def __init__(self, owner: Any) -> None:
        super().__init__()
        self._owner = owner
        self.rows: dict[str, _Row] = {}
        self._room = 0
        self.setObjectName("sliders")
        self.setStyleSheet(
            f"QScrollArea#sliders {{ background: {theme.CHROME}; border: 0px;"
            f" border-top: 1px solid {theme.CHROME_EDGE}; }}"
        )
        self.setWidgetResizable(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.setVisible(False)

    def show_sliders(self, sliders: Sliders) -> None:
        """Draw the sliders as they are, with a row for each."""
        names = [slider.name for slider in sliders]
        if names != list(self.rows):
            self._lay_out(names)
        for slider in sliders:
            self.rows[slider.name].show(slider, slider.name == sliders.selected)

    def _lay_out(self, names: list[str]) -> None:
        """Make the rows anew, for other sliders than before."""
        holder = QtWidgets.QWidget()
        holder.setStyleSheet(f"background: {theme.CHROME};")
        grid = QtWidgets.QGridLayout(holder)
        grid.setContentsMargins(10, 2, 10, 2)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(0)
        self.rows = {name: _Row(self._owner, name) for name in names}
        for at, row in enumerate(self.rows.values()):
            grid.setRowMinimumHeight(at, ROW)
            for column, widget in enumerate(row.widgets):
                grid.addWidget(widget, at, column)
        grid.setColumnStretch(3, 1)
        # The rows before are deleted with the widget they stand in.
        self.setWidget(holder)
        before = self._room
        self._room = min(len(names), MOST_ROWS) * ROW + 6 if names else 0
        self.setFixedHeight(self._room)
        self.setVisible(bool(names))
        # The window makes the room, so that the picture keeps its shape and its view.
        window = self._owner
        if not (window.isMaximized() or window.isFullScreen()):
            window.resize(window.width(), window.height() + self._room - before)


class SlidingWindow(Sliding):
    """The sliders of a Qt window, in a panel under its picture.

    `_keyed` and `_loose` are the window's tables of keys, and `_sliding` the actions in
    them that move sliders.
    """

    def _make_sliders(self) -> Panel:
        self.sliders = Sliders()
        self.panel = Panel(self)
        return self.panel

    def _command(self, ev: Any) -> Any:
        """The action a key event is for, or None. The sliders' keys are for nothing in
        a window without any."""
        action = self._keyed.get(pressed(ev)) or self._loose.get(ev.key())
        return None if action in self._sliding and not self.sliders else action

    def _show_sliders(self) -> None:
        self.panel.show_sliders(self.sliders)

    def _restore_slider(self, name: str, field: str) -> None:
        self.panel.rows[name].restore(field)

    def _evaluated(self, key: Any, node: Any, done: Callable[[float], None]) -> None:
        context, unknown = self._context, float("nan")

        def work(_report: Callable[..., None]) -> Any:
            return evaluate.number(node, context, unknown)

        self.session.sample(
            key,
            work,
            lambda answer: done(unknown if isinstance(answer, Exception) else answer),
        )

    def _axis_menu(self, at: int) -> tuple[Any, Any]:
        """What the menu of axis `at` offers, and what choosing from it does."""
        return partial(self.axis_choices, at), lambda name: self.put(name, at)

    def _parameter_menu(self, ranged: Callable[[], Any], which: int) -> tuple[Any, Any]:
        """The same for a parameter of the plot that the range fields are about."""

        def picked(name: str) -> None:
            plot = ranged()
            if plot is not None and which < len(plot.parameters):
                self.put_parameter(name, plot.parameters[which])

        return lambda: self.parameter_choices(ranged(), which), picked
