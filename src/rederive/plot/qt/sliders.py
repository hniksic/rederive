"""The sliders of a Qt plot window: the panel that draws them, and what moves them.

`plot.sliders` says what a slider is and where a drag, a key or a typed number takes it.
The panel draws one row per slider, under the picture of a 2D or a 3D window.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from pyqtgraph.Qt import QtCore, QtWidgets

from rederive.plot import evaluate, forms
from rederive.plot.qt import theme
from rederive.plot.qt.sheets import Sheet, pressed
from rederive.plot.sliders import FAST, FIELDS, Slider, Sliders, Sliding

__all__ = ["Panel", "SlidingWindow"]

#: The height of a row, and how many the panel shows before it scrolls, so that a
#: formula with many coefficients leaves room for its picture.
ROW = 28
MOST_ROWS = 5

#: The width of a slider's fields.
FIELD_WIDTH = 72


class _Name(QtWidgets.QLabel):
    """The name in front of a slider, which a click on selects the slider."""

    clicked = QtCore.Signal()

    def mousePressEvent(self, ev: Any) -> None:
        self.clicked.emit()
        ev.accept()


class _Row:
    """The widgets of one slider: its name, its value, and its track between the ends
    of its range."""

    def __init__(self, owner: Any, name: str) -> None:
        self.name = _Name(f"{name} =")
        self.name.clicked.connect(partial(owner.select_slider, name))
        self.fields: dict[str, Any] = {}
        #: What the fields show, and what was typed into one and is being evaluated.
        self.shown: dict[str, str] = {}
        self._sent: dict[str, str] = {}
        for field in FIELDS:
            edit = theme.field(FIELD_WIDTH)
            # As the window's other fields, it takes the keys only when clicked.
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

    @property
    def widgets(self) -> tuple[Any, ...]:
        """The widgets in the order they stand."""
        fields = self.fields
        return (self.name, fields["value"], fields["low"], self.track, fields["high"])

    def _edited(self, owner: Any, name: str, field: str) -> None:
        """Hand over what was typed, if anything was, and once: leaving a field
        untouched leaves its number as it is, digits the field doesn't show and all."""
        text = self.fields[field].text()
        if text not in (self.shown[field], self._sent.get(field)):
            self._sent[field] = text
            owner.type_slider(name, field, text)

    def show(self, slider: Slider, selected: bool) -> None:
        """Show the slider as it is, leaving alone a field being edited."""
        self.shown, self._sent = dict(zip(FIELDS, slider.texts(), strict=True)), {}
        for field, text in self.shown.items():
            if not self.fields[field].hasFocus():
                self.fields[field].setText(text)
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
        #: The dialog of `Variables...`, once opened.
        self.chooser: Any = None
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

    def _ask_variables(self, plot: Any, form: forms.Form, text: str) -> None:
        self.chooser = Sheet(self, form)
        self.chooser.fill({"over": text})
        self.chooser.accepted.connect(
            lambda: self._chosen(plot, *self.chooser.said(("over",)))
        )
        self.chooser.open()
