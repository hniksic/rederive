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
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from rederive.plot import evaluate
from rederive.plot.model import offset_ticks
from rederive.plot.qt import theme
from rederive.plot.qt.sheets import Variables, pressed
from rederive.plot.sliders import (
    ADD_PARAMETER,
    ARROW,
    FAST,
    FIELDS,
    VARIABLES,
    Choice,
    Slider,
    Sliders,
    Sliding,
    tagged,
)

__all__ = ["NameButton", "NamedAxis", "Panel", "SlidingWindow"]

#: The height of a row, and how many the panel shows before it scrolls, so that a
#: formula with many coefficients leaves room for its picture.
ROW = 28
MOST_ROWS = 5

#: The width of a slider's fields.
FIELD_WIDTH = 72


def _consequence_column(metrics: QtGui.QFontMetrics, names: Sequence[str]) -> int:
    """Place consequences after the widest name in a two-column row."""
    widest = max((metrics.horizontalAdvance(name) for name in names), default=0)
    return widest + round(metrics.horizontalAdvance("M") * 1.5)


class _RoleMenu(QtWidgets.QMenu):
    """Keep the native menu interaction, with a quieter consequence column."""

    def paintEvent(self, event: Any) -> None:
        """Align explanations independently of the heading and single-column rows."""
        super().paintEvent(event)
        painter = QtWidgets.QStylePainter(self)
        names = [action.data()[0] for action in self.actions() if action.data()]
        column = _consequence_column(self.fontMetrics(), names)
        for action in self.actions():
            rect = self.actionGeometry(action)
            if not rect.intersects(event.rect()) or action.isSeparator():
                continue
            row = action.data()
            heading = not action.isEnabled() and not action.isCheckable()
            if not row and not heading:
                continue
            option = QtWidgets.QStyleOptionMenuItem()
            self.initStyleOption(option, action)
            option.rect = rect
            if row:
                option.text = row[0]
            else:
                # The heading is brighter only when drawn. It remains disabled.
                option.state |= QtWidgets.QStyle.StateFlag.State_Enabled
            painter.fillRect(rect, QtGui.QColor(theme.CHROME))
            painter.drawControl(QtWidgets.QStyle.ControlElement.CE_MenuItem, option)
            if row:
                # The native menu has a checkmark gutter and 14 px of item padding.
                consequence = rect.adjusted(27 + column, 0, 0, 0)
                painter.setFont(option.font)
                painter.setPen(QtGui.QColor(theme.TEXT))
                painter.drawText(
                    consequence, QtCore.Qt.AlignmentFlag.AlignVCenter, row[1]
                )
        painter.end()


def _filled(
    menu: Any, choices: Sequence[Choice], picked: Callable[[str], None]
) -> None:
    """Fill a menu of names, calling `picked` with the one chosen."""
    menu.clear()
    metrics = menu.fontMetrics()
    names = [choice.label for choice in choices if choice.detail]
    column = _consequence_column(metrics, names)
    for choice in choices:
        if choice.separated:
            menu.addSeparator()
        text = choice.label
        if choice.detail:
            # Give Qt the full row for sizing and accessibility, without using its
            # shortcut column, which reserves space against every row's title.
            space = metrics.horizontalAdvance(" ")
            needed = column - metrics.horizontalAdvance(choice.label)
            text += " " * ((needed + space - 1) // space) + choice.detail
        action = menu.addAction(text, partial(picked, choice.name))
        if choice.detail:
            action.setData((choice.label, choice.detail))
        action.setCheckable(choice.checked)
        action.setChecked(choice.checked)
        action.setEnabled(choice.enabled)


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
        axis: bool = False,
    ) -> None:
        super().__init__()
        self.setObjectName(theme.NAMING)
        self.setProperty("axisMenu", axis)
        self._axis = axis
        self.setAutoRaise(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self._menu = _RoleMenu(self)
        self._menu.aboutToShow.connect(lambda: _filled(self._menu, offered(), picked))
        self._offered, self._lead = offered, lead

    def set_lead(self, lead: str) -> None:
        """Set the words before the next name shown."""
        self._lead = lead

    def offer(self, choices: Sequence[Choice], picked: Callable[[str], None]) -> None:
        """Pop up a keyboard command's choices just below this name."""
        menu = QtWidgets.QMenu(self)
        _filled(menu, choices, picked)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.mapToGlobal(QtCore.QPoint(0, self.height())))

    def show_names(self, names: str, end: str = ":") -> None:
        """Show `names`, followed by `end` where they have no menu."""
        choosing = bool(self._offered())
        self.setMenu(self._menu if choosing else None)
        self.setEnabled(choosing)
        self.setText(self._lead + tagged(names, choosing, end))

    def paintEvent(self, event: Any) -> None:
        """Draw the arrow in its own color while retaining the native button."""
        if not self._axis or not self.isEnabled():
            super().paintEvent(event)
            return
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionToolButton()
        self.initStyleOption(option)
        label = option.text.removesuffix(ARROW)
        option.text = ""
        painter.drawComplexControl(QtWidgets.QStyle.ComplexControl.CC_ToolButton, option)
        metrics = self.fontMetrics()
        left = (self.width() - metrics.horizontalAdvance(label + ARROW)) // 2
        baseline = (self.height() + metrics.ascent() - metrics.descent()) // 2
        ink = theme.TEXT_OVER if self.underMouse() else theme.FIELD_TEXT
        painter.setPen(QtGui.QColor(ink))
        painter.drawText(left, baseline, label)
        painter.setPen(QtGui.QColor(theme.AXIS_ARROW))
        painter.drawText(left + metrics.horizontalAdvance(label), baseline, ARROW)


class _AxisLabel(QtWidgets.QGraphicsTextItem):
    """The axis text with a quiet highlight while the pointer is over its menu."""

    _hovered = False

    def choose(self, choosing: bool) -> None:
        """Highlight the label on hover only while it opens a menu."""
        self.setAcceptHoverEvents(choosing)
        if not choosing:
            self._hovered = False
        self.update()

    def hoverEnterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def paint(self, painter: Any, option: Any, widget: Any = None) -> None:
        if self._hovered:
            painter.save()
            painter.setBrush(QtGui.QColor(theme.AXIS_HOVER))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawRoundedRect(self.boundingRect().adjusted(1, 1, -1, -1), 3, 3)
            painter.restore()
        super().paint(painter, option, widget)


class NamedAxis(pg.AxisItem):
    """An axis of the plane whose label is the names on it, which drop their menu."""

    def __init__(
        self,
        edge: str,
        offered: Callable[[], Sequence[Choice]],
        picked: Callable[[str], None],
    ) -> None:
        self._choosing = False
        super().__init__(edge)
        original = self.label
        self.label = _AxisLabel(self)
        self.label.setRotation(original.rotation())
        self.label.setVisible(original.isVisible())
        original.setParentItem(None)
        original.deleteLater()
        self.enableAutoSIPrefix(False)
        self._offered, self._picked = offered, picked
        self.menu = _RoleMenu()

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
        self._choosing = not bare and bool(self._offered())
        self.setLabel(tagged(names, self._choosing, ""))
        self.label.choose(self._choosing)
        cursor = QtCore.Qt.CursorShape.PointingHandCursor
        self.label.setCursor(cursor) if self._choosing else self.label.unsetCursor()

    def labelString(self) -> str:
        """Give just the menu arrow its accent color."""
        text = super().labelString()
        if self._choosing:
            arrow = f'<span style="color: {theme.AXIS_ARROW}">{ARROW}</span>'
            return text.replace(ARROW, arrow)
        return text

    def mouseClickEvent(self, event: Any) -> None:
        """Drop the menu on a click on the label. Any other click is the view's."""
        on = self.label.isVisible() and self.label.mapRectToParent(
            self.label.boundingRect()
        ).contains(event.pos())
        if (
            not self._choosing
            or not on
            or event.button() != QtCore.Qt.MouseButton.LeftButton
        ):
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
    its range."""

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

    @property
    def widgets(self) -> tuple[Any, ...]:
        """The widgets in the order they stand."""
        value, low, high = (self.fields[field] for field in FIELDS)
        return (self.name, value, low, self.track, high)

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
        return (
            partial(self.axis_menu, at),
            lambda name: self._choose_role(name, self.put, at),
        )

    def _parameter_menu(self, ranged: Callable[[], Any], which: int) -> tuple[Any, Any]:
        """The same for a parameter of the plot that the range fields are about."""

        return (
            lambda: self.parameter_menu(ranged(), which),
            lambda name: self._choose_role(
                name, partial(self.choose_parameter, ranged(), which)
            ),
        )

    def _add_parameter_button(self, ranged: Callable[[], Any]) -> NameButton:
        """Build the menu for promoting a slider to an additional parameter."""
        return NameButton(
            lambda: self.add_parameter_menu(ranged()),
            lambda name: self._choose_role(name, partial(self.add_parameter, ranged())),
        )

    def _show_add_parameter(self, button: NameButton) -> None:
        """Show the button only when there is a parameter to add."""
        button.show_names(ADD_PARAMETER, "")
        button.setVisible(button.isEnabled())

    def _choose_role(self, name: str, picked: Callable[..., None], *args: Any) -> None:
        """Handle the common editor entry or pass a name to its own menu."""
        if name == VARIABLES:
            self.open_variables()
        else:
            picked(name, *args)

    _variables_dialog: Variables | None = None

    def open_variables(self) -> None:
        """Bring the window's live Variables editor to the front."""
        if self._variables_dialog is None:
            self._variables_dialog = Variables(self)
            self._variables_dialog.finished.connect(self._variables_closed)
        self._show_variables()
        self._variables_dialog.show()
        self._variables_dialog.raise_()
        self._variables_dialog.activateWindow()

    def _variables_closed(self, _result: int) -> None:
        """Stop sending updates to a dismissed editor."""
        dialog, self._variables_dialog = self._variables_dialog, None
        if dialog is not None:
            dialog.deleteLater()

    def _show_variables(self) -> None:
        """Refresh the editor once the whole window has its new roles."""
        if self._variables_dialog is not None and not self._together:
            self._variables_dialog.present(self.variables_sections(), self._message)
