"""The dark styling of the plot windows' chrome.

The toolbar, fields, menus, status line and dialogs are styled dark to match the
near-black canvas, rather than following the desktop theme. `dress` applies the style
sheet and palette to the application, covering every window the host opens.

This covers only the chrome; the curve palette is in `plot.model`.

The module doesn't import Qt at import time, since the host imports it before knowing
whether Qt is available; functions import Qt when called.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "button",
    "dangerous",
    "dress",
    "divider",
    "field",
    "message",
    "monospace",
    "pictured",
    "row",
    "word",
]

#: The toolbar background and its bottom border.
CHROME = "#131318"
CHROME_EDGE = "#23232b"

#: Input fields: background, border and text.
FIELD = "#191920"
FIELD_EDGE = "#2b2b34"
FIELD_TEXT = "#d5d9e0"

#: Text colors: control text, its hover color, labels, and the dimmest, for disabled
#: items.
TEXT = "#b6bcc7"
TEXT_OVER = "#dde3ec"
MUTED = "#7d8595"
DIM = "#6d7482"

#: The single accent color, and the fill, border and text of controls that are on, so
#: "on" looks the same everywhere.
ACCENT = "#65b2f1"
ACCENT_FILL = "rgba(101, 178, 241, 0.14)"
ACCENT_EDGE = "rgba(101, 178, 241, 0.55)"
ACCENT_TEXT = "#cfe6fb"
ACCENT_FILL_OVER = "rgba(101, 178, 241, 0.22)"
ACCENT_EDGE_OVER = "rgba(101, 178, 241, 0.75)"
FIELD_EDGE_OVER = "#3b414e"
AXIS_ARROW = "#82aaca"
AXIS_HOVER = "#1c2a38"

#: The status line: background, top border, text, and the brighter pointer readout.
STATUS = "#101015"
STATUS_EDGE = "#1f1f27"
STATUS_TEXT = "#8d93a0"
READOUT = "#d7dbe3"

#: Hover colors of destructive controls, the only warm color in the window, shown only
#: under the pointer.
DANGER_EDGE = "#7c3f42"
DANGER_TEXT = "#e2a1a1"
DANGER_FILL = "rgba(224, 110, 110, 0.07)"

#: The legend card and its row hover color. The hover color is an RGBA tuple, since a
#: painter rather than the style sheet uses it.
CARD = "rgba(17, 17, 23, 0.88)"
CARD_EDGE = "rgba(255, 255, 255, 0.07)"
CARD_ROW_OVER = (255, 255, 255, 18)
CARD_RADIUS = 9

#: The legend card for image exports, which use a white background.
CARD_PAPER = "rgba(255, 255, 255, 0.90)"
CARD_PAPER_EDGE = "rgba(0, 0, 0, 0.12)"
CARD_PAPER_ROW_OVER = (0, 0, 0, 18)

#: Object names the style sheet selects on: destructive controls (`clear`), a toolbar
#: button that drops a menu (`menu`), names that drop one (`x ▾`), a dialog's primary
#: button (`Apply`), dividers between groups of toolbar controls, and the toolbar rows
#: themselves.
DANGER = "danger"
DROPPING = "dropping"
NAMING = "naming"
PRIMARY = "primary"
DIVIDER = "divider"
ROW = "row"

#: A toolbar row's margins (left, top, right, bottom) and the gap between its controls.
#: The bottom margin is one less than the top, for the border under it.
ROW_MARGINS = (6, 6, 6, 5)
ROW_SPACING = 3

#: Divider height, before the style sheet's margin trims both ends.
DIVIDER_LENGTH = 22

#: Toolbar button corner radius, which makes a pill shape at the button's height. (The
#: usual 999 trick doesn't work, since Qt draws the radius literally.)
PILL_RADIUS = 11

STYLESHEET = f"""
QMainWindow, QDialog {{ background: {CHROME}; }}
QWidget {{ color: {TEXT}; }}

QFrame#{ROW} {{
    background: {CHROME};
    border: 0px;
    border-bottom: 1px solid {CHROME_EDGE};
}}
QFrame#{ROW} QLabel {{ color: {MUTED}; background: transparent; padding: 0px 1px; }}
QFrame#{DIVIDER} {{ background: {CHROME_EDGE}; border: 0px; margin: 4px 7px; }}

QToolButton {{
    color: {TEXT};
    background: transparent;
    border: 1px solid {FIELD_EDGE};
    border-radius: {PILL_RADIUS}px;
    padding: 3px 13px;
}}
QToolButton:hover {{ color: {TEXT_OVER}; border-color: {FIELD_EDGE_OVER}; }}
QToolButton:checked {{
    color: {ACCENT_TEXT};
    background: {ACCENT_FILL};
    border-color: {ACCENT_EDGE};
}}
QToolButton:checked:hover {{
    background: {ACCENT_FILL_OVER};
    border-color: {ACCENT_EDGE_OVER};
}}
QToolButton:disabled {{ color: {DIM}; border-color: {CHROME_EDGE}; }}
QToolButton#{DROPPING}::menu-indicator {{ image: none; width: 0px; }}
QToolButton#{NAMING} {{
    color: {FIELD_TEXT};
    border-color: transparent;
    border-radius: 6px;
    padding: 2px 5px;
}}
QToolButton#{NAMING}::menu-indicator {{ image: none; width: 0px; }}
QToolButton#{NAMING}:hover {{ color: {TEXT_OVER}; border-color: {FIELD_EDGE_OVER}; }}
QToolButton#{NAMING}[axisMenu="true"]:enabled:hover,
QToolButton#{NAMING}[axisMenu="true"]:enabled:focus {{
    background: {AXIS_HOVER};
    border-color: transparent;
}}
QToolButton#{NAMING}:disabled {{
    color: {MUTED};
    border-color: transparent;
    padding: 2px 1px;
}}
QToolButton#{DANGER}:hover {{
    color: {DANGER_TEXT};
    background: {DANGER_FILL};
    border-color: {DANGER_EDGE};
}}

QLineEdit {{
    color: {FIELD_TEXT};
    background: {FIELD};
    border: 1px solid {FIELD_EDGE};
    border-radius: 6px;
    padding: 2px 6px;
    selection-background-color: {ACCENT};
    selection-color: {CHROME};
}}
QLineEdit:hover {{ border-color: {FIELD_EDGE_OVER}; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}

QMenu {{
    background: {CHROME};
    border: 1px solid {CHROME_EDGE};
    color: {FIELD_TEXT};
    padding: 4px;
}}
QMenu::item {{ padding: 4px 22px 4px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: rgba(255, 255, 255, 0.07); color: {TEXT_OVER}; }}
QMenu::item:disabled {{ color: {DIM}; }}
QMenu::separator {{ height: 1px; background: {CHROME_EDGE}; margin: 4px 8px; }}
QMenu QWidget {{ background: {CHROME}; color: {TEXT}; }}

QGroupBox {{
    border: 1px solid {CHROME_EDGE};
    border-radius: 7px;
    margin-top: 9px;
    padding: 10px 10px 8px 10px;
    color: {MUTED};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0px 4px;
    color: {MUTED};
}}

QPushButton {{
    color: {FIELD_TEXT};
    background: {FIELD};
    border: 1px solid {FIELD_EDGE};
    border-radius: 6px;
    padding: 5px 16px;
}}
QPushButton:hover {{ color: {TEXT_OVER}; border-color: {FIELD_EDGE_OVER}; }}
QPushButton#{PRIMARY} {{
    color: {CHROME};
    background: {ACCENT};
    border-color: {ACCENT};
}}
QPushButton#{PRIMARY}:hover {{ background: {ACCENT_TEXT}; border-color: {ACCENT_TEXT}; }}

QSlider::groove:horizontal {{ height: 4px; background: {FIELD_EDGE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_EDGE}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 12px;
    margin: -4px 0px;
    background: {ACCENT};
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_TEXT}; }}

QCheckBox, QRadioButton {{ color: {TEXT}; background: transparent; }}
QSpinBox, QDoubleSpinBox, QComboBox {{
    color: {FIELD_TEXT};
    background: {FIELD};
    border: 1px solid {FIELD_EDGE};
    border-radius: 4px;
    padding: 1px 4px;
}}

QToolTip {{
    color: {FIELD_TEXT};
    background: {FIELD};
    border: 1px solid {FIELD_EDGE};
    padding: 3px 6px;
}}
"""


def dress(application: Any) -> None:
    """Apply the dark styling to the application, before any window opens.

    The style sheet does most of the work; the palette covers elements it doesn't name,
    such as scroll bars, spin box arrows and menu ticks. Fusion is selected because it
    respects the palette everywhere, unlike native themes.
    """
    from pyqtgraph.Qt import QtGui

    try:
        application.setStyle("Fusion")
    except Exception:  # pragma: no cover - a Qt built without it
        pass
    role = QtGui.QPalette.ColorRole
    group = QtGui.QPalette.ColorGroup
    palette = QtGui.QPalette()
    for name, color in (
        ("Window", CHROME),
        ("WindowText", TEXT),
        ("Base", FIELD),
        ("AlternateBase", CHROME),
        ("Text", FIELD_TEXT),
        ("Button", FIELD),
        ("ButtonText", TEXT),
        ("ToolTipBase", FIELD),
        ("ToolTipText", FIELD_TEXT),
        ("Highlight", ACCENT),
        ("HighlightedText", CHROME),
        ("Link", ACCENT),
        ("PlaceholderText", MUTED),
    ):
        palette.setColor(getattr(role, name), QtGui.QColor(color))
    for name in ("WindowText", "Text", "ButtonText"):
        palette.setColor(group.Disabled, getattr(role, name), QtGui.QColor(DIM))
    application.setPalette(palette)
    application.setStyleSheet(STYLESHEET)


def row() -> Any:
    """A toolbar row, which its controls are added to through its layout.

    It is a frame with a layout rather than a `QToolBar`. A toolbar moves what doesn't
    fit behind an overflow button, which suits buttons that are also on a menu but
    would hide fields that are nowhere else. A layout gives the row a minimum width
    that holds all of its controls, and the window can't be made narrower than that.
    Its controls are left-aligned, so a row that ends with them needs a stretch.
    """
    from pyqtgraph.Qt import QtWidgets

    frame = QtWidgets.QFrame()
    frame.setObjectName(ROW)
    layout = QtWidgets.QHBoxLayout(frame)
    layout.setContentsMargins(*ROW_MARGINS)
    layout.setSpacing(ROW_SPACING)
    return frame


def button(action: Any) -> Any:
    """A toolbar button for `action`, made as a `QToolBar` makes one.

    It takes its text, tooltip, checked and enabled state from the action, and
    clicking it triggers the action. It takes no focus, which the window's keys need.
    """
    from pyqtgraph.Qt import QtCore, QtWidgets

    made = QtWidgets.QToolButton()
    made.setDefaultAction(action)
    made.setAutoRaise(True)
    made.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    return made


def divider(vertical: bool = True) -> Any:
    """A thin divider between groups of toolbar controls.

    It is given an explicit size, since an empty frame would otherwise have none.
    """
    from pyqtgraph.Qt import QtWidgets

    line = QtWidgets.QFrame()
    line.setObjectName(DIVIDER)
    if vertical:
        line.setFixedSize(1, DIVIDER_LENGTH)
    else:
        line.setFixedHeight(1)
    return line


def word(text: str) -> Any:
    """A label for a toolbar row of fields, as wide as its text and padding.

    Qt indents a label it counts as framed by half an `x` on each side, and a label the
    style sheet pads counts as framed, which a row of fields has no room for.
    """
    from pyqtgraph.Qt import QtWidgets

    label = QtWidgets.QLabel(text)
    label.setIndent(0)
    return label


#: The field class, created on the first call to `field`, since defining it at module
#: scope would import Qt.
_FITTED: Any = None


def field(width: int) -> Any:
    """A right-aligned numeric input field, `width` pixels wide.

    Qt scrolls text too long for the field to its end, so `-3.14159` might show as
    `.14159`, which reads as a different number. Instead, the text is elided at the end,
    and the full text returns when the field gets focus, so the value itself is always
    what is edited.

    Among fields that take focus only when clicked, as those of a plot window do, Tab and
    Shift-Tab move to the next and the previous one, around the ends. Leaving a field
    that way finishes its edit, as Enter does.
    """
    from pyqtgraph.Qt import QtCore, QtWidgets

    global _FITTED
    if _FITTED is None:

        class Fitted(QtWidgets.QLineEdit):
            """A line edit that elides text it can't show, but keeps the full text."""

            def __init__(self) -> None:
                super().__init__()
                #: The full text, and whether the shown text is elided.
                self._full = ""
                self._short = False
                #: The text as the window set it, as it was when the field got focus, or
                #: as Enter handed it over. Any other text is being typed.
                self._settled = ""

            def setText(self, text: str) -> None:
                self._full = self._settled = text
                self._short = False
                super().setText(text)
                self._fit()

            def present(self, text: str) -> None:
                """Show the window's current value, unless another is being typed.

                A field that has focus but wasn't typed into shows it too, or leaving
                the field would look like an edit back to the old value.
                """
                if not self.hasFocus():
                    self.setText(text)
                elif self.text() == self._settled and text != self._settled:
                    selected = self.hasSelectedText()
                    self.setText(text)
                    if selected:
                        self.selectAll()

            def text(self) -> str:
                return self._full if self._short else super().text()

            def focusInEvent(self, event: Any) -> None:
                self._whole()
                self._settled = super().text()
                super().focusInEvent(event)

            def focusNextPrevChild(self, onward: bool) -> bool:
                # Qt skips fields that take focus only when clicked, which keeps it from
                # focusing one when the window opens, so find the next one here.
                clicked = QtCore.Qt.FocusPolicy.ClickFocus
                if self.focusPolicy() != clicked:
                    return bool(super().focusNextPrevChild(onward))
                window = self.window()
                # The children are in the order they were laid out, which is the order
                # they are read in. Those of an open dialog are in another window.
                fields = [
                    one
                    for one in window.findChildren(Fitted)
                    if one.window() is window
                    and one.focusPolicy() == clicked
                    and one.isVisible()
                    and one.isEnabled()
                ]
                if self not in fields:
                    return False
                step = 1 if onward else -1
                following = fields[(fields.index(self) + step) % len(fields)]
                following.setFocus(
                    QtCore.Qt.FocusReason.TabFocusReason
                    if onward
                    else QtCore.Qt.FocusReason.BacktabFocusReason
                )
                above = following.parentWidget()
                while above is not None:
                    if isinstance(above, QtWidgets.QScrollArea):
                        above.ensureWidgetVisible(following, 0, 0)
                    above = above.parentWidget()
                return True

            def keyPressEvent(self, event: Any) -> None:
                # Never type into elided text. Focus normally restores the full
                # text, but a key can arrive without focus.
                self._whole()
                if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                    self._settled = super().text()
                super().keyPressEvent(event)

            def focusOutEvent(self, event: Any) -> None:
                # Store the typed text before passing the event on, since
                # `editingFinished` is emitted from inside it and its handler must
                # read the full text, not the elision.
                self._full = super().text()
                self._short = False
                # Leaving a field that wasn't typed into is no edit: its text is rounded,
                # so taking it for one would change the value.
                untouched = self._full == self._settled
                held = self.blockSignals(self.signalsBlocked() or untouched)
                super().focusOutEvent(event)
                self.blockSignals(held)
                self._fit()

            def resizeEvent(self, event: Any) -> None:
                super().resizeEvent(event)
                self._fit()

            def _whole(self) -> None:
                """Restore the full text, before typing."""
                if self._short:
                    self._short = False
                    super().setText(self._full)

            def _fit(self) -> None:
                """Elide the text to fit, unless the field has focus."""
                if self.hasFocus():
                    return
                shown = self.fontMetrics().elidedText(
                    self._full, QtCore.Qt.TextElideMode.ElideRight, self._room()
                )
                self._short = shown != self._full
                super().setText(shown)

            def _room(self) -> int:
                """The width available for text, after the style sheet's padding."""
                option = QtWidgets.QStyleOptionFrame()
                self.initStyleOption(option)
                return (
                    self.style()
                    .subElementRect(
                        QtWidgets.QStyle.SubElement.SE_LineEditContents, option, self
                    )
                    .width()
                )

        _FITTED = Fitted

    edit = _FITTED()
    edit.setFixedWidth(width)
    edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
    return edit


#: The class of a toolbar button that shows a drawing, created on the first call to
#: `pictured`, since defining it at module scope would import Qt.
_PICTURED: Any = None


def pictured(icon: str) -> Any:
    """A toolbar button that shows the drawing named `icon` instead of words.

    The only drawing is `lines`, three horizontal lines, the usual sign of a menu. It is
    painted rather than taken from a font, which might lack the character or draw it at
    another size and weight, and painted on whole device pixels, so that it stays sharp
    at any scale. Its color is the one the style sheet gives the words of the other
    buttons in the same state: brighter under the pointer, dim while disabled.

    The button is as tall as a button of words in the same font, and as wide as it is
    tall.
    """
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    global _PICTURED
    if _PICTURED is None:

        class Pictured(QtWidgets.QToolButton):
            """A tool button that paints a drawing over its frame."""

            def __init__(self, icon: str) -> None:
                super().__init__()
                self._drawn = _DRAWINGS[icon]

            def sizeHint(self) -> Any:
                option = QtWidgets.QStyleOptionToolButton()
                self.initStyleOption(option)
                # A button of words fits a line of text, which is this tall.
                side = self.fontMetrics().height()
                size = self.style().sizeFromContents(
                    QtWidgets.QStyle.ContentsType.CT_ToolButton,
                    option,
                    QtCore.QSize(side, side),
                    self,
                )
                return QtCore.QSize(size.height(), size.height())

            def minimumSizeHint(self) -> Any:
                return self.sizeHint()

            def paintEvent(self, event: Any) -> None:
                super().paintEvent(event)
                option = QtWidgets.QStyleOptionToolButton()
                self.initStyleOption(option)
                state = QtWidgets.QStyle.StateFlag
                if not option.state & state.State_Enabled:
                    color = DIM
                elif option.state & state.State_On:
                    color = ACCENT_TEXT
                elif option.state & state.State_MouseOver:
                    color = TEXT_OVER
                else:
                    color = TEXT
                painter = QtGui.QPainter(self)
                self._drawn(
                    painter,
                    self.rect(),
                    self.devicePixelRatioF(),
                    QtGui.QColor(color),
                    QtGui.QFontMetricsF(self.font()),
                )
                painter.end()

        _PICTURED = Pictured

    return _PICTURED(icon)


def _lines(painter: Any, rect: Any, ratio: float, color: Any, metrics: Any) -> None:
    """Draw three horizontal lines in the middle of `rect`, on whole device pixels.

    They are as heavy as the font's underline, which is about as heavy as its strokes,
    and stand as tall as its capitals, a little wider than tall. `ratio` is the device
    pixel ratio.
    """
    from pyqtgraph.Qt import QtCore

    stroke = max(1, round(metrics.lineWidth() * ratio))
    span = round(metrics.capHeight() * ratio)
    gap = max(stroke, (span - 3 * stroke) // 2)
    tall = 3 * stroke + 2 * gap
    across = round(rect.width() * ratio)
    down = round(rect.height() * ratio)
    wide = round(metrics.capHeight() * 1.4 * ratio)
    # The same number of pixels on the left and the right.
    wide += (across - wide) % 2
    left = (across - wide) // 2
    top = (down - tall) // 2
    for line in range(3):
        y = top + line * (stroke + gap)
        painter.fillRect(
            QtCore.QRectF(left / ratio, y / ratio, wide / ratio, stroke / ratio), color
        )


#: The drawings a toolbar button can show, by the name `plot.controls` gives them.
_DRAWINGS = {"lines": _lines}


def dangerous(button: Any) -> None:
    """Mark a toolbar button as destructive, for its warning hover style."""
    button.setObjectName(DANGER)


#: The status message class, created on the first call to `message`, since defining it
#: at module scope would import Qt.
_ELIDED: Any = None


def message() -> Any:
    """A label for the status line, which elides a message too long for it.

    A plain label is at least as wide as its text, so a long message would widen the
    window and keep it from being made narrower. This one can shrink to nothing, and
    shows as much of its text as fits, with an ellipsis where it is cut. Its text is
    the whole message.
    """
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    global _ELIDED
    if _ELIDED is None:

        class Elided(QtWidgets.QLabel):
            """A one-line label that elides its text at the end."""

            def minimumSizeHint(self) -> Any:
                return QtCore.QSize(0, super().minimumSizeHint().height())

            def paintEvent(self, event: Any) -> None:
                room = self.contentsRect()
                shown = self.fontMetrics().elidedText(
                    self.text(), QtCore.Qt.TextElideMode.ElideRight, room.width()
                )
                painter = QtGui.QPainter(self)
                self.style().drawItemText(
                    painter,
                    room,
                    int(self.alignment().value),
                    self.palette(),
                    self.isEnabled(),
                    shown,
                    self.foregroundRole(),
                )
                painter.end()

        _ELIDED = Elided

    return _ELIDED("")


def monospace(size: int = 9) -> Any:
    """A fixed-pitch font for numbers that change as the pointer moves.

    Uses tabular figures where supported, so digits stay in their columns.
    """
    from pyqtgraph.Qt import QtGui

    font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
    font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    font.setPointSize(size)
    try:  # aligned digits even if the fallback font is proportional
        font.setFeature("tnum", 1)
    except Exception:  # pragma: no cover - an older toolkit
        pass
    return font
