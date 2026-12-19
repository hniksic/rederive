"""The dialogs of plot windows, and how a key event is looked up: what both kinds of
window and their sliders build on."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pyqtgraph.Qt import QtCore, QtWidgets

from rederive.plot import forms
from rederive.plot.qt import theme

__all__ = ["Sheet", "pressed"]

#: The modifiers used in key bindings. Others, such as the keypad flag of a `0` typed on
#: the numeric pad, are masked off before looking up a key in the command table.
MODIFIERS = (
    QtCore.Qt.KeyboardModifier.ControlModifier
    | QtCore.Qt.KeyboardModifier.ShiftModifier
    | QtCore.Qt.KeyboardModifier.AltModifier
    | QtCore.Qt.KeyboardModifier.MetaModifier
)


def pressed(ev: Any) -> tuple[int, int]:
    """A key event as a command table key: (modifiers, key)."""
    return ((ev.modifiers() & MODIFIERS).value, int(ev.key()))


class Sheet(QtWidgets.QDialog):
    """A `plot.forms` form, rendered as a dialog.

    The form defines the fields, labels, groups and buttons; this builds the QDialog.
    Both windows' dialogs use it, so they look alike.

    The dialog only collects strings; the caller fills and validates the fields.
    """

    def __init__(self, window: Any, form: forms.Form) -> None:
        super().__init__(window)
        self._window = window
        self.form = form
        self.setWindowTitle(form.heading.format(number=window.number))
        self.fields: dict[str, QtWidgets.QLineEdit] = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addWidget(self._headed())
        for group in form.groups:
            layout.addWidget(self._grouped(group))
        layout.addWidget(self._buttons())

    def _headed(self) -> QtWidgets.QWidget:
        """The dialog's title and subtitle."""
        holder = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(1)
        title = QtWidgets.QLabel(self.form.title.format(number=self._window.number))
        title.setStyleSheet(f"color: {theme.FIELD_TEXT}; font-weight: 600;")
        subtitle = QtWidgets.QLabel(self.form.subtitle)
        subtitle.setStyleSheet(f"color: {theme.DIM};")
        column.addWidget(title)
        column.addWidget(subtitle)
        return holder

    def _grouped(self, group: forms.Group) -> QtWidgets.QWidget:
        """A group of fields, laid out as a grid.

        Row labels go at the start of each row, with column headings above. Fields
        with their own labels get them in front.
        """
        box = QtWidgets.QGroupBox(group.title)
        grid = QtWidgets.QGridLayout(box)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        headed = any(row.label for row in group.rows)
        for column, head in enumerate(group.heads):
            grid.addWidget(self._head(head), 0, column + (1 if headed else 0))
        for row, line in enumerate(group.rows, start=1 if group.heads else 0):
            if headed:
                grid.addWidget(self._label(line.label), row, 0)
            for column, name in enumerate(line.fields):
                one = self.form.field(name)
                at = column * (1 if group.heads else 2) + (1 if headed else 0)
                if one.label:
                    grid.addWidget(self._label(one.label), row, at)
                grid.addWidget(self._field(one), row, at + (1 if one.label else 0))
        return box

    def _buttons(self) -> QtWidgets.QWidget:
        """The form's buttons, with the primary one highlighted.

        A button box places buttons according to platform convention. A form without
        buttons gets the standard OK and Cancel.
        """
        if not self.form.buttons:
            standard = QtWidgets.QDialogButtonBox.StandardButton
            buttons = QtWidgets.QDialogButtonBox(standard.Ok | standard.Cancel)
            buttons.button(standard.Ok).setObjectName(theme.PRIMARY)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            return buttons
        roles = {
            forms.Role.APPLY: QtWidgets.QDialogButtonBox.ButtonRole.ApplyRole,
            forms.Role.RESET: QtWidgets.QDialogButtonBox.ButtonRole.ResetRole,
            forms.Role.CLOSE: QtWidgets.QDialogButtonBox.ButtonRole.RejectRole,
        }
        buttons = QtWidgets.QDialogButtonBox()
        for one in self.form.buttons:
            button = buttons.addButton(one.label, roles[one.role])
            if one.primary:
                button.setObjectName(theme.PRIMARY)
        buttons.clicked.connect(
            lambda button: self.answered(self._role(button.text()))
        )
        return buttons

    def _role(self, label: str) -> forms.Role:
        """The role of a button, found by its label."""
        return next(one.role for one in self.form.buttons if one.label == label)

    def answered(self, role: forms.Role) -> None:
        """Handle one of the form's buttons. Does nothing unless overridden."""

    def _field(self, one: forms.Field) -> QtWidgets.QLineEdit:
        edit = theme.field(one.width)
        self.fields[one.name] = edit
        return edit

    def _label(self, text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setStyleSheet(f"color: {theme.TEXT};")
        return label

    def _head(self, text: str) -> QtWidgets.QLabel:
        head = QtWidgets.QLabel(text)
        head.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        head.setStyleSheet(f"color: {theme.DIM};")
        return head

    def said(self, names: Sequence[str]) -> tuple[str, ...]:
        """The texts of the named fields, in order."""
        return tuple(self.fields[name].text() for name in names)

    def fill(self, texts: dict[str, str]) -> None:
        """Fill the named fields with texts."""
        for name, text in texts.items():
            self.fields[name].setText(text)
