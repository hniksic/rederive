"""The print process: the system's print dialog, a print preview before it if asked
for, and the pages drawn on the printer.

Qt can't run in the app process, which runs Textual's event loop on its main thread,
so each Transfer Print Printer or preView starts a process of its own. It shows Qt's
print dialog, which is the system's own on Windows and macOS, set to the pages' paper
and orientation. The system dialogs have no preview of their own, and none can be added
to them, so preView shows Qt's print preview instead, whose Print opens the dialog. If
the dialog is accepted, the pages are drawn on the printer it chose, as the PDF document
draws them: the same text in the same font, and the same lines. Then the process says
how it went and exits.

The pages were laid out for the paper the print options name. A page is scaled to fit
the paper chosen in the preview's page setup or in the dialog, and centered, if that is
a different one. The preview draws the pages as the printer will, so it shows that.

`start` is the app's side and imports no Qt; `serve` is the process.
"""

from __future__ import annotations

import multiprocessing
import signal
import threading
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

from rederive import spawning
from rederive.model import pdf

__all__ = ["serve", "start"]

#: Messages for the message line.
CANCELED = "Printing canceled"
SENT = "{count} sent to {printer}"
NOT_STARTED = "The print preview could not be started: {error}"
DIED = "The print process died"
FAILED = "Printing failed: {error}"


def start(
    pages: Sequence[pdf.Page], title: str, preview: bool, done: Callable[[str], None]
) -> None:
    """Start the print process for `pages`, with the preview first if `preview`, and
    call `done` with what it says, from a thread of its own."""
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    try:
        process = context.Process(
            target=serve, args=(sending, list(pages), title, preview), daemon=True
        )
        with spawning.real_stderr():
            process.start()
    except (OSError, ValueError) as error:
        receiving.close()
        sending.close()
        done(NOT_STARTED.format(error=error))
        return
    # Close our copy of the process's end, so that its death ends the wait.
    sending.close()
    threading.Thread(
        target=_waiting, args=(receiving, process, done), daemon=True
    ).start()


def _waiting(
    receiving: Connection, process: BaseProcess, done: Callable[[str], None]
) -> None:
    try:
        message = receiving.recv()
    except (EOFError, OSError):
        message = DIED
    receiving.close()
    process.join()
    done(message)


def serve(
    sending: Connection, pages: list[pdf.Page], title: str, preview: bool
) -> None:
    """Show the print dialog, after the preview if `preview`, print `pages` if the
    dialog is accepted, and send what happened.

    Ctrl-C at the terminal is for the app, not for this process, which shares its
    terminal.
    """
    spawning.off_screen()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        message = _print(pages, title, preview)
    except Exception as error:  # pragma: no cover - a toolkit or display that won't load
        message = FAILED.format(error=error)
    sending.send(message)
    sending.close()


def _print(pages: list[pdf.Page], title: str, preview: bool) -> str:
    from PySide6 import QtCore, QtGui, QtPrintSupport, QtWidgets

    # Held for as long as the dialog and the printer are in use.
    _application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    printer = QtPrintSupport.QPrinter(QtPrintSupport.QPrinter.PrinterMode.HighResolution)
    printer.setDocName(title)
    printer.setFullPage(True)
    first = pages[0]
    short, long = sorted((first.width, first.height))
    size = QtCore.QSizeF(short, long)
    printer.setPageSize(QtGui.QPageSize(size, QtGui.QPageSize.Unit.Point))
    turned = QtGui.QPageLayout.Orientation
    landscape = first.width > first.height
    printer.setPageOrientation(turned.Landscape if landscape else turned.Portrait)
    drawing = _Drawing(first.font)
    accepted = QtWidgets.QDialog.DialogCode.Accepted
    if preview:
        # The preview asks for the pages to be drawn to show them, and again, on the
        # printer, once its print dialog is accepted, after which it closes as accepted.
        drawn: list[int] = []
        shown = QtPrintSupport.QPrintPreviewDialog(printer)
        shown.setWindowTitle(f"Print Preview - {title}")
        shown.paintRequested.connect(
            lambda target: drawn.append(drawing.on(target, pages))
        )
        if shown.exec() != accepted:
            return CANCELED
        printed = drawn[-1]
    else:
        dialog = QtPrintSupport.QPrintDialog(printer)
        dialog.setMinMax(1, len(pages))
        if dialog.exec() != accepted:
            return CANCELED
        printed = drawing.on(printer, pages)
    count = f"{printed} page" + ("s" if printed != 1 else "")
    where = printer.outputFileName() or printer.printerName()
    return SENT.format(count=count, printer=where)


class _Drawing:
    """Pages drawn with a painter, as `pdf` writes them."""

    def __init__(self, font: pdf.Font) -> None:
        from PySide6 import QtGui

        self.font = font
        # At a pixel size of the font's units, an outline is in font units.
        self.raw = QtGui.QRawFont(
            font.data, font.units, QtGui.QFont.HintingPreference.PreferNoHinting
        )
        self.outlines: dict[int, Any] = {}

    def on(self, printer: Any, pages: list[pdf.Page]) -> int:
        """Draw the pages the print dialog chose on `printer`, as many times as the
        copies it asked for if the printer can't make them itself, and say how many
        pages that was, copies aside."""
        from PySide6 import QtGui

        ranges = printer.pageRanges()
        chosen = [
            page
            for number, page in enumerate(pages, 1)
            if ranges.isEmpty() or ranges.contains(number)
        ]
        copies = 1 if printer.supportsMultipleCopies() else printer.copyCount()
        paper = printer.pageLayout().fullRectPixels(printer.resolution())
        painter = QtGui.QPainter(printer)
        # Smooth edges for the preview on the screen; a printer draws the outlines.
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for index, page in enumerate(chosen * copies):
            if index:
                printer.newPage()
            self.page(painter, page, paper)
        painter.end()
        return len(chosen)

    def page(self, painter: Any, page: pdf.Page, paper: Any) -> None:
        """Draw `page` on `paper`, the paper's rectangle in the painter's pixels,
        scaled to fit it and centered."""
        scale = min(paper.width() / page.width, paper.height() / page.height)
        painter.save()
        painter.translate(
            paper.x() + (paper.width() - page.width * scale) / 2,
            paper.y() + (paper.height() - page.height * scale) / 2,
        )
        painter.scale(scale, scale)
        for drawn in page.drawn:
            if isinstance(drawn, pdf.Text):
                self._text(painter, drawn, page.height)
            else:
                self._stroke(painter, drawn, page.height)
        painter.restore()

    def _text(self, painter: Any, text: pdf.Text, height: float) -> None:
        """Glyph outlines, slanted for italics and outlined as well for bold, as PDF's
        synthetic faces are. PDF's y grows up the page and Qt's down it."""
        from PySide6 import QtGui

        scale = text.size / self.font.units
        slant = pdf.SLANT if text.ink.italic else 0.0
        shape = QtGui.QPainterPath()
        x = text.x
        for glyph in text.glyphs:
            place = QtGui.QTransform(scale, 0, -slant * scale, scale, x, height - text.y)
            shape.addPath(place.map(self._outline(glyph)))
            x += self.font.advances[glyph] * scale
        color = QtGui.QColor.fromRgbF(*text.ink.color)
        painter.fillPath(shape, color)
        if text.ink.bold:
            painter.strokePath(shape, QtGui.QPen(color, pdf.EMBOLDEN * text.size))

    def _stroke(self, painter: Any, stroke: pdf.Stroke, height: float) -> None:
        from PySide6 import QtCore, QtGui

        path = QtGui.QPainterPath()
        for command, points in stroke.path:
            placed = [QtCore.QPointF(x, height - y) for x, y in points]
            if command == "M":
                path.moveTo(*placed)
            elif command == "L":
                path.lineTo(*placed)
            else:
                path.cubicTo(*placed)
        pen = QtGui.QPen(
            QtGui.QColor.fromRgbF(*stroke.color),
            stroke.width,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.FlatCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        painter.strokePath(path, pen)

    def _outline(self, glyph: int) -> Any:
        if glyph not in self.outlines:
            self.outlines[glyph] = self.raw.pathForGlyph(glyph)
        return self.outlines[glyph]
