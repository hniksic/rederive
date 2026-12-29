"""Transfer Print: the worksheet as a PDF document, and on a printer.

The document is read back here by a small reader of the PDF this program writes, not of
PDF in general: it finds the objects, inflates the streams, and turns the glyphs drawn
back into characters through the font's `ToUnicode` map, so that a page can be compared
as rows of text.
"""

from __future__ import annotations

import re
import struct
import threading
import zlib

import pytest
from screen import band, message, prompt

from rederive.display import DisplayOptions
from rederive.model import pdf, printout
from rederive.platform import printer
from rederive.model.prose import Paragraph, Prose, Run, Style
from rederive.model.session import Session
from rederive.syntax import ParseState, parse_expression
from rederive.ui.app import ENTER_FILE, REPLACE_PROMPT, RederiveApp

DEFAULTS = DisplayOptions()


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# -- reading the document back -----------------------------------------------------


def objects(data: bytes) -> dict[int, bytes]:
    found = {}
    for match in re.finditer(rb"(\d+) 0 obj\n(.*?)\nendobj\n", data, re.DOTALL):
        found[int(match.group(1))] = match.group(2)
    return found


def inflated(body: bytes) -> bytes:
    start = body.index(b"stream\n") + len(b"stream\n")
    end = body.rindex(b"\nendstream")
    return zlib.decompress(body[start:end])


def characters(data: bytes) -> dict[int, str]:
    """The font's map from glyphs back to the characters they draw."""
    found = objects(data)
    for body in found.values():
        if b"/Type0" in body:
            number = int(re.search(rb"/ToUnicode (\d+) 0 R", body).group(1))
            text = inflated(found[number]).decode()
            return {
                int(glyph, 16): bytes.fromhex(code).decode("utf-16-be")
                for glyph, code in re.findall(r"<([0-9A-F]{4})> <([0-9A-F]+)>", text)
            }
    raise AssertionError("no font")


_SHOWN = re.compile(
    r"/F1 ([\d.]+) Tf 1 0 ([\d.]+) 1 ([-\d.]+) ([-\d.]+) Tm <([0-9A-F]*)> Tj"
)


def contents(data: bytes) -> list[str]:
    """Each page's content stream, in page order."""
    found = objects(data)
    tree = next(body for body in found.values() if b"/Type /Pages" in body)
    kids = [int(each) for each in re.findall(rb"(\d+) 0 R", tree)]
    streams = []
    for kid in kids:
        number = int(re.search(rb"/Contents (\d+) 0 R", found[kid]).group(1))
        streams.append(inflated(found[number]).decode())
    return streams


def runs(data: bytes) -> list[list[tuple[float, float, float, str]]]:
    """Each page's runs of text: where each starts, its size, and its characters."""
    glyphs = characters(data)
    pages = []
    for stream in contents(data):
        found = []
        for size, _, x, y, shown in _SHOWN.findall(stream):
            text = "".join(
                glyphs.get(int(shown[at : at + 4], 16), "?")
                for at in range(0, len(shown), 4)
            )
            found.append((float(x), float(y), float(size), text))
        pages.append(found)
    return pages


#: A column's width in points at one point of type: DejaVu Sans Mono's advance.
ADVANCE = 1233 / 2048


def rows(data: bytes, page: int = 0) -> list[str]:
    """A page's text as rows of columns, top down, the page number left out."""
    placed: dict[float, dict[int, str]] = {}
    for x, y, size, text in runs(data)[page]:
        if y < printout.MARGIN:
            continue
        row = placed.setdefault(round(y, 1), {})
        column = round((x - printout.MARGIN) / (ADVANCE * size))
        for offset, character in enumerate(text):
            row[column + offset] = character
    lines = []
    for y in sorted(placed, reverse=True):
        row = placed[y]
        lines.append("".join(row.get(at, " ") for at in range(max(row) + 1)))
    return lines


def entry(number: int, text: str, annotation: str | None = None):
    return (number, annotation, parse_expression(text, ParseState()).node, DEFAULTS, False)


def printed(*entries, page: printout.Page = printout.Page()) -> bytes:
    return printout.write(entries, page)


# -- the file ----------------------------------------------------------------------


def test_a_printout_is_a_pdf_whose_cross_references_point_at_its_objects():
    data = printed(entry(1, "x^2 + 1"))
    assert data.startswith(b"%PDF-1.4\n")
    assert data.endswith(b"%%EOF\n")
    start = int(re.search(rb"startxref\n(\d+)", data).group(1))
    table = data[start:].split(b"trailer")[0].split(b"\n")[3:-1]
    for number, line in enumerate(table, 1):
        offset = int(line.split()[0])
        assert data[offset:].startswith(f"{number} 0 obj".encode())


def test_the_same_worksheet_prints_to_the_same_bytes():
    """No dates and no random identifiers."""
    assert printed(entry(1, "SIN(x)/2")) == printed(entry(1, "SIN(x)/2"))


def outlines(font: bytes) -> list[bytes]:
    """The outline of each glyph of a TrueType font with long offsets."""
    tables = {}
    for index in range(struct.unpack_from(">H", font, 4)[0]):
        tag, _, offset, length = struct.unpack_from(">4sIII", font, 12 + 16 * index)
        tables[tag] = font[offset : offset + length]
    loca = struct.unpack(f">{len(tables[b'loca']) // 4}I", tables[b"loca"])
    return [tables[b"glyf"][start:end] for start, end in zip(loca, loca[1:])]


def test_only_the_glyphs_drawn_are_embedded():
    """The rest are emptied, but keep their numbers, so text needs no mapping."""
    data = printed(entry(1, "a + b"))
    found = objects(data)
    program = next(body for body in found.values() if b"/Length1" in body)
    whole = inflated(program)
    kept = outlines(whole)
    font = printout._font()
    for character in "a+b#1:":
        assert kept[font.glyph(character)]
    assert not kept[font.glyph("z")]
    padded = whole + b"\0" * (-len(whole) % 4)
    total = sum(struct.unpack(f">{len(padded) // 4}I", padded)) & 0xFFFFFFFF
    assert total == 0xB1B0AFBA


def test_the_page_is_the_paper_the_options_ask_for():
    def box(page):
        data = printed(entry(1, "x"), page=page)
        return re.search(rb"/MediaBox \[([^\]]*)\]", data).group(1).decode()

    assert box(printout.Page()) == "0 0 595.276 841.89"
    assert box(printout.Page("Letter")) == "0 0 612 792"
    assert box(printout.Page("A4", landscape=True)) == "0 0 841.89 595.276"


# -- what is on the page -------------------------------------------------------------


def test_an_entry_is_its_label_and_its_rows_as_the_screen_draws_them():
    """The label goes on the row the screen puts it on, and the expression five columns
    in."""
    assert rows(printed(entry(1, "a + b"), entry(2, "x^2"))) == [
        "#1:  a + b",
        "      2",
        "#2:  x",
    ]


def test_an_expression_too_wide_for_the_page_is_broken_into_lines():
    text = " + ".join(f"x{n}" for n in range(60)).replace("x", "a·b·c·")
    lines = rows(printed(entry(1, text)))
    assert len(lines) > 1
    assert lines[0].startswith("#1:  a·b·c·0 + ")
    assert all(line.startswith(" " * 7) for line in lines[1:])
    assert all(line.rstrip().endswith("+") for line in lines[:-1])
    assert all(len(line) <= 80 for line in lines)


def test_an_integral_too_wide_for_the_page_is_written_as_a_call_at_full_size():
    integrand = " + ".join("abcdefghk") * 4
    data = printed(entry(1, f"x = y + z + INT({integrand}, x)"))
    found = runs(data)[0]
    assert {size for _, y, size, _ in found if y > printout.MARGIN} == {printout.SIZE}
    assert any(text.startswith("∫(") for _, _, _, text in found)
    right = printout.PAPERS["A4"][0] - printout.MARGIN
    for x, _, size, text in found:
        assert x + len(text) * ADVANCE * size <= right + 0.01


def test_a_number_too_long_for_the_page_goes_on_after_a_tilde_at_full_size():
    digits = "1234567890" * 20
    data = printed(entry(1, f"y + {digits}"))
    lines = rows(data)
    assert [len(line) for line in lines] == [80, 80, 7 + 58]
    assert all(line.endswith("~") for line in lines[:-1])
    assert "".join(line[7:].rstrip("~") for line in lines)[2:] == digits
    assert {size for _, y, size, _ in runs(data)[0] if y > printout.MARGIN} == {
        printout.SIZE
    }


def test_an_entry_taller_than_a_page_goes_on_to_the_next_at_full_size():
    """Each page holds as many rows as fit, and ends at the blank row between two rows
    of the matrix rather than inside a fraction. The label is on the middle row, on
    the page that row is on."""
    matrix = ", ".join(f"[{n}, a/(2·b)]" for n in range(1, 25))
    data = printed(entry(1, "x + 1"), entry(2, f"[{matrix}]"))
    pages = runs(data)
    assert len(pages) == 2
    assert {size for page in pages for _, y, size, _ in page if y > printout.MARGIN} == {
        printout.SIZE
    }
    first, second = rows(data, 0), rows(data, 1)
    # Rows 1 to 15 of the matrix on the first page, each three rows of a fraction,
    # and 16 to 24 on the second.
    assert first[-3:] == ["             a", "       15", "            2·b"]
    assert second[:3] == ["             a", "       16", "            2·b"]
    assert second[-3:] == ["             a", "       24", "            2·b"]
    assert "#2:" in first


def test_a_fraction_too_wide_for_the_page_is_drawn_linearly_at_full_size():
    numerator = " + ".join("abcdefghk") * 4
    data = printed(entry(1, f"({numerator})/2"))
    sizes = {size for _, _, size, _ in runs(data)[0]}
    assert sizes == {printout.SIZE, 0.8 * printout.SIZE}
    assert rows(data)[-1].endswith(")/2")


def test_an_annotation_goes_at_the_right_edge_of_the_label_row():
    lines = rows(printed(entry(1, "x + 1", "User")))
    assert lines == ["#1:  x + 1" + " " * 66 + "User"]


def test_an_annotation_with_no_room_beside_the_expression_goes_above_it():
    wide = " + ".join("abcdefghk") * 2
    lines = rows(printed(entry(1, wide, "Simp(#1)")))
    assert lines[0].strip() == "Simp(#1)"
    assert lines[1].startswith("#1:  a + b")


def test_a_full_page_goes_on_to_the_next_numbered():
    data = printed(*(entry(number, "x/y") for number in range(1, 40)))
    pages = runs(data)
    assert len(pages) > 1
    for number, page in enumerate(pages, 1):
        foot = [text for _, y, _, text in page if y < printout.MARGIN]
        assert foot == [str(number)]
    # An entry is never split between pages: the first ends with a whole quotient, and
    # the next starts with the one after it. The bar is a line, not text.
    last = rows(data, 0)[-3:]
    first = rows(data, 1)[:3]
    assert [last[0], last[2]] == [first[0], first[2]] == ["      x", "      y"]
    assert int(first[1].strip("#:")) == int(last[1].strip("#:")) + 1


def test_bars_and_the_pieces_of_delimiters_are_drawn_as_lines():
    """They join that way, where glyphs might show a seam; so the text has none of
    them."""
    data = printed(entry(1, "(a/b)^2"))
    text = "".join(text for _, _, _, text in runs(data)[0])
    assert not set(text) & set("─⎛⎜⎝⎞⎟⎠")
    assert " S Q" in contents(data)[0]


def test_a_character_the_font_lacks_is_drawn_if_it_has_a_shape():
    data = printed(entry(1, "p XOR q"))
    assert rows(data) == ["#1:  p   q"]
    assert " S Q" in contents(data)[0]


def test_a_constant_is_drawn_in_italics_as_on_the_screen():
    data = printed(entry(1, "ê^x"))
    assert "1 0 0.2 1" in contents(data)[0]
    assert rows(data)[-1] == "#1:  e"


def test_prose_is_wrapped_to_the_page_in_its_styles():
    words = Prose(
        (
            Paragraph(
                (
                    Run("Some ", Style()),
                    Run("bold", Style(bold=True)),
                    Run(" and ", Style()),
                    Run("slanted", Style(italic=True)),
                    Run(" text " * 20, Style()),
                )
            ),
        )
    )
    data = printed(words)
    lines = rows(data)
    assert lines[0].startswith("Some bold and slanted text")
    assert len(lines) > 1
    assert all(len(line) <= 80 for line in lines)
    assert "2 Tr" in contents(data)[0]
    assert "1 0 0.2 1" in contents(data)[0]


def test_a_larger_type_size_holds_fewer_columns():
    text = " + ".join("abcdefghk") * 2
    small = rows(printed(entry(1, text)))
    large = rows(printed(entry(1, text), page=printout.Page(size=16)))
    assert len(large) > len(small)


# -- the command ---------------------------------------------------------------------


def test_print_writes_every_entry_or_those_highlighted(tmp_path):
    """Highlighted entries need not be next to each other, as Ctrl-click picks them."""
    session = Session()
    for text in ("a", "b", "c", "d"):
        session.author(text)
    path = tmp_path / "work.pdf"
    assert session.print_document(path) == 4
    assert rows(path.read_bytes()) == ["#1:  a", "#2:  b", "#3:  c", "#4:  d"]
    session.select_entry(1)
    session.toggle(3)
    assert session.print_document(path, session.selection) == 2
    assert rows(path.read_bytes()) == ["#2:  b", "#4:  d"]
    assert session.file is None


async def test_print_leaves_the_annotations_out_if_the_options_say_so(tmp_path):
    """A line the user wrote has none to print, as in a save."""
    session = Session()
    session.author("2+2")
    await session.simplify("#1")
    path = tmp_path / "work.pdf"
    session.print_document(path)
    answer = "#2:".ljust(42) + "4"
    assert rows(path.read_bytes()) == ["#1:  2 + 2", answer.ljust(72) + "Simp(#1)"]
    session.settings.apply({"PrintAnnotation": "Omit"})
    session.print_document(path)
    assert rows(path.read_bytes()) == ["#1:  2 + 2", answer]


def test_print_draws_the_page_the_options_describe(tmp_path):
    session = Session()
    session.author("x")
    session.settings.apply({"PrintOrientation": "Landscape", "PrintPaper": "Letter"})
    path = tmp_path / "work.pdf"
    session.print_document(path)
    assert b"/MediaBox [0 0 792 612]" in path.read_bytes()


async def test_transfer_print_offers_the_printer_the_file_and_the_options():
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "p")
        assert band(app) == [" TRANSFER PRINT: preView Printer File Options"]
        await pilot.press("o")
        assert band(app)[0].startswith(" TRANSFER PRINT OPTIONS: Range: All")


async def test_printing_writes_the_document_beside_the_worksheet(tmp_path):
    """The name offered is the worksheet's with the document's extension, so accepting
    it can't write over the worksheet."""
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "s", "d", *"work", "enter")
        await pilot.press("t", "p", "f")
        assert prompt(app) == ("TRANSFER PRINT FILE file:", "work.pdf")
        await pilot.press("enter")
        assert (tmp_path / "work.pdf").read_bytes().startswith(b"%PDF")
        assert (tmp_path / "work.mth").read_text().startswith("x^2")
        assert band(app)[0].startswith(" COMMAND:")


def test_a_document_printed_is_the_sessions_own(tmp_path):
    session = Session()
    session.author("x")
    session.print_document(tmp_path / "work.pdf")
    assert session.owns(tmp_path / "work.pdf")


async def test_printing_over_a_document_already_there_asks_first(tmp_path):
    """The name offered is derived from the worksheet's, and was never written by this
    session, so a document of that name is someone else's until it is."""
    (tmp_path / "work.pdf").write_bytes(b"old")
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "s", "d", *"work", "enter")
        await pilot.press("t", "p", "f", "enter")
        assert message(app) == REPLACE_PROMPT
        assert prompt(app) == ("TRANSFER PRINT FILE file:", "work.pdf")
        await pilot.press("n")
        assert (tmp_path / "work.pdf").read_bytes() == b"old"
        assert message(app) == ENTER_FILE
        await pilot.press("enter", "y")
        assert (tmp_path / "work.pdf").read_bytes().startswith(b"%PDF")
        assert band(app)[0].startswith(" COMMAND:")


async def test_printing_again_to_the_same_document_asks_nothing(tmp_path):
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "p", "f", *"work", "enter")
        await pilot.press("a", *"y", "enter")
        await pilot.press("t", "p", "f", *"work", "enter")
        assert band(app)[0].startswith(" COMMAND:")
        assert rows((tmp_path / "work.pdf").read_bytes()) == ["#1:  x", "#2:  y"]


async def test_printing_the_selection_prints_what_is_highlighted(tmp_path):
    """Shift with an arrow highlights the entries to print, and setting the range on
    the way to printing keeps them highlighted. The command asks only for the file."""
    app = RederiveApp()
    async with app.run_test() as pilot:
        for text in ("a", "b", "c"):
            await pilot.press("a", text, "enter")
        await pilot.press("shift+up")
        await pilot.press("t", "p", "o", "space", "enter")
        assert app.settings["PrintRange"] == "Selected"
        assert band(app) == [" TRANSFER PRINT: preView Printer File Options"]
        await pilot.press("f")
        assert prompt(app) == ("TRANSFER PRINT FILE file:", "")
        await pilot.press(*"work", "enter")
        assert rows((tmp_path / "work.pdf").read_bytes()) == ["#2:  b", "#3:  c"]


# -- the printer ---------------------------------------------------------------------


async def test_printer_hands_the_pages_to_the_dialog_and_says_how_it_went(monkeypatch):
    """The command is over once the dialog is asked for, and what the dialog says comes
    later, from a thread of its own. The range is the print options', as for a file."""
    asked = []
    closed = threading.Event()

    def start(pages, title, preview, done):
        asked.append((pages, title, preview))
        threading.Thread(target=lambda: closed.wait(5) and done("1 page sent")).start()

    monkeypatch.setattr(printer, "start", start)
    app = RederiveApp()
    async with app.run_test() as pilot:
        for text in ("a", "b", "c"):
            await pilot.press("a", text, "enter")
        await pilot.press("shift+up")
        await pilot.press("t", "p", "o", "space", "enter", "p")
        assert band(app)[0].startswith(" COMMAND:")
        assert message(app) == "Printing"
        closed.set()
        for _ in range(100):
            if message(app) != "Printing":
                break
            await pilot.pause(0.01)
        assert message(app) == "1 page sent"
    [(pages, title, preview)] = asked
    assert rows(printout.document(pages)) == ["#2:  b", "#3:  c"]
    assert title == "Rederive"
    assert not preview


async def test_preview_asks_for_the_preview_before_the_dialog(monkeypatch):
    asked = []
    monkeypatch.setattr(printer, "start", lambda *arguments: asked.append(arguments))
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", "x", "enter")
        await pilot.press("t", "p", "v")
        assert band(app)[0].startswith(" COMMAND:")
    [(pages, title, preview, _done)] = asked
    assert rows(printout.document(pages)) == ["#1:  x"]
    assert preview


@pytest.mark.parametrize("command", ["v", "p", "f"])
async def test_with_nothing_to_print_the_commands_beep_and_say_why(
    monkeypatch, command
):
    monkeypatch.setattr(printer, "start", lambda *arguments: pytest.fail("printed"))
    app = RederiveApp()
    beeps = []
    monkeypatch.setattr(app, "bell", lambda: beeps.append(True))
    async with app.run_test() as pilot:
        await pilot.press("t", "p", command)
        assert band(app) == [" TRANSFER PRINT: preView Printer File Options"]
        assert message(app) == "Nothing to print: the worksheet is empty"
        assert beeps == [True]


async def test_printing_the_selection_with_nothing_highlighted_says_so(monkeypatch):
    monkeypatch.setattr(printer, "start", lambda *arguments: pytest.fail("printed"))
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", "x", "enter")
        app.session.selected = None
        await pilot.press("t", "p", "o", "space", "enter", "p")
        assert app.settings["PrintRange"] == "Selected"
        assert message(app) == "Nothing to print: nothing is highlighted"


def test_a_page_on_the_printer_is_drawn_where_the_document_draws_it(offscreen):
    """PDF counts up from the bottom of the page and Qt down from the top, so text near
    the top of a page must land near the top of the paper, and a line low on it low."""
    from PySide6 import QtCore, QtGui, QtWidgets

    _application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    font = printout._font()
    page = pdf.Page(100, 100, font)
    page.text(10, 80, 20, [font.glyph("H")])
    page.stroke([("M", [(10, 10)]), ("L", [(90, 10)])], 4)
    image = QtGui.QImage(200, 200, QtGui.QImage.Format.Format_RGB32)
    image.fill(QtGui.QColor("white"))
    painter = QtGui.QPainter(image)
    printer._Drawing(font).page(painter, page, QtCore.QRect(0, 0, 200, 200))
    painter.end()

    def inked(left, top, right, bottom):
        return any(
            image.pixelColor(x, y).lightness() < 128
            for x in range(left, right)
            for y in range(top, bottom)
        )

    assert inked(20, 12, 44, 40)  # the H, up from its baseline 20 points from the top
    assert inked(20, 176, 180, 184)  # the line, 10 points from the bottom
    assert not inked(60, 20, 180, 150)
