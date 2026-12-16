"""Transfer Print: the worksheet as a PDF document.

The document is read back here by a small reader of the PDF this program writes, not of
PDF in general: it finds the objects, inflates the streams, and turns the glyphs drawn
back into characters through the font's `ToUnicode` map, so that a page can be compared
as rows of text.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import replace

import pytest
from screen import band, prompt

from rederive.display import DisplayOptions
from rederive.model import printout
from rederive.model.prose import Paragraph, Prose, Run, Style
from rederive.model.session import Session
from rederive.syntax import ParseState, parse_expression
from rederive.ui.app import RederiveApp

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
    return (number, annotation, parse_expression(text, ParseState()).node, DEFAULTS)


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


def test_a_part_too_wide_for_the_page_draws_its_line_smaller():
    """Nothing is cut off: an integral wider than the page, which can't be broken,
    makes the type of its line smaller, and the label and the other lines keep their
    size."""
    integrand = " + ".join("abcdefghk") * 4
    data = printed(entry(1, f"x = y + z + INT({integrand}, x)"))
    sizes = {text: size for _, _, size, text in runs(data)[0]}
    assert sizes["#1:"] == printout.SIZE
    assert sizes["z"] == printout.SIZE
    assert sizes["dx"] < printout.SIZE
    right = printout.PAPERS["A4"][0] - printout.MARGIN
    for x, _, size, text in runs(data)[0]:
        assert x + len(text) * ADVANCE * size <= right + 0.01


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
    session.author("SIN(x)/2")
    await session.simplify("#1")
    path = tmp_path / "work.pdf"
    session.print_document(path)
    assert "Simp(#1)" in "".join(rows(path.read_bytes()))
    session.settings.apply({"PrintAnnotation": "Omit"})
    session.print_document(path)
    assert "Simp" not in "".join(rows(path.read_bytes()))


def test_print_draws_the_page_the_options_describe(tmp_path):
    session = Session()
    session.author("x")
    session.settings.apply({"PrintOrientation": "Landscape", "PrintPaper": "Letter"})
    path = tmp_path / "work.pdf"
    session.print_document(path)
    assert b"/MediaBox [0 0 792 612]" in path.read_bytes()


async def test_transfer_print_offers_the_file_and_the_options():
    app = RederiveApp()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "p")
        assert band(app) == [" TRANSFER PRINT: File Options"]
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
        assert band(app) == [" TRANSFER PRINT: File Options"]
        await pilot.press("f")
        assert prompt(app) == ("TRANSFER PRINT FILE file:", "")
        await pilot.press(*"work", "enter")
        assert rows((tmp_path / "work.pdf").read_bytes()) == ["#2:  b", "#3:  c"]


def test_a_page_draws_fractions_the_pane_was_too_short_to_build_up():
    """The screen's height budget makes a fraction linear to fit the pane; a page has
    its own room, and draws a tall entry smaller instead."""
    options = replace(DEFAULTS, height=1)
    node = parse_expression("a/b", ParseState()).node
    assert rows(printout.write([(1, None, node, options)])) == [
        "      a",
        "#1:",
        "      b",
    ]
