"""Prose in the history: the text of a Derive for Windows worksheet, as an entry without
a number, and how it is saved in a math file, read back, shown, written and edited on
the Author line, and edited around."""

import pytest
from dfwsheet import Sheet, rtf
from rich.style import Style
from textual import events
from screen import (
    annotation,
    band,
    content,
    highlighted_rows,
    line,
    message,
    prompt,
    resized,
    styled,
    work_area,
)

from rederive.display.prose import BULLET
from rederive.model import prose, worksheet
from rederive.model.session import Entry, Note, Session
from rederive.model.undo import History
from rederive.syntax import DeriveSyntaxError
from rederive.ui.app import (
    COPIED_PROSE,
    EDITING_TEXT,
    ENTER_EXPRESSION,
    ENTER_TEXT,
    RederiveApp,
)
from rederive.ui.widgets import AuthorText


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def session():
    return Session()


def shown(session):
    """Each entry as `#n: text` for an expression, and its paragraphs for prose."""
    return [
        "|".join(prose.markup(each) for each in entry.prose.paragraphs)
        if isinstance(entry, Note)
        else f"#{entry.number}: {entry.text}"
        for entry in session.entries
    ]


def math_file(path, text):
    path.write_text(text, encoding="utf-8")
    return path


#: A math file with an expression, a text of two paragraphs, another text right after
#: it, and two expressions, the last naming the first.
FILE = """\
x

;Text
"<b>Heading</b>"
;Text+
"A paragraph with x < 3 & a &quot;quote&quot;&Tab;tab, and a literal &lt;b>."

;Text
"Another text."

y

;Simp(#1)
x + 1
"""


def loaded(session, text=FILE):
    session.load(math_file(session_path(), text))
    return session


def session_path():
    return worksheet.path_of("work")


# -- reading a math file ---------------------------------------------------------


def test_the_paragraphs_of_a_text_are_one_entry_without_a_number(session):
    loaded(session)
    assert shown(session) == [
        "#1: x",
        "<b>Heading</b>|"
        "A paragraph with x < 3 & a &quot;quote&quot;&Tab;tab, and a literal &lt;b>.",
        "Another text.",
        "#2: y",
        "#3: x + 1",
    ]
    assert session.entries[4].annotation == "Simp(#1)"
    assert session.entries[1].prose.paragraphs[1].text == (
        'A paragraph with x < 3 & a "quote"\ttab, and a literal <b>.'
    )


def test_a_string_without_the_annotation_is_an_expression(session):
    loaded(session, '"A caption"\n\n;Simp(#1)\n"Another"\n\nx\n')
    assert shown(session) == ['#1: "A caption"', '#2: "Another"', "#3: x"]


def test_more_text_without_a_text_before_it_starts_one(session):
    loaded(session, 'x\n\n;Text+\n"One"\n;Text+\n"Two"\n')
    assert shown(session) == ["#1: x", "One|Two"]


def test_a_text_annotation_on_an_expression_is_an_annotation(session):
    loaded(session, ";Text\nx + 1\n")
    assert shown(session) == ["#1: x + 1"]
    assert session.entries[0].annotation == "Text"


def test_merging_text_numbers_the_expressions_after_what_is_there(session):
    session.author("a")
    session.merge(math_file(session_path(), FILE))
    assert [entry.number for entry in session.entries if isinstance(entry, Entry)] == [
        1,
        2,
        3,
        4,
    ]
    assert session.entries[-1].annotation == "Simp(#2)"


# -- saving a math file ----------------------------------------------------------


def test_text_round_trips_through_a_math_file(session):
    loaded(session)
    session.save(session_path())
    written = session_path().read_text(encoding="utf-8")
    assert written == FILE
    again = loaded(Session(), written)
    assert again.entries == session.entries


def test_text_is_marked_whatever_the_annotation_option(session):
    loaded(session)
    session.settings.apply({"SaveAnnotation": "Omit"})
    session.save(session_path())
    written = session_path().read_text(encoding="utf-8")
    assert ";Text\n" in written and ";Simp" not in written
    assert shown(loaded(Session(), written)) == shown(session)


def test_a_long_paragraph_is_continued_and_read_back_whole(session):
    words = " ".join(f"word{at}" for at in range(40))
    loaded(session, f';Text\n"{words}"\n')
    session.settings.apply({"SaveLength": 30})
    session.save(session_path())
    lines = session_path().read_text(encoding="utf-8").splitlines()
    assert all(len(line) <= 30 for line in lines)
    assert loaded(Session(), "\n".join(lines)).entries == session.entries


def test_a_worksheet_s_text_round_trips(session, tmp_path):
    sheet = Sheet().expression("a")
    sheet.text(
        r"{\rtf1\ansi{\colortbl ;\red255\green0\blue0;}\pard\qc\cf1\b Title\cf0\b0\par"
        r"\pard\par\fi-720\li720 1.\tab An item, with\line a break.\par}"
    )
    sheet.text(rtf("A second text, right after the first."))
    sheet.expression("b", "Simp(#1)")
    session.load(sheet.write(tmp_path / "sheet.dfw"))
    session.save(session_path())
    again = Session()
    again.load(session_path())
    assert again.entries == session.entries
    assert shown(again) == [
        "#1: a",
        "<p align=center><b><font color=#ff0000>Title</font></b>||"
        "<p indent=1 hang=1>1.&Tab;An item, with<br>a break.",
        "A second text, right after the first.",
        "#2: b",
    ]


def test_a_range_saves_the_text_with_the_expression_it_introduces(session):
    loaded(session, ';Text\n"Intro"\n\nx\n\n;Text\n"About y"\n\ny\n\n;Text\n"End"\n')
    session.save(session_path(), 1, 1)
    assert shown(loaded(Session(), session_path().read_text())) == ["Intro", "#1: x"]
    session.save(session_path(), 2, None)
    assert shown(loaded(Session(), session_path().read_text())) == [
        "About y",
        "#1: y",
        "End",
    ]


def test_a_language_save_writes_text_as_comments(session):
    from rederive.syntax import LANGUAGES

    loaded(session, ';Text\n"One<br>two"\n;Text+\n""\n;Text+\n"<b>Three</b>"\n\nx^2\n')
    python = next(each for each in LANGUAGES if each.comment == "#")
    session.save_source(session_path().with_suffix(".py"), python)
    assert session_path().with_suffix(".py").read_text() == (
        "# One\n# two\n#\n# Three\n\nx ** 2\n"
    )


def test_a_markdown_save_writes_text_as_paragraphs(session):
    loaded(session, ';Text\n"<b>Bold</b> and <i>it</i>"\n;Text+\n"<li>item"\n\nx\n')
    path = session_path().with_suffix(".md")
    session.save_markdown(path)
    assert path.read_text().startswith("**Bold** and *it*\n\n- item\n\n**\\#1:**\n")


# -- the history around text -----------------------------------------------------

#: Expressions 1 and 2, then text, then 3 and 4, then text.
AROUND = ';Text\n"Top"\n\na\n\nb\n\n;Text\n"Middle"\n\nc\n\nd\n\n;Text\n"Bottom"\n'


def test_text_has_no_label_to_jump_to_or_name(session):
    loaded(session, AROUND)
    assert session.numbered(3).text == "c"
    assert session.jump(3) and session.selected == 4
    assert session.jump(0) and session.selected == 1
    session.select_entry(0)
    with pytest.raises(DeriveSyntaxError):
        session.target("#")


def test_a_block_takes_the_text_within_it(session):
    loaded(session, AROUND)
    assert session.remove(2, 3) == 3
    assert shown(session) == ["Top", "#1: a", "#4: d", "Bottom"]
    session.unremove(4)
    assert shown(session) == [
        "Top", "#1: a", "#2: b", "Middle", "#3: c", "#4: d", "Bottom"
    ]


def test_highlighted_text_is_removed_and_put_back_alone(session):
    loaded(session, AROUND)
    session.select_entry(3)
    assert session.remove_highlighted() == 1
    assert shown(session) == ["Top", "#1: a", "#2: b", "#3: c", "#4: d", "Bottom"]
    session.select_entry(0)
    session.unremove_highlighted()
    assert shown(session)[:2] == ["Middle", "Top"]
    assert session.selected == 1


def test_highlighted_text_moves_before_a_label_or_to_the_end(session):
    loaded(session, AROUND)
    session.select_entry(0)
    assert session.move_highlighted(3) == 1
    assert shown(session) == [
        "#1: a", "#2: b", "Middle", "Top", "#3: c", "#4: d", "Bottom"
    ]
    assert session.selected == 4
    session.select_entry(3)
    session.move_highlighted(None)
    assert shown(session)[-2:] == ["Bottom", "Top"]


def test_renumbering_leaves_text_unnumbered(session):
    loaded(session, AROUND)
    session.remove(2, 2)
    session.renumber()
    assert shown(session) == ["Top", "#1: a", "Middle", "#2: c", "#3: d", "Bottom"]
    assert session.author("e").number == 4


def test_removing_every_expression_starts_the_labels_again(session):
    loaded(session, AROUND)
    session.remove(1, 4)
    assert session.author("e").number == 1


def test_navigation_selects_text_whole(session):
    loaded(session, AROUND)
    session.select_entry(3)
    assert session.selected_note is not None and session.selected_entry is None
    assert not session.move_right() and not session.move_left()
    assert session.selection_rect() is None
    assert session.highlighted_text is None
    assert session.move_down() and session.selected_entry.text == "c"
    assert session.move_first_sibling() and session.selected == 0


# -- writing and editing text ------------------------------------------------------


def test_text_written_on_the_author_line_is_entered_last_as_authoring_enters(session):
    session.author("x")
    session.author("y")
    session.select_entry(0)
    note = session.author_text('<b>Title</b>\nSay "hi" to x < 3 & y')
    assert shown(session) == [
        "#1: x",
        "#2: y",
        "<b>Title</b>|Say &quot;hi&quot; to x < 3 & y",
    ]
    assert session.selected_item is note
    assert note.prose.paragraphs[1].text == 'Say "hi" to x < 3 & y'
    assert session.author("z").number == 3


def test_empty_paragraphs_at_the_ends_of_written_text_are_dropped(session):
    session.author_text("\n  \nOne\n\nTwo\n<b></b>\n")
    assert shown(session) == ["One||Two"]


def test_written_text_with_no_text_in_it_enters_nothing(session):
    session.author("x")
    assert session.author_text("") is None
    assert session.author_text(" \n<b> </b>\n") is None
    assert shown(session) == ["#1: x"]
    assert session.selected == 0


def test_written_text_round_trips_through_a_math_file(session):
    session.author_text(
        '<p align=center><font color=#C00000>"Quoted"</font>\n<li>x<sup>2</sup>'
    )
    session.save(session_path())
    written = session_path().read_text(encoding="utf-8")
    assert '"<p align=center><font color=#c00000>&quot;Quoted&quot;</font>"' in written
    assert loaded(Session(), written).entries == session.entries


def test_text_is_edited_as_a_row_per_paragraph_with_its_quotes_as_they_are(session):
    loaded(session)
    session.select_entry(1)
    edit = session.start_edit()
    assert edit.text == (
        "<b>Heading</b>\n"
        'A paragraph with x < 3 & a "quote"&Tab;tab, and a literal &lt;b>.'
    )


def test_an_edit_replaces_the_text_in_its_place(session):
    loaded(session)
    session.select_entry(2)
    edit = session.start_edit()
    session.select_entry(0)
    note = session.edit_text(edit, '<i>Changed</i> "text"\n\n')
    assert shown(session)[1:4] == [
        "<b>Heading</b>|"
        "A paragraph with x < 3 & a &quot;quote&quot;&Tab;tab, and a literal &lt;b>.",
        "<i>Changed</i> &quot;text&quot;",
        "#2: y",
    ]
    assert session.selected == 2 and session.selected_item is note


def test_text_entered_as_offered_or_emptied_is_left_as_it_was(session):
    loaded(session)
    session.select_entry(1)
    note = session.selected_note
    edit = session.start_edit()
    assert session.edit_text(edit, edit.text) is None
    assert session.edit_text(edit, "") is None
    assert session.edit_text(edit, "<b></b>\n ") is None
    assert session.entries[1] is note


def test_an_edit_of_text_is_one_step_to_undo(session):
    history = History()
    loaded(session)
    session.select_entry(1)
    history.begin(session, "Edit")
    session.edit_text(session.start_edit(), "New")
    assert shown(session)[1] == "New"
    assert history.undo().description == "Edit"
    assert shown(loaded(Session())) == shown(session)


def test_every_style_and_layout_of_a_worksheet_s_text_survives_an_edit(session, tmp_path):
    """Offered for editing and entered unchanged, a text read from a Derive for Windows
    worksheet reads back as the same paragraphs, whatever its markup."""
    bullet = r"{\pntext\f1\'B7\tab}{\*\pn\pnlvlblt\pnf1\pnindent0{\pntxtb\'B7}}"
    sheet = Sheet().text(
        r"{\rtf1\ansi{\colortbl ;\red255\green0\blue0;\red0\green0\blue255;}\fs20"
        r"\pard\qc\cf1\fs28\b Title\cf0\b0\fs20\par"
        r"\pard\qr\i Right\i0 , \ul under\ulnone , x\super 2\nosupersub , a\sub 1"
        r"\nosupersub\par"
        r"\pard\fi-720\li720 1.\tab An item, with\line a break.\par"
        rf'\pard{bullet}\fi-720\li720 A \cf2 bullet\cf0  with "quotes" and <b>\par'
        r"\pard\li1440 x < 3 & a &quot; b\par}"
    )
    session.load(sheet.write(tmp_path / "sheet.dfw"))
    session.select_entry(0)
    note = session.selected_note
    assert note is not None
    paragraphs = note.prose.paragraphs
    styles = {run.style for paragraph in paragraphs for run in paragraph.runs}
    assert {style.script for style in styles} == set(prose.Script)
    assert any(style.color for style in styles) and any(style.larger for style in styles)
    assert any(style.underline for style in styles)
    assert {paragraph.align for paragraph in paragraphs} == set(prose.Align)
    assert any(paragraph.bullet for paragraph in paragraphs)
    assert any(paragraph.hang for paragraph in paragraphs)
    assert prose.typed_paragraphs(prose.typed(note.prose)) == paragraphs
    edit = session.start_edit()
    assert session.edit_text(edit, edit.text) is None
    assert session.selected_note is note


def test_paging_counts_the_rows_text_takes_at_the_width(session):
    words = " ".join(["word"] * 40)
    loaded(session, f'a\n\n;Text\n"{words}"\n\nb\n')
    # The text takes 3 rows at 80 columns and 20 at 10: a pane of 7 rows holds all
    # three entries at 80 columns, and a page down goes to the last; at 10 it holds
    # one, and a page down goes to the next.
    session.select_entry(0)
    assert session.move_page_down(7, 80) and session.selected == 2
    session.select_entry(0)
    assert session.move_page_down(7, 10) and session.selected == 1


# -- on screen ---------------------------------------------------------------------


@pytest.fixture
def app():
    return RederiveApp()


async def showing(pilot, app, text, width=40, height=20):
    await resized(pilot, app, width, height)
    app.session.load(math_file(session_path(), text))
    app.place_windows()
    await pilot.pause()


async def test_text_is_shown_wrapped_past_a_margin_without_a_label(app):
    text = (
        'a\n\n;Text\n"The quick brown fox jumps over the lazy dog, twice."\n'
        ';Text+\n"<li>an item"\n\nb\n'
    )
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, text, width=30)
        assert work_area(app)[-7:] == [
            "#1:  a",
            "",
            "  The quick brown fox jumps",
            "  over the lazy dog, twice.",
            f"  {BULLET} an item",
            "",
            "#2:  b",
        ]


async def test_highlighted_text_is_marked_by_a_bar_and_not_inverted(app):
    """As Derive for Windows marks a text object, leaving the text as it is; the text
    stays where it was."""
    text = 'a\n\n;Text\n"one two three four five"\n\nb\n'
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, text, width=20)
        assert work_area(app)[2:4] == ["  one two three four", "  five"]
        await pilot.press("up")
        assert app.session.selected_note is not None
        assert work_area(app)[2:4] == ["▌ one two three four", "▌ five"]
        assert highlighted_rows(app) == []
        assert annotation(app) == "Text"
        await pilot.press("down")
        assert work_area(app)[2:4] == ["  one two three four", "  five"]
        assert annotation(app) == "User"


async def test_text_draws_in_its_style_and_the_color_of_prose(app):
    text = ';Text\n"plain <b>bold</b> <font color=#ff0000>red</font>"\n\nb\n'
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, text)
        content = app.work_area.content.content
        styles = {
            content.plain[span.start : span.end]: span.style
            for span in content.spans
            if not isinstance(span.style, str)
        }
        assert styles["plain"].color.triplet.hex == app.palette.color("text")
        assert styles["bold"].bold
        assert styles["red"].color.triplet.hex == app.palette.nearest("#ff0000")


async def test_a_command_on_highlighted_text_names_nothing(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, AROUND)
        assert app.session.selected_note is not None
        await pilot.press("s")
        assert prompt(app) == ("SIMPLIFY expression:", "#")
        await pilot.press("up")
        assert prompt(app) == ("SIMPLIFY expression:", "#4")
        await pilot.press("down")
        assert prompt(app) == ("SIMPLIFY expression:", "#")
        count = len(app.session.entries)
        await pilot.press("enter")
        assert len(app.session.entries) == count
        assert prompt(app)[0] == "SIMPLIFY expression:"


async def test_remove_takes_highlighted_text_and_unremove_puts_it_back(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, AROUND)
        await pilot.press("r")
        assert shown(app.session)[-1] == "#4: d"
        await pilot.press("u", "enter")
        assert shown(app.session)[-2:] == ["Bottom", "#4: d"]


async def test_move_asks_only_where_to_put_highlighted_text(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, AROUND)
        await pilot.press("v")
        assert band(app) == [" MOVE: Before: end"]
        await pilot.press("1", "delete", "delete", "enter")
        assert shown(app.session)[:2] == ["Top", "Bottom"]


async def test_copying_highlighted_text_copies_it_as_a_math_file_writes_it(app):
    """A string per paragraph, with its markup, so that pasting it back gives the text
    it was rather than an expression."""
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, ';Text\n"One<br>two"\n;Text+\n"Three"\n')
        await pilot.press("ctrl+c")
        assert app.clipboard == '"One<br>two"\n"Three"'
        assert message(app) == COPIED_PROSE
        await pilot.press("ctrl+v")
        assert shown(app.session) == ["One<br>two|Three", "One<br>two|Three"]


# -- writing and editing text on the Author line ----------------------------------


def field(app):
    """The rows the Author line shows on screen, without the blanks after them."""
    region = app.query_one(AuthorText).region
    strips = app.screen._compositor.render_strips()
    return [
        "".join(segment.text for segment in strips[y])[region.x : region.right].rstrip()
        for y in range(region.y, region.bottom)
    ]


async def settled(pilot):
    """Wait for the field to be laid out at the height it asked for, and drawn."""
    for _ in range(3):
        await pilot.pause()


async def resize(pilot, width, height):
    """Resize the terminal under a line, and wait for the field to follow."""
    await pilot.resize_terminal(width, height)
    await settled(pilot)


async def test_the_author_line_names_ctrl_l_for_text_and_text_its_tags(app):
    async with app.run_test() as pilot:
        await pilot.press("a")
        assert message(app) == "Enter expression (Ctrl-L: text, F1: help)"
        await pilot.press("ctrl+l")
        assert prompt(app) == ("AUTHOR text:", "")
        assert message(app) == ENTER_TEXT
        assert "empty row" in ENTER_TEXT
        assert all(tag in ENTER_TEXT for tag in ("<b>", "<i>", "<u>", "F1"))
        assert "Ctrl-L" not in ENTER_TEXT


@pytest.mark.parametrize("hint", [ENTER_TEXT, EDITING_TEXT], ids=["author", "edit"])
def test_a_text_line_s_hint_fits_the_message_line(hint):
    assert len(f" {hint}") < 80


async def test_ctrl_l_switches_the_line_both_ways_keeping_what_is_typed(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"f(x")
        await pilot.press("ctrl+l")
        assert prompt(app) == ("AUTHOR text:", "f(x")
        await pilot.press("ctrl+l")
        assert prompt(app) == ("AUTHOR expression:", "f(x")
        assert message(app) == ENTER_EXPRESSION
        await pilot.press("ctrl+l", *"+1", "shift+enter", *"y")
        assert prompt(app) == ("AUTHOR text:", "f(x+1\ny")
        # The rows stay, and are read as an expression's again.
        await pilot.press("ctrl+l")
        assert prompt(app) == ("AUTHOR expression:", "f(x+1\ny")
        # Nothing is parsed in text, so the open bracket doesn't keep it going.
        await pilot.press("ctrl+l", "enter", "enter")
        assert shown(app.session) == ["f(x+1|y"]
        assert app.mode == "menu" and message(app) == "Enter option"


async def test_enter_starts_a_paragraph_and_on_an_empty_last_row_enters_the_text(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"One", "enter")
        assert prompt(app) == ("AUTHOR text:", "One\n")
        await pilot.press(*"Two", "enter")
        assert prompt(app) == ("AUTHOR text:", "One\nTwo\n")
        assert app.session.entries == []
        await pilot.press("enter")
        # The empty row that ended the text is not part of it.
        assert shown(app.session) == ["One|Two"]
        assert app.mode == "menu" and message(app) == "Enter option"


async def test_enter_within_a_row_splits_its_paragraph(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"OneTwo", "left", "left", "left", "enter")
        assert prompt(app)[1] == "One\nTwo"
        assert line(app).cursor_location == (1, 0)
        # At the start of the last row, which is not empty, Enter starts another row,
        # leaving a blank one in the middle.
        await pilot.press("enter")
        assert prompt(app)[1] == "One\n\nTwo"
        await pilot.press("ctrl+end", "enter", "enter")
        assert shown(app.session) == ["One||Two"]


async def test_enter_on_a_text_line_with_nothing_typed_enters_nothing(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", "enter")
        assert app.mode == "menu" and app.session.entries == []
        await pilot.press("a", "ctrl+l", *"<b></b>", "enter", "enter")
        assert app.mode == "menu" and app.session.entries == []
        await pilot.press("ctrl+z")
        assert message(app) == "Nothing to undo"


async def test_a_last_row_of_blanks_ends_the_text(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"One", "enter", "space", "space", "enter")
        assert shown(app.session) == ["One"]


async def test_enter_with_a_selection_replaces_it_by_a_new_row(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"One", "enter", "space", "shift+left")
        await pilot.press("enter")
        assert prompt(app)[1] == "One\n\n"
        assert app.session.entries == []


@pytest.mark.parametrize("key", ["ctrl+j", "ctrl+enter"], ids=str)
async def test_ctrl_enter_enters_text_from_anywhere(app, key):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"2+3", "enter", *"Two", "up", "home", key)
        assert shown(app.session) == ["2+3|Two"]
        assert message(app) == "Enter option"


@pytest.mark.parametrize("key", ["shift+enter", "alt+enter"], ids=str)
async def test_shift_enter_and_alt_enter_start_a_paragraph_at_the_left_edge(app, key):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"f(x", key)
        assert line(app).value == "f(x\n"
        await pilot.press(*'say "hi"', key, *"<b>bold</b>", "enter", "enter")
        assert shown(app.session) == ["f(x|say &quot;hi&quot;|<b>bold</b>"]


@pytest.mark.parametrize("key", ["shift+enter", "alt+enter"], ids=str)
async def test_a_blank_row_is_typed_with_shift_enter_and_kept_before_text(app, key):
    """After Enter the cursor is on an empty last row, where Enter would end the text;
    Shift-Enter starts a row there all the same, and the text after it keeps the blank
    one."""
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"One", "enter", key)
        assert prompt(app)[1] == "One\n\n"
        await pilot.press(*"Two", "enter", "enter")
        assert shown(app.session) == ["One||Two"]


async def test_blank_rows_at_the_end_are_dropped(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", "shift+enter", *"One", "shift+enter")
        await pilot.press("shift+enter", "ctrl+j")
        assert shown(app.session) == ["One"]


async def test_each_author_starts_on_an_expression(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+l", *"One", "enter", "enter", "a")
        assert prompt(app) == ("AUTHOR expression:", "")
        assert message(app) == ENTER_EXPRESSION
        await pilot.press("ctrl+l", "escape", "a", *"x", "enter")
        assert shown(app.session) == ["One", "#1: x"]


@pytest.mark.parametrize("key", ["ctrl+j", "ctrl+enter"], ids=str)
async def test_an_expression_line_keeps_enter_and_ctrl_enter(app, key):
    async with app.run_test() as pilot:
        await pilot.press("a", *"2+3", "enter")
        assert shown(app.session) == ["#1: 2 + 3"]
        # An unfinished expression goes on to a new row, which Enter then enters.
        await pilot.press("a", *"(1", "enter")
        assert prompt(app) == ("AUTHOR expression:", "(1\n  ")
        await pilot.press(*"+2)", "enter")
        await pilot.press("a", *"2+3", key)
        assert shown(app.session) == ["#1: 2 + 3", "#2: 1 + 2", "#3: 2 + 3", "#4: 5"]


async def test_ctrl_l_switches_no_other_line(app):
    async with app.run_test() as pilot:
        await pilot.press("s", "ctrl+l")
        assert prompt(app)[0] == "SIMPLIFY expression:"
        await pilot.press("escape", "escape", "ctrl+l")
        assert app.mode == "menu" and band(app)[0].startswith(" COMMAND:")


async def test_written_text_is_highlighted_and_undone_in_one_step(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("a", "ctrl+l", *"One", "enter", *"Two", "enter", "enter")
        assert work_area(app)[-2:] == ["▌ One", "▌ Two"]
        assert app.session.selected_note is not None
        await pilot.press("ctrl+z")
        assert shown(app.session) == ["#1: x"]
        assert message(app) == "Undid Author"


async def test_f2_edits_text_on_the_line_as_it_takes_text(app):
    async with app.run_test(size=(40, 20)) as pilot:
        text = ';Text\n"Say &quot;hi&quot;"\n;Text+\n"<b>Two</b>"\n\nb\n'
        await showing(pilot, app, text)
        await pilot.press("up", "f2")
        assert prompt(app) == ("EDIT text:", 'Say "hi"\n<b>Two</b>')
        assert line(app).cursor_location == (1, 10)
        assert message(app) == EDITING_TEXT
        # An edit stays what it edits.
        await pilot.press("ctrl+l")
        assert prompt(app)[0] == "EDIT text:"
        await pilot.press("enter", *"Three (", "enter")
        assert app.mode == "edit_text"
        await pilot.press("enter")
        assert shown(app.session) == [
            "Say &quot;hi&quot;|<b>Two</b>|Three (",
            "#1: b",
        ]
        assert app.session.selected == 0
        assert message(app) == "Enter option"
        await pilot.press("ctrl+z")
        assert shown(app.session) == ["Say &quot;hi&quot;|<b>Two</b>", "#1: b"]
        assert message(app) == "Undid Edit"


async def test_a_fix_within_an_edited_text_is_entered_with_ctrl_enter(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, ';Text\n"One two"\n;Text+\n"Three"\n')
        await pilot.press("f2", "ctrl+home", "right", "right", "right", ",", "ctrl+j")
        assert shown(app.session) == ["One, two|Three"]
        assert app.mode == "menu"


async def test_enter_within_an_edited_text_splits_a_paragraph(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, ';Text\n"OneTwo"\n;Text+\n"Three"\n')
        await pilot.press("f2", "ctrl+home", "right", "right", "right", "enter")
        assert prompt(app)[1] == "One\nTwo\nThree"
        assert app.mode == "edit_text"
        await pilot.press("ctrl+end", "enter", "enter")
        assert shown(app.session) == ["One|Two|Three"]


async def test_f2_on_an_expression_stays_an_expression(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter", "f2", "ctrl+l")
        assert prompt(app) == ("EDIT expression:", "x")


@pytest.mark.parametrize(
    "keys",
    [
        ("enter", "enter"),
        ("ctrl+j",),
        ("ctrl+home", "ctrl+enter"),
        ("ctrl+u", "enter"),
    ],
    ids=["enter-enter", "ctrl-j", "ctrl-enter-at-start", "emptied"],
)
async def test_text_emptied_or_left_alone_is_left_as_it_was(app, keys):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, ';Text\n"One"\n')
        note = app.session.entries[0]
        await pilot.press("f2", *keys)
        assert app.session.entries[0] is note
        assert app.mode == "menu"
        await pilot.press("ctrl+z")
        assert message(app) == "Nothing to undo"


async def test_a_text_ending_in_an_empty_paragraph_is_left_as_it_was(app):
    """A text read from a math file can end in an empty paragraph, which comes up as an
    empty last row, so Enter enters the text as it was."""
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, ';Text\n"One"\n;Text+\n""\n\nb\n')
        await pilot.press("up")
        note = app.session.entries[0]
        await pilot.press("f2")
        assert prompt(app)[1] == "One\n"
        await pilot.press("enter")
        assert app.session.entries[0] is note


async def test_the_text_edited_stays_marked_while_the_highlight_moves_on(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, 'a\n\n;Text\n"One"\n\nb\n')
        await pilot.press("up", "f2", "ctrl+down")
        assert app.session.selected_entry.text == "b"
        ink = Style.parse(app.palette.edit_inks()[0])
        assert styled(content(app), ink) == ["One"]
        await pilot.press("escape")
        assert styled(content(app), ink) == []


# -- a long paragraph on the Author line --------------------------------------------

#: A paragraph that wraps to three rows of a text line at 40 columns, where the field
#: is the 26 columns after ` AUTHOR text: `, and fits on one at 100.
LONG = "The quick brown fox jumps over the lazy dog, then naps in the sun."


async def test_a_long_paragraph_wraps_to_the_field_and_is_entered_as_typed(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l", *LONG)
        await settled(pilot)
        rows = field(app)
        assert rows == [
            "The quick brown fox",
            "jumps over the lazy dog,",
            "then naps in the sun.",
        ]
        assert line(app).size.height == 3
        assert prompt(app)[1] == LONG
        await pilot.press("enter", "enter")
        assert shown(app.session) == [LONG]


async def test_up_and_down_move_along_the_rows_a_paragraph_wraps_to(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, "x\n\ny\n")
        await pilot.press("a", "ctrl+l", *LONG)
        await settled(pilot)
        author = line(app)
        assert author.cursor_location == (0, len(LONG))
        await pilot.press("up")
        row, column = author.cursor_location
        second = LONG.index("jumps")
        assert row == 0 and second <= column < LONG.index("then")
        await pilot.press("up")
        assert author.cursor_location[1] < second
        await pilot.press("down", "down")
        assert author.cursor_location == (0, len(LONG))
        # The keys moved along the line and not the highlight.
        assert app.session.selected_entry.text == "y"


async def test_a_text_taller_than_the_field_scrolls_with_the_cursor_in_view(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l")
        for number in range(1, 13):
            await pilot.press(*f"Row {number}", "enter")
        await settled(pilot)
        author = line(app)
        # Half the screen, less the rows under the field: 10 - 3.
        assert author.text_rows == 7
        assert author.size.height == 7
        assert field(app)[-2:] == ["Row 12", ""]
        await pilot.press("ctrl+home")
        await settled(pilot)
        assert field(app)[0] == "Row 1"
        # A taller screen gives the field more rows.
        await resize(pilot, 40, 40)
        assert author.size.height == 13
        assert field(app)[:2] == ["Row 1", "Row 2"]


async def test_a_resize_wraps_a_paragraph_again(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l", *LONG)
        await settled(pilot)
        assert line(app).size.height == 3
        await resize(pilot, 100, 20)
        assert field(app) == [LONG]
        assert line(app).size.height == 1
        await resize(pilot, 40, 20)
        assert len(field(app)) == 3
        assert line(app).size.height == 3


async def test_a_long_text_opened_by_f2_is_wrapped(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await showing(pilot, app, f';Text\n"{LONG}"\n;Text+\n"Two"\n')
        await pilot.press("f2")
        await settled(pilot)
        assert prompt(app)[0] == "EDIT text:"
        assert " ".join(field(app)) == f"{LONG} Two"
        assert line(app).size.height == 4


async def test_enter_at_the_end_of_a_wrapped_last_paragraph_starts_a_row(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l", *LONG, "enter")
        await settled(pilot)
        assert prompt(app)[1] == f"{LONG}\n"
        assert app.mode == "author_text"
        assert line(app).size.height == 4
        await pilot.press("enter")
        assert shown(app.session) == [LONG]


async def test_an_expression_s_long_row_scrolls_sideways_rather_than_wrapping(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", *"x+" * 30, "x")
        await settled(pilot)
        author = line(app)
        assert not author.soft_wrap
        assert author.rows == 1 and author.size.height == 1
        assert len(field(app)) == 1
        # Switched to text, it wraps, and back to an expression it doesn't.
        await pilot.press("ctrl+l")
        await settled(pilot)
        assert author.size.height > 1
        await pilot.press("ctrl+l")
        await settled(pilot)
        assert author.rows == 1 and author.size.height == 1


async def test_a_click_on_a_wrapped_row_puts_the_cursor_there(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l", *LONG)
        await settled(pilot)
        author = line(app)
        await pilot.click(author, offset=(0, 1))
        await settled(pilot)
        assert author.cursor_location == (0, LONG.index("jumps"))


async def test_home_end_and_the_kills_go_by_the_rows_on_screen(app):
    async with app.run_test(size=(40, 20)) as pilot:
        await pilot.press("a", "ctrl+l", *LONG)
        await settled(pilot)
        author = line(app)
        await pilot.press("home")
        assert author.cursor_location == (0, LONG.index("then"))
        await pilot.press("up", "end")
        assert author.cursor_location == (0, LONG.index(" then"))
        await pilot.press("home", "ctrl+k")
        assert prompt(app)[1] == LONG.replace("jumps over the lazy dog,", "")
        await pilot.press("ctrl+y")
        assert prompt(app)[1] == LONG


#: Paragraphs of a worksheet's text, long enough to wrap at any width tested.
PARAGRAPH = (
    "The incomplete beta and gamma functions are hidden; they may be displayed by "
    "going to Author/Function Definition and selecting the appropriate function."
)


def worksheet_text(paragraphs):
    """A math file holding one text of `paragraphs`."""
    rows = [f'"{each}"' for each in paragraphs]
    return ";Text\n" + "\n;Text+\n".join(rows) + "\n"


async def painted(pilot, app, act):
    """Run `act` and the paints that follow it, and return what each paint showed of
    the Author line: its size, the rows its text wraps to, and the rows on screen."""
    paints = []
    display = app._display

    def recording(screen, renderable):
        display(screen, renderable)
        author = app.query_one(AuthorText)
        if author.display and author.region:
            paints.append((author.size, author.rows, field(app)))

    app._display = recording
    try:
        await act()
        for _ in range(10):
            await pilot.pause()
    finally:
        app._display = display
    return paints


@pytest.mark.parametrize("copies", [1, 4], ids=["short", "taller-than-the-field"])
async def test_f2_on_a_long_text_shows_it_wrapped_from_the_first_paint(app, copies):
    """The field is hidden until F2 shows it, with no place on the screen to wrap to,
    and the size it had when last shown, yet the first paint of it is the last."""
    paragraphs = [PARAGRAPH * 2, "", PARAGRAPH, "", "Short one."] * copies
    async with app.run_test(size=(100, 30)) as pilot:
        await showing(pilot, app, worksheet_text(paragraphs), width=100, height=30)
        await pilot.press("a", *"x", "escape")
        await settled(pilot)
        paints = await painted(pilot, app, lambda: pilot.press("f2"))
        author = line(app)
        assert prompt(app)[0] == "EDIT text:"
        final = (author.size, author.rows, field(app))
        assert author.rows > len(paragraphs)
        assert author.size.width == app._author_room()
        assert author.size.height == min(author.rows, author.text_rows)
        assert paints and all(paint == final for paint in paints)


async def test_ctrl_l_on_a_long_row_shows_it_wrapped_from_the_first_paint(app):
    async with app.run_test(size=(80, 25)) as pilot:
        await pilot.press("a")
        line(app).insert(PARAGRAPH * 2)
        await settled(pilot)
        paints = await painted(pilot, app, lambda: pilot.press("ctrl+l"))
        author = line(app)
        assert author.rows > 1
        assert paints and all(
            paint == (author.size, author.rows, field(app)) for paint in paints
        )


async def test_a_long_paste_shows_wrapped_from_the_first_paint(app):
    async with app.run_test(size=(80, 25)) as pilot:
        await pilot.press("a", "ctrl+l")
        await settled(pilot)

        async def paste():
            line(app).post_message(events.Paste(f"{PARAGRAPH * 3}\n{PARAGRAPH * 2}"))

        paints = await painted(pilot, app, paste)
        author = line(app)
        assert prompt(app)[1] == f"{PARAGRAPH * 3}\n{PARAGRAPH * 2}"
        assert author.rows > author.text_rows
        assert paints and all(
            paint == (author.size, author.rows, field(app)) for paint in paints
        )
