"""Prose in the history: the text of a Derive for Windows worksheet, as an entry without
a number, and how it is saved in a math file, read back, shown and edited around."""

import pytest
from dfwsheet import Sheet, rtf
from screen import (
    annotation,
    band,
    highlighted_rows,
    message,
    prompt,
    resized,
    work_area,
)

from rederive.display.prose import BULLET
from rederive.model import prose, worksheet
from rederive.model.session import Entry, Note, Session
from rederive.syntax import DeriveSyntaxError
from rederive.ui.app import COPIED_PROSE, RederiveApp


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
