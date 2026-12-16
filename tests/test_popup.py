"""The popup menu a right-click opens on an expression, Derive 6's, and the keys that do
what it does at the command menu: Delete, Ctrl-X and Ctrl-V.

As in Derive 6, Delete and Cut take the whole expression out, whatever part of it is
highlighted, Paste enters an expression before the highlighted one, and both number
the expressions again.
"""

import pytest
from screen import (
    annotation,
    entries,
    highlighted_expression,
    message,
    prompt,
    text_of,
    work_area,
)
from textual import events

from rederive.model.prose import Paragraph, Prose, Run
from rederive.model.session import Session
from rederive.ui.app import (
    COPIED,
    CUT_EXPRESSION,
    CUT_PROSE,
    RederiveApp,
)
from rederive.ui.menu import EXPRESSION_ITEMS, Popup

#: The original's screen size: a work area of twenty rows over the menu band.
SIZE = (80, 25)


@pytest.fixture
def app():
    return RederiveApp()


def put(app, *texts):
    for text in texts:
        app.session.author(text)
    app.place_windows()


def labels(app):
    return [
        f"#{entry.number}: {entry.text}"
        for entry in app.session.entries
        if hasattr(entry, "number")
    ]


def row_of(app, label):
    """The row of the work area's content the label `#n:` is drawn on."""
    return next(
        row for row, line in enumerate(work_area(app)) if line.startswith(f"{label}:")
    )


async def right_click(pilot, app, label, column=5):
    """Right-click the expression labelled `label`, at `column` of its row, once the
    work area is laid out for what it shows."""
    await pilot.pause()
    await pilot.click(app.work_area.content, (column, row_of(app, label)), button=3)


def popup_rows(app):
    return text_of(app.query_one("#popup")).plain.splitlines()


def greyed(app):
    """The words the popup menu shows greyed."""
    style = app.palette.styles["option-disabled"]
    text = text_of(app.query_one("#popup"))
    return [
        text.plain[span.start : span.end].split()[0]
        for span in text.spans
        if span.style == style
    ]


def highlighted_word(app):
    style = app.palette.styles["option-highlight"]
    text = text_of(app.query_one("#popup"))
    found = [
        text.plain[span.start : span.end].split()[0]
        for span in text.spans
        if span.style == style
    ]
    return found[0] if found else None


# -- the model -----------------------------------------------------------------


def test_the_highlight_passes_over_greyed_words_and_the_rule():
    popup = Popup(EXPRESSION_ITEMS, frozenset({"Delete", "Copy"}), (0, 0))
    assert popup.word == "Delete"
    popup.move(1)
    assert popup.word == "Copy"
    popup.move(1)
    assert popup.word == "Delete"
    popup.move(-1)
    assert popup.word == "Copy"
    assert popup.picked("d") == "Delete"
    assert popup.picked("e") is None


# -- opening and closing -------------------------------------------------------


async def test_a_right_click_highlights_the_expression_and_opens_the_menu(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x + 1", "y")
        await right_click(pilot, app, "#1")
        assert highlighted_expression(app) == "x + 1"
        assert popup_rows(app) == [
            " Edit         F2 ",
            " Delete      Del ",
            "─────────────────",
            " Cut      Ctrl-X ",
            " Copy     Ctrl-C ",
            " Paste    Ctrl-V ",
        ]
        # Nothing has been copied, so there is nothing to paste.
        assert greyed(app) == ["Paste"]
        assert highlighted_word(app) == "Edit"
        # It opens at the pointer.
        popup = app.query_one("#popup")
        assert popup.region.y == app.work_area.content.region.y + row_of(app, "#1")


async def test_the_menu_stays_on_screen_at_an_edge(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x" + " + x" * 18)
        await right_click(pilot, app, "#1", column=70)
        region = app.query_one("#popup").region
        assert region.right <= SIZE[0] and region.bottom <= SIZE[1]


async def test_paste_is_offered_once_something_is_copied(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.copy_to_clipboard("y")
        await right_click(pilot, app, "#1")
        assert greyed(app) == []


async def test_prose_can_be_deleted_and_edited(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.session._note(Prose((Paragraph((Run("Some text"),)),)))
        app.place_windows()
        row = next(row for row, line in enumerate(work_area(app)) if "Some" in line)
        await pilot.pause()
        await pilot.click(app.work_area.content, (4, row), button=3)
        assert app.mode == "popup"
        assert greyed(app) == ["Paste"]
        assert highlighted_word(app) == "Edit"
        await pilot.press("enter")
        assert prompt(app) == ("EDIT text:", "Some text")


async def test_escape_and_a_click_elsewhere_close_the_menu(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        await right_click(pilot, app, "#1")
        await pilot.press("escape")
        assert app.mode == "menu" and not app.query_one("#popup").display
        await right_click(pilot, app, "#1")
        await pilot.click(app.work_area.content, (40, 0))
        assert app.mode == "menu" and not app.query_one("#popup").display
        assert entries(app) == ["x"]


async def test_a_right_click_off_an_expression_or_away_from_the_menu_does_nothing(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await pilot.click(app.work_area.content, (40, 0), button=3)
        assert app.mode == "menu"
        # Not even as a left click would: the highlight stays on #2.
        await pilot.press("a")
        await right_click(pilot, app, "#1")
        assert app.mode == "author"
        assert highlighted_expression(app) == "y"


async def test_a_right_click_on_a_menu_word_does_not_invoke_it(app):
    async with app.run_test(size=SIZE) as pilot:
        await pilot.click("#menu", (10, 0), button=3)
        assert app.mode == "menu"
        assert message(app) == "Enter option"


# -- choosing ------------------------------------------------------------------


async def test_the_arrows_and_enter_choose_skipping_greyed_words(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await right_click(pilot, app, "#1")
        await pilot.press("up")
        # Past greyed Paste, round to Copy.
        assert highlighted_word(app) == "Copy"
        await pilot.press("up", "up")
        assert highlighted_word(app) == "Delete"
        await pilot.press("enter")
        assert labels(app) == ["#1: y"]


async def test_a_letter_chooses_its_word(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await right_click(pilot, app, "#1")
        await pilot.press("c")
        assert app.clipboard == "x"
        assert message(app) == COPIED
        assert app.mode == "menu"


async def test_a_click_chooses_a_word_and_the_pointer_highlights_one(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await right_click(pilot, app, "#1")
        popup = app.query_one("#popup")
        await pilot.hover(popup, (3, 5))
        assert highlighted_word(app) == "Copy"
        # The rule and a greyed word do nothing.
        await pilot.click(popup, (3, 3))
        await pilot.click(popup, (3, 6))
        assert app.mode == "popup"
        await pilot.click(popup, (3, 2))
        assert labels(app) == ["#1: y"]


async def test_edit_opens_the_edit_line(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x + 1", "y")
        await right_click(pilot, app, "#1")
        await pilot.press("e")
        assert prompt(app) == ("EDIT expression:", "x + 1")


async def test_delete_takes_the_whole_expression_and_renumbers(app):
    """However little of it is highlighted, as Derive 6 does."""
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a + b", "x + 1", "y")
        await pilot.press("up")
        await pilot.press("right")
        assert highlighted_expression(app) == "x"
        await right_click(pilot, app, "#2")
        await pilot.press("d")
        assert labels(app) == ["#1: a + b", "#2: y"]
        assert highlighted_expression(app) == "y"


async def test_cut_copies_what_it_takes_out(app):
    """The whole expression, as Delete takes it out, not just the part highlighted."""
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x + 1", "y")
        await pilot.press("up", "right")
        assert highlighted_expression(app) == "x"
        await pilot.press("ctrl+x")
        assert app.clipboard == "x + 1"
        assert labels(app) == ["#1: y"]
        assert message(app) == CUT_EXPRESSION


async def test_paste_enters_before_the_highlighted_expression_and_renumbers(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await pilot.press("s", "enter")
        assert annotation(app) == "Simp(#2)"
        app.copy_to_clipboard("z^2")
        await right_click(pilot, app, "#1")
        await pilot.press("p")
        assert labels(app) == ["#1: z^2", "#2: x", "#3: y", "#4: y"]
        assert highlighted_expression(app) == " 2\nz"
        assert annotation(app) == "User"
        # The annotation naming #2 names it under its new label.
        assert app.session.entries[3].annotation == "Simp(#3)"


# -- the keys at the command menu ----------------------------------------------


async def test_delete_at_the_command_menu_removes_the_highlighted_expression(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("up", "delete")
        assert labels(app) == ["#1: x", "#2: z"]


async def test_ctrl_x_at_the_command_menu_cuts_the_highlighted_expression(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await pilot.press("ctrl+x")
        assert app.clipboard == "y"
        assert labels(app) == ["#1: x"]


async def test_ctrl_x_cuts_prose_too(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.session._note(Prose((Paragraph((Run("Some text"),)),)))
        app.place_windows()
        await pilot.press("ctrl+x")
        assert app.clipboard == '"Some text"'
        assert message(app) == CUT_PROSE
        assert labels(app) == ["#1: x"]


async def test_ctrl_v_at_the_command_menu_enters_the_clipboard(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        app.copy_to_clipboard("2 (3)")
        await pilot.press("ctrl+v")
        assert labels(app) == ["#1: x", "#2: 2*3", "#3: y"]
        assert highlighted_expression(app) == "2·3"


async def test_ctrl_v_with_nothing_highlighted_enters_at_the_end(app):
    async with app.run_test(size=SIZE) as pilot:
        app.copy_to_clipboard("x")
        await pilot.press("ctrl+v")
        assert labels(app) == ["#1: x"]


async def test_a_paste_that_does_not_read_enters_nothing(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.copy_to_clipboard("2 +* 3")
        await pilot.press("ctrl+v")
        assert labels(app) == ["#1: x"]
        assert message(app).startswith("Syntax error")


async def test_a_paste_with_an_equals_enters_its_value(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.copy_to_clipboard("2^3=")
        await pilot.press("ctrl+v")
        assert labels(app) == ["#1: 2^3 = 8", "#2: x"]


async def test_the_terminals_paste_at_the_command_menu_enters_the_text(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.post_message(events.Paste("y + 1"))
        await pilot.pause()
        assert labels(app) == ["#1: y + 1", "#2: x"]


async def test_the_keys_keep_their_meaning_on_a_line(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x")
        app.copy_to_clipboard("y")
        await pilot.press("a", "ctrl+v")
        assert prompt(app) == ("AUTHOR expression:", "y")
        await pilot.press("shift+left", "ctrl+x")
        assert prompt(app) == ("AUTHOR expression:", "")
        await pilot.press("escape")
        assert labels(app) == ["#1: x"]


# -- undoing -------------------------------------------------------------------


async def test_delete_cut_and_paste_are_each_undone_in_one_step(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("up", "delete")
        assert labels(app) == ["#1: x", "#2: z"]
        await pilot.press("ctrl+z")
        assert labels(app) == ["#1: x", "#2: y", "#3: z"]
        assert message(app) == "Undid Delete"
        await pilot.press("ctrl+x")
        await pilot.press("ctrl+z")
        assert labels(app) == ["#1: x", "#2: y", "#3: z"]
        assert message(app) == "Undid Cut"
        app.copy_to_clipboard("w")
        await pilot.press("ctrl+v", "ctrl+z")
        assert labels(app) == ["#1: x", "#2: y", "#3: z"]
        assert message(app) == "Undid Paste"


async def test_unremove_puts_a_deleted_expression_back_in_sequence(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("up", "delete")
        assert labels(app) == ["#1: x", "#2: z"]
        # Unremove asks where, offering the highlighted #2.
        await pilot.press("u", "enter")
        assert labels(app) == ["#1: x", "#2: y", "#3: z"]


def test_remove_keeps_the_labels_and_unremove_after_it_too():
    """The Remove command leaves the numbering alone, as DOS Derive does."""
    session = Session()
    for text in ("x", "y", "z"):
        session.author(text)
    session.remove(2, 2)
    session.unremove()
    assert [entry.number for entry in session.entries] == [1, 3, 2]
