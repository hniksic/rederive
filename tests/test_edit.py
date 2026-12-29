"""Editing an expression in place, as Derive 6 for Windows does: the session's edit, and
F2 and the edit line in the app. Editing text is tested with the rest of text, in
`test_notes`.

As in Derive 6, the edited entry keeps its label and its place and becomes the user's,
annotated `User`; only a highlighted part is replaced when one is; and an edited line
is entered as if typed at that moment, the lines after it left as they are.
"""

import pytest
from rich.style import Style
from screen import (
    annotation,
    content,
    entries,
    highlighted_expression,
    line,
    message,
    prompt,
    styled,
    work_area,
)

from rederive.model.prose import Paragraph, Prose, Run
from rederive.model.session import (
    NOTHING_TO_EDIT,
    EditingText,
    Session,
    Uneditable,
)
from rederive.model.undo import History
from rederive.syntax import DeriveSyntaxError
from rederive.ui.app import RederiveApp


@pytest.fixture
def session():
    return Session()


def labels(session):
    """Each entry's label and text, as the work area shows them."""
    return [f"#{entry.number}: {entry.text}" for entry in session.entries]


def authored(session, *texts):
    for text in texts:
        session.author(text)
    return session


def editing(session, number, *moves):
    """Start editing entry `number`, after moving the highlight into it by `moves`."""
    session.select_entry(session._index_of(number))
    for move in moves:
        assert getattr(session, f"move_{move}")()
    return session.start_edit()


# -- the session ---------------------------------------------------------------


def test_an_edit_replaces_the_entry_under_its_label(session):
    authored(session, "x + 1", "y")
    edit = editing(session, 1)
    assert edit.text == "x + 1"
    entry = session.edit(edit, "x^2 (x + 1)")
    assert labels(session) == ["#1: x^2*(x + 1)", "#2: y"]
    assert entry.number == 1 and entry.annotation == "User"
    # The edited entry is selected, as an authored one is.
    assert session.selected_entry is entry and session.route == ()


async def test_an_edited_answer_becomes_the_users(session):
    authored(session, "2 + 3")
    await session.simplify("#1")
    assert session.entries[1].annotation == "Simp(#1)"
    session.edit(editing(session, 2), "7")
    assert labels(session) == ["#1: 2 + 3", "#2: 7"]
    assert session.entries[1].annotation == "User"
    assert session.entries[1].centered


def test_only_the_highlighted_part_is_replaced(session):
    """Unlike Substitute, which replaces every occurrence, the edit replaces the one
    highlighted."""
    authored(session, "x + x")
    edit = editing(session, 1, "right", "right")
    assert edit.text == "x"
    session.edit(edit, "y - 1")
    # Parenthesized only where the meaning requires it.
    assert labels(session) == ["#1: x + (y - 1)"]


def test_a_part_needs_no_parentheses_where_its_place_has_them(session):
    authored(session, "2 (8 + 7) / 3^2")
    edit = editing(session, 1, "right", "right")
    assert edit.text == "3^2"
    session.edit(edit, "10")
    assert labels(session) == ["#1: 2*(8 + 7)/10"]


def test_an_edited_definition_is_made_again_and_later_lines_are_left(session):
    """Derive 6 enters the edited line as if typed now: what is authored afterwards
    sees the new value, and nothing after the line is computed again, as with Remove."""
    authored(session, "a := 3", "a + 1")
    session.edit(editing(session, 1), "a := 5")
    assert labels(session) == ["#1: a := 5", "#2: a + 1"]
    assert session.assignments["a"].value == "5"


async def test_an_answer_before_the_edit_stands_and_one_after_it_sees_it(session):
    authored(session, "a := 3", "a + 1")
    await session.simplify("#2")
    session.edit(editing(session, 1), "a := 5")
    await session.simplify("#2")
    assert [entry.text for entry in session.entries][2:] == ["4", "6"]


def test_an_edited_function_definition_takes_effect(session):
    authored(session, "f(x) := x^2")
    session.edit(editing(session, 1, "right", "right"), "x^3")
    assert labels(session) == ["#1: f(x) := x^3"]
    assert session.functions["f"].body.children[1].value == "3"


def test_the_head_of_a_definition_is_edited_with_the_definition(session):
    authored(session, "f(x, y) := x^2")
    edit = editing(session, 1, "right")
    assert edit.text == "f(x, y) := x^2"
    session.edit(edit, "g(x, y) := x^2")
    assert labels(session) == ["#1: g(x, y) := x^2"]


def test_a_part_that_takes_no_parentheses_is_spliced_bare(session):
    authored(session, "x :epsilon Real (0, inf)")
    edit = editing(session, 1, "right", "right")
    assert edit.text == "(0, inf)"
    session.edit(edit, "[0, 5]")
    assert labels(session) == ["#1: x :epsilon Real [0, 5]"]


def test_a_line_that_does_not_read_changes_nothing(session):
    authored(session, "x + y")
    edit = editing(session, 1)
    with pytest.raises(DeriveSyntaxError) as raised:
        session.edit(edit, "x +")
    assert raised.value.offset == 3
    assert labels(session) == ["#1: x + y"]


def test_a_part_that_does_not_read_is_refused_where_it_stops(session):
    """The offset is in the line typed, not in the entry it is spliced into."""
    authored(session, "a*b + c*d")
    edit = editing(session, 1, "right", "right")
    assert edit.text == "c*d"
    with pytest.raises(DeriveSyntaxError) as raised:
        session.edit(edit, "c*)")
    assert raised.value.offset == 2
    assert labels(session) == ["#1: a*b + c*d"]


async def test_the_text_offered_entered_again_changes_nothing(session):
    """An entry shown in decimals keeps its exact value, which the decimals shown
    would lose."""
    authored(session, "Notation := Decimal", "1/3")
    answer = await session.simplify("#2")
    assert answer.exact is not None
    edit = editing(session, 3)
    assert session.edit(edit, edit.text) is None
    assert session.entries[2] is answer
    # Spelled differently, it still reads as the same expression.
    assert session.edit(edit, " " + edit.text) is None
    assert session.entries[2] is answer


async def test_a_changed_entry_is_what_was_typed(session):
    authored(session, "Notation := Decimal", "1/3")
    await session.simplify("#2")
    edited = session.edit(editing(session, 3), "0.5")
    assert edited.exact is None and edited.annotation == "User"


async def test_simplified_the_edit_replaces_the_entry_by_the_answer(session):
    authored(session, "a := 3", "a + 1")
    edited = await session.edit_simplified(editing(session, 1), "a := 2 + 3")
    assert labels(session) == ["#1: a := 5", "#2: a + 1"]
    assert edited.annotation == "User"
    assert not edited.centered
    assert session.assignments["a"].value == "5"


async def test_simplified_a_part_is_put_in_its_place(session):
    authored(session, "x*(1 + 1)")
    await session.edit_simplified(editing(session, 1, "right", "right"), "2 + 3")
    assert labels(session) == ["#1: x*5"]


async def test_unchanged_simplified_simplifies_in_place(session):
    authored(session, "2 + 3", "y")
    await session.edit_simplified(editing(session, 1), "2 + 3")
    assert labels(session) == ["#1: 5", "#2: y"]


async def test_a_trailing_equals_puts_the_value_beside_the_edited_line(session):
    authored(session, "x")
    await session.edit_shown(editing(session, 1), "2^3=")
    assert labels(session) == ["#1: 2^3 = 8"]


def test_the_edit_replaces_its_target_wherever_the_highlight_went(session):
    authored(session, "x", "y")
    edit = editing(session, 1)
    session.select_entry(1)
    session.edit(edit, "z")
    assert labels(session) == ["#1: z", "#2: y"]


def test_an_edit_is_one_step_to_undo(session):
    history = History()
    authored(session, "x + 1")
    history.begin(session, "Edit")
    session.edit(editing(session, 1), "x + 2")
    assert history.undo().description == "Edit"
    assert labels(session) == ["#1: x + 1"]


def test_an_edit_that_changes_nothing_is_no_step(session):
    history = History()
    authored(session, "x + 1")
    history.begin(session, "Edit")
    edit = editing(session, 1)
    session.edit(edit, edit.text)
    history.settle()
    assert history.undo() is None


def test_nothing_highlighted_is_not_edited_and_prose_is_edited_whole(session):
    with pytest.raises(Uneditable, match=NOTHING_TO_EDIT):
        session.start_edit()
    note = session._note(Prose((Paragraph((Run("Some text"),)),)))
    assert session.start_edit() == EditingText(note)


# -- reading the entry as it was entered ---------------------------------------
#
# An entry's text is read under the parse state of the moment, which the lines since
# may have changed; edited, or spliced into, it must read as the entry it is.


def test_a_name_of_several_letters_from_word_mode_stays_one_name(session):
    authored(session, "InputMode := Word", "foo*bar", "InputMode := Character")
    edit = editing(session, 2)
    assert edit.text == "foo*bar"
    # Entered as offered, nothing changes, rather than six letters.
    assert session.edit(edit, edit.text) is None
    # What is typed is read in Character mode, the entry's own names whole.
    session.edit(edit, "foo*bar + xy")
    assert labels(session)[1] == "#2: foo*bar + x*y"


def test_a_part_of_an_entry_from_word_mode_is_spliced_as_it_reads(session):
    authored(session, "InputMode := Word", "foo*bar + 1", "InputMode := Character")
    session.edit(editing(session, 2, "right", "right"), "2")
    assert labels(session)[1] == "#2: foo*bar + 2"
    assert [name.value for name in session.entries[1].node.children[0].children] == [
        "foo",
        "bar",
    ]


async def test_a_part_simplified_in_an_entry_from_word_mode_keeps_its_names(session):
    authored(session, "InputMode := Word", "foo*bar + 2*3", "InputMode := Character")
    session.select_entry(1)
    session.move_right()
    session.move_right()
    answer = await session.simplify("#2")
    assert answer.text == "foo*bar + 6"
    assert answer.node.children[0].children[0].value == "foo"


def test_names_distinct_by_case_stay_distinct(session):
    authored(session, "CaseMode := Sensitive", "R + r", "CaseMode := Insensitive")
    edit = editing(session, 2)
    assert session.edit(edit, edit.text) is None
    session.edit(edit, "R + r + 1")
    assert [child.value for child in session.entries[1].node.children][:2] == [
        "R",
        "r",
    ]


def test_a_function_cleared_since_is_still_called(session):
    authored(session, "F(x) := x^2", "F(3)")
    session.clear_functions()
    edit = editing(session, 2)
    assert session.edit(edit, edit.text) is None


def test_a_numeral_of_another_input_base_is_not_offered(session):
    """No spelling reads `0FF` as 255 in base ten, so the edit is refused rather than
    offer another number."""
    authored(session, "InputBase := 16", "0FF + x", "InputBase := 0A")
    with pytest.raises(Uneditable, match="#2"):
        editing(session, 2)


# -- the app -------------------------------------------------------------------


@pytest.fixture
def app():
    return RederiveApp()


def put(app, *texts):
    for text in texts:
        app.session.author(text)
    app.place_windows()


def inked(app, highlighted=False):
    """The style of an edit's target, under the highlight if `highlighted`."""
    return Style.parse(app.palette.edit_inks()[highlighted])


async def test_f2_puts_the_highlighted_expression_on_the_edit_line(app):
    async with app.run_test() as pilot:
        put(app, "x + 1", "y")
        await pilot.press("up", "f2")
        assert prompt(app) == ("EDIT expression:", "x + 1")
        assert message(app) == "Editing expression #1; press Esc to cancel"
        assert styled(content(app), inked(app, highlighted=True)) == ["x + 1"]
        await pilot.press("ctrl+u", *"z^2", "enter")
        assert work_area(app) == ["      2", "#1:  z", "", "#2:  y"]
        assert annotation(app) == "User"
        assert message(app) == "Enter option"
        assert styled(content(app), inked(app)) == []


async def test_f2_on_a_part_edits_the_part(app):
    async with app.run_test() as pilot:
        put(app, "a + b + c")
        await pilot.press("right", "right", "f2")
        assert prompt(app) == ("EDIT expression:", "b")
        await pilot.press("backspace", *"x - y", "enter")
        assert entries(app) == ["a + (x - y) + c"]


async def test_the_edited_part_shows_under_a_highlight_around_it(app):
    """Its own ink marks the part where the highlight covers more than the part."""
    async with app.run_test() as pilot:
        put(app, "a/(b + c)")
        await pilot.press("right", "right", "f2")
        assert prompt(app) == ("EDIT expression:", "b + c")
        # A click on the label widens the highlight to the whole entry.
        app.session.select_entry(0)
        app.refresh_screen()
        await pilot.pause()
        assert highlighted_expression(app) == "   a\n───────\n b + c"
        assert styled(content(app), inked(app, highlighted=True)) == ["b + c"]


async def test_ctrl_enter_puts_the_simplified_line_in_place(app):
    async with app.run_test() as pilot:
        put(app, "x", "y")
        await pilot.press("up", "f2", "ctrl+u", *"2+3", "ctrl+j")
        assert entries(app) == ["5", "y"]
        assert annotation(app) == "User"
        assert message(app).startswith("Compute time:")


async def test_a_line_that_does_not_read_stays_up_to_be_corrected(app):
    async with app.run_test() as pilot:
        put(app, "x")
        await pilot.press("f2", *"+)", "enter")
        assert message(app).startswith("Syntax error")
        assert prompt(app) == ("EDIT expression:", "x+)")
        assert line(app).cursor_position == 2
        await pilot.press("delete", *"1", "enter")
        assert entries(app) == ["x + 1"]
        assert message(app) == "Enter option"


async def test_escape_leaves_the_expression_as_it_was(app):
    async with app.run_test() as pilot:
        put(app, "x")
        await pilot.press("f2", *"+1", "escape")
        assert entries(app) == ["x"]
        assert message(app) == "Enter option"
        assert styled(content(app), inked(app)) == []
        # Nothing changed, so there is nothing to undo.
        await pilot.press("ctrl+z")
        assert message(app) == "Nothing to undo"


async def test_an_edit_is_undone_in_one_step(app):
    async with app.run_test() as pilot:
        put(app, "x")
        await pilot.press("f2", *"+1", "enter")
        assert entries(app) == ["x + 1"]
        await pilot.press("ctrl+z")
        assert entries(app) == ["x"]
        assert message(app) == "Undid Edit"


async def test_the_highlight_moves_on_while_the_target_stays_marked(app):
    """The highlight finds text to copy onto the line, and Enter still replaces what
    the edit started on."""
    async with app.run_test() as pilot:
        put(app, "x + 1", "y^2")
        await pilot.press("up", "f2", "ctrl+u")
        await pilot.press("ctrl+down")
        assert highlighted_expression(app) == " 2\ny"
        assert styled(content(app), inked(app)) == ["x + 1"]
        await pilot.press("f3", "enter")
        assert entries(app) == ["y^2", "y^2"]


async def test_prose_is_edited_on_the_line_as_text(app):
    async with app.run_test() as pilot:
        app.session._note(Prose((Paragraph((Run("Some text"),)),)))
        app.place_windows()
        await pilot.press("f2")
        assert prompt(app) == ("EDIT text:", "Some text")


async def test_f2_edits_where_ctrl_f2_flips_the_overlays(app):
    async with app.run_test() as pilot:
        put(app, "x")
        await pilot.press("w", "o")
        assert work_area(app) == []
        await pilot.press("f2")
        assert message(app) == NOTHING_TO_EDIT
        await pilot.press("ctrl+f2")
        assert work_area(app) == ["#1:  x"]
        await pilot.press("f2")
        assert prompt(app) == ("EDIT expression:", "x")
