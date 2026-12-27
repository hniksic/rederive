"""Highlighting several entries at once, for Delete, Cut, Copy and Paste.

At the command menu, Shift with the keys that move between expressions, Ctrl-A,
Ctrl-click and Shift-click highlight several whole entries; every other command still
acts on one, the cursor. What Ctrl-C copies is plain text, an entry after another with
a blank row between them, which Ctrl-V reads back as the entries it was, wherever it was
copied from.
"""

import pytest
from screen import (
    content,
    entries,
    highlighted_rows,
    message,
    prompt,
    work_area,
)
from textual import events

from rederive.model import worksheet
from rederive.model.expr import Kind
from rederive.model.prose import Paragraph, Prose, Run
from rederive.model.session import Entry, Note, Session
from rederive.syntax import DeriveSyntaxError
from rederive.ui.app import (
    COPIED,
    COPIED_ENTRIES,
    CUT_ENTRIES,
    RederiveApp,
)

#: The original's screen size: a work area of twenty rows over the menu band.
SIZE = (80, 25)


@pytest.fixture
def session():
    session = Session()
    for text in ("a", "b", "c", "d", "e"):
        session.author(text)
    return session


@pytest.fixture
def app():
    return RederiveApp()


def note(*paragraphs):
    return Prose(tuple(Paragraph((Run(text),)) for text in paragraphs))


def shown(session):
    """Each entry as `#n: text`, and prose as its paragraphs joined by `|`."""
    return [
        "|".join(paragraph.text for paragraph in entry.prose.paragraphs)
        if isinstance(entry, Note)
        else f"#{entry.number}: {entry.text}"
        for entry in session.entries
    ]


def put(app, *texts):
    for text in texts:
        app.session.author(text)
    app.place_windows()


# -- the model: highlighting -----------------------------------------------------


def test_shift_extends_from_an_anchor_to_the_cursor(session):
    assert session.extend(session.move_up)
    assert session.extend(session.move_up)
    assert session.selected == 2
    assert session.selection == [2, 3, 4]
    # Back the other way, the range shrinks towards the anchor and passes it.
    session.extend(session.move_down)
    session.extend(session.move_down)
    session.extend(session.move_down)
    assert session.selection == [4]
    assert session.selected == 4
    session.move_first_entry()
    session.extend(session.move_down)
    assert session.selection == [0, 1]


def test_an_ordinary_move_highlights_one_entry_again(session):
    session.extend(session.move_up)
    session.move_up()
    assert session.selection == [2]
    assert session.anchor is None
    session.select_all()
    session.author("f")
    assert session.selection == [5]
    session.author("x + 1")
    session.select_all()
    # Stepping into the cursor's expression highlights a part of that one alone.
    assert session.move_right()
    assert session.selection == [6]


def test_extending_from_a_part_first_widens_it_to_its_entry():
    session = Session()
    for text in ("x + 1", "y + 2"):
        session.author(text)
    session.move_right()
    assert session.route
    session.extend(session.move_up)
    assert session.route == ()
    assert session.selection == [0, 1]


def test_shift_after_toggling_replaces_the_picked_entries_by_a_range(session):
    session.select_entry(0)
    session.toggle(2)
    session.toggle(4)
    assert session.selection == [0, 2, 4]
    session.extend(session.move_up)
    # The anchor is the entry toggled last, 4; the cursor went to 3.
    assert session.selection == [3, 4]


def test_toggle_adds_an_entry_as_the_cursor_and_takes_one_out(session):
    session.select_entry(0)
    assert session.toggle(2)
    assert (session.selected, session.anchor, session.selection) == (2, 2, [0, 2])
    assert session.toggle(3)
    assert session.selection == [0, 2, 3]
    # Taking out an entry that isn't the cursor leaves the cursor.
    assert session.toggle(2)
    assert (session.selected, session.selection) == (3, [0, 3])
    # Taking out the cursor's moves it to the nearest entry still highlighted.
    assert session.toggle(3)
    assert (session.selected, session.selection) == (0, [0])
    # The only one highlighted stays.
    assert not session.toggle(0)
    assert session.selection == [0]


def test_the_cursor_taken_out_goes_below_on_a_tie(session):
    session.select_entry(1)
    session.toggle(3)
    session.toggle(2)
    session.toggle(2)
    assert session.selected == 3


def test_extend_to_highlights_up_to_the_entry_clicked(session):
    session.select_entry(1)
    assert session.extend_to(3)
    assert (session.selected, session.selection) == (3, [1, 2, 3])
    assert session.extend_to(0)
    assert (session.selected, session.selection) == (0, [0, 1])


def test_select_all_leaves_the_cursor(session):
    session.select_entry(2)
    assert session.select_all()
    assert session.selected == 2
    assert session.selection == [0, 1, 2, 3, 4]
    assert not session.select_all()


def test_an_undo_puts_back_the_entries_highlighted_and_ignores_them(session):
    session.extend(session.move_up)
    before = session.snapshot()
    session.move_up()
    assert session.snapshot().same(before)
    session.return_to(before)
    assert session.selection == [3, 4]
    assert session.anchor == 4
    other = session.copy()
    assert other.selection == [3, 4]


# -- the model: deleting and copying ---------------------------------------------


def test_delete_takes_out_every_highlighted_entry_as_one_block(session):
    session.select_entry(0)
    session.toggle(2)
    session.toggle(4)
    assert session.delete_highlighted() == 3
    assert shown(session) == ["#1: b", "#2: d"]
    assert session.selection == [0]
    session.select_entry(1)
    session.unremove_highlighted()
    assert shown(session) == ["#1: b", "#2: a", "#3: c", "#4: e", "#5: d"]


def test_copied_entries_are_separated_by_a_blank_row():
    session = Session()
    for text in ("x^2 + 1", "SIN(x)/x", "[a, b, c]"):
        session.author(text)
    session.select_all()
    assert session.copied() == "x^2 + 1\n\nSIN(x)/x\n\n[a, b, c]"


def test_prose_is_copied_as_a_math_file_writes_it(session):
    session._note(note("One", "", "Two"))
    session.toggle(4)
    assert session.copied() == 'e\n\n"One"\n""\n"Two"'


def test_a_part_of_one_expression_is_copied_alone():
    session = Session()
    session.author("x + y")
    session.move_right()
    assert session.copied() == "x"


# -- the model: what a paste reads -----------------------------------------------


#: A note, a program, two expressions and a note of two paragraphs, as Ctrl-C copies
#: them.
COPIED_BLOCK = """\
"The <b>Collatz</b> function counts the steps to reach 1."

COLLATZ(n, k := 0) :=
  LOOP(
    IF(n = 1,
      RETURN(k)),
    n := IF(EVEN?(n), n/2, 3*n + 1),
    k :+ 1)

COLLATZ(27)

VECTOR(COLLATZ(n), n, 1, 10)

"It is not known whether the loop ends for every n."
"No counterexample has been found."\
"""


def test_paste_reads_each_row_at_the_left_edge_as_an_entry():
    session = Session()
    assert session.paste_items("x^2 + 1\n\nSIN(x)/x\n\n[a, b, c]") == [
        "x^2 + 1",
        "SIN(x)/x",
        "[a, b, c]",
    ]


def test_paste_reads_prose_programs_and_expressions_apart():
    items = Session().paste_items(COPIED_BLOCK)
    assert [type(item).__name__ for item in items] == [
        "Prose",
        "str",
        "str",
        "str",
        "Prose",
    ]
    assert items[1].startswith("COLLATZ(n, k := 0) :=\n  LOOP(")
    assert items[1].endswith("k :+ 1)")
    assert [paragraph.text for paragraph in items[4].paragraphs] == [
        "It is not known whether the loop ends for every n.",
        "No counterexample has been found.",
    ]


def test_an_unfinished_row_continues_on_the_next():
    assert Session().paste_items("x +\ny\n2 a") == ["x +\ny", "2 a"]


def test_a_blank_row_ends_a_text_and_means_nothing_else():
    items = Session().paste_items('"One"\n\n"Two"\nx +\n\ny')
    assert [paragraph.text for paragraph in items[0].paragraphs] == ["One"]
    assert [paragraph.text for paragraph in items[1].paragraphs] == ["Two"]
    assert items[2:] == ["x +\ny"]


def test_indentation_common_to_every_row_does_not_count():
    assert Session().paste_items("    x\n\n    y\n      + 1") == ["x", "y\n  + 1"]


# -- the model: pasting ----------------------------------------------------------


def test_paste_enters_before_the_first_highlighted_entry_and_highlights_it(session):
    session.select_entry(3)
    session.toggle(1)
    pasted = session.paste("x\n\ny")
    assert shown(session) == [
        "#1: a",
        "#2: x",
        "#3: y",
        "#4: b",
        "#5: c",
        "#6: d",
        "#7: e",
    ]
    assert [entry.text for entry in pasted] == ["x", "y"]
    assert session.selection == [1, 2]
    assert session.selected == 2


def test_a_copied_block_pastes_back_as_it_was():
    session = Session()
    pasted = session.paste(COPIED_BLOCK)
    assert [type(item) for item in pasted] == [Note, Entry, Entry, Entry, Note]
    assert session.copied() == COPIED_BLOCK
    assert "COLLATZ" in session.functions


def test_a_paste_that_does_not_read_enters_nothing_and_defines_nothing(session):
    session.select_entry(1)
    before = shown(session)
    with pytest.raises(DeriveSyntaxError):
        session.paste("p := 5\n\nf(x) := x^2\n\n2 +* 3")
    assert shown(session) == before
    assert "p" not in session.assignments
    assert "f" not in session.functions
    assert session.selection == [1]


def test_a_paste_reads_a_run_of_letters_as_one_name(session):
    """What Rederive copies writes every product out, so a paste is read in Word mode
    whatever the session's, as a file is: `COLLATZ` is one name, not seven letters.
    Without its definition it is a variable, as in a file; with it, a call."""
    assert session.settings["InputMode"] == "Character"
    (pasted,) = session.paste("COLLATZ(27)")
    assert pasted.text == "collatz*27"
    assert session.settings["InputMode"] == "Character"
    pasted = session.paste("COLLATZ(n) := n + 1\n\nCOLLATZ(27)")
    assert pasted[1].text == "COLLATZ(27)"
    assert pasted[1].node.kind is Kind.CALL
    assert session.settings["InputMode"] == "Character"
    assert session.author("ab").text == "a*b"


def test_a_name_copied_in_word_mode_pastes_as_that_name():
    source = Session()
    source.author("InputMode := Word")
    source.author("speed * time")
    assert source.copied() == "speed*time"
    target = Session()
    target.author("x")
    target.paste(source.copied())
    assert target.entries[0].text == "speed*time"
    assert len(target.entries[0].node.children) == 2
    assert target.settings["InputMode"] == "Character"


def test_after_a_failed_paste_the_session_reads_in_its_own_mode(session):
    with pytest.raises(DeriveSyntaxError):
        session.paste("speed\n\n2 +* 3")
    assert session.settings["InputMode"] == "Character"
    assert session.author("ab").text == "a*b"


async def test_after_a_failed_computed_paste_too(session):
    with pytest.raises(DeriveSyntaxError):
        await session.paste_value("speed=\n\n2 +* 3")
    assert session.author("ab").text == "a*b"
    assert [entry.text for entry in session.entries][-1] == "a*b"


def test_a_pasted_input_mode_applies_once_the_paste_is_done(session):
    """As in a file: the assignment sets the session's mode, which applies after the
    paste, not to the entries pasted after it."""
    pasted = session.paste("InputMode := Character\n\nspeed")
    assert pasted[-1].text == "speed"
    assert session.settings["InputMode"] == "Character"
    pasted = session.paste("InputMode := Word\n\nspeed\n\nInputMode := Character")
    assert pasted[1].text == "speed"
    assert session.settings["InputMode"] == "Character"
    session.paste("InputMode := Word")
    assert session.settings["InputMode"] == "Word"
    assert session.author("ab").text == "ab"


async def test_paste_computes_each_value_asked_for(session):
    session.select_entry(0)
    assert session.pastes_values("x\n\n2^3=")
    assert not session.pastes_values("x\n\n2^3")
    await session.paste_value("2^3=\n\nx\n\n3^2=")
    assert shown(session)[:4] == ["#1: 2^3 = 8", "#2: x", "#3: 3^2 = 9", "#4: a"]


# -- the keys --------------------------------------------------------------------


async def test_shift_and_the_arrows_highlight_several_expressions(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("shift+up", "shift+up")
        assert app.session.selection == [0, 1, 2]
        assert highlighted_rows(app) == ["x", "y", "z"]
        await pilot.press("shift+down")
        assert highlighted_rows(app) == ["y", "z"]
        await pilot.press("up")
        assert highlighted_rows(app) == ["x"]


async def test_the_other_shift_keys_and_ctrl_a(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z", "w")
        await pilot.pause()  # Page Up and Page Down use the laid-out height.
        await pilot.press("up", "shift+home")
        assert app.session.selection == [0, 1, 2]
        await pilot.press("shift+end")
        assert app.session.selection == [2, 3]
        await pilot.press("ctrl+shift+home")
        assert app.session.selection == [0, 1, 2]
        await pilot.press("ctrl+shift+end", "shift+pageup")
        assert app.session.selection == [0, 1, 2]
        await pilot.press("home", "shift+pagedown")
        assert app.session.selection == [0, 1, 2, 3]
        await pilot.press("home", "down", "ctrl+a")
        assert app.session.selection == [0, 1, 2, 3]
        assert app.session.selected == 1


async def test_on_the_author_line_the_keys_are_the_lines(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await pilot.press("shift+up")
        assert app.session.selection == [0, 1]
        # A line highlights the cursor's expression alone.
        await pilot.press("a")
        assert app.session.selection == [0]
        await pilot.press("p", "q", "shift+home", "ctrl+x")
        assert prompt(app) == ("AUTHOR expression:", "")
        await pilot.press("r", "s", "ctrl+a", "t", "shift+up")
        assert prompt(app) == ("AUTHOR expression:", "trs")
        assert app.session.selection == [0]


async def test_a_line_about_the_cursors_entry_highlights_it_alone(app):
    """Simplify offers the cursor's label: several highlighted entries would seem to be
    what it acts on."""
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y")
        await pilot.press("ctrl+a", "s")
        assert app.session.selection == [1]


async def test_a_dialog_or_line_about_no_entry_keeps_the_highlight(app):
    """A setting or a file name has nothing to do with which entries are highlighted,
    so the highlight is still there for the command that comes next."""
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("ctrl+a", "o", "p")
        assert app.editor is not None
        assert app.session.selection == [0, 1, 2]
        await pilot.press("escape", "escape", "t", "p", "o")
        assert app.session.selection == [0, 1, 2]
        await pilot.press("escape", "escape", "escape", "t", "s", "d")
        assert prompt(app)[0] == "TRANSFER SAVE DERIVE file:"
        assert app.session.selection == [0, 1, 2]


async def test_delete_removes_them_all_in_one_step(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("shift+up", "delete")
        assert entries(app) == ["x"]
        assert app.session.removed[0].text == "y"
        await pilot.press("ctrl+z")
        assert entries(app) == ["x", "y", "z"]
        assert message(app) == "Undid Delete"


async def test_ctrl_c_copies_them_all(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x^2 + 1", "SIN(x)/x", "[a, b, c]")
        await pilot.press("ctrl+a", "ctrl+c")
        assert app.clipboard == "x^2 + 1\n\nSIN(x)/x\n\n[a, b, c]"
        assert message(app) == COPIED_ENTRIES.format(count=3)
        await pilot.press("up", "ctrl+c")
        assert message(app) == COPIED


async def test_ctrl_x_cuts_them_all_and_ctrl_v_puts_them_back(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a", "b", "c", "d")
        await pilot.press("up", "shift+up")
        await pilot.press("ctrl+x")
        assert app.clipboard == "b\n\nc"
        assert message(app) == CUT_ENTRIES.format(count=2)
        assert entries(app) == ["a", "d"]
        await pilot.press("up", "ctrl+v")
        assert entries(app) == ["b", "c", "a", "d"]
        assert [entry.number for entry in app.session.entries] == [1, 2, 3, 4]
        assert highlighted_rows(app) == ["b", "c"]
        await pilot.press("ctrl+z")
        assert entries(app) == ["a", "d"]
        assert message(app) == "Undid Paste"


async def test_ctrl_v_never_replaces_the_highlighted_entries(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a", "b", "c")
        app.copy_to_clipboard("x")
        await pilot.press("shift+up", "ctrl+v")
        assert entries(app) == ["a", "x", "b", "c"]


async def test_the_terminals_paste_enters_each_entry(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a")
        app.post_message(events.Paste("x +\ny\n2 b"))
        await pilot.pause()
        assert entries(app) == ["x + y", "2*b", "a"]


async def test_with_nothing_highlighted_a_paste_goes_at_the_end(app):
    async with app.run_test(size=SIZE) as pilot:
        app.copy_to_clipboard("x\n\ny")
        await pilot.press("ctrl+v")
        assert entries(app) == ["x", "y"]
        assert app.session.selection == [0, 1]


async def test_a_paste_that_does_not_read_enters_none_of_it(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a")
        app.copy_to_clipboard("p := 5\n\n2 +* 3")
        await pilot.press("ctrl+v")
        assert entries(app) == ["a"]
        assert message(app).startswith("Syntax error")
        assert "p" not in app.session.assignments


async def test_a_pasted_value_asked_for_is_computed(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a")
        app.copy_to_clipboard("2^3=\n\n3^2=")
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert entries(app)[:2] == ["2^3 = 8", "3^2 = 9"]


# -- the mouse -------------------------------------------------------------------


def row_of(app, text):
    return next(row for row, line in enumerate(work_area(app)) if line.endswith(text))


async def click(pilot, app, text, button=1, **modifiers):
    await pilot.pause()
    await pilot.click(content(app), (1, row_of(app, text)), button=button, **modifiers)


async def test_ctrl_click_adds_and_takes_out_an_entry(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await click(pilot, app, "x", control=True)
        assert app.session.selection == [0, 2]
        assert highlighted_rows(app) == ["x", "z"]
        await click(pilot, app, "z", control=True)
        assert app.session.selection == [0]


async def test_shift_click_highlights_up_to_the_entry_clicked(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await click(pilot, app, "x", shift=True)
        assert app.session.selection == [0, 1, 2]
        assert app.session.selected == 0


async def test_ctrl_click_with_a_part_highlighted_is_a_plain_click(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y + 1")
        await pilot.press("right")
        await click(pilot, app, "x", control=True)
        assert app.session.selection == [0]


async def test_under_a_line_a_modified_click_is_a_plain_click(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("a")
        await click(pilot, app, "x", control=True)
        await click(pilot, app, "y", shift=True)
        assert app.session.selection == [1]


async def test_a_right_click_on_the_highlighted_entries_keeps_them(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "x", "y", "z")
        await pilot.press("shift+up")
        await click(pilot, app, "y", button=3)
        assert app.mode == "popup"
        assert app.popup.enabled == frozenset({"Delete", "Cut", "Copy"})
        await pilot.press("c")
        assert app.clipboard == "y\n\nz"
        await click(pilot, app, "x", button=3)
        assert app.session.selection == [0]
        assert "Edit" in app.popup.enabled
        await pilot.press("escape")


# -- Remove and moVe ---------------------------------------------------------------


async def test_remove_and_move_offer_a_highlighted_block(app):
    """The block stays highlighted, since it is what the dialog offers."""
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a", "b", "c", "d")
        await pilot.press("up", "shift+up", "shift+up", "r")
        assert app.editor.values["RemoveFirst"] == 1
        assert app.editor.values["RemoveLast"] == 3
        assert app.session.selection == [0, 1, 2]
        await pilot.press("enter")
        assert entries(app) == ["d"]
        await pilot.press("ctrl+z", "home", "shift+down", "v")
        assert app.editor.values["MoveFirst"] == 1
        assert app.editor.values["MoveLast"] == 2


async def test_a_block_ending_in_prose_is_not_offered(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a", "b")
        app.session._note(note("Some text"))
        app.place_windows()
        await pilot.press("shift+up", "r")
        assert app.editor.values["RemoveFirst"] == 2
        assert app.editor.values["RemoveLast"] == 2


# -- drawing ---------------------------------------------------------------------


async def test_highlighted_prose_is_marked_by_its_bar(app):
    async with app.run_test(size=SIZE) as pilot:
        put(app, "a")
        app.session._note(note("Some text"))
        app.session.author("b")
        app.place_windows()
        await pilot.press("ctrl+a")
        assert work_area(app)[2] == "▌ Some text"
        assert highlighted_rows(app) == ["a", "b"]


def test_a_copied_note_reads_as_a_math_file_reads_it():
    text = note("One", "Two")
    written = "\n".join(record.text for record in worksheet.text_records(text))
    assert [
        paragraph.text for paragraph in Session().paste_items(written)[0].paragraphs
    ] == [
        "One",
        "Two",
    ]
