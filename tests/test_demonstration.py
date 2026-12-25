"""Stepping through a Derive for Windows worksheet as a demonstration, in the model.

A worksheet is built byte by byte (`dfwsheet.Sheet`). The rules are those of
`rederive.model.demonstration`: Derive's saved answers are recomputed where they stood,
and a worksheet without any has its expressions computed by the demonstration's action.
The app's part, driving the steps, is tested in `test_transfer`.
"""

import pytest
from dfwsheet import Sheet, rtf

from rederive.model import dfw, worksheet
from rederive.model.demonstration import (
    Action,
    Computation,
    Computed,
    Defined,
    Pick,
    Recomputed,
    Shown,
    picked_moves,
    worksheet_moves,
)
from rederive.model.prose import Prose, typed_paragraphs
from rederive.model.session import Entry, Note, Session
from rederive.plot.protocol import Camera, Frame
from rederive.syntax import write_expression


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def session():
    return Session()


def begun(session, sheet, action=Action.SIMPLIFY, name="tour.dfw"):
    path = sheet.write(worksheet.Path(name))
    return session.begin_demonstration(path, worksheet.read(path), action)


def texts(session):
    """Each entry's text, and its annotation; prose as its text alone."""
    return [
        entry.prose.text if isinstance(entry, Note) else (entry.text, entry.annotation)
        for entry in session.entries
    ]


async def stepped(session, demo):
    """Make every step, computing each, and return the computations."""
    made = []
    while (computation := session.next_step(demo)) is not None:
        made.append(computation)
        await session.compute_step(demo, computation)
    return made


def read(sheet):
    return dfw.read(sheet.bytes())


# -- which expressions are computed --------------------------------------------------


def test_a_saved_answer_is_recomputed_from_the_expression_it_names():
    """`Simp(#n)` and `Approx(#n)` are Derive's answers; an expression without one, and
    one derived otherwise, is shown as the worksheet has it."""
    sheet = Sheet()
    sheet.text(rtf("Square it:"))
    sheet.expression("F(x):=x^2")
    sheet.expression("F(3)")
    sheet.expression("9", "Simp(#2)")
    sheet.expression("F(1/3)")
    sheet.expression("0.1111111111", "Approx(#4')")
    sheet.expression("F(a)", "Sub(User)")
    sheet.expression("a^2", "Simp(User1)")
    found = read(sheet)
    moves = worksheet_moves(found, lambda text: pytest.fail(text), Action.SIMPLIFY)
    assert moves == (
        found.objects[0],
        Shown("F(x):=x^2", "User", 1),
        Shown("F(3)", "User", 2),
        Recomputed(2, Action.SIMPLIFY, found.objects[3]),
        Shown("F(1/3)", "User", 4),
        Recomputed(4, Action.APPROXIMATE, found.objects[5]),
        Shown("F(a)", "Sub(User)", 6),
        Shown("a^2", "Simp(User1)", 7),
    )


def test_an_answer_derived_from_user_is_of_the_typed_expression_before_it():
    """As in MultipleIntegration.dfw and TaylorODE.dfw: `Simp(User)`, `Simp(User3)`,
    `Approx(User)` and the like each follow the typed expression they are the answers
    of, perhaps after a text. Without one just before it, as at the top of
    NumericIntegration.dfw, such an answer is shown as it is."""
    sheet = Sheet()
    sheet.expression("NINT(x, x, 0, 1)", "Simp(User')")
    sheet.expression("GAMMA(7/2)")
    sheet.text(rtf("to give"))
    sheet.expression("15*SQRT(pi)/8", "Simp(User)")
    sheet.expression("LAPLACIAN(x^2)")
    sheet.expression("2", "Simp(User3)")
    sheet.expression("TAYLOR(x)", "Benutzer")
    sheet.expression("[0.2, 0.24]", "Approx(Benutzer)")
    sheet.text(rtf("Then:"))
    sheet.expression("1", "Simp(User)")
    found = read(sheet)
    moves = worksheet_moves(found, lambda text: pytest.fail(text), Action.SIMPLIFY)
    assert moves == (
        Shown("NINT(x, x, 0, 1)", "Simp(User')", 1),
        Shown("GAMMA(7/2)", "User", 2),
        found.objects[2],
        Recomputed(2, Action.SIMPLIFY, found.objects[3]),
        Shown("LAPLACIAN(x^2)", "User", 4),
        Recomputed(4, Action.SIMPLIFY, found.objects[5]),
        Shown("TAYLOR(x)", "Benutzer", 6),
        Recomputed(6, Action.APPROXIMATE, found.objects[7]),
        found.objects[8],
        Shown("1", "Simp(User)", 8),
    )


def test_an_answer_saved_before_what_it_names_is_no_saved_answer():
    """As in ZTransforms.dfw, whose inputs are annotated as answers of the expressions
    after them; nor is an answer of an expression that is not there, or of itself. Such
    a worksheet has no answer to recompute, and the action computes each expression."""
    sheet = Sheet()
    sheet.expression("ZT(k)", "Simp(#2)")
    sheet.expression("3*z")
    sheet.expression("k", "Simp(#9)")
    sheet.expression("1", "Simp(#4)")
    found = read(sheet)
    moves = worksheet_moves(found, lambda text: True, Action.APPROXIMATE)
    assert moves == (
        Computed("ZT(k)", "", Action.APPROXIMATE, "Simp(#2)", 1),
        Computed("3*z", "", Action.APPROXIMATE, "User", 2),
        Computed("k", "", Action.APPROXIMATE, "Simp(#9)", 3),
        Computed("1", "", Action.APPROXIMATE, "Simp(#4)", 4),
    )


def test_without_saved_answers_what_computes_something_gets_the_action(session):
    """Definitions, declarations, settings and strings are only shown; so is a line
    that does not read."""
    sheet = Sheet()
    sheet.text(rtf("Approximate the following."))
    for line in (
        "F(x):=x^2",
        "a:=3",
        "[b:=1, c:=2]",
        "y :∈ Real",
        "Precision:=Approximate",
        '"a caption"',
        "F(a)",
        "[a, b:=1]",
        "a+",
    ):
        sheet.expression(line)
    demo = begun(session, sheet, Action.APPROXIMATE)
    assert [type(move).__name__ for move in demo.moves] == [
        "Text",
        *["Shown"] * 6,
        "Computed",
        "Computed",
        "Shown",
    ]
    assert {move.action for move in demo.moves if isinstance(move, Computed)} == {
        Action.APPROXIMATE
    }


# -- stepping --------------------------------------------------------------------------


async def test_a_step_ends_with_each_recomputed_answer(session):
    """The state block is restored first; texts and expressions without an answer are
    appended with the next computation, and what follows the last when stepped past
    it. The history is not cleared, so the worksheet's expressions are numbered on."""
    session.author("z")
    sheet = Sheet(state=["F(x):=x^2 + 1"])
    sheet.text(rtf("Evaluate it:"))
    sheet.expression("F(3)")
    sheet.expression("10", "Simp(#1)")
    sheet.text(rtf("Now a third:"))
    sheet.expression("F(1/3)")
    sheet.expression("1.111111111", "Approx(#3)")
    sheet.expression("a:=5")
    sheet.text(rtf("The end."))
    demo = begun(session, sheet)
    assert session.functions["F"]
    computation = session.next_step(demo)
    assert computation == Computation("#2", Action.SIMPLIFY, 2)
    assert demo.comment == ""
    assert texts(session) == [("z", "User"), "Evaluate it:", ("F(3)", "User")]
    await session.compute_step(demo, computation)
    computation = session.next_step(demo)
    assert computation == Computation("#4", Action.APPROXIMATE, 4)
    await session.compute_step(demo, computation)
    assert not demo.ahead and not demo.done
    assert session.next_step(demo) is None
    assert demo.done
    assert texts(session) == [
        ("z", "User"),
        "Evaluate it:",
        ("F(3)", "User"),
        ("10", "Simp(#2)"),
        "Now a third:",
        ("F(1/3)", "User"),
        ("1.111111111", "Approx(#4)"),
        ("a := 5", "User"),
        "The end.",
    ]
    assert not demo.report


async def test_an_answer_derived_from_a_saved_answer_is_derived_from_the_new_one(session):
    sheet = Sheet()
    sheet.expression("1/3 + 1/6")
    sheet.expression("1/2", "Simp(#1)")
    sheet.expression("0.5", "Approx(#2)")
    sheet.expression("t", "Sub(#2)")
    demo = begun(session, sheet)
    assert await stepped(session, demo) == [
        Computation("#1", Action.SIMPLIFY, 2),
        Computation("#2", Action.APPROXIMATE, 3),
    ]
    assert texts(session) == [
        ("1/3 + 1/6", "User"),
        ("1/2", "Simp(#1)"),
        ("0.5", "Approx(#2)"),
        ("t", "Sub(#2)"),
    ]


async def test_a_worksheet_without_answers_is_computed_by_the_action(session):
    sheet = Sheet()
    sheet.text(rtf("Approximate the following."))
    sheet.expression("F(x):=x^2")
    sheet.expression("F(1/3)")
    sheet.expression("F(2)")
    sheet.expression('"done"')
    demo = begun(session, sheet, Action.APPROXIMATE)
    assert await stepped(session, demo) == [
        Computation("#2", Action.APPROXIMATE),
        Computation("#4", Action.APPROXIMATE),
    ]
    assert texts(session)[1:] == [
        ("F(x) := x^2", "User"),
        ("F(1/3)", "User"),
        ("0.1111111111", "Approx(#2)"),
        ("F(2)", "User"),
        ("4", "Approx(#4)"),
        ('"done"', "User"),
    ]


async def test_a_line_that_does_not_read_is_kept_and_computes_nothing(session):
    """Nor is its saved answer recomputed: it is shown as the worksheet has it. The
    report is Load's."""
    sheet = Sheet(state=["G(x):=x+"])
    sheet.expression("2+")
    sheet.expression("2", "Simp(#1)")
    sheet.plot()
    demo = begun(session, sheet)
    assert session.next_step(demo) is None
    assert texts(session) == [('"2+"', "User"), ("2", "Simp(#1)")]
    assert str(demo.report) == (
        "1 line kept as strings (#1); 1 definition not restored (G); 1 plot not loaded"
    )


async def test_a_worksheet_with_nothing_to_compute_is_appended_whole(session):
    sheet = Sheet()
    sheet.text(rtf("Definitions only."))
    sheet.expression("F(x):=x^2")
    demo = begun(session, sheet)
    assert session.next_step(demo) is None
    assert texts(session) == ["Definitions only.", ("F(x) := x^2", "User")]


async def test_answers_named_out_of_order_do_not_stop_the_steps(session):
    """ZTransforms.dfw annotates its inputs as answers of the expressions after them."""
    sheet = Sheet()
    sheet.expression("1+1", "Simp(#4)")
    sheet.expression("2*z")
    sheet.expression("z+z", "Simp(#2)")
    sheet.expression("k")
    demo = begun(session, sheet)
    assert await stepped(session, demo) == [Computation("#2", Action.SIMPLIFY, 3)]
    assert texts(session) == [
        ("1 + 1", "Simp(#4)"),
        ("2*z", "User"),
        ("2*z", "Simp(#2)"),
        ("k", "User"),
    ]


def patterns():
    """A manual with plots in it, whose functions only the state block defines."""
    sheet = Sheet(
        state=["cube(x):=x·square(x)", "Cube(x):=x", "square(x):=x^2", "a:=2"]
    )
    sheet.text(rtf("A long introduction."))
    sheet.expression("a:=2")
    sheet.expression("square(x)")
    sheet.text(rtf("Select: Options>Change Plot Colors (On) and 2D-plot:"))
    sheet.expression("cube(x)+a")
    sheet.expression("2+2")
    sheet.expression("4", "Simp(#4)")
    return sheet


def test_picks_are_shown_in_their_order_after_the_definitions_they_name():
    """Each is computed under its caption, and the text and every other expression are
    left out, a saved answer among them. A definition is shown once, and what the
    worksheet doesn't have is passed over."""
    picks = [
        Pick(3, "A cubic", ("square", "cube")),
        Pick(99, "Nothing", ("a",)),
        Pick(2, "A square", ("square", "nothing")),
        Pick(3),
    ]
    assert picked_moves(read(patterns()), picks, Action.PLOT) == (
        Defined("square(x):=x^2"),
        Defined("cube(x):=x·square(x)"),
        Computed("cube(x)+a", "A cubic", Action.PLOT, "User", 3),
        Computed("square(x)", "A square", Action.PLOT, "User", 2),
        Computed("cube(x)+a", "", Action.PLOT, "User", 3),
    )


def test_a_picks_note_comes_before_the_definitions_it_introduces():
    """As a text of the worksheet, a paragraph per line, in the HTML subset prose is
    typed in. A pick passed over takes its note with it."""
    note = "<b>square</b> squares.\nThen cube cubes."
    picks = [
        Pick(3, "A cubic", ("square", "cube"), note=note),
        Pick(99, "Nothing", note="Never shown."),
        Pick(2, "A square"),
    ]
    moves = picked_moves(read(patterns()), picks, Action.PLOT)
    text, *rest = moves
    assert isinstance(text, dfw.Text)
    assert text.prose == Prose(typed_paragraphs(note))
    assert [paragraph.text for paragraph in text.prose.paragraphs] == [
        "square squares.",
        "Then cube cubes.",
    ]
    assert rest == [
        Defined("square(x):=x^2"),
        Defined("cube(x):=x·square(x)"),
        Computed("cube(x)+a", "A cubic", Action.PLOT, "User", 3),
        Computed("square(x)", "A square", Action.PLOT, "User", 2),
    ]


async def test_a_note_is_prose_of_its_step_and_of_the_worksheet_after(session):
    """It is appended with the definitions and the expression, on the step's one key,
    and is saved and read back as any text of a worksheet is."""
    path = patterns().write(worksheet.Path("tour.dfw"))
    picks = (Pick(3, "A cubic", ("square",), note="Cubes, from squares."),)
    demo = session.begin_demonstration(path, worksheet.read(path), Action.PLOT, picks)
    assert session.next_step(demo) == Computation("#2", Action.PLOT)
    assert texts(session) == [
        "Cubes, from squares.",
        ("square(x) := x^2", "User"),
        ("cube(x) + a", "User"),
    ]
    assert session.next_step(demo) is None
    session.save(worksheet.Path("tour.mth"))
    again = Session()
    again.load(worksheet.Path("tour.mth"))
    assert texts(again)[0] == "Cubes, from squares."
    assert isinstance(again.entries[0], Note)


async def test_a_pick_of_data_is_the_worksheets_expression_and_plots_approximated(
    session,
):
    """The entry is the expression as the worksheet has it, and plotting it draws its
    approximation, as plotting it by hand does."""
    sheet = Sheet(state=["third(x):=x/3"])
    sheet.expression("[third(1),third(2)]")
    path = sheet.write(worksheet.Path("tour.dfw"))
    picks = (Pick(1, "Thirds"),)
    demo = session.begin_demonstration(path, worksheet.read(path), Action.PLOT, picks)
    assert session.next_step(demo) == Computation("#1", Action.PLOT)
    assert texts(session) == [("[third(1), third(2)]", "User")]
    form = await session.plot_form("#1")
    assert form.text == "[0.3333333333, 0.6666666666]"


def test_a_picks_camera_comes_with_its_step_and_with_no_other(session):
    """The camera a 3D plot is looked at from is the pick's, so the step after it
    has none of its own."""
    path = patterns().write(worksheet.Path("tour.dfw"))
    above = Camera(elevation=90.0, azimuth=-90.0)
    picks = (Pick(3, "A cubic", camera=above), Pick(2, "A square"))
    demo = session.begin_demonstration(path, worksheet.read(path), Action.PLOT, picks)
    assert session.next_step(demo) == Computation("#1", Action.PLOT, camera=above)
    assert session.next_step(demo) == Computation("#2", Action.PLOT)


def test_a_picks_frame_and_over_come_with_its_step_and_with_no_other(session):
    """What part of the plane a 2D plot shows, and whether it is drawn over the picture,
    are the pick's, so the step after it is drawn as any other."""
    path = patterns().write(worksheet.Path("tour.dfw"))
    framed = Frame(-4.5, 4.5, -4.0, 4.5)
    picks = (
        Pick(3, "A cubic", frame=framed),
        Pick(2, "A square", over=True),
        Pick(1, "A line"),
    )
    demo = session.begin_demonstration(path, worksheet.read(path), Action.PLOT, picks)
    assert session.next_step(demo) == Computation("#1", Action.PLOT, frame=framed)
    assert session.next_step(demo) == Computation("#2", Action.PLOT, over=True)
    assert session.next_step(demo) == Computation("#3", Action.PLOT)


async def test_the_definitions_belong_to_the_step_of_the_pick(session):
    """They are entries of the history; a definition that isn't shown is in force all the
    same, and saved as a hidden one."""
    path = patterns().write(worksheet.Path("tour.dfw"))
    picks = (Pick(3, "A cubic", ("square", "cube")),)
    demo = session.begin_demonstration(path, worksheet.read(path), picks=picks)
    assert session.next_step(demo) == Computation("#3", Action.SIMPLIFY)
    assert demo.comment == "A cubic"
    assert texts(session) == [
        ("square(x) := x^2", "User"),
        ("cube(x) := x*square(x)", "User"),
        ("cube(x) + a", "User"),
    ]
    assert (await session.simplify("#3")).text == "x^3 + 2"
    hidden = [write_expression(node) for node in session.hidden()]
    assert "a := 2" in hidden
    assert not any(line.startswith(("square", "cube")) for line in hidden)
    assert session.next_step(demo) is None


def test_after_the_demonstration_saving_is_as_after_loading(session):
    sheet = Sheet()
    sheet.expression("x")
    sheet.plot()
    begun(session, sheet)
    assert session.source == worksheet.Path("tour.dfw")
    assert session.file == worksheet.Path("tour.mth")
    session.save(session.file)
    assert session.take_notice() == "plots and embedded objects are not saved"


async def test_a_load_in_a_worksheet_looks_beside_it(session, tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "Twice.mth").write_text("TWICE(x):=2*x\n")
    sheet = Sheet()
    sheet.expression('LOAD("Twice.mth")')
    sheet.expression("TWICE(3)")
    demo = begun(session, sheet, name=str(folder / "twice.dfw"))
    await stepped(session, demo)
    assert [entry.text for entry in session.entries if isinstance(entry, Entry)] == [
        'LOAD("Twice.mth")',
        "true",
        "TWICE(3)",
        "6",
    ]


async def test_a_missing_input_does_not_turn_an_answer_into_a_setting(session):
    sheet = Sheet()
    sheet.expression("NotationDigits:=10")
    sheet.expression("[1.2,3.4]", "Approx(User)")
    sheet.expression('"A caption"')
    sheet.expression("x=2", "Simp(User)")
    sheet.expression("f(x):=x+1")
    sheet.expression("g(x):=x^2", "Simp(User)")
    assert await stepped(session, begun(session, sheet)) == []
    assert [entry.text for entry in session.entries[1::2]] == [
        "[1.2, 3.4]",
        "x = 2",
        "g(x) := x^2",
    ]


async def test_a_saved_variable_and_a_simplified_assignment_in_a_demo(session):
    sheet = Sheet(state=["y(x):="])
    sheet.expression("y*(2+3)")
    sheet.expression("5*y", "Simp(User)")
    sheet.expression("k:=1+2")
    sheet.expression("k:=3", "Simp(User)")
    demo = begun(session, sheet)
    assert len(await stepped(session, demo)) == 2
    assert not demo.report
    assert session.entries[1].text == "5*y"
    assert session.entries[3].text == "k := 3"
