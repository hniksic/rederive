"""The Declare commands: what each one writes and what it then defines.

Every expected expression is what the original Derive appends for the same answers. The
UI side is tested in `test_ui`; these tests cover the session: that the written
expression matches the original, and that authoring it defines what it says.
"""

import pytest

from rederive.model.session import NAMED_INTERVALS, Bounds, Session, _same_tree
from rederive.syntax import DeriveSyntaxError

#: Each choice in the interval menu, and the declaration it writes.
INTERVALS = [
    ("All", "x :ε Real"),
    ("Positive", "x :ε Real (0, ∞)"),
    ("Negative", "x :ε Real (-∞, 0)"),
    ("nonpoSitive", "x :ε Real (-∞, 0]"),
    ("nonneGative", "x :ε Real [0, ∞)"),
]


@pytest.fixture
def session():
    return Session()


def texts(session):
    return [entry.text for entry in session.entries]


def drawn(entry):
    """Return the single rendered line of an entry.

    Glyphs like `:ε` and `∞` appear only in the rendering, not in the entry's text
    (which is the canonical notation saved to a file), so notation tests check the render.
    """
    assert len(entry.layout.lines) == 1
    return entry.layout.lines[0]


# -- Declare Variable, the domains -------------------------------------------


@pytest.mark.parametrize(("word", "expected"), INTERVALS, ids=str)
def test_each_named_interval_is_written_in_standard_notation(session, word, expected):
    bounds = NAMED_INTERVALS.get(word)
    assert drawn(session.declare_domain("x", "Real", bounds)) == expected


def test_the_domains_with_no_interval_are_written_alone(session):
    assert drawn(session.declare_domain("z", "Complex")) == "z :ε Complex"
    assert drawn(session.declare_domain("w", "Nonscalar")) == "w :ε Nonscalar"
    assert drawn(session.declare_domain("v", "Vector")) == "v :ε Vector"
    assert drawn(session.declare_domain("s", "Set")) == "s :ε Set"
    assert drawn(session.declare_domain("p", "Logical")) == "p :ε Logical"


def test_an_integer_domain_carries_its_interval_too(session):
    entry = session.declare_domain("n", "Integer", Bounds("1", "5", True, True))
    assert drawn(entry) == "n :ε Integer [1, 5]"
    assert entry.annotation == "User"


def test_an_infinite_bound_is_open_however_it_was_set(session):
    """A variable can't be infinite, so a closed infinite bound is written open: `∞)`."""
    bounds = Bounds(closed_low=True, closed_high=True)
    assert drawn(session.declare_domain("x", "Real", bounds)) == "x :ε Real (-∞, ∞)"


async def test_a_declared_domain_is_what_lets_a_rewrite_fire(session):
    session.declare_domain("z", "Real", Bounds("0", "∞"))
    session.author("SQRT(z^2)")
    assert (await session.simplify("#2")).text == "z"


async def test_the_default_domain_stands_for_every_variable_nobody_named(session):
    session.author("SQRT(w^2)")
    assert (await session.simplify("#1")).text == "ABS(w)"
    session.declare_domain("default", "Complex")
    session.author("SQRT(q^2)")
    assert (await session.simplify("#4")).text == "SQRT(q^2)"


# -- Declare Variable Value --------------------------------------------------


async def test_a_value_is_written_as_an_assignment(session):
    entry = session.declare_value("area", "pi r^2")
    assert entry.text == "area := pi*r^2"
    assert entry.layout.lines == ("           2", "area := π·r ")
    session.author("2 area")
    assert (await session.simplify("#2")).text == "2*pi*r^2"


def test_a_blank_value_leaves_the_name_an_unassigned_variable(session):
    session.declare_value("area", "pi r^2")
    assert session.declare_value("area").text == "area :="
    assert session.assignments == {}


async def test_an_assignment_overrides_a_domain_declaration(session):
    """`z :=` after `z :epsilon Complex` leaves `z` an undeclared, real variable."""
    session.declare_domain("z", "Complex")
    session.declare_value("z")
    assert session.declared_as("z") == "Value"
    session.author("LN(#e^z)")
    assert (await session.simplify("#3")).text == "z"


# -- Declare Function --------------------------------------------------------


async def test_the_definitions_own_variables_become_the_parameters(session):
    entry = session.declare_function("hyp", "sqrt(a^2 + b^2)")
    assert entry.text == "hyp(a, b) := SQRT(a^2 + b^2)"
    # The name keeps the spelling it was declared with; the built-in is upper case.
    assert entry.layout.lines[-1] == "hyp(a, b) := √(a  + b )"
    # Another case spelling finds it, as no other name is spelled so.
    session.author("HYP(3, 4)")
    assert (await session.simplify("#2")).text == "5"


def test_the_parameters_become_variables_without_values(session):
    """The parameters become session variables, as for an authored definition.

    They have no value or domain, and stay declarable.
    """
    session.declare_function("hyp", "sqrt(a^2 + b^2)")
    assert set(session.state.variables) == {"a", "b"}
    assert not any(info.has_value for info in session.state.variables.values())
    assert session.declarable("a")


def test_the_parameters_are_ordered_most_main_first(session):
    """`x`, `y` and `z` are the order list; the rest follow alphabetically."""
    assert session.declare_function("p", "y + a + x + z + b").text.startswith(
        "p(x, y, z, a, b) :="
    )


def test_a_variable_with_a_value_is_still_a_variable(session):
    session.declare_value("k", "5")
    assert session.declare_function("q", "k + z + m").text.startswith("q(z, k, m) :=")


def test_a_constant_and_a_function_are_not_variables(session):
    assert session.declare_function("f", "pi SIN(x)").text.startswith("f(x) :=")


def test_a_definition_with_no_variables_defines_no_function(session):
    """The original writes such a definition as a variable with a value."""
    assert session.declare_function("q", "5").text == "q := 5"
    assert session.assignments["q"].value == "5"


def test_an_arbitrary_function_is_its_parameters_and_no_body(session):
    entry = session.declare_arbitrary("f", ("x", "y"))
    assert entry.text == "f(x, y) :="
    assert entry.layout.lines == ("f(x, y) :=",)
    assert "f" in session.functions or session.state.functions["f"].params == ("x", "y")


def test_a_defined_function_offers_its_definition(session):
    session.declare_function("hyp", "sqrt(a^2 + b^2)")
    assert session.function_definition("hyp") == "hyp(a, b) := SQRT(a^2 + b^2)"
    # Another case spelling finds it, as for any other use of the name.
    assert session.function_definition("HYP") == "hyp(a, b) := SQRT(a^2 + b^2)"


def test_only_a_function_offers_a_definition(session):
    for line in ("q := 5", "f(x, y) :=", "z :ε Complex"):
        session.author(line)
    assert session.function_definition("q") == ""
    assert session.function_definition("f") == "f(x, y) :="
    assert session.function_definition("z") == ""
    assert session.function_definition("w") == ""


def test_a_library_function_offers_no_definition(session):
    """A utility library function is pre-defined, not a definition of the session's,
    so it is declared as a new name is."""
    assert session.function_definition("VECTOR_FUNCTIONS") == ""
    entry = session.declare_function("VECTOR_FUNCTIONS", "y + x")
    assert entry.text == "VECTOR_FUNCTIONS(x, y) := y + x"


def test_a_name_declared_a_variable_since_offers_no_definition(session):
    session.declare_function("hyp", "a + b")
    session.declare_domain("hyp", "Real")
    assert session.function_definition("hyp") == ""


@pytest.mark.parametrize(
    "definition",
    ['f(b, a, "s1", n := 3) := a - b + n', "f v := v + 1", "f(x, y) :="],
    ids=["parameters", "variadic", "arbitrary"],
)
def test_the_definition_offered_and_entered_redefines_the_function(
    session, definition
):
    session.author(definition)
    before = session.functions["f"]
    offered = session.function_definition("f")
    assert offered == definition
    assert session.declare_function("f", offered).text == definition
    assert _same_tree(session.functions["f"].tree("f"), before.tree("f"))


def test_an_edited_head_changes_the_parameters(session):
    session.author("f(b, a) := a + b")
    entry = session.declare_function("f", "f(a, b, c := 2) := a + b")
    assert entry.text == "f(a, b, c := 2) := a + b"
    assert session.functions["f"].names == ("a", "b", "c")


def test_a_body_takes_its_parameters_from_its_variables(session):
    session.author("f(x) := x^2")
    assert session.declare_function("f", "y^2").text == "f(y) := y^2"
    assert session.functions["f"].names == ("y",)


def test_a_definition_of_a_new_name_is_taken_as_written(session):
    entry = session.declare_function("hyp", "hyp(b, a) := SQRT(a^2 + b^2)")
    assert entry.text == "hyp(b, a) := SQRT(a^2 + b^2)"


@pytest.mark.parametrize("line", ["g(x) := x^2", "a := 3", "g v := v"])
def test_a_definition_of_another_name_is_refused(session, line):
    session.author("f(x) := x^2")
    with pytest.raises(DeriveSyntaxError, match="Not a definition of f"):
        session.declare_function("f", line)
    assert session.functions["f"].names == ("x",)
    assert "g" not in session.functions


def test_the_name_defined_is_matched_by_the_case_rules(session):
    """Under `CaseMode := Insensitive` a name in another case spelling is the same
    one, unless the session has a name of each spelling; under `CaseMode :=
    Sensitive` it is another."""
    session.author("hyp(x) := x")
    assert session.declare_function("HYP", "hyp(x) := 2 x").text == "hyp(x) := 2*x"
    assert session.declare_function("sq", "SQ(x) := x^2").text == "SQ(x) := x^2"
    session.author("HYP(x) := 3 x")
    with pytest.raises(DeriveSyntaxError):
        session.declare_function("hyp", "HYP(x) := 4 x")
    session.author("CaseMode := Sensitive")
    with pytest.raises(DeriveSyntaxError):
        session.declare_function("cube", "CUBE(x) := x^3")


def test_a_definition_with_long_names_reads_back_in_character_mode(session, tmp_path):
    """A utility file is read in Word mode; the definition offered reads back in
    Character mode, a program's local `foo` that the session never declared
    included, and so does the same line with its head edited."""
    utility = tmp_path / "utility.mth"
    utility.write_text(
        "GD(u, v0, z_) := PROG(step := v0 + z_, RETURN step*u + foo)\n",
        encoding="utf-8",
    )
    session.load_utility(utility)
    assert session.settings["InputMode"] == "Character"
    before = session.functions["GD"]
    offered = session.function_definition("GD")
    assert offered == "GD(u, v0, z_) := PROG(step := v0 + z_, RETURN(step*u + foo))"
    assert session.declare_function("GD", offered).text == offered
    assert _same_tree(session.functions["GD"].tree("GD"), before.tree("GD"))
    edited = offered.replace("GD(u, v0, z_)", "GD(z_, v0, u := 1)")
    assert session.declare_function("GD", edited).text == edited
    assert session.functions["GD"].names == ("z_", "v0", "u")


def test_an_arbitrary_function_with_no_parameters_is_a_variable(session):
    assert session.declare_arbitrary("g", ()).text == "g :="
    assert "g" not in session.state.functions


# -- Declare Matrix and Declare vectoR ---------------------------------------


def test_a_vector_is_its_elements_between_brackets(session):
    entry = session.declare_vector(("1", "2", "x"))
    assert entry.text == "[1, 2, x]"
    assert entry.layout.lines == ("[1, 2, x]",)


def test_a_matrix_is_a_vector_of_rows(session):
    entry = session.declare_matrix((("1", "2", "3"), ("4", "5", "6")))
    assert entry.text == "[[1, 2, 3], [4, 5, 6]]"
    assert entry.layout.lines == ("⎡ 1  2  3 ⎤", "⎢         ⎥", "⎣ 4  5  6 ⎦")


# -- what the screens open on ------------------------------------------------


def test_a_name_nothing_declared_is_a_real_variable(session):
    session.author("q + 1")
    assert session.declared_as("q") == "Real"
    assert session.declared_interval("q") == "All"
    assert session.bounds_of("q") == Bounds()


def test_a_variable_declared_without_a_domain_is_answered_by_value(session):
    session.declare_value("area", "pi r^2")
    assert session.declared_as("area") == "Value"
    # Clearing the value does not make it undeclared again.
    session.declare_value("area")
    assert session.declared_as("area") == "Value"


def test_a_declared_domain_answers_the_menu_it_was_chosen_from(session):
    session.declare_domain("p", "Real", Bounds("0", "∞"))
    assert session.declared_as("p") == "Real"
    assert session.declared_interval("p") == "Positive"
    session.declare_domain("z", "Complex")
    assert session.declared_as("z") == "Complex"


def test_a_name_is_looked_up_however_it_was_cased(session):
    """Case-insensitive mode is the default, so `AREA` is the same variable."""
    session.declare_value("area", "pi r^2")
    assert session.declared_as("AREA") == "Value"
    session.declare_domain("p", "Real", Bounds("0", "∞"))
    assert session.declared_interval("P") == "Positive"


def test_bounds_with_no_name_of_their_own_answer_interval(session):
    session.declare_domain("p", "Real", Bounds("1", "5", True, False))
    assert session.declared_interval("p") == "Interval"
    assert session.bounds_of("p") == Bounds("1", "5", True, False)


def test_the_bounds_screen_opens_on_the_bounds_the_variable_has(session):
    session.declare_domain("p", "Real", Bounds("-∞", "1/2", closed_high=True))
    assert session.bounds_of("p") == Bounds("-∞", "1/2", False, True)


# -- what the screens will take ----------------------------------------------


@pytest.mark.parametrize(
    ("name", "declarable"),
    [
        ("x", True),
        ("area", True),
        ("light_years", True),
        ("x1", True),
        ("default", True),
        ("", False),
        ("2x", False),
        ("x+1", False),
        ("SIN", False),
        ("pi", False),
        ("AND", False),
    ],
    ids=str,
)
def test_a_pre_defined_name_cannot_be_declared(session, name, declarable):
    assert session.declarable(name) is declarable


def test_a_declared_function_name_can_be_taken_back(session):
    """The Declare Variable command turns a function's name into a variable."""
    session.declare_function("hyp", "a + b")
    assert session.declarable("hyp")
    session.declare_domain("hyp", "Real")
    assert "HYP" not in session.state.functions


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("0", True),
        ("-5", True),
        ("1/2", True),
        ("2.5", True),
        ("∞", True),
        ("-∞", True),
        ("inf", True),
        ("a + 1", False),
        ("x", False),
        ("", False),
        ("2 +", False),
    ],
    ids=str,
)
def test_a_bound_is_a_number_or_an_infinity(session, text, accepted):
    assert session.is_bound(text) is accepted


# -- the statements of programs ------------------------------------------------


async def test_an_update_or_an_element_assignment_changes_nothing_when_entered(session):
    """They change a value only when they are simplified, as a program runs them."""
    session.author("k := 2")
    session.author("k :+ 1")
    session.author("v := [1, 2]")
    session.author("v SUB 1 := 5")
    assert session.assignments.keys() == {"k", "v"}
    session.author("[k, v]")
    assert (await session.simplify("#5")).text == "[2, [1, 2]]"
    assert (await session.simplify("#2")).text == "k := 3"
    assert (await session.simplify("#4")).text == "v SUB 1 := 5"
    assert (await session.simplify("#5")).text == "[3, [5, 2]]"


async def test_a_function_with_defaults_or_a_variadic_head_is_evaluated(session):
    session.author("SUMSQ(x, y := 0, z := 0) := x^2 + y^2 + z^2")
    session.author("FOO v := SUM(v)")
    session.author("[SUMSQ(5), FOO(2, 3, 5)]")
    assert (await session.simplify("#3")).text == "[25, 10]"
    assert (await session.simplify("#1")).text == (
        "SUMSQ(x, y := 0, z := 0) := x^2 + y^2 + z^2"
    )
    assert (await session.simplify("#2")).text == "FOO v := SUM(v)"


async def test_a_function_without_parameters_is_called_with_none(session):
    session.author("F() := 5")
    session.author("F() + 1")
    assert (await session.simplify("#2")).text == "6"


async def test_an_undecided_exit_or_return_stands_and_a_return_ends_the_command(
    session,
):
    session.author("IF(i > n, exit, RETURN [i, n])")
    assert (await session.simplify("#1")).text == "IF(i > n, exit, RETURN([i, n]))"
    session.author("(RETURN x) + 1")
    assert (await session.simplify("#3")).text == "x"
