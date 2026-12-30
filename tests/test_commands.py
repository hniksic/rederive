"""Session engine commands and how they update the history.

The engine's answers are tested in `test_simplify`. These tests cover the wiring: a
line's definitions reach the next command, the answer is appended as a normal entry, and
simplifying part of an entry copies the rest of it along.
"""

import pytest

from rederive.display import render
from rederive.engine.client import Amount
from rederive.model import building
from rederive.model.session import Session, Unfactored
from rederive.syntax import DeriveSyntaxError


@pytest.fixture
def session():
    return Session()


def texts(session):
    return [entry.text for entry in session.entries]


def annotations(session):
    return [entry.annotation for entry in session.entries]


def part(session, *route):
    """Highlight a subexpression of the selected entry, by successive steps."""
    for step in route:
        getattr(session, f"move_{step}")()
    return session.selected_node


# -- the answer as an entry --------------------------------------------------


async def test_the_answer_is_appended_and_selected_as_a_whole(session):
    session.author("2 (8 + 7) / 3^2")
    answer = await session.simplify("#1")
    assert texts(session) == ["2*(8 + 7)/3^2", "10/3"]
    assert answer.number == 2
    assert session.selected == 1 and session.route == ()
    assert answer.annotation == "Simp(#1)"


async def test_a_typed_expression_is_the_users_own(session):
    assert (await session.simplify("2 + 3")).text == "5"
    assert session.entries[0].annotation == "Simp(User)"


async def test_a_label_stands_for_the_entry_it_names(session):
    session.author("2^3")
    assert (await session.simplify("#1 + 1")).text == "9"
    # Used inside an expression rather than named alone, so the line is the user's.
    assert session.entries[-1].annotation == "Simp(User)"


async def test_a_line_that_does_not_parse_appends_nothing(session):
    session.author("x")
    with pytest.raises(DeriveSyntaxError):
        await session.simplify("x +")
    assert texts(session) == ["x"]


async def test_a_special_function_typed_in_lower_case_is_a_call(session):
    # Character mode reads an unknown run of letters one by one, which would make this
    # `ERF(i)*1`.
    session.author("erfi(1)")
    assert texts(session) == ["ERFI(1)"]
    assert (await session.approx("#1")).text == "1.650425758"


async def test_a_greek_letter_is_named_in_the_line_and_its_answer_alike(session):
    """Like `pi`, a Greek letter is spelled out in the text and drawn as its glyph."""
    session.author("sigma^2 + θ")
    await session.simplify("#1")
    assert texts(session) == ["sigma^2 + theta", "theta + sigma^2"]
    for entry in session.entries:
        assert "".join(render(entry.node).lines).count("σ") == 1


async def test_an_answer_can_be_simplified_again(session):
    session.author("2 (8 + 7) / 3^2")
    await session.simplify("#1")
    assert (await session.simplify("#2")).text == "10/3"
    assert session.entries[-1].annotation == "Simp(#2)"


# -- references to entries -----------------------------------------------------


def test_a_line_without_labels_is_parsed_once_before_redrawing(session, monkeypatch):
    # The canonical text still gets its own check when the line is redrawn.
    typed = []
    parse = session._parse

    def counted(text, *args, **kwargs):
        typed.append(text)
        return parse(text, *args, **kwargs)

    monkeypatch.setattr(session, "_parse", counted)
    session.author("#i + 2.50")
    assert typed == ["#i + 2.50"]


def test_an_authored_reference_is_replaced_by_what_it_names(session):
    """As in DOS Derive, where a sum put in first joins the sum, and anywhere else is
    parenthesized."""
    session.author("x^2 + 3")
    session.author("#1 + y")
    session.author("#2*z")
    session.author("y + #1")
    session.author("a - #1")
    assert texts(session)[1:] == [
        "x^2 + 3 + y",
        "(x^2 + 3 + y)*z",
        "y + (x^2 + 3)",
        "a - (x^2 + 3)",
    ]
    assert annotations(session) == ["User"] * 5


@pytest.mark.parametrize("label", ["#2", "#3"])
def test_a_reference_to_no_entry_is_refused(session, label):
    """As in Derive since 5.01. #2 was removed, and #3 is the number the line itself
    would get."""
    session.author("x")
    session.author("y")
    session.remove(2, 2)
    with pytest.raises(DeriveSyntaxError) as raised:
        session.author(f"1 + {label}")
    assert str(raised.value) == f"There is no expression {label}"
    assert raised.value.offset == 4
    assert texts(session) == ["x"]


async def test_a_line_keeps_what_its_reference_named_when_that_entry_goes(session):
    session.author("x^2")
    session.author("#1 + y")
    session.remove(1, 1)
    assert (await session.simplify("#2")).text == "x^2 + y"


async def test_substitute_reaches_into_what_a_reference_named(session):
    session.author("x^2 + 3")
    session.author("#1 + y")
    assert (await session.substitute("#2", {"x": "5"})).text == "5^2 + 3 + y"


async def test_a_reference_to_a_decimal_answer_keeps_its_exact_value(session):
    """The line shows the decimals, but computes with the third they stand for, as in
    Derive 6.10, where `3*#3` shows `3·0.3333333333` and simplifies to 1."""
    session.author("Notation := Decimal")
    session.author("1/3")
    await session.simplify("#2")
    session.author("3*#3")
    assert texts(session)[-1] == "3*0.3333333333"
    assert (await session.simplify("#4")).text == "1"
    assert (await session.simplify("3*#3")).text == "1"


# -- the author line's trailing `=` -------------------------------------------


async def test_a_trailing_equals_equates_the_line_to_its_value(session):
    entry = await session.show_value("2 (8 + 7) / 3^2=")
    # One entry holding both sides, annotated as the user's line rather than a step on
    # an earlier entry.
    assert texts(session) == ["2*(8 + 7)/3^2 = 10/3"]
    assert entry.annotation == "User"


async def test_a_trailing_equals_computes_with_what_the_lines_before_it_defined(session):
    session.author("x := 5")
    assert (await session.show_value("x^2=")).text == "x^2 = 25"


async def test_a_line_without_a_trailing_equals_is_simply_authored(session):
    entry = await session.show_value("2 (8 + 7) / 3^2")
    assert texts(session) == ["2*(8 + 7)/3^2"]
    assert entry.annotation == "User"


def test_a_trailing_equals_is_what_shows_a_value(session):
    assert session.shows_value("2^3=")
    assert not session.shows_value("2^3")
    with pytest.raises(DeriveSyntaxError):
        session.shows_value("2^3 +")


def test_a_reference_reads_as_the_entry_it_names_when_asking_about_a_line(session):
    """The Author line asks these before it enters the line, and must not refuse a
    reference the line itself would accept."""
    session.author("10!")
    assert not session.shows_value("#1 + 10")
    assert session.shows_value("#1 + 10=")
    assert session.unfinished("#1 +")
    assert not session.unfinished("#1 + 10")


@pytest.mark.parametrize(
    "text", ["f(x", "LOOP(IF(n = 1, RETURN k)", "23 +", "[1, 2;\n3", "2^"]
)
def test_a_line_that_runs_out_before_it_parses_is_unfinished(session, text):
    assert session.unfinished(text)


@pytest.mark.parametrize("text", ["", "  \n", "f(x)", "1 +* 2", "\"abc", "\"ab\n"])
def test_a_complete_line_or_an_earlier_mistake_is_not_unfinished(session, text):
    # An unterminated string closes at the end, and a line break can't be in one.
    assert not session.unfinished(text)


async def test_a_trailing_equals_that_does_not_parse_appends_nothing(session):
    with pytest.raises(DeriveSyntaxError):
        await session.show_value("2^3 +=")
    assert texts(session) == []


# -- part of an entry --------------------------------------------------------


async def test_simplifying_part_of_an_entry_copies_the_rest_of_it(session):
    session.author("2 (8 + 7) / 3^2")
    assert part(session, "right", "right").value == "^"
    answer = await session.simplify("#1")
    assert answer.text == "2*(8 + 7)/9"
    # The quote is what says that only part of the entry was simplified.
    assert answer.annotation == "Simp(#1')"


async def test_a_spliced_answer_is_fenced_where_the_line_needs_it(session):
    session.author("x := y + 1")
    session.author("2 x")
    part(session, "right", "right")
    assert (await session.simplify("#2")).text == "2*(y + 1)"


async def test_a_spliced_line_reads_back_as_the_text_it_shows(session):
    """The new entry's spans index its own text, like an authored line's."""
    session.author("(8 + 7) (x + 1)")
    part(session, "right")
    answer = await session.simplify("#1")
    # The typed fences stay in the text but are drawn as precedence requires.
    assert answer.text == "(15)*(x + 1)"
    assert answer.layout.lines == ("15·(x + 1)",)
    session.move_right()
    assert answer.text[session.selected_node.start : session.selected_node.end] == "15"


async def test_the_whole_entry_is_simplified_when_the_whole_entry_is_selected(session):
    session.author("2 (8 + 7) / 3^2")
    part(session, "right", "right", "up", "up")
    assert session.route == ()
    assert (await session.simplify("#1")).text == "10/3"


async def test_another_entry_is_simplified_whole(session):
    session.author("2 (8 + 7) / 3^2")
    session.author("x + x")
    session.select_entry(0)
    part(session, "right", "right")
    # The highlight is in #1, so naming #2 means all of #2.
    answer = await session.simplify("#2")
    assert answer.text == "2*x"
    assert answer.annotation == "Simp(#2)"


# -- what the lines have defined ---------------------------------------------


async def test_an_assignment_reaches_the_next_command(session):
    session.author("x := 5")
    session.author("2 x + 1")
    assert (await session.simplify("#2")).text == "11"


async def test_an_emptied_assignment_is_forgotten(session):
    session.author("x := 5")
    session.author("x :=")
    session.author("2 x")
    assert (await session.simplify("#3")).text == "2*x"


async def test_a_function_definition_reaches_the_next_command(session):
    session.author("f(y) := y^2 - 1")
    session.author("f(3)")
    assert (await session.simplify("#2")).text == "8"


async def test_a_parameter_leaves_a_function_of_its_name_alone(session):
    """A parameter doesn't turn a function into a variable.

    A name is either a function or a variable. A parameter only becomes a session name
    if it wasn't one already, so a metric's scale factor `A(t)` stays a call after some
    later definition has a parameter `a`, as in the original.
    """
    session.author("A(t) :=")
    session.author("FF(a) := a^2")
    assert "a" not in session.state.variables
    assert session.state.is_function("A")
    assert (await session.simplify("DIF(A(t), t)")).text == "A'(t)"
    assert (await session.simplify("FF(3)")).text == "9"


async def test_an_answer_in_a_function_without_a_body_reads_back(session):
    """An answer containing an author-declared function parses back to itself."""
    session.author("F(x) :=")
    answer = (await session.simplify("DIF(F(x)^2, x)")).text
    assert answer == "2*F(x)*F'(x)"
    assert (await session.simplify(answer)).text == answer


async def test_a_parameter_leaves_the_variable_it_shadowed_alone(session):
    session.author("a := 5")
    session.author("FF(a) := a^2")
    assert (await session.simplify("a")).text == "5"
    assert (await session.simplify("FF(3)")).text == "9"


async def test_a_parameter_leaves_a_shadowed_domain_in_force(session):
    session.author("z :epsilon Real (0, inf)")
    session.author("FF(z) := z^2")
    assert (await session.simplify("SQRT(z^2)")).text == "z"


async def test_the_parameters_of_a_definition_become_known_names(session):
    """Several parameters at once, and a body that defines a function of its own.

    As in the original, a parameter that wasn't a known name stays one once the line is
    entered, as a variable with no value, so a later `uu` reads whole in Character mode.
    That is what lets ODE.MTH's demonstration write `y1` for the parameter of its
    functions. A sum's index is not a parameter, and names the body only mentions are
    not declared at all.
    """
    session.author("CHR(a, b, c) := a + b + c")
    session.author("OUTER(uu) := INNER(vv) := vv + uu")
    session.author("SS(uu) := SUM(uu k, k, 1, 4)")
    session.author("InputMode := Word")
    session.author("PP(w) := w + qq")
    session.author("InputMode := Character")
    assert set(session.state.variables) == {"a", "b", "c", "uu", "vv", "w"}
    assert not any(info.has_value for info in session.state.variables.values())
    assert session.author("uu + vv + qq").text == "uu + vv + q*q"
    assert (await session.simplify("CHR(1, 2, 3)")).text == "6"
    assert (await session.simplify("SS(2)")).text == "20"


def test_a_line_only_parsed_declares_no_parameter(session):
    """Parameters become known when a line is entered, not whenever it is parsed."""
    session.reads("FF(mx) := mx^2")
    assert session.state.variables == {}


def test_clearing_variables_forgets_the_parameters_and_clearing_functions_does_not(
    session,
):
    """As in the original: a parameter is a variable, so only Clear Variables drops it."""
    session.author("J(mx) := mx + 1")
    session.clear_functions()
    assert session.author("mx").text == "mx"
    session.clear_variables()
    assert session.author("mx").text == "m*x"


async def test_a_parameter_names_the_variable_a_sum_ranges_over(session):
    """Arguments are substituted textually, including into a sum's index.

    `PRODUCT(p, x, x0, x - 1)` with `m` for both `p` and `x` is the product of `m` over
    `m` from 1 to `m - 1`, i.e. `(m - 1)!`: the substituted body is captured by the
    index, while the limit is read outside it. Derive's RECUREQN.MTH relies on this.
    """
    session.author("f(p, x, x0) := PRODUCT(p, x, x0, x - 1)")
    session.author("f(m, m, 1)")
    assert (await session.simplify("#2")).text == "(m - 1)!"


async def test_a_parameter_called_with_a_number_is_substituted_after_its_binding(session):
    """A derivative in a parameter called with a number is the derivative at that number.

    The parameter is the variable of differentiation, and the argument is substituted
    into the result, so no name the caller didn't write is left over. ORTH_POL.MTH's
    `ASSOCIATED_LEGENDRE_P` differentiates in its argument this way.
    """
    session.author("F(x) := DIF(x^3, x)")
    session.author("G(x) := DIF(x^3, x, 2)")
    session.author("H(x) := INT(x^2, x)")
    session.author("V(x) := VECTOR(x^2, x, 3)")
    assert (await session.simplify("F(2)")).text == "12"
    assert (await session.simplify("F(y^2)")).text == "3*y^4"
    assert (await session.simplify("G(2)")).text == "12"
    assert (await session.simplify("H(2)")).text == "8/3"
    assert (await session.simplify("V(7)")).text == "[1, 4, 9]"


async def test_names_differing_in_case_stay_apart_inside_a_function(session):
    """Under `CaseMode := Sensitive` an argument's `p` and `P` are two variables, also
    where the body ranges over a variable the argument mentions. TENSOR.MTH sets this
    mode, and its `TP_T` transposes a matrix holding both.
    """
    session.author("CaseMode := Sensitive")
    session.author("M := 5")
    session.author("Fv(Z) := VECTOR(Z, j, 2)")
    session.author("Fs(Z) := SUM(Z, j, 1, 2)")
    assert (await session.simplify("Fv(j*p + P)")).text == "[P + p, P + 2*p]"
    assert (await session.simplify("Fs(j*p + j*P)")).text == "3*P + 3*p"
    assert (await session.simplify("Fv(j*m)")).text == "[m, 2*m]"


async def test_every_definition_on_a_line_is_recorded(session):
    session.author("[a := 2, b := 3]")
    session.author("a b")
    assert (await session.simplify("#2")).text == "6"


async def test_an_assignment_in_a_body_is_made_when_the_function_is_called(session):
    """Assignments in a function body run at call time, not at definition time.

    ODE1.MTH's `DSOLVE1` needs this: it assigns a scratch parameter in its test and reads
    it back in its branches. Assigning at definition time would bind the name to the
    unsubstituted body, and every later call would see that.
    """
    session.author("F(u, a_) := IF(0 = a_ := u^2 - 1, 1, a_, a_)")
    assert session.assignments == {}
    session.author("F(3)")
    assert (await session.simplify("#2")).text == "8"


async def test_a_definition_in_a_body_is_made_when_the_function_is_called(session):
    """As in Derive, the call defines the inner function with its arguments written in.

    `A1(y^2, y)` defines `A2(y) := y^2`, parameter included, and is that definition.
    """
    session.author("A1(u, x) := (A2(x) := u)")
    session.author("A1(y^2, y)")
    assert (await session.simplify("#2")).text == "A2(y) := y^2"
    assert (await session.simplify("A2(3)")).text == "9"


async def test_a_definition_made_by_a_call_holds_for_the_rest_of_the_command(session):
    """FIT_.MTH's `SUBST` defines a function in one element and calls it in the next."""
    session.author("S1(u, x) := (S2(x) := u)")
    session.author("S(u, x, x0) := [S1(u, x), S2(x0)] * [0, 1]")
    session.author("S(y^2 + 1, y, 3)")
    assert (await session.simplify("#3")).text == "10"


async def test_a_variable_assigned_in_a_body_keeps_its_value(session):
    """`b` is no parameter of `B`, so the body assigns the global, and the call's value
    is that assignment."""
    session.author("B(u) := (b := u)")
    session.author("B(7)")
    assert (await session.simplify("#2")).text == "b := 7"
    assert (await session.simplify("b + 1")).text == "8"
    session.author("C(u) := [b :=, u] SUB 2")
    assert (await session.simplify("C(4)")).text == "4"
    assert "b" not in session.assignments


async def test_a_definition_being_shown_keeps_what_its_calls_assign(session):
    """As Derive 6.10 does: simplifying the definition runs the program it calls."""
    session.author("B(u) := (b := u)")
    session.author("G(u) := B(u)")
    await session.simplify("#2")
    assert list(session.assignments) == ["b"]
    assert (await session.simplify("b")).text == "u"


async def test_an_exponent_that_is_constant_is_seen_as_such_by_an_integral(session):
    """ODE1.MTH's GEN_HOM_GEN passes `k = x*DIF(x*r/y, x)/(y*DIF(x*r/y, y))` on as it
    stands, and integrates over `y/x^k`. For `r = x^3 + y^2/x^5`, `k` is -4 written as a
    rational function; taken as such, the integrand isn't rational in `y`, and the
    answer was a `ROOT_SUM` over powers of `x` to that rational function."""
    session.author("K(r) := x*DIF(x*r/y, x)/(y*DIF(x*r/y, y))")
    session.author("S(r, k) := INT(1/(y*(k + LIM(r*x/y, y, y/x^k))), y)")
    session.author("S(x^3 + y^2/x^5, K(x^3 + y^2/x^5))")
    answer = (await session.simplify("#3")).text
    assert "ROOT_SUM" not in answer
    check = session.author(f"DIF({answer}, y) - 1/(y^2 - 4*y + 1)")
    assert (await session.simplify(f"#{check.number}")).text == "0"


def test_a_setting_is_not_a_variable(session):
    session.author("Notation := Mixed")
    assert session.assignments == {}
    assert session.settings["Notation"] == "Mixed"


async def test_a_declared_domain_is_what_lets_a_rewrite_fire(session):
    session.author("z :epsilon Real (0, inf)")
    session.author("SQRT(z^2)")
    assert (await session.simplify("#2")).text == "z"


async def test_nothing_is_guessed_about_a_variable_nobody_declared(session):
    session.author("SQRT(w^2)")
    assert (await session.simplify("#1")).text == "ABS(w)"


async def test_the_precision_setting_reaches_the_command(session):
    session.author("1/3")
    session.settings.assign("Precision", "Approximate")
    assert (await session.simplify("#1")).text.startswith("0.3333333333")


# -- Factor ------------------------------------------------------------------
#
# The engine's answers are tested in `test_factor`. These check that Factor updates the
# history like Simplify, and that its two preliminary questions are answered from the
# expression it would act on.


async def test_a_factored_answer_is_appended_and_annotated(session):
    session.author("x^2 - 4")
    answer = await session.factor("#1")
    assert texts(session) == ["x^2 - 4", "(x + 2)*(x - 2)"]
    assert answer.annotation == "Fctr(#1)"


async def test_a_typed_expression_is_factored_as_the_users_own(session):
    assert (await session.factor("x^2 - 9")).text == "(x + 3)*(x - 3)"
    assert session.entries[0].annotation == "Fctr(User)"


async def test_factoring_part_of_an_entry_copies_the_rest_of_it(session):
    session.author("(x^2 - 1) + SIN(z)")
    part(session, "right")
    answer = await session.factor("#1")
    # The part sat inside fences the line still has, so the answer goes back inside them
    # without adding a second pair. The drawing comes from the tree, where fences follow
    # precedence.
    assert answer.text == "((x + 1)*(x - 1)) + SIN(z)"
    assert answer.layout.lines == ("(x + 1)·(x - 1) + SIN(z)",)
    assert answer.annotation == "Fctr(#1')"


async def test_the_amount_reaches_the_command(session):
    session.author("2 x^3 - 12 x^2 + 18 x")
    assert (await session.factor("#1", Amount.TRIVIAL)).text == "2*x*(x^2 - 6*x + 9)"
    assert (await session.factor("#1", Amount.SQUAREFREE)).text == "2*x*(x - 3)^2"


async def test_the_factorization_variables_reach_the_command(session):
    session.author("x^2 y^2 - x^2 - y^4 + y^2")
    whole = await session.factor("#1", Amount.RATIONAL, ("x", "y"))
    assert whole.text == "(x + y)*(x - y)*(y + 1)*(y - 1)"
    about_x = await session.factor("#1", Amount.RATIONAL, ("x",))
    assert about_x.text == "(x + y)*(x - y)*(y^2 - 1)"


async def test_a_line_that_does_not_parse_factors_nothing(session):
    session.author("x")
    with pytest.raises(DeriveSyntaxError):
        await session.factor("x +")
    assert texts(session) == ["x"]


async def test_a_matrix_amount_that_factors_nothing_is_refused(session):
    session.author("x^2 - 4")
    with pytest.raises(Unfactored, match="The Turing factorization is only for a matrix"):
        await session.factor("#1", Amount.TURING)
    assert texts(session) == ["x^2 - 4"]


async def test_a_matrix_amount_factors_a_name_assigned_a_matrix(session):
    session.author("a := [[5, 1], [12, 3]]")
    assert (await session.factor("a", Amount.SCHMIDT)).text == (
        "[[5/13, -12/13], [12/13, 5/13]] . [[13, 41/13], [0, 3/13]]"
    )


async def test_an_assignment_reaches_the_factoring(session):
    session.author("k := 4")
    session.author("x^2 - k")
    assert (await session.factor("#2")).text == "(x + 2)*(x - 2)"


# -- what Factor asks before it factors ---------------------------------------


async def test_the_variables_on_offer_are_most_main_first(session):
    session.author("y^2 - x^2")
    assert await session.variables("#1") == ("x", "y")
    session.author("b a - c^2")
    assert await session.variables("#2") == ("a", "b", "c")
    # x, y, z come first, in that order, ahead of any other variable.
    session.author("z^2 - a^2")
    assert await session.variables("#3") == ("z", "a")


async def test_the_variables_on_offer_come_from_the_highlighted_part(session):
    """Only the subexpression is factored, so only its variables are offered."""
    session.author("(x^2 - 1) + SIN(z)")
    assert await session.variables("#1") == ("x", "z")
    part(session, "right")
    assert await session.variables("#1") == ("x",)


async def test_an_assigned_name_is_no_longer_a_variable(session):
    session.author("k := 4")
    session.author("x^2 - k")
    assert await session.variables("#2") == ("x",)


def test_a_number_is_recognised_before_anything_is_asked(session):
    session.author("1234567890")
    session.author("1234567890/49")
    session.author("-12")
    session.author("10!")
    session.author("x^2 - 4")
    assert [session.decomposes(f"#{n}") for n in (1, 2, 3, 4, 5)] == [
        True,
        True,
        True,
        # A factorial has a numeric value but isn't written as a number, so the
        # original asks for an amount.
        False,
        False,
    ]


# -- Expand -------------------------------------------------------------------


async def test_the_answer_is_appended_as_an_expansion(session):
    session.author("2 x (x - 3)^2")
    answer = await session.expand("#1")
    assert texts(session) == ["2*x*(x - 3)^2", "2*x^3 - 12*x^2 + 18*x"]
    assert answer.annotation == "Expd(#1)"


async def test_expanding_part_of_an_entry_copies_the_rest_of_it(session):
    """The manual's example: expanding only the square keeps the product around it."""
    session.author("2 x (x - 3)^2")
    part(session, "right", "last_sibling")
    answer = await session.expand("#1")
    assert answer.layout.lines == ("      2           ", "2·x·(x  - 6·x + 9)")
    assert answer.annotation == "Expd(#1')"


async def test_the_expansion_variables_reach_the_command(session):
    session.author("(x + 2 y + 1)^3")
    about_x = await session.expand("#1", Amount.RATIONAL, ("x",))
    assert about_x.text == "x^3 + 3*x^2*(2*y + 1) + 3*x*(2*y + 1)^2 + (2*y + 1)^3"


async def test_the_amount_reaches_the_expansion(session):
    session.author("1/(x^2 - 1)")
    assert (await session.expand("#1", Amount.TRIVIAL)).text == "1/(x^2 - 1)"
    assert (await session.expand("#1")).text == "1/(2*(x - 1)) - 1/(2*(x + 1))"


async def test_an_assignment_reaches_the_expansion(session):
    session.author("k := 3")
    session.author("(x + k)^2")
    assert (await session.expand("#2")).text == "x^2 + 6*x + 9"


async def test_expand_prompts_for_a_root_sum_with_a_parameter(session):
    answer = await session.simplify("INT(1/(x^4 + a), x)")
    assert "ROOT_SUM" in answer.text
    assert not session.expansion_needs_amount("#1")
    assert await session.variables("#1") == ("x", "a")
    session.author("a := b")
    assert not session.expansion_needs_amount("#1")
    session.author("b := 1")
    assert session.expansion_needs_amount("#1")
    assert await session.variables("#1") == ("x",)
    assert "ROOT_SUM" not in (await session.expand("#1", Amount.COMPLEX)).text


async def test_expand_recognizes_complex_logarithms_from_the_session(session):
    session.author("LN(z)")
    assert not session.expansion_needs_amount("#1")
    session.author("z := x + #i")
    assert session.expansion_needs_amount("#1")
    session.author("u := LN(z)")
    assert session.expansion_needs_amount("u")
    assert (await session.expand("u", Amount.COMPLEX)).text == (
        "LN(x^2 + 1)/2 - #i*ATAN(x) + #i*pi/2"
    )
    session.author("w :epsilon Complex")
    assert session.expansion_needs_amount("LN(w)")
    assert not session.expansion_needs_amount("(w + 1)^2*LN(w)")


def test_a_ratio_is_recognised_before_an_amount_is_asked_for(session):
    session.author("1/(x^2 - 1)")
    session.author("7/12")
    session.author("x^-1")
    session.author("2/x + 1/x")
    assert [session.expansion_needs_amount(f"#{n}") for n in (1, 2, 3, 4)] == [
        True,
        True,
        # A power, not a quotient, however it is drawn.
        False,
        # Its value has a denominator but the written form doesn't, and the original
        # goes by the written form.
        False,
    ]


# -- soLve --------------------------------------------------------------------
#
# The engine's answers are tested in `test_solve`. Unlike other commands, soLve appends
# any number of entries, possibly none.


async def test_every_solution_is_an_entry_and_the_last_is_selected(session):
    session.author("x^2 - 5 x + 6 = 0")
    appended = await session.solve("#1")
    assert [entry.text for entry in appended] == ["x = 2", "x = 3"]
    assert texts(session) == ["x^2 - 5*x + 6 = 0", "x = 2", "x = 3"]
    assert session.selected_entry is appended[-1]
    assert session.route == ()


async def test_a_solution_is_annotated_with_where_it_came_from(session):
    session.author("2 x = 8")
    assert (await session.solve("#1"))[0].annotation == "Solve(#1)"
    assert (await session.solve("3 x = 9"))[0].annotation == "Solve(User)"


async def test_no_solutions_appends_nothing_and_leaves_the_highlight(session):
    session.author("x^2 - 4")
    session.author("x = x + 1")
    session.select_entry(0)
    assert await session.solve("#2") == []
    assert texts(session) == ["x^2 - 4", "x = x + 1"]
    assert session.selected == 0


async def test_solving_the_same_equation_twice_appends_duplicates(session):
    """No reuse and no warning: the original appends the answer again."""
    session.author("2 x = 8")
    await session.solve("#1")
    await session.solve("#1")
    assert texts(session) == ["2*x = 8", "x = 4", "x = 4"]


async def test_a_system_appends_one_entry(session):
    session.author("[x + y = 3, x - y = 1]")
    assert [entry.text for entry in await session.solve("#1")] == ["x = 2 AND y = 1"]


async def test_solve_names_the_whole_entry_even_where_a_part_is_highlighted(session):
    """Solutions of a subexpression can't be spliced back, so soLve ignores the
    highlight."""
    session.author("(x^2 - 4) = 0")
    part(session, "right")
    answer = await session.solve("#1")
    assert [entry.text for entry in answer] == ["x = -2", "x = 2"]
    assert answer[0].annotation == "Solve(#1)"


async def test_the_arbitrary_counter_survives_across_commands(session):
    session.author("x = x")
    assert (await session.solve("#1"))[0].text == "x = @1"
    session.author("2 y = y + y")
    assert (await session.solve("#3"))[0].text == "y = @2"
    assert (await session.solve("#1"))[0].text == "x = @3"


async def test_an_authored_arbitrary_value_moves_the_counter_past_itself(session):
    """A `SOLUTIONS` simplified from the author line also mints arbitrary values, so
    the counter watches every entry."""
    session.author("SOLUTIONS(z = z, z)")
    assert (await session.simplify("#1")).text == "[@1]"
    session.author("x = x")
    assert (await session.solve("#3"))[0].text == "x = @2"


async def test_the_counter_moves_past_every_value_one_simplification_mints(session):
    session.author("SOLUTIONS(z = z, z)")
    assert (await session.simplify("#1")).text == "[@1]"
    assert (await session.simplify("VECTOR(SOLUTIONS(w = w, w), i, 1, 2)")).text == (
        "[[@2], [@3]]"
    )
    assert (await session.simplify("SOLUTIONS(v = v, v)")).text == "[@4]"


async def test_factor_and_expand_mint_a_new_value_for_each_solve(session):
    session.author("VECTOR(SOLUTIONS(w = w, w), i, 1, 2)")
    assert (await session.factor("#1")).text == "[[@1], [@2]]"
    assert (await session.expand("#1")).text == "[[@3], [@4]]"
    assert (await session.simplify("SOLUTIONS(v = v, v)")).text == "[@5]"


async def test_unknowns_made_by_solving_identities_are_distinct_under_every_command(
    session,
):
    """A utility file (the Hawaii coursework's `CURVEFIT`) makes the unknowns of a
    system from `SOLUTIONS(u = u, u)`; made all alike, the system has no solution."""
    session.settings.assign("InputMode", "Word")
    session.author("unk(n) := VECTOR(SOLUTIONS(u = u, u) SUB 1, i, 1, n)")
    system = "[c SUB 1 + c SUB 2 = 3, c SUB 1 - c SUB 2 = 1]"
    session.author(f"pair(c) := SOLUTIONS({system}, c)")
    session.author("pair(unk(2))")
    for command in (session.simplify, session.factor, session.expand, session.approx):
        assert (await command("#3")).text == "[[2, 1]]"


async def test_the_arbitrary_integer_counter_is_its_own_and_survives(session):
    """The families of a periodic equation are written with `@n1`, `@n2`, ..., one per
    answer, from a counter apart from that of `@1`."""
    session.author("SIN(x) = 0")
    assert [entry.text for entry in await session.solve("#1")] == ["x = pi*@n1"]
    session.author("x = x")
    assert (await session.solve("#3"))[0].text == "x = @1"
    session.author("SIN(t) = 1/2")
    assert [entry.text for entry in await session.solve("#5")] == [
        "t = 2*pi*@n2 + pi/6",
        "t = 2*pi*@n2 + 5*pi/6",
    ]
    assert (await session.simplify("SOLVE(COS(y) = 1, y)")).text == "y = 2*pi*@n3"


async def test_an_authored_arbitrary_integer_moves_the_counter_past_itself(session):
    session.author("SIN(pi*@n4)")
    assert (await session.simplify("#1")).text == "0"
    session.author("SIN(x) = 0")
    assert [entry.text for entry in await session.solve("#3")] == ["x = pi*@n5"]


async def test_each_solve_of_one_simplification_has_an_integer_of_its_own(session):
    assert (
        await session.simplify("VECTOR(SOLUTIONS(SIN(x) = 0, x), i, 1, 2)")
    ).text == "[[pi*@n1], [pi*@n2]]"
    assert (await session.simplify("SOLUTIONS(SIN(v) = 0, v)")).text == "[pi*@n3]"


async def test_solve_mints_no_arbitrary_value(session):
    """An identity solves to `true`, which shows no constant, so none is used up."""
    session.author("SOLVE(z = z, z)")
    assert (await session.simplify("#1")).text == "true"
    assert (await session.simplify("SOLUTIONS(v = v, v)")).text == "[@1]"


async def test_the_bounds_reach_the_command(session):
    session.author("Precision := Approximate")
    session.author("x^2 - 5 x + 6 = 0")
    assert [e.text for e in await session.solve("#2", (), ("0", "2.5"))] == ["x = 2"]
    assert [e.text for e in await session.solve("#2", (), ("10", "20"))] == []


async def test_the_solution_variables_reach_the_command(session):
    session.author("a x + b = 0")
    assert [e.text for e in await session.solve("#1", ("a",))] == ["a = -b/x"]
    assert [e.text for e in await session.solve("#1", ("x",))] == ["x = -b/a"]


async def test_a_line_that_does_not_parse_solves_nothing(session):
    session.author("x")
    with pytest.raises(DeriveSyntaxError):
        await session.solve("x +")
    assert texts(session) == ["x"]


# -- what soLve asks before it solves -----------------------------------------


async def test_the_variables_on_offer_are_the_whole_entrys(session):
    """Unlike Factor, soLve acts on the whole entry regardless of the highlight, so it
    offers the whole entry's variables."""
    session.author("(x^2 - 1) + SIN(z)")
    part(session, "right")
    assert await session.solve_variables("#1") == ("x", "z")


async def test_a_variable_simplified_away_is_still_offered(session):
    session.author("x/x = 1")
    session.author("0*y + x - x = 0")
    assert await session.solve_variables("#1") == ("x",)
    assert await session.solve_variables("#2") == ("x", "y")


async def test_a_bound_variable_is_not_offered_when_none_is_left(session):
    session.author("SUM(k, k, 1, 3) = 6")
    assert await session.solve_variables("#1") == ()


async def test_factor_offers_only_what_is_left_after_simplifying(session):
    session.author("x/x + y/y")
    assert await session.variables("#1") == ()


def test_a_system_is_counted_before_anything_is_computed(session):
    session.author("[x + y = 3, x - y = 1]")
    session.author("x^2 - 4 = 0")
    session.author("[[1, 2], [3, 4]]")
    # soLve reads a bare expression `u` in a vector as `u = 0`.
    session.author("[a - 1, b - 2, a*b = 2]")
    # An element written as several equations counts each.
    session.author("[[x, y] = [1, 2], z = 3]")
    session.author("[x = 1 AND y = 2, [z = 3]]")
    session.author("[x = 1 OR y = 2, z = 3]")
    assert [session.equations(f"#{n}") for n in range(1, 8)] == [2, 0, 0, 3, 3, 3, 0]


# -- approX -------------------------------------------------------------------
#
# Simplify with the precision temporarily set to approximate. The command asks only for
# an expression.


async def test_an_approximated_answer_is_appended_and_annotated(session):
    session.author("pi")
    answer = await session.approx("#1")
    assert texts(session) == ["pi", "3.141592653"]
    assert answer.annotation == "Approx(#1)"


async def test_a_typed_expression_is_approximated_as_the_users_own(session):
    assert (await session.approx("SQRT(3)")).text == "1.732050807"
    assert session.entries[0].annotation == "Approx(User)"


async def test_an_approximated_equation_keeps_its_form_as_a_simplified_one_does(session):
    """The command approximates the whole expression, which is not an argument of
    `APPROX`, so a top-level equation is not decided."""
    session.author("2*3 = 6")
    assert (await session.approx("#1")).text == "6 = 6"
    assert (await session.approx("APPROX(2*3 = 6)")).text == "true"


async def test_approximating_part_of_an_entry_copies_the_rest_of_it(session):
    session.author("SQRT(2) + x^2")
    part(session, "right")
    answer = await session.approx("#1")
    assert answer.layout.lines == ("               2", "1.414213562 + x ")
    assert answer.annotation == "Approx(#1')"


async def test_the_settings_are_left_where_they_were(session):
    """The precision is approximate for the one command, not from now on."""
    session.author("1/3")
    assert (await session.approx("#1")).text == "0.3333333333"
    assert session.settings["Precision"] == "Exact"
    assert (await session.simplify("#1")).text == "1/3"


async def test_the_precision_digits_setting_reaches_the_command(session):
    session.author("pi")
    session.settings.assign("PrecisionDigits", 12)
    # Twelve digits, truncated rather than rounded, as the original does: `3.14159265358`,
    # not `...359`.
    assert (await session.approx("#1")).text == "3.14159265358"


async def test_the_digit_settings_read_as_variables(session):
    """`PrecisionDigits` and `NotationDigits` are the digits in force, as in Derive.

    BESSEL.MTH's `BESSEL_J` sums a number of terms that depends on `PrecisionDigits`.
    """
    assert (await session.simplify("PrecisionDigits")).text == "10"
    assert (await session.simplify("NotationDigits")).text == "10"
    session.author("F(x) := x*PrecisionDigits")
    session.settings.assign("PrecisionDigits", 12)
    assert (await session.simplify("F(2)")).text == "24"
    assert (await session.simplify("APPROX(PrecisionDigits + 0*pi, 20)")).text == "20"


async def test_what_has_no_number_in_it_is_simplified_and_no_more(session):
    session.author("x + x")
    assert (await session.approx("#1")).text == "2*x"


async def test_a_line_that_does_not_parse_approximates_nothing(session):
    session.author("x")
    with pytest.raises(DeriveSyntaxError):
        await session.approx("x +")
    assert texts(session) == ["x"]


async def test_an_assignment_reaches_the_approximation(session):
    session.author("k := 2")
    session.author("SQRT(k)")
    assert (await session.approx("#2")).text == "1.414213562"


# -- Build --------------------------------------------------------------------


async def built(session, word, *requests):
    """Build one operator over the expressions `requests` names."""
    operator = building.operator(word)
    resolved = [session.named_target(request) for request in requests]
    node = operator.build(*(node for node, _ in resolved))
    return await session.build(node, operator.annotate(*(name for _, name in resolved)))


async def test_a_built_expression_is_appended_unsimplified(session):
    session.author("2 + 3")
    answer = await built(session, "*", "#1", "#1")
    assert answer.text == "(2 + 3)*(2 + 3)"
    assert answer.annotation == "#1*#1"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("+", "x^2*y + x^2*y"),
        ("-", "x^2*y - x^2*y"),
        ("=", "x^2*y = x^2*y"),
        ("Minus", "-x^2*y"),
        ("Recip", "1/(x^2*y)"),
        ("Sin", "SIN(x^2*y)"),
        ("Ln", "LN(x^2*y)"),
        ("!", "(x^2*y)!"),
        ("%", "(x^2*y)%"),
        ("`", "(x^2*y)`"),
    ],
    ids=str,
)
async def test_each_operator_writes_what_the_original_writes(session, word, expected):
    """The forms the original's own Transfer Save writes, apart from the blanks."""
    session.author("x^2*y")
    operator = building.operator(word)
    requests = ["#1"] * operator.arity
    assert (await built(session, word, *requests)).text == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [("+", "#1+#1"), ("Minus", "-(#1)"), ("Recip", "1/(#1)"), ("Sin", "SIN(#1)")],
    ids=str,
)
async def test_the_annotation_names_the_operands(session, word, expected):
    session.author("x^2*y")
    operator = building.operator(word)
    assert (await built(session, word, *["#1"] * operator.arity)).annotation == expected


async def test_a_typed_operand_is_the_users_own(session):
    session.author("x")
    assert (await built(session, "+", "#1", "2 + 3")).annotation == "#1+User"


async def test_a_highlighted_part_is_the_operand_and_carries_a_quote(session):
    session.author("SIN(a*x^2) + 5")
    part(session, "right", "down")
    answer = await built(session, "Sin", "#1")
    # Extraction, not substitution: only the part is built, without the rest of the
    # entry.
    assert answer.text == "SIN(a*x^2)"
    assert answer.annotation == "SIN(#1')"


async def test_building_a_part_alone_extracts_it(session):
    session.author("SIN(a*x^2) + 5")
    part(session, "right", "down")
    node, name = session.named_target("#1")
    assert (await session.build(node, name)).text == "a*x^2"
    assert session.entries[-1].annotation == "#1'"


async def test_operators_chain_left_to_right(session):
    """`#1 + #2` then `* #3` is `(#1 + #2)·#3`, and the annotation is flat."""
    for text in ("2", "3", "4"):
        session.author(text)
    first = await built(session, "+", "#1", "#2")
    operator = building.operator("*")
    node = operator.build(first.node, session.target("#3"))
    answer = await session.build(node, operator.annotate(first.annotation, "#3"))
    assert answer.text == "(2 + 3)*4"
    assert answer.annotation == "#1+#2*#3"


async def test_a_build_taken_with_ctrl_enter_appends_it_and_its_value(session):
    session.author("x^2*y")
    node, name = session.named_target("#1")
    operator = building.operator("+")
    built_node = operator.build(node, node)
    answer = await session.build(built_node, operator.annotate(name, name), True)
    assert texts(session) == ["x^2*y", "x^2*y + x^2*y", "2*x^2*y"]
    assert annotations(session) == ["User", "#1+#1", "Simp(#1+#1)"]
    assert answer is session.entries[-1]


# -- Calculus -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "prefix", "arguments", "expected"),
    [
        ("DIF", "Dif", ("x",), "DIF(x^2*y, x)"),
        ("DIF", "Dif", ("x", "3"), "DIF(x^2*y, x, 3)"),
        ("INT", "Int", ("x",), "INT(x^2*y, x)"),
        ("INT", "Int", ("x", "0", "1"), "INT(x^2*y, x, 0, 1)"),
        ("LIM", "Lim", ("x", "0", "0"), "LIM(x^2*y, x, 0, 0)"),
        ("LIM", "Lim", ("x", "2", "-1"), "LIM(x^2*y, x, 2, -1)"),
        ("SUM", "Sum", ("x",), "SUM(x^2*y, x)"),
        ("SUM", "Sum", ("x", "1", "n"), "SUM(x^2*y, x, 1, n)"),
        ("PRODUCT", "Product", ("x", "1", "n"), "PRODUCT(x^2*y, x, 1, n)"),
        ("TAYLOR", "Taylor", ("x", "1", "3"), "TAYLOR(x^2*y, x, 1, 3)"),
        ("VECTOR", "Vector", ("x", "1", "5"), "VECTOR(x^2*y, x, 1, 5)"),
        ("VECTOR", "Vector", ("x", "1", "5", "2"), "VECTOR(x^2*y, x, 1, 5, 2)"),
        ("TABLE", "Table", ("x", "1", "5"), "TABLE(x^2*y, x, 1, 5)"),
        ("INT", "Int", ("x", "c"), "INT(x^2*y, x, c)"),
    ],
    ids=str,
)
async def test_each_head_is_written_as_the_original_writes_it(
    session, head, prefix, arguments, expected
):
    """The linear forms come from the original's own Transfer Save, apart from the
    blanks."""
    session.author("x^2*y")
    assert (await session.calculus(head, prefix, "#1", arguments)).text == expected


async def test_nothing_is_computed(session):
    """The command only writes the expression; a later Simplify computes it."""
    session.author("x^2*y")
    await session.calculus("DIF", "Dif", "#1", ("x",))
    assert texts(session) == ["x^2*y", "DIF(x^2*y, x)"]
    assert (await session.simplify("#2")).text == "2*x*y"


async def test_the_annotation_names_the_expression_and_the_variable(session):
    session.author("x^2*y")
    # The order is omitted: `DIF(u, x, 3)` is annotated like the first derivative.
    entry = await session.calculus("DIF", "Dif", "#1", ("x", "3"))
    assert entry.annotation == "Dif(#1,x)"


async def test_a_typed_expression_is_calculated_as_the_users_own(session):
    entry = await session.calculus("INT", "Int", "SIN(z)", ("z",))
    assert entry.annotation == "Int(User,z)"


async def test_a_highlighted_part_is_taken_alone_and_carries_a_quote(session):
    session.author("SIN(a*x^2) + 5")
    part(session, "right", "down")
    answer = await session.calculus("DIF", "Dif", "#1", ("x",))
    assert answer.text == "DIF(a*x^2, x)"
    assert answer.annotation == "Dif(#1',x)"


async def test_a_calculus_command_taken_with_ctrl_enter_appends_it_and_its_value(
    session,
):
    """Derive 6 worksheets annotate the value after the command, not after the entry
    before it: `#7 Int(#1,t)` is followed by `#8 Simp(Int(#1,t))`."""
    session.author("x^2*y")
    answer = await session.calculus("DIF", "Dif", "#1", ("x",), True)
    assert texts(session) == ["x^2*y", "DIF(x^2*y, x)", "2*x*y"]
    assert annotations(session) == ["User", "Dif(#1,x)", "Simp(Dif(#1,x))"]
    assert answer is session.entries[-1]


async def test_an_argument_that_does_not_parse_appends_nothing(session):
    session.author("x")
    with pytest.raises(DeriveSyntaxError):
        await session.calculus("DIF", "Dif", "#1", ("x", "2 +"))
    assert texts(session) == ["x"]


async def test_a_two_sided_limit_is_written_with_the_direction_the_menu_chose(session):
    """`Calculus Limit` writes `0` for Both, and `0` is two-sided."""
    session.author("ABS(x)/x")
    both = await session.calculus("LIM", "Lim", "#1", ("x", "0", "0"))
    assert both.text == "LIM(ABS(x)/x, x, 0, 0)"
    assert (await session.simplify("#2")).text == "±1"
    right = await session.calculus("LIM", "Lim", "#1", ("x", "0", "1"))
    assert right.text == "LIM(ABS(x)/x, x, 0, 1)"
    assert (await session.simplify("#4")).text == "1"


# -- what a Calculus variable field takes -------------------------------------


async def test_the_variable_offered_is_the_primary_one(session):
    session.author("SIN(a*x^2)")
    assert (await session.variables("#1"))[0] == "x"


async def test_a_bound_variable_is_not_offered(session):
    session.author("INT(x^2*y, x, 0, 1)")
    assert await session.variables("#1") == ("y",)


@pytest.mark.parametrize("text", ["x", "k", " x "], ids=str)
def test_a_name_is_a_variable(session, text):
    assert session.is_variable(text)


# In the default Character input mode, `abc` is a product of three names, not one
# variable.
@pytest.mark.parametrize(
    "text", ["", "2 + 3", "2", "SIN", "#e", "x +", "abc"], ids=str
)
def test_anything_that_is_not_one_name_is_not(session, text):
    assert not session.is_variable(text)


def test_checking_a_variable_field_cannot_declare_a_function(session):
    assert not session.is_variable("z(y) := y + 1")
    assert session.author("z(3)").text == "z*3"


# -- names ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "text", "expected"),
    [
        # The case of a name is kept, and another spelling is another name.
        (["perm(v, n) := v + n"], "[perm(1, 2), PERM(5, 2), Perm(5, 2)]", "[3, 20, 20]"),
        (["H(s) := 2*s", "h(s) := s + 5"], "[H(1), h(1)]", "[2, 6]"),
        (["H(s) := 2*s", "h1(s) := IF(s <= 2, H(s), 0)"], "h1(1)", "2"),
        (["Step := 1/40"], "Step + STEP(3)", "41/40"),
        (["rE := [1, 2, 3]"], "rE SUB 2", "2"),
        (["table := [[0, 1, 1], [48, 7, 5]]"], "table SUB 2 SUB 1", "48"),
        (["C := 5", "c := 7"], "C - c", "-2"),
        (["dim(n) := DIMENSION(n)"], "dim([a, b]) + DIM([a, b, c])", "5"),
        ([], "sin(0) + Sin(0) + SIN(0)", "0"),
        ([], "A + a", "2*a"),
        (["foo := 3"], "FOO + Foo", "6"),
        # Greek names are letters; the functions are upper case.
        (["gamma(k) := k + 1"], "[gamma(2), GAMMA(4)]", "[3, 6]"),
        (["π(a) := a + 1"], "π(1)", "2"),
        (["π(a) := a + 1"], "pi", "pi"),
        # A built-in that yields to a definition gets the name back on an empty one.
        (["ZETA(s) := s + 1"], "ZETA(2)", "3"),
        (["ZETA(s) := s + 1", "ZETA(s) :="], "ZETA(2)", "pi^2/6"),
        (["VAR(x, n, xvar) := x + n + xvar"], "VAR(1, 2, 3)", "6"),
        (["INTERSECTION(u, v) := u"], "INTERSECTION([1], [2])", "[1]"),
        # A pre-defined name of an older utility file is free to define.
        (["HEX(a) := a + 1"], "HEX(1)", "2"),
        (["EXACT(p, q) := p + q"], "EXACT(1, 2)", "3"),
        (["ei(x) := x + 1"], "ei(2)", "3"),
        (["position(e, u) := 0"], "position(c, [a, b])", "0"),
        (["trace := [[0, 0]]", "exp := [20, 20]"], "trace SUB 1 + exp", "[20, 20]"),
        (["trace := [[0, 0]]"], "TRACE([[1, 2], [3, 4]]) + EXP(0)", "6"),
        # Old names compute as the Derive 6 functions.
        ([], "REVERSE_VECTOR([a, b, c])", "[c, b, a]"),
        ([], "DELETE_ELEMENT([a, b, c], 2)", "[a, c]"),
        ([], "REPLACE_ELEMENT(d, [a, b, c], 2)", "[a, d, c]"),
        ([], "INSERT_ELEMENT(d, [a, b, c], 2)", "[a, d, b, c]"),
        ([], "DIMENSION([a, b, c])", "3"),
        ([], "[PRIME(1991), PRIME(1993), PRIME?(1993), PRIME(7, 3)]", (
            "[false, true, true, true]"
        )),
        ([], "SELECT(PRIME(k), k, [3, 5, 7, 9, 11])", "[3, 5, 7, 11]"),
        ([], "[NUMBER(3), NUMBER?(3)]", "[true, true]"),
        ([], "ELEMENT([a, b, c], 2)", "b"),
        ([], "CROSS([a, b, c], [d, e, f])", "[b*f - c*e, c*d - a*f, a*e - b*d]"),
        ([], "[VAR(1, 2, 3), VARIANCE(1, 2, 3)]", "[1, 1]"),
        (
            [
                "list_to_set(v) := IF(v = [], {}, {v SUB 1} UNION "
                "list_to_set(DELETE_ELEMENT(v, 1)))"
            ],
            "list_to_set([3, 1, 3, 2])",
            "{1, 2, 3}",
        ),
        ([], "FIRST([a, 1 + 1])", "a"),
        ([], "MEMBER?(a, [a, 1 + 1])", "true"),
        # A built-in Rederive does not evaluate yet stays as written.
        ([], "INVERSE_MOD(a, 1 + 1)", "INVERSE_MOD(a, 2)"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
async def test_a_name_means_what_derive_6_means_by_it(session, lines, text, expected):
    session.settings.assign("InputMode", "Word")
    for line in lines:
        session.author(line)
    assert (await session.simplify(text)).text == expected


async def test_an_unknown_function_called_with_several_arguments_stays(session):
    session.settings.assign("InputMode", "Word")
    assert (await session.simplify("Plot_Thing(a, 1 + 1)")).text == "Plot_Thing(a, 2)"
    assert "Plot_Thing" not in session.state.functions


@pytest.mark.parametrize(
    "text",
    ["SIN(x) := x + 1", "EI(x, m) := x + m", "pi := 3", "Real := 3", "ROW := 3"],
    ids=str,
)
def test_a_built_in_cannot_be_redefined(session, text):
    with pytest.raises(DeriveSyntaxError):
        session.author(text)
