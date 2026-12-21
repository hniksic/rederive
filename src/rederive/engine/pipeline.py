"""Simplify: the first command built on the engine.

Derive's Simplify aims for a *sufficiently simple* form (no superfluous variables,
roots, functions or reducible degrees) in a normal form, so that two ways of writing the
same thing come back the same. It changes as little as possible, so this is a sequence
of named rewrites rather than a call to `sympy.simplify`, which would pick its own idea
of a nicer expression.

The steps:

1. Evaluate the tree innermost first (`evaluate`): substitute names, apply defined
   functions, and decide each `IF` test before choosing a branch. Sympy's automatic
   evaluation does most of Simplify's basic work along the way.
2. During evaluation, `_evaluate` works out calculus heads, and `_commanded` runs
   `FACTOR`, `EXPAND`, `SOLVE` and `RATE`. A calculus head that won't evaluate is kept,
   so `INT(#e^(x^2), x)` comes back as an integral rather than an error.
3. Reduce the kernels: try each identity and keep it only if it pays (fewer operations
   or one variable fewer), and apply the rules a Collect or Expand mode requires. The
   tables at the end of this module list them all.
4. Put every sum and quotient in normal form (`normal_form`): a sum as a rational
   function of its main generator, a product cancelled but not distributed. This
   always applies; it is why `(x + 1)^9 + y` expands to a polynomial while
   `(y + 1)^9 + x` does not, and why `(x^2 + 2*x*y + y^2)/(x^2 - y^2)` becomes
   `(x + y)/(x - y)`.
5. Follow Derive's spelling conventions: `1/COS(x)^2` as `TAN(x)^2 + 1`, `LN(256)` as
   `8*LN(2)`.
6. Approximate, if the precision mode asks for it.

Every rewrite runs inside a `try`, and one that raises is discarded, keeping the
previous form. Nothing sympy does can turn a valid entry into an error.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import fields, replace
from functools import partial, reduce
from itertools import combinations
from math import gcd, lcm, prod
from typing import NamedTuple

import sympy as sp
from sympy.core.function import AppliedUndef, Application
from sympy.core.mul import _keep_coeff
from sympy.core.relational import Relational
from sympy.functions.elementary.hyperbolic import HyperbolicFunction
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.logic.boolalg import Boolean, BooleanAtom, BooleanFunction
from sympy.simplify.fu import TR2, TR5, TR6, TR7, TR8, TR11

from rederive.engine.approximation import approximated, noting_approximations
from rederive.engine.boundary import DEFAULT_AMOUNT, Amount, Result
from rederive.engine.context import (
    Branch,
    Context,
    Direction,
    DomainKind,
    FileNeeded,
    Notation,
    Precision,
    TrigPower,
)
from rederive.engine.evaluate import (
    Commanded,
    Environment,
    Suspended,
    branched,
    cancelled_over_roots,
    evaluate,
    exact_closed_form,
    exact_number,
    holds_itself,
    limit_by_substitution,
    moving_integrals,
    named_as_declared,
    released,
    released_held,
)
from rederive.engine.enclosure import proved_sign
from rederive.engine.expanding import EXPAND_AMOUNTS, expanded_expression
from rederive.engine.factoring import amount_named, factored_expression
from rederive.engine.fresh import afresh
from rederive.engine.matrix_factoring import MATRIX_AMOUNTS, matrix_product
from rederive.engine.from_sympy import deep, from_sympy
from rederive.engine.integration import agrees, integral, numerically, proved_zero
from rederive.engine.intervals import (
    always_positive,
    covering,
    decided,
    never_negative,
    settled,
)
from rederive.engine.laplace import inverse_transform, transform
from rederive.engine.logarithms import (
    root_of_rational,
    small_power,
    small_rational,
)
from rederive.engine.normal import normal_form, over_one_denominator
from rederive.engine.ordering import ORDER_LIST, main_order
from rederive.engine.printer import is_written, shadowing_built_ins, term_order
from rederive.engine.reach import expands_within_reach
from rederive.engine import budget
from rederive.engine.budget import within
from rederive.engine.rewriting import Rewrite, attempt, forced, larger_than, pays
from rederive.engine.scopes import binding_parts, binds_values
from rederive.engine.sets import SetOf, equal_sets, is_elided, is_set
from rederive.engine.signs import folded_signs, odd_functions_of_signs, polar_logarithms
from rederive.engine.solution_forms import nsolve_head, solutions_head, solve_head
from rederive.engine.solving import minting, oriented, periodic, solutions
from rederive.engine.to_sympy import (
    CALCULUS_HEADS,
    DEGREE,
    Antidifference,
    Added,
    Approx,
    Assign,
    Converter,
    annuity,
    Declare,
    FunDef,
    InOrder,
    Logical,
    MAPPED_OVER_EQUATIONS,
    MovingLimit,
    PlusMinus,
    StringLiteral,
    Subscript,
    Truth,
    ambiguous_products,
    arcs_off_the_line,
    Vector,
    as_condition,
    authored_conditionals,
    conjuncts_of,
    connected,
    digit_count,
    in_written_order,
    is_number,
    is_statement,
    floors_as_residues,
    hurwitz_zeta,
    is_simple,
    Dot,
    Power,
    Quotient,
    simple_constants,
    replaced_in,
    residues_as_floors,
    to_sympy,
    unwritten,
)
from rederive.engine.to_sympy import settled as vectors_settled
from rederive.engine.transforms import InverseLaplace, Laplace
from rederive.engine.vectors import Undifferentiated
from rederive.engine.vocabulary import INVERSE_HYPERBOLIC, in_vocabulary
from rederive.model.expr import Kind, Node
from rederive.syntax import DeriveSyntaxError, parse_expression, write_expression
from rederive.syntax.names import BINDING_FUNCTIONS, SETTING_VALUES, is_arbitrary_integer
from rederive.syntax.state import ParseState

__all__ = ["approx", "approximated", "simplified", "simplify"]


#: `combsimp` is tried only where one of these appears, because on an ordinary
#: polynomial it factors (`x^2 + 2*x` becomes `x*(x + 2)`), which is Factor's job.
_COMBINATORIAL = (sp.factorial, sp.factorial2, sp.binomial, sp.gamma, sp.ff, sp.rf)

#: Maximum expression size for `combsimp`, which compares every pair of factorials.
#: On Derive's `F_0M` (102 operations, half of them symbolic factorials) it takes 23
#: seconds; at this size and below, no corpus expression takes over 0.2 seconds.
_COMBSIMP = 60

#: Maximum number of variables for boolean simplification. Both normal forms come from
#: a truth table, so work and result size double with each variable: six chained
#: `XOR`s give 129 operations, longer than the input. Sympy's own limit of eight is
#: already too high to be useful.
_BOOLEAN_VARIABLES = 5


@deep
@afresh
@noting_approximations
@shadowing_built_ins
def simplify(
    node: Node,
    context: Context | None = None,
    state: ParseState | None = None,
    top: bool | None = None,
) -> Result:
    """Derive's Simplify: `node` in its sufficiently simple form.

    Works on any subtree, so the session can simplify a highlighted subexpression and
    splice the answer back. `state` is the symbol table `node` was read with, which
    spells each of its variables one way (see `named_as_declared`); a session must pass
    its own.

    The author's conditionals are collected up front and passed to the printer, so an
    undecidable one is shown as written (see `authored_conditionals`).

    `top` says whether an equation that is the answer is a top-level one, kept with its
    sides simplified rather than decided (see `top_level_equation`); None reads it from
    `node`.
    """
    context = (context or Context()).fresh()
    node = named_as_declared(node, state)
    whole = _whole_approximation(node, context)
    if whole is not None:
        value, digits = whole
        return approx(value, context, digits, state, top=False)
    assigned = _assigned_approximation(node, context)
    if assigned is not None:
        value, digits = assigned
        return approx(value, context, digits, state, top=False)
    if top is None:
        top = top_level_equation(node)
    if context.precision is Precision.APPROXIMATE and exact_closed_form(node, context):
        # A number simplified exactly, then approximated: rounded once, it keeps the
        # digits that cancel, which rounding its parts would lose (see
        # `exact_closed_form`).
        exact = context.with_precision(Precision.EXACT)
        with minting(exact):
            value = simplified(node, exact, top=top)
        if exact_number(value):
            node = from_sympy(value, exact).node
    if _numerically_solved(node) and context.precision is not Precision.APPROXIMATE:
        return approx(node, context, None, state, top=top)
    with minting(context):
        try:
            value = simplified(node, context, top=top)
        except FileNeeded as needed:
            return _needing(node, state, needed.name)
        # The answer is written under the settings in force when the command ends,
        # which a program may have changed.
        written = context.store.context or context
        return from_sympy(
            value,
            written,
            authored_conditionals(
                node,
                context,
                lambda test: _transform(test, context, True),
                context.store.retested,
            ),
        )


def _needing(node: Node, state: ParseState | None, name: str) -> Result:
    """The answer of a command that ended at a `LOAD` of file `name`, for the session
    to look for (see `FileNeeded`): to a caller with no files to offer, the expression
    as it stands."""
    text = write_expression(node)
    try:
        node = parse_expression(text, state or ParseState()).node
    except DeriveSyntaxError:
        pass
    return Result(node, text, needs=name)


def approx(
    node: Node,
    context: Context | None = None,
    digits: int | None = None,
    state: ParseState | None = None,
    top: bool | None = None,
) -> Result:
    """Simplify with the precision mode set to Approximate.

    This is the same pipeline as `simplify` at a different precision, as the manual
    describes approX. It is also what an `APPROX` call simplifies to.

    """
    context = context or Context()
    approximate = context.with_precision(Precision.APPROXIMATE, digits)
    return simplify(node, approximate, state, top)


def top_level_equation(node: Node) -> bool:
    """Whether an equation `node` comes to is a top-level one, which Simplify keeps
    with its sides simplified, so that it can still be worked on by hand: `2 = 2` stays
    `2 = 2`, where `[2 = 2]` is `[true]`.

    An equation is top-level when it is the whole expression, the result of arithmetic
    on equations or of a function applied to both sides of one (`(x = x + 1) - x` is
    `0 = 1`), the value of a variable, or the right side of an assignment or
    definition. An equation anywhere else is decided where it can be: an element, an
    argument of any other function, a user function's result (`SUBST(a*x + b = 0, x,
    -b/a)` is `true`), an operand of a logical operator, an `IF` test.
    """
    match node.kind:
        case Kind.REL:
            return node.value == "="
        case Kind.NAME:
            return True
        case Kind.SUM | Kind.PRODUCT | Kind.BINOP | Kind.UNOP:
            return any(top_level_equation(child) for child in node.children)
        case Kind.CALL:
            name, *arguments = node.children
            return (
                str(name.value) in _MAPPING_CALLS
                and bool(arguments)
                and top_level_equation(arguments[0])
            )
        case Kind.ASSIGN:
            return (
                node.value == ":="
                and len(node.children) == 2
                and node.children[0].kind is Kind.NAME
                and top_level_equation(node.children[1])
            )
        case Kind.FUNDEF:
            return len(node.children) == 2 and top_level_equation(node.children[1])
    return False


#: The calls whose value for an equation argument is the equation of their values for
#: its sides. POLY_MOD's equation is one of residues, which rearranging over the
#: rationals would misstate: Derive 6.10 gives `3*x + 1 = 2` for `POLY_MOD(3*x + 8 =
#: 9, 7)`, where `x = 1/3` is no residue.
_MAPPING_CALLS = MAPPED_OVER_EQUATIONS | {"DIF", "INT", "POLY_MOD", "POLY_MODS"}


def _whole_approximation(
    node: Node, context: Context
) -> tuple[Node, int | None] | None:
    """The operand and digit count of an expression that is an `APPROX` call.

    Such an expression simplifies to approX of the operand at the given digit count:
    `APPROX(1/2)` gives 0.5 and `APPROX(1/3, 3)` gives 0.333. Nested deeper, the call is
    just the rational it rounds to, so `APPROX(1/2) + 1/3` is 5/6.

    Returns None if the expression isn't such a call or the digit count is unusable,
    leaving it to ordinary Simplify.
    """
    if node.kind is not Kind.CALL:
        return None
    name, *arguments = node.children
    if name.value != "APPROX" or len(arguments) not in (1, 2):
        return None
    if len(arguments) == 1:
        return arguments[0], None
    count = digit_count(simplified(arguments[1], context))
    return None if count is None else (arguments[0], count)


def _assigned_approximation(
    node: Node, context: Context
) -> tuple[Node, int | None] | None:
    """An assignment whose right side is an `APPROX` call, as `b := APPROX(a, 6)`, with
    the call replaced by its operand, and the digit count: it simplifies as approX of
    the assignment, so that the value is shown in digits as the call alone would be."""
    if node.kind is not Kind.ASSIGN or node.value != ":=" or len(node.children) != 2:
        return None
    target, value = node.children
    if target.kind is not Kind.NAME:
        return None
    whole = _whole_approximation(value, context)
    if whole is None:
        return None
    operand, digits = whole
    return replace(node, children=(target, operand)), digits


def _numerically_solved(node: Node) -> bool:
    """Whether the expression calls `NSOLVE` or `NSOLUTIONS`, whose numbers are shown as
    approximations are, whatever the precision: such an entry is simplified as approX
    would. A definition is left alone: its body is computed where it is used."""
    if node.kind in (Kind.ASSIGN, Kind.FUNDEF):
        return False
    if node.kind is Kind.CALL and node.children[0].value in ("NSOLVE", "NSOLUTIONS"):
        return True
    return any(_numerically_solved(child) for child in node.children)


def simplified(
    node: Node, context: Context | None = None, decide: bool = True, top: bool = False
) -> sp.Basic:
    """The simplified expression as sympy, before conversion back to a node.

    `simplify` is this plus `from_sympy`; commands that keep computing can use this to
    avoid printing and reparsing.

    `decide` makes a relation that holds come back as `true`. soLve turns it off: it
    only prepares the equation, and `x = x` decided to `true` would leave nothing to
    solve, where the answer should be `x = @1`.

    `top` keeps an equation that is the answer, or the value of an assignment that is
    the answer, as an equation with its sides simplified (see `top_level_equation`).

    An undecidable conditional stays suspended through all steps, keeping its branches
    as written, and is released as a conditional only at the end. Terms that make up a
    `MOD`, `u - v*FLOOR(u/v)`, are collected into one.
    """
    context = context or Context()
    environment = Environment(
        context,
        decide=lambda test: _decide_simplified(test, context),
        work_out=lambda head: _evaluate(head, context),
        command=_commanded,
        simplify=_argument,
        running=True,
        top=node if top else None,
    )
    token = _simplified_already.set(_Simplified())
    try:
        expression = evaluate(node, environment)
        if context.precision is Precision.APPROXIMATE:
            # Approximating computes the value a held expression stands for.
            expression = released_held(expression, environment)
        if _is_content_form(expression):
            return expression.args[0]
        try:
            settings = context.store.context or context
            result = _transform(expression, settings, decide, top)
            result = floors_as_residues(result)
            result = forced(result, _imaginary_units_out)
            # A command's answer, unwrapped by now, keeps the command's form.
            kept = {
                part
                for command in _commands(expression)
                for part in sp.preorder_traversal(command.args[0])
            }
            result = forced(
                result,
                lambda value: _in_rectangular_form(value, settings, decide, kept),
            )
        except Exception:
            # The evaluated input is still a correct answer.
            result = expression
    finally:
        _simplified_already.reset(token)
    return released(result)


def _imaginary_units_out(value: sp.Basic) -> sp.Basic:
    """`value` with the imaginary unit taken out of each square root of a number or sum
    proved negative, as Derive 6 writes it: `SQRT(1 - SQRT(5))` is `#i*SQRT(SQRT(5) -
    1)`, as `SQRT(-3)` is `SQRT(3)*#i`, so that an answer shows its real and imaginary
    parts. So is `SQRT(a - SQRT(a^2 + 1))` `#i*SQRT(SQRT(a^2 + 1) - a)` for real `a`.

    Sympy splits a root of a negative rational on construction. A root of another
    number stays whole, and the rewrites that collect powers where that is shorter join
    `#i*SQRT(SQRT(5) - 1)` into it, so the answer takes such roots apart at the end. On
    the principal branch `(-a)^(n/2)` is `#i^n*a^(n/2)` for positive `a`.
    """
    if not value.has(sp.Pow):
        return value
    roots = {part for part in sp.preorder_traversal(value) if _root_of_negative(part)}
    # Substituted without evaluating the relations around them, which sympy would
    # decide: a real `x` is never `#i*SQRT(SQRT(5) - 1)`, but the equation stands.
    return replaced_in(
        value, {root: sp.I**root.exp.p * (-root.base) ** root.exp for root in roots}
    )


def _root_of_negative(part: sp.Basic) -> bool:
    """Whether `part` is a power of a number or a sum proved negative to an exponent
    with denominator 2, other than of a rational, which sympy splits itself."""
    if not (part.is_Pow and part.exp.is_Rational and part.exp.q == 2):
        return False
    base = part.base
    if base.is_number:
        return not base.is_Rational and proved_sign(base) == -1
    return base.is_Add and base.is_extended_negative is True


def _in_rectangular_form(
    value: sp.Basic,
    context: Context,
    decide: bool,
    kept: AbstractSet[sp.Basic] = frozenset(),
) -> sp.Basic:
    """`value` with each complex number written as its real part plus its imaginary
    part times `#i`, as Derive 6 writes one: `12^(1/3)*(-1/2 + SQRT(3)*#i/2)` is
    `-12^(1/3)/2 + 2^(2/3)*3^(5/6)*#i/2` there, and `LN(3)/LN(2) + 2*pi*#i/LN(2)` keeps
    its parts apart rather than put them over one denominator. A number may hold
    arbitrary integers, as soLve's families do: `LN(3)/LN(2) + 2*#i*pi*@n1/LN(2)`. One
    with variables is left as it is, and so is a part of `kept`, a command's answer,
    which has the command's form: Derive factors `x^2 - 5*x + 7` over the complex
    numbers as `(x - (5 - SQRT(3)*#i)/2)*(x - (5 + SQRT(3)*#i)/2)`.

    A number already written so, each of its terms real or `#i` times a real, keeps its
    form: `2*SQRT(2) + #i*(2*SQRT(2) - 1)*ZETA(3/2)`. Another has its products
    multiplied out and each term simplified as the number it is, `#i` a factor of each
    term of the imaginary part. A number whose terms hold `#i` otherwise, inside a root,
    say, has no such parts and is left as it is.
    """
    answers = {}
    for number in _complex_numbers(value, kept):
        if _rectangular_terms(number) is not None:
            continue
        terms = _rectangular_terms(sp.expand_mul(number))
        if terms is None:
            continue
        real, imaginary = terms
        written = sp.Add(
            *(_transform(term, context, decide) for term in real),
            *(sp.I * _transform(term, context, decide) for term in imaginary),
        )
        if written != number:
            answers[number] = written
    return replaced_in(value, answers) if answers else value


def _complex_numbers(value: sp.Basic, kept: AbstractSet[sp.Basic]) -> list[sp.Basic]:
    """The outermost sums and products in `value` that are numbers holding `#i`,
    outside a command's answer and the parts of `kept`."""
    found = []
    pending = [value]
    while pending:
        part = pending.pop()
        if isinstance(part, Commanded) or part in kept:
            continue
        if _is_complex_number(part):
            found.append(part)
        else:
            pending.extend(part.args)
    return found


def _is_complex_number(part: sp.Basic) -> bool:
    """Whether `part` is a sum or product holding `#i` and no variable but arbitrary
    integers, nor a calculus head or a conditional, which simplifying again would
    work out again."""
    return (
        isinstance(part, sp.Expr)
        and (part.is_Add or part.is_Mul)
        and part.has(sp.I)
        and all(
            is_arbitrary_integer(getattr(symbol, "name", ""))
            for symbol in part.free_symbols
        )
        and not part.has(*_HELD, sp.Piecewise, AppliedUndef)
    )


def _rectangular_terms(
    number: sp.Basic,
) -> tuple[list[sp.Basic], list[sp.Basic]] | None:
    """The terms of `number`'s real part and those of its imaginary part, or None if a
    term holds `#i` other than as a factor."""
    real, imaginary = [], []
    for term in sp.Add.make_args(number):
        coefficient = term.as_coefficient(sp.I)
        if coefficient is not None and not coefficient.has(sp.I):
            imaginary.append(coefficient)
        elif not term.has(sp.I):
            real.append(term)
        else:
            return None
    return real, imaginary


def _is_content_form(expression: sp.Basic) -> bool:
    """Whether `expression` is a `FACTOR` answer that is a vector's content times the
    vector of cofactors, `10*[1, 10, 100]`, which is the answer as written: the
    product is not carried out."""
    if not isinstance(expression, Commanded):
        return False
    form = expression.args[0]
    return isinstance(form, sp.Mul) and any(
        isinstance(factor, Vector) for factor in form.args
    )


class _Simplified:
    """The expressions `_expression` has simplified during one `simplified` call, in
    `answers`: each by the expression, `decide` and whether it is an argument, with
    what else its answer depends on (see `conditions`).

    ODE.MTH's tests ask about the same long parameters again and again: `F21_SOL` tests
    `MOD` of each of three in two conditions. A program simplifies each value it stores
    (see `_Evaluator._settled` in evaluate.py), so a loop that extends a table stores
    its old elements again at every pass, and finds them here.
    """

    __slots__ = ("answers", "_last")

    def __init__(self) -> None:
        self.answers: dict = {}
        self._last: tuple = (None, None, None, ())

    def conditions(self, context: Context) -> tuple:
        """What simplifying under `context` depends on besides the expression: the
        fields of the context that compare (the settings, and the session's
        declarations, definitions and assignments), and the declarations and
        definitions the command has made so far, each a dict that `Store` replaces
        rather than changes.

        An answer is found by these values, not by the context it was simplified in:
        a program simplifies each value it stores in a context of its own, and a
        declaration it makes leaves the context it runs in the same object."""
        store = context.store
        domains, functions = store.domains, store.functions
        last = self._last
        if last[0] is context and last[1] is domains and last[2] is functions:
            return last[3]
        conditions = (
            *(getattr(context, name) for name in _COMPARED),
            domains,
            functions,
        )
        self._last = (context, domains, functions, conditions)
        return conditions


#: The fields of a context that two contexts compare (see `Context`).
_COMPARED = tuple(field.name for field in fields(Context) if field.compare)

#: The expressions simplified during the `simplified` call in progress.
_simplified_already: ContextVar[_Simplified | None] = ContextVar(
    "_simplified_already", default=None
)


def _argument(value: sp.Basic, context: Context, top: bool = False) -> sp.Basic:
    """`value` simplified as the argument of a built-in that reads its form, as
    Derive simplifies it first: `VARIABLES((a^2*y^2 + a^2*y*z)/(y^2 + y*z))` is `[a]`.

    A calculus head still standing in `value` was tried when it was built, and stays
    as it is: it is held out while the rest is simplified, since simplifying would try
    each integral again and prove each answer by differentiating it back. ODE.MTH
    passes large equations with integrals in them to `FREE`, whose `VARIABLES` call
    took minutes over them.

    `top` keeps an equation `value` is with its sides simplified, as the value of a
    top-level assignment (see `top_level_equation`). Otherwise an equation `value` is
    rearranged as any below the top level is, as in Derive 6.10: a program that assigns `e
    := 2*x + 3 = 5` finds `LHS(e)` to be `x`.
    """
    try:
        heads = value.atoms(*_HELD)
    except Exception:
        heads = set()
    held = {head: sp.Dummy("held") for head in sp.ordered(heads)}
    if held:
        value = value.xreplace(held)
    token = _in_argument.set(True)
    try:
        simplified = _transform(value, context, True, top)
    finally:
        _in_argument.reset(token)
    if held:
        simplified = simplified.xreplace({dummy: head for head, dummy in held.items()})
    return simplified


def _degrees_beside_pi(expression: sp.Basic) -> sp.Basic:
    """`expression` with `deg` written as `pi/180` in every sum that also holds `pi`,
    so that the two kinds of angle meet: `90*deg - pi/2` is 0. An angle in degrees
    elsewhere stays one, `45*deg + x`."""
    if not isinstance(expression, sp.Basic) or not expression.has(DEGREE):
        return expression
    radians = {DEGREE: sp.pi / 180}
    return expression.replace(
        lambda e: e.is_Add and e.has(DEGREE) and e.xreplace({DEGREE: 1}).has(sp.pi),
        lambda e: e.xreplace(radians),
    )


#: Whether an argument is being simplified by `_argument`.
_in_argument: ContextVar[bool] = ContextVar("_in_argument", default=False)

#: Calculus heads `_argument` leaves standing.
_HELD = (sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.Derivative, MovingLimit)


# -- by shape ----------------------------------------------------------------


def _transform(
    expression: sp.Basic, context: Context, decide: bool, top: bool = False
) -> sp.Basic:
    """Simplify one expression according to what kind of thing it is.

    `top` says that an equation `expression` is, or that an assignment assigns, is a
    top-level one, which keeps its form (see `top_level_equation`).
    """
    expression = _degrees_beside_pi(expression)
    if is_simple(expression):
        # Plain data: numbers, strings, truth values, variables, and vectors and sets of
        # them. No step of Simplify changes it; only Approximate rounds its numbers,
        # and Mixed its `pi` and `#e`, which the steps for Mixed approximate.
        if context.precision is Precision.APPROXIMATE:
            return approximated(expression, context)
        if context.precision is not Precision.MIXED or not (
            simple_constants(expression) & _MIXED_APPROXIMATES
        ):
            return expression
    return _transformed(expression, context, decide, top)


#: The constants `is_simple` takes as simple that Mixed precision approximates.
_MIXED_APPROXIMATES = frozenset({sp.pi, sp.E})


def _transformed(
    expression: sp.Basic, context: Context, decide: bool, top: bool = False
) -> sp.Basic:
    """`_transform` of anything but plain data."""
    if isinstance(expression, Relational):
        return _relation(expression, context, decide, top)
    if isinstance(expression, Declare):
        return expression
    if isinstance(expression, (Assign, FunDef)):
        return _definition(expression, context, decide, top)
    if isinstance(expression, Logical):
        return _logical(expression, context, decide)
    if isinstance(expression, sp.Symbol):
        return expression
    if isinstance(expression, Vector) or is_set(expression) or is_elided(expression):
        # A set or ellipsis is rebuilt, so its elements are merged or counted anew.
        return expression.func(
            *(_transform(a, context, decide) for a in expression.args)
        )
    if isinstance(expression, Boolean):
        return _fixed_decided(_boolean(expression, context, decide), context, decide)
    if isinstance(expression, sp.Basic) and expression.has(Truth, AppliedUndef):
        expression = _truths_decided(expression, context, decide)
    return _expression(expression, context, decide)


def _truths_decided(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """`expression` with each relation or logical expression used in its arithmetic, or
    as an argument of a call that stands, simplified, so decided where it can be: `(2 <
    3) - 2` is `true - 2` and `MOD(0 > 4, 0)` is `MOD(false, 0)`. The truth value stays
    in the arithmetic or the call as it is.

    A solving call that stands keeps the relation it was asked to solve in its form,
    decided where it can be but not rearranged (see `_rearranged`): `SOLVE(x^2 = 1, x,
    reals)` isn't `SOLVE(x = -1 OR x = 1, x, reals)`.
    """

    def statement_argument(e: sp.Basic) -> bool:
        return isinstance(e, AppliedUndef) and any(is_statement(a) for a in e.args)

    def arguments_decided(e: sp.Basic) -> sp.Basic:
        token = _keeping_form.set(
            _keeping_form.get() or str(e.func) in _SOLVING_HEADS
        )
        try:
            return e.func(
                *(
                    _transform(a, context, decide) if is_statement(a) else a
                    for a in e.args
                )
            )
        finally:
            _keeping_form.reset(token)

    return expression.replace(
        lambda e: isinstance(e, Truth) or statement_argument(e),
        lambda e: (
            Truth(_transform(e.args[0], context, decide))
            if isinstance(e, Truth)
            else arguments_decided(e)
        ),
    )


#: The solving calls, whose relation keeps its form while the call stands.
_SOLVING_HEADS = frozenset({"SOLVE", "SOLUTIONS", "NSOLVE", "NSOLUTIONS"})

#: Whether the relations being simplified keep their form rather than being rearranged
#: (see `_rearranged`): the argument of a solving call that stands.
_keeping_form: ContextVar[bool] = ContextVar("_keeping_form", default=False)


def _logical(expression: Logical, context: Context, decide: bool) -> sp.Basic:
    """An operator sympy declined, with its operands simplified and joined again.

    An operand may be decided only once simplified: at `c = 3/2`, `MOD(c) AND c >= 2`
    has the comparison false, which decides the conjunction, so `MOD(c - 1/2) = 0 OR
    MOD(c) AND c >= 2` is true there, as in Derive. Operands that are still variables,
    as in a truth table's headings, leave the operator as written.
    """
    word, *operands = expression.args
    simplified = [_transform(operand, context, decide) for operand in operands]
    if any(isinstance(operand, Commanded) for operand in operands) and all(
        isinstance(operand, Boolean) and not isinstance(operand, sp.Expr)
        for operand in simplified
    ):
        # A solution combined with other statements is simplified with them, as the
        # Boolean rules simplify any conjunction: `SOLVE(x^2 = 4, x) AND x > 0` is
        # `x = 2`.
        joined = connected(word.name, simplified)
        if not isinstance(joined, Logical):
            return _transform(joined, context, decide)
    if any(isinstance(operand, BooleanAtom) for operand in simplified) or all(
        isinstance(operand, sp.Integer) for operand in simplified
    ):
        joined = connected(word.name, simplified)
        if not isinstance(joined, Logical):
            return _transform(joined, context, decide)
    return Logical(word, *simplified)


def _relation(
    expression: Relational, context: Context, decide: bool, top: bool = False
) -> sp.Basic:
    """Simplify both sides, and decide the relation if possible.

    `[2 = 2]` gives `[true]` and `[1 = 2]` gives `[false]`. The decision is three-valued,
    so a relation that settles nothing (`x = 2`, or `a*x > a` with no declaration) is
    returned rearranged, its constants on the right (see `_rearranged`). A top-level
    equation (`top`) is not decided by arithmetic: `2 = 2` stays, so that it can still
    be worked on by hand, and so does one between two strings, `"a" = "b"`; `true =
    true` is `true`, as in Derive 6.10. A relation with `?` on a side is `?`, the
    unknown being any value, but for `? = ?`, which holds, and for an equation at the
    top level: `? = 0` stays and `? /= 0` is `?`, as in Derive 6.10. Otherwise values
    whose kinds decide an equation (`compared`, `equal_sets`) decide it there too, so
    an equation of two vectors is the conjunction of the element equations, which are
    below the top level and decided: `[1, 2] = [1, 2]` is `true`. An equation of two
    sets is decided at the top level too, from the values of their elements.

    An ordering is decided only for real sides, since `x < x + 1` means nothing for
    complex `x`. It is decided like an `IF` test, using declared domains. An equation
    is decided by arithmetic only (`_equated`).

    With `decide` off (soLve's pipeline), the sides are simplified and the relation left
    for solving.

    Two sets are equal when they have the same elements, compared by value (see
    `equal_sets`), and an equation of sets is decided at the top level too, as Derive
    decides `{1, 2} = {2, 1}`; where the elements' equality is undecided, as in `{x} =
    {1}`, the equation stands. Two vectors, two strings, and a vector or string and a
    value of another kind are compared as `compared` says.

    For soLve, two vectors of the same length are equated element by element, as section
    8.5 uses to read off a solved system: `[[x], [y], [z]] = A^-1 . b` gives three
    equations (see `_spread`). An ordering of two vectors of the same shape is the
    vector of its elements' orderings (see `_ordered_elementwise`).
    """
    left = _transform(expression.lhs, context, decide)
    right = _transform(expression.rhs, context, decide)
    if top and expression.func is sp.Eq and (
        left == right
        and not isinstance(left, Vector | BooleanAtom)
        and not is_set(left)
        or isinstance(left, StringLiteral)
        and isinstance(right, StringLiteral)
    ):
        return sp.Eq(left, right, evaluate=False)
    if decide and expression.func in (sp.Eq, sp.Ne) and _declared_vector_string(
        (left, right), context
    ):
        # A string declared a vector is a vector variable: `"IRR" = [10, 20]` stands.
        return expression.func(left, right, evaluate=False)
    if decide and expression.func in (sp.Eq, sp.Ne):
        verdict = equal_sets(left, right, lambda one, other: _same(one, other, context))
        if verdict is not None:
            return sp.true if verdict == (expression.func is sp.Eq) else sp.false
        if isinstance(left, SetOf) and isinstance(right, SetOf):
            return expression.func(left, right, evaluate=False)

        def element(func, one: sp.Basic, other: sp.Basic) -> sp.Basic:
            return _stated(func, one, other, context, decide)

        found = compared(expression.func, left, right, element)
        if found is not None:
            if not isinstance(found, BooleanAtom) and any(
                isinstance(side, BooleanAtom) for side in (left, right)
            ):
                # The statement or its negation, simplified as a statement is: `(x AND
                # y) = false` is `NOT x OR NOT y`, as in Derive 6.10.
                return _transform(found, context, decide)
            return found
    spread = _spread(expression.func, left, right, context, decide)
    if spread is not None:
        return spread
    if decide:
        ordered = _ordered_elementwise(expression.func, left, right, context)
        if ordered is not None:
            return ordered
        if expression.func not in (sp.Eq, sp.Ne) and any(
            isinstance(one, Vector) and _scalar_valued(other, context)
            for one, other in ((left, right), (right, left))
        ):
            # A vector and a number aren't ordered: `[1, 2] < 3` is `?`, and so is `[1,
            # 2] < x`, an undeclared variable being real, as in Derive 6.10.
            return sp.nan
    if isinstance(left, Vector) or isinstance(right, Vector):
        return expression.func(left, right, evaluate=False)
    keep = top and expression.func is sp.Eq
    return _stated(expression.func, left, right, context, decide and not keep)


def _ordered_elementwise(
    func, left: sp.Basic, right: sp.Basic, context: Context
) -> Vector | None:
    """An ordering between two vectors of the same shape as the vector of its elements'
    orderings, each decided where it can be: `[1, 2] <= [3, 4]` is `[true, true]`, as in
    Derive. None for an equation, or for sides of other shapes, which stand."""
    if func in (sp.Eq, sp.Ne) or not isinstance(left, Vector):
        return None
    if not isinstance(right, Vector) or len(left.args) != len(right.args):
        return None
    elements = []
    for one, other in zip(left.args, right.args, strict=True):
        if isinstance(one, Vector) or isinstance(other, Vector):
            element = _ordered_elementwise(func, one, other, context)
        elif isinstance(one, sp.Expr) and isinstance(other, sp.Expr):
            element = _stated(func, one, other, context, True)
        else:
            element = None
        if element is None:
            return None
        elements.append(element)
    return Vector(*elements)


def _same(one: sp.Basic, other: sp.Basic, context: Context) -> bool | None:
    """Whether two elements of sets are equal for every value of their variables: True
    or False where that is decided, None where it isn't (see `equal_sets`)."""
    if one == other:
        return True
    verdict = equal_sets(one, other, lambda u, v: _same(u, v, context))
    if verdict is not None:
        return verdict
    if is_set(one) or is_set(other):
        # A set is no number: `{{1}} = {1}` is false, as in Derive 6.10.
        number = other if is_set(one) else one
        if is_set(number) or isinstance(number, Vector):
            return None
        return False if _scalar_valued(number, context) else None

    def element(func, u: sp.Basic, v: sp.Basic) -> sp.Basic:
        return _stated(func, u, v, context, True)

    found = compared(sp.Eq, one, other, element)
    if found is None and isinstance(one, sp.Expr) and isinstance(other, sp.Expr):
        found = _stated(sp.Eq, one, other, context, True)
    return True if found is sp.true else False if found is sp.false else None


def _declared_vector_string(sides: tuple[sp.Basic, ...], context: Context) -> bool:
    """Whether one of `sides` is a string declared a vector variable, beside a vector."""
    if not any(isinstance(side, Vector) for side in sides):
        return False
    return any(
        isinstance(side, StringLiteral)
        and context.domain(f'"{side.name}"').kind is DomainKind.VECTOR
        for side in sides
    )


def compared(
    func,
    left: sp.Basic,
    right: sp.Basic,
    element: Callable[..., sp.Basic],
) -> sp.Basic | None:
    """An equation or inequation of values whose kinds decide it, or None.

    Two vectors are equal when their elements are pairwise: `[a, b] = [c, d]` is `a = c
    AND b = d`, each element equation made by `element` (decided where it can be), so a
    matrix is compared element by element; `/=` gives the disjunction of the element
    inequations. Vectors of different lengths, at any depth, are different. A vector is
    never a number, a string, a set or a truth value. Two strings are equal exactly when
    their texts are, case counting, and a string is never a vector, a set or a truth
    value (see `_another_kind`). Two truth values are equal when they are the same, and
    a statement equals `true` where it holds and `false` where it fails: `(x > 1) =
    false` is `x <= 1`, and `(x AND y) = true` is `x AND y`. A number, or an expression
    in variables, which are numbers, equals neither truth value: `x = true` is false
    (see `_number_valued`). Two value words of settings are equal exactly when
    they are the same word: `Precision = Exact` is decided. The unknown `?` equals
    itself and no string, vector or set; beside a number or a variable nothing is
    decided, the unknown being any number (see `_stated`). A vector or string beside a
    variable stands.
    """
    if func not in (sp.Eq, sp.Ne):
        return None
    equal = func is sp.Eq

    def verdict(same: bool) -> sp.Basic:
        return sp.true if same == equal else sp.false

    if left is sp.nan or right is sp.nan:
        other = right if left is sp.nan else left
        if other is sp.nan:
            return verdict(True)
        if isinstance(other, (Vector, StringLiteral)) or is_set(other):
            return verdict(False)
        return None
    if isinstance(left, Vector) and isinstance(right, Vector):
        if left.size() != right.size():
            return verdict(False)
        links = []
        for one, other in zip(left.args, right.args, strict=True):
            link = compared(func, one, other, element)
            if link is not None:
                links.append(link)
            elif isinstance(one, BooleanAtom) and isinstance(other, BooleanAtom):
                links.append(verdict(one is other))
            elif isinstance(one, sp.Expr) and isinstance(other, sp.Expr):
                links.append(element(func, one, other))
            else:
                # A relation is compared with nothing: `[x = 1] = [1]` stands.
                return None
        return sp.And(*links) if equal else sp.Or(*links)
    if isinstance(left, StringLiteral) and isinstance(right, StringLiteral):
        return verdict(left.name == right.name)
    if isinstance(left, BooleanAtom) and isinstance(right, BooleanAtom):
        return verdict(left is right)
    for one, other in ((left, right), (right, left)):
        if is_number(other) and is_statement(one):
            # A statement is a truth value, which is no number: `[x = 1] = [1]` is
            # false. A logical operator on variables may be bitwise on numbers, so
            # `(n AND d) = 0` stands.
            #
            # Derive 6.10 gives `false` for `(n AND d) = 0`, and so 2 for `IF((n AND d)
            # = 0, 1, 2, 3)` and for `IF((12 AND d) = 0, 1, 2, 3)`. Rederive leaves the
            # relation standing, and the conditionals are 3: for integers AND is bitwise,
            # and `12 AND 1` is 0, so the relation holds for `d = 1`. This departure is
            # the maintainer's decision, made after reviewing Derive's answer; don't
            # change it to follow Derive without asking.
            #
            # Derive 6.10 gives `x = 1` for `(x = 1) = 1`, as if 1 were `true`. Rederive
            # gives `false`. Derive's own tests read a number `u` as the test `u = 0`
            # (`IF(1, a, b)` is `b`, `IF(0, a, b)` is `a`), so by its own reading 1 is the
            # opposite of `true`; and Derive writes the input back as the chain `x = 1 =
            # 1`, which suggests the answer comes from reading it as one. A statement is
            # no number, so it equals 1 for no `x`.
            return verdict(False)
        if not isinstance(one, BooleanAtom):
            continue
        if is_statement(other) or isinstance(other, Logical | BooleanFunction):
            return other if (one is sp.true) == equal else connected("NOT", [other])
        if _number_valued(other):
            return verdict(False)
    if _is_value_word(left) and _is_value_word(right):
        return verdict(left.name == right.name)
    for one, other in ((left, right), (right, left)):
        if isinstance(one, (Vector, StringLiteral)) and _another_kind(one, other):
            return verdict(False)
    return None


def _number_valued(value: sp.Basic) -> bool:
    """Whether `value` is a number or an expression in variables, which are numbers (an
    undeclared variable is real), so that it equals no truth value: `x = true` is
    false. A logical operator on variables is a statement (see `compared`), and a
    variable declared Logical, a string, a value word or a truth value used in
    arithmetic is none of these."""
    return (
        isinstance(value, sp.Expr)
        and not isinstance(value, Logical | Truth | StringLiteral)
        and not value.has(Truth, Logical)
        and not _is_value_word(value)
        and not is_statement(value)
        and not any(
            isinstance(symbol, StringLiteral) or is_statement(symbol)
            for symbol in value.free_symbols
        )
    )


def _scalar_valued(value: sp.Basic, context: Context) -> bool:
    """Whether `value` is a number or an expression in variables that are numbers: each
    undeclared or declared a number, none a vector, set or truth value."""
    if isinstance(value, Vector) or is_set(value):
        return False
    return _number_valued(value) and all(
        isinstance(symbol, sp.Symbol) and context.domain(symbol.name).kind.is_scalar
        for symbol in value.free_symbols
    )


def _is_value_word(value: sp.Basic) -> bool:
    """Whether `value` is a value word of a setting, such as `Exact`: a reserved name
    that stands for itself, so that two are equal exactly when they are the same."""
    return type(value) is sp.Symbol and value.name in SETTING_VALUES


def _another_kind(value: sp.Basic, other: sp.Basic) -> bool:
    """Whether `other` is a value of another kind than the vector or string `value`: a
    truth value, a set, a string or vector unlike it, or for a vector a number. A
    string beside a number is an equation in a string variable, as strings are in
    arithmetic: `APPROX(SUBST("dz" = x*"dx", [x, "dx"], [2, 0.004]))` is `"dz" =
    0.008`."""
    if isinstance(other, BooleanAtom) or isinstance(other, SetOf):
        return True
    if isinstance(other, (Vector, StringLiteral)):
        return type(other) is not type(value)
    return (
        isinstance(value, Vector)
        and isinstance(other, sp.Expr)
        and other.is_number is True
    )


def _spread(
    func, left: sp.Basic, right: sp.Basic, context: Context, decide: bool
) -> sp.Basic | None:
    """An equation between two vectors, for soLve, applied element by element.

    Returns None unless both sides are nonempty vectors of the same length, of
    expressions rather than relations or truth values. Elements that are vectors on
    both sides are related the same way, if they can be, so the result keeps the sides'
    shape.
    """
    if func is not sp.Eq:
        return None
    if not isinstance(left, Vector) or not isinstance(right, Vector):
        return None
    if len(left.args) != len(right.args) or not left.args:
        return None
    if not all(isinstance(e, sp.Expr) for e in (*left.args, *right.args)):
        return None
    related = []
    for one, other in zip(left.args, right.args, strict=True):
        spread = _spread(func, one, other, context, decide)
        related.append(
            _stated(func, one, other, context, decide) if spread is None else spread
        )
    return Vector(*related)


def _stated(
    func, left: sp.Basic, right: sp.Basic, context: Context, decide: bool
) -> sp.Basic:
    """Build a relation of two simplified sides, decided where possible.

    A relation with `?` on a side is `?` in every precision, as in Derive 6.10: the
    unknown may be any value, so `? /= 0` and `ABS(?) >= 0` are `?`.
    """
    try:
        relation = func(left, right, evaluate=False)
    except Exception:
        relation = func(left, right)
    if not (decide and isinstance(relation, Relational)):
        return relation
    if not _comparable(relation):
        if relation.has(sp.nan):
            return sp.nan
        return _rearranged(relation, context)
    held = _answered(relation, context)
    if held is None:
        return _rearranged(_against_zero(relation), context)
    return sp.true if held else sp.false


def _rearranged(relation: Relational, context: Context) -> sp.Basic:
    """An undecided relation with its constants on the right and its variables on the
    left, as the RelationalOperators page of Derive's help puts it, and solved where
    the left side is one variable that can be taken out of it.

    1. A relation with only a number on one side has the number on the right: `3 = x`
       is `x = 3`, and `5 > x + y` is `x + y < 5`.
    2. Number terms on the left move to the right; terms holding a variable stay on
       their side: `2*x - 3 <= 5*x` is `2*x <= 5*x + 3`.
    3. The left side is divided by its numeric content, turning an inequality around
       for a negative number, the content taking the sign of the leading term in the
       order a sum is written in (see `printer.term_order`): `2*x + 4*y < 6` is `x + 2*y
       < 3`, `-2*x >= 4` is `x <= -2`, and `y - x > 2` is `x - y < -2`, as in Derive
       6.10. It is never divided by a symbolic factor, whose sign is unknown: `a*x > a`
       stays.
    4. If the left side is then one variable occurring once, under operations that can
       be undone, and the right side a number, the relation is solved for the variable
       (see `_solved_alone`): `x^2 + 3 < 5` is `-SQRT(2) < x < SQRT(2)`.

    Only a relation a caller decides comes here, so an equation that is the answer
    (see `top_level_equation`) keeps its form: `x + 2 = 5` stays, `[x + 2 = 5]` is `[x
    = 3]`. An equation that is the whole answer only once computed is rearranged, as
    in Derive 6.10: with `F(u) := u`, `F(x + 2 = 5)` is `x = 3`, and `DSOLVE1(2*x*y, 1 +
    x^2, x, y, 0, 1)` is `x^2*y + y = 1`. So is an equation a program stores. The relation
    of a solving call that stands keeps its form (see `_keeping_form`). The test of a
    conditional is rearranged, as in Derive 6.10: `IF(2*x < 4, a, b)` is `IF(x < 2, a,
    b)`. Each step gives a relation that holds for the same values as the one before, an
    ordering holding only where both its sides are real.
    """
    if not isinstance(relation, Relational) or _keeping_form.get():
        return relation
    left, right = relation.args
    if not _arranged_side(left) or not _arranged_side(right):
        return relation
    func = type(relation)
    if not left.free_symbols:
        if not right.free_symbols:
            return relation
        func, left, right = _MIRRORED[func], right, left
    terms = sp.Add.make_args(left)
    numbers = [term for term in terms if not term.free_symbols]
    if not isinstance(relation, sp.Equality | sp.Unequality) and not all(
        _real_number(number) for number in numbers
    ):
        # An ordering holds only between reals, so a number that isn't real stays where
        # it was written: at `x = 1 - #i`, `x + #i < 3` holds and `x < 3 - #i` doesn't.
        return relation
    if numbers:
        moved = sp.Add(*numbers)
        left, right = left - moved, right - moved
    content, primitive = left.as_content_primitive()
    leading = term_order(sp.Add.make_args(primitive), context.order)[0]
    if leading.could_extract_minus_sign():
        content, primitive = -content, -primitive
        func = _MIRRORED[func]
    if content != 1:
        left, right = primitive, right / content
    if left == relation.lhs and right == relation.rhs and func is type(relation):
        rearranged = relation
    else:
        right = normal_form(right, context.order, over_numbers=False)
        rearranged = func(left, right, evaluate=False)
    solved = _solved_alone(rearranged, context)
    return rearranged if solved is None else solved


#: Each relation with its sides swapped, or negated: `a < b` is `b > a` and `-a > -b`.
_MIRRORED = {
    sp.Eq: sp.Eq,
    sp.Ne: sp.Ne,
    sp.StrictLessThan: sp.StrictGreaterThan,
    sp.StrictGreaterThan: sp.StrictLessThan,
    sp.LessThan: sp.GreaterThan,
    sp.GreaterThan: sp.LessThan,
}


def _arranged_side(side: sp.Basic) -> bool:
    """Whether `side` is a side of a relation `_rearranged` rearranges: an expression
    in variables, finite and known, with no string in it."""
    return (
        isinstance(side, sp.Expr)
        and not side.has(sp.nan, sp.oo, -sp.oo, sp.zoo)
        and not any(isinstance(symbol, StringLiteral) for symbol in side.free_symbols)
    )


def _solved_alone(relation: Relational, context: Context) -> sp.Basic | None:
    """`relation`, whose left side holds one real variable once and whose right side is
    a real number, solved for the variable, or None.

    The variable may sit under sums and products with real numbers, numeric powers
    (roots and `1/x` among them), ABS and LN, as `_undone` describes. An exponential is
    not inverted: `2^x < 8` and `#e^x < 2` stay, as in Derive.

    The relation is solved over the reals, an undeclared variable being real. Where a
    side has no real value, as `SQRT(x)` for negative `x`, an ordering doesn't hold,
    nor does an equation with a real number: `SQRT(x) < 2` is `0 <= x < 4`, and
    `[x^2 = -4]` is `[false]`, as in Derive 6.10 and as `IF(x^2 = -4, 1, 2, 3)` is 2.
    An inequation is the negation of the equation: `x^2 /= 4` is `x /= -2 AND x /= 2`.
    """
    left, right = relation.args
    if right.free_symbols or right.is_extended_real is not True:
        return None
    if right.is_finite is not True or len(left.free_symbols) != 1:
        return None
    (variable,) = left.free_symbols
    if left == variable:
        return None
    if not isinstance(variable, sp.Symbol) or variable.is_real is not True:
        return None
    if sum(1 for node in sp.preorder_traversal(left) if node == variable) != 1:
        return None
    conditions = _undone(left, variable, context.branch)
    if conditions is None:
        return None
    func = sp.Eq if isinstance(relation, sp.Unequality) else type(relation)
    domain: sp.Set = sp.S.Reals
    branch = context.branch
    try:
        for condition in conditions:
            domain = domain.intersect(
                _solved_set(type(condition), *condition.args, variable, branch)
            )
        found = _solved_set(func, left, right, variable, branch).intersect(domain)
    except Exception:
        return None
    if not _plain_set(found):
        return None
    if isinstance(relation, sp.Unequality):
        if not isinstance(found, sp.FiniteSet) and found is not sp.S.EmptySet:
            return None
        return sp.And(*(sp.Ne(variable, value, evaluate=False) for value in found))
    try:
        return _described(found, variable)
    except Exception:
        return None


def _solved_set(
    func, left: sp.Expr, right: sp.Expr, variable: sp.Symbol, branch: Branch
) -> sp.Set:
    """The real values of `variable` at which `func(left, right)` holds, `left` holding
    `variable` once and `right` a number (see `_solved_alone`).

    Under Real a fractional power with an odd denominator is the real root, which is
    real for every real base: `x^(1/3) < 2` is `x < 8` and `x^(1/3) = -2` is `x = -8`,
    as in Derive 6.10. The outermost such power `u^(p/q)` is taken as `t^p` for the real
    root `t` of `u`, and the relation is solved for `t`; since `t` runs once over the
    reals as `u = t^q` does, the values of `u` are those of `t` raised to `q`, ends and
    points alike, and `u` is solved for in turn.
    """
    # SymPy issue, still in 1.15.0rc3: for a real `x`, `solveset` reads `x**(1/3)` as
    # the real cube root, but not `x**(-1/3)` (`x**(-1/3) < 2` is `Interval.open(1/8,
    # oo)`, without the negative numbers) or `x**(5/3)` (`Eq(x**(5/3), -32)` is
    # `EmptySet`), nor `Abs(x)**(2/3)` (`Abs(x)**(2/3) < 4` is all reals); and
    # `imageset(Lambda(t, t**3), Interval.open(-oo, 0))` is closed at 0. The root is
    # taken apart by hand, with only integer powers left to sympy.
    root = None
    if branch is Branch.REAL:
        root = next(
            (
                node
                for node in sp.preorder_traversal(left)
                if isinstance(node, sp.Pow)
                and node.base.has(variable)
                and node.exp.is_Rational
                and not node.exp.is_Integer
                and node.exp.q % 2 == 1
            ),
            None,
        )
    if root is None:
        return sp.solveset(func(left, right), variable, sp.S.Reals)
    base, exponent = root.args
    root_value = sp.Dummy("t", real=True)
    outer = sp.solveset(
        func(left.xreplace({root: root_value**exponent.p}), right),
        root_value,
        sp.S.Reals,
    )
    if not _plain_set(outer):
        raise ValueError(f"no plain solution for {root_value}: {outer}")
    q = exponent.q
    found: sp.Set = sp.S.EmptySet
    pieces = outer.args if isinstance(outer, sp.Union) else (outer,)
    for piece in pieces:
        if piece is sp.S.EmptySet:
            continue
        if isinstance(piece, sp.FiniteSet):
            for value in piece:
                found = found.union(_solved_set(sp.Eq, base, value**q, variable, branch))
            continue
        part: sp.Set = sp.S.Reals
        if piece.start.is_finite:
            above = sp.StrictGreaterThan if piece.left_open else sp.GreaterThan
            part = part.intersect(
                _solved_set(above, base, piece.start**q, variable, branch)
            )
        if piece.end.is_finite:
            below = sp.StrictLessThan if piece.right_open else sp.LessThan
            part = part.intersect(
                _solved_set(below, base, piece.end**q, variable, branch)
            )
        found = found.union(part)
    return found


def _described(found: sp.Set, variable: sp.Symbol) -> sp.Basic:
    """The relation saying that `variable` lies in `found`, its pieces from left to
    right: `x < -2 OR x > 2`, and `-2 < x < 2` for an interval."""
    if found is sp.S.EmptySet:
        return sp.false
    if found is sp.S.Reals:
        return sp.true
    pieces = found.args if isinstance(found, sp.Union) else (found,)
    parts: list[tuple[sp.Basic, sp.Basic]] = []
    for piece in pieces:
        if isinstance(piece, sp.FiniteSet):
            parts.extend(
                (value, sp.Eq(variable, value, evaluate=False)) for value in piece
            )
        else:
            parts.append((piece.inf, oriented(piece.as_relational(variable))))
    parts.sort(key=lambda part: part[0])
    return in_written_order(sp.Or, [relation for _, relation in parts])


def _plain_set(found: sp.Basic) -> bool:
    """Whether `found` is a set of reals written with intervals and finitely many
    points, which a relation can describe."""
    if isinstance(found, sp.Union):
        return all(_plain_set(part) for part in found.args)
    return isinstance(found, sp.Interval | sp.FiniteSet) or found in (
        sp.S.EmptySet,
        sp.S.Reals,
    )


def _undone(
    expression: sp.Expr, variable: sp.Symbol, branch: Branch
) -> list[Relational] | None:
    """The conditions under which `expression`, which holds `variable` once, is real
    where solving over the reals takes it to be (see `_solved_alone`), or None if it
    can't be undone.

    Each step from the outside in is a sum or product with a real number, a numeric
    power, ABS or LN. A logarithm or fractional power of a negative number has no real
    value, nor do the sums, products and logarithms of that value, so the relation
    fails there whatever sympy reads into it; a power or ABS of a value that may not be
    real might be real again (`ABS(LN(-1))` is pi), so the operand of each must be real
    wherever it is defined.

    A fractional power under Principal (and one with an even denominator under Real)
    is real only where its base is not negative: that is a condition, since sympy
    solves `x^(1/3) < 2` as `x < 8` and `x^(1/3) = -2` as `x = -8`, though the
    principal `(-1)^(1/3)` is `1/2 + SQRT(3)*#i/2`. Under Real an odd root of a
    negative number is real, so it is no condition (see `_solved_set`). Under Any a
    fractional power is not undone.
    """
    # SymPy issue, still in 1.15.0rc3: for a real `x`, `solveset(x**(1/3) < 2, x,
    # Reals)` is `Interval.open(-oo, 8)`, reading the power as the real cube root,
    # while `(-1)**(1/3)` evaluates to the principal root `1/2 + sqrt(3)*I/2`. The
    # condition on the base keeps the principal reading.
    conditions: list[Relational] = []
    node = expression
    while node != variable:
        if isinstance(node, sp.Add | sp.Mul):
            inner = [arg for arg in node.args if arg.has(variable)]
            constants = [arg for arg in node.args if not arg.has(variable)]
            if len(inner) != 1 or not all(_real_number(arg) for arg in constants):
                return None
            node = inner[0]
        elif isinstance(node, sp.Pow):
            base, exponent = node.args
            if not exponent.is_Rational or not _real_valued(base, variable):
                return None
            if not exponent.is_Integer:
                if branch is Branch.ANY:
                    return None
                if branch is not Branch.REAL or exponent.q % 2 == 0:
                    conditions.append(base >= 0 if exponent > 0 else base > 0)
            node = base
        elif isinstance(node, sp.Abs):
            if not _real_valued(node.args[0], variable):
                return None
            node = node.args[0]
        elif isinstance(node, sp.log) and len(node.args) == 1:
            node = node.args[0]
        else:
            return None
    return conditions


def _real_number(value: sp.Basic) -> bool:
    """Whether `value` is a finite real number."""
    return (
        isinstance(value, sp.Expr)
        and not value.free_symbols
        and value.is_extended_real is True
        and value.is_finite is True
    )


def _real_valued(expression: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `expression` is real wherever it is defined, for a real `variable`: made
    of it and real numbers by sums, products, integer powers and ABS."""
    if expression == variable or _real_number(expression):
        return True
    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        return exponent.is_Integer and _real_valued(base, variable)
    if isinstance(expression, sp.Add | sp.Mul | sp.Abs):
        return all(_real_valued(arg, variable) for arg in expression.args)
    return False


def _against_zero(relation: Relational) -> Relational:
    """An ordering of two rational multiples of one real expression as that expression's
    comparison with 0, or the relation as it stands.

    `c*u > d*u` holds exactly where `(c - d)*u > 0`, which is `u > 0` for `c > d` and
    `u < 0` for `c < d`: an integral between `-p` and `p` splits on `p > -p`, which is
    `p > 0`.
    """
    if isinstance(relation, (sp.Equality, sp.Unequality)):
        return relation
    left, right = relation.args
    if left.is_number or right.is_number:
        return relation
    ratio = attempt(left / right, sp.cancel)
    if ratio is None or not ratio.is_Rational or ratio == 1:
        return relation
    content, primitive = right.as_content_primitive()
    sign, u = primitive.as_coeff_Mul()
    if u.could_extract_minus_sign():
        sign, u = -sign, -u
    d = content * sign
    c = ratio * d
    if c > d:
        return relation.func(u, 0, evaluate=False)
    return relation.func(0, u, evaluate=False).reversed


def _answered(relation: Relational, context: Context) -> bool | None:
    """Whether a relation is definitely true or false, or None if undecided.

    Equations are decided by arithmetic alone (`_equated`). Orderings are decided like
    an `IF` test, including declared domains, since domains are about where on the line
    a value lies.
    """
    if isinstance(relation, (sp.Equality, sp.Unequality)):
        return _equated(relation, context)
    return _decide(relation, context)


def _equated(relation: Relational, context: Context) -> bool | None:
    """Whether the two sides of an equation are equal, by arithmetic alone.

    Like the original, this ignores declared domains. `x = #i` (from a quadratic with a
    negative discriminant) stands whatever `x` is declared as, and so does
    `ABS(x) + 1 = 0`, which no real satisfies.

    The equation is decided when the difference of the sides is a number: zero means
    equal, a nonzero real means not. A non-real difference decides nothing, as in the
    original: `#i = 1` and `2*#i = #i` both stand.

    Vectors of mismatched shapes, or a vector and a scalar, have no difference. Two
    vectors are different values once they hold no variables: `[1, 2] = [1, 2, 3]` is
    false, while `[x, y] = [1, 2, 3]` stands. A vector and a scalar stand, as in Derive:
    `[1, 2, 2] = 7` stays as written, which TENSOR.MTH's `NZEL_T` relies on to build
    equations of indices and elements.
    """
    if any(isinstance(side, Vector) for side in relation.args):
        if relation.free_symbols or not all(
            isinstance(side, Vector) for side in relation.args
        ):
            return None
        same = relation.lhs == relation.rhs
        return same is isinstance(relation, sp.Equality)
    same = _one_value(relation, context)
    if same is None:
        return None
    return same is isinstance(relation, sp.Equality)


def _one_value(relation: Relational, context: Context) -> bool | None:
    """Whether the two sides of an equation are the same value.

    Identical sides are equal even without a difference to take (`inf = inf`,
    `true = true`). Otherwise the difference is simplified with the pipeline's rewrites,
    so that `SIN(x)^2 + COS(x)^2 = 1` is decided too, and then put in normal form, which
    multiplies out and cancels: `(x + 1)^2 = x^2 + 2*x + 1` is decided, as is any
    equation whose sides simplify to the same value, and the sides are equal where
    Simplify would make their difference 0. A difference still in a variable decides
    nothing: the equation may hold for some values and not others.
    """
    if relation.lhs == relation.rhs:
        return True
    difference = attempt(relation, lambda r: _rewritten(r.lhs - r.rhs, context))
    if difference is not None and not difference.is_number:
        difference = normal_form(difference, context.order, over_numbers=False)
    if difference is None or not difference.is_number:
        return None
    # A variable beside an infinity is absorbed by it, so `x = inf` leaves `x` free.
    if difference.is_finite is not True and relation.free_symbols:
        return None
    if difference.is_zero:
        return True
    if difference.is_zero is False and difference.is_extended_real is True:
        return False
    return None


def _comparable(relation: Relational) -> bool:
    """Whether this relation can be decided at all.

    A side containing `?` is unknown, so nothing can be decided about it, even though
    sympy would find two `?` to be the same object.

    Orderings need both sides known to be real, since only the reals are ordered.
    Equality has no such condition.
    """
    if relation.has(sp.nan):
        return False
    if isinstance(relation, (sp.Equality, sp.Unequality)):
        return True
    return all(side.is_extended_real is True for side in relation.args)


def _definition(
    expression: sp.Basic, context: Context, decide: bool, top: bool = False
) -> sp.Basic:
    """Simplify the value of an assignment or function definition.

    The first two arguments, the name and the defining operator, are left untouched so
    the line still reads as a definition. `top` keeps an equation that is the value.
    """
    head, operator, *value = expression.args
    return expression.func(
        head, operator, *(_transform(part, context, decide, top) for part in value)
    )


def _boolean(expression: Boolean, context: Context, decide: bool) -> sp.Basic:
    """Simplify relations joined by boolean operators.

    `6 >= -2*x AND 3*x /= -9` involves one variable, so its simplest form is the range
    it describes. Otherwise (several variables, or non-relation operands) boolean
    algebra runs: `p XOR q` is rewritten in the other operators, `p OR NOT p` becomes
    `true`, and a conjunct common to every disjunct is factored out. The result keeps
    its shape, with its operands simplified.

    The equations of a system's solution keep their order, that of its variables. A
    statement the user wrote keeps the order of its operands where the algebra leaves
    them standing; where it rewrites them, the result has sympy's order.
    """
    if getattr(expression, "in_order", False):
        return expression.func(*(_transform(a, context, decide) for a in expression.args))
    written = expression if getattr(expression, "keeps_order", False) else None
    expression = unwritten(expression)
    solved = _reduced(expression)
    if solved is not None:
        return solved
    expression = _algebra(expression)
    if not isinstance(expression, Boolean) or not expression.args:
        # An atom (`p OR NOT p` -> `true`, `p AND (p OR q)` -> `p`) has nothing left
        # to simplify, and passing it to `_transform` would just loop back here.
        return expression
    if written is not None and _standing(expression, written):
        try:
            return in_written_order(
                type(expression),
                [_transform(a, context, decide) for a in written.args],
            )
        except Exception:
            return written
    try:
        return expression.func(
            *(_transform(a, context, decide) for a in expression.args)
        )
    except Exception:
        return expression


def _fixed_decided(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """A conjunction with each member decided that the values its equations fix decide.

    A conjunct `x = c`, `c` a number, fixes `x`, and the conjunction holds only where
    the other members hold at `c`: `LN(x) = 1 AND SIN(x) = 0` is `x = #e AND SIN(#e) =
    0`, which is false. A member that holds at `c` drops out; one that stays undecided
    is kept at `c`, as in Derive 6.10: `x = 2 AND y > x` is `x = 2 AND y > 2`.
    """
    if not decide or not isinstance(expression, sp.And):
        return expression
    fixed: dict[sp.Basic, sp.Basic] = {}
    fixing = set()
    for member in expression.args:
        if (
            isinstance(member, sp.Equality)
            and isinstance(member.lhs, sp.Symbol)
            and not isinstance(member.lhs, StringLiteral)
            and member.lhs not in fixed
            and isinstance(member.rhs, sp.Expr)
            and not member.rhs.free_symbols
            and not member.rhs.has(sp.nan)
        ):
            fixed[member.lhs] = member.rhs
            fixing.add(member)
    if not fixed:
        return expression
    kept = []
    for member in expression.args:
        if member in fixing or not member.free_symbols & fixed.keys():
            kept.append(member)
            continue
        try:
            found = _transform(member.xreplace(fixed), context, decide)
        except Exception:
            found = None
        if found is sp.false:
            return sp.false
        if found is None:
            kept.append(member)
        elif found is not sp.true:
            kept.append(found)
    if kept == list(expression.args):
        return expression
    if len(kept) == 1:
        return kept[0]
    return in_written_order(sp.And, kept)


def _standing(expression: Boolean, written: Boolean) -> bool:
    """Whether `expression`, what the algebra made of `written`, has the same operands,
    so that they can keep the order they were written in."""
    if type(expression) not in (sp.And, sp.Or):
        return False
    if not isinstance(written, type(expression)):
        return False
    return set(expression.args) == {unwritten(operand) for operand in written.args}


def _algebra(expression: Boolean) -> sp.Basic:
    """`expression` in the shorter of its two boolean normal forms.

    Both the sum of products and the product of sums are computed and the shorter wins,
    as the manual prefers; this leaves `p AND (q OR r)` alone instead of multiplying it
    out. Along the way `NOT` is pushed inward, `XOR` and `IMP` are rewritten, and a
    conjunct common to every disjunct is factored out. Ties go to the earlier form, so
    `p XOR q` comes back as a sum of products.

    Relations are treated as opaque variables; their insides are simplified separately.

    Three forms are requested, not two, because sympy returns an expression already in
    the named form unchanged (`p OR NOT p` as DNF comes back as is). The unnamed request
    always does the algebra, and it comes first so it also wins ties.

    Neither normal form factors out a conjunct common to disjuncts that are themselves
    conjunctions, so each form has such conjuncts factored out, which never lengthens
    it: `(-3 < x < -2 OR 2 < x < 3) AND a = b` stays as it is, as in Derive 6, rather
    than repeat `a = b` in each disjunct.
    """
    if _predicates(expression) > _BOOLEAN_VARIABLES:
        return expression
    forms = []
    for form in (None, "dnf", "cnf"):
        try:
            forms.append(sp.logic.boolalg.simplify_logic(expression, form, deep=False))
        except Exception:
            pass
    if not forms:
        return expression
    forms = [_common_conjuncts_out(form) for form in forms]
    return min(forms, key=sp.count_ops)


def _common_conjuncts_out(expression: sp.Basic) -> sp.Basic:
    """A disjunction of conjunctions with the conjuncts they all share factored out:
    `p AND q OR p AND r` is `p AND (q OR r)`."""
    if not isinstance(expression, sp.Or):
        return expression
    conjuncts = [set(sp.And.make_args(disjunct)) for disjunct in expression.args]
    common = set.intersection(*conjuncts)
    if not common:
        return expression
    rest = [sp.And(*(conjunct - common)) for conjunct in conjuncts]
    return sp.And(*common, sp.Or(*rest))


def _predicates(expression: Boolean) -> int:
    """The number of independent truth values the expression depends on.

    Each relation counts as one, however many variables it names, so `x > 1 AND x < 2`
    counts as two.
    """
    relations = expression.atoms(Relational)
    inside = {symbol for relation in relations for symbol in relation.free_symbols}
    return len(relations) + len(expression.free_symbols - inside)


def _reduced(expression: Boolean) -> sp.Basic | None:
    """The range a conjunction of relations in one variable describes.

    A conjunct may be a disjunction of such relations, as a solution is: the conjunction
    is then taken apart into its disjunctive normal form and each disjunct reduced, so
    that `(x = -2 OR x = 2) AND x > 0` is `x = 2`.
    """
    if not isinstance(expression, sp.And):
        return None
    parts = expression.args
    if len(expression.free_symbols) != 1:
        return None
    if all(isinstance(part, Relational) for part in parts):
        return _range_of(expression)
    if not all(
        isinstance(part, Relational)
        or (
            isinstance(part, sp.Or)
            and all(isinstance(link, Relational) for link in part.args)
        )
        for part in parts
    ):
        return None
    if prod(len(part.args) for part in parts if isinstance(part, sp.Or)) > 16:
        return None
    try:
        disjuncts = sp.to_dnf(expression).args
    except Exception:
        return None
    reduced = []
    for disjunct in disjuncts:
        found = (
            _range_of(disjunct)
            if isinstance(disjunct, sp.And)
            else disjunct if isinstance(disjunct, Relational) else None
        )
        if found is None:
            return None
        reduced.append(found)
    return sp.Or(*reduced)


def _range_of(expression: sp.And) -> sp.Basic | None:
    """The range a conjunction of relations in one variable describes, or None.

    A relation with a periodic function of the variable is left as it is: sympy solves
    it in one period, so that `SIN(x) = 0 AND COS(x) = 1` would be `x = 0`, though
    `2*pi` holds it too.
    """
    parts = expression.args
    variables = expression.free_symbols
    if len(variables) != 1:
        return None
    (variable,) = variables
    if periodic(expression, variable):
        return None
    # The relations were built unevaluated; `reduce_inequalities` needs them evaluated.
    try:
        evaluated = [part.func(part.lhs, part.rhs) for part in parts]
        solved = sp.reduce_inequalities(evaluated, *variables)
    except Exception:
        return None
    if not isinstance(solved, sp.Basic):
        return None
    return oriented(solved)


# -- the pipeline proper -----------------------------------------------------


def _expression(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """`_simplified_expression`, remembered for the rest of the command (see
    `_simplified_already`)."""
    memo = _simplified_already.get()
    if memo is None:
        return _simplified_expression(expression, context, decide)
    answers = memo.answers
    try:
        key = (expression, decide, _in_argument.get())
        found = answers.get(key)
    except TypeError:
        return _simplified_expression(expression, context, decide)
    conditions = memo.conditions(context)
    if found is not None and found[0] == conditions:
        return found[1]
    result = _simplified_expression(expression, context, decide)
    answers[key] = (conditions, result)
    return result


def _simplified_expression(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """Run an ordinary expression through the whole sequence, or, for a number that
    Approximate precision approximates as it is, straight to its last steps (see
    `_approximated_at_once`), and for a polynomial with integer coefficients, through
    the normal form only (see `_plain_polynomial_form`)."""
    expression = _summed(expression)
    if _approximated_at_once(expression, context):
        return _approximated_finally(expression, context)
    normal = _plain_polynomial_form(expression, context)
    if normal is not None:
        return _approximated_finally(normal, context)
    return _simplified_fully(expression, context, decide)


def _plain_polynomial_form(expression: sp.Basic, context: Context) -> sp.Basic | None:
    """What Simplify makes of a polynomial with integer coefficients (see
    `_plain_polynomial`), or None for any other expression: its normal form, which no
    other step changes. Values a program computes are often such polynomials, and
    the other steps of Simplify cost many times what the normal form does.

    Coefficients that are fractions are left to the whole sequence, where a rewrite
    may put the polynomial over one denominator before the normal form, which then
    writes it otherwise: `(1 - x^2)*(105*x^2/2 - 15/2)` is `(1 - x^2)*(105*x^2 -
    15)/2`."""
    if not _plain_polynomial(expression):
        return None
    return normal_form(expression, context.order, over_numbers=False)


def _plain_polynomial(expression: sp.Basic) -> bool:
    """Whether `expression` is a polynomial with integer coefficients in variables,
    declared or not, other than a lone number or variable: a sum, product or positive
    integer power of those."""
    if not isinstance(expression, (sp.Add, sp.Mul, sp.Pow)):
        return False
    pending = [expression]
    while pending:
        node = pending.pop()
        kind = type(node)
        if kind is sp.Add or kind is sp.Mul:
            pending.extend(node.args)
        elif kind is sp.Pow:
            base, exponent = node.args
            if not (exponent.is_Integer and exponent > 0):
                return False
            pending.append(base)
        elif kind is not sp.Symbol and not isinstance(node, sp.Integer):
            return False
    return True


def _approximated_at_once(expression: sp.Basic, context: Context) -> bool:
    """Whether `expression` is a number Approximate precision approximates as it is:
    an arithmetic of numbers, constants and the elementary functions, which evaluate
    to digits, under the principal branch. Simplifying it first changes only its form,
    never its value, and it is then a number again; simplifying the parts of a
    constant through every rewrite can take seconds."""
    if context.precision is not Precision.APPROXIMATE:
        return False
    if context.branch is not Branch.PRINCIPAL:
        # Under Real, an odd root of a negative number is real, which Simplify makes
        # it: the number itself is the principal root.
        return False
    if not isinstance(expression, sp.Expr) or isinstance(expression, sp.Rational):
        return False
    return all(
        type(part) in _AT_ONCE or isinstance(part, sp.Rational)
        for part in sp.preorder_traversal(expression)
    )


#: The parts of a number `_approximated_at_once` approximates besides rationals:
#: arithmetic, the constants, and the functions that evaluate to digits wherever they
#: are defined.
_AT_ONCE = frozenset(
    {
        sp.Add,
        sp.Mul,
        sp.Pow,
        sp.exp,
        sp.log,
        sp.Abs,
        sp.sin,
        sp.cos,
        sp.tan,
        sp.cot,
        sp.sec,
        sp.csc,
        sp.asin,
        sp.acos,
        sp.atan,
        sp.sinh,
        sp.cosh,
        sp.tanh,
        type(sp.I),
        type(sp.pi),
        type(sp.E),
    }
)


def _simplified_fully(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """`_simplified_expression` through every step.

    The answer of a `FACTOR`, `EXPAND` or `SOLVE` head is the form the author asked for,
    and the steps here would undo it: gated rewrites prefer shorter forms (a
    factorization is often longer), and the normal form would multiply a prime
    decomposition back out. So each such answer is replaced by a placeholder symbol
    during the steps and restored before approximation.

    Inside a sum this applies only to numeric answers, since a sum is put in normal
    form regardless: `FACTOR(x^2 - 1) + x^3` is `x^3 + x^2 - 1`, while
    `FACTOR(12) + 1` keeps its `2^2*3`.
    """
    held = {found: sp.Dummy("answer") for found in sp.ordered(_commands(expression))}
    if held:
        expression = expression.xreplace(held)
    expression, beyond = _held_past_reach(expression)
    expression = _numeric(expression)
    expression = _bounded(expression, _spliced_cases)
    # Roots of perfect powers go before the intervals, which then settle the absolute
    # value left behind: `SQRT(x^2 + 2*x + 1)` is `-x - 1` below -1. Under Branch Any
    # the root is taken whatever the sign, by the branch rules.
    if context.branch is not Branch.ANY:
        expression = _bounded(expression, _perfect_powers)
    # Before the rewrites, so they see what the intervals settle: `ABS(x) + ABS(x - 1)`
    # over `(0, 1)` cancels only once both bars are removed.
    expression = _bounded(expression, lambda e: settled(e, context))
    expression = _bounded(expression, _cases_under_their_tests)
    expression = _divergent(expression, context)
    expression = _bounded(expression, _absorbed_by_infinity)
    expression = _rewritten_beside_standing(expression, context)
    expression = _factorials(expression)
    expression = forced(expression, ambiguous_products)
    expression = _restored(expression, beyond)
    # The normal form is not gated on getting shorter.
    #
    # `over_numbers` is off so numeric denominators stay with their terms instead of
    # becoming a common denominator: `x^2/6 + x/2` comes back as authored.
    #
    # Derive 6.10 keeps a sum divided by a number as one quotient: `(x + 1)/2` and
    # `(a + b + c)/3` stay, `(x + 1)/2 - 1` is `(x - 1)/2`, while `x/2 + 1/2` and `a/3 +
    # b/3 + c/3` also stay as typed. Rederive writes the first two `x/2 + 1/2` and `a/3 +
    # b/3 + c/3`. Sympy multiplies a number into a sum as it builds the product, so `(x +
    # 1)/2` and `x/2 + 1/2` are one expression by the time anything here sees it, and the
    # printer can't tell them apart. Telling them apart would mean holding the quotient
    # unevaluated through every step of evaluation and simplification, each of which
    # rebuilds it with sympy's evaluation. The departure follows the maintainer's standing
    # instruction to drop a display-only change that means fighting sympy's canonical
    # forms; the difficulty is the rationale. Don't change it to follow Derive without
    # asking.
    expression = normal_form(expression, context.order, over_numbers=False)
    expression, beyond = _held_past_reach(expression)
    expression = _spelled(expression, context)
    expression = forced(expression, ambiguous_products)
    expression = _restored(expression, beyond)
    if held:
        expression = expression.xreplace(
            {dummy: found.args[0] for found, dummy in held.items()}
        )
    return _approximated_finally(expression, context)


def _held_past_reach(expression: sp.Basic) -> tuple[sp.Basic, dict[sp.Dummy, sp.Basic]]:
    """`expression` with each integer power whose expansion is past reach (see
    `reach`), though its base's is not, replaced by a symbol, which knows what is known
    of the power's value, and the map back.

    The steps around the normal form hand their operands to sympy routines that
    multiply out what they are given (`trigsimp` factors, `sqrtdenest` builds
    polynomials), and `(x + 1)^(10^400)` could not be built. In its place a symbol
    takes part in every identity that holds for any value the power may take:
    `SIN((x + 1)^(10^400))^2 + COS((x + 1)^(10^400))^2` is 1. The normal form, which
    keeps to what it can build, sees the powers themselves.

    Only arithmetic, relations, vectors and sympy's functions are looked into, whose
    value at a point is a function of their operands' values there, so that an
    identity of the symbol holds for the power. Inside an integral or another head
    that binds a variable, the power depends on that variable, and a step may evaluate
    the head.
    """
    found: list[sp.Basic] = []
    pending = [expression]
    while pending:
        node = pending.pop()
        # A function declared in the session is a class with no module.
        module = type(node).__module__ or ""
        if not isinstance(node, _POINTWISE) and not module.startswith("sympy.functions."):
            continue
        if (
            isinstance(node, sp.Pow)
            and node.exp.is_Integer
            and expands_within_reach(node.base)
            and not expands_within_reach(node)
        ):
            found.append(node)
            continue
        pending.extend(node.args)
    if not found:
        return expression, {}
    held = {power: sp.Dummy(**_known(power)) for power in sp.ordered(set(found))}
    return expression.xreplace(held), {dummy: power for power, dummy in held.items()}


#: The heads besides sympy's functions `_held_past_reach` looks into.
_POINTWISE = (sp.Add, sp.Mul, sp.Pow, Relational, sp.And, sp.Or, sp.Not, Vector)


def _restored(expression: sp.Basic, held: dict[sp.Dummy, sp.Basic]) -> sp.Basic:
    """`expression` with the powers `_held_past_reach` held put back."""
    return expression.xreplace(held) if held else expression


def _approximated_finally(expression: sp.Basic, context: Context) -> sp.Basic:
    """The last steps of `_simplified_expression`: the precision mode applied, and
    decimal coefficients spread as a decimal notation shows them."""
    if context.precision == Precision.APPROXIMATE:
        expression = forced(expression, _one_exponential)
    expression = approximated(expression, context)
    if context.precision is Precision.APPROXIMATE or context.notation in (
        Notation.DECIMAL,
        Notation.SCIENTIFIC,
    ):
        # After the numbers are rounded, so that spreading a coefficient changes only
        # the form, never how a number is approximated.
        expression = _within_budget(expression, forced, _decimal_coefficients)
    return expression


def _one_exponential(expression: sp.Basic) -> sp.Basic:
    """Powers of numbers over multiples of one exponent as one exponential, and the
    constant part of an exponential's exponent as a factor.

    Under Approximate, Derive approximates the logarithms in `#e^(t*(LN(5) - LN(2))/3)`
    as it goes, so the answer is `#e^(0.305430*t)`. The exact rewrites turn it into
    `2^(-t/3)*5^(t/3)` first, which this puts back before approximation. A single power
    stays: `5^(t/3)` is `5^(0.333333*t)`.

    Likewise `#e^1.15479*#e^(-0.701797*t)` stays two factors, the first a number:
    CURV_FIT.DOC's exponential fit is `3.17338*#e^(-0.701797*t)`. Sympy joins the two,
    so the constant is split off again here, unevaluated for approximation to round.
    """

    def split(power: sp.Basic) -> sp.Basic:
        constant, rest = power.args[0].as_independent(*power.free_symbols, as_Add=True)
        if constant == 0 or not rest.free_symbols:
            return power
        return sp.Mul(sp.exp(constant), sp.exp(rest), evaluate=False)

    def merged(product: sp.Basic) -> sp.Basic:
        groups: dict[sp.Basic, list[tuple[sp.Basic, sp.Basic]]] = {}
        for factor in product.args:
            base, exponent = factor.as_base_exp()
            if base.is_Rational and base > 0 and base != 1 and exponent.free_symbols:
                coefficient, rest = exponent.as_coeff_Mul()
                groups.setdefault(rest, []).append((factor, coefficient * sp.log(base)))
        merging = {rest: group for rest, group in groups.items() if len(group) > 1}
        if not merging:
            return product
        dropped = {factor for group in merging.values() for factor, _ in group}
        kept = [factor for factor in product.args if factor not in dropped]
        powers = [
            sp.exp(sp.Mul(sp.Add(*(log for _, log in group)), rest, evaluate=False))
            for rest, group in merging.items()
        ]
        return sp.Mul(*kept, *powers)

    if expression.has(sp.Pow):
        expression = expression.replace(lambda e: e.is_Mul, merged)
    if not expression.has(sp.exp):
        return expression
    return expression.replace(
        lambda e: isinstance(e, sp.exp) and e.args[0].is_Add and bool(e.free_symbols),
        split,
    )


def _spliced_cases(expression: sp.Basic) -> sp.Basic:
    """Merge each conditional whose else case is a conditional into one.

    A conditional closed form has the head itself as its else case, and evaluating that
    head again yields the same condition: the sum of `y*x^k` is `y` times a conditional
    on `ABS(x) < 1` whose else case is the sum of `x^k`, which is again conditional on
    `ABS(x) < 1`. The inner case is unreachable, so only its else case is kept.
    """

    def spliced(cases: sp.Piecewise) -> sp.Basic:
        last, condition = cases.args[-1]
        if condition is not sp.true or not isinstance(last, sp.Piecewise):
            return cases
        return sp.Piecewise(*cases.args[:-1], *last.args)

    if not expression.has(sp.Piecewise):
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Piecewise), spliced)


def _cases_under_their_tests(expression: sp.Basic) -> sp.Basic:
    """Each case of a conditional simplified knowing that its test holds and the tests
    before it fail, where that makes it simpler; each test in the shorter of its boolean
    normal forms, with its orderings `_against_zero`, and simplified knowing that the
    tests before it fail.

    A case is only ever evaluated where it applies: `SUM(SIN((2*k - 1)*x), k, 1, n)` is
    0 where `SIN(x) = 0`, not `-n*SIN(x)`, and where `p > -p` holds `ABS(p)` is `p`. A
    test that holds once the ones before it fail leaves the cases after it out. See
    `_with_fact` for what a test tells. Derive's four-argument `IF` is not a
    `Piecewise`, so its unknown case assumes nothing.

    A case that is what the else case is where it applies is left out (see
    `_absorbed_cases`), and a product's other factors are taken into its conditional
    where that leaves a case out: `(1 - x)*IF(x = 1, n + 1, (1 - x^(n + 1))/(1 - x))`,
    the geometric sum times `1 - x`, is `1 - x^(n + 1)`.
    """

    def known(cases: sp.Piecewise) -> sp.Basic:
        failed: list[Relational] = []
        rebuilt = []
        known_facts = []
        for value, test in cases.args:
            if isinstance(test, Boolean) and not isinstance(test, BooleanAtom):
                test = _algebra(test)
                against = attempt(
                    test,
                    lambda t: t.replace(
                        lambda e: isinstance(e, Relational) and _comparable(e),
                        _against_zero,
                    ),
                )
                if against is not None:
                    test = against
                asked = test
                for fact in failed:
                    asked = _with_fact(asked, fact)
                if isinstance(asked, BooleanAtom) or pays(asked, test):
                    test = asked
            candidate = value
            facts = _facts(test) + failed
            for fact in facts:
                candidate = _with_fact(candidate, fact)
            rebuilt.append((candidate if pays(candidate, value) else value, test))
            known_facts.append(facts)
            if test is not sp.true:
                failed += _facts(sp.to_nnf(sp.Not(test)))
        return sp.Piecewise(*_absorbed_cases(rebuilt, known_facts))

    def multiplied(product: sp.Mul) -> sp.Basic:
        pieces = [factor for factor in product.args if isinstance(factor, sp.Piecewise)]
        if len(pieces) != 1:
            return product
        rest = sp.Mul(*(factor for factor in product.args if factor is not pieces[0]))
        if rest.has(sp.Piecewise):
            return product
        pushed = [
            (_cancelled_product(rest, value), test) for value, test in pieces[0].args
        ]
        candidate = known(sp.Piecewise(*pushed))
        if isinstance(candidate, sp.Piecewise) and len(candidate.args) == len(pushed):
            return product
        return candidate

    if not expression.has(sp.Piecewise):
        return expression
    expression = expression.replace(
        lambda e: e.is_Mul and any(isinstance(a, sp.Piecewise) for a in e.args),
        multiplied,
    )
    return expression.replace(lambda e: isinstance(e, sp.Piecewise), known)


def _absorbed_cases(
    cases: list[tuple[sp.Basic, sp.Basic]], facts: list[list[Relational]]
) -> list[tuple[sp.Basic, sp.Basic]]:
    """`cases` without each case before the else case whose value is what the else case
    is where that case applies: `IF(x = 1, 0, 1 - x^(n + 1))` is `1 - x^(n + 1)`.

    `facts` are those of each case's test and of the failing tests before it (see
    `_with_fact`). Cases are absorbed from the last one up, so the points of an absorbed
    case all fall to the else case.
    """
    cases = list(cases)
    while len(cases) > 1 and cases[-1][1] is sp.true:
        value = cases[-2][0]
        there = cases[-1][0]
        for fact in facts[len(cases) - 2]:
            there = _with_fact(there, fact)
        try:
            same = value == there or sp.expand(value - there) == 0
        except Exception:
            same = False
        if not same:
            break
        del cases[-2]
    return cases


def _cancelled_product(factor: sp.Basic, value: sp.Basic) -> sp.Basic:
    """`factor*value` with common factors cancelled, where that is shorter."""
    product = factor * value
    cancelled = attempt(product, sp.cancel)
    if cancelled is None or sp.count_ops(cancelled) >= sp.count_ops(product):
        return product
    return cancelled


def _facts(test: sp.Basic) -> list[Relational]:
    """The relations a test implies on its own: itself, or each relation of a
    conjunction."""
    if isinstance(test, Relational):
        return [test]
    if isinstance(test, sp.And):
        return [part for part in test.args if isinstance(part, Relational)]
    return []


def _with_fact(value: sp.Basic, fact: Relational) -> sp.Basic:
    """`value` as it is where `fact` holds, or `value` itself if it can't tell.

    A relation of a polynomial in one real variable is solved for its range. A single
    point is substituted; a ray or the line without a point puts the variable as its
    end plus or minus a positive (or nonzero) unknown, which settles signs, and back. An
    equation in anything else substitutes one side for the other. A substitution that
    meets an undefined value anywhere in `value` (`1/x` at 0) is not made.
    """
    variables = fact.free_symbols
    if len(variables) == 1:
        (variable,) = variables
        difference = fact.lhs - fact.rhs
        if variable.is_real and difference.is_polynomial(variable):
            values = sp.solveset(fact, variable, sp.Reals)
            restricted = _restricted(value, variable, values)
            if restricted != value:
                return restricted
    if not isinstance(fact, sp.Eq):
        return value
    candidates = [
        _at(value, old, new)
        for old, new in ((fact.lhs, fact.rhs), (fact.rhs, fact.lhs))
        if not old.is_number and not new.has(old)
    ]
    candidates = [found for found in candidates if found is not None]
    return min(candidates, key=sp.count_ops, default=value)


def _restricted(value: sp.Basic, variable: sp.Symbol, values: sp.Set) -> sp.Basic:
    """`value` where `variable` is restricted to the real `values` (see `_with_fact`)."""
    if isinstance(values, sp.FiniteSet) and len(values) == 1:
        found = _at(value, variable, values.args[0])
        return value if found is None else found
    if isinstance(values, sp.Union) and len(values.args) == 2:
        left, right = sorted(values.args, key=lambda part: part.inf)
        if (
            left.inf is sp.S.NegativeInfinity
            and right.sup is sp.oo
            and left.sup == right.inf
            and left.right_open
            and right.left_open
        ):
            return _from_an_end(value, variable, left.sup, 1, "nonzero")
        return value
    if not isinstance(values, sp.Interval):
        return value
    if values.sup is sp.oo and values.inf.is_finite:
        sign = "positive" if values.left_open else "nonnegative"
        return _from_an_end(value, variable, values.inf, 1, sign)
    if values.inf is sp.S.NegativeInfinity and values.sup.is_finite:
        sign = "positive" if values.right_open else "nonnegative"
        return _from_an_end(value, variable, values.sup, -1, sign)
    return value


def _from_an_end(
    value: sp.Basic, variable: sp.Symbol, end: sp.Basic, side: int, sign: str
) -> sp.Basic:
    """`value` with `variable` written as `end + side*t`, for a real unknown `t` that is
    `sign` ("positive", "nonnegative" or "nonzero"), and back."""
    unknown = sp.Dummy("t", real=True, **{sign: True})
    return value.subs(variable, end + side * unknown).subs(
        unknown, side * (variable - end)
    )


#: Values that show a substitution met something undefined.
_UNDEFINED = (sp.nan, sp.zoo, sp.oo, sp.S.NegativeInfinity, sp.AccumBounds)


def _at(value: sp.Basic, old: sp.Basic, new: sp.Basic) -> sp.Basic | None:
    """`value` with `old` replaced by `new`, or None if a part of it becomes undefined
    or infinite there or binds a variable of `old`."""
    bound = old.free_symbols

    def put(part: sp.Basic) -> sp.Basic:
        if part == old:
            return new
        if part.is_Atom or not part.has(old):
            return part
        if bound & set(getattr(part, "variables", ())):
            raise ValueError("bound")
        rebuilt = part.func(*(put(argument) for argument in part.args))
        if rebuilt.has(*_UNDEFINED) and not part.has(*_UNDEFINED):
            raise ValueError("undefined")
        return rebuilt

    try:
        return put(value)
    except Exception:
        return None


def _divergent(expression: sp.Basic, context: Context) -> sp.Basic:
    """Replace each unevaluated divergent series over a declared variable with its
    infinity.

    A series whose terms tend to a nonzero limit diverges to `inf` or `-inf` by the
    limit's sign. Sympy finds the limit of `h^k` only when it knows which side of one
    `h` lies, so the limit is taken over the declared range of `h`, expressed through a
    positive variable (see `covering`). `SUM(h^k, k, 0, inf)` is thus `inf` for `h`
    declared above one, the else case of the closed form's conditional.
    """

    def diverged(series: sp.Sum) -> sp.Basic:
        if len(series.limits) != 1:
            return series
        term, (index, low, high) = series.function, series.limits[0]
        if high is not sp.oo or not low.is_finite:
            return series
        parameters = term.free_symbols - {index}
        if len(parameters) != 1:
            return series
        (parameter,) = parameters
        values = covering(parameter, context)
        if values is None:
            return series
        ends = set()
        for value in values:
            limit = attempt(
                term, lambda t: sp.limit(t.subs(parameter, value), index, sp.oo)
            )
            if limit is None:
                return series
            ends.add(_infinity_of(limit))
        if len(ends) != 1 or None in ends:
            return series
        return ends.pop()

    if not expression.has(sp.Sum):
        return expression
    return forced(
        expression, lambda e: e.replace(lambda h: isinstance(h, sp.Sum), diverged)
    )


def _absorbed_by_infinity(expression: sp.Basic) -> sp.Basic:
    """Drop the terms with variables from each sum with a real infinite term.

    Derive takes a variable for a finite value, so `inf - 1/x` is `inf`, like
    `inf - x`, where sympy keeps `1/x` as possibly infinite. Terms holding an infinity
    themselves stay, so `inf - inf*x` is not decided.
    """
    infinities = (sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan)

    def absorbed(total: sp.Basic) -> sp.Basic:
        kept = [
            term
            for term in total.args
            if not term.free_symbols or term.has(*infinities) or not term.is_Atom
            and term.has(sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.Derivative)
        ]
        return total if len(kept) == len(total.args) else sp.Add(*kept)

    if not expression.has(sp.oo, sp.S.NegativeInfinity):
        return expression
    return expression.replace(
        lambda e: e.is_Add and (sp.oo in e.args or sp.S.NegativeInfinity in e.args),
        absorbed,
    )


def _infinity_of(limit: sp.Basic) -> sp.Basic | None:
    """The infinity a series diverges to if its terms tend to `limit`, or None if that
    doesn't show divergence."""
    if limit is sp.oo or (limit.is_finite and limit.is_positive):
        return sp.oo
    if limit is sp.S.NegativeInfinity or (limit.is_finite and limit.is_negative):
        return sp.S.NegativeInfinity
    return None


def _summed(expression: sp.Basic) -> sp.Basic:
    """Unwrap non-numeric command answers inside sums, so they are treated as values."""

    def valued(total: sp.Basic) -> sp.Basic:
        return total.xreplace(
            {
                found: found.args[0]
                for found in _commands(total)
                if not found.args[0].is_number
            }
        )

    try:
        return expression.replace(
            lambda found: isinstance(found, sp.Add) and found.has(Commanded), valued
        )
    except Exception:
        return expression


def _commands(expression: sp.Basic) -> set[sp.Basic]:
    try:
        return expression.atoms(Commanded)
    except Exception:
        return set()


# -- IF, and asking a test whether it holds -----------------------------------


def _decide(test: sp.Basic, context: Context) -> bool | None:
    """Whether `test` holds, or None if it can't be settled.

    Used for every `IF` test before choosing a branch. A relation arrives unevaluated,
    so it is tried evaluated (where declared domains apply), then as the difference of
    its sides under the pipeline's rewrites. Failing those, the declared intervals are
    consulted, since symbols can't carry them into evaluation.

    A test that isn't a relation is read as a comparison with zero, as in conversion.

    As a test, vectors of different lengths are unequal, whatever their elements:
    ODE.MTH's `IF(u SUB 1 = [], ...)` takes the second branch for `[a] = []`. Shown as
    an answer, such an equation of unknowns stands (see `_relation`).
    """
    test = as_condition(test)
    if _formula_against_truth(test):
        return None
    if isinstance(test, (sp.Eq, sp.Ne)) and sp.nan in test.args:
        found = compared(test.func, test.lhs, test.rhs, _link)
        return bool(found) if isinstance(found, BooleanAtom) else None
    if (
        isinstance(test, (sp.Eq, sp.Ne))
        and isinstance(test.lhs, Vector)
        and isinstance(test.rhs, Vector)
        and len(test.lhs.args) != len(test.rhs.args)
    ):
        return isinstance(test, sp.Ne)
    for candidate in _truths(test, context):
        if candidate is sp.true:
            return True
        if candidate is sp.false:
            return False
    return decided(test, context)


def _formula_against_truth(test: sp.Basic) -> bool:
    """Whether `test` equates a logical formula kept as written (a truth table's
    heading, `Logical`) with a truth value: the formula holds for some values of its
    variables and not others, so the test is undecided, as `(x AND y) = true` is."""
    if not isinstance(test, (sp.Eq, sp.Ne)):
        return False
    left, right = test.args
    return any(
        isinstance(one, Logical) and isinstance(other, BooleanAtom)
        for one, other in ((left, right), (right, left))
    )


def _decide_simplified(test: sp.Basic, context: Context) -> bool | None:
    """Whether an `IF` test holds, using full simplification if necessary.

    The quicker `_decide` is tried first. If it is undecided, the test is simplified as
    if it stood alone, which decides e.g. `x < 1 AND x > 3` (an empty range) and
    `(x^2 + x^2*y^2)/(x^2*y) = (1 + y^2)/y`. ODE1.MTH's `HOMOGENEOUS` needs this to see
    that a derivative is zero.
    """
    if _formula_against_truth(test):
        return None
    if isinstance(test, (sp.Eq, sp.Ne)):
        found = compared(test.func, test.lhs, test.rhs, _link)
        if isinstance(found, BooleanAtom):
            return bool(found)
        if sp.nan in test.args:
            # `u = ?` with u not a value of its own (a variable, an expression in
            # one) is undecided: the unknown may be anything.
            return None
    elif _vectors_ordered(test):
        return _elementwise_ordering(test, context)
    elif isinstance(test, sp.And | sp.Or) and any(
        _vectors_ordered(operand) for operand in test.args
    ):
        # A chain of orderings between vectors is decided link by link, as one ordering
        # is: `IF(A <= B <= C, 1, 2, 3)`.
        verdicts = {_decide_simplified(operand, context) for operand in test.args}
        deciding = isinstance(test, sp.Or)
        if deciding in verdicts:
            return deciding
        return None if None in verdicts else not deciding
    if (
        _against_a_relation(test)
        or _ordering_a_lone_variable(test, context)
        or _lone_variable_against_a_number(test, context)
    ):
        return None
    verdict = _vector_against_a_number(test)
    if verdict is not None:
        return verdict
    verdict = _decide(test, context)
    if verdict is not None:
        return verdict
    if _against_a_lone_variable(test, context):
        return None
    try:
        simplified = _transform(as_condition(test), context, True)
    except Exception:
        return None
    if simplified is sp.true:
        return True
    if simplified is sp.false:
        return False
    return None


def _vectors_ordered(test: sp.Basic) -> bool:
    """Whether `test` is an ordering between two vectors."""
    return (
        isinstance(test, Relational)
        and isinstance(test.lhs, Vector)
        and isinstance(test.rhs, Vector)
    )


def _elementwise_ordering(test: Relational, context: Context) -> bool | None:
    """Whether an ordering between two vectors holds, as a test: when it holds between
    each pair of elements, so `[1, 2] <= [2, 2]` holds and `[1, 3] <= [2, 2]` does not.
    Groebner basis programs test whether one monomial divides another so, by comparing
    their exponent vectors. Vectors of different lengths are not ordered (None)."""
    if len(test.lhs.args) != len(test.rhs.args):
        return None
    verdicts = set()
    for one, other in zip(test.lhs.args, test.rhs.args, strict=True):
        try:
            link = test.func(one, other, evaluate=False)
        except Exception:
            return None
        verdict = _decide_simplified(link, context)
        if verdict is False:
            return False
        verdicts.add(verdict)
    return True if verdicts <= {True} else None


def _link(func, one: sp.Basic, other: sp.Basic) -> sp.Basic:
    """An element relation of a test comparing vectors, decided where sympy decides it
    on its own, as it does for numbers."""
    try:
        return func(one, other)
    except Exception:
        return func(one, other, evaluate=False)


def _vector_against_a_number(test: sp.Basic) -> bool | None:
    """Whether a test equating a vector of numbers with a number holds: it never does.

    Only a test is decided so: a vector of numbers is not a number, so `SELECT(k /= 0,
    k, [0, [1, 1], 0])` keeps `[1, 1]`. The equation simplified on its own stands (see
    `_equated`). None for any other test.
    """
    if not isinstance(test, (sp.Eq, sp.Ne)):
        return None
    vectors = [isinstance(side, Vector) for side in test.args]
    if vectors.count(True) != 1:
        return None
    vector, number = test.args if vectors[0] else reversed(test.args)
    if vector.free_symbols or not getattr(number, "is_number", False):
        return None
    return isinstance(test, sp.Ne)


def _against_a_lone_variable(test: sp.Basic, context: Context) -> bool:
    """Whether `test` equates an undeclared variable with something not mentioning it,
    which holds for one value of the variable and not for others, so that simplifying
    cannot decide it: ODE.MTH's `IF(fail = (local :== ...), ...)` compares the word
    `fail` with each method's answer, often long, and gives `local` when undecided."""
    if not isinstance(test, (sp.Eq, sp.Ne)):
        return False
    for side, other in (test.args, reversed(test.args)):
        if (
            type(side) is sp.Symbol
            and side.name not in context.domains
            and isinstance(other, sp.Basic)
            and not isinstance(other, Relational)
            and not other.has(side)
            and other.free_symbols
        ):
            return True
    return False


def _lone_variable_against_a_number(test: sp.Basic, context: Context) -> bool:
    """Whether `test` equates an undeclared variable with a real number, which holds
    for that value of the variable only: a program testing `IF(q = k, ...)` with `k`
    counting through numbers asks it at every pass, and nothing can decide it."""
    if not isinstance(test, (sp.Eq, sp.Ne)):
        return False
    for side, other in (test.args, reversed(test.args)):
        if (
            type(side) is sp.Symbol
            and side.name not in context.domains
            and isinstance(other, sp.Number)
            and other.is_finite
        ):
            return True
    return False


def _ordering_a_lone_variable(test: sp.Basic, context: Context) -> bool:
    """Whether `test` orders a variable that may be any real number against a finite
    expression not mentioning it, which holds for some values of the variable and not
    for others: a loop that runs until `k > w`, with `w` a variable, tests that at
    every pass, and simplifying it cannot decide it."""
    if not isinstance(test, Relational) or isinstance(test, (sp.Eq, sp.Ne)):
        return False
    for side, other in (test.args, reversed(test.args)):
        if (
            type(side) is sp.Symbol
            and _unrestricted(side.name, context)
            and isinstance(other, sp.Expr)
            and not other.has(side, sp.oo, -sp.oo, sp.zoo, sp.nan)
        ):
            return True
    return False


def _unrestricted(name: str, context: Context) -> bool:
    """Whether the variable `name` may be any real number."""
    domain = context.domain(name)
    real = domain.kind in (DomainKind.REAL, DomainKind.UNKNOWN)
    return real and not domain.has_interval


def _against_a_relation(test: sp.Basic) -> bool:
    """Whether `test` equates an expression with a relation, which simplifying the
    relation cannot decide: ODE.MTH's `IF(fail = (local :== ...), ...)` compares the
    word `fail` with an equation whose sides may be integrals that take minutes to
    simplify, and gives `local` in both of the other cases."""
    if not isinstance(test, (sp.Eq, sp.Ne)):
        return False
    sides = [isinstance(side, Relational) for side in test.args]
    return sides[0] != sides[1] and all(
        isinstance(side, (sp.Expr, Relational)) for side in test.args
    )


def _truths(test: sp.Basic, context: Context) -> list[sp.Basic]:
    """Forms of `test` worth checking, easiest first.

    A difference that is a number is also multiplied out, which a complex one needs:
    `(2 + 3*#i)^2 = 1` is decided by `-6 + 12*#i` being nonzero.
    """
    if not isinstance(test, Relational):
        return [test]
    readings = [test, attempt(test, lambda t: t.func(t.lhs, t.rhs))]
    if isinstance(test.lhs, sp.MatrixExpr) or isinstance(test.rhs, sp.MatrixExpr):
        # A difference of vector variables is a matrix expression, which sympy takes
        # for unequal to zero.
        return [reading for reading in readings if reading is not None]
    difference = attempt(test, lambda t: _rewritten(t.lhs - t.rhs, context))
    if difference is not None:
        readings.append(attempt(test, lambda t: t.func(difference, 0)))
        if difference.is_number and not difference.is_Number:
            readings.append(attempt(test, lambda t: t.func(sp.expand(difference), 0)))
    return [reading for reading in readings if reading is not None]


# -- the calculus heads ------------------------------------------------------


def _evaluate(head: sp.Basic, context: Context) -> sp.Basic:
    """Evaluate one calculus head, or return it unchanged if it won't evaluate.

    Called on each head as it is built, with operands already evaluated. This lets an
    `IF` test contain one: ODE1.MTH uses `DIF(u, x)` to ask whether `u` depends on `x`,
    and needs the derivative, not a `Derivative`.

    A head that doesn't evaluate is retried with its operands spelled as an answer would
    spell them. A `COSH` never appears in an answer, and Derive integrates over the
    exponentials it stands for: BESSEL.MTH's
    `INT(#e^(-z*COSH(t))*COSH(n*t), t, 0, inf)` becomes two integrals of exponentials,
    as Derive prints. Left as `COSH`, the integral would stand and later rewrites would
    change its integrand.

    Exponents that are constant are made so first; see `_constant_exponents`. A `MOD`
    is worked on as its definition, a floor, and an answer's floors that make up a
    `MOD` are collected into one again.
    """
    written = forced(head, _constant_exponents)
    head = residues_as_floors(written)
    value = _answer_in_words(head, context)
    if value is not None:
        return floors_as_residues(value)
    spelled = attempt(head, _by_definition)
    if spelled is None or spelled == head:
        return written
    # A second try, which may not end where the first ended at once: within its budget
    # (see `budget.RESPELLED`), else the head stands.
    again = within(budget.RESPELLED, lambda: _answer_in_words(spelled, context))
    return written if again is None else floors_as_residues(again)


def _answer_in_words(head: sp.Basic, context: Context) -> sp.Basic | None:
    """The value of `head` in Derive's own functions, or None if it doesn't evaluate.

    An answer that needs a function Derive has no name for is rejected:
    `INT(1/SQRT(1 - x^4), x)` is hypergeometric to sympy, and Derive can't do it, so the
    integral stands, just as if sympy had declined. Sympy functions expressible in
    Derive's are first rewritten by `in_vocabulary`.
    """
    value = _worked_out(head, context)
    if value == head:
        return None
    value = forced(value, in_vocabulary)
    return value if is_written(value) else None


def _at_undefined(head: sp.Basic) -> bool:
    """Whether an integral has an undefined bound or a limit is taken at an undefined
    point: then it is undefined itself, as a sum to `?` is."""
    if isinstance(head, sp.Integral):
        return any(sp.nan in limit[1:] for limit in head.limits)
    if isinstance(head, sp.Limit):
        return head.args[2] is sp.nan
    return False


def _worked_out(head: sp.Basic, context: Context) -> sp.Basic:
    """Evaluate one head by the rule for its kind. A command's answer in its operand,
    as in `LIM(EXPAND(u)/EXPAND(v), n, inf)`, is worked on as the value it is."""
    if _unfinished(head, context):
        return head
    if head.has(Commanded):
        head = head.replace(
            lambda found: isinstance(found, Commanded), lambda found: found.args[0]
        )
    if isinstance(head, Approx):
        return _approximation(head, context)
    if _at_undefined(head):
        return sp.nan
    if isinstance(head, sp.Integral):
        pieces = _integral_by_branches(head, context)
        if pieces is None:
            pieces = _integral_by_pieces(head)
        if pieces is not None:
            return pieces
        stepped = _integral_by_steps(head)
        if stepped is not None:
            value = _worked_out(stepped, context)
            if not value.has(sp.Integral):
                return value
        if context.precision is Precision.APPROXIMATE and head.is_number:
            with numerically():
                return integral(head)
        if context.branch is Branch.ANY:
            # Under Branch Any a logarithm of a power is split with no absolute value:
            # `INT((TAN(t)^2 + 1)/TAN(t), t)`, found as `LN(TAN(t)^2)/2`, is
            # `LN(TAN(t))`, and its exponential is not `ABS(TAN(t))`.
            return forced(integral(head), _any_extracted_powers)
        return integral(head)
    if isinstance(head, (sp.Sum, sp.Product)):
        closed = _closed_by_rule(head, context)
        if closed is not None:
            return closed
    if isinstance(head, (sp.Sum, sp.Product)) and not _searchable(head):
        return head
    if isinstance(head, sp.Product):
        return _product(head)
    if isinstance(head, sp.Sum):
        return _summation(head)
    if isinstance(head, sp.Limit):
        geometric = _geometric_terms_limit(*head.args[:3], context)
        return _limit(head) if geometric is None else geometric
    if isinstance(head, Antidifference):
        return _antidifference(head, context)
    if isinstance(head, Laplace):
        return transform(head, lambda inner: _worked_out(inner, context), context)
    if isinstance(head, InverseLaplace):
        return inverse_transform(head, lambda inner: _worked_out(inner, context))
    if isinstance(head, sp.Derivative):
        return _made_plain(_differentiated(head))
    try:
        value = head.doit(deep=False)
    except Exception:
        return _undecided(head)
    return head if value is None else value


def _differentiated(head: sp.Derivative) -> sp.Basic:
    """A derivative, worked out with the parts that aren't functions of numbers `_Opaque`
    and left so."""
    cases = _by_cases(head.expr, set(head.variables))
    expression = forced(head.expr if cases is None else cases, _made_opaque)
    if expression != head.expr:
        head = head.func(expression, *head.variable_count, evaluate=False)
    polynomial = _polynomial_derivative(head)
    if polynomial is not None:
        return polynomial
    value = attempt(head, lambda h: h.doit(deep=False))
    if value is None:
        return head
    if isinstance(value, sp.Derivative) and value.expr == head.expr:
        reordered = _by_a_later_variable_first(value)
        if reordered is not None:
            return _differentiated(reordered)
    # Over one denominator, since a derivative may be differentiated again, or have a
    # point substituted into it, before it is simplified: sympy's raw derivative is a sum
    # of fractions that the product rule multiplies out with every order. FUN.MTH's F21
    # nests three derivatives of up to fifth order, which left raw grow to hundreds of
    # thousands of characters.
    return over_one_denominator(_flat_between_jumps(value))


class _Opaque(sp.Function):
    """A part that sympy's chain rule doesn't apply to, while a derivative is taken (see
    `_without_chain_rule`). Its derivative is worked out by `_part_derivative`, or
    stands."""

    nargs = 1

    def _eval_derivative(self, variable: sp.Basic) -> sp.Basic | None:
        slope = _part_derivative(self.args[0], variable)
        return None if slope is None else _made_opaque(slope)


def _made_opaque(expression: sp.Basic) -> sp.Basic:
    """`expression` with each outermost part that is `_without_chain_rule` `_Opaque`."""
    if not expression.has(AppliedUndef, Vector, SetOf, Undifferentiated):
        return expression
    plain = _made_plain(expression)
    parts = plain.atoms(Application, sp.Pow)
    return plain.xreplace(
        {part: _Opaque(part) for part in parts if _without_chain_rule(part)}
    )


def _made_plain(expression: sp.Basic) -> sp.Basic:
    """`expression` with each `_Opaque` part as it is, and the plain factors of a rounded
    value taken out (see `_rounding_of`)."""

    def plain(found: _Opaque) -> sp.Basic:
        part = found.args[0]
        return _rounding_of(part) if _named(part, "APPROX") else part

    return expression.replace(lambda found: isinstance(found, _Opaque), plain)


def _named(call: sp.Basic, *names: str) -> bool:
    """Whether `call` is a standing call of one of the functions `names`."""
    return isinstance(call, AppliedUndef) and call.func.__name__ in names


def _without_chain_rule(part: sp.Basic) -> bool:
    """Whether `part` is a call or power that isn't a function of numbers, though sympy's
    chain rule would take it for one: a standing call that binds a variable, as
    `VECTOR(u, k, 1, n)` with an unknown `n` does, that picks an element, or that rounds,
    as `APPROX` in a definition's body; or a function or a power of a vector or set, as
    `F([x, 1])` or `SIN(VECTOR(u, k, 1, n))`."""
    if isinstance(part, Suspended):
        return False
    if _named(part, "APPROX", "ELEMENT", *BINDING_FUNCTIONS) or binds_values(part):
        return True
    return _of_numbers(part) and any(map(_compound, part.args))


def _of_numbers(part: sp.Basic) -> bool:
    """Whether `part` is a power or a call of a function of sympy's or of an unknown one,
    which are differentiated by the chain rule."""
    return isinstance(part, (AppliedUndef, sp.Pow, Power)) or (
        isinstance(part, Application) and type(part).__module__.startswith("sympy.")
    )


def _compound(value: sp.Basic, indices: int = 0) -> bool:
    """Whether `value`, or what it gives with that many `indices` taken, is or may be a
    vector or set, as far as it shows: an unknown function is taken to be a number."""
    if _named(value, "ELEMENT"):
        # An index that is a vector picks several elements.
        taken = [index for index in value.args[1:] if not _compound(index)]
        return _compound(value.args[0], indices + len(taken))
    if _named(value, "TABLE"):
        return indices < 2 or _compound(value.args[0], indices - 2)
    if (
        isinstance(value, Vector)
        or is_set(value)
        or is_elided(value)
        or _named(value, "ITERATES", "MAP_LIST", "SELECT", "VECTOR")
    ):
        return not indices or any(_compound(each, indices - 1) for each in value.args)
    if isinstance(value, CALCULUS_HEADS) or _named(value, "APPROX", *BINDING_FUNCTIONS):
        return _compound(value.args[0], indices)
    if isinstance(value, AppliedUndef):
        return False
    if isinstance(value, sp.Piecewise):
        return any(_compound(branch, indices) for branch, _ in value.args)
    return (
        isinstance(value, (sp.Add, sp.Mul, Dot, Added, Quotient)) or _of_numbers(value)
    ) and any(_compound(each, indices) for each in value.args)


def _part_derivative(part: sp.Basic, variable: sp.Basic) -> sp.Basic | None:
    """The derivative of a part that is `_without_chain_rule`, or None for it to stand.

    The derivative of a rounded value is the derivative rounded: `DIF(APPROX(b*LN(x)), x)`
    is `APPROX(b/x)`. A vector or sum over a range is differentiated term by term, where
    the range doesn't depend on the variable, and an element of a vector is differentiated
    in the vector. A call is constant in a variable it binds.
    """
    first, *rest = part.args
    if (
        binds_values(part)
        and variable in binding_parts(part)[1]
        and not any(variable in argument.free_symbols for argument in rest[1:])
    ):
        return sp.S.Zero
    if any(variable in argument.free_symbols for argument in rest):
        return None
    if (
        _named(part, "APPROX")
        or (_named(part, "VECTOR", "SUM") and binds_values(part))
        or (_named(part, "ELEMENT") and _compound(first))
    ):
        slope = _made_plain(sp.diff(_made_opaque(first), variable))
        return slope if slope == 0 else part.func(slope, *rest)
    return None


def _rounding_of(call: sp.Basic) -> sp.Basic:
    """The standing `APPROX` call, with the factors that hold no number to round (integer
    powers of variables) taken out: `APPROX(u/x)` is `APPROX(u)/x`."""
    value, *digits = call.args
    plain = [
        factor
        for factor in sp.Mul.make_args(value)
        if factor.is_Symbol
        or (factor.is_Pow and factor.base.is_Symbol and factor.exp.is_Integer)
    ]
    rest = sp.Mul(*(f for f in sp.Mul.make_args(value) if f not in plain))
    return sp.Mul(*plain) * call.func(rest, *digits)


def _by_a_later_variable_first(standing: sp.Derivative) -> sp.Derivative | None:
    """A mixed derivative that stands, with a variable after the first taken first, or
    None. Sympy leaves the later variables be once one has no derivative that can be
    written, as the index of an indefinite sum hasn't: `DIF(DIF(SUM(F(k, x), k), k), x)`
    is `DIF(SUM(DIF(F(k, x), x), k), k)`."""
    counts = standing.variable_count
    for place in range(1, len(counts)):
        taken = attempt(standing.expr, lambda e: sp.diff(e, counts[place]))
        if taken is not None and not isinstance(taken, sp.Derivative):
            rest = [*counts[:place], *counts[place + 1 :]]
            return sp.Derivative(taken, *rest, evaluate=False)
    return None


# SymPy limitation, still in 1.15.0rc3: diff takes a product to a high order by the
# general Leibniz rule: the 10th derivative of `prod(1 + x**i for i in range(1, 11))`
# takes about 45 seconds.
def _polynomial_derivative(head: sp.Derivative) -> sp.Basic | None:
    """A higher derivative of a product of polynomials in one variable, worked out on
    the expanded polynomial, or None for any other derivative.

    Sympy differentiates a product `n` times by the general Leibniz rule, a term for
    every way of sharing out the `n` differentiations, so the tenth derivative of the
    product of `1 + x^i` for `i` from 1 to 10 has tens of thousands of terms and takes
    half a minute; expanded first, it takes milliseconds."""
    if len(head.variable_count) != 1 or not isinstance(head.expr, sp.Mul):
        return None
    ((variable, count),) = head.variable_count
    if not (isinstance(count, sp.Integer) and count > 1):
        return None
    try:
        polynomial = sp.Poly(head.expr, variable)
    except sp.PolynomialError:
        return None
    if not all(coefficient.is_number for coefficient in polynomial.coeffs()):
        return None
    return polynomial.diff((variable, int(count))).as_expr()


def _by_cases(expression: sp.Basic, variables: set) -> sp.Basic | None:
    """`expression` with each suspended conditional in `variables` written as the
    `Piecewise` of its branches (see `branched`), or None if it has none.

    Calculus in a variable works on each case where its test picks it, so a function
    defined by cases has a derivative and one-sided limits. A conditional in a branch
    is written out too, to a few levels.
    """

    def in_variables(found: sp.Basic) -> bool:
        return isinstance(found, Suspended) and bool(found.free_symbols & variables)

    changed = False
    for _ in range(_CASE_LEVELS):
        found = [part for part in expression.atoms(Suspended) if in_variables(part)]
        cases = {part: branched(part) for part in found}
        cases = {part: value for part, value in cases.items() if value is not None}
        if not cases:
            break
        expression = expression.xreplace(cases)
        changed = True
    # The arithmetic of the branches that are vectors is still to do: sympy has moved the
    # square of `IF(a > 0, [x, 1], [1, x])` into them.
    return vectors_settled(expression) if changed else None


#: How deep `_by_cases` writes out conditionals in the branches of conditionals.
_CASE_LEVELS = 4


def _integral_by_steps(head: sp.Integral) -> sp.Integral | None:
    """An integral over one variable of a function defined by cases, with each case
    multiplied by the step functions of its test, or None.

    `INT(IF(1 <= t <= 2, COS(t), 0), t, 0, u)` is `INT(COS(t)*(SIGN(t - 1) - SIGN(t -
    2))/2, t, 0, u)`, as `CHI(1, t, 2)` writes the same indicator. The two integrands
    differ only where a test is on its boundary, which no integral sees. Only tests
    built from comparisons, by AND, OR and NOT, are written so, and a conditional must
    have a value in every case.
    """
    if len(head.limits) != 1:
        return None
    variable = head.limits[0][0]
    cases = _by_cases(head.function, {variable})
    if cases is None:
        return None

    def indicator(test: sp.Basic) -> sp.Basic | None:
        if isinstance(test, (sp.StrictLessThan, sp.LessThan)):
            return (1 - sp.sign(test.lhs - test.rhs)) / 2
        if isinstance(test, (sp.StrictGreaterThan, sp.GreaterThan)):
            return (1 + sp.sign(test.lhs - test.rhs)) / 2
        parts = [indicator(arg) for arg in test.args]
        if any(part is None for part in parts):
            return None
        if isinstance(test, sp.And):
            return sp.Mul(*parts)
        if isinstance(test, sp.Or):
            return 1 - sp.Mul(*(1 - part for part in parts))
        if isinstance(test, sp.Not):
            return 1 - parts[0]
        return None

    def stepped(piecewise: sp.Piecewise) -> sp.Basic | None:
        total, outside = sp.S.Zero, sp.S.One
        earlier: list[sp.Basic] = []
        for value, test in piecewise.args:
            if value.has(sp.nan) and _nowhere_between(
                sp.And(test, *(sp.Not(other) for other in earlier)), head.limits[0]
            ):
                value = sp.S.Zero
            if test is sp.true:
                return total + outside * value
            weight = indicator(test)
            if weight is None:
                return None
            total += outside * weight * value
            outside *= 1 - weight
            earlier.append(test)
        return None

    if any(
        branch.has(sp.Piecewise)
        for part in cases.atoms(sp.Piecewise)
        for branch in part.args
    ):
        # Nested conditionals as one, so that a `?` for the values none of them picks is
        # seen as such.
        cases = attempt(cases, sp.piecewise_fold) or cases
    pieces = {part: stepped(part) for part in cases.atoms(sp.Piecewise)}
    if not pieces or any(value is None for value in pieces.values()):
        return None
    function = attempt(cases, lambda c: sp.expand(c.xreplace(pieces)))
    if function is None or function.has(sp.Piecewise, sp.nan):
        return None
    return head.func(function, *head.limits)


def _integral_by_branches(head: sp.Integral, context: Context) -> sp.Basic | None:
    """The integral of a conditional whose tests don't involve the variable of
    integration, as the conditional of its branches' integrals, or None:
    `INT(IF(p > 0, x, x^2), x)` is `IF(p > 0, x^2/2, x^3/3)`."""
    if len(head.limits) != 1:
        return None
    variable = head.limits[0][0]
    function = head.function
    if not isinstance(function, Suspended) or not function.has(variable):
        return None
    cases = branched(function)
    if not isinstance(cases, sp.Piecewise) or any(
        test.has(variable) for _, test in cases.args
    ):
        return None
    branches = []
    for case, test in cases.args:
        part = _worked_out(sp.Integral(case, *head.limits), context)
        branches.append((part, test))
    return sp.Piecewise(*branches)


def _integral_by_pieces(head: sp.Integral) -> sp.Basic | None:
    """A definite integral of a function defined by cases, with ends in known order, as
    the sum of the integrals over the intervals each case applies on, or None.

    A `?` case applying on an interval makes the integral `?`; one applying only at
    single points doesn't count: `INT(IF(0 < x < 1, x, IF(1 < x < 2, 1, ?)), x, 0, 2)`
    is 3/2.

    Conditionals (`IF`) are taken so wherever the tests are on the variable alone; the
    absolute value, sign, step, maximum and minimum of a polynomial in it only between
    numbers or on an infinite interval; with a symbolic end, the step functions' own
    rules give a closed form.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    variable, low, high = head.limits[0]
    if not (low.is_extended_real and high.is_extended_real) or low == high:
        return None
    orientation = (high - low).is_extended_positive
    if orientation is None:
        return None
    if not orientation:
        low, high = high, low
    cases = _by_cases(head.function, {variable})
    if cases is None:
        if not head.function.has(*_KINKS):
            return None
        if low.is_finite and high.is_finite and not (low.is_number and high.is_number):
            return None
        kinks = [
            kink
            for kink in head.function.atoms(*_KINKS)
            if kink.has(variable)
        ]
        if not kinks or not all(
            arg.is_polynomial(variable) and arg.free_symbols <= {variable}
            for kink in kinks
            for arg in kink.args
        ):
            return None
        cases = attempt(head.function, lambda f: f.rewrite(sp.Piecewise))
        if cases is None:
            return None
    folded = attempt(cases, sp.piecewise_fold)
    if not isinstance(folded, sp.Piecewise):
        return None
    if any(test.free_symbols - {variable} for _, test in folded.args):
        return None
    span = sp.Interval(low, high)
    try:
        pairs = _cases_by_region(folded, span)
    except Exception:
        return None
    # The intervals each case applies on, leaving out the points it applies at alone.
    pieces = [
        (case, stretch)
        for case, region in pairs
        for stretch in (region.args if isinstance(region, sp.Union) else (region,))
        if not isinstance(stretch, sp.FiniteSet)
    ]
    if len(pieces) > _PIECES or not all(
        isinstance(stretch, sp.Interval) for _, stretch in pieces
    ):
        return None
    uncovered = span - sp.Union(*(stretch for _, stretch in pieces))
    if not isinstance(uncovered, (sp.FiniteSet, sp.sets.sets.EmptySet)):
        return None
    total = sp.S.Zero
    for case, stretch in pieces:
        if case.has(sp.nan):
            return sp.nan
        part = integral(sp.Integral(case, (variable, stretch.start, stretch.end)))
        if part.has(sp.Integral) or part.has(sp.nan):
            return None
        total += part
    return total if orientation else -total


# SymPy slowness, still in 1.15.0rc3: `Piecewise.as_expr_set_pairs` turns each condition
# into a set with `as_set`, which looks for a period of each comparison in it and then
# runs the general inequality solver on it, about 4 ms for `x > 2`. Folding a product of
# step functions leaves a hundred conditions, each a conjunction of such comparisons.
def _cases_by_region(
    cases: sp.Piecewise, span: sp.Interval
) -> list[tuple[sp.Basic, sp.Set]]:
    """`cases.as_expr_set_pairs(span)` for a real interval `span`: each case with the
    part of `span` it applies on, where it applies anywhere, a case taking only what
    the cases before it left.

    The set where a condition holds is `_where_linear` of it, and sympy's `as_set` of
    any condition that has none. Raises what sympy raises: for conditions on more than
    one variable, and what `as_set` does for a condition it can't turn into a set.
    """
    found: dict[sp.Basic, sp.Set | None] = {}
    pairs = []
    remaining: sp.Set = span
    variables: set[sp.Basic] = set()
    for case, test in cases.args:
        variables |= test.free_symbols
        if len(variables) > 1:
            raise NotImplementedError("conditions on more than one variable")
        where = _where_linear(test, found)
        if where is None:
            where = test.as_set()
        region = remaining.intersect(where)
        remaining = remaining - region
        if region != sp.S.EmptySet:
            pairs.append((case, region))
    return pairs


def _where_linear(
    test: sp.Basic, found: dict[sp.Basic, sp.Set | None]
) -> sp.Set | None:
    """The set of reals where `test` holds, as sympy's `as_set` gives it, for a test
    that combines with `AND`, `OR` and `NOT` only inequalities whose sides differ by
    `k*x + c` with rational `k` and `c`, all in one variable `x`; None for any other.
    `found` remembers the set of each test and part of one, for the other tests of the
    same conditional.

    The set of such an inequality is the ray on one side of `-c/k`, which `as_set`
    finds by solving it, and that of a combination is the intersection, union or
    complement of its parts' sets, as `as_set` builds it.
    """
    if test in found:
        return found[test]
    where: sp.Set | None = None
    if isinstance(test, (sp.And, sp.Or, sp.Not)):
        parts = [_where_linear(part, found) for part in test.args]
        if None not in parts:
            if isinstance(test, sp.And):
                where = sp.Intersection(*parts)
            elif isinstance(test, sp.Or):
                where = sp.Union(*parts)
            else:
                where = parts[0].complement(sp.S.Reals)
    elif isinstance(test, _INEQUALITIES) and len(test.free_symbols) == 1:
        (variable,) = test.free_symbols
        difference = attempt(test, lambda t: sp.Poly(t.lhs - t.rhs, variable))
        if (
            difference is not None
            and difference.degree() == 1
            and all(c.is_Rational for c in difference.all_coeffs())
        ):
            slope, offset = difference.all_coeffs()
            above = isinstance(test, (sp.StrictGreaterThan, sp.GreaterThan))
            strict = isinstance(test, (sp.StrictGreaterThan, sp.StrictLessThan))
            if above == (slope > 0):
                where = sp.Interval(-offset / slope, sp.oo, strict, True)
            else:
                where = sp.Interval(-sp.oo, -offset / slope, True, strict)
    found[test] = where
    return where


#: The comparisons `_where_linear` reads.
_INEQUALITIES = (
    sp.StrictGreaterThan,
    sp.GreaterThan,
    sp.StrictLessThan,
    sp.LessThan,
)

#: The functions whose argument's sign picks a case, which `_integral_by_pieces` splits
#: at on an infinite interval.
_KINKS = (sp.Abs, sp.sign, sp.Heaviside, sp.Max, sp.Min)

#: The most pieces an integral is split into by `_integral_by_pieces`.
_PIECES = 40


def _nowhere_between(test: sp.Basic, limit: tuple) -> bool:
    """Whether `test`, on the variable of a definite integral's `limit`, holds at no more
    than finitely many points between its ends, so that the value of a case it picks
    doesn't count: the `?` that `IF(0 < x < 1, x, IF(1 < x < 2, 1, ?))` gives at 1
    leaves the integral from 0 to 2 defined."""
    if len(limit) != 3:
        return False
    variable, low, high = limit
    if not (low.is_extended_real and high.is_extended_real) or test.free_symbols != {
        variable
    }:
        return False
    if (high - low).is_extended_negative:
        low, high = high, low
    elif not (high - low).is_extended_nonnegative:
        return False
    where = attempt(test, lambda t: t.as_set() & sp.Interval(low, high))
    return isinstance(where, (sp.FiniteSet, sp.sets.sets.EmptySet))


def _constant_exponents(expression: sp.Basic) -> sp.Basic:
    """`expression` with every exponent that is a constant rational function replaced by
    its value.

    Operands reach a calculus head unsimplified, and a function argument can bring an
    exponent like `4*y/(y - x^8/y) - 4*x^4/(y^2/x^4 - x^4)`, which is 4. Taken as it
    stands, the operand isn't a rational function of `y`, and the head is computed over
    a power it can't see through: ODE1.MTH's GEN_HOM_GEN integrates `1/(y^2*x^k - 4*y +
    1)` with such a `k`.
    """

    def constant(power: sp.Basic) -> bool:
        exponent = power.exp
        return (
            bool(exponent.free_symbols)
            and not exponent.is_polynomial()
            and bool(exponent.is_rational_function())
            and sp.count_ops(exponent) <= _CONSTANT_EXPONENT
        )

    def valued(power: sp.Basic) -> sp.Basic:
        value = sp.cancel(power.exp)
        return power if value.free_symbols else power.func(power.base, value)

    def exponent_of(power: sp.Basic) -> bool:
        return isinstance(power, (sp.Pow, sp.exp)) and constant(power)

    if not any(map(exponent_of, expression.atoms(sp.Pow, sp.exp))):
        return expression
    return expression.replace(exponent_of, valued)


#: The largest exponent `_constant_exponents` tries to reduce, in operations.
_CONSTANT_EXPONENT = 60


#: Functions that are constant between jumps, so their derivative is zero wherever it
#: exists.
_PIECEWISE_CONSTANT = (sp.floor, sp.ceiling, sp.sign, sp.Heaviside)


def _flat_between_jumps(derivative: sp.Basic) -> sp.Basic:
    """A derivative with the derivative of every step function taken as zero.

    Floor, sign and unit step are constant between jumps, so by convention their
    derivative is 0: `DIF(FLOOR(x)^2, x)` is 0 and `DIF(x*SIGN(x), x)` is `SIGN(x)`.
    Sympy instead produces `DiracDelta` or leaves an unevaluated derivative of a floor
    (possibly under a `Subs`); all of these become zero.
    """

    def is_flat(expression: sp.Basic) -> bool:
        if isinstance(expression, sp.Subs):
            return expression.expr.is_zero is True
        if isinstance(expression, sp.Derivative):
            return isinstance(expression.expr, _PIECEWISE_CONSTANT)
        return isinstance(expression, sp.DiracDelta)

    if not derivative.has(sp.DiracDelta, sp.Derivative):
        return derivative
    flattened = attempt(derivative, lambda d: d.replace(is_flat, lambda _: sp.S.Zero))
    return derivative if flattened is None else flattened


def _unfinished(head: sp.Basic, context: Context) -> bool:
    """Whether `head` contains an unexpanded call of a defined function.

    Such a call remains only when recursion hit the nesting limit, as with
    `F(n) := DIF(F(n + 1), x)`. It isn't a constant; it lacks `x` only because its body
    was never substituted. Differentiating would wrongly give zero, so the head waits.

    A call of a function whose body quotes a call of itself is not unfinished: it is
    the held value of the call, which a calculus head takes as an unknown function of
    its arguments (see `evaluate._Evaluator._opened_calls`).
    """
    if not context.functions:
        return False
    try:
        calls = head.atoms(AppliedUndef)
    except Exception:
        return False
    return any(
        (definition := context.function(name := type(call).__name__)) is not None
        and definition.body is not None
        and not holds_itself(name, definition.body)
        for call in calls
    )


def _approximation(head: sp.Basic, context: Context) -> sp.Basic:
    """`APPROX(u, n)`: `u` approximated to `n` digits.

    This is what approX does to a whole entry, but at the call's digit count rather
    than the session's. The same rules apply as outside a call, so `APPROX(2 + 3)` is 5.

    If the count isn't a number yet, the head waits: `PARTS(i_)` gives a count in terms
    of an enclosing sum's index, which becomes a number once the sum is expanded.
    """
    value, digits = head.args
    count = digit_count(digits)
    if count is None:
        return head
    approximate = context.with_precision(Precision.APPROXIMATE, count)
    return approximated(value, approximate)


def _antidifference(head: Antidifference, context: Context) -> sp.Basic:
    """`SUM(u, n)`: by Gosper's algorithm, or else as the definite sum from 0 to
    `n - 1`.

    The definite sum `F(n)` satisfies `F(n + 1) - F(n) = u(n)` by construction, so
    whatever closed forms definite sums have serve here too: sines and cosines of a
    linear function of the index (see `_sum_of_waves`), which Gosper's algorithm can't
    do. `SUM(COS(2*pi*x/3), x)` is `-SQRT(3)*COS(2*pi*x/3 + pi/6)/3`.

    Products of sines and cosines are written as sums, and terms free of the index are
    dropped as the constant of summation. A summand undefined at 0 isn't summed from
    there; Gosper's algorithm covers the rational ones.
    """
    value = attempt(head, lambda h: h.doit(deep=False))
    if value is None:
        return _undecided(head)
    if value != head:
        return value
    expression, index = head.args
    if type(index) is not sp.Symbol:
        return head
    start = attempt(expression, lambda e: e.subs(index, 0))
    if start is None or start.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return head
    running = sp.Dummy(index.name, integer=True)
    total = _worked_out(
        sp.Sum(expression.subs(index, running), (running, 0, index - 1)), context
    )
    if total.has(sp.Sum, sp.Product, Antidifference) or not is_written(total):
        return head
    return _without_constant(total, index)


def _without_constant(total: sp.Basic, index: sp.Symbol) -> sp.Basic:
    """An antidifference with products of sines and cosines written as sums, and the
    terms free of `index` dropped, in each branch of a conditional."""
    if isinstance(total, sp.Piecewise):
        return sp.Piecewise(
            *((_without_constant(expr, index), cond) for expr, cond in total.args)
        )
    spread = attempt(total, lambda t: sp.expand(TR8(t)))
    if spread is None:
        return total
    terms = sp.Add.make_args(spread)
    kept = [term for term in terms if term.has(index)]
    return sp.Add(*kept) if kept else total


def _summation(head: sp.Sum) -> sp.Basic:
    """A sum, with a polynomial closed form written factored.

    Derive's summation formulas are factored and stay that way: `SUM(k, k, 0, n)` is
    `n*(n + 1)/2` and `SUM(k^2, k, 1, n)` is `n*(n + 1)*(2*n + 1)/6`. Sympy gives
    Faulhaber's polynomial expanded, so it is factored here.

    This is done here rather than in the pipeline, which never factors: authored
    `n^2/2 + n/2` prints back unchanged in Derive. It isn't gated on length either:
    Derive prints `SUM(k^4, k, 1, n)` as `n*(n + 1)*(6*n^3 + 9*n^2 + n - 1)/30` even
    though that is longer. The normal form never distributes products, so nothing later
    undoes it.

    Only ranges of unknown length get a formula. A range of known length is added up
    term by term like any other sum: `SOLVE.MTH`'s three-term Lagrange expansion is
    `3*y^3/2 - y^2 + y` in the manual (9.1, p.230), not factored.
    """
    if not _counted(head):
        split = _split_over_sequence(head)
        if split is not None:
            return split
        rational = _rational_series(head)
        if rational is not None:
            return rational
        zeta = _hurwitz_zeta_series(head)
        if zeta is not None:
            return zeta
    value = attempt(head, lambda s: s.doit(deep=False))
    if value is None:
        return _undecided(head)
    if _counted(head):
        return value
    if isinstance(value, sp.Sum):
        value = _reflected(head) or _reindexed(head) or _geometric_series(head) or value
    value = _exponential_integral_series(head, value)
    value = _hurwitz_zeta_poles(value)
    # Hurwitz's zeta in the form `ZETA` gives it when written, so the result is a fixed
    # point: `ZETA(3/2, 1/2)` is `(2*SQRT(2) - 1)*ZETA(3/2)`.
    value = attempt(
        value,
        lambda v: v.replace(
            lambda e: isinstance(e, sp.zeta) and len(e.args) == 2,
            lambda e: hurwitz_zeta(*e.args),
        ),
    ) or value
    value = _over_the_counts(head, value)
    value = _standing_where_not_summed(head, value)
    value = _summed_at_poles(head, value)
    if isinstance(value, Vector):
        # Each element of a vector sum is its own closed form: `SUM([k, k^2], k, 0, n)`
        # is a vector of the two factored formulas.
        entries = attempt(value, lambda v: v.func(*map(_factored, v.args)))
        return value if entries is None else entries
    return _factored(value)


# SymPy limitation, still in 1.15.0rc3: `Sum((-1)**(k + 1)*x**k/k, (k, 1, oo))` is the
# negation of a `Piecewise` whose cases are negated, the last a sum of other terms.
def _standing_where_not_summed(head: sp.Sum, value: sp.Basic) -> sp.Basic:
    """`value`, sympy's closed form of the sum `head`, with the sum as asked standing in
    each case of a conditional that sympy left a sum in, and a condition on one real
    variable written as the interval it describes.

    Sympy sums `SUM((-1)^(k + 1)*x^k/k, k, 1, inf)` to the negation of a conditional
    whose cases are `-LN(x + 1)` and the sum of the negated terms; taken into the
    conditional, it is `IF(-1 < x <= 1, LN(x + 1), SUM((-1)^(k + 1)*x^k/k, k, 1, inf))`.
    """
    if not isinstance(value, (sp.Mul, sp.Piecewise)) or not value.has(sp.Piecewise):
        return value
    folded = attempt(value, sp.piecewise_fold)
    if not isinstance(folded, sp.Piecewise):
        return value
    return sp.Piecewise(
        *(
            (head if case.has(sp.Sum) else case, _as_an_interval(condition))
            for case, condition in folded.args
        )
    )


#: The most roots of a closed form's denominator that `_summed_at_poles` makes cases of.
_POLES = 8


# SymPy limitation, still in 1.15.0rc3: `Sum(k*x**(2*k), (k, 1, n))` has a case for
# `x = -1` and none for `x = 1`, where its closed form is undefined too.
# `eval_sum_symbolic` makes a case of the first root of the denominator only.
def _summed_at_poles(head: sp.Sum, value: sp.Basic) -> sp.Basic:
    """`value`, the closed form of the sum `head`, with a case for every value of the
    parameter it has a case for at which the form is undefined and the sum is not.

    `SUM(k*x^(2*k), k, 1, n)` is `n*(n + 1)/2` at both -1 and 1, where the closed form
    divides by zero. The value in a case is the sum of the terms with the root put in. At
    a root where that can't be found, such as 0 where a term is a negative power, there
    is no case, or the one `value` has.

    A sum of several closed forms, each with cases of its own, is summed term by term.
    """
    if len(head.limits) != 1 or not value.has(sp.Piecewise):
        return value
    if isinstance(value, sp.Add):
        if not any(map(_poles, value.atoms(sp.Piecewise))):
            return value
        spread = sp.expand(head.function, power_base=False, power_exp=False)
        if not isinstance(spread, sp.Add):
            return value
        total = []
        for term in spread.args:
            closed = _summation(sp.Sum(term, *head.limits))
            if isinstance(closed, sp.Sum) or closed.has(*_UNDEFINED):
                return value
            total.append(closed)
        return sp.Add(*total)
    poles = _poles(value)
    if not poles:
        return value
    variable = value.args[0].cond.lhs
    cases = {condition: case for case, condition in value.args[:-1]}
    for pole in poles:
        total = _summed_at(head, variable, pole)
        if total is not None:
            cases[sp.Eq(variable, pole)] = total
    return sp.Piecewise(*((c, test) for test, c in cases.items()), value.args[-1])


def _poles(value: sp.Basic) -> list[sp.Basic]:
    """The roots of the denominator of a closed form that comes with a case for one value
    of a parameter, in that parameter and as its domain allows. None are given for
    another conditional, or where that value is the only root.

    A root that isn't found exactly is left out, and so is a root for a real parameter
    that is written with `#i`: it isn't real, or is a sum of complex cube roots, as the
    roots of `x^3 - 3*x - 1` are."""
    if not isinstance(value, sp.Piecewise) or len(value.args) != 2:
        return []
    condition = value.args[0].cond
    if not isinstance(condition, sp.Eq) or not condition.lhs.is_Symbol:
        return []
    variable = condition.lhs
    poles = []
    try:
        denominator = sp.fraction(sp.together(value.args[1].expr))[1]
        for factor in sp.Mul.make_args(denominator):
            base = factor.as_base_exp()[0]
            if not base.has(variable) or not base.is_polynomial(variable):
                continue
            poles += [root for root in sp.solve(base, variable) if root not in poles]
    except Exception:
        return []
    if variable.is_real:
        poles = [root for root in poles if not root.has(sp.I)]
    return [] if len(poles) > _POLES or poles == [condition.rhs] else poles


def _summed_at(head: sp.Sum, variable: sp.Symbol, point: sp.Basic) -> sp.Basic | None:
    """The sum with `point` put in for a parameter, or None if it has no closed form
    that is certain to be defined."""
    index, low, high = head.limits[0]
    if variable in low.free_symbols | high.free_symbols:
        return None
    # From an integer on, the index takes integers only: `(-1)^(2*k)` is 1.
    running = sp.Dummy(index.name, integer=True) if low.is_integer else index

    def plain(base: sp.Basic) -> sp.Basic:
        base = sp.expand(base)
        return sp.radsimp(base) if base.is_number else base

    def term_at(term: sp.Basic) -> sp.Basic:
        # A power's base is 1 at most roots, which a root in radicals hides.
        term = term.subs(index, running).subs(variable, point)
        return sp.powsimp(term, combine="base").replace(
            lambda e: isinstance(e, sp.Pow) and e.exp.has(running),
            lambda e: plain(e.base) ** e.exp,
        )

    term = attempt(head.function, term_at)
    if term is None:
        return None
    # A divisor all the terms share, such as a parameter, isn't the closed form's doing.
    factor, varying = term.as_independent(running, as_Add=False)
    if sp.expand(sp.fraction(factor)[1]).is_zero:
        return None
    total = attempt(sp.Sum(varying, (running, low, high)), lambda s: s.doit(deep=False))
    if total is None or total.has(sp.Sum, sp.Piecewise, running):
        return None
    if sp.fraction(sp.together(total))[1].is_zero is not False:
        return None
    total *= factor
    if total.has(*_UNDEFINED):
        return None
    return _factored(total)


def _as_an_interval(condition: sp.Basic) -> sp.Basic:
    """A condition on one real variable as the interval it describes, where it is one:
    `x /= -1 AND ABS(x) <= 1` is `-1 < x <= 1`. Otherwise the condition as it is."""
    symbols = condition.free_symbols
    if len(symbols) != 1 or isinstance(condition, Relational):
        return condition
    (symbol,) = symbols
    if not symbol.is_extended_real:
        return condition
    where = attempt(condition, lambda c: c.as_set() & sp.S.Reals)
    if not isinstance(where, sp.Interval):
        return condition
    return attempt(where, lambda w: w.as_relational(symbol)) or condition


# SymPy limitation, still in 1.15.0rc3: `Sum((3/4)**k*exp(k*t), (k, 0, oo))` is left
# unevaluated.
def _geometric_series(head: sp.Sum) -> sp.Basic | None:
    """An infinite sum whose terms have a constant ratio `r`, which sympy misses where
    the powers have different bases: `SUM((3/4)^k*#e^(k*t), k, 0, inf)` has `r =
    3*#e^t/4`. It is `IF(ABS(r) < 1, u0/(1 - r))`, `u0` the first term, and diverges
    otherwise, where the sum stands. None if the terms aren't geometric."""
    if len(head.limits) != 1:
        return None
    term = head.function
    index, low, high = head.limits[0]
    if high is not sp.oo or not low.is_finite or not term.has(index):
        return None
    try:
        following = term.subs(index, index + 1)
        ratio = sp.powsimp(sp.expand_power_exp(following / term), force=True)
        if ratio.has(index) or ratio.is_zero is not False:
            return None
        # The forced combination of powers is checked exactly.
        if sp.simplify(following - ratio * term) != 0:
            return None
        first = term.subs(index, low)
        return sp.Piecewise((first / (1 - ratio), sp.Abs(ratio) < 1), (head, True))
    except Exception:
        return None


# SymPy limitation, still in 1.15.0rc3: `Sum(binomial(n - i - 1, n - i), (i, 0, n))` is
# left unevaluated, though for nonnegative integers the sum reversed gives 1.
def _reflected(head: sp.Sum) -> sp.Basic | None:
    """The sum with its terms in reverse order, `i` going to `a + b - i`, when that has
    a closed form the sum as written doesn't get, or None.

    `SUM(COMB(n - i - 1, n - i), i, 0, n)` is `SUM(COMB(k - 1, k), k, 0, n)`, which is
    1. The range must be known not to be empty, `b - a` a nonnegative integer, for the
    closed form to hold for every value.
    """
    if len(head.limits) != 1:
        return None
    index, low, high = head.limits[0]
    length = high - low
    if not (length.is_integer and length.is_nonnegative):
        return None
    reflected = sp.Sum(head.function.subs(index, low + high - index), head.limits[0])
    # The reflected summand may have terms the summand had as one: see `_reindexed`.
    if not _searchable(reflected):
        return None
    value = attempt(reflected, lambda s: s.doit(deep=False))
    if value is None or value.has(sp.Sum):
        return None
    return value


# SymPy limitation, still in 1.15.0rc3: `Sum(1/(k + 1), (k, 0, n))` is left unevaluated,
# though `Sum(1/k, (k, 1, n + 1))` is `harmonic(n + 1)`.
def _reindexed(head: sp.Sum) -> sp.Basic | None:
    """The sum's closed form with its index shifted to stand alone where it is
    displaced by an integer, or None if that has none.

    `SUM(1/(k + 1), k, 0, b - 1)` is `SUM(1/k, k, 1, b)`, the harmonic number `H(b)`,
    which sympy recognizes only in that form. The index must appear displaced by one
    integer only, as `k + c`; the shift `k -> k - c` with the bounds moved by `c` is an
    identity for any integer `c`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    index, low, high = head.limits[0]
    shifts = set()
    for part in sp.preorder_traversal(head.function):
        if isinstance(part, sp.Add) and part.has(index):
            constant, rest = part.as_independent(index, as_Add=True)
            if rest == index and constant.is_Integer:
                shifts.add(constant)
    if len(shifts) != 1:
        return None
    (shift,) = shifts
    term = head.function.subs(index, index - shift)
    moved = sp.Sum(term, (index, low + shift, high + shift))
    # SymPy issue, still in 1.15.0rc3: shifting `k*w(k)` gives `(k - c)*w(k - c)`, which
    # sympy splits into two terms and then searches for a telescope (see
    # `_trigonometric_terms`). With a trigonometric `w` that may never return: the
    # summand `LIN2_CCF(1, 1, n, n, a, b)` sums, with its index shifted, ran for minutes
    # without returning.
    if not _searchable(moved):
        return None
    value = attempt(moved, lambda s: s.doit(deep=False))
    if value is None or value.has(sp.Sum):
        return None
    return value


def _hurwitz_zeta_poles(value: sp.Basic) -> sp.Basic:
    """`value`, sympy's closed form of a sum, without the condition that a Hurwitz zeta
    function's parameter isn't a nonpositive integer.

    Sympy sums `SUM((k + q)^(-z), k, 0, inf)` to `zeta(z, q)` where `RE(z) > 1` and `-q`
    is not in `Naturals0`. Where `-q` is, while `RE(z) > 1`, one term of the sum is a
    power of zero to an exponent with positive real part, so the sum is undefined, and
    so is `ZETA(z, q)` (`?`): the condition adds nothing. Derive has no way to write it,
    and kept, it would leave the case split undecided where `z > 1` is known.
    """
    if not isinstance(value, sp.Piecewise):
        return value

    def pole(test: sp.Basic, others: tuple, case: sp.Basic) -> bool:
        if not (isinstance(test, sp.Not) and isinstance(test.args[0], sp.Contains)):
            return False
        element, where = test.args[0].args
        if where != sp.S.Naturals0:
            return False
        for call in case.atoms(sp.zeta):
            if len(call.args) == 2 and call.args[1] == -element:
                convergent = sp.re(call.args[0]) > 1
                if convergent is sp.true or convergent in others:
                    return True
        return False

    cases = []
    for case, condition in value.args:
        if case.has(sp.zeta):
            tests = conjuncts_of(condition)
            condition = sp.And(*(t for t in tests if not pole(t, tests, case)))
        cases.append((case, condition))
    return sp.Piecewise(*cases)


#: The most terms split off the front of a Hurwitz zeta series to reach the ones whose
#: bases share the sign of the index's coefficient.
_ZETA_TERMS_SPLIT = 100


# SymPy issue, still in 1.15.0rc3: `Sum((1/2 - k)**(-3/2), (k, 0, oo))` is
# `I*zeta(3/2, -1/2)`, whose real part has the wrong sign. `Sum.eval_zeta_function`
# takes `w**(-z)` out of `(w*k + y)**(-z)` whatever `w` is, which holds for principal
# powers only where `w` is positive, `k + y/w` is positive or `z` is an integer.
def _hurwitz_zeta_series(head: sp.Sum) -> sp.Basic | None:
    """The infinite sum of powers `(w*k + y)^(-z)` that sympy sums wrongly, summed
    right where it can be, standing otherwise. None where sympy's rule holds or doesn't
    apply.

    Sympy writes the sum from `k = a` as `w^(-z)*ZETA(z, q)` with `q = a + y/w`, taking
    `w^(-z)` out of each term. With principal powers that holds for every term where
    `w` is positive, `z` is an integer or each `k + y/w` is positive. Otherwise the
    bases of the terms with `k + y/w` negative are on another branch:
    `SUM(1/(1/2 - k)^(3/2), k, 0, inf)` is `2*SQRT(2) + #i*ZETA(3/2, 1/2)`, the first
    term real, not `#i*ZETA(3/2, -1/2)`. Where `q` is a negative rational that isn't an
    integer, those terms are the first `CEILING(-q)`, which are added up on their own
    and the rest summed from there. Where they can't be told apart the sum stands.
    """
    index, low, high = head.limits[0]
    if high is not sp.oo:
        return None
    w, y, z = (sp.Wild(name, exclude=[index]) for name in "wyz")
    found = head.function.match((w * index + y) ** (-z))
    if not found:
        return None
    w, y, z = found[w], found[y], found[z]
    q = low + y / w
    if z.is_integer or w.is_positive or q.is_positive:
        return None
    if q.is_Integer:
        # A term's base is zero, which sympy's condition leaves to the sum.
        return None
    if len(head.limits) != 1 or not q.is_Rational:
        return head
    count = sp.ceiling(-q)
    if count > _ZETA_TERMS_SPLIT:
        return head
    first = sp.Add(*(head.function.subs(index, low + j) for j in range(count)))
    return first + _summation(sp.Sum(head.function, (index, low + count, high)))


# SymPy issue, still in 1.15.0rc3: `Sum(x**k/(k*factorial(k)), (k, 1, oo))` is `Ei(x) -
# log(x) - EulerGamma`, which is off by `I*pi` for `x < 0`, where the series is real; a
# negative assumption on `x` isn't used. (It is also undefined at 0, as a generic closed
# form may be.) The same cause as item H2 of https://github.com/sympy/sympy/issues/31283.
def _exponential_integral_series(head: sp.Sum, value: sp.Basic) -> sp.Basic:
    """`value`, sympy's closed form of the sum `head`, with its exponential integrals
    made right for every value of their argument, or `head` if they can't be.

    Sympy sums `SUM(x^k/(k*k!), k, 1, inf)` to `EI(x) - LN(x) - euler_gamma`, which holds
    for positive `x` only: for negative `x` it is off by `pi*#i`, as the series is real,
    and the right form is `EI(x) - LN(-x) - euler_gamma`; at 0 it is undefined, while the
    series is 0. So a logarithm of an `EI` argument known negative is taken of its
    negation, and an argument of unknown sign leaves the sum standing. A number argument
    comes on the polar plane, `EI(exp_polar(pi*#i))` for -1, which is `EI(-1) + pi*#i`
    on the real line.
    """
    if not isinstance(value, sp.Basic) or not value.has(sp.Ei):
        return value
    half_turn = sp.exp_polar(sp.I * sp.pi)

    def off_the_plane(e: sp.Basic) -> sp.Basic:
        size, turn = e.args[0].as_independent(sp.exp_polar, as_Add=False)
        if turn != half_turn or not size.is_positive:
            return e
        if isinstance(e, sp.Ei):
            return sp.Ei(-size) + sp.I * sp.pi
        return sp.log(size) + sp.I * sp.pi

    def polar(e: sp.Basic) -> bool:
        return isinstance(e, (sp.Ei, sp.log)) and e.args[0].has(sp.exp_polar)

    value = attempt(value, lambda v: v.replace(polar, off_the_plane))
    if value is None or value.has(sp.exp_polar):
        return head
    negated = {}
    for call in value.atoms(sp.Ei):
        argument = call.args[0]
        if argument.is_positive or argument.is_number and argument.is_negative:
            continue
        if not argument.is_extended_negative:
            return head
        negated[sp.log(argument)] = sp.log(-argument)
    return value.xreplace(negated) if negated else value


# SymPy issue, still in 1.15.0rc3: a convergent rational series is split into divergent
# parts and summed to nan: `Sum(1/(k*(2*k + 1)), (k, 1, oo))`, which is `2 - 2*log(2)`.
# Reported in a comment on https://github.com/sympy/sympy/issues/15838.
def _rational_series(head: sp.Sum) -> sp.Basic | None:
    """An infinite sum of a rational function with rational coefficients and simple
    rational poles, by the digamma function `psi`, or None if the summand isn't one.

    In partial fractions such a summand is a sum of `c_i/(k - p_i)`, and if its
    denominator has degree at least two more than its numerator, the series converges
    absolutely and the `c_i` add up to zero. As `SUM(1/(k - p) - 1/(k - q), k, a, inf)`
    is `psi(a - q) - psi(a - p)`, the sum is `-SUM(c_i*psi(a - p_i))`, and Gauss's
    theorem writes `psi` at a rational point in logarithms and `pi`:
    `SUM(1/((3*k + 1)*(3*k + 2)*(3*k + 3)), k, 0, inf)` is `SQRT(3)*pi/12 - LN(3)/4`.

    Sympy splits such a sum into divergent parts, and for `SUM(1/(k*(2*k + 1)), k, 1,
    inf)` answers `nan` from `inf - inf`. A pole in the range makes the sum undefined:
    `SUM(1/(k^2 - 1), k, 0, inf)` is `?`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    index, low, high = head.limits[0]
    if high != sp.oo or not low.is_Integer or head.function.free_symbols != {index}:
        return None
    if not head.function.is_rational_function(index):
        return None
    try:
        numerator, denominator = sp.fraction(sp.cancel(head.function))
        top, bottom = sp.Poly(numerator, index), sp.Poly(denominator, index)
    except sp.PolynomialError:
        return None
    if not (top.domain.is_QQ or top.domain.is_ZZ) or bottom.degree() < top.degree() + 2:
        return None
    if not (bottom.domain.is_QQ or bottom.domain.is_ZZ):
        return None
    poles = sp.roots(bottom)
    if sum(poles.values()) != bottom.degree() or any(
        times != 1 or not pole.is_Rational for pole, times in poles.items()
    ):
        return None
    if any(pole.is_Integer and pole >= low for pole in poles):
        return sp.nan
    total = sp.S.Zero
    for pole in poles:
        residue = sp.cancel(numerator / sp.diff(denominator, index)).subs(index, pole)
        total -= residue * sp.digamma(low - pole)
    closed = attempt(
        total, lambda t: sp.expand(sp.expand_log(sp.expand_func(t), force=True))
    )
    if closed is None or closed.has(sp.polygamma, sp.EulerGamma):
        return None
    return closed


def _split_over_sequence(head: sp.Sum) -> sp.Basic | None:
    """A sum over the elements of an unknown sequence, split into a sum per term.

    `SUM((y SUB i - b)^2, i, 1, n)` is `SUM(y SUB i^2, i, 1, n) - 2*b*SUM(y SUB i, i, 1,
    n) + b^2*n`: the summand is expanded, each term's factors free of the index are
    taken out, and the terms without a subscript get their closed forms. None if the
    summand has no subscript by the index, or splitting leaves it as it was.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    index = head.limits[0][0]
    if not any(index in part.args for part in head.function.atoms(Subscript)):
        return None
    expanded = attempt(head.function, sp.expand)
    if expanded is None:
        return None
    total = []
    for term in sp.Add.make_args(expanded):
        factor, varying = term.as_independent(index, as_Add=False)
        part = sp.Sum(varying, head.limits[0])
        if not varying.atoms(Subscript):
            part = _summation(part)
        total.append(factor * part)
    if len(total) == 1 and total[0] == head:
        return None
    return sp.Add(*total)


def _counted(head: sp.Sum | sp.Product) -> bool:
    """Whether every range of `head` has a known number of terms.

    This distinguishes a sum added up term by term from one given by a formula. A
    symbolic or infinite bound makes the count unknown, as in `SUM(k, k, 1, n)` or
    `SUM(2^-k, k, 0, inf)`.
    """
    return all(
        len(limit) == 3 and (limit[2] - limit[1]).is_Integer for limit in head.limits
    )


#: How many term counts a closed form is checked against before it is trusted.
_COUNTS_CHECKED = 6


# SymPy issue, still in 1.15.0rc3: `Sum((-1)**k*binomial(n, k), (k, 0, n))` is 0, which is
# wrong at `n = 0`. Reported as https://github.com/sympy/sympy/issues/30593, with open PR
# 30594.
# SymPy limitation, fixed in part in 1.15.0rc3: terminating binomial sums come with a
# hypergeometric convergence condition; 1.15.0rc3 sums `Sum(binomial(n, k)*x**k, (k, 0,
# n))` to `(x + 1)**n` for a nonnegative integer `n`, but for an `n` only known to be an
# integer it is still conditional. Reported as
# https://github.com/sympy/sympy/issues/14142.
def _over_the_counts(head: sp.Sum, value: sp.Basic) -> sp.Basic:
    """The closed form of a sum whose summand involves its upper limit, valid for
    integer term counts.

    Sympy treats `SUM(COMB(n, k), k, 0, n)` as a hypergeometric series over all `k` and
    attaches a convergence condition for real `n`: `2^n` where `n > -1`, or
    `(x + 1)^n` with a condition on `ABS(x)`. But the sum only makes sense for integer
    `n`, where the series terminates at `n` on its own, so the condition is irrelevant:
    `(x + 1)^n` holds for every `x` (the binomial theorem). The condition is dropped if
    the closed form matches the explicit sum for the first few counts. Each checked
    range has at least one term; at `n = -1` the range is empty.

    Unconditional closed forms are checked too, since sympy's shortcuts can be wrong at
    small counts: it gives 0 for `SUM((-1)^k*COMB(n, k), k, 0, n)`, which is 1 at
    `n = 0`. Such an answer is replaced by the hypergeometric one (`0^n`) if that
    checks out, and otherwise the sum stands.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return value
    index, low, high = head.limits[0]
    bounds = high.free_symbols
    if not low.is_Integer or len(bounds) != 1:
        return value
    (bound,) = bounds
    if bound == index or bound not in head.function.free_symbols:
        return value
    conditional = (
        isinstance(value, sp.Piecewise)
        and len(value.args) == 2
        and value.args[1].cond is sp.true
        and value.args[1].expr.has(sp.Sum)
    )
    if conditional:
        candidate = value.args[0].expr
    elif value.has(sp.Sum) or not isinstance(value, sp.Expr):
        return value
    else:
        candidate = value
    if _holds_at_the_counts(candidate, head, bound):
        return candidate
    hypergeometric = attempt(
        head.function,
        lambda f: sp.concrete.summations.eval_sum_hyper(f, (index, low, high)),
    )
    if isinstance(hypergeometric, sp.Piecewise):
        hypergeometric = hypergeometric.args[0].expr
    if hypergeometric is not None and not hypergeometric.has(sp.Sum):
        if _holds_at_the_counts(hypergeometric, head, bound):
            return hypergeometric
    return value if conditional else head


def _holds_at_the_counts(candidate: sp.Basic, head: sp.Sum, bound: sp.Symbol) -> bool:
    """Whether `candidate` equals the sum `head` for the first `_COUNTS_CHECKED` values
    of `bound` that give a nonempty range, for any values of the other variables."""
    index, low, high = head.limits[0]
    reduced = attempt(candidate, sp.gammasimp)
    if reduced is None:
        return False
    checked = 0
    for count in range(-4, 4 * _COUNTS_CHECKED):
        top = high.subs(bound, count)
        if not top.is_Integer or top < low:
            continue
        terms = head.function.subs(bound, count)
        added = attempt(terms, lambda t: sp.Sum(t, (index, low, top)).doit())
        closed = attempt(reduced, lambda c: c.subs(bound, count))
        if added is None or closed is None or closed.has(sp.nan, sp.zoo, sp.oo):
            return False
        difference = attempt(closed - added, sp.expand)
        if difference is None:
            return False
        if difference != 0:
            difference = attempt(difference, sp.simplify)
            if difference != 0:
                return False
        checked += 1
        if checked == _COUNTS_CHECKED:
            return True
    return False


def _closed_by_rule(head: sp.Sum | sp.Product, context: Context) -> sp.Basic | None:
    """A closed form for a sum or product sympy can't do, by a rule for its summand's
    shape, or None.

    Sums of sines or cosines of the index, products of exponentials and sums of
    logarithms each follow from one identity, while sympy either leaves them or never
    returns: see `_sum_of_waves`, `_product_of_powers` and `_sum_of_logarithms`. Ranges
    of known length are added up term by term instead.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3 or _counted(head):
        return None
    if isinstance(head, sp.Product):
        return _product_of_powers(head, context)
    waves = _sum_of_waves(head, context)
    if waves is not None:
        return waves
    return _sum_of_logarithms(head, context)


# SymPy limitation, still in 1.15.0rc3: `Sum(sin(k), (k, 1, n))` is left unevaluated.
def _sum_of_waves(head: sp.Sum, context: Context) -> sp.Basic | None:
    """Closed form of a sum of sines and cosines of a linear function of the index.

    The terms `SIN(a*k + b)` for `k` from `p` to `q` are `N = q - p + 1` equally spaced
    points on a circle, and their sum is the imaginary part of a geometric sum of
    `#e^(#i*(a*k + b))`:

        SIN(N*a/2)/SIN(a/2) * SIN(a*(p + q)/2 + b),

    and likewise for cosine: `SUM(SIN(k), k, 1, n)` is
    `SIN(n/2)*SIN((n + 1)/2)/SIN(1/2)`. If the step `a` is a multiple of `2*pi`, every
    term is equal and the sum is `N*SIN(b)`; if it may be one, the answer is an `IF`,
    just as `SUM(x^k, k, 0, n)` has one on `x = 1`.

    A telescoping pair is left to sympy: `SUM(SIN(k + 1) - SIN(k), k, 1, n)` gives
    `SIN(n + 1) - SIN(1)`, shorter than this formula.

    Terms with equal step and phase are combined, and non-trigonometric terms are summed
    separately. Products of waves, or waves with index-dependent amplitude, are left to
    `_searchable`, since sympy can't sum them and may never return.
    """
    index, low, high = head.limits[0]
    if low.has(sp.oo, -sp.oo) or high.has(sp.oo, -sp.oo):
        return None
    expanded = attempt(head.function, sp.expand)
    if expanded is None:
        return None
    waves: dict[tuple[type, sp.Basic, sp.Basic], sp.Basic] = {}
    rest = []
    for term in sp.Add.make_args(expanded):
        amplitude, wave = term.as_independent(index, as_Add=False)
        is_wave = isinstance(wave, (sp.sin, sp.cos))
        line = _linear(wave.args[0], index) if is_wave else None
        if line is not None:
            key = (type(wave), *line)
            waves[key] = waves.get(key, sp.S.Zero) + amplitude
        elif any(f.has(index) for f in term.atoms(TrigonometricFunction)):
            return None
        else:
            rest.append(term)
    if not waves or _telescoping(expanded, index):
        return None
    total = sp.S.Zero
    if rest:
        total = _worked_out(sp.Sum(sp.Add(*rest), head.limits[0]), context)
        if total.has(sp.Sum):
            return None
    count = high - low + 1
    for (wave, step, phase), amplitude in waves.items():
        half = step / 2
        spread = sp.sin(count * half) / sp.sin(half)
        generic = spread * wave(step * (low + high) / 2 + phase)
        same = count * wave(phase)
        if sp.sin(half).is_zero:
            closed = same
        elif sp.sin(half).is_zero is False:
            closed = generic
        else:
            closed = sp.Piecewise((same, sp.Eq(sp.sin(half), 0)), (generic, True))
        total += amplitude * closed
    return total


def _linear(argument: sp.Basic, index: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """The slope and intercept of `argument` as a line in `index`, or None."""
    try:
        line = sp.Poly(argument, index)
    except sp.PolynomialError:
        return None
    if line.degree() != 1:
        return None
    step, phase = line.all_coeffs()
    if step.has(index) or phase.has(index):
        return None
    return step, phase


# SymPy limitation, still in 1.15.0rc3: `Product(exp(k), (k, 1, n))` and
# `Product(exp(1/k**2), (k, 1, oo))` are left unevaluated.
def _product_of_powers(head: sp.Product, context: Context) -> sp.Basic | None:
    """A product of powers of one positive base, as the base to the sum of exponents:
    `PRODUCT(#e^k, k, 1, n)` is `#e^(n*(n + 1)/2)` and `PRODUCT(#e^(1/k^2), k, 1, inf)`
    is `#e^(pi^2/6)`.

    By continuity this holds for infinite products too, giving `inf` or 0 for a
    divergent sum. If the sum has no closed form, the product stands:
    `PRODUCT(#e^(1/k), k, 1, n)` would need a harmonic number.
    """
    index = head.limits[0][0]
    function = head.function
    if isinstance(function, sp.exp):
        base, exponent = sp.E, function.args[0]
    elif isinstance(function, sp.Pow) and not function.base.has(index):
        base, exponent = function.base, function.exp
    else:
        return None
    if not exponent.has(index) or base.is_positive is not True:
        return None
    total = _worked_out(sp.Sum(exponent, head.limits[0]), context)
    if total.has(sp.Sum, sp.Product):
        return None
    return sp.exp(total) if base == sp.E else base**total


# SymPy limitation, still in 1.15.0rc3: sums of logarithms like `Sum(log(k), (k, 1, n))`
# and `Sum(log(1 + 1/k), (k, 1, n))` are left unevaluated.
def _sum_of_logarithms(head: sp.Sum, context: Context) -> sp.Basic | None:
    """A sum of logarithms, as the logarithm of the product of their arguments if that
    has a closed form: `SUM(LN(k), k, 1, n)` is `LN(n!)` and `SUM(LN(1 + 1/k), k, 1, n)`
    telescopes to `LN(n + 1)`.

    This needs every argument in the range to be known positive. By continuity it also
    holds for infinite sums.
    """
    index, low, high = head.limits[0]
    if not isinstance(head.function, sp.log):
        return None
    argument = head.function.args[0]
    step = sp.Dummy("j", integer=True, nonnegative=True)
    reached = attempt(argument, lambda a: a.subs(index, low + step))
    if reached is None or reached.is_positive is not True:
        return None
    product = _worked_out(sp.Product(argument, head.limits[0]), context)
    if product.has(sp.Sum, sp.Product):
        return None
    return sp.log(product)


def _factored(value: sp.Basic) -> sp.Basic:
    """Factor a closed form if it is a polynomial; unevaluated sums are left alone."""
    if value.has(sp.Sum) or not _polynomial(value):
        return value
    factored = attempt(value, sp.factor)
    if factored is None:
        return value
    return factored


def _polynomial(value: sp.Basic) -> bool:
    """Whether `value` is a polynomial with at least one variable.

    Numbers are excluded because `factor` would write 12 as `2^2*3`; `SUM(k, k, 1, 5)`
    should stay 15. `value` need not be an expression (a sum of truth values is a truth
    value), so failures count as no.
    """
    try:
        return bool(value.free_symbols) and value.is_polynomial() is True
    except Exception:
        return False


def _product(head: sp.Product) -> sp.Basic:
    """A product, by sympy first and then by definition.

    Sympy can't do infinite products like `PRODUCT(1 - 1/k^2, k, 2, inf)` directly, but
    it can take the limit of the partial products, which is the definition. So an
    infinite product sympy leaves standing goes to `_partial_products`.
    """
    value = attempt(head, lambda p: p.doit(deep=False))
    if value is None:
        return head
    if not isinstance(value, sp.Product):
        return value
    partial = _partial_products(value)
    return value if partial is None else partial


# SymPy behavior, as documented: `Product(1 - 1/k**2, (k, 2, oo))` is left unevaluated,
# and the Product docstring takes such a product as the limit of the finite one.
def _partial_products(head: sp.Product) -> sp.Basic | None:
    """An infinite product as the limit of the products up to `n`, or None.

    This is sympy's documented workaround and simply the definition: for a
    hypergeometric body the partial product has a closed form in `n`, and its limit is
    the infinite product. `PRODUCT(1 - 1/k^2, k, 2, inf)` telescopes to a ratio of
    rising factorials with limit 1/2, as in Derive; Wallis' product gives `pi/2`, and
    `PRODUCT(k/(k + 1), k, 1, inf)` gives 0.

    Returns None if either step fails (`PRODUCT(COS(pi/2^k), k, 1, inf)` has no closed
    form; `PRODUCT(1 - x/k, k, 1, inf)` depends on the unknown sign of `x`), leaving the
    product unevaluated, as Derive does.

    The lower bound must be known finite, though a declared variable is fine:
    `PRODUCT(1 - 1/k^2, k, m, inf)` is `(m - 1)/m`.

    Oscillating products are left standing: sympy's limits of `(-1)^n` and `(-2)^n` are
    `nan` and complex infinity, and calling `PRODUCT(-1, k, 1, inf)` undefined would
    claim more than the head does. This matches `SUM((-1)^k, k, 1, inf)` standing
    unevaluated. Divergence to infinity is a value, so `PRODUCT((k + 1)/k, k, 1, inf)`
    is `inf`.

    The limit may come out in gammas of complex argument, which the reflection formula
    turns into a real hyperbolic: `PRODUCT(1 + 1/k^2, k, 1, inf)` is `SINH(pi)/pi`, not
    `1/(GAMMA(1 - #i)*GAMMA(1 + #i))`. `simplify` is used rather than `gammasimp`
    because only it also cancels the leftovers, and the expression is a constant anyway.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    index, low, high = head.limits[0]
    if high != sp.oo or not low.is_finite:
        return None
    count = sp.Dummy("n", integer=True, positive=True)
    partial = attempt(
        head.function,
        lambda body: sp.Product(body, (index, low, count)).doit(deep=False),
    )
    if partial is None or partial.has(sp.Product):
        return None
    value = attempt(partial, lambda closed: sp.limit(closed, count, sp.oo))
    if value is None or value.has(count, sp.Product, sp.Limit, sp.nan, sp.zoo):
        return None
    reduced = attempt(value, sp.simplify) if value.has(sp.gamma) else None
    return value if reduced is None else reduced


#: Heads that trigger sympy's costly hypergeometric search, which recognizes such
#: terms by their ratios.
_TERMS = (sp.factorial, sp.factorial2, sp.gamma, sp.rf, sp.ff)


# SymPy issue, still in 1.15.0rc3: summation's hypergeometric search (`_eval_sum_hyper`;
# Gosper's algorithm returns at once) doesn't return on a factorial that scales the index
# by more than one: it shifts the index past a zero first term that it can't recognize as
# zero, without bound. Chebyshev's `Sum(t, (k, 0, n/2))` with `t = (-1)**k*factorial(n -
# k)/(factorial(k)*factorial(n - 2*k))*(2*x)**(n - 2*k)` is one.
def _searchable(head: sp.Basic) -> bool:
    """Whether searching for a closed form of this sum is known to terminate.

    A symbolic limit sends sympy into its hypergeometric search, which never returns for
    a summand with a factorial of the index scaled by more than one, like `(n - 2*k)!`
    (how the classical polynomial families are written). Chebyshev's
    `SUM((-1)^k*(n - k)!/(k!*(n - 2*k)!)*(2*x)^(n - 2*k), k, 0, n/2)`, from Derive's
    utility library, was still running after forty minutes. There's no closed form
    anyway, so the sum stands.

    This is deliberately narrow: `SUM(COMB(n, k), k, 0, n)` (`2^n`) and Legendre's
    `SUM((-1)^k*COMB(n, k)*COMB(2*n - 2*k, n)*x^(n - 2*k), k, 0, n/2)` take half a
    second and are allowed.

    The other non-terminating search, for telescoping trigonometric pairs, is handled by
    `_trigonometric_terms`.
    """
    for limit in head.limits:
        if len(limit) < 3 or all(bound.is_number for bound in limit[1:]):
            continue
        if _scaled_term(head.function, limit[0]):
            return False
        if _trigonometric_terms(head.function, limit[0]):
            return False
    return True


# SymPy issue, still in 1.15.0rc3: the telescoping check doesn't finish on
# `Sum(sin(k)*cos(2*k) - sin(3*k)*cos(5*k), (k, 1, n))`.
def _trigonometric_terms(function: sp.Basic, index: sp.Basic) -> bool:
    """Whether two summand terms have trigonometric functions of the index without
    being shifts of each other, which hangs sympy's telescoping check.

    For a two-term summand, sympy first checks whether one term is the other's negation
    shifted along the index, by matching and then by solving `L(k + m) + R(k) = 0` for
    `m`. With trigonometric functions, the solve rewrites everything as exponentials
    and builds polynomials in them. `SUM(SIN(a*k) - SIN(b*k), k, 1, n)` takes four
    seconds, the four sines of the Fourier series in Derive's `INTEGRAL.MTH` take
    ninety, and `SUM(SIN(k)*COS(2*k) - SIN(3*k)*COS(5*k), k, 1, n)` never finishes. A
    third term doesn't help, since pairs are tried in turn.

    Nothing is lost by refusing: if that search fails, sympy can't sum the terms anyway.
    The exception is a pair the match alone settles, such as
    `SIN(k + 1)*COS(k + 1) - SIN(k)*COS(k)`, which telescopes to `SIN(n)*COS(n + 2)`, so
    the same match is tried here first. Hyperbolic terms are excluded; sympy sums them
    as exponentials quickly.
    """
    expanded = attempt(function, sp.expand)
    if expanded is None:
        return False
    waves = [
        term
        for term in sp.Add.make_args(expanded)
        if any(f.has(index) for f in term.atoms(TrigonometricFunction))
    ]
    return len(waves) >= 2 and not _telescoping(expanded, index)


def _telescoping(expanded: sp.Basic, index: sp.Basic) -> bool:
    """Whether the trigonometric terms of `expanded` are a pair sympy telescopes; see
    `_trigonometric_terms`."""
    waves = [
        term
        for term in sp.Add.make_args(expanded)
        if any(f.has(index) for f in term.atoms(TrigonometricFunction))
    ]
    return len(waves) == 2 and _shifted(waves[0], waves[1], index)


def _shifted(left: sp.Basic, right: sp.Basic, index: sp.Basic) -> bool:
    """Whether `right` is `-left` shifted by an integer, matched the way sympy's
    telescoping check does it, with `left` the shifted term."""
    shift = sp.Wild("shift")
    match = (-right).match(left.subs(index, index + shift))
    if match is None or shift not in match or not match[shift].is_Integer:
        return False
    return (left.subs(index, index + match[shift]) + right) == 0


def _scaled_term(function: sp.Basic, index: sp.Basic) -> bool:
    """Whether a factorial in `function` scales `index` by more than one."""
    for call in function.atoms(*_TERMS):
        for argument in call.args:
            coefficient = argument.coeff(index)
            if coefficient.is_number and abs(coefficient) > 1:
                return True
    return False


def _limit_at_both_infinities(head: sp.Limit) -> sp.Basic:
    """`LIM(u, x, +-inf)`: the limit where `x` grows without bound in either direction,
    which exists where the limits at `inf` and at `-inf` are the same. `LIM(-c*(y -
    b)/b, b, +-inf)` is `c`. Otherwise the limit stands."""
    expression, variable = head.args[:2]
    sides = []
    for point, direction in ((sp.oo, "-"), (sp.S.NegativeInfinity, "+")):
        side = _limit(sp.Limit(expression, variable, point, dir=direction))
        if side.has(sp.Limit, sp.nan, sp.AccumBounds):
            return head
        sides.append(side)
    first, second = sides
    if first == second or sp.expand(first - second) == 0:
        return first
    return head


def _limit(head: sp.Limit) -> sp.Basic:
    """A limit, taken over the closed forms of the sums and products inside it.

    Sums and products under a limit stand when their closed form needs a function
    Derive lacks, and the limit can't be taken of the unevaluated head.
    `SUM(1/k^2, k, 1, n)` is a generalized harmonic number, not an acceptable answer,
    but its limit `pi^2/6` is. So the limit is taken of the closed forms, and only the
    result must be in Derive's vocabulary.

    A constant factor is pulled out first, since sympy's series code can lose a product
    of gammas of complex arguments and would give 1 for the limit of the partial
    products of `1 + 1/k^2`, instead of `SINH(pi)/pi`.

    Where the expression is continuous at the point, its value there is the limit, and
    is found by substituting (see `limit_by_substitution`). Evaluation does this for a
    written `LIM`; this covers the rest, such as a prime at a point and limits sympy
    leaves in its answers, and spares sympy's series code, which may spend minutes on
    an integral it can't do.
    """
    expression, variable, point, direction = head.args
    if _nowhere_defined(expression):
        return sp.nan
    if not expression.has(variable) or (
        variable.is_Symbol and variable not in expression.free_symbols
    ):
        # Also covers what is not a number, such as a truth value.
        return expression
    if point is sp.zoo:
        return _limit_at_both_infinities(head)
    by_cases = _limit_by_cases(expression, variable, point, str(direction))
    if by_cases is not None:
        return by_cases
    vanishing = _power_of_a_vanishing_wave(expression, variable, point)
    if vanishing is not None:
        return vanishing
    substituted = limit_by_substitution(expression, variable, point)
    if substituted is not None:
        return substituted
    if moving_integrals(expression, {variable: point}):
        # Sympy would substitute into the integrand. SymPy limitation, still in 1.15.0rc3:
        # subs into an indefinite integral captures its variable: `Integral(x*t,
        # t).subs(x, t)` is `Integral(t**2, t)`. Whether that variable is free is disputed
        # in https://github.com/sympy/sympy/issues/5670; the same capture in a definite
        # integral, plainly wrong, is item I6 of
        # https://github.com/sympy/sympy/issues/31287.
        return head
    if any(variable in found.free_symbols for found in expression.atoms(sp.Subs)):
        return _limit_beside_substitutions(head)
    geometric = _geometric_terms_limit(expression, variable, point)
    if geometric is not None:
        return geometric
    closed = _closed_forms(expression)
    constant, varying = sp.S.One, closed
    try:
        factor, rest = closed.as_independent(variable, as_Add=False)
    except Exception:
        factor = sp.S.One
    if factor != 1 and _finite_nonzero(factor):
        # SymPy issue, still in 1.15.0rc3: limit loses a constant factor written with
        # gamma or exp, `gamma(1/3)` as well as a product of gammas of complex arguments:
        # the limit at `oo` of `gamma(n + 1 - I)*gamma(n + 1 + I)/(gamma(1 - I)*gamma(1 +
        # I)*factorial(n)**2)` is 1, where it is `sinh(pi)/pi`.
        constant, varying = factor, rest
    varying = _symbolic_powers_combined(varying, variable)
    varying = _constant_powers_combined(varying, variable)
    if point is sp.S.NegativeInfinity:
        # Take the limit of the reflection at `inf` instead. SymPy issue, fixed in
        # 1.15.0rc3, so drop this with 1.15: `limit(2**x, x, -oo)` is `oo`. Reported as
        # https://github.com/sympy/sympy/issues/28130, fixed by PR 28148.
        varying, point, direction = varying.subs(variable, -variable), sp.oo, "-"
    asked = sp.Limit(varying, variable, point, dir=direction)
    try:
        value = asked.doit(deep=False)
    except Exception:
        value = _undecided(asked)
    if (
        value is None
        or value == asked
        or (value.has(sp.zoo) and value != sp.zoo)
        or _of_unknown_size(value)
    ):
        signed = _limit_by_the_sign_of_a_parameter(asked)
        value = value if signed is None else signed
    if value is sp.zoo and str(direction) == "+-":
        value = _unsigned_infinity(asked)
    if (value is None or value == asked) and point is sp.oo:
        value = _limit_of_error_functions(varying, variable)
    if value is None or value == asked:
        return head
    if value.has(sp.Limit) and asked != head:
        return head
    value = _bounds_settled(constant * value)
    if value.has(sp.gamma) and value.is_number:
        value = forced(value, sp.simplify)
    split = attempt(value, lambda v: _split_on_a_sign(v, head))
    if split is not None:
        return split
    if any(_complex_sign(found) for found in value.atoms(sp.sign)):
        # Sympy's limit of `b^n` at `inf` is `#e^(inf*SIGN(LN(b)))`, which means
        # something only for `b > 0`: the limit stands where nothing decides it.
        return head
    return value


# SymPy issue, still in 1.15.0rc3: limit drops a `Subs` and leaves what it substitutes
# into: the limit of `Subs(Derivative(G(x), x), x, t**2)` as `t` goes to 0 is
# `Derivative(G(x), x)`.
def _limit_beside_substitutions(head: sp.Limit) -> sp.Basic:
    """The limit of a product with factors holding a `Subs` in the limit's variable: the
    value of those at the point times the limit of the others, if that is finite.
    `LIM(G'(t^2)*SIN(t)/t, t, 0)` is `G'(0)`. Anything else stands."""
    expression, variable, point, direction = head.args
    held, others = [], []
    for factor in sp.Mul.make_args(expression):
        waits = any(variable in part.free_symbols for part in factor.atoms(sp.Subs))
        (held if waits else others).append(factor)
    if not others:
        return head
    value = limit_by_substitution(sp.Mul(*held), variable, point)
    if value is None:
        return head
    rest = _limit(sp.Limit(sp.Mul(*others), variable, point, dir=str(direction)))
    if rest.has(sp.Limit, sp.AccumBounds) or rest.is_finite is not True:
        return head
    return value * rest


# SymPy limitation, still in 1.15.0rc3: for a real `a` of unknown sign, `limit(x**a, x,
# oo)` is `oo**a`.
def _of_unknown_size(value: sp.Basic) -> bool:
    """Whether a limit's value has a power of zero or infinity to an exponent of unknown
    sign: sympy gives `LIM(x^a, x, inf)` as `inf^a`, which is `inf`, 0 or 1."""
    return any(
        power.base in (sp.S.Zero, sp.oo, -sp.oo)
        and power.exp.free_symbols
        and power.exp.is_positive is None
        for power in value.atoms(sp.Pow)
    )


def _complex_sign(found: sp.sign) -> bool:
    """Whether the sign `found` may be of a complex number: of one sympy knows not to be
    real, or of an expression holding a logarithm of a number not proved positive."""
    (argument,) = found.args
    return argument.is_extended_real is False or any(
        logarithm.args[0].is_extended_positive is not True
        for logarithm in argument.atoms(sp.log)
    )


# SymPy limitation, still in 1.15.0rc3: `limit(a + b*(-3/4)**n, n, oo)` raises
# NotImplementedError. The same cause as https://github.com/sympy/sympy/issues/23835.
def _geometric_terms_limit(
    expression: sp.Basic,
    variable: sp.Basic,
    point: sp.Basic,
    context: Context | None = None,
) -> sp.Basic | None:
    """The limit at `inf` of a sum whose terms in `variable` are each
    `c*n^p*r^(k*n + d)`, with `c`, `r` and `d` free of `n`, `p` and `k` rationals, `k`
    nonzero, and `ABS(r^k)` proved below or above 1, by sympy or by the declared
    intervals of `context`: `r = -(SQRT(1 - 4*m) + 1)/2` has `ABS(r) < 1` for `m` in
    `(0, 1/4]`, not in `[0, 1/4]`. At `-inf` it is the limit at `inf` with `n` negated.

    Terms with `ABS(r^k) < 1` vanish, whatever `c` is, and the limit is the sum of the
    other terms: `LIM(a + b*(-3/4)^n, n, inf)` is `a`. Otherwise a single term with
    `c` proved finite and nonzero, beside finite terms free of `n`, decides the limit:
    with `r^k > 1` it is `inf` with the sign of `c`, and with `r^k < -1` the term swings
    between ever larger values of both signs, so the limit is `±inf`, as
    `LIM((-2)^n, n, inf)` is. None where a term is of another form or the comparison is
    not proved."""
    if point is sp.S.NegativeInfinity:
        expression, point = expression.subs(variable, -variable), sp.oo
    if point is not sp.oo or not expression.has(variable):
        return None
    try:
        terms = sp.Add.make_args(sp.expand(expression, deep=False, mul=True))
        kept, growing = [], []
        for term in terms:
            if not term.has(variable):
                kept.append(term)
                continue
            factor, varying = term.as_independent(variable, as_Add=False)
            ratio = _geometric_ratio(varying, variable)
            if factor.has(sp.oo, sp.zoo, sp.nan) or ratio is None:
                return None
            if _proved(ratio, context, "vanishes"):
                continue
            if not (
                _proved(ratio, context, "swings") or _proved(ratio, context, "grows")
            ):
                return None
            growing.append((factor, ratio))
        if not growing:
            return sp.Add(*kept)
        if len(growing) > 1 or not all(term.is_finite for term in kept):
            return None
        ((factor, ratio),) = growing
        if not (factor.is_finite and factor.is_zero is False):
            return None
        if _proved(ratio, context, "swings"):
            return sp.zoo
        return sp.oo * sp.sign(factor) if factor.is_extended_real else None
    except Exception:
        return None


def _geometric_ratio(varying: sp.Basic, variable: sp.Basic) -> sp.Basic | None:
    """The ratio per step of `varying`, a product of powers `r^(k*n + d)` and at most
    one power `n^p`, as the product of the `r^k`; None if it is of another form or has
    no `r^k` other than 1."""
    ratio, polynomial = sp.S.One, False
    for factor in sp.Mul.make_args(varying):
        base, exponent = factor.as_base_exp()
        if base == variable and exponent.is_rational and not polynomial:
            polynomial = True
            continue
        if base.has(variable):
            return None
        slope = exponent.as_independent(variable, as_Add=True)[1]
        step = sp.expand(slope / variable)
        if step.has(variable) or not step.is_rational or step == 0:
            return None
        ratio *= base**step
    return None if ratio == 1 else ratio


def _proved(ratio: sp.Basic, context: Context | None, how: str) -> bool:
    """Whether a power with `ratio` per step is proved to vanish (`ABS(ratio) < 1`),
    to swing (`ratio < -1`) or to grow (`ratio > 1`), by the assumptions or by the
    declared intervals of `context`."""
    if how == "vanishes" and (sp.Abs(ratio) - 1).is_negative:
        return True
    if how == "swings" and (ratio + 1).is_negative:
        return True
    if how == "grows" and (ratio - 1).is_positive:
        return True
    if context is None or ratio.is_extended_real is False:
        return False

    def holds(test: sp.Basic) -> bool:
        # The assumptions may settle a side on their own: `-q < 1` is true for `q`
        # declared positive.
        return test is sp.true or bool(decided(test, context))

    if how == "vanishes":
        return holds(sp.Lt(ratio, 1)) and holds(sp.Gt(ratio, -1))
    if how == "swings":
        return holds(sp.Lt(ratio, -1))
    return holds(sp.Gt(ratio, 1))


# SymPy limitation, still in 1.15.0rc3: `limit(erf((1 + I)*x), x, oo)` is left
# unevaluated.
def _limit_of_error_functions(
    expression: sp.Basic, variable: sp.Basic
) -> sp.Basic | None:
    """The limit at `inf` of a polynomial in error functions `ERF(c*x + d)`, with `x`
    the variable and the constant `c` in the sector `ABS(ARG(c)) <= pi/4`, or None if
    `expression` is no such polynomial.

    `ERF(w)` tends to 1 as `w` goes to infinity within that sector, also on its edges,
    where the Fresnel integrals converge to 1/2, so the polynomial tends to its value
    with each error function 1. Sympy takes no such limit for a complex `c`.
    """
    functions = [
        found
        for found in expression.atoms(sp.erf)
        if found.has(variable)
    ]
    if not functions:
        return None
    for function in functions:
        try:
            slope, rest = sp.Poly(function.args[0], variable).all_coeffs()
        except Exception:
            return None
        if rest.has(variable) or slope.has(variable):
            return None
        real, imaginary = slope.as_real_imag()
        if not (real.is_positive and (real - sp.Abs(imaginary)).is_nonnegative):
            return None
    placeholders = [sp.Dummy() for _ in functions]
    polynomial = expression.xreplace(dict(zip(functions, placeholders, strict=True)))
    if polynomial.has(variable):
        return None
    try:
        sp.Poly(polynomial, *placeholders)
    except sp.PolynomialError:
        return None
    value = polynomial.xreplace(dict.fromkeys(placeholders, sp.S.One))
    return value if value.is_finite else None


# SymPy issue, still in 1.15.0rc3: `limit(Abs(cos(x))**(1/x), x, oo)` and, for real `x`,
# `limit((sin(x)**2)**(1/x), x, oo)` are 1, though the power is 0 at every zero of the
# wave, so there is no limit.
def _power_of_a_vanishing_wave(
    expression: sp.Basic, variable: sp.Basic, point: sp.Basic
) -> sp.Basic | None:
    """The limit at an infinite point of `w^e`, with `w` an even power or the absolute
    value of a sine or cosine of a linear argument and `e` tending to 0 from above:
    `INTERVAL(0, 1)`, or None if it isn't such a power.

    Sympy answers 1 for `(SIN(x)^2)^(1/x)` at `inf`, but the power is 0 at every zero of
    the sine, and takes every value between there and 1 near each of them.
    """
    if not point.is_infinite or not expression.is_Pow:
        return None
    base, exponent = expression.args
    if isinstance(base, sp.Abs):
        wave = base.args[0]
    elif base.is_Pow and base.exp.is_Integer and base.exp.is_even and base.exp > 0:
        wave = base.base
    else:
        return None
    if not isinstance(wave, (sp.sin, sp.cos)):
        return None
    argument = wave.args[0]
    if not (argument.is_polynomial(variable) and sp.degree(argument, variable) == 1):
        return None
    if argument.free_symbols != {variable}:
        return None
    tends = attempt(exponent, lambda e: sp.limit(e, variable, point))
    if tends != 0:
        return None
    side = attempt(exponent, lambda e: sp.limit(sp.sign(e), variable, point))
    if side != 1:
        return None
    return sp.AccumBounds(0, 1)


# SymPy issue, still in 1.15.0rc3: limit runs for minutes on a zero it can't see: on
# `limit((sin(x)**2 + cos(x)**2 - 1)/x, x, 0)`, which is 0, and on a quotient whose
# denominator is identically zero, `limit((tan(x)**2 + 1 - sec(x)**2)/(sin(x)**2 +
# cos(x)**2 - 1), x, 0)`.
def _nowhere_defined(expression: sp.Basic) -> bool:
    """Whether `expression` is a quotient whose denominator is identically zero, like
    `(TAN(x)^2 + 1 - SEC(x)^2)/(SIN(x)^2 + COS(x)^2 - 1)`, so it has no limit anywhere.

    Sympy's limit can spend minutes on such a quotient, which Simplify writes as `?`.
    Other denominators that vanish identically sympy cancels by itself; trigonometric
    ones are checked with the Pythagorean identity.
    """
    if not isinstance(expression, (sp.Mul, sp.Pow)):
        return False
    denominator = attempt(expression, lambda e: sp.fraction(sp.together(e))[1])
    if denominator is None or not denominator.has(TrigonometricFunction):
        return False
    vanished = attempt(denominator, lambda d: _pythagorean(sp.expand(d)))
    return vanished is not None and vanished.is_zero is True


def _limit_by_cases(
    expression: sp.Basic, variable: sp.Basic, point: sp.Basic, direction: str
) -> sp.Basic | None:
    """The limit of a function defined by cases, or None if it isn't one or the limit
    can't be found this way.

    From each side, the case that holds all along that side of the point decides the
    limit: for `IF(x < 1, 2*x + 1, x^2)` at 1 that is 1 from above and 3 from below,
    and a two-sided limit whose sides differ is `?`, or `+-u` for sides `u` and `-u`.
    A case holding only at the point, as in `IF(x = 0, 5, x*SIN(1/x))`, plays no part.
    Which case holds is decided exactly, from the set of values each test holds for.
    """
    cases = _by_cases(expression, {variable})
    if cases is None:
        if not expression.has(sp.Piecewise):
            return None
        cases = expression
    folded = attempt(cases, sp.piecewise_fold)
    if not isinstance(folded, sp.Piecewise):
        return None
    if point is sp.S.Infinity:
        sides = ["-"]
    elif point is sp.S.NegativeInfinity:
        sides = ["+"]
    else:
        sides = ["+", "-"] if direction == "+-" else [direction]
    values = []
    for side in sides:
        value = _one_sided_by_cases(folded, variable, point, side)
        if value is None:
            return None
        values.append(value)
    if len(values) == 2 and values[0] != values[1]:
        difference = attempt(values[0] - values[1], sp.expand)
        if difference is None or not difference.is_number or difference.is_zero is None:
            return None
        if not difference.is_zero:
            opposite = attempt(values[0] + values[1], sp.expand)
            return PlusMinus(values[0]) if opposite == 0 else sp.nan
    return values[0]


def _one_sided_by_cases(
    cases: sp.Piecewise, variable: sp.Basic, point: sp.Basic, side: str
) -> sp.Basic | None:
    """The limit of `cases` from one side of `point`, or None (see `_limit_by_cases`)."""
    for arm, test in cases.args:
        holds = _holds_beside(test, variable, point, side)
        if holds is None:
            return None
        if not holds:
            continue
        if arm is sp.nan:
            return sp.nan
        asked = sp.Limit(arm, variable, point, dir=side)
        value = _limit(asked)
        return None if value == asked or value.has(sp.Limit) else value
    return sp.nan


def _holds_beside(
    test: sp.Basic, variable: sp.Basic, point: sp.Basic, side: str
) -> bool | None:
    """Whether `test` holds all along one side of `point` near it (True), nowhere near
    it on that side (False), or neither or undecided (None)."""
    if test is sp.true:
        return True
    if test.free_symbols != {variable} or not variable.is_extended_real:
        return None
    try:
        holding = test.as_set().intersect(sp.S.Reals)
        failing = sp.S.Reals - holding
        if _absent_beside(failing, point, side):
            return True
        if _absent_beside(holding, point, side):
            return False
    except Exception:
        return None
    return None


def _absent_beside(values: sp.Set, point: sp.Basic, side: str) -> bool:
    """Whether `values` has no points on one side of `point` near it, as decided exactly."""
    if point is sp.S.Infinity:
        return values is sp.S.EmptySet or (values.sup < sp.oo) is sp.true
    if point is sp.S.NegativeInfinity:
        return values is sp.S.EmptySet or (values.inf > -sp.oo) is sp.true
    if side == "+":
        near = values.intersect(sp.Interval.open(point, sp.oo))
        return near is sp.S.EmptySet or (near.inf > point) is sp.true
    near = values.intersect(sp.Interval.open(-sp.oo, point))
    return near is sp.S.EmptySet or (near.sup < point) is sp.true


# SymPy issue, still in 1.15.0rc3: limit compares growth factor by factor and misses
# symbolic powers of the variable cancelling across a product: for positive `k`,
# `limit(x**(-2*k - 2)*p, x, oo)` is `-oo*sign(b**2)`, where it is `2*b - b**2`, for
# KUMMER's `p = -4*a*x**(k + 2)*z - x**2*(b*x**k - z)**2
# + 2*x**(k + 2)*(k + 2)*(b*x**k - z) - 2*x**(k + 2)*(b*k*x**k + b*x**k - z)`.
def _symbolic_powers_combined(expression: sp.Basic, variable: sp.Basic) -> sp.Basic:
    """`expression` multiplied out, if it has powers of `variable` to symbolic
    exponents, so that those powers are combined term by term.

    Sympy's limit compares growth factor by factor and does not see powers of the
    variable cancel across a product: ODE.MTH's KUMMER takes `LIM(x^(-2*k - 2)*(...),
    x, inf)` of a sum with terms in `x^(2*k + 2)`, which is finite, and sympy finds it
    infinite.
    """
    try:
        powers = [
            power
            for power in expression.atoms(sp.Pow)
            if power.base == variable and power.exp.free_symbols - {variable}
        ]
        if not powers or sp.count_ops(expression) > _COMBINED_SIZE:
            return expression
        return sp.expand(expression, log=False)
    except Exception:
        return expression


#: The largest expression, in operations, that `_symbolic_powers_combined` multiplies out.
_COMBINED_SIZE = 200


# SymPy limitation, still in 1.15.0rc3: `limit((sqrt(2) - 1)**(4*n + 4)*(sqrt(2) +
# 1)**(4*n), n, oo)` is left unevaluated.
def _constant_powers_combined(expression: sp.Basic, variable: sp.Basic) -> sp.Basic:
    """`expression` with the powers of positive constants in each product combined
    where their exponents vary alike, and those of reciprocal constants cancelled:
    `(SQRT(2) - 1)^(4*n + 4)*(SQRT(2) + 1)^(4*n)` is `(SQRT(2) - 1)^4`, as `a^e*b^e =
    (a*b)^e` for positive `a` and `b`. Sympy's limit compares the growth of each power
    on its own and does not see such powers cancel. Bases are kept as they are rather
    than multiplied out, so the powers left are still of the bases the other terms
    have."""

    def combined(product: sp.Mul) -> sp.Basic:
        others = []
        varying: dict[sp.Basic, dict[sp.Basic, int]] = {}
        for factor in product.args:
            if (
                factor.is_Pow
                and factor.base.is_number
                and factor.base.is_positive
                and factor.exp.has(variable)
            ):
                fixed, moving = factor.exp.as_independent(variable, as_Add=True)
                counts = varying.setdefault(moving, {})
                counts[factor.base] = counts.get(factor.base, 0) + 1
                others.append(factor.base**fixed)
            else:
                others.append(factor)
        if not any(sum(counts.values()) > 1 for counts in varying.values()):
            return product
        for moving, counts in varying.items():
            bases = list(counts)
            for at, base in enumerate(bases):
                for other in bases[at + 1 :]:
                    if counts[base] and counts[other] and _reciprocal(base, other):
                        cancelled = min(counts[base], counts[other])
                        counts[base] -= cancelled
                        counts[other] -= cancelled
            others.extend(base ** (count * moving) for base, count in counts.items())
        return sp.Mul(*others)

    try:
        if not any(
            power.base.is_number and power.exp.has(variable)
            for power in expression.atoms(sp.Pow)
        ):
            return expression
        return expression.replace(lambda found: found.is_Mul, combined)
    except Exception:
        return expression


def _reciprocal(one: sp.Basic, other: sp.Basic) -> bool:
    """Whether the constants `one` and `other` multiply to 1, exactly."""
    return sp.radsimp(sp.expand(one * other)) == 1


def _split_on_a_sign(value: sp.Basic, head: sp.Limit) -> sp.Basic | None:
    """Rewrite a limit that depends on the sign of a function of its one parameter as a
    conditional on that sign.

    Sympy gives `LIM(a^x, x, inf)` as `#e^(inf*SIGN(LN(a)))`, meaning `inf` for `a > 1`
    and 0 for `0 < a < 1`. Each case gets the sign substituted, and the remaining cases
    (`a = 1`, or where the logarithm isn't real) keep the unevaluated limit. The sign of
    a bare parameter is left alone, since `inf*SIGN(a)` is as clear as a conditional.
    """
    value = _signs_of_reciprocals(value)
    signs = [
        found
        for found in value.atoms(sp.sign)
        if not isinstance(found.args[0], sp.Symbol)
    ]
    if len(signs) != 1:
        return None
    (signed,) = signs
    argument = signed.args[0]
    parameters = argument.free_symbols
    if len(parameters) != 1 or parameters != value.free_symbols:
        return None
    (parameter,) = parameters
    if not parameter.is_extended_real:
        return None
    cases = []
    for sign, relation in ((1, sp.StrictGreaterThan), (-1, sp.StrictLessThan)):
        where = sp.solve_univariate_inequality(
            relation(argument, 0), parameter, relational=True
        )
        if where in (sp.true, sp.false):
            return None
        written = value.xreplace({signed: sp.Integer(sign)})
        if written.has(sp.sign, sp.nan, sp.zoo):
            return None
        cases.append((written, where))
    return sp.Piecewise(*cases, (head, True))


# SymPy issue, still in 1.15.0rc3: for a real parameter of unknown sign, `limit(atan(x/a),
# x, oo)` is `atan(zoo/a)`.
# SymPy limitation, still in 1.15.0rc3: `limit(tanh(a*x), x, oo)` raises
# NotImplementedError, naming the sign it depends on, and so does `limit(exp(-a*x), x,
# oo)`, which has no single expression for both signs.
def _limit_by_the_sign_of_a_parameter(asked: sp.Limit) -> sp.Basic | None:
    """A limit with a real parameter, combined from the cases where the parameter is
    positive and negative.

    Without the sign of `a`, sympy gives `ATAN(±inf/a)` for `LIM(ATAN(x/a), x, inf)` and
    fails on `LIM(TANH(a*x), x, inf)`. With it, sympy answers `pi/2` and `-pi/2`, or 1
    and -1. If one expression in `ABS(a)`, or that times `SIGN(a)`, matches both, it is
    the limit for all nonzero `a` (at zero the expression is a different function).
    Otherwise, if the limit at `a = 0` is found too, the three make a conditional:
    `LIM(#e^(-a*x), x, inf)` is `IF(a > 0, 0, IF(a < 0, inf, 1))`.

    Derive 6.10 gives `?` for `LIM(#e^(-k*t), t, inf)` and `LIM(x^a, x, inf)`. Rederive
    gives `IF(k > 0, 0, IF(k < 0, inf, 1))` and `IF(a > 0, inf, IF(a < 0, 0, 1))`, which
    are right for every value of the parameter. This departure is the maintainer's
    decision, made after reviewing Derive's answer; don't change it to follow Derive
    without asking.
    """
    expression, variable, point = asked.args[:3]
    parameters = asked.free_symbols
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    if not (parameter.is_extended_real and parameter.is_positive is None):
        return None
    size = sp.Dummy("p", positive=True)
    answers = []
    for value in (size, -size):
        answer = attempt(asked, lambda a: a.subs(parameter, value).doit(deep=False))
        if answer is None or answer.has(sp.Limit, sp.zoo, sp.nan):
            return None
        answers.append(answer)
    above, below = answers
    magnitude = above.subs(size, sp.Abs(parameter))
    for candidate in (magnitude, sp.sign(parameter) * magnitude):
        if agrees(candidate.subs(parameter, -size), below):
            return candidate
    at = attempt(asked, lambda a: a.subs(parameter, 0).doit(deep=False))
    if at is None or at.has(sp.Limit, sp.zoo, sp.nan):
        return None
    upper, lower = above.subs(size, parameter), below.subs(size, -parameter)
    if upper == lower:
        return sp.Piecewise((upper, sp.Ne(parameter, 0)), (at, True))
    positive = (upper, sp.StrictGreaterThan(parameter, 0))
    negative = (lower, sp.StrictLessThan(parameter, 0))
    if lower == at:
        return sp.Piecewise(positive, (at, True))
    if upper == at:
        return sp.Piecewise(negative, (at, True))
    return sp.Piecewise(positive, negative, (at, True))


def _finite_nonzero(constant: sp.Basic) -> bool:
    """Whether `constant` is a number proved finite and nonzero, by the assumptions or,
    where those fail (as for `GAMMA(1 + #i)`), by structure: products of such numbers,
    their powers to finite exponents, exponentials of finite numbers, and gamma off its
    poles (it has no zeros)."""
    if not constant.is_number:
        return False
    if constant.is_finite and constant.is_zero is False:
        return True
    if isinstance(constant, sp.Mul):
        return all(_finite_nonzero(factor) for factor in constant.args)
    if isinstance(constant, sp.Pow):
        return _finite_nonzero(constant.base) and constant.exp.is_finite is True
    if isinstance(constant, sp.exp):
        return constant.args[0].is_finite is True
    if isinstance(constant, sp.gamma):
        (argument,) = constant.args
        return argument.is_finite is True and (
            argument.is_integer is False or argument.is_positive is True
        )
    return False


def _closed_forms(expression: sp.Basic) -> sp.Basic:
    """`expression` with each sum and product replaced by sympy's closed form, in
    whatever functions, where it has one."""

    def closed(head: sp.Basic) -> sp.Basic:
        if not _searchable(head):
            return head
        value = attempt(head, lambda h: h.doit(deep=False))
        if isinstance(value, sp.Sum):
            value = _reindexed(head) or value
        return head if value is None else value

    if not expression.has(sp.Sum, sp.Product):
        return expression
    return forced(
        expression,
        lambda e: e.replace(lambda h: isinstance(h, (sp.Sum, sp.Product)), closed),
    )


def _bounds_settled(expression: sp.Basic) -> sp.Basic:
    """`expression` with sign and absolute value of an `INTERVAL` evaluated.

    Both are monotone on each side of zero, so they map bounds to bounds:
    `SIGN(INTERVAL(-1, 1))` is `INTERVAL(-1, 1)` and `ABS(INTERVAL(-2, 1))` is
    `INTERVAL(0, 2)`. Sympy leaves them unevaluated, and its limits produce them:
    `LIM(x*SIN(x), x, inf)` comes back as `inf` times the sign of `SIN(x)`'s bounds,
    which works out to `INTERVAL(-inf, inf)`. Non-numeric bounds are left alone.
    """

    def numeric(bounds: sp.Basic) -> bool:
        return isinstance(bounds, sp.AccumBounds) and all(
            end.is_extended_real for end in bounds.args
        )

    def sign(bounds: sp.Basic) -> sp.Basic:
        low, high = bounds.args
        return sp.AccumBounds(sp.sign(low), sp.sign(high))

    def size(bounds: sp.Basic) -> sp.Basic:
        low, high = bounds.args
        if low.is_extended_nonnegative:
            return bounds
        if high.is_extended_nonpositive:
            return sp.AccumBounds(-high, -low)
        return sp.AccumBounds(0, sp.Max(-low, high))

    if not expression.has(sp.AccumBounds):
        return expression
    for head, rule in ((sp.sign, sign), (sp.Abs, size)):
        expression = forced(
            expression,
            lambda e, h=head, r=rule: e.replace(
                lambda c: isinstance(c, h) and numeric(c.args[0]),
                lambda c: r(c.args[0]),
            ),
        )
    return expression


def _unsigned_infinity(asked: sp.Limit) -> sp.Basic:
    """A two-sided limit sympy answers with unsigned infinity, as Derive answers it.

    Sympy gives unsigned infinity whenever both sides are infinite, but Derive's `±inf`
    is a real infinity of unknown sign, `LIM(1/x, x, 0)`. At a branch point one side
    is imaginary: `1/SQRT(x)` tends to `inf` from the right and to `-#i*inf` from the
    left. That is no value Rederive has, so it is `?`, which is why ODE_APPR.MTH's
    `TAYLOR_ODE1(y^2 + SQRT(x), x, y, 0, 1, 2)` is `?`, as the manual says.
    """
    expression, variable, point = asked.args[:3]
    for direction in ("+", "-"):
        side = attempt(
            asked, lambda a: sp.Limit(expression, variable, point, dir=direction).doit()
        )
        if side is None or side.has(sp.Limit):
            return sp.zoo
        if not _real_infinity(side):
            return sp.nan
    return sp.zoo


def _real_infinity(value: sp.Basic) -> bool:
    """Whether `value` is an infinity of real but possibly unknown sign, such as `inf`
    times the sign of a parameter: `LIM(1/(a*x), x, 0)` from the right is
    `inf*SIGN(1/a)`, and with the other side that is `±inf`, since Derive's `±inf`
    takes in a factor of unknown sign."""
    if value in (sp.oo, sp.S.NegativeInfinity, sp.zoo):
        return True
    if not value.is_Mul:
        return False
    infinite = [factor for factor in value.args if factor in (sp.oo, -sp.oo)]
    others = [factor for factor in value.args if factor not in infinite]
    return len(infinite) == 1 and all(
        isinstance(factor, sp.sign) and _real_where_defined(factor.args[0])
        or factor.is_extended_real and factor.is_zero is False
        for factor in others
    )


# SymPy limitation, still in 1.15.0rc3: sign and Abs of an AccumBounds stay unevaluated,
# so the sides of `limit(sin(1/x)/x, x, 0)` are `oo*sign(AccumBounds(-1, 1))` and its
# negation rather than `AccumBounds(-oo, oo)`, and the two-sided limit raises ValueError.
# Reported as item L11 of https://github.com/sympy/sympy/issues/31282.
def _undecided(head: sp.Basic) -> sp.Basic:
    """The value of a head whose evaluation raised.

    Only two-sided limits get an answer: sympy refuses one whose sides disagree, and
    sides that are negations of each other are exactly what `±` expresses. Sides that
    agree are the limit (`SIN(1/x)/x` gives `INTERVAL(-inf, inf)` from both). Anything
    else is returned as written.
    """
    if not (isinstance(head, sp.Limit) and str(head.args[3]) == "+-"):
        return head
    expression, variable, point = head.args[:3]
    sides = []
    for direction in ("+", "-"):
        try:
            side = sp.Limit(expression, variable, point, dir=direction).doit()
        except Exception:
            return head
        sides.append(_bounds_settled(side))
    right, left = sides
    if right.has(sp.Limit) or left.has(sp.Limit):
        return head
    if right == left:
        return right
    if right != -left:
        return sp.nan
    # Opposite infinite sides make unsigned infinity, which Derive writes `±inf`.
    return sp.zoo if _real_infinity(right) else PlusMinus(right)


# -- the FACTOR, EXPAND and SOLVE heads ---------------------------------------


def _commanded(
    name: str, values: list, divisors: list, context: Context
) -> sp.Basic:
    """Run `FACTOR`, `EXPAND`, `RATE` or one of the solving functions on its evaluated
    arguments.

    `FACTOR(u, amount, x, y, ...)`, `EXPAND(u, amount, x, y, ...)` and `SOLVE(u, x)`
    are the in-expression forms of those commands, so simplifying them runs the
    command, as in the original.

    The operand is simplified at exact precision, as the command itself would do;
    rounding comes only at the end. An equation in it is not decided, so that it is
    left to solve, or factored or expanded as it is. The result is wrapped in
    `Commanded` so later steps don't rewrite it, while an enclosing call like
    `RHS(SOLVE(x^2 = 4, x))` sees its value.

    Derive 6.10 gives `3*(x = -1 OR x = 1)` for `3*FACTOR(x^2 - 1 = 0)`: it solves the
    equation it is given, as one below the top level, before factoring, so nothing is left
    to factor and the 3 multiplies a truth value. Rederive factors the equation it is
    asked to factor, giving `(x + 1)*(x - 1) = 0`, which holds for the same values of `x`.

    `divisors` are what the `SOLVE` equation divides by as written, which the simplified
    operand may no longer show.
    """
    exact = context.with_precision(Precision.EXACT)
    args = [
        _transform(value, exact, decide=False) if not place or name == "RATE" else value
        for place, value in enumerate(values)
    ]

    def decide(value: sp.Basic) -> sp.Basic:
        return _transform(value, exact, decide=True)

    match name:
        case "SOLVE":
            vector = isinstance(values[0], Vector) if values else False
            solved = solve_head(args, divisors, context, decide, vector)
        case "SOLUTIONS":
            solved = solutions_head(args, divisors, context, decide)
        case "NSOLVE" | "NSOLUTIONS":
            solved = nsolve_head(args, context, name == "NSOLUTIONS")
        case "RATE":
            return _rate_head(args, context)
        case _:
            return Commanded(_decided_form(_factor_head(name, args, context), exact))
    if solved is None:
        return Commanded(_command_head(name, args))
    # Solutions are written as Simplify writes a complex number, as in Derive 6.
    return Commanded(
        forced(solved, lambda value: _in_rectangular_form(value, exact, True))
    )


def _decided_form(form: sp.Basic, context: Context) -> sp.Basic:
    """An expanded or factored relation decided where its sides decide it, as a relation
    in an argument is: `EXPAND((x + 1)^2 = x^2 + 2*x + 1)` is `true`. One left undecided
    keeps its form."""
    if not isinstance(form, Relational):
        return form
    decided = _stated(form.func, form.lhs, form.rhs, context, True)
    return decided if isinstance(decided, BooleanAtom) else form


def _factor_head(name: str, args: list, context: Context) -> sp.Basic:
    """Run a `FACTOR` or `EXPAND` head, parsing its target, amount and variables.

    After the target come an optional amount word and optional variables, in that order.
    A word that names no valid amount is read as a variable, so `EXPAND(u, Complex)`
    stays an expression rather than an error, Complex being an amount only Factor
    offers. A matrix amount on anything but a matrix leaves the call as written:
    `FACTOR(x^2 - 1, Turing)`.
    """
    target, *rest = args
    strings = {
        found
        for argument in args
        if isinstance(argument, sp.Basic)
        for found in sp.preorder_traversal(argument)
        if isinstance(found, StringLiteral)
    }
    if strings:
        # A string in arithmetic is a variable, as for `SOLVE`: a Groebner basis
        # program expands in the variables "x1", "x2", ... it builds as strings.
        symbols = {string: sp.Symbol(f'"{string.name}"') for string in strings}
        made = _factor_head(
            name, [argument.xreplace(symbols) for argument in args], context
        )
        return made.xreplace({symbol: string for string, symbol in symbols.items()})
    expanding = name == "EXPAND"
    amounts = EXPAND_AMOUNTS if expanding else tuple(Amount)
    amount = None
    variables = []
    for argument in rest:
        named = amount_named(str(argument)) if isinstance(argument, sp.Symbol) else None
        if named is not None and named in amounts and not variables and amount is None:
            amount = named
        elif isinstance(argument, sp.Symbol):
            variables.append(argument.name)
    if expanding:
        return expanded_expression(
            target, amount or DEFAULT_AMOUNT, variables, order=context.order
        )
    if amount in MATRIX_AMOUNTS:
        product = matrix_product(target, amount, samples=Converter(context).samples)
        return _command_head(name, args) if product is None else product
    # A vector's content is pulled out by `FACTOR(v)` and `FACTOR(v, Trivial)`; any
    # other amount factors each element.
    content = amount in (None, Amount.TRIVIAL)
    return factored_expression(
        target, amount or DEFAULT_AMOUNT, variables, content=content
    )


#: The variable the rate is solved for. It can't collide with anything, since the
#: search only runs when every argument is a number.
_RATE = "i"


def _rate_head(args: list, context: Context) -> sp.Basic:
    """`RATE(n, p, v, f, t)` or `RATE(n, p, v, f, t, a, b)`: the contract's rate.

    The only financial function without a closed form, so it is done here rather than
    in conversion, on the annuity equation behind `PVAL` and the others; symbolic
    arguments can't be searched. With bounds, the rate is searched for between `a` and
    `b`, as a bounded `SOLVE`; if the interval holds no rate, the call stays as is, as
    in Derive: `RATE(36, -300, 9000, 0, 0, 0.5, 1)`.

    Without bounds, the rate is the equation's only real solution where it can be
    solved exactly and has one, wherever it lies: `RATE(1, 1, -3)` is `-2/3`, as in
    Derive 6.10. Otherwise it is the one rate between 0 and 1, the range Derive 6.1's
    help says needs no bounds: one of several exact solutions, or one found by a
    search between 0 and 1 where the equation can't be solved exactly. `RATE(2, 1,
    -3)`, with two rates, both negative, stays, as in Derive 6.10.

    A vector or set of numbers of periods gives the rate for each of them, as the other
    financial functions do (see `to_sympy._over_first`).
    """
    if len(args) in (5, 7) and isinstance(args[0], (Vector, SetOf)):
        first, *rest = args
        results = [_rate_head([each, *rest], context) for each in first.args]
        return (Vector if isinstance(first, Vector) else SetOf)(*results)
    if len(args) not in (5, 7) or not all(argument.is_number for argument in args):
        return _command_head("RATE", args)
    periods, payment, present, future, when, *bounds = args
    rate = sp.Symbol(_RATE)
    equation = sp.Eq(annuity(rate, periods, payment, present, future, when), 0)
    if not bounds:
        found = _only_rate(equation, rate, context)
        if found is not None:
            return found
        bounds = [sp.Integer(0), sp.Integer(1)]
    answers = solutions(equation, context, (_RATE,), tuple(bounds))
    if len(answers) != 1 or not _is_rate(answers[0], rate):
        return _command_head("RATE", args)
    return answers[0].rhs


def _only_rate(equation: sp.Basic, rate: sp.Symbol, context: Context) -> sp.Basic | None:
    """The rate solving `equation` exactly: its only real solution, or else its only
    one between 0 and 1. None if there is no such solution or the equation can't be
    solved exactly for all of its real solutions."""
    exact = context.with_precision(Precision.EXACT)
    answers = solutions(equation, exact, (_RATE,), real=True)
    if not answers or not all(_is_rate(answer, rate) for answer in answers):
        return None
    values = [answer.rhs for answer in answers]
    if not all(value.is_real for value in values):
        return None
    if len(values) > 1:
        values = [value for value in values if _proved_nonnegative(value)]
        values = [value for value in values if _proved_nonnegative(1 - value)]
    return values[0] if len(values) == 1 else None


def _proved_nonnegative(value: sp.Expr) -> bool:
    """Whether the real number `value` is shown to be zero or positive exactly."""
    return value.is_zero is True or proved_sign(value) == 1


def _is_rate(answer: sp.Basic, rate: sp.Symbol) -> bool:
    """Whether `answer` is a solution `rate = r` with `r` a number."""
    return (
        isinstance(answer, Relational)
        and answer.rel_op == "=="
        and answer.lhs == rate
        and bool(answer.rhs.is_number)
    )


def _command_head(name: str, args: list) -> sp.Basic:
    """The unevaluated call, for when a command has no answer."""
    return sp.Function(name)(*args)


# -- evaluating what is only a number ----------------------------------------


def _numeric(expression: sp.Basic) -> sp.Basic:
    """Evaluate constants sympy leaves unevaluated.

    A factorial or gamma of a fraction is reduced (see `_reduction`) and written as a
    gamma, which sympy evaluates where the fraction is a half: `(3/2)!` is
    `3*SQRT(pi)/4`. Reduced here, before the rewrites, the gamma is one `combsimp`
    handles at no cost. The sign or absolute value of an `INTERVAL` is evaluated too.
    Neither is gated on length, since evaluating a constant always counts as
    simplifying.
    """
    expression = _bounds_settled(expression)
    try:
        return expression.replace(_is_fractional_gamma, _as_gamma, simultaneous=False)
    except Exception:
        return expression


def _is_fractional_gamma(expression: sp.Basic) -> bool:
    if not isinstance(expression, (sp.factorial, sp.gamma)):
        return False
    argument = expression.args[0]
    return bool(argument.is_Rational) and not argument.is_integer


def _as_gamma(expression: sp.Basic) -> sp.Basic:
    argument = expression.args[0]
    operand = argument if isinstance(expression, sp.factorial) else argument - 1
    reduced = _reduction(operand)
    if reduced is None:
        return sp.gamma(operand + 1)
    fraction, coefficient = reduced
    return coefficient * sp.gamma(fraction + 1)


#: Most factors `_reduction` multiplies out. Sympy's `rf` multiplies them one at a time,
#: so its time grows with the square of the count: 10000 factors take a fraction of a
#: second and give a coefficient of some 40000 digits, 100000 take tens of seconds.
#: Derive 6.10 also stops somewhere: it reduces `(10^5/3)!` and leaves `(10^6/3)!`.
_FACTORIAL_SHIFT = 10_000


def _reduction(operand: sp.Rational) -> tuple[sp.Rational, sp.Rational] | None:
    """`(fraction, coefficient)` such that `operand! = coefficient*fraction!` with
    `fraction` in (0, 1), or None if that takes more than `_FACTORIAL_SHIFT` factors.

    By `x! = x*(x - 1)!`, `(11/4)!` is `77/16*(3/4)!` and `(-1/4)!` is `4/3*(3/4)!`, as
    in Derive, so a factorial of a fraction has one form however it was written, and
    `(11/4)! + (3/4)!` collects to `93/16*(3/4)!`. Sympy's own reduction, `expand_func`,
    takes a gamma's argument into (0, 1), which is a factorial's into (-1, 0), and leaves
    one in (-1, 0) where it is. It also multiplies the factors out as a polynomial in a
    dummy variable before substituting the number, which takes seconds for a few
    thousand factors.
    """
    if _shifts_far(operand):
        return None
    fraction = operand - sp.floor(operand)
    return fraction, sp.rf(fraction + 1, operand - fraction)


def _shifts_far(operand: sp.Rational) -> bool:
    """Whether `operand!` is more than `_FACTORIAL_SHIFT` factors from (0, 1)."""
    return abs(sp.floor(operand)) > _FACTORIAL_SHIFT


def _has_far_factorial(expression: sp.Basic) -> bool:
    """Whether a factorial or gamma of a fraction in `expression` `_shifts_far`."""
    for found in expression.atoms(sp.factorial, sp.gamma):
        argument = found.args[0]
        operand = argument - 1 if isinstance(found, sp.gamma) else argument
        if operand.is_Rational and not operand.is_integer and _shifts_far(operand):
            return True
    return False


def _as_binomial(whole: sp.Basic, part: sp.Basic) -> sp.Basic:
    """`COMB(z, w)` as `z!/(w!*(z - w)!)`, except where `z - w` is a negative integer
    and `w` may be 0: the ratio is 0 there, but `COMB(w - 1, w)` is 1 at `w = 0`."""
    below = whole - part
    if below.is_integer and below.is_negative and part.is_zero is not False:
        return sp.binomial(whole, part)
    return sp.factorial(whole) / (sp.factorial(part) * sp.factorial(whole - part))


def _as_falling(whole: sp.Basic, part: sp.Basic) -> sp.Basic:
    return sp.factorial(whole) / sp.factorial(whole - part)


#: Heads section 6.9 defines as factorial ratios: `COMB(z, w)` is `z!/(w!*(z - w)!)`
#: and `PERM(z, w)` is `z!/(z - w)!`.
_AS_FACTORIALS: dict[type, Callable[..., sp.Basic]] = {
    sp.binomial: _as_binomial,
    sp.ff: _as_falling,
}


# SymPy issue, still in 1.15.0rc3: the hypergeometric search doesn't return on
# `Sum(factorial(n)/(factorial(k)*factorial(n - k)), (k, 0, n))`, which it sums at once
# written as `binomial(n, k)`. The same cause as at `_searchable`.
def _ratios(expression: sp.Basic) -> sp.Basic:
    """Expand `_AS_FACTORIALS`, except under a calculus head.

    A `COMB` in an unevaluated sum is left alone: written out, it would give a new
    summand that the next Simplify would hand to sympy, and that search over a ratio of
    factorials of the index never returns. For example, `SUM(COMB(n, k), k, 0, n)` is
    `2^n` above zero and the unevaluated sum elsewhere. Compare `_searchable`.
    """
    written = _AS_FACTORIALS.get(type(expression))
    if written is not None:
        return written(*expression.args)
    if isinstance(expression, CALCULUS_HEADS) or not expression.args:
        return expression
    arguments = [_ratios(argument) for argument in expression.args]
    if all(written is argument for written, argument in zip(arguments, expression.args)):
        # Return the original rather than a rebuild: rebuilding normalizes (a matrix
        # inverse becomes a matrix power), so unaffected subtrees are not rebuilt.
        return expression
    return expression.func(*arguments)


def _factorials(expression: sp.Basic) -> sp.Basic:
    """Write the heads section 6.9 defines by factorials as factorials.

    `GAMMA(z)` becomes `(z - 1)!`, of a number in (0, 1) where `z` is a fraction (see
    `_as_factorial`), and the `_AS_FACTORIALS` heads become ratios.
    Factorials are Derive's preferred spelling, so this isn't gated on length even
    though all three get longer.

    This runs after the rewrites because `combsimp` produces most gammas and turns
    ratios of three factorials back into binomials. The ratios are also written out
    before `combsimp`, in `_by_definition`, so it can shorten them: `COMB(x, 2)` becomes
    `x*(x - 1)/2` rather than a ratio only the next Simplify would reduce.
    """
    try:
        if expression.has(*_AS_FACTORIALS):
            expression = _ratios(expression)
        return expression.replace(sp.gamma, _as_factorial, simultaneous=False)
    except Exception:
        return expression


def _as_factorial(argument: sp.Basic) -> sp.Basic:
    """`GAMMA(argument)` as a factorial, of a number in (0, 1) where it is a fraction
    (see `_reduction`). `combsimp` leaves a gamma of a number in (0, 1), which would
    otherwise be a factorial of one in (-1, 0)."""
    operand = argument - 1
    reduced = None
    if operand.is_Rational and not operand.is_integer:
        reduced = _reduction(operand)
    if reduced is None:
        return sp.factorial(operand)
    fraction, coefficient = reduced
    return coefficient * sp.factorial(fraction)


# -- the kernel rules --------------------------------------------------------
#
# Each rewrite below is one kernel rule. The three tables at the end of the module
# decide which are tried, in which mode, and whether they must pay.


def _distributed(expression: sp.Basic) -> sp.Basic:
    """Distribute every matrix product over the sums inside it.

    `a . (b + c)` becomes `a . b + a . c`, and `(b + c) . a` becomes `b . a + c . a`.
    Section 8.8 states these as rules, so they are forced even though they add an
    operation (like `_complementary_arcs`).

    This is deliberately the only rewrite applied to expressions containing a matrix.
    The others are written for scalars and mangle matrices (`radsimp` returns a plain
    product of two matrices sympy can't work with), and sympy's construction already
    applies the other rules of section 8.8.

    A sum that gains a sum as a term is rebuilt with sympy's evaluation, which
    flattens it and collects like terms, so `p . (q + r) - p . q` is `p . r`. That
    doesn't evaluate the products inside, so `a . a^-1` stays.
    """
    distributed = expression.replace(
        _is_matrix_product, lambda product: product.expand(), simultaneous=False
    )
    return distributed.replace(
        lambda e: isinstance(e, sp.MatAdd)
        and any(isinstance(term, sp.MatAdd) for term in e.args),
        lambda total: sp.MatAdd(*total.args, evaluate=True),
    )


def _is_matrix_product(expression: sp.Basic) -> bool:
    return isinstance(expression, sp.MatMul) and any(
        isinstance(factor, sp.MatAdd) for factor in expression.args
    )


#: The hyperbolic functions, defined by exponentials in 6.5 (their inverses by
#: logarithms in 6.6).
_HYPERBOLIC = (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)

def _as_arc_cosh(argument: sp.Basic) -> sp.Basic:
    """`ACOSH(z)` as `2*LN(SQRT(z + 1) + SQRT(z - 1)) - LN(2)`, per section 6.6.

    Sympy's rewrite gives `LN(SQRT(z - 1)*SQRT(z + 1) + z)`, the same value in a form
    nothing downstream collects. They agree on the whole plane:
    `(SQRT(z + 1) + SQRT(z - 1))^2` is `2*(z + SQRT(z - 1)*SQRT(z + 1))`, and both roots
    have arguments in `(-pi/2, pi/2]`, so doubling the logarithm crosses no cut.

    Numbers are left to sympy, which gets a shorter answer: `ACOSH(2)` is
    `LN(SQRT(3) + 2)` rather than `LN((SQRT(3) + 1)^2/2)`.

    Derive 6.10 gives `-pi*#i/3` for `ACOSH(1/2)`, `-LN(SQRT(3) + 2) - pi*#i` for
    `ACOSH(-2)` and `LN(-x - 1)/2 - LN(x - 1)/2` for `ATANH(x)`. Rederive gives `#i*pi/3`,
    `LN(SQRT(3) + 2) + #i*pi` and `LN(x + 1)/2 - LN(1 - x)/2`, the standard principal
    branch, with `ATANH` as sympy rewrites it in logarithms. Derive's program contradicts
    its own help (InverseHyperbolicFunctions: "ACOSH(z) simplifies to 2·LN(√(z - 1) + √(z
    + 1)) - LN(2)"), which at `z = 1/2` gives `#i*pi/3`; Rederive follows the help. This
    departure is the maintainer's decision, made after reviewing Derive's answer; don't
    change it to follow Derive without asking.
    """
    if argument.is_number:
        return sp.acosh(argument)
    return 2 * sp.log(sp.sqrt(argument + 1) + sp.sqrt(argument - 1)) - sp.log(2)


def _as_arc_coth(argument: sp.Basic) -> sp.Basic:
    """`ACOTH(z)` as `LN((z + 1)/(z - 1))/2`, per section 6.6.

    Sympy's rewrite gives `LN(1 + 1/z)/2 - LN(1 - 1/z)/2`, which nothing downstream
    collects into one logarithm. The two agree wherever either is defined.
    """
    return sp.log((argument + 1) / (argument - 1)) / 2


#: Heads rewritten here rather than by sympy's `rewrite`, which gives the right value
#: in a form the manual doesn't use.
_WRITTEN_AS: dict[type, Callable[..., sp.Basic]] = {
    sp.acosh: _as_arc_cosh,
    sp.acoth: _as_arc_coth,
}

#: For each function Derive never leaves in an answer, the function it is rewritten
#: in. `SEC`, `CSC`, `ASEC` and `ACSC` are reciprocals and their arcs (6.4), the
#: hyperbolics and their inverses are exponentials and logarithms (6.5, 6.6), and
#: `ERFC` is the complement of `ERF` (6.11). `STEP`, `MIN` and `MAX` use the closed
#: forms of 6.7: a step is a half plus half a sign, and min and max are the midpoint
#: minus or plus half the distance. `COT` is worked with as the reciprocal of `TAN`,
#: and spelled back at the end (`_cotangents`).
_DEFINED_OVER: dict[type, type] = {
    sp.cot: sp.tan,
    sp.sec: sp.cos,
    sp.csc: sp.sin,
    sp.asec: sp.acos,
    sp.acsc: sp.asin,
    sp.erfc: sp.erf,
    sp.Heaviside: sp.sign,
    sp.Min: sp.Abs,
    sp.Max: sp.Abs,
    **{head: sp.exp for head in _HYPERBOLIC},
    **{head: sp.log for head in INVERSE_HYPERBOLIC},
}


def _by_definition(expression: sp.Basic) -> sp.Basic:
    """Expand functions that are just alternative spellings by their definitions.

    These are not optional rewrites, so none is gated or offered as a setting: Derive
    never writes an answer with `SECH`, `ERFC` or `MAX`. Several make the expression
    longer (`MIN(x, y)` goes from two operations to seven), which the gate would reject.

    Sympy's rewrite is used where its form matches the manual's (`TANH(z)` is
    `(#e^(2*z) - 1)/(#e^(2*z) + 1)` in both), and `_WRITTEN_AS` otherwise. The factorial
    ratios are also written out here, before `combsimp`, so it can shorten them.

    Sympy heads Derive has no name for are first rewritten by `in_vocabulary`, so their
    replacements get expanded with the rest.
    """
    expression = forced(expression, in_vocabulary)
    for head, written in _WRITTEN_AS.items():
        if not expression.has(head):
            continue
        expression = forced(expression, lambda e, h=head, w=written: e.replace(h, w))
    if expression.has(*_AS_FACTORIALS):
        expression = forced(expression, _ratios)
    for head, over in _DEFINED_OVER.items():
        if not expression.has(head):
            continue
        expression = forced(expression, lambda e, h=head, o=over: _defined(e, h, o))
    return expression


def _defined(expression: sp.Basic, head: type, over: type) -> sp.Basic:
    """Rewrite every `head` in `expression` in terms of `over`, and nothing else.

    `rewrite` on the whole expression would also convert other functions: a `SIN` next
    to a `SINH` would become exponentials too. Nor are the arguments rewritten, which
    are written already: `COSH(1/COS(x))` keeps its cosine.
    """

    def defined(*args: sp.Basic) -> sp.Basic:
        standing = [sp.Dummy(**_known(arg)) for arg in args]
        written = head(*standing).rewrite(over)
        return written.xreplace(dict(zip(standing, args)))

    return expression.replace(head, defined)


def _over_roots(expression: sp.Basic) -> sp.Basic:
    """A quotient with roots of its variables cancelled (see `cancelled_over_roots`),
    which the normal form, taking `SQRT(y)` and `y` for unrelated, does not see. A sum
    stays a sum: `1/SQRT(x) + 1/x` is not put over `x`."""
    if not isinstance(expression, sp.Expr) or expression.is_Add or not any(
        power.base.is_Symbol and power.exp.is_Rational and not power.exp.is_Integer
        for power in expression.atoms(sp.Pow)
    ):
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE or not sp.fraction(
        sp.together(expression)
    )[1].free_symbols:
        return expression
    cancelled = cancelled_over_roots(expression)
    return expression if cancelled is None else cancelled


#: The largest expression, in operations, `_over_roots` cancels.
_OVER_ROOTS_SIZE = 200


def _over_conjugates(expression: sp.Basic) -> sp.Basic:
    """Each quotient whose denominator is `p + q*SQRT(u)` for one radicand `u`, `p` and
    `q` free of its roots, multiplied above and below by the conjugate `p - q*SQRT(u)`
    and cancelled, where that is shorter.

    The denominator is then `p^2 - q^2*u`, without the root, and may cancel against the
    numerator: `(x + 1)/(SQRT(x + 2) + 1)` is `SQRT(x + 2) - 1`, as is a quotient of
    sums of `SQRT(-x^2 + 2*a*x + 3*a^2)` that is a solution of a trigonometric system.
    The roots of `u` are written as powers of one root `r`, reduced by `r^2 = u`, which
    holds for every `u`. The cancelled quotient `N'/D'` then equals `N/D` as a rational
    function of the variables and `r` modulo `r^2 - u`, so `N*D'` is `D*N'` at every
    point, and the two have one value wherever both denominators are nonzero. Where the
    conjugate vanishes but `D` doesn't, `D'` may vanish too: `1/(SQRT(x) + 1)` is
    `(1 - SQRT(x))/(1 - x)`, undefined at `x = 1`. So `D'` must divide `g^2`, `g` the
    greatest common divisor of `p` and `q`, which vanishes only where `D` does; the
    result then only adds points where `D` vanished, as `x/x` is 1. Where the
    rationalized denominator doesn't cancel, the result is longer and is not kept. A
    sum stays a sum, as in `_over_roots`.
    """
    if not isinstance(expression, sp.Expr) or not _radicals(expression):
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE:
        return expression

    def rationalized(quotient: sp.Mul) -> sp.Basic:
        found = _over_conjugate(quotient)
        return quotient if found is None or not pays(found, quotient) else found

    return expression.replace(
        lambda e: e.is_Mul and any(_square_roots(f) for f in _denominators(e)),
        rationalized,
    )


def _denominators(product: sp.Mul) -> list[sp.Basic]:
    """The bases of the factors of `product` to a negative integer power."""
    return [
        factor.base
        for factor in product.args
        if factor.is_Pow and factor.exp.is_Integer and factor.exp.is_negative
    ]


def _square_roots(expression: sp.Basic) -> set[sp.Basic]:
    """The radicands of the square roots in `expression` that aren't numbers."""
    return {
        power.base
        for power in _radicals(expression)
        if power.exp.q == 2 and not power.base.is_number
    }


def _over_conjugate(quotient: sp.Mul) -> sp.Basic | None:
    """`quotient` multiplied by the conjugate of its denominator and cancelled (see
    `_over_conjugates`), or None if the denominator isn't linear in one root."""
    numerator, denominator = sp.fraction(sp.together(quotient))
    radicands = _square_roots(denominator)
    if len(radicands) != 1:
        return None
    (radicand,) = radicands
    root = sp.Dummy("root")

    def written(part: sp.Basic) -> sp.Poly | None:
        part = part.replace(
            lambda e: e.is_Pow
            and e.base == radicand
            and e.exp.is_Rational
            and e.exp.q == 2,
            lambda e: root ** int(2 * e.exp),
        )
        if any(
            power.base == radicand and not power.exp.is_Integer
            for power in part.atoms(sp.Pow)
        ):
            return None
        return sp.Poly(part, root).rem(sp.Poly(root**2 - radicand, root))

    above, below = written(numerator), written(denominator)
    if above is None or below is None or below.degree() != 1:
        return None
    p, q = below.coeff_monomial(1), below.coeff_monomial(root)
    conjugate = sp.Poly(p - q * root, root)
    rationalized = sp.expand(p**2 - q**2 * radicand)
    if rationalized == 0:
        return None
    raised = (above * conjugate).rem(sp.Poly(root**2 - radicand, root)).as_expr()
    cancelled = sp.cancel(raised / rationalized, extension=True)
    remaining = sp.fraction(cancelled)[1]
    if remaining.has(root):
        return None
    common = sp.gcd(p, q, extension=True)
    if sp.fraction(sp.cancel(common**2 / remaining, extension=True))[1].free_symbols:
        return None
    return cancelled.xreplace({root: sp.sqrt(radicand)})


def _radicals(expression: sp.Basic) -> set[sp.Basic]:
    """The roots in `expression`: powers to a fraction that isn't an integer."""
    return {
        power
        for power in expression.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer
    }


def _conjugate_products(expression: sp.Basic) -> sp.Basic:
    """Two sums in a product multiplied out where that leaves fewer roots and is shorter.

    `(SQRT(x + 1) - SQRT(x))*(SQRT(x + 1) + SQRT(x))` is `1` and `(SQRT(a) + 1)*(SQRT(a)
    - 1)` is `a - 1`: factors conjugate over a root multiply to a difference of squares,
    which the normal form, keeping a product of sums as it is, doesn't form. Multiplying
    out is ring arithmetic and `SQRT(u)^2` is `u` for every `u`, so this holds wherever
    the factors are defined. Factors are paired in equal integer powers, so a
    denominator `1/((SQRT(a) + 1)*(SQRT(a) - 1))` pairs too. A product of sums without
    roots, such as `(x - 1)*(x + 1)`, stays factored.
    """

    def paired(product: sp.Mul) -> sp.Basic:
        factors = [factor.as_base_exp() for factor in product.args]
        for i, (first, power) in enumerate(factors):
            if not first.is_Add or not power.is_Integer or not _radicals(first):
                continue
            for j in range(i + 1, len(factors)):
                second, other = factors[j]
                if not second.is_Add or other != power or not _radicals(second):
                    continue
                written = sp.Mul(first, second)
                multiplied = sp.expand(written)
                roots = _radicals(first) | _radicals(second)
                if len(_radicals(multiplied)) >= len(roots) or sp.count_ops(
                    multiplied
                ) >= sp.count_ops(written):
                    continue
                rest = [b**e for k, (b, e) in enumerate(factors) if k not in (i, j)]
                return paired_or_not(sp.Mul(multiplied**power, *rest))
        return product

    def paired_or_not(node: sp.Basic) -> sp.Basic:
        return paired(node) if node.is_Mul else node

    if not isinstance(expression, sp.Expr) or not _radicals(expression):
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE:
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Mul), paired)


def _root_products(expression: sp.Basic) -> sp.Basic:
    """A product of one sum and roots multiplied out where that leaves fewer roots and is
    shorter.

    `x^(1/3)*(1 - x^(2/3))` is `x^(1/3) - x`: the root outside joins a root of the same
    base inside into a power the normal form, keeping a product as it is, doesn't form.
    Substituting `t = (r^2*y^2/x)^(1/3)` into `t*(r^2 - t^2)/r^2` gives such a product,
    whose terms are `t` and `-y^2/x`. Multiplying out is ring arithmetic, and `u^a*u^b`
    is `u^(a + b)` for principal powers of one base, so this holds wherever the product
    is defined. A product with two sums is left to `_conjugate_products`, and one whose
    roots don't join stays factored: `SQRT(x)*(y + 1)`.
    """

    def multiplied(product: sp.Mul) -> sp.Basic:
        sums = [factor for factor in product.args if factor.is_Add]
        if len(sums) != 1 or not _radicals(sums[0]):
            return product
        (total,) = sums
        rest = [factor for factor in product.args if factor is not total]
        if not _radicals(sp.Mul(*rest)):
            return product
        written = sp.Add(*(sp.Mul(term, *rest) for term in total.args))
        if len(_radicals(written)) >= len(_radicals(product)) or sp.count_ops(
            written
        ) >= sp.count_ops(product):
            return product
        return written

    if not isinstance(expression, sp.Expr) or not _radicals(expression):
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE:
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Mul), multiplied)


def _over_surds(expression: sp.Basic) -> sp.Basic:
    """A quotient cancelled over the field its numeric roots span.

    `(x^3 + (SQRT(2) - 2)*x^2 - (2*SQRT(2) + 3)*x - 3*SQRT(2))/(x^2 - 2)` has the
    factor `x + SQRT(2)` above and below, which cancelling over the rationals can't
    see; over `Q(SQRT(2))` it is `(x^2 - 2*x - 3)/(x - SQRT(2))`. Only a cancelled
    factor is taken: a denominator written as a product, `(x + 2^(1/3))*(x^2 - 2^(1/3)*x
    + 2^(2/3))`, isn't multiplied out. A sum stays a sum, as in `_over_roots`.
    """
    if not isinstance(expression, sp.Expr) or expression.is_Add:
        return expression
    surds = {
        power
        for power in expression.atoms(sp.Pow)
        if power.base.is_Rational and power.exp.is_Rational and not power.exp.is_Integer
    }
    if not surds or len(surds) > _SURDS or sp.count_ops(expression) > _OVER_ROOTS_SIZE:
        return expression
    denominator = sp.fraction(sp.together(expression))[1]
    if not denominator.free_symbols:
        return expression
    cancelled = sp.cancel(expression, extension=True)
    return cancelled if _lowered(denominator, sp.fraction(cancelled)[1]) else expression


def _lowered(before: sp.Basic, after: sp.Basic) -> bool:
    """Whether denominator `after` has lower degree than `before`: whether cancelling
    removed a factor, rather than only multiplying the factors out."""
    symbols = sorted(before.free_symbols, key=str)
    return sp.Poly(after, *symbols).total_degree() < sp.Poly(before, *symbols).total_degree()


#: The most numeric roots `_over_surds` cancels over.
_SURDS = 2


def _over_exponentials(expression: sp.Basic) -> sp.Basic:
    """A quotient with exponentials of fractional multiples of one exponent cancelled.

    The normal form takes `#e^x` and `#e^(x/2)` for unrelated, so `(#e^x - 1)/(#e^(x/2)
    + 1)` stays. Writing every `#e^(c*u)` as `t^(c/g)`, with `t = #e^(g*u)` and `g` the
    greatest common measure of the `c`, makes the quotient rational in `t`, and
    cancelled it is `#e^(x/2) - 1`. Likewise for powers `b^(c*u)` of a positive number
    `b`, so `(4^x - 1)/(2^x + 1)` is `2^x - 1`. As `c/g` is an integer, `#e^(c*u)` is
    `t^(c/g)` whatever `u` is. A sum stays a sum, as in `_over_roots`.
    """
    if not isinstance(expression, sp.Expr) or expression.is_Add:
        return expression
    groups: dict[tuple[sp.Basic, sp.Basic], list[sp.Rational]] = {}
    for found in expression.atoms(sp.exp, sp.Pow):
        key = _exponential_key(found)
        if key is not None:
            groups.setdefault(key[:2], []).append(key[2])
    measures = {}
    for (base, exponent), coefficients in groups.items():
        measure = sp.Rational(
            gcd(*(c.p for c in coefficients)), lcm(*(c.q for c in coefficients))
        )
        if all(c == measure for c in coefficients):
            continue
        measures[base, exponent] = measure
    # Exponentials to cancel, which are rare, before the costlier tests.
    if not measures:
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE or not sp.fraction(
        sp.together(expression)
    )[1].free_symbols:
        return expression
    standing = {key: (sp.Dummy("t"), measure) for key, measure in measures.items()}

    def written(found: sp.Basic) -> sp.Basic:
        key = _exponential_key(found)
        if key is None or key[:2] not in standing:
            return found
        dummy, measure = standing[key[:2]]
        return dummy ** int(key[2] / measure)

    rational = expression.replace(
        lambda e: _exponential_key(e) is not None, written, simultaneous=False
    )
    if any(
        _exponential_key(found) is not None and _exponential_key(found)[:2] in standing
        for found in rational.atoms(sp.exp, sp.Pow)
    ):
        return expression
    cancelled = sp.cancel(rational)
    if not _lowered(sp.fraction(sp.together(rational))[1], sp.fraction(cancelled)[1]):
        return expression
    return cancelled.xreplace(
        {
            dummy: sp.Pow(base, measure * exponent)
            for (base, exponent), (dummy, measure) in standing.items()
        }
    )


def _exponential_key(found: sp.Basic) -> tuple[sp.Basic, sp.Basic, sp.Rational] | None:
    """`(b, u, c)` for an exponential `b^(c*u)` with `c` rational, `u` not a number and
    `b` `#e` or a positive number, or None. A perfect power `b` is taken over its root:
    `4^x` is `(2, x, 2)`."""
    if isinstance(found, sp.exp):
        base, exponent = sp.E, found.args[0]
    elif (
        isinstance(found, sp.Pow)
        and found.base.is_number
        and found.base.is_positive is True
        and not found.exp.is_number
    ):
        base, exponent = found.base, found.exp
    else:
        return None
    coefficient, rest = exponent.as_coeff_Mul()
    if not coefficient.is_Rational or rest.is_number:
        return None
    if base.is_Integer:
        perfect = sp.perfect_power(int(base))
        if perfect:
            base, coefficient = sp.Integer(perfect[0]), coefficient * perfect[1]
    return base, rest, coefficient


def _over_sines(expression: sp.Basic) -> sp.Basic:
    """Exponentials of imaginary multiples of real arguments written as cosines and
    sines, by Euler's formula `#e^(#i*t) = COS(t) + #i*SIN(t)`.

    The numerator and the denominator are each first written about the mean of their
    terms' imaginary exponents, so conjugate exponentials meet as `#e^(#i*t)` and
    `#e^(-#i*t)`: `(#e^(2*#i*x) + 1)/#e^(#i*x)` is `2*COS(x)`, and a quotient whose
    imaginary units cancel is real, as in `(#e^(#i*x) - #e^(-#i*x))/(2*#i)`, which is
    `SIN(x)`. Kept by `_realized`.
    """
    if not isinstance(expression, sp.Expr) or not expression.has(sp.I):
        return expression
    if not any(_imaginary_angle(found) is not None for found in expression.atoms(sp.exp)):
        return expression
    if sp.count_ops(expression) > _OVER_ROOTS_SIZE:
        return expression
    numerator, denominator = sp.fraction(sp.together(expression))
    numerator, above = _about_mean_angle(numerator)
    denominator, below = _about_mean_angle(denominator)
    return numerator / denominator * sp.exp(sp.I * (above - below))


def _imaginary_angle(found: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`(a, t)` for an exponential `#e^(a + #i*t)` with `a` and `t` real and `t` not
    zero, or None."""
    if not isinstance(found, sp.exp):
        return None
    real, imaginary = [], []
    for term in sp.Add.make_args(sp.expand(found.args[0])):
        if term.is_real:
            real.append(term)
            continue
        angle = term.as_coefficient(sp.I)
        if angle is None or angle.is_real is not True:
            return None
        imaginary.append(angle)
    if not imaginary:
        return None
    return sp.Add(*real), sp.Add(*imaginary)


def _about_mean_angle(total: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """`(s, m)` with `total = s*#e^(#i*m)`, `m` the mean imaginary exponent of the terms
    of `total` and `s` written over cosines and sines."""

    def angle(term: sp.Basic) -> sp.Basic:
        found = [_imaginary_angle(factor) for factor in sp.Mul.make_args(term)]
        return sp.Add(*(parts[1] for parts in found if parts is not None))

    def euler(found: sp.Basic) -> sp.Basic:
        real, imaginary = _imaginary_angle(found)
        return sp.exp(real) * (sp.cos(imaginary) + sp.I * sp.sin(imaginary))

    terms = sp.Add.make_args(sp.expand(total))
    mean = sp.Add(*(angle(term) for term in terms)) / len(terms)
    shifted = sp.expand(total * sp.exp(-sp.I * mean))
    written = shifted.replace(lambda e: _imaginary_angle(e) is not None, euler)
    return sp.expand(written), mean


def _unchanged(candidate: sp.Basic, expression: sp.Basic) -> bool:
    """Whether a rewrite left `expression` as it was, which no gate keeps differently
    (and the gates below would measure at length)."""
    try:
        return candidate is expression or candidate == expression
    except Exception:
        return False


def _realized(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is simpler, or free of the imaginary unit and at most
    twice as long: a real quantity written as one."""
    candidate = attempt(expression, rewrite)
    if candidate is None or candidate is expression:
        return expression
    if pays(candidate, expression):
        return candidate
    if not expression.has(sp.I) or candidate.has(sp.I):
        return expression
    try:
        short = sp.count_ops(candidate) <= 2 * sp.count_ops(expression)
    except Exception:
        return expression
    return candidate if short else expression


def _gated(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is simpler than what went in."""
    candidate = attempt(expression, rewrite)
    if candidate is None:
        return expression
    return candidate if pays(candidate, expression) else expression


def _unnested(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is simpler or has less deeply nested radicals.

    Denesting counts as simplification even if it adds terms: `SQRT(2 + SQRT(3))` is
    `SQRT(6)/2 + SQRT(2)/2` and `(2 + SQRT(5))^(1/3)` is `SQRT(5)/2 + 1/2`. But not if
    the result more than doubles in length.
    """
    candidate = attempt(expression, rewrite)
    if candidate is None or _unchanged(candidate, expression):
        return expression
    if pays(candidate, expression):
        return candidate
    try:
        flatter = _nesting(candidate) < _nesting(expression)
        short = sp.count_ops(candidate) <= 2 * sp.count_ops(expression)
    except Exception:
        return expression
    return candidate if flatter and short else expression


def _vanished(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is 0: a test applied only for that outcome."""
    if not isinstance(expression, sp.Add):
        return expression
    candidate = attempt(expression, rewrite)
    return candidate if candidate is not None and candidate == 0 else expression


def _cancelled(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is simpler or clears calls from the denominator.

    A quotient of calls that cancels to a polynomial in them counts as simpler even if
    it isn't shorter, just like `(x^3 - 1)/(x - 1)`: `SIN(3*x)/SIN(x)` becomes
    `2*COS(2*x) + 1`. As with `_unnested`, not if the result more than doubles.
    """
    candidate = attempt(expression, rewrite)
    if candidate is None or _unchanged(candidate, expression):
        return expression
    if pays(candidate, expression):
        return candidate
    try:
        cancelled = _called_denominator(expression) and not _called_denominator(
            candidate
        )
        short = sp.count_ops(candidate) <= 2 * sp.count_ops(expression)
    except Exception:
        return expression
    return candidate if cancelled and short else expression


def _fewer_terms(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result is simpler, or no longer and with fewer terms once
    multiplied out: a cancellation, which Section 6.3's Auto applies, as in
    `r*(COS(t)^2 - 1)` becoming `-r*SIN(t)^2`. Powers of sums beyond squares aren't
    multiplied out to count."""
    candidate = attempt(expression, rewrite)
    if candidate is None or _unchanged(candidate, expression):
        return expression
    if pays(candidate, expression):
        return candidate
    return _with_fewer_terms(candidate, expression)


def _cancelling(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite`, if the result has fewer terms once multiplied out and is no longer:
    `_fewer_terms` without its test of simplicity, which would also take a rewrite
    that only cancels a quotient sympy leaves standing, as in `(3*SIN(x) -
    4*SIN(x)^3)/SIN(x)`, and so pick a form in which nothing cancelled.

    Also taken if, no longer, it is shorter than `expression` with its numerator and
    denominator multiplied out, which is what `rewrite` gives where it reduces nothing:
    a product of expanded calls is judged by what the identity does to its terms, not
    by the multiplying out, so `(SQRT(2)*COS(t)/2 - SQRT(2)*SIN(t)/2)*(SQRT(2)*COS(t)/2
    + SQRT(2)*SIN(t)/2)` is `COS(t)^2 - 1/2`."""
    candidate = attempt(expression, rewrite)
    if candidate is None or _unchanged(candidate, expression):
        return expression
    kept = _with_fewer_terms(candidate, expression)
    if kept is candidate:
        return candidate
    try:
        numerator, denominator = sp.fraction(sp.together(expression))
        multiplied = sp.expand(numerator) / sp.expand(denominator)
        shorter = sp.count_ops(candidate) < sp.count_ops(multiplied)
        short = sp.count_ops(candidate) <= sp.count_ops(expression)
    except Exception:
        return expression
    return candidate if shorter and short else expression


def _with_fewer_terms(candidate: sp.Basic, expression: sp.Basic) -> sp.Basic:
    """`candidate` if it has fewer terms than `expression` once multiplied out and is
    no longer, otherwise `expression`."""
    try:
        if any(
            power.base.is_Add and power.exp.is_Integer and abs(power.exp) > 2
            for power in (*expression.atoms(sp.Pow), *candidate.atoms(sp.Pow))
        ):
            return expression
        fewer = len(sp.Add.make_args(sp.expand(candidate))) < len(
            sp.Add.make_args(sp.expand(expression))
        )
        short = sp.count_ops(candidate) <= sp.count_ops(expression)
    except Exception:
        return expression
    return candidate if fewer and short else expression


def _called_denominator(expression: sp.Basic) -> bool:
    """Whether a trigonometric call stands in a denominator of `expression`."""
    return any(
        power.exp.is_negative and power.base.has(TrigonometricFunction)
        for power in expression.atoms(sp.Pow)
    )


def _nesting(expression: sp.Basic) -> int:
    """How deep the radicals of `expression` are nested in one another."""
    if not isinstance(expression, sp.Basic) or not expression.args:
        return 0
    if isinstance(expression, sp.Pow) and not expression.exp.is_Integer:
        return 1 + _nesting(expression.base)
    return max(_nesting(argument) for argument in expression.args)


def _signs_of_reciprocals(expression: sp.Basic) -> sp.Basic:
    """Remove the division from every `SIGN` of a negative power.

    For real `u`, `SIGN(1/u)` is `SIGN(u)` and `SIGN(1/u^2)` is 1; `SIGN(1/ABS(u))` is 1
    for any `u` (at zero the reciprocal is undefined anyway). A limit growing like
    `x^2/a` comes back as `inf*SIGN(1/a)`, which becomes `inf*SIGN(a)`.
    """

    def unsigned(head: sp.sign) -> sp.Basic:
        power = head.args[0]
        base, exponent = power.args
        if base.is_nonnegative:
            return sp.S.One
        if not (base.is_extended_real and exponent.is_integer):
            return head
        return sp.S.One if exponent.is_even else sp.sign(base)

    return expression.replace(
        lambda e: isinstance(e, sp.sign)
        and isinstance(e.args[0], sp.Pow)
        and e.args[0].exp.is_extended_negative,
        unsigned,
    )


#: Odd functions increasing on the whole real line, so `SIGN(f(u))` is `SIGN(u)` for
#: real `u`.
_SIGN_KEEPING = (sp.atan, sp.asinh, sp.sinh, sp.tanh, sp.erf)

#: Even functions, so `f(ABS(u))` is `f(u)` for real `u`.
_EVEN = (sp.cos, sp.sec, sp.cosh, sp.sech)


def _symmetries(expression: sp.Basic) -> sp.Basic:
    """Simplify `SIGN` of odd functions and logarithms, even functions of `ABS`, and
    `ABS` of products whose signs cancel.

    For real `u`, `SIGN(ATAN(u))` and `SIGN(u^3)` are `SIGN(u)`, and `COS(ABS(u))` is
    `COS(u)`. This must run before the definitions turn hyperbolics into exponentials,
    hiding the symmetry. Arguments not known to be real are left alone, except that a
    rational function of real variables is real wherever it is defined, so
    `ABS(x/y)^2` is `x^2/y^2`.
    """

    def signed(head: sp.sign) -> sp.Basic:
        simpler = _same_sign(head.args[0])
        return head if simpler is None else sp.sign(simpler)

    def even(call: sp.Basic) -> sp.Basic:
        inner = call.args[0]
        if isinstance(inner, sp.Abs) and inner.args[0].is_extended_real:
            return call.func(inner.args[0])
        return call

    # Repeat until stable, since one unwrapping can expose another:
    # `SIGN(ATAN(x)^3)` -> `SIGN(ATAN(x))` -> `SIGN(x)`.
    for _ in range(8):
        rewritten = expression.replace(lambda e: isinstance(e, sp.sign), signed)
        rewritten = rewritten.replace(lambda e: isinstance(e, _EVEN), even)
        rewritten = _even_magnitudes(rewritten)
        if rewritten == expression:
            break
        expression = rewritten
    return _paired_signs(expression)


def _even_magnitudes(expression: sp.Basic) -> sp.Basic:
    """Even powers of `ABS(u)` as powers of `u`, for `u` real wherever it is defined:
    `ABS(x/y)^2` is `x^2/y^2`."""

    def is_even_power(e: sp.Basic) -> bool:
        return (
            isinstance(e, sp.Pow)
            and isinstance(e.base, sp.Abs)
            and e.exp.is_integer is True
            and e.exp.is_even is True
            and _real_where_defined(e.base.args[0])
        )

    return expression.replace(is_even_power, lambda e: e.base.args[0] ** e.exp)


def _same_sign(inner: sp.Basic) -> sp.Basic | None:
    """A simpler expression that has the sign of `inner` everywhere, or None.

    An odd increasing function has the sign of its argument, as does an odd positive
    power of its base. A logarithm is increasing and crosses zero at 1, so `LN(u)` has
    the sign of `u - 1` where `u` can't be negative: `SIGN(LN(1 + COS(x)))` is
    `SIGN(COS(x))`. A logarithm of a negative number is complex, so `SIGN(LN(x))`
    stays. Likewise an exponential crosses 1 at zero, so `#e^u - 1` has the sign of
    `u` and `1 - #e^u` that of `-u`.
    """
    if isinstance(inner, _SIGN_KEEPING) and inner.args[0].is_extended_real:
        return inner.args[0]
    if isinstance(inner, sp.log) and never_negative(inner.args[0]):
        return inner.args[0] - 1
    # Negative exponents are handled by `_signs_of_reciprocals`.
    if isinstance(inner, sp.Pow) and inner.exp.is_positive:
        base, exponent = inner.args
        if base.is_extended_real and exponent.is_integer and exponent.is_odd:
            return base
    if isinstance(inner, sp.Add) and len(inner.args) == 2:
        for constant, other, sign in (
            (sp.S.NegativeOne, inner - sp.S.NegativeOne, 1),
            (sp.S.One, sp.S.One - inner, -1),
        ):
            if constant not in inner.args:
                continue
            if isinstance(other, sp.exp) and other.args[0].is_extended_real:
                return sign * other.args[0]
    return None


def _sign_kernel(factor: sp.Basic) -> tuple[sp.Basic, int]:
    """The simplest expression known to have the sign of `factor` or the opposite one,
    and 1 or -1 to say which.

    `ATAN(x)`, `SINH(2*x^3)` and `1/x` all reduce to `x`, and `1 - #e^x` to `x` with
    the opposite sign, so factors with the same kernel differ in sign by a constant.
    """
    sign = 1
    for _ in range(8):
        coefficient, factor = factor.as_coeff_Mul()
        if coefficient.is_negative:
            sign = -sign
        if isinstance(factor, sp.Add) and factor.could_extract_minus_sign():
            factor, sign = -factor, -sign
        if isinstance(factor, sp.Pow) and factor.exp.is_Integer and factor.exp.is_odd:
            simpler = factor.base
        else:
            simpler = _same_sign(factor)
        if simpler is None:
            break
        factor = simpler
    return factor, sign


def _paired_signs(expression: sp.Basic) -> sp.Basic:
    """Take out of each `ABS` the factors whose signs cancel or can't be negative.

    `ABS(x*ATAN(x))` is `x*ATAN(x)`, since both factors have the sign of `x`, and
    likewise `ABS(x)*ABS(SINH(x))` and `ABS(ATAN(x)/x)`. Factors are paired by their
    sign kernel; the odd one out of a group stays inside, as does anything unpaired:
    `ABS(x*y*ATAN(x))` is `x*ATAN(x)*ABS(y)`. A factor that can't be negative where it
    is defined comes out too, whatever the other factors are: `ABS(x*(COS(x) + 1))` is
    `(COS(x) + 1)*ABS(x)`, and `ABS(z/ABS(w))` is `ABS(z)/ABS(w)` for complex `z`.
    """

    def paired(product: sp.Basic) -> sp.Basic:
        inside: list[sp.Basic] = []
        outside: list[sp.Basic] = []
        for factor in sp.Mul.make_args(product):
            base, exponent = factor.as_base_exp()
            if isinstance(base, sp.Abs) and exponent in (1, -1):
                inside.extend(
                    part**exponent for part in sp.Mul.make_args(base.args[0])
                )
            else:
                outside.append(factor)
        if any(part.has(sp.AccumBounds) for part in inside):
            return product
        # A factor that can't be negative wherever it is defined comes out whatever the
        # others are: `ABS(z/ABS(w)^3)` is `ABS(z)/ABS(w)^3`.
        freed, inside = sp.sift(inside, _never_negative_where_defined, binary=True)
        # A reciprocal isn't known real, being undefined at zero, but its base is.
        if not all(
            part.as_base_exp()[0].is_extended_real
            and (part.is_extended_real or part.as_base_exp()[1].is_Integer)
            for part in inside
        ):
            if not freed:
                return product
            return sp.Mul(*outside, *freed, sp.Abs(sp.Mul(*inside)))
        groups: dict[sp.Basic, list[tuple[sp.Basic, int]]] = {}
        for part in inside:
            kernel, sign = _sign_kernel(part)
            groups.setdefault(kernel, []).append((part, sign))
        staying: list[sp.Basic] = []
        for members in groups.values():
            if len(members) % 2:
                # The odd one out; the simplest, so the bars enclose the least.
                odd = min(members, key=lambda member: sp.count_ops(member[0]))
                members.remove(odd)
                staying.append(odd[0])
            freed.extend(sign * part for part, sign in members)
        if not freed:
            return product
        return sp.Mul(*outside, *freed, sp.Abs(sp.Mul(*staying)))

    if not expression.has(sp.Abs):
        return expression
    return expression.replace(
        lambda e: isinstance(e, (sp.Abs, sp.Mul)) and e.has(sp.Abs), paired
    )


def _never_negative_where_defined(factor: sp.Basic) -> bool:
    """Whether `factor` is never negative where it is defined: an integer power of
    something that can't be negative, or an even one of something real, as `1/ABS(x)`
    and `1/x^2` are for real `x`."""
    if never_negative(factor):
        return True
    base, exponent = factor.as_base_exp()
    if not exponent.is_Integer:
        return False
    return never_negative(base) or (exponent.is_even and base.is_extended_real is True)


def _conjugate_pairs(expression: sp.Basic) -> sp.Basic:
    """Replace each product of a quantity and its conjugate with its squared modulus.

    `CONJ(z)*z` is `ABS(z)^2`, and likewise for each pair in integer powers of the same
    sign: `z^2*CONJ(z)` is `z*ABS(z)^2`, and `1/(z*CONJ(z))` is `1/ABS(z)^2`.
    """

    def paired(product: sp.Mul) -> sp.Basic:
        powers: dict[sp.Basic, sp.Basic] = {}
        for factor in product.args:
            base, exponent = factor.as_base_exp()
            powers[base] = powers.get(base, 0) + exponent
        changed = False
        for base in list(powers):
            if not isinstance(base, sp.conjugate):
                continue
            plain = base.args[0]
            ours, theirs = powers.get(plain), powers[base]
            if ours is None or not (ours.is_integer and theirs.is_integer):
                continue
            if (ours > 0) != (theirs > 0):
                continue
            common = min(ours, theirs) if ours > 0 else max(ours, theirs)
            powers[plain] = ours - common
            powers[base] = theirs - common
            modulus = sp.Abs(plain)
            powers[modulus] = powers.get(modulus, 0) + 2 * common
            changed = True
        if not changed:
            return product
        return sp.Mul(*(base**exponent for base, exponent in powers.items()))

    if not expression.has(sp.conjugate):
        return expression
    return expression.replace(lambda e: isinstance(e, sp.Mul), paired)


def _one_spelling_of_radicands(expression: sp.Basic) -> sp.Basic:
    """Write the roots of one radicand spelled two ways with one spelling, the shorter,
    so that they cancel or combine.

    `SQRT((2*d - m + r)*(m + r))/SQRT(2*d*(m + r) - m^2 + r^2)` is 1 where defined: the
    radicands are one polynomial, factored and multiplied out. Only roots of compound
    radicands are compared, and only when two of them have the same variables.

    Radicands that are positive rational multiples of one polynomial are spelled as
    that polynomial, the multiple taken out of the root: `SQRT(3*x^2 - 3)` beside
    `SQRT(x^2 - 1)` is `SQRT(3)*SQRT(x^2 - 1)`. That holds for every value, as a
    positive number has no phase to add to the radicand's. The polynomial is the
    shortest of the radicands that are their own primitive part, or else that part.
    """
    roots = [
        power
        for power in expression.atoms(sp.Pow)
        if power.exp.is_Rational
        and not power.exp.is_Integer
        and power.base.has(sp.Add)
        and not power.base.is_number
    ]
    bases: dict[frozenset, set[sp.Basic]] = {}
    for power in roots:
        bases.setdefault(frozenset(power.base.free_symbols), set()).add(power.base)
    spellings: dict[sp.Basic, list[tuple[sp.Basic, sp.Basic]]] = {}
    for group in bases.values():
        if len(group) < 2:
            continue
        for base in group:
            content, primitive = _positive_content(sp.expand(base))
            spellings.setdefault(primitive, []).append((base, content))
    chosen: dict[sp.Basic, tuple[sp.Basic, sp.Basic]] = {}
    for primitive, same in spellings.items():
        if len(same) < 2:
            continue
        contents = {content for _, content in same}
        if len(contents) == 1:
            spelling, content = min(same, key=lambda pair: _spelling_key(pair[0]))
        else:
            plain = [base for base, content in same if content == 1]
            spelling = min(plain, key=_spelling_key) if plain else primitive
            content = sp.S.One
        chosen.update(
            {
                base: (spelling, multiple / content)
                for base, multiple in same
                if base != spelling
            }
        )
    if not chosen:
        return expression
    return expression.xreplace(
        {
            power: chosen[power.base][1] ** power.exp
            * sp.Pow(chosen[power.base][0], power.exp)
            for power in roots
            if power.base in chosen
        }
    )


def _positive_content(polynomial: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """`(c, p)` with `polynomial` equal to `c*p`, `c` a positive rational and `p`
    having integer coefficients with no common factor, or `(1, polynomial)`."""
    content, primitive = polynomial.as_content_primitive()
    if not content.is_Rational or not content.is_positive:
        return sp.S.One, polynomial
    return content, primitive


def _spelling_key(base: sp.Basic) -> tuple:
    return sp.count_ops(base), sp.default_sort_key(base)


def _joined_roots(expression: sp.Basic) -> sp.Basic:
    """Write two square roots in a product as one where their radicands cancel, if
    that holds for every real value of the variables.

    `SQRT(s)*SQRT(1 - 1/s)` is `SQRT(s - 1)` and `SQRT(s - 1)/SQRT((s - 1)/s)` is
    `SQRT(s)`. For real nonzero `x` and `y`, `SQRT(x)*SQRT(y)` is `SQRT(x*y)` unless
    both are negative (then it is `-SQRT(x*y)`), and `SQRT(x)/SQRT(y)` is `SQRT(x/y)`
    unless `x` is positive and `y` negative (then it is `-SQRT(x/y)`). At zero both
    sides vanish or are undefined. So the roots are joined only where that failing
    case is proved impossible: `SQRT(s)*SQRT(1 - 1/s)` qualifies since `1 - 1/s` is
    positive wherever `s` is negative, but `SQRT(a)/SQRT(a/b)` stays, being
    `-SQRT(b)` for positive `a` and negative `b`. A power `x^(k/2)` is `x^((k - 1)/2)`
    times `SQRT(x)` for any `x`, so the root is taken from it. The joined radicand is
    cancelled and must be shorter than the two it replaces; a point where it is
    defined but the roots were not is a removable singularity, as `x/x` is 1.
    """

    def root(factor: sp.Basic) -> bool:
        return (
            factor.is_Pow
            and factor.exp.is_Rational
            and factor.exp.q == 2
            and not factor.base.is_number
            and all(symbol.is_extended_real for symbol in factor.base.free_symbols)
        )

    def joined(product: sp.Mul) -> sp.Basic:
        factors = list(product.args)
        changed = True
        while changed:
            changed = False
            roots = [index for index, factor in enumerate(factors) if root(factor)]
            for i, j in combinations(roots, 2):
                found = _joined_pair(factors[i], factors[j])
                if found is not None:
                    factors[i], factors[j] = found, sp.S.One
                    changed = True
                    break
        return sp.Mul(*factors)

    return expression.replace(
        lambda e: e.is_Mul and sum(1 for factor in e.args if root(factor)) > 1,
        joined,
    )


def _joined_pair(first: sp.Pow, second: sp.Pow) -> sp.Basic | None:
    """`first*second`, two powers to halves, with their square roots joined into one,
    or None where that isn't shorter or isn't proved to hold (see `_joined_roots`)."""
    (x, a), (y, b) = first.args, second.args
    if a < 0 and b > 0:
        (x, a), (y, b) = (y, b), (x, a)
    half = sp.S.Half if a > 0 else -sp.S.Half
    if (a > 0) == (b > 0):
        # SQRT(x)*SQRT(y), or its reciprocal: wrong where both are negative.
        radicand = sp.cancel(x * y)
        held = _never_both_negative(x, y)
    else:
        # SQRT(x)/SQRT(y): wrong where x is positive and y negative.
        radicand = sp.cancel(x / y)
        held = _never_both_negative(-x, y)
    if sp.count_ops(radicand) >= max(sp.count_ops(x), sp.count_ops(y)):
        return None
    if not held:
        return None
    rest = x ** (a - half) * y ** (b - (half if (a > 0) == (b > 0) else -half))
    return rest * radicand**half


def _never_both_negative(p: sp.Basic, q: sp.Basic) -> bool:
    """Whether no real value of the variables makes `p` and `q` both negative.

    Either one never being negative settles it. Otherwise, for rational functions of
    one real variable, the sets where each is negative are found exactly and must not
    meet.
    """
    if never_negative(p) or never_negative(q):
        return True
    symbols = (p + q).free_symbols
    if len(symbols) != 1:
        return False
    (symbol,) = symbols
    if not symbol.is_extended_real:
        return False
    for part in (p, q):
        if not part.is_rational_function(symbol):
            return False
        for side in sp.fraction(sp.cancel(part)):
            polynomial = sp.Poly(side, symbol)
            if not (polynomial.domain.is_QQ or polynomial.domain.is_ZZ):
                return False
            if polynomial.degree() > _NEVER_BOTH_DEGREE:
                return False
    plain = sp.Dummy(real=True)
    below = [
        sp.solve_univariate_inequality(
            sp.StrictLessThan(part.xreplace({symbol: plain}), 0),
            plain,
            relational=False,
            domain=sp.S.Reals,
        )
        for part in (p, q)
    ]
    return sp.Intersection(*below) is sp.S.EmptySet


#: The highest degree of a numerator or denominator whose sign `_never_both_negative`
#: works out.
_NEVER_BOTH_DEGREE = 6


def _radicand_contents(expression: sp.Basic) -> sp.Basic:
    """Take the perfect powers in the numerator of the numeric content of a sum under
    a root out of it, as sympy does for a product: `SQRT(768*x + 1280)` is `16*SQRT(3*x
    + 5)`, like `SQRT(768*x)` is `16*SQRT(3)*SQRT(x)`. The content is positive, so this
    holds for every value of the sum. A denominator stays: `(x^2 + 3*x + 9/4)^(3/2)` is
    no simpler as `(4*x^2 + 12*x + 9)^(3/2)/8`."""

    def root_of_sum(power: sp.Basic) -> bool:
        return (
            isinstance(power, sp.Pow)
            and power.base.is_Add
            and power.exp.is_Rational
            and not power.exp.is_Integer
            and not power.base.is_number
        )

    def taken(power: sp.Pow) -> sp.Basic:
        content, primitive = power.base.as_content_primitive()
        if not content.is_Rational or content <= 0:
            return power
        degree = power.exp.q
        # The coefficient sympy takes out of the root of the numerator.
        outside = sp.root(content.p, degree).as_coeff_Mul()[0]
        if outside == 1:
            return power
        rest = content / outside**degree * primitive
        return outside**power.exp.p * sp.Pow(rest, power.exp)

    return expression.replace(root_of_sum, taken)


def _combined_radicands(expression: sp.Basic) -> sp.Basic:
    """Write the radicand of each square root that holds a denominator as one factored
    quotient, and take the square factors out of the root, where that is shorter.

    `SQRT(100*pi + 100*(9*pi - 110)^2/(11*(220 - 7*pi)))` is `20*SQRT(11)*(pi +
    55)/(11*SQRT(220 - 7*pi))`: over one denominator the numerator is `400*(pi + 55)^2`.
    A square factor `b^2` of a real `b` leaves the root as `ABS(b)`, which holds for
    every value, since the radicand is `b^2` times the rest: `SQRT(5*(5 - 8*w)/(16*(4*w
    - 5)^2) + 15/16)` is `SQRT(15*w^2 - 40*w + 25)/ABS(4*w - 5)`. A factor of both
    numerator and denominator cancels only as far as some of it stays below the line,
    so the root is undefined where it was.
    """

    def candidate(power: sp.Basic) -> bool:
        if not (
            isinstance(power, sp.Pow) and power.exp.is_Rational and power.exp.q == 2
        ):
            return False
        base = power.base
        if base.is_Add:
            return any(not sp.fraction(term)[1].is_Number for term in base.args)
        # A quotient of sums: `SQRT(P/(r1 - r2)^2)`.
        return (
            base.is_Mul
            and base.has(sp.Add)
            and not sp.fraction(base)[1].is_Number
        )

    def combined(power: sp.Pow) -> sp.Basic:
        numerator, denominator = sp.fraction(sp.together(power.base))
        if denominator == 1:
            return power
        outside = sp.S.One
        parts = []
        above = [
            factor.as_base_exp() for factor in sp.Mul.make_args(sp.factor(numerator))
        ]
        below = [
            factor.as_base_exp() for factor in sp.Mul.make_args(sp.factor(denominator))
        ]
        # A factor of both is cancelled as long as some of it stays below the line, so
        # that the root is still undefined where it was: `(1 - 2*d)*(2*d + 3)/(1 -
        # 2*d)^2` is `(2*d + 3)/(1 - 2*d)` under it.
        powers_below = {}
        for base, exponent in below:
            if exponent.is_Integer:
                powers_below[base] = powers_below.get(base, 0) + int(exponent)
        cancelled = {}
        for base, exponent in above:
            if exponent.is_Integer and powers_below.get(base, 0) > 1:
                taken = min(int(exponent), powers_below[base] - 1)
                cancelled[base] = taken
                powers_below[base] -= taken
        numerator = sp.Mul(
            *(base ** (exponent - cancelled.get(base, 0)) for base, exponent in above)
        )
        denominator = sp.Mul(
            *(
                base ** (exponent - cancelled.get(base, 0))
                for base, exponent in below
            )
        )
        for whole, sign in ((numerator, 1), (denominator, -1)):
            rest = sp.S.One
            for factor in sp.Mul.make_args(sp.factor(whole)):
                base, exponent = factor.as_base_exp()
                if exponent.is_Integer and exponent % 2 == 0 and base.is_real is True:
                    outside *= sp.Abs(base) ** (sign * exponent / 2)
                else:
                    rest *= factor
            # The rest multiplied out, or as factored where that is shorter.
            content, primitive = sp.expand(rest).as_content_primitive()
            factored = sp.factor_terms(rest)
            if len(str(factored)) < len(str(primitive)):
                content, primitive = factored.as_content_primitive()
            parts.append((content, primitive))
        (top_number, top), (bottom_number, bottom) = parts
        if bottom.could_extract_minus_sign() or (
            bottom != 1 and top.could_extract_minus_sign()
        ):
            top, bottom = -top, -bottom
        number = top_number / bottom_number
        if top == 1 and outside == 1:
            # Nothing comes out of the root: `SQRT(1/D)` is no better than the
            # reciprocal root the other rules write.
            return power
        if bottom != 1 and bottom.is_positive and bottom_number > 0:
            # The root of the denominator's number apart, so that it can meet the same
            # surd in other terms: `20*SQRT(11)*(pi + 55)/(11*SQRT(220 - 7*pi))`.
            root = sp.sqrt(top_number * top) / (sp.sqrt(bottom_number) * sp.sqrt(bottom))
        else:
            root = sp.sqrt(number * top / bottom)
        found = (outside * root) ** (2 * power.exp)
        # Measured as written, since counting operations misses the fractions nested in
        # a sum under the root: shorter, or no longer by more than a fifth and with no
        # such fraction left.
        before, after = (len(str(form).replace(" ", "")) for form in (power, found))
        if after < before or (
            outside != 1 and 5 * after <= 6 * before and not found.has(*nested(found))
        ):
            return found
        return power

    def nested(expression: sp.Basic) -> list[sp.Basic]:
        return [part for part in expression.atoms(sp.Pow) if candidate(part)]

    return expression.replace(candidate, combined)


def _denested(expression: sp.Basic) -> sp.Basic:
    """Denest each radical separately.

    `sqrtdenest` gives up on a sum of nested roots but handles each one alone:
    `SQRT(5 + SQRT(24)) + SQRT(5 - SQRT(24))` becomes `2*SQRT(3)` only if the terms are
    denested separately.

    `sqrtdenest` only handles square roots. Section 3.8's other example, a cube root of
    a sum of surds, is handled by `_flat_root`.

    An expression without a root is returned at once, as the walk would return it:
    only a root is rewritten.
    """
    if not any(map(_is_root, expression.atoms(sp.Pow))):
        return expression
    return expression.replace(
        _is_root,
        lambda e: sp.sqrtdenest(e) if e.exp is sp.S.Half else _flat_root(e),
        simultaneous=False,
    )


def _is_root(expression: sp.Basic) -> bool:
    """Whether `expression` is a power with a fractional exponent."""
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Rational)
        and expression.exp.q > 1
    )


#: Maximum polynomial degree for denesting a root of surds. An nth root of a number
#: over k square roots satisfies a polynomial of degree at most n*2^k: twelve for
#: 3.8's `(243*SQRT(5) - 294*SQRT(3))^(1/3)` (four in practice). The bound is computed
#: before building any polynomial, so taller towers are refused cheaply instead of
#: spending minutes on a minimal polynomial of hundreds of terms.
_DENESTING_DEGREE = 12

#: The variable the minimal polynomial of a radical is written in.
_ROOT = sp.Dummy("root")


def _flat_root(power: sp.Pow) -> sp.Basic:
    """Remove the outer root from a root of a sum of surds, if possible.

    `(243*SQRT(5) - 294*SQRT(3))^(1/3)` is `3*SQRT(5) - 2*SQRT(3)`, since the cube root
    lies in the field of the radicand's surds. It denests exactly when its minimal
    polynomial has a linear factor over that field, which factoring over the extension
    reveals.

    Each linear factor is only a candidate: a quartic gives four, one per branch, and
    only one is the principal root. A candidate is kept only if raising it back gives
    the radicand and `proved_zero` proves it equal to the radical.
    """
    exponent = power.exp
    if exponent.p != 1 or not power.base.is_number or power.base.is_Rational:
        return power
    field = _surd_field(power.base)
    if field is None or exponent.q * 2 ** len(field) > _DENESTING_DEGREE:
        return power
    try:
        minimal = sp.minimal_polynomial(power, _ROOT)
        factored = sp.factor(minimal, extension=list(field))
    except Exception:
        return power
    for factor in sp.Mul.make_args(factored):
        candidate = _linear_root(factor)
        if candidate is None or candidate.count_ops() > 2 * power.count_ops():
            continue
        if sp.expand(sp.radsimp(candidate**exponent.q - power.base)) != 0:
            continue
        if proved_zero(candidate - power):
            return candidate
    return power


def _surd_field(radicand: sp.Basic) -> tuple[sp.Basic, ...] | None:
    """The square roots `radicand` is built from, or None if it isn't a sum of
    rational multiples of square roots of rationals.

    The field's degree sets the bound above. Anything else (a transcendental, a nested
    root, a cube root) is refused rather than handed to an expensive factoring.
    """
    surds = set()
    for term in sp.Add.make_args(radicand):
        for factor in sp.Mul.make_args(term):
            if factor.is_Rational:
                continue
            root = _rational_square_root(factor)
            if root is None:
                return None
            surds.add(root)
    if not surds:
        return None
    return tuple(sorted(surds, key=sp.default_sort_key))


def _rational_square_root(factor: sp.Basic) -> sp.Basic | None:
    """`SQRT(5)` for `SQRT(5)` and for `1/SQRT(5)`, and None for anything else."""
    if not isinstance(factor, sp.Pow) or abs(factor.exp) != sp.S.Half:
        return None
    if not (factor.base.is_Rational and factor.base.is_positive):
        return None
    return sp.sqrt(factor.base)


def _linear_root(factor: sp.Basic) -> sp.Basic | None:
    """The root of `factor`, if it is linear in `_ROOT`."""
    try:
        polynomial = sp.Poly(factor, _ROOT)
    except sp.PolynomialError:
        return None
    if polynomial.degree() != 1:
        return None
    above, below = polynomial.all_coeffs()
    return sp.radsimp(-below / above)


def _flattened(expression: sp.Basic) -> sp.Basic:
    """Reduce every constant containing nested radicals to the field of its surds.

    `_denested` works one radical at a time, which misses 3.8 p.47's
    `(SQRT(SQRT(3) + 1) + SQRT(3*SQRT(3) + 3))/SQRT(24*SQRT(3) + 40)`, equal to 1/2
    although none of its four roots simplifies alone (the numerator is
    `(SQRT(3) + 1)^(3/2)` and the denominator twice that). So the `_flat_root` question
    is asked of whole sums and products: does the value lie in the field of its surds?

    Only constants with nested roots are tried. Sympy already combines roots of
    rationals, so the minimal polynomial would only confirm that at a cost.

    An expression without a root of a number that is no rational is returned at once.
    `_flat_value` changes only a constant in which `_radical_field` finds such a root,
    and the constant is a part of the expression or the product of numeric factors of
    one, where sympy makes such a root only from one: it adds the exponents of one
    base, and joins the roots of rationals into a root of a rational.
    """
    if not any(
        _is_root(power) and power.is_number and not power.base.is_Rational
        for power in expression.atoms(sp.Pow)
    ):
        return expression
    return expression.replace(
        lambda part: isinstance(part, sp.Add | sp.Mul), _flat_part, simultaneous=False
    )


def _flat_part(part: sp.Add | sp.Mul) -> sp.Basic:
    """`part` with its constant flattened.

    The tree walk reaches constant terms of a sum directly, but not the constant part of
    a product: `x` times the quotient from 3.8 is one product of five factors, so the
    numeric factors must be gathered first.
    """
    if part.is_number:
        return _flat_value(part)
    if not isinstance(part, sp.Mul):
        return part
    constants = [factor for factor in part.args if factor.is_number]
    if len(constants) < 2:
        return part
    value = sp.Mul(*constants)
    flat = _flat_value(value)
    if flat is value:
        return part
    return flat * sp.Mul(*[factor for factor in part.args if not factor.is_number])


#: Maximum field degree for flattening a constant, computed like `_DENESTING_DEGREE`
#: as the product of its root orders: sixteen for the quotient of 3.8 (four in
#: practice). Two more roots would mean a degree-64 minimal polynomial and minutes of
#: work, usually for nothing.
_FLATTENING_DEGREE = 16


def _flat_value(constant: sp.Basic) -> sp.Basic:
    """`constant` written in the field of its surds, if its value lies there.

    The same steps as `_flat_root`: take the minimal polynomial, factor it over the
    field to get a linear factor per branch, and keep only a candidate `proved_zero`
    proves equal to the constant, since a shorter but different number is the one
    mistake to avoid.
    """
    field, degree = _radical_field(constant)
    if field is None or degree > _FLATTENING_DEGREE:
        return constant
    try:
        minimal = sp.minimal_polynomial(constant, _ROOT)
        factored = sp.factor(minimal, extension=list(field))
    except Exception:
        return constant
    for factor in sp.Mul.make_args(factored):
        candidate = _linear_root(factor)
        if candidate is None or candidate.count_ops() >= constant.count_ops():
            continue
        if proved_zero(candidate - constant):
            return candidate
    return constant


def _rationalized(expression: sp.Basic) -> sp.Basic:
    """Each constant over square roots of rationals written over a rational denominator,
    where that is shorter, including the constant part of a product.

    Rationalizing the whole expression puts a sum's terms over one denominator, which
    is longer, so the coefficients of a sum's terms are taken one by one: the term
    `(SQRT(5) - 5)*(1/2 - SQRT(5)/2)^n/(5*(SQRT(5) - 1))` is
    `-SQRT(5)*(1/2 - SQRT(5)/2)^n/5` beside other terms just as it is alone.
    """
    return expression.replace(
        lambda part: isinstance(part, sp.Add | sp.Mul), _rationalized_part
    )


def _rationalized_part(part: sp.Add | sp.Mul) -> sp.Basic:
    if part.is_number:
        return _rationalized_value(part)
    if not isinstance(part, sp.Mul):
        return part
    constants = [factor for factor in part.args if factor.is_number]
    if len(constants) < 2:
        return part
    value = sp.Mul(*constants)
    rational = _rationalized_value(value)
    if rational is value:
        return part
    return rational * sp.Mul(*[factor for factor in part.args if not factor.is_number])


def _rationalized_value(constant: sp.Basic) -> sp.Basic:
    """`constant` with a rational denominator if it is rational arithmetic over square
    roots of positive rationals with a root in a denominator, and that is shorter."""
    generators: set[sp.Basic] = set()
    orders: dict[sp.Pow, int] = {}
    if not _over_radicals(constant, generators, orders) or not generators:
        return constant
    if any(order != 2 or not root.base.is_Rational for root, order in orders.items()):
        return constant
    _, denominator = sp.fraction(sp.together(constant))
    if denominator.is_Rational or len(generators) > _SURDS:
        return constant
    candidate = sp.radsimp(constant)
    if sp.fraction(candidate)[1].is_Rational and sp.count_ops(
        candidate
    ) < sp.count_ops(constant):
        return candidate
    return constant


def _radical_field(constant: sp.Basic) -> tuple[tuple[sp.Basic, ...] | None, int]:
    """The roots of rationals in `constant` and a degree bound, or None if it isn't a
    nested radical over them.

    The generators are the roots with rational radicands. The degree is the product of
    the orders of all roots, an upper bound on the field's degree. Anything other than
    rational arithmetic over such roots (a transcendental, a variable, a root of a
    negative) is refused, as is a constant with no nesting, which is already flat.
    """
    generators: set[sp.Basic] = set()
    orders: dict[sp.Pow, int] = {}
    if not _over_radicals(constant, generators, orders):
        return None, 0
    if not generators or all(root.base.is_Rational for root in orders):
        return None, 0
    degree = 1
    for order in orders.values():
        degree *= order
    return tuple(sorted(generators, key=sp.default_sort_key)), degree


def _over_radicals(
    part: sp.Basic, generators: set[sp.Basic], orders: dict[sp.Pow, int]
) -> bool:
    """Whether `part` is rational arithmetic over roots of positive rationals,
    collecting the generators and the order of every root."""
    if part.is_Rational:
        return True
    if isinstance(part, sp.Add | sp.Mul):
        return all(_over_radicals(argument, generators, orders) for argument in part.args)
    if not (isinstance(part, sp.Pow) and part.exp.is_Rational):
        return False
    if not _over_radicals(part.base, generators, orders):
        return False
    if part.exp.q > 1:
        orders[part] = part.exp.q
        if part.base.is_Rational:
            if not part.base.is_positive:
                return False
            # Use the plain qth root; it generates the same field as its powers.
            generators.add(sp.Pow(part.base, sp.Rational(1, part.exp.q)))
    return True


#: Maximum field degree for evaluating trigonometric constants: the degree of the
#: cyclotomic field of their angles times the orders of accompanying roots, which
#: bounds the minimal polynomial's cost. Sympy writes a cosine past a quarter turn as a
#: sine with twice the denominator, so pi/11 becomes pi/22, needing degree 20.
_TRIGONOMETRIC_DEGREE = 24
_TRIGONOMETRIC_SIZE = 10**12


def _trigonometric_constants(expression: sp.Basic) -> sp.Basic:
    """Write sums and products of trigonometric values at rational multiples of pi as
    rationals or quadratic surds, where they are.

    `COS(pi/7) - COS(2*pi/7) + COS(3*pi/7)` is 1/2 and
    `SIN(pi/7)*SIN(2*pi/7)*SIN(3*pi/7)` is `SQRT(7)/8`, though no single call
    simplifies. Each value is algebraic; if its minimal polynomial has degree one or
    two, it is solved. `_quadratic_minimal` finds that polynomial exactly, and when
    there are two roots of different sign, the one matching `_known_sign` is kept.

    Single calls are skipped: sympy already evaluates those it can, and the rest have no
    degree-two form.
    """
    return expression.replace(
        lambda part: isinstance(part, sp.Add | sp.Mul),
        _trigonometric_part,
        simultaneous=False,
    )


def _trigonometric_part(part: sp.Add | sp.Mul) -> sp.Basic:
    """`part` with its trigonometric constant evaluated, gathering it from a product
    as `_flat_part` does."""
    if part.is_number:
        return _trigonometric_value(part)
    if not isinstance(part, sp.Mul):
        return part
    constants = [factor for factor in part.args if factor.is_number]
    if len(constants) < 2:
        return part
    value = sp.Mul(*constants)
    written = _trigonometric_value(value)
    if written is value:
        return part
    return written * sp.Mul(*[factor for factor in part.args if not factor.is_number])


def _trigonometric_value(part: sp.Basic) -> sp.Basic:
    calls = part.atoms(TrigonometricFunction)
    if not calls or (len(calls) == 1 and not part.has(sp.Pow)):
        return part
    degree = _cyclotomic_degree(part)
    if degree is None or degree > _TRIGONOMETRIC_DEGREE:
        return part
    try:
        minimal = _quadratic_minimal(part)
    except Exception:
        return part
    # An answer with coefficients this large is no simpler.
    if minimal is None or max(map(abs, minimal.coeffs())) > _TRIGONOMETRIC_SIZE:
        return part
    candidates = list(dict.fromkeys(sp.roots(minimal, multiple=True)))
    if len(candidates) > 1:
        sign = _known_sign(part)
        signs = [_surd_sign(candidate) for candidate in candidates]
        if sign is None or None in signs or signs.count(sign) != 1:
            return part
        candidates = [candidates[signs.index(sign)]]
    (candidate,) = candidates
    return candidate if candidate.count_ops() < part.count_ops() else part


# SymPy limitation, still in 1.15.0rc3: `minimal_polynomial((sin(4*pi/25) +
# cos(4*pi/25))/2)` takes about 10 seconds.
def _quadratic_minimal(part: sp.Basic) -> sp.Poly | None:
    """The minimal polynomial of a constant of trigonometric values at rational
    multiples of pi, in `_ROOT`, if it has degree one or two, else None.

    With `z` a primitive `M`-th root of unity, `#e^(#i*pi*p/q)` is a power of `z` when
    `M` is a multiple of `2*q`, and so is `#i` when `M` is a multiple of 4. Each
    trigonometric value is then a rational function of `z`, and so is the constant: an
    element of the cyclotomic field, written exactly as a polynomial in `z` reduced
    modulo the order-`M` cyclotomic polynomial. The constant is rational when that
    polynomial is, and satisfies `x^2 + b*x + c` when its square minus `b` times it is
    the rational `-c`, which is linear algebra on the coefficients. Constants with
    anything else in them, including roots of rationals, give None.

    Sympy's `minimal_polynomial` finds the same answer by composing the minimal
    polynomials of the terms, whose product degree can run into the hundreds, and
    factoring that, which takes seconds for `(SIN(4*pi/25) + COS(4*pi/25))/2`.
    """
    calls = part.atoms(TrigonometricFunction)
    turns = [call.args[0] / sp.pi for call in calls]
    if not turns or not all(turn.is_Rational for turn in turns):
        return None
    order = sp.ilcm(4, *(2 * turn.q for turn in turns))
    z = sp.Dummy("z")

    def power(turn: sp.Rational) -> sp.Basic:
        # `#e^(#i*pi*turn)` as a power of `z`, which is `#e^(2*#i*pi/order)`.
        return z ** int(turn * order / 2)

    written = {}
    for call, turn in zip(calls, turns):
        rising, falling = power(turn), power(-turn)
        sine = (rising - falling) / (2 * power(sp.Rational(1, 2)))
        cosine = (rising + falling) / 2
        quotients = {
            sp.sin: sine, sp.cos: cosine, sp.tan: sine / cosine, sp.cot: cosine / sine,
            sp.sec: 1 / cosine, sp.csc: 1 / sine,
        }
        if call.func not in quotients:
            return None
        written[call] = quotients[call.func]
    value = part.xreplace(written)
    if value.free_symbols != {z} or any(
        not power_.exp.is_Integer for power_ in value.atoms(sp.Pow) if power_.base != z
    ) or value.has(sp.I):
        return None
    cyclotomic = sp.Poly(sp.cyclotomic_poly(order, z), z, domain=sp.QQ)
    numerator, denominator = (
        sp.Poly(side, z, domain=sp.QQ).rem(cyclotomic)
        for side in sp.fraction(sp.together(value))
    )
    if denominator.is_zero:
        return None
    element = (numerator * denominator.invert(cyclotomic)).rem(cyclotomic)
    if element.degree() <= 0:
        return sp.Poly(_ROOT - element.as_expr(), _ROOT)
    square = (element * element).rem(cyclotomic)
    size = cyclotomic.degree()
    first = [element.coeff_monomial(z**k) for k in range(size)]
    second = [square.coeff_monomial(z**k) for k in range(size)]
    leading = next(k for k in range(1, size) if first[k])
    linear = -second[leading] / first[leading]
    if any(second[k] + linear * first[k] for k in range(1, size)):
        return None
    constant = -(second[0] + linear * first[0])
    return sp.Poly(_ROOT**2 + linear * _ROOT + constant, _ROOT)


def _known_sign(constant: sp.Basic) -> int | None:
    """The sign of a constant built from rationals, roots of positive rationals and
    trigonometric values at rational multiples of pi, determined from structure, or
    None.

    A trigonometric value's sign comes from where its angle falls in the period;
    products multiply signs, and a sum of terms with one sign has that sign."""
    if constant.is_Rational:
        return _sign(constant.p)
    if isinstance(constant, sp.Mul):
        signs = [_known_sign(factor) for factor in constant.args]
        return None if None in signs else reduce(lambda a, b: a * b, signs, 1)
    if isinstance(constant, sp.Add):
        signs = {_known_sign(term) for term in constant.args}
        if len(signs) == 1:
            return signs.pop()
        return _surd_sign(constant) or _bounded_sign(constant)
    if isinstance(constant, sp.Pow):
        if constant.base.is_Rational and constant.base > 0:
            return 1
        if not constant.exp.is_Integer:
            return None
        base = _known_sign(constant.base)
        return None if not base else base ** abs(int(constant.exp))
    if isinstance(constant, TrigonometricFunction):
        turn = constant.args[0] / sp.pi
        if not turn.is_Rational:
            return None
        sine = _half_turn_sign(turn)
        cosine = _half_turn_sign(turn + sp.Rational(1, 2))
        signs = {
            sp.sin: sine, sp.csc: sine, sp.cos: cosine, sp.sec: cosine,
            sp.tan: sine * cosine, sp.cot: sine * cosine,
        }
        return signs.get(constant.func)
    return None


def _bounded_sign(constant: sp.Add) -> int | None:
    """The sign of `r + c*t`, for rational `r` and `c` and a trigonometric value `t` at
    a rational multiple of pi, if the range of `t` decides it. Sine and cosine lie in
    [-1, 1] and secant and cosecant outside it (sympy has already evaluated values at
    the endpoints)."""
    rational, rest = constant.as_coeff_Add()
    coefficient, call = rest.as_coeff_Mul()
    if not (rational.is_Rational and coefficient.is_Rational and coefficient != 0):
        return None
    func = call.func
    if isinstance(call, sp.Pow) and call.exp == -1:
        # `1/COS(x)` is the secant and `1/SIN(x)` the cosecant.
        func = {sp.cos: sp.sec, sp.sin: sp.csc}.get(call.base.func)
        call = call.base
    if not isinstance(call, TrigonometricFunction) or _known_sign(call) is None:
        return None
    # The sign of `c*(t + r/c)`.
    offset = rational / coefficient
    if func in (sp.sin, sp.cos):
        inner = 1 if offset >= 1 else -1 if offset <= -1 else None
    elif func in (sp.sec, sp.csc):
        inner = _known_sign(call) if abs(offset) <= 1 else None
    else:
        inner = None
    return None if inner is None else _sign(coefficient.p) * inner


def _half_turn_sign(turn: sp.Rational) -> int:
    """The sign of the sine of `pi*turn`."""
    place = turn % 2
    return 0 if place in (0, 1) else 1 if place < 1 else -1


def _surd_sign(number: sp.Basic) -> int | None:
    """The sign of a rational, or of a rational plus a rational multiple of the square
    root of a positive rational (by comparing squares), or None."""
    rational, rest = number.as_coeff_Add()
    if not rest:
        return _sign(rational.p) if rational.is_Rational else None
    coefficient, root = rest.as_coeff_Mul()
    if not (
        rational.is_Rational
        and coefficient.is_Rational
        and isinstance(root, sp.Pow)
        and root.exp == sp.S.Half
        and root.base.is_Rational
        and root.base > 0
    ):
        return None
    first, second = _sign(rational.p), _sign(coefficient.p)
    if first == second or first == 0:
        return second
    # Opposite signs: the larger square wins.
    return first * _sign((rational**2 - coefficient**2 * root.base).p)


def _cyclotomic_degree(constant: sp.Basic) -> int | None:
    """A bound on the degree of the field containing `constant`, or None if it isn't
    rational arithmetic over trigonometric values at rational multiples of pi and roots
    of positive rationals."""
    denominator, orders = 1, 1
    for part in sp.preorder_traversal(constant):
        if isinstance(part, TrigonometricFunction):
            turn = part.args[0] / sp.pi
            if not turn.is_Rational:
                return None
            denominator = sp.ilcm(denominator, turn.q)
        elif isinstance(part, sp.Pow):
            if not part.exp.is_Rational:
                return None
            if part.exp.q > 1:
                if not (part.base.is_Rational and part.base.is_positive):
                    return None
                orders *= part.exp.q
        elif isinstance(part, sp.Function) or (
            part.is_Atom and not part.is_Rational and part is not sp.pi
        ):
            return None
    return int(sp.totient(2 * denominator)) * orders


# -- the trigonometric, logarithmic and power rules --------------------------


#: Each inverse function and its complement. `ASIN(u) + ACOS(u)` is a right angle
#: wherever defined. `ASEC` and `ACSC` are covered because they are rewritten as `ACOS`
#: and `ASIN` first, and `ACOT(u)` is `pi/2 - ATAN(u)` from the start. The complement of
#: an arctangent is the arctangent of the reciprocal, `_RECIPROCAL` in the table: the
#: pair is a right angle with the sign of its argument.
_RECIPROCAL = "arctangent of the reciprocal"
_COMPLEMENT: dict[type, type | str] = {
    sp.asin: sp.acos,
    sp.acos: sp.asin,
    sp.atan: _RECIPROCAL,
}


def _complementary_arcs(expression: sp.Basic) -> sp.Basic:
    """Combine pairs of complementary arcs of the same argument."""
    return expression.replace(
        lambda e: _right_angle(e) is not None,
        lambda e: _right_angle(e),
        simultaneous=False,
    )


def _right_angle(expression: sp.Basic) -> sp.Basic | None:
    """This sum with a complementary pair of arcs replaced by its value, or None.

    The pair must share both argument and coefficient.
    """
    if not isinstance(expression, sp.Add):
        return None
    arcs: dict[tuple, int] = {}
    for index, term in enumerate(expression.args):
        arc, coefficient = _arc(term)
        if arc is None:
            continue
        arcs[(type(arc), coefficient, arc.args[0])] = index
        if isinstance(arc, sp.atan) and not arc.args[0].is_number:
            arcs.setdefault((_RECIPROCAL, coefficient, 1 / arc.args[0]), index)
    for (func, coefficient, argument), index in arcs.items():
        if func is _RECIPROCAL:
            continue
        other = arcs.get((_COMPLEMENT[func], coefficient, argument))
        if other is None or other == index:
            continue
        if func is sp.atan:
            # For `ATAN(u) + ATAN(1/u)`, either argument gives the sign; use the
            # shorter.
            argument = min(argument, 1 / argument, key=sp.count_ops)
        angle = _quarter_turn(func, argument)
        if angle is None:
            continue
        rest = [t for i, t in enumerate(expression.args) if i not in (index, other)]
        return sp.Add(coefficient * angle, *rest)
    return None


def _arc(term: sp.Basic) -> tuple[sp.Basic | None, sp.Basic]:
    """The complementable arc in `term`, and its coefficient."""
    arc, others = None, []
    for factor in sp.Mul.make_args(term):
        if arc is None and type(factor) in _COMPLEMENT:
            arc = factor
        else:
            others.append(factor)
    return arc, sp.Mul(*others)


def _quarter_turn(func: type, argument: sp.Basic) -> sp.Basic | None:
    """What the pair adds up to, or None.

    `ATAN(t) + ATAN(1/t)` is `pi/2` for positive `t` and `-pi/2` for negative, i.e.
    `pi*SIGN(t)/2`; at zero the pair is undefined, so a nonnegative argument gets
    `pi/2`. The identity fails for complex arguments (at `#i/2` the sum is `-pi/2`), so
    a pair not known to be real is left as written.
    """
    if func is sp.atan:
        if not _real_where_defined(argument):
            return None
        if argument.is_nonnegative:
            return sp.pi / 2
        if argument.is_negative:
            return -sp.pi / 2
        return sp.pi * sp.sign(argument) / 2
    return sp.pi / 2


#: Limits for combining arctangents of numbers: the number of terms searched for
#: subsets that add up to a multiple of pi (the whole sum is always tried), the integer
#: multiple each may carry, and the bit size the Gaussian integer products may reach.
_ARCTANGENTS = 8
_ARCTANGENT_MULTIPLE = 12
_ARCTANGENT_BITS = 4096


def _arc_tangent_sums(expression: sp.Basic) -> sp.Basic:
    """Combine sums of arctangents of rationals where the result is simpler."""
    return expression.replace(
        lambda e: isinstance(e, sp.Add) and e.has(sp.atan),
        _arc_tangent_sum,
        simultaneous=False,
    )


def _arc_tangent_sum(expression: sp.Add) -> sp.Basic:
    """This sum with its arctangents of rationals combined.

    `ATAN(p/q)` with `q > 0` is the argument of the Gaussian integer `q + p*#i`, so an
    integer combination of them is the argument of a product of such integers, up to
    whole turns. That argument is a rational multiple of pi exactly when the product
    lies on an axis or diagonal, giving Machin's `4*ATAN(1/5) - ATAN(1/239) = pi/4` and
    `ATAN(2) + ATAN(3) = 3*pi/4`. Whole turns are counted while building the product,
    since each factor turns it by less than a right angle.

    Otherwise, arctangents are merged into one only if they form a plain sum and the new
    argument is no larger than the old ones: `ATAN(1/3) + ATAN(1/7)` becomes
    `ATAN(1/2)`, but `ATAN(1/2) + ATAN(1/4)` doesn't become `ATAN(6/7)`.

    Terms are grouped by their non-rational coefficient, so this works in degree mode
    (where each arc has a factor of `180/pi`) and for `y*ATAN(1/2) + y*ATAN(1/3)`.
    """
    groups: dict[sp.Basic, list[tuple[sp.Rational, sp.Rational]]] = {}
    rest = []
    for term in expression.args:
        arc = _rational_arc(term)
        if arc is None:
            rest.append(term)
            continue
        scale, coefficient, argument = arc
        groups.setdefault(scale, []).append((coefficient, argument))
    if not any(len(arcs) > 1 for arcs in groups.values()):
        return expression
    terms = list(rest)
    for scale, arcs in groups.items():
        # Divide out the common measure to get the integer multiples.
        measure = reduce(sp.gcd, [coefficient for coefficient, _ in arcs])
        multiples = [(int(coefficient / measure), r) for coefficient, r in arcs]
        if any(abs(multiple) > _ARCTANGENT_MULTIPLE for multiple, _ in multiples):
            terms.extend(coefficient * scale * sp.atan(r) for coefficient, r in arcs)
            continue
        terms.extend(measure * scale * term for term in _combined_arcs(multiples))
    return sp.Add(*terms)


def _rational_arc(
    term: sp.Basic,
) -> tuple[sp.Basic, sp.Rational, sp.Rational] | None:
    """`(scale, c, r)` where `term` is `c*scale*ATAN(r)` for rationals `c` and `r`."""
    arcs = [factor for factor in sp.Mul.make_args(term) if isinstance(factor, sp.atan)]
    if len(arcs) != 1 or not arcs[0].args[0].is_Rational:
        return None
    coefficient, scale = (term / arcs[0]).as_coeff_Mul()
    if not coefficient.is_Rational or scale.has(sp.atan):
        return None
    return scale, coefficient, arcs[0].args[0]


def _combined_arcs(arcs: list[tuple[int, sp.Rational]]) -> list[sp.Basic]:
    """Combine terms `k*ATAN(r)`, merging each subset that lands on an axis or
    diagonal.

    The number of subsets grows exponentially, so beyond `_ARCTANGENTS` terms only the
    whole sum is tried.
    """
    bits = sum(
        abs(multiple) * (max(abs(r.p), r.q).bit_length() + 1) for multiple, r in arcs
    )
    if bits > _ARCTANGENT_BITS:
        return [multiple * sp.atan(r) for multiple, r in arcs]
    terms = []
    left = list(arcs)
    smallest = 2 if len(left) <= _ARCTANGENTS else len(left)
    for size in range(len(left), smallest - 1, -1):
        found = True
        while found and len(left) >= size:
            found = False
            for chosen in combinations(range(len(left)), size):
                part = [left[index] for index in chosen]
                angle = _straight_angle(part)
                if angle is not None:
                    terms.append(angle)
                    left = [arc for index, arc in enumerate(left) if index not in chosen]
                    found = True
                    break
    if len(left) > 1 and all(abs(multiple) == 1 for multiple, _ in left):
        single = _single_arc(left)
        if single is not None:
            return [*terms, single]
    return [*terms, *(multiple * sp.atan(r) for multiple, r in left)]


def _gaussian(arcs: list[tuple[int, sp.Rational]]) -> tuple[int, int, int]:
    """The Gaussian integer whose argument is `sum(k*ATAN(r))` modulo whole turns, and
    the number of turns: the sum equals the principal argument in `(-pi, pi]` plus
    `2*pi` times the turns.

    A negative multiple uses the conjugate, which has the opposite argument. Each factor
    turns the product by less than a right angle, so a full turn is detected when the
    principal argument moves against the factor's direction, using only integer signs.
    """
    real, imaginary, turns = 1, 0, 0
    for multiple, r in arcs:
        a, b = r.q, r.p if multiple > 0 else -r.p
        for _ in range(abs(multiple)):
            before = (real, imaginary)
            real, imaginary = real * a - imaginary * b, real * b + imaginary * a
            if b > 0 and _argument_below((real, imaginary), before):
                turns += 1
            elif b < 0 and _argument_below(before, (real, imaginary)):
                turns -= 1
    return real, imaginary, turns


def _argument_below(first: tuple[int, int], second: tuple[int, int]) -> bool:
    """Whether the first nonzero Gaussian integer has a smaller principal argument than
    the second: compare half planes (`(-pi, 0]` below `(0, pi]`), then the sign of the
    cross product."""

    def upper(z: tuple[int, int]) -> bool:
        return z[1] > 0 or (z[1] == 0 and z[0] < 0)

    if upper(first) != upper(second):
        return upper(second)
    return first[0] * second[1] - first[1] * second[0] > 0


#: Principal argument, in eighths of a turn, of a Gaussian integer on an axis or
#: diagonal, keyed by the signs of its real and imaginary parts.
_DIRECTIONS = {
    (1, 0): 0, (1, 1): 1, (0, 1): 2, (-1, 1): 3,
    (-1, 0): 4, (-1, -1): -3, (0, -1): -2, (1, -1): -1,
}


def _sign(number: int) -> int:
    return (number > 0) - (number < 0)


def _straight_angle(arcs: list[tuple[int, sp.Rational]]) -> sp.Basic | None:
    """The rational multiple of pi these arcs add up to, or None."""
    real, imaginary, turns = _gaussian(arcs)
    if real != 0 and imaginary != 0 and abs(real) != abs(imaginary):
        return None
    direction = _DIRECTIONS[_sign(real), _sign(imaginary)]
    return sp.pi * sp.Rational(direction + 8 * turns, 4)


def _single_arc(arcs: list[tuple[int, sp.Rational]]) -> sp.Basic | None:
    """These arcs as one arctangent, if its argument is no larger than theirs and the
    sum lies within the arctangent's range (the product is right of the imaginary
    axis)."""
    real, imaginary, turns = _gaussian(arcs)
    if real <= 0 or turns != 0:
        return None
    argument = sp.Rational(imaginary, real)
    if max(abs(argument.p), argument.q) > max(max(abs(r.p), r.q) for _, r in arcs):
        return None
    return sp.atan(argument)


def _real_where_defined(argument: sp.Basic) -> bool:
    """Whether `argument` is real wherever it is defined.

    Sympy won't say so of `1/x` or `x/y`, which are infinite where the denominator
    vanishes, but the arcs are undefined there anyway, so any rational function of real
    variables with real coefficients counts.
    """
    if argument.is_extended_real:
        return True
    return (
        bool(argument.is_rational_function())
        and all(symbol.is_real for symbol in argument.free_symbols)
        and not argument.has(sp.I)
    )


def _simpler_arcs(expression: sp.Basic, context: Context) -> sp.Basic:
    """Rewrite arcs in terms of a shorter argument where possible."""
    return expression.replace(
        lambda e: _shorter_arc(e, context) is not None,
        lambda e: _shorter_arc(e, context),
        simultaneous=False,
    )


def _shorter_arc(expression: sp.Basic, context: Context) -> sp.Basic | None:
    """This arc rewritten using a simpler side of its triangle, or None.

    A right triangle with legs `u` and `1` has hypotenuse `SQRT(u^2 + 1)`, so
    `ASIN(u/SQRT(u^2 + 1))` is `ATAN(u)`, and likewise `ATAN(u/SQRT(1 - u^2))` is
    `ASIN(u)`.

    Both need a real `u` (for complex `u` the root's branch cut makes them differ by a
    period), so arguments not known to be real are left alone. The first then holds
    for every `u`, its root being positive. The second needs `1 - u^2` not negative, as
    the declared intervals may settle (where it is 0, `u` is 1 or -1 and the arc
    tangent is undefined): at `u = 2` the arc tangent is `ATAN(-2*#i/SQRT(3))`, which
    is `-pi/2 - #i*LN(SQRT(3) + 2)`, while `ASIN(2)` is `pi/2 - #i*LN(SQRT(3) + 2)`.
    """
    if isinstance(expression, sp.atan2):
        return _arc_of_angle(*expression.args)
    if not isinstance(expression, (sp.asin, sp.atan)):
        return None
    sides = _over_a_root(expression.args[0])
    if sides is None:
        return None
    leg, square = sides
    if not leg.is_real:
        return None
    if isinstance(expression, sp.asin) and _vanishes(square - leg**2 - 1):
        return sp.atan(leg)
    if isinstance(expression, sp.atan) and _vanishes(square + leg**2 - 1):
        real = sp.Ge(square, 0)
        if real is sp.true or decided(real, context) is True:
            return sp.asin(leg)
    return None


def _arc_of_angle(ordinate: sp.Basic, abscissa: sp.Basic) -> sp.Basic | None:
    """`ATAN(y, x)` as an arc sine or cosine where one coordinate is the root that puts
    the point on the circle of radius `SQRT(c)`: `ATAN(y, SQRT(c - y^2))` is
    `ASIN(y/SQRT(c))` and `ATAN(SQRT(c - x^2), x)` is `ACOS(x/SQRT(c))`, for a `c`
    positive for every value of its variables and free of the other coordinate's.

    Both hold for every complex value of the other coordinate, not only for real ones
    inside the circle. `ATAN(y, x)` is `-#i*LN((x + #i*y)/SQRT(x^2 + y^2))`, which here is
    `-#i*LN(SQRT(1 - w^2) + #i*w)` with `w = y/SQRT(c)`, the principal `ASIN(w)`, or
    `-#i*LN(w + #i*SQRT(1 - w^2))` with `w = x/SQRT(c)`, the principal `ACOS(w)`: the
    reciprocal of `v = #i*w + SQRT(1 - w^2)` is `SQRT(1 - w^2) - #i*w`, so `v` has a
    nonnegative real part, and `LN(#i/v)` is `#i*pi/2 - LN(v)`, giving
    `pi/2 - ASIN(w)`. So `ATAN(x, SQRT(1 - x^2))` is `ASIN(x)` also where `ABS(x) > 1`.
    """
    for root, other, arc in (
        (abscissa, ordinate, sp.asin),
        (ordinate, abscissa, sp.acos),
    ):
        if not (isinstance(root, sp.Pow) and root.exp is sp.S.Half):
            continue
        square = sp.expand(root.base + other**2)
        if other.free_symbols and square.has(*other.free_symbols):
            continue
        if always_positive(square):
            return arc(other / sp.sqrt(square))
    return None


def _over_a_root(argument: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`u` and `v` where `argument` is `u/SQRT(v)`."""
    numerator, denominator = sp.fraction(sp.together(argument))
    if not (isinstance(denominator, sp.Pow) and denominator.exp is sp.S.Half):
        return None
    return numerator, denominator.base


def _vanishes(difference: sp.Basic) -> bool:
    """Whether this difference expands to zero.

    Recognizing the triangle in `(x + 1)/SQRT(x^2 + 2*x + 2)` requires expanding rather
    than comparing trees.
    """
    return bool(sp.expand(difference).is_zero)


#: Arcs whose small multiples under a sine or cosine are expanded, and the largest
#: multiple. `TAN` is expanded only over the arctangent, the one arc whose multiple
#: tangent is a rational function.
_ARCS = (sp.asin, sp.acos, sp.atan)
_ARC_MULTIPLE = 4

#: The largest multiple of an arc of a real rational number that is expanded. Its sine
#: and cosine are a power of a number in a quadratic field, so the value stays small
#: for multiples far above `_ARC_MULTIPLE`.
_RATIONAL_ARC_MULTIPLE = 64


def _arc_multiples(expression: sp.Basic) -> sp.Basic:
    """Expand a sine, cosine or tangent of a multiple of an arc algebraically.

    Sympy writes `SIN(ACOS(x))` as `SQRT(1 - x^2)`, and the multiple-angle formulas
    extend that to `SIN(2*ACOS(x))` = `2*x*SQRT(1 - x^2)`. This holds on the whole
    plane, since the formulas are identities. An arc of a real rational number is
    expanded up to a larger multiple: `SIN(5*ATAN(3/2))` is `-597*SQRT(13)/2197`.
    """
    return expression.replace(_is_arc_multiple, sp.expand_trig, simultaneous=False)


def _is_arc_multiple(expression: sp.Basic) -> bool:
    if not isinstance(expression, (sp.sin, sp.cos, sp.tan)):
        return False
    multiple, arc = expression.args[0].as_coeff_Mul()
    if not (multiple.is_Integer and multiple > 1):
        return False
    if isinstance(expression, sp.tan):
        if not isinstance(arc, sp.atan):
            return False
    elif not isinstance(arc, _ARCS):
        return False
    if multiple <= _ARC_MULTIPLE:
        return True
    return multiple <= _RATIONAL_ARC_MULTIPLE and _is_real_rational_arc(arc)


def _is_real_rational_arc(arc: sp.Basic) -> bool:
    """Whether `arc` is a real arc of a rational number.

    `ATAN(r)` is real for every rational `r`, `ACOS(r)` and `ASIN(r)` only for `r` in
    `[-1, 1]`.
    """
    argument = arc.args[0]
    if not argument.is_Rational:
        return False
    return isinstance(arc, sp.atan) or abs(argument) <= 1


def _half_angles(expression: sp.Basic) -> sp.Basic:
    """Rewrite every trigonometric call in terms of the angle they all share.

    `1/(1 + TAN(a)*TAN(a/2))` is `COS(a)`, which no rule working on one call at a time
    can see. Written over the half angle, the tangents cancel.

    The angle used is the greatest common measure of the arguments, so nothing is
    expanded more than necessary.
    """
    measure = _common_angle(expression)
    if measure is None:
        return expression
    return sp.trigsimp(TR11(TR2(expression), base=measure))


def _common_angle(expression: sp.Basic) -> sp.Basic | None:
    """The greatest angle every trigonometric argument is a multiple of.

    None if there is no such angle, or if every argument is an integer multiple of it;
    that case is the multiple-angle expansion `trigsimp` already does. Only fractional
    multiples are handled here.
    """
    calls = expression.atoms(TrigonometricFunction)
    if not calls:
        return None
    measure, angles = None, set()
    for call in calls:
        coefficient, angle = call.args[0].as_coeff_Mul()
        if not coefficient.is_Rational:
            return None
        angles.add(angle)
        measure = coefficient if measure is None else sp.gcd(measure, coefficient)
    if len(angles) != 1 or measure.is_Integer:
        return None
    return measure * angles.pop()


def _half_angle_roots(expression: sp.Basic) -> sp.Basic:
    """Write a root of `a*(1 + COS(u))` or `a*(1 - COS(u))` over the half angle.

    The radicand is `2*a*COS(u/2)^2` or `2*a*SIN(u/2)^2`, whose root sympy then takes
    as far as the sign of the half-angle call allows: `SQRT((1 + COS(6))/2)` is
    `-COS(3)`, and `SQRT((1 + COS(y))/2)` is `ABS(COS(y/2))` for a real `y`.
    """
    return expression.replace(_is_half_angle_root, _half_angle_root, simultaneous=False)


def _is_half_angle_root(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Rational)
        and expression.exp.q == 2
        and isinstance(expression.base, sp.Add)
        and _half_angle_square(expression.base) is not None
    )


def _half_angle_root(power: sp.Pow) -> sp.Basic:
    return _half_angle_square(power.base) ** power.exp


def _half_angle_square(radicand: sp.Add) -> sp.Basic | None:
    """`radicand`, `a + b*COS(u)` with `b = a` or `b = -a`, as a square over `u/2`."""
    cosines = radicand.atoms(sp.cos)
    if len(cosines) != 1:
        return None
    (cosine,) = cosines
    constant, slope = sp.S.Zero, sp.S.Zero
    for term in radicand.args:
        if not term.has(cosine):
            constant += term
            continue
        coefficient = sp.cancel(term / cosine)
        if coefficient.has(cosine):
            return None
        slope += coefficient
    half = cosine.args[0] / 2
    if constant.is_zero is not False or slope.is_zero is not False:
        return None
    if sp.expand(constant - slope) == 0:
        return 2 * constant * sp.cos(half) ** 2
    if sp.expand(constant + slope) == 0:
        return 2 * constant * sp.sin(half) ** 2
    return None


def _phases_of_positive_values(expression: sp.Basic) -> sp.Basic:
    """`ATAN(0, u)`, the angle of `u`, as 0 where `u` is positive and as pi where it is
    negative, for every real value of its variables (see `intervals.always_positive`).
    The angle of a square root's radicand, as `IM` of a product writes it, is such."""
    if not expression.has(sp.atan2):
        return expression

    def angle(call: sp.atan2) -> sp.Basic:
        ordinate, abscissa = call.args
        if ordinate != 0:
            return call
        if always_positive(abscissa):
            return sp.S.Zero
        if always_positive(-abscissa):
            return sp.pi
        return call

    return expression.replace(lambda e: isinstance(e, sp.atan2), angle)


#: The largest power `_powers_of_one_unit` looks for between two bases.
_MOST_UNIT_POWER = 64


def _powers_of_one_unit(expression: sp.Basic) -> sp.Basic:
    """Powers with a variable in the exponent whose bases are integer powers of one
    positive real algebraic number, written as powers of it: `(12*SQRT(2) + 17)^n` is
    `(SQRT(2) + 1)^(4*n)` and `(SQRT(2) - 1)^n` is `(SQRT(2) + 1)^-n`. For a positive
    base, `(u^k)^n = u^(k*n)` holds for every n. The base chosen is the smallest one
    above 1 among those in the expression and their reciprocals; each relation `b =
    u^k` is proved exactly, the size of `k` only guessed from the values."""
    powers = [
        power
        for power in expression.atoms(sp.Pow)
        if not power.exp.is_number
        and power.base.is_number
        and not power.base.is_Rational
        and power.base.is_positive is True
        and power.base.is_algebraic is True
    ]
    bases = list(dict.fromkeys(power.base for power in powers))
    if len(bases) < 2:
        return expression
    try:
        sizes = {base: float(sp.log(base).evalf(30)) for base in bases}
    except (TypeError, ValueError):
        return expression
    candidates = [
        (abs(size), base if size > 0 else sp.radsimp(1 / base))
        for base, size in sizes.items()
        if size != 0
    ]
    if not candidates:
        return expression
    smallest, unit = min(candidates, key=lambda pair: pair[0])
    exponents: dict[sp.Basic, int] = {}
    for base, size in sizes.items():
        guess = round(size / smallest)
        if guess == 0 or abs(guess) > _MOST_UNIT_POWER:
            continue
        if abs(size / smallest - guess) > 1e-9:
            continue
        power = unit ** abs(guess)
        proved = sp.expand(power - base) if guess > 0 else sp.expand(power * base - 1)
        if proved == 0:
            exponents[base] = guess
    if len(exponents) < 2:
        return expression
    written = {
        power: unit ** (exponents[power.base] * power.exp)
        for power in powers
        if power.base in exponents
    }
    unified = list(dict.fromkeys(written.values()))
    # Terms over the same power now combine.
    return expression.xreplace(written).replace(
        lambda e: e.is_Add and e.has(*unified),
        lambda e: sp.collect(sp.expand(e), unified),
    )


def _exponentials_as_waves(expression: sp.Basic) -> sp.Basic:
    """Each sum with `#e^(#i*u)` or `#e^(-#i*u)` and a sine or cosine of `u` in it, the
    exponential written as `COS(u) +- #i*SIN(u)` (Euler's formula, for every complex
    `u`), so that the waves may combine: `#e^(-#i*u) + #i*SIN(u)` is `COS(u)`."""

    def angles(total: sp.Add) -> set[sp.Basic]:
        return {call.args[0] for call in total.atoms(sp.sin, sp.cos)}

    def written(total: sp.Add) -> sp.Basic:
        known = angles(total)

        def wave(power: sp.exp) -> sp.Basic:
            angle = power.args[0] / sp.I
            if angle in known:
                return sp.cos(angle) + sp.I * sp.sin(angle)
            if -angle in known:
                return sp.cos(-angle) - sp.I * sp.sin(-angle)
            return power

        terms = [
            sp.expand(term.replace(lambda e: isinstance(e, sp.exp), wave), mul=True)
            if term.has(sp.exp)
            else term
            for term in total.args
        ]
        return sp.Add(*terms)

    return expression.replace(
        lambda e: e.is_Add and e.has(sp.exp) and e.has(sp.sin, sp.cos), written
    )


def _phase_angles(expression: sp.Basic) -> sp.Basic:
    """Rewrite `a*SIN(z) + b*COS(z)` as a single sine.

    fu's `TR10i` does this only when the coefficients match, but the rule holds for any.
    """
    return expression.replace(
        lambda e: _phase_angle(e) is not None,
        lambda e: _phase_angle(e),
        simultaneous=False,
    )


def _phase_angle(expression: sp.Basic) -> sp.Basic | None:
    """`SQRT(a^2 + b^2)*SIN(z + ATAN(b, a))`, if that is what this is."""
    if not isinstance(expression, sp.Add) or len(expression.args) != 2:
        return None
    parts: dict[type, tuple[sp.Basic, sp.Basic]] = {}
    for term in expression.args:
        coefficient, rest = term.as_independent(sp.sin, sp.cos)
        if not isinstance(rest, (sp.sin, sp.cos)):
            return None
        parts[rest.func] = (coefficient, rest.args[0])
    if set(parts) != {sp.sin, sp.cos}:
        return None
    (a, angle), (b, other) = parts[sp.sin], parts[sp.cos]
    if angle != other:
        return None
    return sp.sqrt(a**2 + b**2) * sp.sin(angle + sp.atan2(b, a))


#: Limits for `_multiple_angles`: the largest degree in the single angle (a call's
#: multiple times its power) and the expression's operation count. Degree twelve covers
#: any identity a worksheet states.
_MULTIPLE_ANGLE = 12
_MULTIPLE_OPERATIONS = 60
_DEGREE = 4 * _MULTIPLE_ANGLE


def _trigsimp(expression: sp.Basic) -> sp.Basic:
    """`trigsimp`, unless the expression is too costly for it.

    Sympy's `futrig` tries its identities on every trigonometric call and on every call
    inside the angles, and the cost grows steeply with calls nested in angles: the
    third Newton step for `COS(x) - x` from 1, a tower of 150 operations, takes
    minutes, while its second step, of 35, takes a third of a second. Such a tower is
    left as it is beyond `_NESTED_TRIGSIMP` operations.

    Nor is it tried on the argument of a built-in that reads its form (see
    `_argument`): which variables such an argument has, or its numerator, are told by
    cancelling, and ODE.MTH's `FREE` asks that of equations in `TAN(x - y + 1)` dozens
    of times.

    A result that only takes a power of a call out of a sum is not kept: that is
    factoring, Factor's job, and the normal form writes a polynomial in `SIN(a)`
    multiplied out as it writes one in `x`. Sympy finds such a factor only in some
    spellings of one polynomial: in `SIN(a)^3/3 + 2*SIN(a)^2 + 4*SIN(a)`, but not in
    `(SIN(a) + 2)^3/3 - 8/3`, which the normal form multiplies out into the first.
    """
    if _in_argument.get():
        return expression
    if isinstance(expression, sp.Expr) and not expression.has(
        TrigonometricFunction, HyperbolicFunction
    ):
        # `trigsimp` rewrites only these calls (hyperbolic ones as trigonometric), and
        # rebuilds nothing else, but it would cancel over the whole expression first.
        return expression
    calls = expression.atoms(TrigonometricFunction)
    nested = any(call.args[0].has(TrigonometricFunction) for call in calls)
    if nested and sp.count_ops(expression) > _NESTED_TRIGSIMP:
        return expression
    try:
        angle = _whole_angle(expression)
        unchanged = angle is not None and _without_cancellation(
            expression, sp.cancel(sp.expand_trig(expression)), angle
        )
    except Exception:
        unchanged = False
    if unchanged:
        return expression
    simplified = sp.trigsimp(expression)
    if (
        isinstance(expression, sp.Add)
        and isinstance(simplified, sp.Mul)
        and any(
            isinstance(factor.as_base_exp()[0], TrigonometricFunction)
            and factor.as_base_exp()[1].is_positive
            for factor in simplified.args
        )
        and sp.expand(simplified) == sp.expand(expression)
    ):
        return expression
    return simplified


# SymPy limitation, still in 1.15.0rc3: futrig's cost explodes with trigonometric calls
# nested in angles: the third Newton step for `cos(x) - x` from 1, of 146 operations,
# takes more than two minutes, where the second, of 35, takes half a second.
#: The largest expression with trigonometric calls nested in angles that `_trigsimp`
#: takes on, in operations.
_NESTED_TRIGSIMP = 60


def _pythagorean(expression: sp.Basic) -> sp.Basic:
    """A rational function of sines and cosines reduced by `SIN(z)^2 + COS(z)^2 = 1`.

    The numerator and denominator are multiplied out, and every power of a sine beyond
    the first is written over the cosine, or every power of a cosine over the sine,
    whichever is shorter. That is a canonical form for polynomials in the sines and
    cosines of distinct angles, so a sum that is zero by the identity becomes zero
    however large, which `trigsimp` doesn't promise: the length of a vector, which
    TENSOR1.DMO transforms to spherical coordinates and back, keeps `c^2*(COS(theta)^2 +
    SIN(theta)^2 - 1)`.

    Calls of other functions and roots are opaque coefficients, each with its own
    arguments reduced where that pays (see `_fewer_terms`): a radicand is reduced as it
    would be on its own, so `SQRT(4*COS(t)^6 + 4*SIN(t)^6 - 12*SIN(t)^4 + 9*SIN(t)^2 +
    4)` is `SQRT(3*COS(t)^2 + 5)`.
    An unevaluated integral, sum or limit is opaque too, but keeps its operand as
    written, as the rest of Simplify does.
    """
    if not expression.has(sp.sin, sp.cos) or sp.count_ops(expression) > _PYTHAGOREAN:
        return expression
    opaque = {part: sp.Dummy() for part in sp.ordered(_opaque_parts(expression))}
    if not opaque:
        return _pythagorean_reduced(expression)
    inside = {
        part: part
        if isinstance(part, (*_HELD, Antidifference))
        else part.func(*(_fewer_terms(argument, _pythagorean) for argument in part.args))
        for part in opaque
    }
    hidden = expression.xreplace(opaque)
    reduced = _pythagorean_reduced(hidden)
    return reduced.xreplace({dummy: inside[part] for part, dummy in opaque.items()})


def _opaque_parts(expression: sp.Basic) -> set[sp.Basic]:
    """The outermost parts of `expression` with a sine or cosine in them that aren't
    sums, products, integer powers or sines and cosines: calls of other functions,
    roots, symbolic powers."""
    if isinstance(expression, (sp.sin, sp.cos)) or not expression.has(sp.sin, sp.cos):
        return set()
    if isinstance(expression, (sp.Add, sp.Mul)) or (
        isinstance(expression, sp.Pow) and expression.exp.is_Integer
    ):
        return set().union(*(_opaque_parts(argument) for argument in expression.args))
    return {expression}


def _pythagorean_reduced(expression: sp.Basic) -> sp.Basic:
    """`_pythagorean` of an expression whose sines and cosines all stand in its
    arithmetic: its calls of other functions hold none."""
    calls = expression.atoms(sp.sin, sp.cos)
    angles = {call.args[0] for call in calls}
    if not angles:
        return expression
    sines = {angle: sp.Dummy() for angle in sp.ordered(angles)}
    cosines = {angle: sp.Dummy() for angle in sp.ordered(angles)}
    standing = {sp.sin(a): s for a, s in sines.items()}
    standing.update({sp.cos(a): c for a, c in cosines.items()})
    bare = expression.xreplace(standing)
    generators = [*sines.values(), *cosines.values()]
    if bare.has(*calls) or not bare.is_rational_function(*generators):
        return expression
    back = {symbol: call for call, symbol in standing.items()}
    numerator, denominator = sp.fraction(sp.together(bare))
    candidates = []
    for squared, other in ((sines, cosines), (cosines, sines)):
        rules = [(squared[a], 1 - other[a] ** 2) for a in angles]
        parts = [_squares_reduced(part, rules) for part in (numerator, denominator)]
        if None in parts:
            return expression
        if parts != [sp.expand(numerator), sp.expand(denominator)]:
            candidates.append((parts[0] / parts[1]).xreplace(back))
    # Without a square to reduce, the result would only be multiplied out. Of two
    # equally short, the one with fewer terms: `-r*SIN(t)^2`, not `r*COS(t)^2 - r`.
    return (
        min(candidates, key=lambda c: (sp.count_ops(c), len(sp.Add.make_args(c))))
        if candidates
        else expression
    )


def _squares_reduced(
    polynomial: sp.Basic, rules: list[tuple[sp.Basic, sp.Basic]]
) -> sp.Basic | None:
    """`polynomial` multiplied out, with each `symbol^2` replaced by its value until
    every symbol is at most linear in each term; None if too large."""
    polynomial = sp.expand(polynomial)
    if len(sp.Add.make_args(polynomial)) > _PYTHAGOREAN_TERMS:
        return None
    for symbol, square in rules:
        if not polynomial.has(symbol):
            continue
        polynomial = sp.expand(
            polynomial.replace(
                lambda e, s=symbol: e.is_Pow and e.base == s and e.exp.is_Integer
                and e.exp > 1,
                lambda e, s=symbol, q=square: s ** (e.exp % 2) * q ** (e.exp // 2),
            )
        )
        if len(sp.Add.make_args(polynomial)) > _PYTHAGOREAN_TERMS:
            return None
    return polynomial


#: The largest expression `_pythagorean` multiplies out, in operations, and the most
#: terms it lets the product reach.
_PYTHAGOREAN = 400
_PYTHAGOREAN_TERMS = 2000


def _multiple_angles(expression: sp.Basic) -> sp.Basic:
    """Reduce sines and cosines of integer multiples of one angle together.

    `trigsimp` rewrites each term of a sum separately, so terms that cancel only
    together are left half done: `SIN(x)^6 + COS(x)^6 + 3*SIN(x)^2*COS(x)^2` is 1, but
    `trigsimp` stops at rewriting the last term as `3/8 - 3*COS(4*x)/8`. Nor does it
    cancel `SIN(3*x)/SIN(x)`, which needs both calls over the same angle.

    Over the single angle, a polynomial in sine and cosine has unique forms: a sum of
    sines and cosines of multiples (as `trigsimp` writes `SIN(x)^2*COS(x)^2`), or a
    polynomial in just one of the two functions. The shortest is chosen, preferring the
    sum of multiples on ties, so `SIN(3*x)/SIN(x)` is `2*COS(2*x) + 1`.
    """
    angle = _whole_angle(expression)
    if angle is None:
        return expression
    single = sp.cancel(sp.expand_trig(expression))
    sine, cosine = sp.sin(angle), sp.cos(angle)
    if _without_cancellation(expression, single, angle):
        return expression
    candidates = []
    # A quotient may cancel further after rewriting squares of one function in the
    # other: `SIN(x)^3/(COS(x)^2 - 1)` is `-SIN(x)`.
    for form in (
        single,
        sp.cancel(sp.expand(TR5(single, max=_DEGREE))),
        sp.cancel(sp.expand(TR6(single, max=_DEGREE))),
    ):
        if not _trigonometric_polynomial(form, sine, cosine):
            candidates.append(form)
            continue
        squares = sp.expand(form)
        candidates += [
            _sum_of_multiples(squares),
            sp.expand(TR5(squares, max=_DEGREE)),
            sp.expand(TR6(squares, max=_DEGREE)),
        ]
    return min(candidates, key=sp.count_ops)


def _without_cancellation(
    expression: sp.Basic, single: sp.Basic, angle: sp.Basic
) -> bool:
    """Whether `expression`, a sum of sines and cosines of multiples of `angle` with
    `single` its form over the single angle, has nothing that cancels.

    Section 6.3's Auto applies only the transformations that clearly yield a
    cancellation. A polynomial in the calls is taken to cancel only if its sum of
    multiples, which is unique, has fewer terms than it: `COS(2*x) + COS(4*x)/4` and
    `SIN(2*x) + SIN(4*x)/2` stay as written, rather than becoming `2*COS(x)^4 - 3/4`
    and `4*SIN(x)*COS(x)^3`, while `SIN(x)^6 + COS(x)^6 + 3*SIN(x)^2*COS(x)^2` is 1.
    A quotient with calls in its denominator is left to `_cancelled`.
    """
    if _called_denominator(expression):
        return False
    if not _trigonometric_polynomial(single, sp.sin(angle), sp.cos(angle)):
        return False
    multiples = _sum_of_multiples(sp.expand(single))
    terms = sp.Add.make_args(sp.expand(expression))
    return len(sp.Add.make_args(multiples)) >= len(terms)


def _whole_angle(expression: sp.Basic) -> sp.Basic | None:
    """The angle every sine and cosine in `expression` is an integer multiple of.

    None unless at least two different multiples occur (otherwise `trigsimp` suffices),
    if other trigonometric functions appear, or if the expression is too large.
    """
    calls = expression.atoms(TrigonometricFunction)
    if not calls or any(not isinstance(call, (sp.sin, sp.cos)) for call in calls):
        return None
    angles, multiples = set(), set()
    for call in calls:
        multiple, angle = call.args[0].as_coeff_Mul()
        if not multiple.is_Integer or abs(multiple) > _MULTIPLE_ANGLE:
            return None
        angles.add(angle)
        multiples.add(abs(multiple))
    # A power of a call multiplies its degree in the single angle.
    for power in expression.atoms(sp.Pow):
        if isinstance(power.base, (sp.sin, sp.cos)):
            multiple = power.base.args[0].as_coeff_Mul()[0]
            if abs(power.exp * multiple) > _MULTIPLE_ANGLE:
                return None
    if len(angles) != 1 or len(multiples) < 2:
        return None
    if sp.count_ops(expression) > _MULTIPLE_OPERATIONS:
        return None
    return angles.pop()


def _trigonometric_polynomial(
    expression: sp.Basic, sine: sp.Basic, cosine: sp.Basic
) -> bool:
    """Whether `expression` is a polynomial in this sine and cosine."""
    s, c = sp.Dummy(), sp.Dummy()
    bare = expression.xreplace({sine: s, cosine: c})
    return bool(bare.is_polynomial(s, c)) and not bare.has(TrigonometricFunction)


def _sum_of_multiples(polynomial: sp.Basic) -> sp.Basic:
    """A polynomial in sines and cosines as a sum of calls of multiple angles.

    Each `TR8` round turns products into sums but may leave new squares, so it repeats
    until stable; the degree bounds the number of rounds.
    """
    for _ in range(2 * _MULTIPLE_ANGLE):
        written = sp.expand(TR8(polynomial))
        if written == polynomial:
            break
        polynomial = written
    return polynomial


def _nonnegatively(rewrite: Rewrite) -> Rewrite:
    """Run `rewrite` with every nonnegative variable treated as positive.

    Section 6.2 states the logarithm rules for nonnegative arguments, but the logarithm
    rules (see `_logarithm_sums`) require `is_positive`, skipping a variable declared
    `[0, inf)`. The only difference is zero, where both sides of every rule are the same
    infinity, so the manual's condition is safe.

    Only declared variables are affected; for an undeclared `x`, `LN(x^2 - x) - LN(x)`
    stays as is.
    """

    def run(expression: sp.Basic, **settings: object) -> sp.Basic:
        standing = {
            symbol: sp.Dummy(symbol.name, **{**symbol.assumptions0, "positive": True})
            for symbol in expression.free_symbols
            if isinstance(symbol, sp.Symbol) and symbol.is_nonnegative
            if not symbol.is_positive
        }
        if not standing:
            return rewrite(expression, **settings)
        back = {dummy: symbol for symbol, dummy in standing.items()}
        return rewrite(expression.xreplace(standing), **settings).xreplace(back)

    return run


def _known(expression: sp.Basic) -> dict[str, bool]:
    """What is known of `expression`'s value, as assumptions for a symbol standing for
    it: definitions such as `STEP(x)` as `SIGN(x)/2 + 1/2` hold only for real `x`."""
    facts = ("positive", "negative", "zero", "nonnegative", "nonpositive", "nonzero")
    known = {"integer": True} if expression.is_integer else {}
    if expression.is_extended_real:
        known["real" if expression.is_finite else "extended_real"] = True
    for fact in facts:
        if getattr(expression, f"is_{fact}"):
            known[fact] = True
            break
    return known


#: The most terms a part may have, multiplied out, to be paired with its conjugate, and
#: the most such parts, logarithms in a sum or factors in a product, among which pairs
#: are sought. The conjugates this is for have two or three terms, as `SQRT(q^2 + 1) +
#: q` and `2*SQRT(q^2 + 1) - 2*q`, and come two or three together; expanding the
#: products of all pairs of many or large parts, as in a sum of logarithms of
#: polynomials, would take seconds.
_CONJUGATE_TERMS = 6
_CONJUGATE_LOGARITHMS = 8


def _conjugate_candidate(part: sp.Basic) -> bool:
    """Whether `part` could multiply with a conjugate to a number, or to fewer roots: a
    sum or a non-number, of at most `_CONJUGATE_TERMS` terms multiplied out, with a
    root or a reciprocal in it (two polynomials multiply to a number only if both are
    numbers). The tests are cheap, and nothing is multiplied out."""

    def terms(part: sp.Basic) -> int:
        """How many terms `part` has multiplied out, at most."""
        if part.is_Add:
            return len(part.args)
        if part.is_Mul:
            return prod(terms(factor) for factor in part.args)
        if part.is_Pow and part.exp.is_Integer and part.exp > 0:
            return terms(part.base) ** int(part.exp)
        return 1

    return (
        (part.is_Add or not part.is_number)
        and terms(part) <= _CONJUGATE_TERMS
        and any(
            not (power.exp.is_Integer and power.exp > 0)
            and (not power.exp.is_Integer or not power.base.is_number)
            for power in part.atoms(sp.Pow)
        )
    )


#: A multiplicity and a part, of a logarithm in a sum or a power in a product.
_Part = tuple[sp.Basic, sp.Basic]


def _conjugates_paired(
    standing: dict[int, _Part],
    accepted: Callable[[sp.Basic, _Part, _Part], bool | None],
    larger_stays: bool = False,
) -> list[_Part]:
    """The conjugates among `standing`, which maps places to a multiplicity and a part,
    taken together: where parts `u` and `v` multiply to `c`, `m` of `u` and `n` of `v`
    are `m - n` of `u` and `n` of `c`, for the `c` that `accepted` takes given the two.
    Of the two the part with fewer terms written with a minus stays, or with
    `larger_stays` the one of larger multiplicity, and then fewer minuses.

    Returns the `n` and `c` of each pair taken, and leaves the survivors in `standing`,
    each with its multiplicity so far: a survivor may take in another partner, passed
    over before, so pairs are sought again until none is left. Only parts of the same
    variables are tried, nothing among more than `_CONJUGATE_LOGARITHMS` parts, and
    each product is multiplied out once within a budget of work.
    """
    if not 2 <= len(standing) <= _CONJUGATE_LOGARITHMS:
        return []

    def rank(part: _Part) -> tuple[sp.Basic, int]:
        multiplicity, base = part
        minuses = sum(t.could_extract_minus_sign() for t in sp.Add.make_args(base))
        return (-multiplicity if larger_stays else sp.S.Zero, minuses)

    products: dict[tuple[sp.Basic, sp.Basic], sp.Basic | None] = {}

    def pair() -> tuple[int, int, sp.Basic] | None:
        for first, second in combinations(list(standing), 2):
            u, v = standing[first][1], standing[second][1]
            if u.free_symbols != v.free_symbols:
                continue
            if (u, v) not in products:
                products[u, v] = budget.within(budget.PAIRED, lambda: sp.expand(u * v))
            product = products[u, v]
            parts = standing[first], standing[second]
            if product is not None and accepted(product, *parts):
                return first, second, product
        return None

    numbers = []
    while (found := pair()) is not None:
        first, second, product = found
        (m, u), (n, v) = standing[first], standing[second]
        if rank((n, v)) < rank((m, u)):
            (m, u), (n, v) = (n, v), (m, u)
        standing[first] = (m - n, u)
        del standing[second]
        numbers.append((n, product))
    return numbers


#: The largest integer power of a number the split multiplies out (see
#: `_Logarithms._taken`). The conjugates of the logarithm rules are taken to small
#: powers; a larger power stays, a base of its own.
_NUMBER_POWER = 8

#: The largest sum in a logarithm's argument, by operation count, that the split
#: factors or puts over one denominator (see `_Logarithms._sum_taken`).
_LOG_FACTORED = 60


def _one_quotient(total: sp.Add) -> sp.Basic:
    """A sum of quotients as one quotient, where that is not longer but for a sign: `(y
    - 2)/(x + 1) + 1` is `(x + y - 1)/(x + 1)`; otherwise `total`."""
    if (
        sp.count_ops(total) > _LOG_FACTORED
        or not total.is_rational_function()
        or all(sp.fraction(term)[1].is_number for term in total.args)
    ):
        return total
    quotient = sp.factor(sp.together(total))
    # A sign taken out in front is no longer form: `(y - 2)/(x + 1) - 1` is
    # `-(x - y + 3)/(x + 1)`.
    sign = 1 if quotient.could_extract_minus_sign() else 0
    return total if sp.count_ops(quotient) > sp.count_ops(total) + sign else quotient


def _content(total: sp.Add) -> tuple[sp.Rational, sp.Basic]:
    """`(c, s)` where `total` is `c*s` for the positive rational `c` its terms'
    coefficients share, as `2*x + 2` is `2*(x + 1)`. Only the top level counts: the
    terms themselves stay as written."""
    coefficients = [term.as_coeff_Mul()[0] for term in total.args]
    if not all(coefficient.is_Rational for coefficient in coefficients):
        return sp.S.One, total
    content = sp.Rational(
        gcd(*(int(c.p) for c in coefficients)), lcm(*(int(c.q) for c in coefficients))
    )
    if content == 1:
        return content, total
    return content, sp.Add(*(term / content for term in total.args))


def _number_powers(expression: sp.Basic) -> sp.Basic:
    """`expression` with each power of a sum of numbers, to a whole exponent of at most
    `_NUMBER_POWER`, multiplied out, as the normal form writes it: `(SQRT(3) +
    SQRT(2))^2` is `2*SQRT(6) + 5`."""
    return expression.replace(
        lambda e: e.is_Pow
        and e.base.is_Add
        and e.exp.is_Integer
        and abs(e.exp) <= _NUMBER_POWER
        and not e.base.free_symbols,
        lambda e: sp.expand(e),
    )


def _polynomial_factors(total: sp.Add, degree: int) -> tuple[sp.Basic, list] | None:
    """`factor_list` of a polynomial sum of at least `degree` and at most
    `_LOG_FACTORED` operations, or None."""
    if not total.is_polynomial() or sp.count_ops(total) > _LOG_FACTORED:
        return None
    try:
        if sp.Poly(total).total_degree() < degree:
            return None
        return sp.factor_list(total)
    except sp.PolynomialError:
        return None


#: What the logarithm rules make of a sum: the logarithms of arguments of unknown sign,
#: and those of positive bases, each with its coefficient, those of positive rationals,
#: and the terms the split took out of the logarithms.
class _Logarithms:
    """The logarithms of a sum taken apart (see `_logarithm_sums`): `unknown` maps an
    argument of unknown sign to its coefficient, `positive` a positive base to its
    coefficient, `numbers` a positive rational to its coefficient, and `others` holds
    the terms taken out of an argument, as `u` of `#e^u`."""

    def __init__(self, collect: bool, whatever: bool = False) -> None:
        self.unknown: dict[sp.Basic, sp.Basic] = {}
        self.positive: dict[sp.Basic, sp.Basic] = {}
        self.numbers: dict[sp.Basic, sp.Basic] = {}
        self.others: list[sp.Basic] = []
        self.collect = collect
        self.whatever = whatever

    def split(self, argument: sp.Basic, coefficient: sp.Basic) -> None:
        """Take `coefficient*LN(argument)` apart: every factor proved positive comes
        out, as a positive base or a rational, and what is left is one argument of
        unknown sign. For a positive `p`, `LN(p^e*u)` is `e*LN(p) + LN(u)` whatever `u`
        is, since multiplying by a positive number keeps the argument of `u`."""
        rest = self._taken(argument, coefficient)
        if rest == 1:
            return
        if rest.is_number:
            self.others.append(coefficient * sp.log(rest))
            return
        if _proved_positive(rest):
            self._positive(rest, coefficient)
            return
        # One entry for the forms the spelling moves between: a power comes out as it
        # takes it out (see `_extracted_power`), `LN(SQRT(x))` being `LN(x)/2`, and an
        # argument with bars is the square they come from, so that `LN(x^6)` and
        # `6*LN(ABS(x))` are `3*LN(x^2)`, and `LN(2*x^2)` stays one logarithm.
        extracted = _extracted_power(sp.log(rest), self.whatever)
        if extracted is not None and (found := _logarithm_term(extracted)) is not None:
            if found[0] == 1 and small_rational(found[1]):
                rest, coefficient = found[2], coefficient * found[1]
        bars = rest.atoms(sp.Abs)
        # Not the bars of a sum, whose square the normal form would multiply out.
        if bars and rest.is_nonnegative and not any(bar.has(sp.Add) for bar in bars):
            rest, coefficient = rest**2, coefficient / 2
        _add(self.unknown, rest, coefficient)

    def _positive(self, base: sp.Basic, coefficient: sp.Basic) -> None:
        if base.is_Rational:
            _add(self.numbers, base, coefficient)
            return
        if base.is_Add:
            content, base = _content(base)
            if content != 1:
                _add(self.numbers, content, coefficient)
        _add(self.positive, base, coefficient)

    def _taken(self, part: sp.Basic, scale: sp.Basic) -> sp.Basic:
        """`part` without its positive factors, which are recorded with `scale`."""
        if part.is_Rational:
            if part > 0:
                _add(self.numbers, part, scale)
                return sp.S.One
            if part.is_negative:
                _add(self.numbers, -part, scale)
                return sp.S.NegativeOne
            return part
        if part.is_Mul:
            return sp.Mul(*(self._taken(factor, scale) for factor in part.args))
        if part.is_Pow and (expanded := _number_powers(part)) != part:
            return self._taken(expanded, scale)
        if part.is_Pow and part.exp.is_Rational:
            # `(p*u)^e` is `p^e*u^e` for a positive `p`, whatever `e` and `u` are.
            base, exponent = part.args
            return self._taken(base, scale * exponent) ** exponent
        if (
            isinstance(part, sp.exp)
            and not self.collect
            and part.args[0].is_extended_real
        ):
            self.others.append(scale * part.args[0])
            return sp.S.One
        if part.is_Add:
            return self._sum_taken(part, scale)
        if _proved_positive(part):
            self._positive(part, scale)
            return sp.S.One
        return part

    def _sum_taken(self, total: sp.Add, scale: sp.Basic) -> sp.Basic:
        """`_taken` of a sum: its numeric content comes out, and a sum of quotients is
        written as one quotient where that is no longer (see `_one_quotient`). A
        positive sum is then a base, factored where it has a repeated factor: `x^4 +
        2*x^2 + 1` is `(x^2 + 1)^2`. A sum of unknown sign is written as the product its
        terms' common factors make, or factored, where that takes a positive factor
        out or makes it a power: `x*y^2 + x` is `x*(y^2 + 1)`, whose second factor comes
        out, `x^2 + 2*x + 1` is `(x + 1)^2`, while `x^2 - x` stays. A power that is
        left comes out as the spelling takes it out (see `split`). A polynomial larger
        than `_LOG_FACTORED`, or linear, isn't factored.

        A term over a conjugate that multiplies with its partner to a rational is
        written over that rational, as the identities rationalize it wherever its
        neighbors make the whole shorter for it: `t^2 - 4/(SQRT(a^2 + 1) + a)` is
        `t^2 - 4*SQRT(a^2 + 1) + 4*a`."""
        over = total.replace(
            lambda e: e.is_Pow and e.exp == -1 and _conjugate(e.base) is not None,
            lambda e: _conjugate(e.base)[0] / _conjugate(e.base)[1],
        )
        if over != total:
            total = sp.expand(over, power_base=False, power_exp=False, log=False)
            if not total.is_Add:
                return self._taken(total, scale)
        # In the normal form, as the answer will have it: a sum the rewrites leave as
        # `x + (a^2 + a*b)/(2*a)` has the content of `x + a`.
        if any(
            factor.as_base_exp()[0].is_Add and factor.as_base_exp()[1].is_Integer
            for term in total.args
            for factor in sp.Mul.make_args(term)
        ):
            total = normal_form(total, ORDER_LIST, over_numbers=False)
            if not total.is_Add:
                return self._taken(total, scale)
        if total.is_negative:
            return -self._taken(-total, scale)
        content, primitive = _content(total)
        if content != 1:
            _add(self.numbers, content, scale)
        quotient = _one_quotient(primitive)
        if not quotient.is_Add:
            return self._taken(quotient, scale)
        positive = _proved_positive(primitive)
        # A positive polynomial with a repeated factor has a degree of 4 at least.
        factors = _polynomial_factors(primitive, 4 if positive else 2)
        repeated = factors is not None and any(power > 1 for _, power in factors[1])
        if positive:
            if repeated and all(_proved_positive(factor) for factor, _ in factors[1]):
                for factor, power in factors[1]:
                    self._positive(factor, scale * power)
            else:
                _add(self.positive, primitive, scale)
            return sp.S.One
        writings = [sp.factor_terms(primitive)]
        # A polynomial that is a power is written as one, as the spelling takes it.
        whole = factors is not None and gcd(*(power for _, power in factors[1])) > 1
        if factors is not None:
            number, found = factors
            writings.append(number * sp.Mul(*(factor**power for factor, power in found)))
        for written in writings:
            if written.is_Add:
                continue
            saved = (dict(self.positive), dict(self.numbers), list(self.others))
            rest = self._taken(written, scale)
            if self.positive != saved[0] or (written is writings[-1] and whole):
                return rest
            self.positive, self.numbers, self.others = saved
        return primitive

    def conjugates_paired(self) -> None:
        """Positive bases that are conjugates taken together: where `u*v` is `c`,
        `m*LN(u) + n*LN(v)` is `(m - n)*LN(u) + n*LN(c)` (see `_conjugates_paired`),
        and `c`, positive, is split in turn. A product may be a positive number, or,
        where both have roots, any expression free of them: `(SQRT(q^2 + 2) +
        1)*(SQRT(q^2 + 2) - 1)` is `q^2 + 1`. Then a base left alone whose conjugate
        has fewer terms written with a minus, and multiplies with it to 1, is written
        over it: `LN(SQRT(q^2 + 1) - q)` is `-LN(SQRT(q^2 + 1) + q)`."""
        bases = sorted(
            (
                base
                for base, coefficient in self.positive.items()
                if coefficient != 0 and _conjugate_candidate(base)
            ),
            key=sp.default_sort_key,
        )

        def accepted(product: sp.Basic, first: _Part, second: _Part) -> bool:
            if product.is_number:
                return product.is_Rational
            return (
                not _radicals(product)
                and bool(_radicals(first[1]))
                and bool(_radicals(second[1]))
            )

        standing = {place: (self.positive[base], base) for place, base in enumerate(bases)}
        products = _conjugates_paired(standing, accepted)
        if products:
            for base in bases:
                del self.positive[base]
            for coefficient, base in standing.values():
                _add(self.positive, base, coefficient)
            for coefficient, product in products:
                rest = self._taken(product, coefficient)
                if rest != 1:
                    self._positive(rest, coefficient)
        for base in sorted(self.positive, key=sp.default_sort_key):
            coefficient = self.positive[base]
            partner = _conjugate(base) if coefficient != 0 else None
            if partner is not None and partner[1] == 1 and _minuses(partner[0]) < _minuses(
                base
            ):
                del self.positive[base]
                _add(self.positive, partner[0], -coefficient)

    def entries(self) -> int:
        """How many logarithms these are at most, joined or not: one alone has nothing
        to be joined with."""
        found = sum(c != 0 for c in (*self.unknown.values(), *self.positive.values()))
        return found + any(k != 0 and r != 1 for r, k in self.numbers.items())

    def number(self) -> tuple[sp.Rational, sp.Rational] | None:
        """The logarithms of rationals as one, `k*LN(b)` for a `b` that isn't a
        perfect power, which writes their sum one way only, or None where the power
        that joins them would be too large (see `small_power`)."""
        numbers = [(r, k) for r, k in self.numbers.items() if k != 0 and r != 1]
        if not numbers:
            return sp.S.Zero, sp.S.One
        if not all(k.is_Rational for _, k in numbers):
            return None
        q = lcm(*(int(k.q) for _, k in numbers))
        if not all(small_power(r, k * q) for r, k in numbers):
            return None
        value = sp.Mul(*(r ** (k * q) for r, k in numbers))
        if value == 1:
            return sp.S.Zero, sp.S.One
        base, exponent = sp.perfect_power(value) or (value, 1)
        return sp.Rational(exponent, q), sp.sympify(base)


def _proved_positive(expression: sp.Basic) -> bool:
    """Whether `expression` is proved positive: by the engine's proofs, or as a sum
    whose numbers add up to a positive number and whose other terms are nonnegative, as
    `q^2 + SQRT(5) - 2`."""
    if expression.is_positive:
        return True
    if not expression.is_Add:
        return False
    numbers, others = sp.sift(expression.args, lambda term: term.is_number, binary=True)
    return (
        bool(numbers)
        and sp.Add(*numbers).is_positive is True
        and sp.Add(*others).is_nonnegative is True
    )


def _add(entries: dict[sp.Basic, sp.Basic], key: sp.Basic, amount: sp.Basic) -> None:
    entries[key] = entries.get(key, sp.S.Zero) + amount


def _minuses(total: sp.Basic) -> int:
    """How many terms of `total` are written with a minus."""
    return sum(term.could_extract_minus_sign() for term in sp.Add.make_args(total))


def _conjugate(base: sp.Basic) -> tuple[sp.Basic, sp.Rational] | None:
    """`(v, c)` where `base`, a positive sum of two terms with a root, and `v`, the
    sum with one of its signs changed, multiply to a positive rational `c`."""
    if not (base.is_Add and len(base.args) == 2 and _radicals(base)):
        return None
    first, second = base.args
    product = budget.within(budget.PAIRED, lambda: sp.expand(first**2 - second**2))
    if product is None or not product.is_Rational or product == 0:
        return None
    if product > 0:
        return first - second, product
    return second - first, -product


def _degree(argument: sp.Basic) -> int:
    try:
        return sp.Poly(argument, *argument.free_symbols).total_degree()
    except Exception:
        return 0


def _logarithm_term(term: sp.Basic) -> tuple[sp.Basic, sp.Rational, sp.Basic] | None:
    """`(f, k, a)` where `term` is `k*f*LN(a)` for a rational `k`, an `f` free of
    logarithms and an `a` free of decimals, or None."""
    coefficient, rest = term.as_coeff_Mul()
    if not coefficient.is_Rational:
        return None
    factors = sp.Mul.make_args(rest)
    logs = [factor for factor in factors if isinstance(factor, sp.log)]
    # An approximation is no number to take apart exactly.
    if len(logs) != 1 or len(logs[0].args) != 1 or logs[0].has(sp.Float):
        return None
    cofactor = sp.Mul(*(factor for factor in factors if factor is not logs[0]))
    if cofactor.has(sp.log):
        return None
    return cofactor, coefficient, logs[0].args[0]


def _logarithm_sums(direction: Direction) -> Rewrite:
    """The logarithm rules of a direction: each sum's logarithms split, collected and
    joined again, so that the answer is a function of what the logarithms add up to and
    not of how the sum was written, and a second Simplify leaves it as it is.

    *Split.* Every factor of an argument proved positive comes out of it (see
    `_Logarithms.split`): `LN(2*x*SQRT(q^2 + 1))` is `LN(x) + LN(2) + LN(q^2 + 1)/2`.
    What is left of an argument has unknown sign.

    *Collect.* The coefficients of one base are added up, positive conjugates are taken
    together (see `_Logarithms.conjugates_paired`), and the logarithms of rationals are
    one, `k*LN(b)` with `b` no perfect power, so `3*LN(3)` and `3*LN(9)/2` are one entry.

    *Join.* As the direction says (see `_rejoined`): Auto and Collect give each
    logarithm of an argument of unknown sign the positive bases that fit, and join the
    rest among themselves; Expand joins nothing. Logarithms of two arguments of unknown
    sign are never added into one, since their principal values need not add up. A
    join is kept only where its argument, written as Simplify will write it, splits
    back into what was joined (see `_JoinCheck`), so that the next Simplify collects
    the same logarithms.

    Terms that are a logarithm times one same factor free of logarithms are taken
    together: `x*LN(2) + x*LN(3)` is `x*LN(6)`, while `LN(3)*x + LN(5)` stays. A
    logarithm standing alone, not in a sum, is a sum of one term: `LN(8/(SQRT(q^2 + 4)
    + q)^(5/2))` is `3*LN(2) - 5*LN(SQRT(q^2 + 4) + q)/2`. A coefficient must be a
    small rational multiple of the content (see `small_rational`), or the term is left
    as it is.

    Where the rules before left the numbers decides nothing: a number times a sum is
    multiplied out, as sympy builds it, and a sum is taken with the rational that
    multiplies it (see `_multiplied_into_sums`). So `3*(a + LN(x)) + LN(y)` is one sum
    of logarithms, and `t*(LN(x) + 2*LN(y))/2` is collected as `t*(LN(x)/2 + LN(y))`,
    which matters to Collect, as it takes coefficients into arguments.

    Branch Any takes powers out as its spelling does. Under Approximate the logarithms
    of numbers stay as they are: Derive approximates them as it goes, so they are never
    combined, and `#e^(t*(LN(5) - LN(2))/3)` is `#e^(0.305430*t)`, not a power of 5/2.
    """

    collect = direction is Direction.COLLECT
    joining = _JOINING[direction]

    def run(expression: sp.Basic, context: Context) -> sp.Basic:
        if not expression.has(sp.log):
            return expression
        whatever = context.branch is Branch.ANY
        check = _JoinCheck(collect, whatever, context)

        def normal(terms: Sequence[sp.Basic], given: sp.Basic) -> sp.Basic:
            groups: dict[sp.Basic, list[tuple[sp.Rational, sp.Basic]]] = {}
            others: list[sp.Basic] = []
            for term in terms:
                found = _logarithm_term(term)
                if found is None:
                    others.append(term)
                else:
                    cofactor, coefficient, argument = found
                    groups.setdefault(cofactor, []).append((coefficient, argument))
            if not groups:
                return given
            written = []
            for cofactor, logs in groups.items():
                if len(logs) == 1 and logs[0][1].is_Symbol and not collect:
                    written.append(cofactor * logs[0][0] * sp.log(logs[0][1]))
                    continue
                content = _rational_content([coefficient for coefficient, _ in logs])
                small = [small_rational(coefficient / content) for coefficient, _ in logs]
                others.extend(
                    cofactor * coefficient * sp.log(argument)
                    for (coefficient, argument), kept in zip(logs, small)
                    if not kept
                )
                logs = [entry for entry, kept in zip(logs, small) if kept]
                if not logs:
                    continue
                sum_ = _Logarithms(collect, whatever)
                for coefficient, argument in logs:
                    if argument.is_zero or argument.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                        sum_.others.append(coefficient * sp.log(argument))
                    else:
                        sum_.split(argument, coefficient)
                sum_.conjugates_paired()
                if sum_.entries() > 1:
                    check.finished(sum_)
                parts = _rejoined(sum_, joining, check)
                written.extend(cofactor * part for part in parts)
            return sp.Add(*others, *written)

        def walked(node: sp.Basic, in_sum: bool) -> sp.Basic:
            """`node` with its sums of logarithms written in normal form, and itself
            too if it is a logarithmic term outside a sum: inside one, the sum takes
            it."""
            if node.is_Atom or not node.has(sp.log):
                return node
            if isinstance(node, sp.log):
                if len(node.args) != 1:
                    return node
                argument = walked(node.args[0], False)
                if argument is not node.args[0]:
                    node = sp.log(argument)
                if in_sum or not isinstance(node, sp.log):
                    return node
                return normal([node], node)
            node = _multiplied_into_sums(node)
            term = node.is_Mul and _logarithm_term(node) is not None
            arguments = [walked(argument, node.is_Add or term) for argument in node.args]
            if any(new is not old for new, old in zip(arguments, node.args)):
                node = node.func(*arguments)
            if node.is_Add:
                return normal(node.args, node)
            if not in_sum and node.is_Mul and _logarithm_term(node) is not None:
                return normal([node], node)
            return node

        held = {}
        if context.precision is Precision.APPROXIMATE:
            held = {
                log: sp.Dummy(real=True)
                for log in sp.ordered(expression.atoms(sp.log))
                if log.args[0].is_number
            }
        if not held:
            return walked(expression, False)
        back = {dummy: log for log, dummy in held.items()}
        return walked(expression.xreplace(held), False).xreplace(back)

    return run


def _multiplied_into_sums(node: sp.Basic) -> sp.Basic:
    """`node` with the rational that multiplies a sum holding a logarithm multiplied
    into it, or `node` itself. In a sum, a term that is a rational times a sum gives
    the sum's terms to it, as sympy builds such a product: `LN(y) + 3*(a + LN(x))` has
    the terms `3*a` and `3*LN(x)`. In a product, the rational coefficient goes into its
    one factor holding a logarithm, where that is a sum, as the normal form writes it:
    `t*(LN(x) + 2*LN(y))/2` is `t*(LN(x)/2 + LN(y))`."""
    if node.is_Mul:
        coefficient, rest = node.as_coeff_Mul()
        if not coefficient.is_Rational or coefficient == 1:
            return node
        factors = sp.Mul.make_args(rest)
        holding = [factor for factor in factors if factor.has(sp.log)]
        if len(holding) != 1 or not holding[0].is_Add:
            return node
        spread = sp.Add(*(coefficient * term for term in holding[0].args))
        return sp.Mul(*(spread if factor is holding[0] else factor for factor in factors))
    if not node.is_Add:
        return node
    terms, changed = [], False
    for term in node.args:
        coefficient, rest = term.as_coeff_Mul()
        if (
            coefficient.is_Rational
            and coefficient != 1
            and rest.is_Add
            and rest.has(sp.log)
        ):
            terms.extend(coefficient * part for part in rest.args)
            changed = True
        else:
            terms.append(term)
    return sp.Add(*terms) if changed else node


class _Joining(NamedTuple):
    """How a direction joins the logarithms the split left (see `_rejoined`):
    `joins` is off for Expand, which joins nothing, and `fractions` is on for Collect,
    which takes any rational power into an argument, where Auto takes whole ones."""

    joins: bool
    fractions: bool


_JOINING = {
    Direction.AUTO: _Joining(joins=True, fractions=False),
    Direction.COLLECT: _Joining(joins=True, fractions=True),
    Direction.EXPAND: _Joining(joins=False, fractions=False),
}


class _JoinCheck:
    """The logarithms the next Simplify collects from one this one writes, to keep a
    join only where they are what was joined.

    A logarithm is written in normal form, and the next Simplify applies the identities
    and the other directions to it before it splits the logarithms again (see
    `_rewritten`); `again` takes it the same way. A collection is first finished (see
    `finished`): each logarithm's own argument is taken so, until the split gives back
    what it holds, so that the logarithms left apart are final. A join is then kept
    where its argument splits back into exactly what it took (see `kept`). Otherwise, as
    where a positive root multiplied into a sum is multiplied out, or a quotient by a
    conjugate is rationalized, the logarithms stay apart, and the next Simplify
    collects what this one did and writes it the same way. Each argument is taken once,
    within `budget.JOINED`; one that runs out is kept apart.
    """

    def __init__(self, collect: bool, whatever: bool, context: Context) -> None:
        self.collect = collect
        self.whatever = whatever
        self.context = context
        self.seen: dict[tuple[sp.Basic, sp.Basic], _Logarithms | None] = {}

    def pieces(self) -> _Logarithms:
        """An empty collection, to fill with what a join takes."""
        return _Logarithms(self.collect, self.whatever)

    def again(self, argument: sp.Basic, coefficient: sp.Basic) -> _Logarithms | None:
        """What the next Simplify collects from `coefficient*LN(argument)`, or None
        where that takes too much work or doesn't read back exactly."""
        key = (argument, coefficient)
        if key not in self.seen:

            def split() -> _Logarithms | None:
                if _inert(argument):
                    taken = sp.log(argument)
                else:
                    order = self.context.order
                    written = normal_form(argument, order, over_numbers=False)
                    read = _read_back(sp.log(written), self.context)
                    if read is None:
                        return None
                    taken = _rewritten(read, self.context, logarithms=False)
                found = self.pieces()
                for term in sp.Add.make_args(taken):
                    parts = _logarithm_term(term)
                    if parts is not None and parts[0] == 1:
                        found.split(parts[2], coefficient * parts[1])
                    elif term != 0:
                        # What is no logarithm any more, as `LN(#e^a)` is `a`.
                        found.others.append(coefficient * term)
                found.conjugates_paired()
                return found

            self.seen[key] = budget.within(budget.JOINED, split)
        return self.seen[key]

    def kept(
        self, argument: sp.Basic, coefficient: sp.Basic, joined: _Logarithms
    ) -> bool:
        """Whether `coefficient*LN(argument)` splits back into the logarithms
        `joined`."""
        found = self.again(argument, coefficient)
        return found is not None and _collection(found) == _collection(joined)

    def finished(self, sum_: _Logarithms) -> None:
        """`sum_` with each argument the next Simplify would split otherwise replaced
        by what it splits into, `_REFINISHED` times at most: `LN(q^2 + 1/(SQRT(5) +
        2))` is `LN(q^2 + SQRT(5) - 2)` once the identities rationalize it."""
        for _ in range(_REFINISHED):
            changed = False
            for entries, unknown in ((sum_.unknown, True), (sum_.positive, False)):
                for part, coefficient in list(entries.items()):
                    if coefficient == 0 or part not in entries:
                        continue
                    alone = self.pieces()
                    (alone.unknown if unknown else alone.positive)[part] = sp.S.One
                    found = self.again(part, sp.S.One)
                    if found is None or _collection(found) == _collection(alone):
                        continue
                    del entries[part]
                    for mine, theirs in (
                        (sum_.unknown, found.unknown),
                        (sum_.positive, found.positive),
                        (sum_.numbers, found.numbers),
                    ):
                        for key, amount in theirs.items():
                            _add(mine, key, coefficient * amount)
                    sum_.others.extend(coefficient * other for other in found.others)
                    changed = True
            if not changed:
                return
            sum_.conjugates_paired()


#: How many times `_JoinCheck.finished` takes the arguments of a collection again: a
#: second round is for an argument whose pieces are rewritten in turn.
_REFINISHED = 2


def _inert(argument: sp.Basic) -> bool:
    """Whether `argument` is a product of variables to whole powers and a rational,
    which nothing rewrites, so that its split needs no check."""
    return all(
        factor.is_Rational
        or factor.as_base_exp()[0].is_Symbol and factor.as_base_exp()[1].is_Integer
        for factor in sp.Mul.make_args(argument)
    )


def _read_back(expression: sp.Basic, context: Context) -> sp.Basic | None:
    """`expression` as the next Simplify reads it back from the answer: written as a
    worksheet entry and read again, which multiplies a number into a sum, as in
    `LN(32*t^3/(135*(2*t^2 + 1)))`, whose denominator is `270*t^2 + 135`. Each variable
    stands in under a name of its own meanwhile, and is put back after. It is written
    exactly, whatever the precision, and None if it doesn't read back exactly."""
    exact = context.with_precision(Precision.EXACT)
    standing = {
        symbol: sp.Symbol(f"v{place}", **symbol.assumptions0)
        for place, symbol in enumerate(sp.ordered(expression.free_symbols))
    }
    back = {stand_in.name: symbol for symbol, stand_in in standing.items()}
    read = to_sympy(from_sympy(expression.xreplace(standing), exact).node, exact)
    if read.has(sp.Float):
        return None
    return read.xreplace(
        {symbol: back[symbol.name] for symbol in read.free_symbols if symbol.name in back}
    )


def _rational_content(coefficients: Sequence[sp.Rational]) -> sp.Rational:
    """The largest positive rational the `coefficients` are whole multiples of."""
    return sp.Rational(
        gcd(*(int(c.p) for c in coefficients)), lcm(*(int(c.q) for c in coefficients))
    )


def _collection(sum_: _Logarithms) -> tuple:
    """What `sum_` adds up to, as entries that compare equal for equal collections."""
    return (
        frozenset((u, k) for u, k in sum_.unknown.items() if k != 0),
        frozenset((p, c) for p, c in sum_.positive.items() if c != 0),
        sum_.number(),
        tuple(sum_.others),
    )


def _rejoined(sum_: _Logarithms, joining: _Joining, check: _JoinCheck) -> list[sp.Basic]:
    """The terms of a sum of logarithms taken apart, joined again as `joining` says,
    where `check` keeps the join.

    Each logarithm of an argument of unknown sign takes back the positive bases whose
    coefficient is a multiple of its own that the direction takes, a whole one under
    Auto: `LN(x) + LN(q^2 + 1)` is `LN(x*(q^2 + 1))`, `LN(x) + 3*LN(q^2 + 1)/2` stays,
    and `LN(x)/2 + LN(q^2 + 1)` is `LN(x*(q^2 + 1)^2)/2`. A fraction left outside would
    put a root in the argument, which the split takes out again. Collect first writes
    `k*LN(u)` as `LN(u^k)` for `k` in (-1, 1), which holds whatever `u` is, and takes any
    power of a positive base: `LN(x)/2 + LN(y^2 + 1)` is `LN(SQRT(x)*(y^2 + 1))`.

    A base goes to the argument that takes it to the lowest power, then to the one of
    highest degree, which is written first (under Collect, one of coefficient 1 first):
    `LN(x + 1) + LN(x^3 + 1) + LN(x^2 + 1)` is `LN((x^2 + 1)*(x^3 + 1)) + LN(x + 1)`.
    Where `check` doesn't keep what an argument takes, the bases stay apart, joined
    only among themselves, below: `LN(t^3*ATAN(t) + a^2) - LN(SQRT(a^2 + 1) + a)` stays
    two logarithms, since the root, multiplied into the sum, isn't taken out of it
    again.

    In an argument, a conjugate to a negative power is written as its partner's
    positive power where the two multiply to 1: `LN(x/(SQRT(q^2 + 1) - q))` is
    `LN(x*(SQRT(q^2 + 1) + q))`. Where they don't, it stays outside, since the
    identities rationalize such a quotient or not depending on what stands beside it,
    which `check` can't tell. A positive number shares an argument only with other
    numbers, which are multiplied out where that is shorter: in a product with others
    the normal form would multiply it out.

    The logarithm of rationals goes into the first argument that takes it to a whole
    power, or under Collect to any small rational one, `-LN(x/27)` for `3*LN(3) -
    LN(x)` and `LN(2^(1/3)*SQRT(y))` for `LN(y)/2 + LN(2)/3`, as a fraction of at most
    `LOG_POWER` in
    numerator and denominator. Into an argument that is otherwise one sum, which sympy
    multiplies it into, a fraction goes only where it leaves a term of coefficient 1:
    `LN(x + 1) + LN(2)` is `LN(2*x + 2)` and `LN(x^2 + x/2 + 1)` stays, while `LN(x +
    1) - LN(2)` stays where Derive 6.10 gives `LN((x + 1)/2)`, which here would be
    `LN(x/2 + 1/2)`.

    The positive bases no argument takes are joined among themselves the same way,
    about the one of least coefficient, written positive unless all are negative:
    `LN(q^2 + 1)/2 + LN(q^2 + 2)/2` is `LN((q^2 + 1)*(q^2 + 2))/2`, while `3*LN(2) -
    5*LN(SQRT(q^2 + 4) + q)/2` stays. The logarithm of rationals never takes them, so a
    lone `k*LN(a)` beside other terms stays, as in Derive: `13*LN(2) - 1` is unchanged
    while `3*LN(2) + LN(5)` is `LN(40)`. Under Collect, which takes fractions, they are
    one logarithm.
    """
    terms = list(sum_.others)
    number = sum_.number()
    if number is None:
        terms += [k * sp.log(r) for r, k in sum_.numbers.items() if k != 0]
        number = (sp.S.Zero, sp.S.One)
    weight, base = number
    unknown = [(u, k) for u, k in sum_.unknown.items() if k != 0]
    positive = sorted(
        ((p, c) for p, c in sum_.positive.items() if c != 0),
        key=lambda e: sp.default_sort_key(e[0]),
    )
    if not joining.joins:
        terms += [k * sp.log(u) for u, k in unknown]
        terms += [c * sp.log(p) for p, c in positive]
        return [*terms, weight * sp.log(base)]
    fractions = joining.fractions

    def pieces(
        host: tuple[sp.Basic, sp.Basic] | None,
        members: Sequence[tuple[sp.Basic, sp.Basic]],
        share: sp.Basic,
    ) -> _Logarithms:
        """The logarithms a join takes: the logarithm `host` of unknown sign, the
        positive bases `members`, and `share` of the logarithm of rationals."""
        found = check.pieces()
        if host is not None:
            found.unknown[host[0]] = host[1]
        for p, c in members:
            _add(found.positive, p, c)
        if share != 0:
            found.numbers[base] = share
        return found

    # Each argument of unknown sign `u`, with its coefficient `k`, and the base and
    # multiplicity it is written with: `k*LN(u)` is `LN(u^k)` under Collect.
    hosts = []
    for u, k in unknown:
        if fractions and -1 < k < 1 and check.kept(u**k, sp.S.One, pieces((u, k), (), 0)):
            hosts.append((u, k, u**k, sp.S.One))
        else:
            hosts.append((u, k, u, k))
    hosts.sort(key=lambda e: (fractions and e[3] != 1, *_ranked(e[2])))

    def taken(p: sp.Basic, power: sp.Basic) -> sp.Basic | None:
        """`p^power` as a factor of an argument, or None where the direction doesn't
        take it in."""
        if not small_rational(power) or not (power.is_Integer or fractions):
            return None
        if power > 0:
            return p**power
        partner = _conjugate(p)
        if partner is not None and partner[1] == 1:
            return partner[0] ** -power
        # A quotient by a conjugate is one the identities may rationalize, depending
        # on what stands beside it, which the check, taking the argument alone,
        # can't tell.
        return None if _conjugate_candidate(p) else p**power

    def argument(factors: list[sp.Basic], value: sp.Basic) -> sp.Basic | None:
        """The product of `factors` and the rational `value`, or None where that is a
        sum of unknown sign which a fraction, multiplied into it, leaves with no term of
        coefficient 1: `LN(x + 1) - LN(2)` stays, while `x^2 + x/2 + 1` and the
        positive `#e^x/2 + #e^(-x)/2` are written so."""
        joined = _number_powers(sp.Mul(*factors) * value)
        if not joined.is_Add:
            # In a product a fraction stays short, of numerator and denominator at
            # most `LOG_POWER`, as `648` in `-LN(x/648)`; a longer one reads better as
            # a logarithm of its own.
            short = value.is_Integer or small_rational(value) or not value.is_Rational
            return joined if short else None
        if value.is_Integer:
            return joined
        return joined if any(abs(t.as_coeff_Mul()[0]) == 1 for t in joined.args) else None

    def numeric(power: sp.Basic) -> sp.Basic | None:
        """The number the logarithm of rationals brings to an argument it goes into to
        `power`, a whole one or, under Collect, any small rational, or None where it
        doesn't."""
        if weight == 0 or not (power.is_Integer or fractions and small_rational(power)):
            return None
        return base**power if small_power(base, power) else None

    def host_term(
        place: int, members: list[tuple[sp.Basic, sp.Basic, sp.Basic]], value: sp.Basic
    ) -> sp.Basic | None:
        """The logarithm of the argument at `place` with the bases `members`, each with
        its coefficient and factor, and the rational `value`, where `check` keeps it.
        The logarithm of a nonnegative argument is written with a positive
        coefficient, its reciprocal's, where that is kept."""
        u, k, written, multiplicity = hosts[place]
        joined = argument([written, *(factor for _, _, factor in members)], value)
        if joined is None:
            return None
        share = sp.S.Zero if value == 1 else weight
        taking = pieces((u, k), [(p, c) for p, c, _ in members], share)
        variants = [(multiplicity, joined)]
        # Not where that puts a conjugate in a denominator, as for `taken`.
        if multiplicity < 0 and u.is_nonnegative and not any(
            _conjugate_candidate(p) for p, _, _ in members
        ):
            variants.insert(0, (-multiplicity, 1 / joined))
        for coefficient, joined in variants:
            if check.kept(joined, coefficient, taking):
                return coefficient * sp.log(joined)
        return None

    assigned: list[list[tuple[sp.Basic, sp.Basic, sp.Basic]]] = [[] for _ in hosts]
    leftover: dict[sp.Basic, sp.Basic] = {}
    for p, c in positive:
        found = [
            (sp.S.Zero if fractions else abs(c / m), place, factor)
            for place, (_, _, _, m) in enumerate(hosts)
            if p.free_symbols and (factor := taken(p, c / m)) is not None
        ]
        if found:
            _, place, factor = min(found, key=lambda e: e[:2])
            assigned[place].append((p, c, factor))
        else:
            leftover[p] = c
    written = []
    for place, (_, _, base_, multiplicity) in enumerate(hosts):
        term = host_term(place, assigned[place], sp.S.One) if assigned[place] else None
        if term is None:
            leftover.update((p, c) for p, c, _ in assigned[place])
            assigned[place] = []
            term = host_term(place, [], sp.S.One)
        written.append(multiplicity * sp.log(base_) if term is None else term)
    for _, place in sorted(
        (sp.S.Zero if fractions else abs(weight / m), place)
        for place, (_, _, _, m) in enumerate(hosts)
    ):
        value = numeric(weight / hosts[place][3])
        term = None if value is None else host_term(place, assigned[place], value)
        if term is not None:
            written[place] = term
            weight = sp.S.Zero
            break
    terms += written

    def kind(p: sp.Basic) -> str:
        """Which bases share a logarithm: those with a variable, and numbers without a
        root; a number with one only goes into a number multiplied out, above."""
        if p.free_symbols:
            return "variable"
        return "root" if _radicals(p) else "number"

    def group(host: sp.Basic, sign: int, number: bool) -> tuple | None:
        """The logarithm about `host` with a coefficient of sign `sign`: its
        coefficient, the bases it takes, its argument and what it takes, with the
        logarithm of rationals if `number`; or None where it can't."""
        k = sign * abs(leftover[host])
        members, factors = [], []
        for p, c in leftover.items():
            factor = taken(p, c / k)
            if factor is not None and (p == host or kind(p) == kind(host) != "root"):
                members.append(p)
                factors.append(factor)
        value = numeric(weight / k) if number else sp.S.One
        if host not in members or value is None:
            return None
        joined = argument(factors, value)
        if joined is None:
            return None
        share = weight if number else sp.S.Zero
        taking = pieces(None, [(p, leftover[p]) for p in members], share)
        return k, members, joined, taking

    # The logarithms of positive numbers are one, over the largest coefficient they
    # are whole multiples of, with the number multiplied out, where that is shorter:
    # `LN(4*SQRT(3) + 7)/2` for `LN(2*SQRT(3) + 3) - LN(3)/2`.
    numbers = {p: c for p, c in leftover.items() if not p.free_symbols}
    if numbers and len(numbers) + (weight != 0) > 1:
        shares = [*numbers.values(), *([weight] if weight != 0 else [])]
        k = _rational_content(shares)
        k = -k if all(c < 0 for c in shares) else k
        separate = sp.Add(*(c * sp.log(p) for p, c in numbers.items()), weight * sp.log(base))
        if all(small_rational(c / k) for c in shares) and small_power(base, weight / k):
            joined = sp.expand(
                sp.Mul(*(p ** (c / k) for p, c in numbers.items()), base ** (weight / k))
            )
            # The number is a base of its own, written as the next Simplify splits
            # it: not `18*SQRT(5) - 36`, whose content it would take out.
            again = check.again(joined, k)
            alone = again is not None and len(again.positive) == 1
            if alone and _collection(again) == _collection(
                pieces(None, list(again.positive.items()), 0)
            ):
                (joined, k), = again.positive.items()
                if sp.count_ops(k * sp.log(joined)) < sp.count_ops(separate):
                    terms.append(k * sp.log(joined))
                    for p in numbers:
                        del leftover[p]
                    weight = sp.S.Zero
    while leftover:
        host = min(
            leftover,
            key=lambda p: (abs(leftover[p]), bool(leftover[p] < 0), sp.default_sort_key(p)),
        )
        # The one that takes the most bases, written positive unless all are
        # negative, then with the logarithm of rationals, of those `check` keeps.
        found = []
        for sign in (1, -1):
            for number in (True, False) if weight != 0 else (False,):
                joined = group(host, sign, number)
                if joined is not None:
                    members = joined[1]
                    negative = all(leftover[p] < 0 for p in members) and (
                        not number or weight < 0
                    )
                    rank = (-len(members), (sign > 0) == negative, not number)
                    found.append((rank, number, joined))
        found.sort(key=lambda e: e[0])
        kept = next((e for e in found if check.kept(e[2][2], e[2][0], e[2][3])), None)
        if kept is None:
            terms.append(leftover.pop(host) * sp.log(host))
            continue
        _, number, (k, members, joined, _) = kept
        for p in members:
            del leftover[p]
        if number:
            weight = sp.S.Zero
        terms.append(k * sp.log(joined))
    if weight != 0 and fractions:
        q = sp.Rational(weight).q
        terms.append(sp.log(base ** (weight * q)) / q)
    elif weight != 0:
        terms.append(weight * sp.log(base))
    return terms


def _ranked(argument: sp.Basic) -> tuple[int, tuple]:
    """How an argument of unknown sign ranks to take positive bases: highest degree
    first, then by sympy's order."""
    return -_degree(argument), sp.default_sort_key(argument)


def _logarithmic_powers(expression: sp.Basic) -> sp.Basic:
    """Rewrite `b^LN(a)` as `a^LN(b)` for positive rationals `a < b`.

    Both equal `#e^(LN(a)*LN(b))`, so `2^LN(3) - 3^LN(2)` is 0, but that is only visible
    with a common base. The smaller base is used, also for an exponential of a product
    of two logarithms: `#e^(LN(2)*LN(3))` becomes `2^LN(3)`.
    """
    return expression.replace(
        lambda e: _over_the_smaller_base(e) is not None,
        lambda e: _over_the_smaller_base(e),
        simultaneous=False,
    )


def _over_the_smaller_base(expression: sp.Basic) -> sp.Basic | None:
    if isinstance(expression, sp.exp):
        base, exponent = sp.E, expression.args[0]
    elif isinstance(expression, sp.Pow):
        base, exponent = expression.args
    else:
        return None
    logarithms = [
        factor
        for factor in sp.Mul.make_args(exponent)
        if isinstance(factor, sp.log) and _positive_rational(factor.args[0])
    ]
    if base is sp.E:
        for factor in sp.Mul.make_args(exponent):
            inner, power = factor.as_base_exp()
            if isinstance(inner, sp.log) and _positive_rational(inner.args[0]):
                if power.is_Integer and power > 1:
                    logarithms.extend([inner, inner])
        if len(logarithms) < 2:
            return None
        logarithms = sorted(logarithms, key=lambda log: log.args[0])[:2]
        smaller, larger = logarithms[0].args[0], logarithms[1].args[0]
        rest = exponent / (logarithms[0] * logarithms[1])
        return sp.Pow(smaller, rest * sp.log(larger))
    if not (_positive_rational(base) and logarithms):
        return None
    argument = min(log.args[0] for log in logarithms)
    if argument >= base:
        return None
    rest = exponent / sp.log(argument)
    return sp.Pow(argument, rest * sp.log(base))


def _positive_rational(number: sp.Basic) -> bool:
    return bool(number.is_Rational and number.is_positive and number != 1)


def _powers_of_logarithms(expression: sp.Basic, order: Sequence[str]) -> sp.Basic:
    """Rewrite `#e^(u*LN(b))` as `b^u`, which is what the power means.

    Each term of the exponent with a logarithm among its factors becomes a power, and
    the terms without one stay over `#e`: `#e^(3*x*LN(y) + 2)` is `#e^2*y^(3*x)` and
    `#e^(x*LN(y) + x*LN(z))` is `y^x*z^x`. A power of a logarithm is not such a factor,
    so `#e^(LN(y)^2)` stands, and so does a complex number: `#e^(#i*LN(2))` is how a
    principal value is written.

    Of several logarithms in one term, the one whose argument has the most main variable
    gives the base, and the others stay in the exponent: `#e^(LN(x)*LN(y))` is
    `x^LN(y)`, and `#e^(x*LN(2)*LN(y))` is `y^(x*LN(2))`.
    """
    return expression.replace(
        lambda e: isinstance(e, sp.exp) and e.args[0].has(sp.log),
        lambda e: _power_of_logarithms(e, order),
        simultaneous=False,
    )


def _power_of_logarithms(exponential: sp.Basic, order: Sequence[str]) -> sp.Basic:
    powers, standing = [], []
    for term in sp.Add.make_args(sp.expand_mul(exponential.args[0])):
        logarithms = [
            factor for factor in sp.Mul.make_args(term) if isinstance(factor, sp.log)
        ]
        if not logarithms or (term.is_number and term.is_real is not True):
            standing.append(term)
            continue
        base = min(logarithms, key=lambda log: _mainness(log.args[0], order))
        powers.append(sp.Pow(base.args[0], term / base))
    if not powers:
        return exponential
    return sp.Mul(*powers) * sp.exp(sp.Add(*standing))


def _mainness(argument: sp.Basic, order: Sequence[str]) -> tuple[int, int]:
    """A sort key that puts the argument with the most main variable first, and numbers
    last."""
    names = {symbol.name for symbol in argument.free_symbols}
    if not names:
        return (1, 0)
    return (0, main_order({*names, *order}, order).index(main_order(names, order)[0]))


def _extracted_powers(expression: sp.Basic) -> sp.Basic:
    """Rewrite `LN(z^k)` as `k*LN(z)` wherever the rule holds."""
    return expression.replace(
        lambda e: _extracted_power(e) is not None,
        lambda e: _extracted_power(e),
        simultaneous=False,
    )


def _any_extracted_powers(expression: sp.Basic) -> sp.Basic:
    """`_extracted_powers` under Branch Any, which takes `LN(x^2)` to be `2*LN(x)`, with
    no absolute value."""
    return expression.replace(
        lambda e: _extracted_power(e, whatever=True) is not None,
        lambda e: _extracted_power(e, whatever=True),
        simultaneous=False,
    )


def _extracted_power(expression: sp.Basic, whatever: bool = False) -> sp.Basic | None:
    """`k*LN(z)`, if `expression` is a logarithm of `z^k` that may be split.

    Section 6.2 gives `k*LN(x) <-> LN(x^k)` for rational `k` when `x` is nonnegative,
    and for any `x` when `-1 < k <= 1`. An even power of a real `x` equals that power of
    its absolute value, so it is split too: `LN(x^2)` is `2*LN(ABS(x))` and `LN(x^(-2))`
    is `-2*LN(ABS(x))`, following the original.

    A product or a polynomial that is a power as a whole counts as one: `LN(4*x^2)` is
    `2*LN(2*ABS(x))` and `LN(x^2 + 2*x + 1)` is `2*LN(ABS(x + 1))`.

    A factor `#e^u` with real `u` is positive, so its logarithm leaves whatever it
    multiplies: `LN(2*x^3*#e^x)` is `LN(2*x^3) + x`.

    `whatever` splits a power of any base and exponent, as Branch Any does.
    """
    if not isinstance(expression, sp.log) or len(expression.args) != 1:
        return None
    argument = expression.args[0]
    if argument.is_Rational and argument.is_positive:
        power = sp.perfect_power(argument)
        return power[1] * sp.log(power[0]) if power else None
    root = root_of_rational(argument)
    if root is not None:
        # A root of a rational: `LN(SQRT(210)/15)` is `LN(14/15)/2`.
        value, q = root
        base, exponent = sp.perfect_power(value) or (value, 1)
        return sp.Rational(exponent, q) * sp.log(base)
    if argument.is_Mul:
        exponentials, rest = sp.sift(
            argument.args,
            lambda factor: isinstance(factor, sp.exp) and factor.args[0].is_real is True,
            binary=True,
        )
        if exponentials:
            remaining = sp.log(sp.Mul(*rest))
            split = _extracted_power(remaining, whatever)
            exponents = sp.Add(*(factor.args[0] for factor in exponentials))
            return (remaining if split is None else split) + exponents
    if argument.is_Add and argument.is_polynomial():
        argument = sp.factor(argument)
    if argument.is_Mul:
        power = _whole_power(argument)
        if power is None:
            return None
        base, exponent = power
    elif argument.is_Pow:
        base, exponent = argument.args
    else:
        return None
    if base.is_positive and exponent.is_extended_real and not exponent.is_Rational:
        # A real power of a positive base: `LN(2^(2 - x))` is `(2 - x)*LN(2)`.
        return exponent * sp.log(base)
    if not exponent.is_Rational:
        return None
    if whatever or base.is_nonnegative or bool(-1 < exponent <= 1):
        return exponent * sp.log(base)
    if exponent.is_Integer and exponent.is_even and _real_where_defined(base):
        return exponent * sp.log(_magnitude(base))
    return None


def _magnitude(expression: sp.Basic) -> sp.Basic:
    """`ABS(expression)`, with the reciprocal outside: `x/ABS(y)`, where sympy answers
    `x*ABS(1/y)` for a positive `x`."""
    return sp.Abs(expression).replace(
        lambda e: isinstance(e, sp.Abs) and e.args[0].is_Pow and e.args[0].exp.is_Integer,
        lambda e: sp.Abs(e.args[0].base) ** e.args[0].exp,
    )


def _whole_power(product: sp.Mul) -> tuple[sp.Basic, sp.Integer] | None:
    """`(z, k)` where `product` is `z^k`, for the largest integer `k` above one.

    Every factor must be an integer power and a numeric coefficient a perfect power:
    `4*x^2` is `(2*x)^2` and `x^4*y^2` is `(x^2*y)^2`, while `2*x^2` and `x^2*y` aren't
    powers. `k` is negative if every exponent is: `1/(x^2*y^2)` is `(x*y)^(-2)`.
    """
    coefficient, rest = product.as_coeff_Mul()
    powers = [factor.as_base_exp() for factor in sp.Mul.make_args(rest)]
    if not all(exponent.is_Integer for _, exponent in powers):
        return None
    exponents = [exponent for _, exponent in powers]
    root = sp.S.One
    if coefficient != 1:
        if not (coefficient.is_Rational and coefficient.is_positive):
            return None
        perfect = sp.perfect_power(coefficient)
        if not perfect:
            return None
        root, exponent = perfect
        exponents.append(exponent)
    k = sp.Integer(sp.igcd(*exponents))
    if k < 2:
        return None
    if all(exponent < 0 for _, exponent in powers):
        k = -k
    if coefficient != 1:
        root = root ** (exponents[-1] / abs(k))
        if k < 0:
            root = 1 / root
    return root * sp.Mul(*(base ** (exponent / k) for base, exponent in powers)), k


def _collected_powers(
    expression: sp.Basic, order: Sequence[str] = ORDER_LIST
) -> sp.Basic:
    """Combine powers of the same base in a product, and nothing else.

    This follows Derive's spelling rather than saving length: sympy gives `DIF(x^n, x)`
    as `n*x^n/x` and the original as `n*x^(n - 1)`, the same length, so a gate would
    keep sympy's. Under Exponential Expand, Derive does answer `n*x^n/x`.

    `combine="exp"` applies only the exponent rule, leaving different bases under one
    exponent alone, since that part of `powsimp` is a rewriting direction rather than a
    normal form.

    The exponent of a power this combines is a new sum, which is written in normal
    form under the variable order `order`, as the normal form writes any exponent, so
    that simplifying the answer again leaves it as it is. Sympy keeps
    `#e^(3*t)*#e^(-4*#i*t)` apart, so the normal form leaves the two to this step, and
    combined they are `#e^((3 - 4*#i)*t)`, not `#e^(3*t - 4*#i*t)`.
    """
    collected = sp.powsimp(expression, combine="exp")
    if collected == expression:
        return expression
    before = expression.atoms(sp.Pow, sp.exp)
    combined = {}
    for power in collected.atoms(sp.Pow, sp.exp):
        if power in before:
            continue
        base, exponent = power.as_base_exp()
        if not exponent.is_Add:
            continue
        written = normal_form(exponent, order, over_numbers=False)
        if written != exponent:
            combined[power] = sp.exp(written) if base is sp.E else sp.Pow(base, written)
    return collected.xreplace(combined) if combined else collected


#: Maximum terms and total degree of a radicand for trying square-free factorization.
#: Perfect squares in worksheets are small, and factoring larger radicands is wasted
#: effort.
_PERFECT_TERMS = 24
_PERFECT_DEGREE = 12


def _perfect_powers(expression: sp.Basic) -> sp.Basic:
    """Take roots of polynomials that are perfect powers.

    For real `x`, `SQRT(x^2 + 2*x + 1)` is `ABS(x + 1)`, just like `SQRT((x + 1)^2)`, and
    `(x^2 + 2*x + 1)^(3/2)` is `(x + 1)^2*ABS(x + 1)`. The radicand is a positive
    rational times a power of a polynomial, or has such powers among its factors,
    which come out of the root (see `_extracted_root`), and sympy takes the root using
    declared domains: no bars when the base is provably nonnegative (`SQRT(x^4 + 2*x^2 +
    1)` is `x^2 + 1`), and a complex variable keeps its root. A call is a variable of the
    polynomial too: ODE.MTH's `SPECIAL_A_1` takes the root of `4*PHI(x)^2 -
    8*k*PHI(x) + 4*k^2`.

    A quotient of such powers is taken over its denominator when that is an even power,
    and so positive where it is defined: `SQRT(1/x^2 + 2/x + 1)` is `ABS(x + 1)/ABS(x)`.
    Even powers of `ABS` are written out first, since a magnitude of a vector is a root
    of a sum of them.
    """
    expression = _even_magnitudes(expression)
    return expression.replace(_is_polynomial_root, _perfect_root, simultaneous=False)


def _any_powsimp(expression: sp.Basic) -> sp.Basic:
    """Powers over one exponent as one power, whatever the bases, as Branch Any takes
    them: `SQRT(x)*SQRT(y)` is `SQRT(x*y)`.

    Sympy writes a power with a multiple exponent as a power of a power, `(x - r)^(2*k)`
    as `((x - r)^2)^k`, which for real `x` is `ABS(x - r)^(2*k)`. The integer part of
    such an exponent goes back into it.
    """

    def joined(power: sp.Pow) -> sp.Basic:
        base, exponent = power.args
        if base.is_Pow and base.exp.is_Integer:
            return base.base ** (base.exp * exponent)
        powers = [factor.as_base_exp() for factor in base.args]
        if not all(power.is_Integer for _, power in powers):
            return power
        common = gcd(*(int(power) for _, power in powers))
        if common < 2:
            return power
        inner = sp.Mul(*(factor ** (power // common) for factor, power in powers))
        return inner ** (common * exponent)

    # Without assumptions, so that sympy keeps a power of a power for this to join.
    plain = {
        symbol: sp.Dummy(symbol.name) for symbol in sp.ordered(expression.free_symbols)
    }
    combined = sp.powsimp(expression.xreplace(plain), force=True)
    back = {dummy: symbol for symbol, dummy in plain.items()}
    if combined.xreplace(back) == expression:
        return expression
    combined = combined.replace(
        lambda e: (
            e.is_Pow
            and not e.exp.is_Number
            and (
                (e.base.is_Pow and e.base.exp.is_Integer)
                or e.base.is_Mul
            )
        ),
        joined,
    )
    return combined.xreplace(back)


def _any_perfect_powers(expression: sp.Basic) -> sp.Basic:
    """Take roots of polynomials that are perfect powers, as `_perfect_powers` does,
    but whatever the sign of the base, as Branch Any takes `SQRT(x^2)` to be `x`."""
    return expression.replace(
        _is_polynomial_root,
        lambda power: _perfect_root(power, whatever=True),
        simultaneous=False,
    )


def _is_polynomial_root(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and (
            (bool(expression.exp.is_Rational) and not expression.exp.is_Integer)
            or not expression.exp.is_number
        )
        and (
            isinstance(expression.base, sp.Add)
            or (
                isinstance(expression.base, sp.Mul)
                and any(isinstance(factor, sp.Add) for factor in expression.base.args)
            )
        )
        and len(expression.base.args) <= _PERFECT_TERMS
        and bool(expression.base.free_symbols)
    )


def _perfect_root(power: sp.Pow, whatever: bool = False) -> sp.Basic:
    taken = _whole_root(power, whatever)
    if taken == power:
        taken = _extracted_root(power, whatever)
    return taken


def _whole_root(power: sp.Pow, whatever: bool) -> sp.Basic:
    """The root of `power` whose radicand is a rational times a power of a polynomial
    with rational coefficients, or a quotient of such, or `power` unchanged."""
    roots = _variable_roots(power.base)
    if roots:
        written = power.base.replace(
            lambda e: e.is_Pow and e.base in roots and e.exp.is_Rational,
            lambda e: roots[e.base][0] ** int(e.exp * roots[e.base][1]),
        )
        written = written.xreplace({s: root**q for s, (root, q) in roots.items()})
        taken = _perfect_root(written**power.exp, whatever)
        if taken == written**power.exp:
            return power
        back = {root: s ** sp.Rational(1, q) for s, (root, q) in roots.items()}
        return taken.xreplace(back)
    base, exponent = power.args
    numerator, denominator = sp.fraction(sp.together(base))
    if denominator.is_number:
        numerator, denominator = base, sp.S.One
    top = _as_power(numerator)
    bottom = _as_power(denominator)
    if top is None or bottom is None:
        return power
    multiple = gcd(top[2], bottom[2])
    content = top[0] / bottom[0]
    # Whatever the sign, a negative content's root is taken too: `SQRT(-a^2 + 2*a*b -
    # b^2)` is `#i*(a - b)`.
    if multiple < 2 or not (content.is_positive or whatever and content.is_nonzero):
        return power
    upper = top[1] ** (top[2] // multiple)
    lower = bottom[1] ** (bottom[2] // multiple)
    if denominator != 1:
        # The root of a quotient is the quotient of the roots where the denominator
        # is positive, which an even power with a positive content is wherever it is
        # nonzero: `SQRT((x + y)^2/z^2)` is `ABS(x + y)/ABS(z)`.
        if multiple % 2 or not bottom[0].is_positive or not exponent.is_Rational:
            return power
        wholes = (upper**multiple, lower**multiple)
        taken = content**exponent * wholes[0] ** exponent / wholes[1] ** exponent
        if any(found.base in wholes for found in taken.atoms(sp.Pow)):
            return power
        return taken
    root = upper
    whole = root**multiple
    if whatever:
        # Raised in one step, since sympy writes `((x - 1)^2)^(1/2)` as `ABS(x - 1)`
        # for real `x`.
        taken = content**exponent * root ** (multiple * exponent)
    else:
        taken = content**exponent * whole**exponent
    if any(found.base == whole for found in taken.atoms(sp.Pow)):
        return power
    return taken


def _as_power(polynomial: sp.Basic) -> tuple[sp.Basic, sp.Basic, int] | None:
    """`(c, r, m)` where the polynomial `polynomial` is `c*r^m` for its square-free
    factorization, `m` the largest such multiplicity, or None if it isn't a polynomial
    with rational coefficients of a size worth factoring. A number is `(c, 1, 0)`."""
    if polynomial.is_number:
        return (polynomial, sp.S.One, 0) if polynomial.is_Rational else None
    try:
        terms = sp.Poly(polynomial)
    except sp.PolynomialError:
        return None
    if not terms.domain.is_QQ and not terms.domain.is_ZZ:
        return None
    if terms.total_degree() > _PERFECT_DEGREE or len(terms.terms()) > _PERFECT_TERMS:
        return None
    content, factors = sp.sqf_list(polynomial)
    multiple = reduce(gcd, (int(times) for _, times in factors), 0)
    if multiple < 1:
        return None
    root = sp.Mul(*(factor ** (times // multiple) for factor, times in factors))
    return content, root, multiple


#: The largest degree of the field spanned by a radicand's numeric roots over which
#: its powers are found: two square roots, or one fourth root.
_ROOTS_DEGREE = 4


def _extracted_root(power: sp.Pow, whatever: bool) -> sp.Basic:
    """The `q`-th root of a polynomial with the `q`-th powers of its factors taken out,
    or `power` unchanged.

    `SQRT(x^3 + x^2)` is `ABS(x)*SQRT(x + 1)`, as `SQRT(x^2*(x + 1))` is, since the root
    of a product is the product of the roots where one of the factors is nonnegative,
    as an even power of a real polynomial is. The coefficients may be roots of
    rationals, the factors then found over the field they span: `SQRT(3*x^2 +
    2*SQRT(3)*x*y + y^2)` is `ABS(SQRT(3)*x + y)`. What is left under the root is
    multiplied out. Under Branch Any (`whatever`) the power comes out whatever its sign.
    """
    base, exponent = power.args
    if not exponent.is_Rational or exponent.is_Integer:
        return power
    split = _power_part(base, exponent.q)
    if split is None:
        return power
    root, rest = split
    if rest.is_number and (rest.is_zero or not whatever and _known_sign(rest) != 1):
        return power
    whole = root**exponent.q
    if whatever:
        outside = root ** (exponent.q * exponent)
    elif whole.is_nonnegative:
        outside = whole**exponent
        if any(found.base == whole for found in outside.atoms(sp.Pow)):
            return power
    else:
        return power
    return outside * rest**exponent


def _power_part(polynomial: sp.Basic, q: int) -> tuple[sp.Basic, sp.Basic] | None:
    """`(r, s)` with `polynomial` equal to `r^q*s`, `r` the product of the factors of
    the square-free factorization of `polynomial` to the power of their multiplicity
    divided by `q`, and `s` multiplied out, or None if `r` is a number or `polynomial`
    isn't a polynomial whose coefficients are rational or in the field of a few
    roots of positive rationals, of a size worth factoring."""
    try:
        terms = sp.Poly(polynomial)
    except sp.PolynomialError:
        return None
    variables = [gen for gen in terms.gens if gen.free_symbols]
    numbers = [gen for gen in terms.gens if not gen.free_symbols]
    if not variables:
        return None
    if numbers:
        if not all(_is_surd(number) for number in numbers):
            return None
        if _roots_degree(numbers) > _ROOTS_DEGREE:
            return None
    elif not terms.domain.is_QQ and not terms.domain.is_ZZ:
        return None
    if terms.total_degree() > _PERFECT_DEGREE or len(terms.terms()) > _PERFECT_TERMS:
        return None
    if numbers:
        return within(
            budget.EXTENDED, lambda: _power_part_over_roots(polynomial, variables, q)
        )
    _, factors = terms.sqf_list()
    root = sp.Mul(*(factor.as_expr() ** (times // q) for factor, times in factors))
    if root.is_number:
        return None
    return root, terms.exquo(sp.Poly(root**q, *terms.gens)).as_expr()


def _power_part_over_roots(
    polynomial: sp.Basic, variables: list[sp.Basic], q: int
) -> tuple[sp.Basic, sp.Basic] | None:
    """`_power_part` for a polynomial whose coefficients have roots of rationals in
    them, factored over the field the roots span."""
    terms = sp.Poly(polynomial, *variables, extension=True)
    if not terms.domain.is_Algebraic:
        return None
    _, factors = terms.sqf_list()
    root = sp.Poly(1, *variables, domain=terms.domain)
    for factor, times in factors:
        root *= factor ** (times // q)
    if root.is_ground:
        return None
    return _plainest_split(terms, root, q)


def _plainest_split(terms: sp.Poly, root: sp.Poly, q: int) -> tuple[sp.Basic, sp.Basic]:
    """`(r, s)` with `terms` equal to `r^q*s` and `r` a multiple of `root`, the plainest
    of the multiples that have a coefficient 1, or that take in the `q`-th root of a
    positive rational `s`: `3*x^2 + 2*SQRT(3)*x*y + y^2` is `(SQRT(3)*x + y)^2`, not
    `3*(x + SQRT(3)*y/3)^2`, and `2*x^2 + 2*SQRT(2)*x + 1` is `(SQRT(2)*x + 1)^2`."""
    domain = root.domain
    splits = []
    for coefficient in root.rep.coeffs():
        multiple = root.mul_ground(domain.quo(domain.one, coefficient))
        rest = terms.exquo(multiple**q)
        splits.append((multiple, rest))
        if rest.is_ground and rest.as_expr().is_Rational and rest.as_expr() > 0:
            try:
                taken = domain.from_sympy(sp.root(rest.as_expr(), q))
            except sp.polys.polyerrors.CoercionFailed:
                continue
            splits.append((multiple.mul_ground(taken), rest.quo_ground(taken**q)))
    found = [(multiple.as_expr(), sp.expand(rest.as_expr())) for multiple, rest in splits]
    return min(found, key=_plainness)


def _plainness(split: tuple[sp.Basic, sp.Basic]) -> tuple[int, int]:
    """How plainly a root and the rest of a radicand are written: by the denominators
    of their rational coefficients, then by their operations."""
    denominators = sum(
        term.as_coeff_Mul()[0].q
        for part in split
        for term in sp.Add.make_args(part)
        if term.as_coeff_Mul()[0].is_Rational
    )
    return denominators, sum(sp.count_ops(part) for part in split)


def _roots_degree(numbers: list[sp.Pow]) -> int:
    """A bound on the degree of the field the roots of positive rationals `numbers`
    span: each prime of their bases contributes the least common multiple of the orders
    of its roots, so that `SQRT(2)`, `SQRT(3)` and `SQRT(6)` span a field of degree 4."""
    orders: dict[int, int] = {}
    for number in numbers:
        primes = sp.factorrat(number.base, limit=1000)
        for prime in primes:
            orders[prime] = lcm(orders.get(prime, 1), number.exp.q)
    return prod(orders.values())


def _is_surd(number: sp.Basic) -> bool:
    """Whether `number` is a root of a positive rational."""
    return (
        isinstance(number, sp.Pow)
        and number.base.is_Rational
        and number.base.is_positive
        and number.exp.is_Rational
        and not number.exp.is_Integer
    )


def _variable_roots(base: sp.Basic) -> dict[sp.Symbol, tuple[sp.Dummy, int]]:
    """For each variable of `base` raised to fractions, a new variable `t` standing for
    its principal `q`-th root, `q` the least common denominator of the fractions, so
    that `4*r + 4*SQRT(r) + 1` is the polynomial `4*t^2 + 4*t + 1`. `t` is nonnegative
    where the variable is."""
    denominators: dict[sp.Symbol, int] = {}
    for found in base.atoms(sp.Pow):
        if found.base.is_Symbol and found.exp.is_Rational and not found.exp.is_Integer:
            denominators[found.base] = lcm(denominators.get(found.base, 1), found.exp.q)
    return {
        symbol: (
            sp.Dummy(symbol.name, nonnegative=True)
            if symbol.is_nonnegative
            else sp.Dummy(symbol.name),
            q,
        )
        for symbol, q in denominators.items()
    }


def _real_roots(expression: sp.Basic) -> sp.Basic:
    """Take odd roots of negative numbers as real.

    Sympy has already pulled out the sign (`(-8)^(1/3)` is `2*(-1)^(1/3)`), so this acts
    on the leftover `(-1)^(p/q)`, which has a real root exactly when `q` is odd.
    """
    return expression.replace(_is_odd_root_of_minus_one, _real_sign, simultaneous=False)


def _is_odd_root_of_minus_one(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and expression.base is sp.S.NegativeOne
        and bool(expression.exp.is_Rational)
        and expression.exp.q % 2 == 1
    )


def _real_sign(expression: sp.Basic) -> sp.Basic:
    return sp.Integer(-1) ** expression.exp.p


def _rectangular(expression: sp.Basic) -> sp.Basic:
    """Write a non-real numeric power in rectangular form.

    Section 4.5 says complex results come out in rectangular form: `(1 + #i)^3` is
    `-2 + 2*#i` and the principal `(-8)^(1/3)` is `1 + SQRT(3)*#i`. Sympy reaches
    neither on its own.

    A numeric power qualifies when both parts come out plainly written: the seventh
    root of -1 would be `COS(pi/7) + #i*SIN(pi/7)`, polar form in disguise, and the
    fifth root needs nested radicals, so both are left alone. A half-integer power of
    `a + b*#i` with parts made of rationals and their roots is the exception: its parts
    are square roots of sums of square roots (see `_root_parts`), which is how Derive 6
    writes them, `SQRT(1 + 2*#i)` being `SQRT(2*SQRT(5) + 2)/2 + #i*SQRT(2*SQRT(5) -
    2)/2`. Only numeric powers qualify here, since `(-x)^(1/3)` depends on `x`; a square
    root with a variable in it is taken apart where that holds for every value of the
    variables, by `_symbolic_roots_in_rectangular`.

    Powers multiplied together are taken as one number first (see
    `_product_in_rectangular`), since their product can be plainly written where none
    of them is.
    """
    expression = expression.replace(
        lambda e: e.is_Mul, _product_in_rectangular, simultaneous=False
    )
    expression = expression.replace(
        lambda e: e.is_Add or e.is_Mul, _one_part_cancelled, simultaneous=False
    )
    held = _beside_complex_powers(expression)
    return expression.replace(
        lambda e: _is_complex_power(e) or (_is_off_the_line(e) and e.exp.q == 2),
        lambda e: _in_rectangular(e, nested=e not in held),
        simultaneous=False,
    )


def _beside_complex_powers(expression: sp.Basic) -> set[sp.Basic]:
    """The non-real numeric powers that are factors of a product with another one,
    which `_product_in_rectangular` has left: `(-1)^(13/40)*SQRT(1 + #i)` is no
    clearer with the root's parts written out, the product being polar form anyway."""
    held: set[sp.Basic] = set()
    for product in expression.atoms(sp.Mul):
        powers = [
            factor
            for factor in product.args
            if _is_complex_power(factor) or _is_turn(factor) or _is_off_the_line(factor)
        ]
        if len(powers) > 1:
            held.update(powers)
    return held


def _one_part_cancelled(expression: sp.Basic) -> sp.Basic:
    """Write a product of non-real numeric powers, or two terms of a sum with such
    powers, over real radicals where the real or the imaginary part cancels.

    A power whose rectangular form is not plainly written may still have real radicals
    for its parts, and what is left when one of them cancels is no longer polar form in
    disguise: a term added to its conjugate is twice its real part, so
    `SQRT(1 + #i) + SQRT(1 - #i)` is `SQRT(2*SQRT(2) + 2)`, and a term less its
    conjugate is twice its imaginary part, `#i*SQRT(2*SQRT(2) - 2)`. Likewise
    `SQRT(1 + 2*#i)*SQRT(1 - 2*#i)` is `SQRT(5)`. The cancellation is the exact one of
    like terms, and the result is taken where it is plainly written or a single term:
    a difference of two nested roots is no clearer than the powers it would replace.
    """
    if expression.is_Mul:
        parts = _parts(expression)
        if parts is None:
            return expression
        found = _surviving_part(*parts)
        return expression if found is None else found
    terms = list(expression.args)
    parts = {
        index: found
        for index, term in enumerate(terms)
        if (found := _parts(term)) is not None
    }
    pending = list(parts)
    while pending:
        first = pending.pop(0)
        for second in pending:
            if any(not parts[first][k] and not parts[second][k] for k in (0, 1)):
                # Each is real, or each imaginary, on its own.
                continue
            joined = _surviving_part(
                parts[first][0] + parts[second][0],
                parts[first][1] + parts[second][1],
            )
            if joined is not None:
                terms[first], terms[second] = joined, sp.S.Zero
                pending.remove(second)
                break
    return sp.Add(*terms) if sp.S.Zero in terms else expression


def _surviving_part(real: sp.Basic, imaginary: sp.Basic) -> sp.Basic | None:
    """`real + #i*imaginary` if one of the two is 0 and the other is plainly written or
    a single term, else None."""
    real, imaginary = sp.expand(real), sp.expand(imaginary)
    if real != 0 and imaginary != 0:
        return None
    value = _roots_folded(real + imaginary)
    if value.is_Add and not _plainly_written(value):
        return None
    if real != 0:
        return value
    return sp.I * value


def _parts(term: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """The real and imaginary parts of a term that is a real coefficient times non-real
    numeric powers (and possibly `#i`), written with real radicals, or None if it is
    not such a term or they can't be so written.

    The powers whose base has a rational part of a turn for its argument are taken
    together in polar form, as modulus times cosine and sine of the summed angle. A
    half-integer power of any other `a + b*#i` with rational parts has the parts of
    its square root (see `_root_parts`).
    """
    coefficient = sp.S.One
    value = (sp.S.One, sp.S.Zero)
    modulus, turn = sp.S.One, sp.S.Zero
    powers = False
    for factor in sp.Mul.make_args(term):
        if factor is sp.I:
            value = _times(value, (sp.S.Zero, sp.S.One))
        elif _is_complex_power(factor) or _is_turn(factor) or _is_off_the_line(factor):
            powers = True
            polar = _polar_form(factor)
            if polar is not None:
                modulus, turn = modulus * polar[0], turn + polar[1]
                continue
            root = _root_parts(factor)
            if root is None:
                return None
            value = _times(value, root)
        elif factor.is_real:
            coefficient *= factor
        else:
            return None
    if not powers:
        return None
    if turn:
        cosine, sine = sp.cos(sp.pi * turn), sp.sin(sp.pi * turn)
        if cosine.atoms(sp.Function) or sine.atoms(sp.Function):
            return None
        value = _times(value, (cosine, sine))
    scale = coefficient * modulus
    return scale * value[0], scale * value[1]


def _is_off_the_line(expression: sp.Basic) -> bool:
    """Whether `expression` is a fractional power of a non-real number, which is a
    complex power even where sympy can't tell that its value is not real."""
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Rational)
        and not expression.exp.is_Integer
        and bool(expression.base.is_number)
        and expression.base.is_real is False
    )


def _times(
    first: tuple[sp.Basic, sp.Basic], second: tuple[sp.Basic, sp.Basic]
) -> tuple[sp.Basic, sp.Basic]:
    """The product of two complex numbers given by their parts."""
    (a, b), (c, d) = first, second
    return sp.expand(a * c - b * d), sp.expand(a * d + b * c)


def _root_parts(power: sp.Pow) -> tuple[sp.Basic, sp.Basic] | None:
    """The parts of `(a + b*#i)^(k/2)` for odd `k` and real `a` and `b` made of
    rationals and their roots, `b` of a sign that is proved, or None for another
    power.

    The principal `SQRT(a + b*#i)` has the real part `SQRT((m + a)/2)` and the imaginary
    part `SIGN(b)*SQRT((m - a)/2)`, where `m` is the modulus `SQRT(a^2 + b^2)`. For a
    positive `k` the power is that root times the integer power
    `(a + b*#i)^((k - 1)/2)`, and for a negative one it is the conjugate of the
    power for `-k` over `m^(-k)`, the square of its modulus.
    """
    if power.exp.q != 2:
        return None
    if power.exp < 0:
        found = _root_parts(1 / power)
        if found is None:
            return None
        real, imaginary = found
        square = sp.Abs(power.base) ** (-power.exp.p)
        return sp.expand(real / square), sp.expand(-imaginary / square)
    real, imaginary = power.base.as_real_imag()
    if not (_algebraic_part(real) and _algebraic_part(imaginary)):
        return None
    sign = _known_sign(imaginary) or proved_sign(imaginary)
    if not sign:
        return None
    modulus = sp.sqrt(sp.expand(real**2 + imaginary**2))
    root = (sp.sqrt((modulus + real) / 2), sign * sp.sqrt((modulus - real) / 2))
    whole = sp.expand((real + sp.I * imaginary) ** ((power.exp.p - 1) // 2))
    return _times(whole.as_real_imag(), root)


def _algebraic_part(part: sp.Basic) -> bool:
    """Whether `part` is a real number made of rationals and their real roots."""
    return bool(part.is_number) and all(
        atom.is_Rational for atom in part.atoms(sp.Atom)
    ) and not part.has(sp.I, sp.Function)


def _roots_folded(value: sp.Basic) -> sp.Basic:
    """`value` with the numeric coefficient of each term that has one square root of a
    sum taken under that root, and the largest rational square taken back out of the
    radicand: `2*SQRT(SQRT(2)/2 + 1/2)` is `SQRT(2*SQRT(2) + 2)`, and three times it
    is `3*SQRT(2*SQRT(2) + 2)`. The radicand is written the same way.

    Only rationals and square and fourth roots of positive rationals go in, whose
    squares leave the radicand a sum of square roots.
    """

    def folded(term: sp.Basic) -> sp.Basic:
        factors = sp.Mul.make_args(term)
        roots = [
            factor
            for factor in factors
            if factor.is_Pow and factor.exp is sp.S.Half and factor.base.is_Add
        ]
        if len(roots) != 1 or not roots[0].base.is_number:
            return term
        (root,) = roots
        inside = [
            factor
            for factor in factors
            if factor.is_Rational
            or (factor.is_Pow and factor.base.is_Rational and factor.base > 0
                and factor.exp.is_Rational and factor.exp.q in (2, 4))
        ]
        outside = [factor for factor in factors if factor not in (*inside, root)]
        scale = sp.Mul(*inside)
        sign = -1 if scale < 0 else 1
        radicand = _roots_folded(scale**2 * root.base)
        content, primitive = radicand.primitive()
        # `content` is `square^2*free/q^2` with `free` square-free.
        free = prod(
            prime
            for prime, power in sp.factorint(content.p * content.q).items()
            if power % 2
        )
        square = sp.sqrt(content / free)
        return sign * square * sp.Mul(*outside) * sp.sqrt(sp.expand(free * primitive))

    return sp.Add(*[folded(term) for term in sp.Add.make_args(sp.expand(value))])


def _product_in_rectangular(product: sp.Mul) -> sp.Basic:
    """Write the non-real numeric powers in a product as one number in rectangular
    form, if their arguments add up to an angle whose cosine and sine are plainly
    written.

    The principal `z^r` is `ABS(z)^r*#e^(#i*r*PHASE(z))` for every real `r`, so a
    product of such powers has the product of the moduli and the sum of the angles.
    `(-1)^(1/8)*SQRT(1 + #i)` is `2^(1/4)*#e^(#i*pi/4)`, i.e. `2^(3/4)*(1 + #i)/2`,
    though each factor is an eighth of a turn, whose rectangular form needs nested
    radicals. The roots of rationals beside the powers are multiplied in, so that
    `2^(1/4)*(1 + #i)/2^(3/4)` comes out as `1/2 + #i/2`.
    """
    polar = {
        factor: _polar_form(factor)
        for factor in product.args
        if _is_complex_power(factor) or _is_turn(factor)
    }
    if len(polar) < 2 or None in polar.values():
        return product
    angle = _plain_angle(sp.pi * sp.Add(*[turn for _, turn in polar.values()]))
    if angle is None:
        return product
    cosine, sine = angle
    surds = [
        factor
        for factor in product.args
        if factor.is_Rational
        or (factor.is_Pow and factor.exp.is_Rational and factor.base.is_Rational
            and factor.base > 0)
    ]
    rest = [factor for factor in product.args if factor not in polar and factor not in surds]
    modulus = sp.Mul(*surds, *[modulus for modulus, _ in polar.values()])
    return sp.Mul(*rest) * sp.expand(modulus * (cosine + sp.I * sine))


def _is_turn(expression: sp.Basic) -> bool:
    """Whether `expression` is `#e^(#i*pi*r)` for a rational `r`."""
    return isinstance(expression, sp.exp) and bool(
        (expression.args[0] / (sp.I * sp.pi)).is_Rational
    )


def _polar_form(power: sp.Basic) -> tuple[sp.Basic, sp.Rational] | None:
    """The modulus of a numeric power `z^r` and its principal argument as a multiple of
    pi, or None unless the argument of `z` is a rational multiple of pi that is found
    exactly: the signs of the parts of `z` from their structure, the angle from the
    arctangent of their ratio. `#e^(#i*pi*r)` is its own polar form."""
    if _is_turn(power):
        return sp.Integer(1), power.args[0] / (sp.I * sp.pi)
    real, imaginary = power.base.as_real_imag()
    across, up = _known_sign(real), _known_sign(imaginary)
    if across is None or up is None or not (across or up):
        return None
    if not up:
        modulus, turn = across * real, sp.Integer(0 if across > 0 else 1)
    elif not across:
        modulus, turn = up * imaginary, sp.Rational(up, 2)
    else:
        acute = sp.atan((up * imaginary) / (across * real)) / sp.pi
        if not acute.is_Rational:
            return None
        modulus = sp.sqrt(sp.expand(real**2 + imaginary**2))
        turn = up * (acute if across > 0 else 1 - acute)
    return modulus**power.exp, turn * power.exp


def _is_complex_power(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.base.is_number)
        and bool(expression.exp.is_Rational)
        and expression.is_real is False
    )


def _in_rectangular(expression: sp.Basic, nested: bool = True) -> sp.Basic:
    """A numeric power in rectangular form where its parts are plainly written, or, if
    `nested`, a half-integer power of `a + b*#i` in its parts as `_root_parts` gives
    them."""
    parts = sp.expand_complex(expression)
    if parts != expression and _plainly_written(parts):
        return parts
    if not nested or expression.exp.q != 2:
        return expression
    found = _root_parts(expression)
    if found is None:
        return expression
    real, imaginary = found
    # Term by term, so that the parts of conjugates added together cancel.
    return _roots_folded(real) + sp.Add(
        *(sp.I * term for term in sp.Add.make_args(_roots_folded(imaginary)))
    )


def _symbolic_roots_in_rectangular(expression: sp.Basic) -> sp.Basic:
    """Each square root of a complex sum with a variable in it in rectangular form where
    that holds for every value of the variables (see `_symbolic_root_in_rectangular`).

    Unlike a number's, it is an identity rather than a spelling, so that the normal
    form takes the factor `SQRT(2)` into the root or leaves it out as it does elsewhere:
    `SQRT(x + #i) + SQRT(x - #i)` is `SQRT(2*SQRT(x^2 + 1) + 2*x)`.
    """
    return expression.replace(
        _is_symbolic_complex_root, _symbolic_root_in_rectangular, simultaneous=False
    )


def _is_symbolic_complex_root(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and expression.exp is sp.S.Half
        and expression.base.is_Add
        and not expression.base.is_number
        and expression.base.has(sp.I)
    )


def _symbolic_root_in_rectangular(power: sp.Pow) -> sp.Basic:
    """`SQRT(a + b*#i)` for real `a` and `b` with a variable in them, in rectangular
    form where that holds for every value of the variables, else as it is.

    The principal root is `SQRT(2)*SQRT(r + a)/2 + SQRT(2)*#i*SQRT(r - a)*SIGN(b)/2`,
    with `r = SQRT(a^2 + b^2)`, wherever `b` is not 0, and also where `b` is 0 and `a`
    is not negative. Derive 6 writes it so for any `a` and `b`, but with `SIGN(0) = 0`
    it is wrong at `b = 0` for a negative `a`: `SQRT(-4)` is `2*#i`, and the formula
    gives 0. So it is applied where `b` is proved nonzero, with its sign where that is
    known, or where `a` is proved nonnegative. A `b` proved nonnegative takes the sign
    1 also where it may be 0: there the form is `#i*SQRT(-a)` for a negative `a`, and
    `SQRT(a)` for another, both right. A `b` proved nonpositive doesn't: -1 would give
    `-#i*SQRT(-a)`. The parts must be real as written, each term of the sum real or
    `#i` times a real, so that taking them apart introduces no `RE` or `IM`.
    """
    parts = _plain_parts(power.base)
    if parts is None:
        return power
    real, imaginary = parts
    if imaginary.is_extended_nonnegative:
        sign = sp.S.One
    elif imaginary.is_extended_negative:
        sign = sp.S.NegativeOne
    elif imaginary.is_zero is False or real.is_extended_nonnegative:
        sign = sp.sign(imaginary)
    else:
        return power
    modulus = sp.sqrt(sp.expand(real**2 + imaginary**2))
    half = sp.sqrt(2) / 2
    return half * sp.sqrt(modulus + real) + sp.I * sign * half * sp.sqrt(modulus - real)


def _plain_parts(total: sp.Add) -> tuple[sp.Basic, sp.Basic] | None:
    """The real and imaginary parts of a sum whose every term is real or `#i` times a
    real, both present, or None."""
    real: list[sp.Basic] = []
    imaginary: list[sp.Basic] = []
    for term in total.args:
        coefficient = term.as_coefficient(sp.I)
        if coefficient is not None and coefficient.is_extended_real is True:
            imaginary.append(coefficient)
        elif term.is_extended_real is True:
            real.append(term)
        else:
            return None
    if not (real and imaginary):
        return None
    return sp.Add(*real), sp.Add(*imaginary)


def _plainly_written(value: sp.Basic) -> bool:
    """Whether `value` uses only arithmetic and roots of rationals."""
    return not value.atoms(sp.Function) and all(
        bool(power.base.is_Rational)
        for power in value.atoms(sp.Pow)
        if not power.exp.is_Integer
    )


# SymPy limitation, still in 1.15.0rc3: for real `x` and `y`, `im(2**(x + I*y))` stays
# `2**x*im(2**(I*y))`, and for real `n`, `re(I**n)` and `re((1 + I)**n)` stay as they are.
def _parts_of_powers(expression: sp.Basic) -> sp.Basic:
    """Evaluate `RE(a^z)` and `IM(a^z)` for a constant `a` whose power sympy doesn't
    split: positive with `z` not known to be real, or not real with `z` not a number.

    Sympy splits an exponential (`IM(#e^(#i*y))` is `SIN(y)`) but not a power, giving
    `IM(2^(x + #i*y))` as `2^x*IM(2^(#i*y))` and leaving `RE(#i^n)` as it is. So under
    `RE` and `IM`, such a power is rewritten as `#e^(z*LN(a))`, which is its value on
    the principal branch for every `z`, and which sympy then splits into
    `2^x*SIN(y*LN(2))` and `COS(pi*n/2)`. The spelling rules turn real exponentials
    back into powers. A negative base is left alone, since its power is another under
    the Real branch: `(-8)^(1/3)` is -2 there.
    """
    return expression.replace(
        lambda e: isinstance(e, (sp.re, sp.im)) and _has_complex_power(e.args[0]),
        lambda e: type(e)(e.args[0].replace(_is_split_power, _as_exponential)),
        simultaneous=False,
    )


def _has_complex_power(expression: sp.Basic) -> bool:
    return any(_is_split_power(power) for power in expression.atoms(sp.Pow))


def _is_split_power(expression: sp.Basic) -> bool:
    if not isinstance(expression, sp.Pow):
        return False
    base, exponent = expression.args
    if base.is_positive is True:
        return exponent.is_extended_real is not True
    return bool(base.is_number) and base.is_extended_real is False and not exponent.is_number


def _as_exponential(power: sp.Pow) -> sp.Basic:
    return sp.exp(sp.expand(power.exp * sp.log(power.base)))


def _negative_radicands(expression: sp.Basic) -> sp.Basic:
    """Write a square root of a negative radicand as `#i` times a real root.

    For `u` known to be negative, `u^(p/2)` is `#i^p*(-u)^(p/2)` on the principal
    branch, so `SQRT(z)` is `#i*SQRT(-z)` and `1/SQRT(z)` is `-#i/SQRT(-z)` where `z <
    0`. Sympy already does this for numbers and for some radicands (`SQRT(1/z)` is
    `#i/SQRT(-z)`), and writing every such root the same way lets them cancel.
    """
    return expression.replace(_is_negative_radicand, _imaginary_root, simultaneous=False)


def _is_negative_radicand(expression: sp.Basic) -> bool:
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Rational)
        and expression.exp.q == 2
        and not expression.base.is_number
        and expression.base.is_negative is True
    )


def _imaginary_root(power: sp.Pow) -> sp.Basic:
    return sp.I**power.exp.p * (-power.base) ** power.exp


def _imaginary_phases(expression: sp.Basic) -> sp.Basic:
    """Rewrite `PHASE(#i*u)` as `pi*SIGN(u)/2` for real `u`.

    At zero, where `PHASE` is undefined, this gives 0.
    """
    return expression.replace(
        lambda e: _imaginary_phase(e) is not None,
        lambda e: _imaginary_phase(e),
        simultaneous=False,
    )


def _imaginary_phase(expression: sp.Basic) -> sp.Basic | None:
    if not isinstance(expression, sp.arg):
        return None
    coefficient, rest = expression.args[0].as_coeff_Mul()
    imaginary = [factor for factor in sp.Mul.make_args(rest) if factor is sp.I]
    if len(imaginary) != 1:
        return None
    real = coefficient * rest / sp.I
    if not _real_where_defined(real):
        return None
    return sp.pi * sp.sign(real) / 2


def _complex_constants(expression: sp.Basic) -> sp.Basic:
    """Write numeric powers with complex exponents as their principal values.

    `b^z` is `#e^(z*LN(b))` with the principal logarithm, so `#i^#i` is `#e^(-pi/2)`,
    `(-1)^#i` is `#e^(-pi)` and `(2*#i)^#i` is `#e^(#i*LN(2) - pi/2)`. A positive base
    keeps its shorter power form: `2^#i` stands. An exponential whose imaginary part is a
    rational multiple of pi becomes rectangular when cosine and sine are plainly written,
    as in `_rectangular`: `#e^(#i*pi/3)` is `1/2 + SQRT(3)*#i/2`, while `#e^(#i*pi/5)`
    stands. Sine and cosine of complex numbers are split likewise: `COS(pi/3 + #i)` is
    `COS(pi/3)*COSH(1) - #i*SIN(pi/3)*SINH(1)`.

    This works bottom up, so enclosing expressions are rebuilt around the value:
    `LN(#i^#i)` is `-pi/2`.
    """
    return expression.replace(_is_complex_constant, _principal_value, simultaneous=False)


def _is_complex_constant(expression: sp.Basic) -> bool:
    if isinstance(expression, sp.Pow):
        return bool(
            expression.base.is_number
            and expression.exp.is_number
            and expression.exp.is_real is False
        )
    if isinstance(expression, (sp.exp, sp.sin, sp.cos)):
        argument = expression.args[0]
        return bool(argument.is_number and argument.is_real is False)
    return False


def _principal_value(expression: sp.Basic) -> sp.Basic:
    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        if base.is_positive:
            return expression
        real, imaginary = sp.log(base).as_real_imag()
        logarithm = real + sp.I * imaginary
        return _rectangular_exponential(sp.exp(sp.expand(exponent * logarithm)))
    if isinstance(expression, sp.exp):
        return _rectangular_exponential(expression)
    real, imaginary = expression.args[0].as_real_imag()
    if real == 0:
        return expression
    angle = _plain_angle(real)
    if angle is None:
        return expression
    cosine, sine = angle
    if isinstance(expression, sp.cos):
        return cosine * sp.cosh(imaginary) - sp.I * sine * sp.sinh(imaginary)
    return sine * sp.cosh(imaginary) + sp.I * cosine * sp.sinh(imaginary)


def _rectangular_exponential(power: sp.Basic) -> sp.Basic:
    """`#e^(a + b*#i)` as `#e^a*(COS(b) + #i*SIN(b))`, if those are plainly written."""
    if not isinstance(power, sp.exp):
        return power
    real, imaginary = power.args[0].as_real_imag()
    angle = _plain_angle(imaginary)
    if angle is None:
        return power
    cosine, sine = angle
    return sp.exp(real) * (cosine + sp.I * sine)


def _plain_angle(angle: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """The cosine and sine of a rational multiple of pi if both are plainly written,
    else None."""
    if not (angle / sp.pi).is_Rational:
        return None
    cosine, sine = sp.cos(angle), sp.sin(angle)
    if not (_plainly_written(cosine) and _plainly_written(sine)):
        return None
    return cosine, sine


# -- the kernel layer --------------------------------------------------------
#
# Every rewrite above is a rule about kernels: the trigonometric, logarithmic,
# exponential, sign, arc and radical calls an expression is a rational function of.
# Three tables, applied by one driver, decide where each is used: identities tried in
# every mode and kept if they pay; directions requested by mode settings; and spelling
# conventions applied after the normal form. The output vocabulary is the one spelling
# applied first, because the identities are stated in it: `TANH(z)` becomes
# `(#e^(2*z) - 1)/(#e^(2*z) + 1)` only if written as exponentials before denominators
# are cleared.


class _Rule(NamedTuple):
    """One kernel-layer rewrite, with its name and the reason for it.

    `kept` decides whether to take the result: `_gated` keeps it if it pays, `forced`
    always. `yields_to` names a mode setting for which this rule is the Auto behavior,
    so it is skipped when that setting isn't Auto: `1/COS(x)^2` becomes `TAN(x)^2 + 1`
    only while Trigpower is Auto, not under Cosines.
    """

    name: str
    rewrite: Rewrite
    kept: Callable[[sp.Basic, Rewrite], sp.Basic]
    reason: str
    yields_to: str | None = None
    #: A rule for the form of exact answers only: under Approximate the numbers it
    #: would rewrite are approximations, which another form would round again.
    exact_only: bool = False
    #: The work the rule may do (see `budget.REWRITING`).
    work: int = budget.REWRITING


def _rewritten(
    expression: sp.Basic, context: Context, logarithms: bool = True
) -> sp.Basic:
    """Reduce the kernels: apply every identity that pays, then every requested
    direction.

    Works on the vocabulary `_by_definition` produces, and runs before the normal form,
    which tidies up the sums the rules leave.

    A lone variable or rational number is returned at once. It is no kernel and holds
    none: every rule here rewrites a call, a power, a sum or a product, or a constant
    such as `#i` or `pi`, and leaves anything else as it is. A test whose sides differ
    by a variable, as `x = 0` does, asks for just that, and a program asks it at each
    pass of a loop.

    Without `logarithms` the logarithm rules are left out, for the logarithm rules
    themselves to see what the others make of an argument (see `_JoinCheck`).
    """
    if isinstance(expression, sp.Symbol) or expression.is_Rational:
        return expression
    if expression.has(sp.MatrixExpr, Vector):
        return forced(expression, _distributed)
    # Before the definitions, which turn its hyperbolic leftovers into exponentials.
    expression = forced(expression, _complex_constants)
    expression = forced(expression, _symmetries)
    expression = _by_definition(expression)
    expression = _applied(expression, _IDENTITIES, context)
    for setting, directions in _DIRECTED.items():
        if setting == "logarithm" and not logarithms:
            continue
        rules = directions.get(getattr(context, setting), ())
        expression = _applied(expression, rules, context)
    # Not in the tables, whose rules don't see the order list. Following the original,
    # the exponential stays under Collect.
    if context.exponential != Direction.COLLECT:
        expression = forced(
            expression, lambda e: _powers_of_logarithms(e, context.order)
        )
    return expression


#: Heads that remain in an answer as unevaluated integrals, sums and products.
_STANDING = (sp.Integral, sp.Sum, sp.Product)


def _rewritten_beside_standing(expression: sp.Basic, context: Context) -> sp.Basic:
    """`_rewritten`, but rewriting unevaluated integrals, sums and products in a sum
    separately from the other terms.

    An unevaluated integral is a separate term, as in `INT(x/SIN(a*x), x)` plus an
    antiderivative. Rewritten together, the sum may be put over a common denominator,
    pulling the integral under it and printing it twice.

    An expression larger than `_REWRITTEN` nodes is left to the normal form: on it,
    each of the dozens of rules walks it all, and Derive too does bounded work on a
    large value.
    """
    if larger_than(expression, _REWRITTEN):
        return expression
    if not isinstance(expression, sp.Add):
        return _retried(_rewritten(expression, context), context)
    standing = [term for term in expression.args if term.has(*_STANDING)]
    if not standing or len(standing) == len(expression.args):
        return _retried(_rewritten(expression, context), context)
    rest = sp.Add(*(term for term in expression.args if not term.has(*_STANDING)))
    return _rewritten(rest, context) + sp.Add(
        *(_retried(_rewritten(term, context), context) for term in standing)
    )


#: The size, in nodes (see `rewriting.larger_than`), above which Simplify leaves out
#: the kernel rewrites. In the test suite no expression larger than 2,000 nodes is
#: changed by them, and in the recorded worksheets that compute none larger than
#: 25,497; those that ran out of time rewrote expressions of 50,000 to 200,000 nodes
#: again and again, in programs that grow a value at each step.
_REWRITTEN = 30_000

#: Heads `_retried` tries again after the rewrites.
_RETRIED = (sp.Integral, Antidifference)


def _retried(expression: sp.Basic, context: Context) -> sp.Basic:
    """The rewritten expression with each unevaluated integral or antidifference tried
    again, since the rewrites may have changed its integrand into one that integrates.
    RECUREQN.MTH's `LIN2_CCF` sums a quotient over `SIN(t)^2 + COS(t)^2`, which the
    rewrites reduce to a sum of cosines.

    `INT(SQRT(1 - SIN(t)^2), t, 0, pi/2)` is 1 once its integrand is `ABS(COS(t))`, and
    `INT(SQRT(SIN(x)^2 + COS(x)^2), x)` is `x` once it is 1. The normal form doesn't
    reach into an integral, so an integral still left is tried with its integrand in
    normal form, but kept as it was unless that answers it. An integral the rewrites
    left alone is answered from the cache, and one whose answer contains it again, as
    the else case of a conditional, stays. An answer is rewritten in turn, but its own
    unevaluated integrals are not tried again.

    A limit around an integral is taken again too, innermost first, if the integral
    changed: SURFACE_AREA in INT_APPS.MTH integrates a `LIM` of an inner integral.
    """

    def retried(e: sp.Basic) -> sp.Basic:
        if not e.has(*_RETRIED):
            return e
        arguments = [retried(argument) for argument in e.args]
        changed = any(new is not old for new, old in zip(arguments, e.args))
        rebuilt = e.func(*arguments) if changed else e
        if isinstance(e, _RETRIED) or (isinstance(e, sp.Limit) and changed):
            return tried(rebuilt)
        return rebuilt

    def tried(head: sp.Basic) -> sp.Basic:
        answer = _evaluate(head, context)
        if answer == head and isinstance(head, _RETRIED):
            answer = normalized(head)
        return head if answer.has(head) else answer

    def normalized(head: sp.Basic) -> sp.Basic:
        function, *rest = head.args
        normal = normal_form(function, context.order, over_numbers=False)
        if normal == function:
            return head
        answer = _evaluate(head.func(normal, *rest), context)
        return head if answer.has(type(head)) else answer

    if not expression.has(*_RETRIED):
        return expression
    again = forced(expression, retried)
    return expression if again == expression else _rewritten(again, context)


def _spelled(expression: sp.Basic, context: Context) -> sp.Basic:
    """Apply Derive's spelling conventions after the normal form.

    Running last means nothing rewrites them afterwards. Each is the form Derive prints,
    shorter or not: `1/COS(x)^2` is `TAN(x)^2 + 1`, and `LN(256)` is `8*LN(2)`.
    """
    if expression.has(sp.MatrixExpr, Vector):
        return expression
    return _applied(expression, _SPELLINGS, context)


def _decimal_coefficients(expression: sp.Basic) -> sp.Basic:
    """A product of a number and a sum, as decimals show it best.

    The normal form takes the terms' common denominator out of a sum, so `a*(3.1*x +
    3.2*y)` is `a*(31*x + 32*y)/10`, which a decimal notation would write `0.1*a*(31*x
    + 32*y)`, and `412.9563894*a*(x + y)` comes out as `2*10^-7*a*(2.064781947*10^9*x
    + ...)`. In a decimal notation the number goes in front only with the whole content
    of the sum, leaving it with coefficients 1 and -1; otherwise it goes into the sum.
    Either only where the numbers it makes are decimals that terminate, such as typed
    ones: other rationals are approximations, which a new form would round again.
    """

    def spelled(product: sp.Basic) -> sp.Basic:
        if not product.free_symbols:
            # A number is approximated as a whole, however it is written.
            return product
        coefficient, rest = product.as_coeff_Mul()
        factors = sp.Mul.make_args(rest)
        sums = [factor for factor in factors if factor.is_Add]
        if not coefficient.is_Rational or coefficient.q == 1 or len(sums) != 1:
            return product
        numbers = [term.as_coeff_Mul()[0] for term in sums[0].args]
        if not all(number.is_Rational for number in numbers):
            return product
        others = [factor for factor in factors if factor is not sums[0]]
        content, primitive = sums[0].as_content_primitive()
        if all(abs(term.as_coeff_Mul()[0]) == 1 for term in primitive.args):
            if not _terminating(coefficient * content):
                return product
            return sp.Mul(coefficient * content, *others, primitive, evaluate=False)
        spread = [coefficient * term for term in sums[0].args]
        if not all(_terminating(term.as_coeff_Mul()[0]) for term in spread):
            # Spread, the coefficients would be decimals cut short: `-0.00857*t^2*(38*t^8
            # - ...)` keeps its form at three digits.
            return product
        return sp.Mul(*others, sp.Add(*spread)) if others else sp.Add(*spread)

    def _terminating(number: sp.Basic) -> bool:
        if not number.is_Rational:
            return False
        denominator = int(number.q)
        for prime in (2, 5):
            while denominator % prime == 0:
                denominator //= prime
        return denominator == 1

    return expression.replace(lambda e: isinstance(e, sp.Mul), spelled)


def _applied(
    expression: sp.Basic, rules: tuple[_Rule, ...], context: Context
) -> sp.Basic:
    for rule in rules:
        if rule.yields_to is not None and getattr(context, rule.yields_to) != "Auto":
            continue
        if rule.exact_only and context.precision is Precision.APPROXIMATE:
            continue
        rewrite = rule.rewrite
        if rewrite is _extracted_powers and context.branch is Branch.ANY:
            rewrite = _any_extracted_powers
        elif rewrite in _LOGARITHM_REWRITES:
            rewrite = partial(rewrite, context=context)
        elif rewrite is _collected_powers or rewrite is _collected_by_pieces:
            rewrite = partial(rewrite, order=context.order)
        elif rewrite is _simpler_arcs:
            rewrite = partial(rewrite, context=context)
        expression = _within_budget(expression, rule.kept, rewrite, rule.work)
    return expression


def _bounded(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """`rewrite` applied regardless of cost, but within the work one rewrite may do
    (see `budget.REWRITING`): one of Simplify's own steps, each an identity, so leaving
    it out leaves the expression as correct as it was."""
    return _within_budget(expression, forced, rewrite)


def _within_budget(
    expression: sp.Basic,
    kept: Callable[[sp.Basic, Rewrite], sp.Basic],
    rewrite: Rewrite,
    work: int = budget.REWRITING,
) -> sp.Basic:
    """`kept(expression, rewrite)`, or `expression` if the rule runs out of `work`, the
    work one rewrite may do (see `budget.REWRITING`)."""
    found = within(work, lambda: kept(expression, rewrite))
    return expression if found is None else found


def _one_denominator(expression: sp.Basic) -> sp.Basic:
    """`radsimp`, with a reciprocal exponential multiplied back into its sum.

    Sympy takes `#e^(-z)` as a denominator, so `radsimp` puts `#e^z/2 + #e^(-z)/2` over
    `#e^z` as `(#e^(2*z) + 1)*#e^(-z)/2`, which is shorter. Derive keeps the
    exponentials as separate terms, as COSH's definition gives them: `COSH(1/COS(x))`
    is `#e^(1/COS(x))/2 + #e^(-1/COS(x))/2`. A denominator under a denominator stays
    cleared: `1/(#e^z + #e^(-z))` is `#e^z/(#e^(2*z) + 1)`.

    A root of a power or product that may be negative is opaque to `radsimp`, which
    takes `SQRT(v^3)` for `v^(3/2)`: for a negative `v` they are conjugates, so
    `(SQRT(v^3) + 1)/(v^(3/2) + 1)` is not 1. So is a power like `v^(3/2)` itself,
    which `radsimp` writes as `SQRT(v^3)`.

    Numeric denominators alone are not gathered: `radsimp` would put `a/2 + b/3` over
    6, which is shorter only by the divisions it saves, and sympy spreads the 6 over the
    terms again whenever it builds a sum from it. The rules after this one would then
    count their results longer for that alone: in a sum of several sines with
    fractional coefficients, `trigsimp` writes `SIN(pi*(t/3 - 11/2))` as `COS(pi*t/3)`,
    but with its coefficients spread over the terms again the result is no shorter than
    the quotient, and the cosine would not be taken.
    """
    found = _radsimp_opened(expression)
    return expression if _numbers_distributed(found) == expression else found


def _numbers_distributed(expression: sp.Basic) -> sp.Basic:
    """`expression` with each product of a number and a sum multiplied out, as sympy
    builds it: `(3*a + 2*b)/6` is `a/2 + b/3`."""
    return expression.replace(
        lambda e: e.is_Mul and e.args[0].is_Rational and any(f.is_Add for f in e.args),
        lambda e: sp.Mul(*e.args),
    )


# SymPy issue, still in 1.15.0rc3: radsimp takes `sqrt(v**3)` and `v**(3/2)` for equal,
# which they aren't for negative `v`: `radsimp((sqrt(v**3) + 1)/(v**(3/2) + 1))` is 1,
# though at `v = -1` the quotient is `I`. The same cause as item R2 of
# https://github.com/sympy/sympy/issues/31283.
def _radsimp_opened(expression: sp.Basic) -> sp.Basic:
    """`radsimp`, with reciprocal exponentials multiplied back and roots that may be
    negative hidden from it (see `_one_denominator`)."""
    hidden = {
        power: sp.Dummy("root")
        for power in sp.ordered(expression.atoms(sp.Pow))
        if _root_of_compound(power) or _power_of_root(power)
    }
    if not hidden:
        return _exponentials_distributed(sp.radsimp(expression))
    shown = {dummy: power for power, dummy in hidden.items()}
    rationalized = sp.radsimp(expression.xreplace(hidden))
    return _exponentials_distributed(rationalized.xreplace(shown))


def _root_of_compound(power: sp.Pow) -> bool:
    """Whether `power` is a root of a power or product not known to be nonnegative,
    which `radsimp` may split or merge with other roots as if it were."""
    base, exponent = power.args
    return (
        not exponent.is_integer
        and (base.is_Pow or base.is_Mul)
        and base.is_nonnegative is not True
    )


def _power_of_root(power: sp.Pow) -> bool:
    """Whether `power` is a power of a root, like `v^(3/2)`, of a base not known to be
    nonnegative."""
    base, exponent = power.args
    return (
        exponent.is_Rational
        and not exponent.is_Integer
        and abs(exponent.p) != 1
        and base.is_nonnegative is not True
    )


def _polynomials_distributed(expression: sp.Basic) -> sp.Basic:
    """`_exponentials_distributed` for products of nothing else but numbers, of sums
    without symbolic denominators, as the normal form leaves `SINH(2*x)/COSH(x)`:
    `(#e^(2*x) - 1)*#e^(-x)` is `#e^x - #e^(-x)`."""
    return _exponentials_distributed(expression, polynomial=True)


def _exponentials_distributed(
    expression: sp.Basic, polynomial: bool = False
) -> sp.Basic:
    """Every product of a reciprocal exponential and a sum of exponentials multiplied
    out, each term's powers collected; with `polynomial`, only products of nothing else
    but numbers, of sums whose terms have numeric denominators."""

    def exponential(node: sp.Basic) -> bool:
        return isinstance(node, sp.exp) or (
            isinstance(node, sp.Pow) and node.base.is_number and not node.exp.is_Number
        )

    def reciprocal(node: sp.Basic) -> bool:
        exponent = exponential(node) and node.as_base_exp()[1]
        return bool(exponent) and bool(exponent.free_symbols) and (
            exponent.could_extract_minus_sign()
        )

    def of_exponentials(factor: sp.Basic) -> bool:
        base, exponent = factor.as_base_exp()
        return (
            base.is_Add
            and exponent.is_Integer
            and exponent > 0
            and any(map(exponential, sp.preorder_traversal(base)))
            and not (polynomial and any(map(divided, base.args)))
        )

    def divided(term: sp.Basic) -> bool:
        return any(
            factor.is_Pow
            and factor.exp.is_negative
            and not factor.base.is_number
            and not exponential(factor)
            for factor in sp.Mul.make_args(term)
        )

    def spread(product: sp.Basic) -> bool:
        return (
            product.is_Mul
            and any(map(reciprocal, product.args))
            and any(map(of_exponentials, product.args))
            and not (polynomial and any(map(other, product.args)))
        )

    def other(factor: sp.Basic) -> bool:
        return not (factor.is_number or reciprocal(factor) or of_exponentials(factor))

    def spread_out(product: sp.Basic) -> sp.Basic:
        terms = sp.Add.make_args(
            sp.expand(product, power_base=False, power_exp=False, log=False)
        )
        return sp.Add(*(sp.powsimp(term) for term in terms))

    if not expression.has(sp.exp, sp.Pow):
        return expression
    return expression.replace(spread, spread_out)


def _powers_of_e(expression: sp.Basic) -> sp.Basic:
    """Each sum of rational multiples of integer powers of `#e`, one of them negative,
    written as the lowest power times a polynomial in `#e`, unless it is part of a
    larger sum, which the normal form would multiply out again.

    Exponentials of variables stay separate terms (`_exponentials_distributed`), but
    `#e` to a number is a constant that Derive collects like a variable over its
    denominator: `COS(pi + #i)` is `-#e^(-1)*(#e^2 + 1)/2`, and `INT(x*#e^(-x), x, 0,
    1)` is `#e^(-1)*(#e - 2)`. In a logarithm's argument the power comes out as a
    term: `LN(1 - #e^(-1))` is `LN(#e - 1) - 1`.
    """

    def power(term: sp.Basic) -> tuple[sp.Rational, int] | None:
        coefficient, rest = term.as_coeff_Mul()
        if not coefficient.is_Rational:
            return None
        if rest == 1:
            return coefficient, 0
        base, exponent = rest.as_base_exp()
        if base is not sp.E or not exponent.is_Integer:
            return None
        return coefficient, int(exponent)

    def laurent(total: sp.Basic) -> bool:
        if not total.is_Add:
            return False
        powers = [power(term) for term in total.args]
        return None not in powers and min(k for _, k in powers) < 0

    def collected(total: sp.Basic) -> sp.Basic:
        powers = [power(term) for term in total.args]
        lowest = min(k for _, k in powers)
        inner = sp.Add(*(c * sp.E ** (k - lowest) for c, k in powers))
        content, primitive = inner.primitive()
        if max(powers, key=lambda p: p[1])[0] < 0:
            content, primitive = -content, -primitive
        factors = (content, sp.exp(lowest), primitive) if content != 1 else (
            sp.exp(lowest), primitive
        )
        return sp.Mul(*factors, evaluate=False)

    def walked(node: sp.Basic, in_sum: bool) -> sp.Basic:
        if node.is_Atom:
            return node
        if node.is_Add and not in_sum and laurent(node):
            return collected(node)
        if isinstance(node, sp.log) and len(node.args) == 1 and laurent(node.args[0]):
            # The power of `#e` is positive, so it leaves the logarithm.
            powers = [power(term) for term in node.args[0].args]
            lowest = min(k for _, k in powers)
            rest = sp.Add(*(c * sp.E ** (k - lowest) for c, k in powers))
            return sp.log(rest) + lowest
        inner = node.is_Add or (in_sum and node.is_Mul)
        args = [walked(arg, inner) for arg in node.args]
        return node.func(*args) if args != list(node.args) else node

    if not expression.has(sp.E, sp.exp):
        return expression
    return walked(expression, False)


def _collected_by_pieces(
    expression: sp.Basic, order: Sequence[str] = ORDER_LIST
) -> sp.Basic:
    """Collect the terms of a sum by their piecewise factors: one polynomial beside each
    `SIGN(u)`, `ABS(u)` or standing `CHI` call, as a spline is written.

    `5*x^3*SIGN(x)/76 + 33*ABS(x)/76 + SIGN(x)/2` is `(5*x^3 + 33*x + 38)*SIGN(x)/76`:
    `ABS(u)` is `u*SIGN(u)` where `SIGN(u)` stands beside it. A sum without two terms
    over the same piecewise factor is left alone, and so is one where such a factor's
    terms are no polynomial, as an antiderivative counting arches with `FLOOR` is.

    Each collected product is written in normal form, which Simplify would otherwise
    give it the next time: `x^3*SIGN(3 - x)/3 - 9*SIGN(3 - x)` is `(x^3/3 - 9)*SIGN(3 -
    x)`, as `(x^3 - 27)*SIGN(3 - x)/3` is.
    """
    if not expression.has(sp.sign, sp.Abs, AppliedUndef):
        return expression

    def piece(factor: sp.Basic) -> bool:
        base = factor.base if factor.is_Pow and factor.exp.is_Integer else factor
        if isinstance(base, (sp.sign, sp.Abs)):
            return not base.args[0].is_number
        return isinstance(base, AppliedUndef) and base.func.__name__ == "CHI"

    def collected(total: sp.Add) -> sp.Basic:
        signs = {
            factor.args[0]
            for term in total.args
            for factor in sp.Mul.make_args(term)
            if isinstance(factor, sp.sign)
        }
        groups: dict[sp.Basic, list[sp.Basic]] = {}
        for term in total.args:
            if signs:
                term = term.xreplace(
                    {
                        bars: bars.args[0] * sp.sign(bars.args[0])
                        for bars in sp.Mul.make_args(term)
                        if isinstance(bars, sp.Abs) and bars.args[0] in signs
                    }
                )
            kernel, rest = [], []
            for factor in sp.Mul.make_args(term):
                (kernel if piece(factor) else rest).append(factor)
            groups.setdefault(sp.Mul(*kernel), []).append(sp.Mul(*rest))
        collected = []
        for kernel, parts in groups.items():
            together = sp.Add(*parts)
            if kernel == 1 or len(parts) < 2:
                collected.extend(part * kernel for part in parts)
            elif not together.is_polynomial(*together.free_symbols):
                return total
            else:
                content, rest = together.as_content_primitive()
                product = _keep_coeff(content, rest) * kernel
                collected.append(normal_form(product, order, over_numbers=False))
        if all(len(parts) < 2 for kernel, parts in groups.items() if kernel != 1):
            return total
        return sp.Add(*collected)

    return expression.replace(
        lambda e: e.is_Add
        and any(piece(f) for t in e.args for f in sp.Mul.make_args(t)),
        collected,
    )


def _cotangents(expression: sp.Basic) -> sp.Basic:
    """Each reciprocal power of a tangent written as a power of the cotangent, which
    Derive prints: `1/TAN(x)` is `COT(x)`. Not where the same tangent stands elsewhere
    in the product, as in `(TAN(x)^2 - 1)/TAN(x)`, which would mix the two."""

    def reciprocal(factor: sp.Basic) -> bool:
        return (
            factor.is_Pow
            and isinstance(factor.base, sp.tan)
            and factor.exp.is_Integer
            and factor.exp < 0
        )

    def written(node: sp.Basic) -> sp.Basic:
        if node.is_Atom:
            return node
        if reciprocal(node):
            return sp.cot(node.base.args[0]) ** -node.exp
        if not node.is_Mul:
            args = [written(arg) for arg in node.args]
            return node.func(*args) if args != list(node.args) else node
        factors = []
        for factor in node.args:
            others = [other for other in node.args if other is not factor]
            if reciprocal(factor) and not any(o.has(factor.base) for o in others):
                factors.append(sp.cot(factor.base.args[0]) ** -factor.exp)
            elif reciprocal(factor):
                factors.append(factor)
            else:
                factors.append(written(factor))
        return sp.Mul(*factors)

    if not expression.has(sp.tan):
        return expression
    return written(expression)


def _combinatorial(expression: sp.Basic) -> sp.Basic:
    """`combsimp`, if the expression is combinatorial and small enough.

    Not where a binomial `COMB(n, k)` has `n - k` a negative integer and `k` may be 0:
    `combsimp` makes it 0, but `COMB(k - 1, k)` is 1 at `k = 0`.

    Factorials are also tried with the powers of one base beside them combined, which
    the power rules do only after this one: in `(1 - x)^(-k - 1)*(k + 1)*k!/(1 - x) -
    (1 - x)^(-k - 2)*(k + 1)!` the two factorials multiply one power and cancel, which
    `combsimp` sees only once that power is written once. The shorter result is kept.
    """
    if not expression.has(*_COMBINATORIAL) or sp.count_ops(expression) > _COMBSIMP:
        return expression
    # SymPy issue, in 1.14 (1.15 not checked): `gammasimp` reduces every gamma of a
    # fraction to one of a number in (0, 1) with `expand_func`, which multiplies the
    # factors out as a polynomial in a dummy variable, so `combsimp((10^6/3)!)` doesn't
    # return in minutes. `_numeric` reduces the nearer ones first, at no such cost.
    if _has_far_factorial(expression):
        return expression
    for binomial in expression.atoms(sp.binomial):
        top, bottom = binomial.args
        below = top - bottom
        if below.is_integer and below.is_negative and bottom.is_zero is not False:
            return expression
    simplified = sp.combsimp(expression)
    combined = sp.powsimp(expression, combine="exp")
    if combined == expression:
        return simplified
    candidate = sp.combsimp(combined)
    return candidate if pays(candidate, simplified) else simplified


def _on_powers(rewrite: Rewrite) -> Rewrite:
    """`rewrite`, but only if it changed some power.

    The power rules rebuild every product, and sympy distributes numbers over sums on
    construction: `powsimp` turns `3*x^2*(2*y + 1)` into `x^2*(6*y + 3)` without
    collecting anything. Derive keeps the original, so if the powers are unchanged, so
    is the expression.
    """

    def run(expression: sp.Basic) -> sp.Basic:
        candidate = rewrite(expression)
        if candidate.atoms(sp.Pow, sp.exp) == expression.atoms(sp.Pow, sp.exp):
            return expression
        return candidate

    return run


def _powers_expanded(expression: sp.Basic, head: type) -> sp.Basic:
    """`expression` with each integer power of a sum of calls of `head` expanded, as
    `Trigpower` writes its result as a polynomial: `(1 - COS(x)^2)^2` is
    `COS(x)^4 - 2*COS(x)^2 + 1`."""
    return expression.replace(
        lambda e: e.is_Pow
        and e.exp.is_Integer
        and e.exp > 1
        and e.base.is_Add
        and e.base.has(head),
        sp.expand,
    )


def _powers_into_exponentials(expression: sp.Basic) -> sp.Basic:
    """Under `Exponential := Collect`, a power `u^a` with a symbolic exponent standing
    in a product with an exponential is drawn into it as `#e^(a*LN(u))`, where `u` is
    known to be positive: `x^a*#e^(b + c)` is `#e^(a*LN(x) + b + c)` for positive `x`.
    For other `u` the identity fails (at 0, or for a negative `u`), so it stays."""

    def drawn(product: sp.Basic) -> sp.Basic:
        exponents = [
            factor.args[0] for factor in product.args if isinstance(factor, sp.exp)
        ]
        drawn_in = [
            factor
            for factor in product.args
            if factor.is_Pow
            and not factor.exp.is_number
            and factor.base.is_positive
            and factor.base is not sp.E
        ]
        if not exponents or not drawn_in:
            return product
        exponents += [power.exp * sp.log(power.base) for power in drawn_in]
        rest = [
            factor
            for factor in product.args
            if not isinstance(factor, sp.exp) and factor not in drawn_in
        ]
        return sp.Mul(*rest) * sp.exp(sp.Add(*exponents))

    return expression.replace(lambda e: e.is_Mul and e.has(sp.exp), drawn)


#: Identities tried in every mode. Gated ones are kept when `pays` says the result is
#: simpler; forced ones always apply, since gating would keep a side that is merely no
#: longer.
_IDENTITIES = (
    _Rule("arcs off the line", arcs_off_the_line, forced,
          "ASIN(2) is pi/2 - #i*LN(SQRT(3) + 2): a complex value in rectangular form"),
    _Rule("parts of powers", _parts_of_powers, forced,
          "IM(2^(x + #i*y)) is 2^x*SIN(y*LN(2)): a power of a positive base splits"),
    _Rule("imaginary phases", _imaginary_phases, forced,
          "PHASE(#i*x) is pi*SIGN(x)/2 for a real x"),
    _Rule("negative radicands", _negative_radicands, forced,
          "SQRT(z) is #i*SQRT(-z) for a negative z"),
    _Rule("rectangular roots", _symbolic_roots_in_rectangular, forced,
          "SQRT(x + #i) is SQRT(2)*SQRT(SQRT(x^2 + 1) + x)/2 + "
          "SQRT(2)*#i*SQRT(SQRT(x^2 + 1) - x)/2 for a real x"),
    _Rule("signs", folded_signs, forced,
          "ABS(u)*SIGN(u) is u and u/ABS(u) is SIGN(u), for a real u"),
    _Rule("signs of reciprocals", _signs_of_reciprocals, forced,
          "SIGN(1/u) is SIGN(u), and SIGN(1/ABS(u)) is 1 wherever it is defined"),
    _Rule("odd functions of signs", odd_functions_of_signs, forced,
          "ATAN(x)*SIGN(x) is ATAN(ABS(x)) for a real x: the function is odd"),
    _Rule("paired signs", _paired_signs, forced,
          "ABS(x*ATAN(x)) is x*ATAN(x): factors whose signs cancel need no bars"),
    _Rule("conjugate pairs", _conjugate_pairs, forced,
          "CONJ(z)*z is ABS(z)^2"),
    _Rule("phases of positive values", _phases_of_positive_values, forced,
          "ATAN(0, 4 - 3*COS(t)^2) is 0: the angle of a value positive for every "
          "value of its variables"),
    _Rule("powers of one unit", _powers_of_one_unit, _gated,
          "(12*SQRT(2) + 17)^n is (SQRT(2) + 1)^(4*n): powers of one positive real "
          "number written over it"),
    _Rule("exponentials beside waves", _exponentials_as_waves, _gated,
          "#e^(-#i*u) + #i*SIN(u) is COS(u): an exponential of an imaginary angle "
          "written as waves where a sine or cosine of the angle stands beside it"),
    _Rule("polar logarithms", polar_logarithms, forced,
          "LN(ABS(z)) + #i*PHASE(z) is LN(z): a logarithm's parts joined"),
    _Rule("combinatorial", _combinatorial, _gated,
          "a ratio of factorials is a binomial or a polynomial when it is shorter"),
    # The arc and angle rules are our own: sympy doesn't collect these arcs, shorten
    # their arguments, or have rules spanning two angles.
    _Rule("simpler arcs", _simpler_arcs, _gated,
          "ASIN(u/SQRT(u^2 + 1)) is ATAN(u): an arc about the shorter argument"),
    _Rule("complementary arcs", _complementary_arcs, forced,
          "ASIN(u) + ACOS(u) is pi/2 and ATAN(u) + ATAN(1/u) is pi*SIGN(u)/2"),
    _Rule("arctangent sums", _arc_tangent_sums, forced,
          "ATAN(2) + ATAN(3) is 3*pi/4: arctangents of numbers added up"),
    _Rule("arc multiples", _arc_multiples, forced,
          "SIN(2*ACOS(x)) is 2*x*SQRT(1 - x^2): a call of a multiple of an arc"),
    _Rule("logarithmic powers", _logarithmic_powers, forced,
          "3^LN(2) is 2^LN(3): a power to a logarithm written over the smaller base"),
    _Rule("half-angle roots", _half_angle_roots, _gated,
          "SQRT((1 + COS(6))/2) is -COS(3): a root of 1 + COS(u) over the half angle"),
    _Rule("half angles", _half_angles, _gated,
          "calls of fractional multiples of one angle cancel written about it",
          work=budget.TRIGONOMETRIC),
    _Rule("one spelling of radicands", _one_spelling_of_radicands, forced,
          "SQRT((d + 1)*(d - 1))/SQRT(d^2 - 1) is 1: one radicand spelled one way"),
    _Rule("joined roots", _joined_roots, forced,
          "SQRT(s)*SQRT(1 - 1/s) is SQRT(s - 1): roots whose radicands cancel joined, "
          "where that holds for every real value"),
    _Rule("combined radicands", _combined_radicands, forced,
          "SQRT(a + b^2/c) is ABS(b')/SQRT(c') when its radicand over one denominator "
          "factors with squares", exact_only=True),
    _Rule("denested", _denested, _unnested,
          "SQRT(5 + SQRT(24)) is SQRT(2) + SQRT(3): each radical denested"),
    _Rule("flattened", _flattened, _gated,
          "a constant over nested radicals reduced in the field its surds span"),
    _Rule("rationalized", _rationalized, _gated,
          "the coefficient 1/(SQRT(2) + 1) of a term is SQRT(2) - 1"),
    _Rule("trigonometric constants", _trigonometric_constants, _gated,
          "COS(pi/9)*COS(2*pi/9)*COS(4*pi/9) is 1/8: values of rational angles"),
    _Rule("conjugate products", _conjugate_products, _gated,
          "(SQRT(a) + 1)*(SQRT(a) - 1) is a - 1: conjugates over a root multiplied out"),
    _Rule("root products", _root_products, _gated,
          "x^(1/3)*(1 - x^(2/3)) is x^(1/3) - x: roots outside a sum joined with its "
          "own"),
    _Rule("over roots", _over_roots, _gated,
          "a quotient in x and SQRT(y) cancels: (x*SQRT(y) + y)/(x + SQRT(y)) is SQRT(y)"),
    _Rule("over conjugates", _over_conjugates, _gated,
          "(x + 1)/(SQRT(x + 2) + 1) is SQRT(x + 2) - 1: a denominator linear in one "
          "root multiplied by its conjugate, where that cancels"),
    _Rule("over surds", _over_surds, _gated,
          "a quotient cancels over the numeric roots in it: (x^2 - 2)/(x - SQRT(2))"),
    _Rule("over sines", _over_sines, _realized,
          "(#e^(#i*x) + #e^(-#i*x))/2 is COS(x): imaginary exponentials of real angles"),
    _Rule("over exponentials", _over_exponentials, _gated,
          "(#e^x - 1)/(#e^(x/2) + 1) is #e^(x/2) - 1: exponentials over one measure"),
    _Rule("one denominator", _one_denominator, _gated,
          "a denominator under a denominator is cleared, #e^(-z) put over #e^z"),
)

#: The logarithm rules of each direction (see `_logarithm_sums`), which `_applied`
#: gives the context.
_LOGARITHM_RULES = {
    direction: _nonnegatively(_logarithm_sums(direction)) for direction in Direction
}
_LOGARITHM_REWRITES = frozenset(_LOGARITHM_RULES.values())

#: Directions, keyed by mode setting and value. Auto rules mean "only where it
#: cancels" and are gated; Collect and Expand are instructions and forced. No rule
#: ignores domains: the logarithm rules are sympy's without `force`, run under
#: `_nonnegatively`, and the power rules keep sympy's validity check for
#: `(#e^z)^k -> #e^(k*z)`. Only the direction is chosen here.
_DIRECTED: dict[str, dict[str, tuple[_Rule, ...]]] = {
    # Principal is sympy's convention; Real makes `(-8)^(1/3)` -2, and Any drops the
    # domain checks from the power rules, so `SQRT(x^2)` is `x`.
    "branch": {
        Branch.REAL: (
            _Rule("real roots", _real_roots, forced,
                  "an odd root of a negative number is its real root"),
        ),
        Branch.ANY: (
            _Rule("any powdenest", lambda e: sp.powdenest(e, force=True), forced,
                  "a power of a power is one power, whatever the base"),
            _Rule("any powsimp", _any_powsimp, forced,
                  "powers over one exponent are one power, whatever the bases"),
            _Rule("any perfect powers", _any_perfect_powers, forced,
                  "SQRT(PHI(x)^2 - 2*PHI(x) + 1) is PHI(x) - 1, whatever PHI(x) is"),
        ),
    },
    "trigonometry": {
        Direction.AUTO: (
            _Rule("pythagorean", _pythagorean, _fewer_terms,
                  "SIN(z)^2 + COS(z)^2 is 1, in sums of any size"),
            _Rule("trigsimp", _trigsimp, _gated,
                  "trigonometric identities, where they cancel something",
                  work=budget.TRIGONOMETRIC),
            _Rule("multiple angles", _multiple_angles, _cancelled,
                  "SIN(3*x)/SIN(x) is 2*COS(2*x) + 1: multiples of one angle reduced"),
        ),
        Direction.COLLECT: (
            _Rule("vanishing sums", _trigsimp, _vanished,
                  "a sum that identities make 0 is 0, before it is written over "
                  "multiple angles", work=budget.TRIGONOMETRIC),
            _Rule("phase angles", _phase_angles, forced,
                  "a*SIN(z) + b*COS(z) is one sine, which fu's TR10i has only for a = b"),
            _Rule("TR8", TR8, forced, "products of calls written as sums"),
            _Rule("TR7", TR7, forced, "powers of cosines reduced to multiple angles"),
        ),
        # The identity runs on both sides of the expansion: before it, so that a call
        # of `SIN(x)^2 + COS(x)^2` is a call of 1 rather than of a sum to expand, and
        # after it, so that `COS(2*x) - COS(x)^2 + SIN(x)^2` cancels once written over
        # the single angle.
        Direction.EXPAND: (
            _Rule("pythagorean", _pythagorean, _fewer_terms,
                  "SIN(z)^2 + COS(z)^2 is 1, in sums of any size"),
            _Rule("expand_trig", sp.expand_trig, forced,
                  "calls of sums and multiples written over single angles"),
            _Rule("special angles", lambda e: e.rewrite(sp.sqrt), _gated,
                  "the algebraic values of the special angles that come with it"),
            _Rule("expanded pythagorean", _pythagorean, _cancelling,
                  "the expansion reduced by SIN(z)^2 + COS(z)^2 = 1"),
        ),
    },
    "trigpower": {
        TrigPower.SINES: (
            _Rule("TR6", lambda e: _powers_expanded(TR6(e), sp.sin), forced,
                  "even powers of cosines written over sines, expanded"),
        ),
        TrigPower.COSINES: (
            _Rule("TR5", lambda e: _powers_expanded(TR5(e), sp.cos), forced,
                  "even powers of sines written over cosines, expanded"),
        ),
    },
    # Auto is the mixed direction of 6.2: the sum rule combines here, so
    # `3*LN(2) + LN(5)` is `LN(40)`, and the power rule extracts in `_SPELLINGS`, so
    # `LN(256)` is `8*LN(2)`, like `SQRT(12)` is `2*SQRT(3)`. `LN(x^2 - x) - LN(x)`
    # combines only if `x` is declared to exclude values where that is false.
    "logarithm": {
        Direction.AUTO: (
            _Rule("sums of logarithms",
                  _LOGARITHM_RULES[Direction.AUTO], forced,
                  "LN(x^2 + 1) - LN(x) is -LN(x/(x^2 + 1)): positive factors split "
                  "out, collected and joined again"),
        ),
        Direction.COLLECT: (
            _Rule("collected logarithms",
                  _LOGARITHM_RULES[Direction.COLLECT], forced,
                  "LN(x)/2 + LN(y^2 + 1) is LN(SQRT(x)*(y^2 + 1)) where 6.2 allows it"),
        ),
        Direction.EXPAND: (
            _Rule("expanded logarithms",
                  _LOGARITHM_RULES[Direction.EXPAND], forced,
                  "LN(x*(y^2 + 1)) is LN(x) + LN(y^2 + 1): positive factors split out"),
            _Rule("extracted powers", _extracted_powers, forced,
                  "LN(x^2) is 2*LN(ABS(x)): a logarithm of a power taken apart"),
        ),
    },
    "exponential": {
        Direction.AUTO: (
            _Rule("powsimp", _on_powers(sp.powsimp), _gated,
                  "powers collected, where it is shorter"),
            _Rule("expand_power_exp", _on_powers(sp.expand_power_exp), _gated,
                  "a power of a sum split, where it is shorter"),
            _Rule("expand_power_base", _on_powers(sp.expand_power_base), _gated,
                  "a power of a product split, where it is shorter"),
        ),
        Direction.COLLECT: (
            _Rule("powsimp", _on_powers(sp.powsimp), forced, "powers collected"),
            _Rule("powers into exponentials", _powers_into_exponentials, forced,
                  "x^a*#e^b is #e^(a*LN(x) + b) for positive x"),
        ),
        Direction.EXPAND: (
            _Rule("expand_power_exp", _on_powers(sp.expand_power_exp), forced,
                  "a power of a sum split"),
            _Rule("expand_power_base", _on_powers(sp.expand_power_base), forced,
                  "a power of a product split"),
        ),
    },
}

#: Spelling conventions, applied after the normal form. None is gated: several make the
#: expression longer, but they are how Derive writes the answer.
_SPELLINGS = (
    # After the branch rules, which decide a root's value: under Real, `(-8)^(1/3)` is
    # already `-2`.
    _Rule("rectangular", _rectangular, forced,
          "a numeric complex power is real part plus imaginary part"),
    _Rule("extracted powers", _extracted_powers, forced,
          "LN(b^k) is k*LN(b) where 6.2 allows it", yields_to="logarithm"),
    _Rule("collected powers", _collected_powers, forced,
          "powers of one base are one power: n*x^n/x is n*x^(n - 1)",
          yields_to="exponential"),
    _Rule("distributed exponentials", _polynomials_distributed, forced,
          "#e^x - #e^(-x), not (#e^(2*x) - 1)*#e^(-x), as the normal form leaves it"),
    _Rule("powers of #e", _powers_of_e, forced,
          "#e/2 + #e^(-1)/2 is #e^(-1)*(#e^2 + 1)/2: #e collected like a variable"),
    _Rule("cotangents", _cotangents, forced, "1/TAN(x) is COT(x)"),
    _Rule("collected by pieces", _collected_by_pieces, forced,
          "x*SIGN(x) + SIGN(x) is (x + 1)*SIGN(x): one polynomial beside each "
          "piecewise factor, as a spline is written", exact_only=True),
    _Rule("combined radicands", _combined_radicands, forced,
          "a radicand the normal form left with fractions in a sum, over one "
          "denominator", exact_only=True),
    _Rule("signs", folded_signs, forced,
          "u/ABS(u) is SIGN(u), for the bars a combined radicand leaves",
          exact_only=True),
    # After a radicand with fractions is combined, which takes its own square factors
    # out: a content taken first would leave it with fractions still in a sum.
    _Rule("radicand contents", _radicand_contents, forced,
          "SQRT(768*x + 1280) is 16*SQRT(3*x + 5): perfect powers out of a sum's "
          "content", exact_only=True),
)
