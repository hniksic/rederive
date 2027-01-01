"""Simplify evaluates commands and constructs scalar answers.

See docs/ARCHITECTURE.md for the path from an authored
tree through the worker and back. The two boundaries here matter because
SymPy evaluates as it constructs. Once a real cube root has become a
principal one, or a call has been expanded inside a coefficient, the
writer may have too little information to recover the intended value.

Evaluation owns names, conditionals, calculus, and explicit commands.
Each relation side, vector element or ordinary value can then supply
a scalar region. Command answers and powers past expansion
reach are protected at the boundary (`sealing`).

`_Builder` constructs one region of sums, products and integer powers.
A call starts a smaller region for each argument. Facts about a call
that its definition would obscure, such as the sign of a hyperbolic
sine, are read at that call site. A newly constructed head receives
the same treatment as an authored one. Identities relating several
calls operate on the visible arithmetic, with unrelated calls named
for the duration of a calculation.

The earlier whole-expression rewrite order could make one identity
visible only after its turn. For example, expanding a power of
COS(x) + i*SIN(x) exposes an angle that might match an exponential
processed earlier. Use the same frequency generator for both from the
start. Sealing each call separately would prevent that cancellation.

`scalar_form` owns the arithmetic of the region. Products and sums
are collected with the logarithms still named. The angle calculation
can use both those coefficients and their original factors. Only after
choosing the basis can logarithm columns in each row be joined.

A completed scalar is a sum of rows or a single signed product
(`factored`). Its factors include opaque calls and primitive brackets.
The value reader forms arithmetic before exporting a computational view
to SymPy. The builder imports the surviving generators through `join`,
then emits inert arithmetic. This separation matters when removing a
denominator exposes a new head, or extracting content makes two factors
equal. There is no second worksheet evaluation to repair either case.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, replace
from itertools import combinations
from math import prod

import sympy as sp
from sympy.core.function import AppliedUndef, Application
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.logic.boolalg import Boolean, BooleanAtom, BooleanFunction

from rederive.engine.branches import RealPower, entire, fixed_sheets, phases_at_cut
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
    StepLimitExceeded,
)
from rederive.engine.evaluate import (
    Commanded,
    Environment,
    Suspended,
    branched,
    counted_total,
    divisors,
    evaluate,
    exact_closed_form,
    exact_number,
    has_deferred_draws,
    holds_itself,
    limit_by_substitution,
    moving_integrals,
    named_as_declared,
    released,
    released_held,
)
from rederive.engine.expanding import EXPAND_AMOUNTS, _BOUND, expanded_expression
from rederive.engine.factoring import amount_named, factored_expression
from rederive.engine.fresh import afresh
from rederive.engine.inversion import finite_real, inverted
from rederive.engine.matrix_factoring import MATRIX_AMOUNTS, matrix_product
from rederive.engine.from_sympy import deep, from_sympy
from rederive.engine.generators import is_kernel, kernel_names
from rederive.engine.integration import agrees, cubic_antiderivative, integral, numerically
from rederive.engine.integration.definite import waves_as_sums
from rederive.engine.intervals import covering, decided, settled_head
from rederive.engine.laplace import inverse_transform, transform
from rederive.engine.normal import normal_form_in, over_one_denominator, zero_product
from rederive.engine.printer import is_written, shadowing_built_ins, term_order
from rederive.engine import (
    complex_forms, factored, positivity, powers, sealing, trigonometry, wave_values,
)
from rederive.engine.value_syntax import ValueReader, value_syntax
from rederive.engine.rational import derivative_over_poles
from rederive.engine.reach import manageable
from rederive.engine.rewriting import (
    Rewrite,
    bounded,
    attempt,
    forced,
    larger_than,
)
from rederive.engine.scopes import binding_parts, binds_values, replaced
from rederive.engine.roots import (
    Roots,
    contents_joined,
    roots_joined,
)
from rederive.engine.sets import SetOf, equal_sets, is_elided, is_set
from rederive.engine.signs import (
    polar_logarithm,
    real_where_defined,
    sign_head,
)
from rederive.engine.solution_forms import (
    nsolve_head,
    solutions_head,
    solutions_written,
    solve_head,
)
from rederive.engine.scalars import scalar_form
from rederive.engine.solving import interval_relation, minting, oriented, periodic, solutions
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
    Logical,
    MAPPED_OVER_EQUATIONS,
    PlusMinus,
    StringLiteral,
    Subscript,
    Truth,
    ambiguous_product,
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
    Taylor,
    Quotient,
    simple_constants,
    residues_as_floors,
    unwritten,
)
from rederive.engine.to_sympy import settled as vectors_settled
from rederive.engine.transforms import InverseLaplace, Laplace
from rederive.engine.vectors import Undifferentiated
from rederive.engine.vocabulary import INVERSE_HYPERBOLIC, POLAR, in_vocabulary, vocabulary_head
from rederive.model.expr import Kind, Node
from rederive.syntax import DeriveSyntaxError, parse_expression, write_expression
from rederive.syntax.names import BINDING_FUNCTIONS, SETTING_VALUES
from rederive.syntax.state import ParseState

__all__ = [
    "approx",
    "approximated",
    "for_solving",
    "simplified",
    "simplify",
    "solution_form",
]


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
        if isinstance(value, sp.Rational):
            # A rational is already in the form the evaluator would
            # recover. Round it directly, even when its numerator and
            # denominator would take a million digits to write.
            with minting(context):
                return from_sympy(approximated(value, context), context)
        if exact_number(value):
            node = from_sympy(value, exact).node
    if _numerically_solved(node) and context.precision is not Precision.APPROXIMATE:
        return approx(node, context, None, state, top=top)
    with minting(context):
        if context.precision is Precision.EXACT and value_syntax(node, context):
            return _exact_value(node, context, top)
        try:
            with _computing(context, node if top else None) as environment:
                expression = evaluate(node, environment)
                value = _completed(expression, environment, context, top)
        except FileNeeded as needed:
            return _needing(node, state, needed.name)
        # The answer is written under the settings in force when the command ends,
        # which a program may have changed.
        settings = context.store.context or context
        if (
            node.kind is Kind.CALL
            and node.children[0].value == "INT"
            and len(node.children) == 3
            and value.has(sp.RootSum)
            and settings.precision is Precision.EXACT
        ):
            value = forced(value, cubic_antiderivative)
        return from_sympy(
            value,
            settings,
            authored_conditionals(
                node,
                context,
                lambda test: _transform(test, context, True),
                context.store.retested,
            ),
        )


def _exact_value(node: Node, context: Context, top: bool) -> Result:
    """An ordinary worksheet value has no effects or command handlers."""
    builder = _Builder(context)
    with _simplified_already.set(_Simplified(builder)):
        environment = Environment(context, simplify=_argument)
        expression = ValueReader(environment, builder.zero, builder.build).convert(node)
        answer = _transform(expression, context, True, top)
        return from_sympy(released(floors_as_residues(answer)), context)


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


def simplified(node: Node, context: Context | None = None, top: bool = False) -> sp.Basic:
    """The simplified expression as sympy, before conversion back to a node.

    Internal calculations stay in the symbolic representation. Only a
    worksheet answer must also be stable across printing and conversion.

    `top` keeps an equation that is the answer, or the value of an assignment that is
    the answer, as an equation with its sides simplified (see `top_level_equation`).

    An undecidable conditional stays suspended through all steps, keeping its branches
    as written, and is released as a conditional only at the end. Terms that make up a
    `MOD`, `u - v*FLOOR(u/v)`, are collected into one.
    """
    context = context or Context()
    with _computing(context, node if top else None) as environment:
        return _completed(evaluate(node, environment), environment, context, top)


def _completed(
    expression: sp.Basic, environment: Environment, context: Context, top: bool,
) -> sp.Basic:
    """Finish an internal computation or an answer with its own presentation."""
    if context.precision is Precision.APPROXIMATE:
        # Approximating computes the value a held expression stands for.
        expression = released_held(expression, environment)
    if _is_content_form(expression):
        return expression.args[0]
    try:
        settings = context.store.context or context
        result = floors_as_residues(_transform(expression, settings, True, top))
    except Exception:
        # The evaluated input is still a correct answer.
        result = expression
    return released(result)


def for_solving(node: Node, context: Context) -> tuple[sp.Basic, list[sp.Basic]]:
    """Evaluate the equation and its original divisors, as for a SOLVE head."""
    with _computing(context) as environment:
        value = evaluate(node, environment)
        divided = divisors(node, lambda part: evaluate(part, environment))
        operand = _solver_operand(value, context.store.context or context)
    return released(operand), divided


#: The scalar sides of the equations being prepared for a solver.
_for_solver: ContextVar[bool] = ContextVar("_for_solver", default=False)


def _solver_operand(expression: sp.Basic, context: Context) -> sp.Basic:
    """Split vector equations and reduce conditions, keeping x = x undecided."""
    token = _for_solver.set(True)
    try:
        return _transform(expression, context, decide=False)
    except Exception:
        return expression
    finally:
        _for_solver.reset(token)


def _solver_scalar(expression: sp.Basic, context: Context) -> sp.Basic:
    """Export a scalar for search and substitution, before worksheet choices.

    The solver works with absolute values, exponentials and powers of one
    base. Reduce identities such as SIN(x)^2 + COS(x)^2 = 1 before search.
    Preserve factors and divisors. Writing 1/(x + #i) in rectangular form
    introduces a pole at #i, a possible solution over the complexes. Keep
    reciprocal trigonometric functions visible to the solver's pole check.
    Reducing SEC(x)*COS(x)^2 to COS(x) would turn every pole into a zero.
    """
    value, held = sealing.sealed(
        expression, {sealing.ANSWER, sealing.CALCULUS, sealing.REACH}
    )

    def lower(node: sp.Basic) -> sp.Basic:
        # Keep ABS and SIGN even where a real symmetry would eliminate
        # them. Search may extend a real variable to the complexes.
        if not isinstance(node, (sp.Add, sp.Mul, sp.Pow, sp.exp)):
            # An unrelated call is opaque to power collection. Only
            # translate definitions inside it, as required by the solver.
            return _definitions(node, _SOLVER_DEFINITIONS)
        args = tuple(map(lower, node.args))
        if args != node.args:
            node = node.func(*args)
        return powers.solver_head(node, context)

    value = bounded(value, lower)
    # Preserve trigonometric poles for validation. A common-denominator
    # reduction here could remove one before the solver sees it.
    value = trigonometry.for_solving(value)
    return _unwrapped(held.restored(value, "solving"))


@contextmanager
def _computing(context: Context, top: Node | None = None) -> Iterator[Environment]:
    """One command's evaluator and cache, shared by Simplify and soLve."""
    environment = Environment(
        context,
        decide=lambda test: _decide_simplified(test, context),
        work_out=lambda head: _evaluate(head, context),
        command=_commanded,
        simplify=_argument,
        running=True,
        top=top,
    )
    with _simplified_already.set(_Simplified()):
        try:
            yield environment
        except OverflowError as error:
            # SymPy 1.14 (also 1.15.0rc3) calls evalf in is_comparable
            # while constructing exact exponentials in gumowski2.dfw.
            # mpmath shifts a mantissa past CPython's integer size limit.
            # Abort that command with its effects rolled back, but don't
            # disguise unrelated overflows as a work limit.
            if str(error) != "too many digits in integer":
                raise
            raise StepLimitExceeded("Number too large to compute") from None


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
    """Scalar requests during one computation, indexed by operation and
    expression. Each records its environment (see `conditions`). A pending
    request has no answer yet.

    ODE.MTH's tests ask about the same long parameters again and again: `F21_SOL` tests
    `MOD` of each of three in two conditions. A program simplifies each value it stores
    (see `_Evaluator._settled` in evaluate.py), so a loop that extends a table stores
    its old elements again at every pass, and finds them here.

    Only cache requests that were actually made. Two distinct inputs can
    be each other's results. Seeing one cannot settle the other, even if
    both occur in the same vector.
    """

    __slots__ = ("answers", "recursions", "builder", "_last")

    def __init__(self, builder: _Builder | None = None) -> None:
        # Only pure input has a constant environment. Share the
        # operands of divisor checks with its scalar construction.
        self.builder = builder
        self.answers: dict = {}
        self.recursions = 0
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
    as it is: it is sealed while the rest is simplified, since simplifying would try
    each integral again and prove each answer by differentiating it back. ODE.MTH
    passes large equations with integrals in them to `FREE`, whose `VARIABLES` call
    took minutes over them.

    `top` keeps an equation `value` is with its sides simplified, as the value of a
    top-level assignment (see `top_level_equation`). Otherwise an equation `value` is
    rearranged as any below the top level is, as in Derive 6.10: a program that assigns `e
    := 2*x + 3 = 5` finds `LHS(e)` to be `x`.
    """
    value, held = sealing.sealed(value, {sealing.CALCULUS})
    simplified = _transform(value, context, True, top)
    return held.restored(simplified, "an argument")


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
    if isinstance(expression, Declare):
        return expression
    if isinstance(expression, (Assign, FunDef)):
        return _definition(expression, context, decide, top)
    if isinstance(expression, sp.Symbol):
        return expression
    if isinstance(expression, Vector) or is_set(expression) or is_elided(expression):
        elements = {item: _transform(item, context, decide) for item in dict.fromkeys(expression.args)}
        return expression.func(*(elements[item] for item in expression.args))
    if isinstance(expression, Relational):
        return _relation(expression, context, decide, top=top)
    if isinstance(expression, Logical):
        return _logical(expression, context, decide)
    if isinstance(expression, Boolean):
        return _boolean(expression, context, decide)
    if isinstance(expression, sp.Basic) and expression.has(Truth, AppliedUndef):
        expression = _truths_decided(expression, context, decide)
    if not decide and _for_solver.get():
        return _solver_scalar(expression, context)
    return _expression(expression, context)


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
    # A conditional command can return a solution instead of a number.
    # Join its clauses here, without executing the command a second time.
    statements = any(isinstance(x, Commanded) for x in operands) and all(
        isinstance(x, Boolean) and not isinstance(x, sp.Expr) for x in simplified
    )
    if (
        statements
        or any(isinstance(x, BooleanAtom) for x in simplified)
        or all(isinstance(x, sp.Integer) for x in simplified)
    ):
        if statements and word.name in ("AND", "OR"):
            head = sp.And if word.name == "AND" else sp.Or
            joined = in_written_order(head, simplified)
        else:
            joined = connected(word.name, simplified)
        if isinstance(joined, (sp.And, sp.Or)):
            return _junction(joined, context, decide)
        if isinstance(joined, BooleanFunction):
            return _boolean(joined, context, decide)
        return joined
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

    For soLve, two vectors of the same length are equated element by element.
    For example, `[[x], [y], [z]] = A^-1 . b` gives three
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
            if isinstance(found, sp.Not):
                return _boolean(found, context, decide)
            if isinstance(found, (sp.And, sp.Or)):
                return _junction(found, context, decide)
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
        return _rearranged(relation, context)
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
        finite_real(number) for number in numbers
    ):
        # An ordering holds only between reals, so a number that isn't real stays where
        # it was written: at `x = 1 - #i`, `x + #i < 3` holds and `x < 3 - #i` doesn't.
        return relation
    if numbers:
        moved = sp.Add(*numbers)
        left, right = left - moved, right - moved
    content, primitive = left.as_content_primitive()
    # The sign convention has to select the same term of u and -u.
    # SymPy's order breaks ties between kernels and depends on signs.
    # Order the unsigned terms instead, retaining their original signs.
    terms = sp.Add.make_args(primitive)
    unsigned = {(-t if t.could_extract_minus_sign() else t): t for t in terms}
    leading = term_order(sorted(unsigned, key=sp.default_sort_key), context.order)[0]
    if unsigned[leading] != leading:
        content, primitive = -content, -primitive
        func = _MIRRORED[func]
    if content != 1:
        left, right = primitive, right / content
    if left == relation.lhs and right == relation.rhs and func is type(relation):
        rearranged = relation
    else:
        right = _finished(right, context)
        rearranged = func(left, right, evaluate=False)
    # Only the translated sides reveal that the two coefficients in
    # x + 2 < 2*x + 2 multiply the same expression. Compare them on
    # the primitive left side, whose sign and scale are already fixed.
    if _comparable(rearranged):
        rearranged = _against_zero(rearranged)
        if rearranged != relation:
            held = _answered(rearranged, context)
            if held is not None:
                return sp.true if held else sp.false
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
    """Describe the real solution set of a relation in one variable."""
    if len(relation.free_symbols) != 1:
        return None
    (variable,) = relation.free_symbols
    found = inverted(relation, variable, context.branch)
    if found is None:
        return None
    try:
        if isinstance(relation, sp.Unequality):
            if not isinstance(found, sp.FiniteSet) and found is not sp.S.EmptySet:
                return None
            return sp.And(*(
                sp.Ne(variable, scalar_form(value, context), evaluate=False)
                for value in found
            ))
        return _described(found, variable, context)
    except Exception:
        return None


def _described(found: sp.Set, variable: sp.Symbol, context: Context) -> sp.Basic:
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
                (value, sp.Eq(variable, scalar_form(value, context), evaluate=False))
                for value in piece
            )
        else:
            parts.append((piece.inf, interval_relation(piece, variable, context, evaluate=True)))
    parts.sort(key=lambda part: part[0])
    return in_written_order(sp.Or, [relation for _, relation in parts])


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
    ratio = attempt(right / left, sp.cancel)
    if ratio is None or not ratio.is_Rational or ratio == 1:
        return relation
    func = relation.func if ratio < 1 else _MIRRORED[relation.func]
    return func(left, 0, evaluate=False)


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
    difference = _difference(relation, context)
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
    """Construct a statement from its completed predicates.

    Plain propositional logic has a truth table. A comparison is different.
    Simplifying its sides can turn one predicate into a range, an equation
    or a truth value. Count inputs to implication, equivalence and exclusive
    or only after that change. Build the resulting clauses directly from
    the finished predicates, without simplifying their sides again.
    """
    if getattr(expression, "in_order", False):
        # A system's solution follows the variables of the solve command.
        return expression.func(*(_transform(a, context, decide) for a in expression.args))
    if not expression.has(Relational):
        return _algebra(unwritten(expression))
    args = [_transform(a, context, decide) for a in expression.args]
    if isinstance(expression, (sp.And, sp.Or)):
        # When a predicate disappears, the sole survivor is already
        # complete, including the order of a disjunction. Rebuilding
        # an AND over that disjunction and true would lose the order.
        absorbing = sp.false if isinstance(expression, sp.And) else sp.true
        if absorbing in args:
            return absorbing
        args = list(dict.fromkeys(a for a in args if a is not ~absorbing))
        if not args:
            return ~absorbing
        if len(args) == 1:
            return args[0]
    try:
        if getattr(expression, "keeps_order", False):
            head = sp.And if isinstance(expression, sp.And) else sp.Or
            combined = in_written_order(head, args)
        else:
            combined = expression.func(*args)
    except (TypeError, ValueError):
        return expression
    if isinstance(expression, (sp.And, sp.Or)):
        return _junction(combined, context, decide)

    def form(term: sp.Basic) -> sp.Basic:
        if isinstance(term, (sp.And, sp.Or)):
            return _junction(term.func(*map(form, term.args)), context, decide)
        return term

    return form(_algebra(unwritten(combined)))


def _statement_key(term: sp.Basic) -> sp.Basic:
    """Identify both orientations of a link, keeping its written form separately."""
    return term.canonical if isinstance(term, Relational) and not term.has(sp.nan) else term


def _junction(expression: sp.Basic, context: Context, decide: bool) -> sp.Basic:
    """Join finished operands, including those of a vector comparison.

    A conjunction applies its equations to dependent predicates. An OR
    may discard a disjunct containing another, or omit its negation in
    another disjunct. Both operations preserve the family of comparisons
    up to the orientation of a link of a chain.
    """
    if not isinstance(expression, (sp.And, sp.Or)) or not decide or _keeping_form.get():
        return expression
    if not expression.has(Relational):
        return _algebra(unwritten(expression))
    expression = _clauses(expression, context)
    if isinstance(expression, sp.Or) and all(isinstance(a, sp.And) for a in expression.args):
        # A common condition should be stated once. Every residual
        # loses at least one conjunct and the factored form has fewer
        # total literal occurrences. Keep the order of the alternatives.
        first, *others = expression.args
        shared = {_statement_key(a) for a in first.args}
        for other in others:
            shared.intersection_update(map(_statement_key, other.args))
        if shared:
            common = [a for a in first.args if _statement_key(a) in shared]
            alternatives = []
            for part in expression.args:
                rest = [a for a in part.args if _statement_key(a) not in shared]
                alternatives.append(_junction(in_written_order(sp.And, rest), context, True))
            choice = _junction(in_written_order(sp.Or, alternatives), context, True)
            return _junction(in_written_order(sp.And, [*common, choice]), context, True)
    if isinstance(expression, sp.And):
        solved = _reduced(unwritten(expression))
        if solved is not None:
            return solved
    return expression


def _clauses(expression: sp.And | sp.Or, context: Context) -> sp.Basic:
    """Propagate the units of one conjunction or disjunction.

    In A OR (NOT A AND B), only B matters if A is false. Dually for
    AND. In a conjunction an equation x = c also fixes x in every
    other predicate. A link x > y and the link y < x from a chain
    must act as the same unit.

    Each predicate registers its dependencies. A new constant binding
    eliminates one variable from its users. A unit in a sibling clause
    eliminates one of its literals, or the whole clause. A residual may
    itself supply a unit, including an equation. Each distinct unit
    and variable supplies its fact once. A cycle of equations without
    a constant has nothing to propagate. Slots retain the source order.
    """
    head, clause = (sp.And, sp.Or) if isinstance(expression, sp.And) else (sp.Or, sp.And)
    zero = sp.false if head is sp.And else sp.true
    one = ~zero
    converter = Converter(context)

    type Slot = tuple[int, ...]
    slots = {(index,): member for index, member in enumerate(expression.args)}
    pending = list(slots)
    predicates: dict[sp.Basic, set[Slot]] = {}
    variables: dict[sp.Symbol, set[Slot]] = {}
    units = set()
    fixed: dict[sp.Symbol, tuple[Slot, sp.Expr]] = {}

    def substituted(slot: Slot, member: sp.Basic) -> sp.Basic:
        # A symbol used as a truth value isn't an arithmetic operand.
        # Only substitute inside the predicates that depend on it.
        links = member.atoms(Relational)
        names = set().union(*(link.free_symbols for link in links))
        changes = {}
        for variable in sorted(names, key=sp.default_sort_key):
            if variable not in fixed:
                variables.setdefault(variable, set()).add(slot)
                continue
            source, value = fixed[variable]
            if source == slot:
                continue
            for link in links:
                if variable in link.free_symbols:
                    old = changes.get(link, link)
                    changed = _at(old, variable, value, converter)
                    if changed is not None and changed != old:
                        changes[link] = changed
        return _transform(member.xreplace(changes), context, True) if changes else member

    for slot in pending:
        member = slots.get(slot, one)
        if member is one:
            continue
        if head is sp.And and member.has(Relational):
            member = substituted(slot, member)
        if isinstance(member, clause):
            kept = []
            for part in member.args:
                literal = _statement_key(part)
                if literal in units:
                    member = one
                    break
                if _statement_key(~literal) not in units:
                    predicates.setdefault(literal, set()).add(slot)
                    kept.append(part)
            else:
                if len(kept) != len(member.args):
                    member = _junction(in_written_order(clause, kept), context, True)
        if member is zero:
            return zero
        if member is one:
            del slots[slot]
            continue
        if isinstance(member, head):
            del slots[slot]
            for index, part in enumerate(member.args):
                child = (*slot, index)
                slots[child] = part
                pending.append(child)
            continue
        slots[slot] = member
        if isinstance(member, (Relational, sp.Symbol, sp.Not)):
            literal = _statement_key(member)
            if literal not in units:
                opposite = _statement_key(~literal)
                if opposite in units:
                    return zero
                units.add(literal)
                pending.extend(sorted(predicates.pop(literal, ())))
                pending.extend(sorted(predicates.pop(opposite, ())))
        if (
            head is sp.And and isinstance(member, sp.Equality)
            and isinstance(member.lhs, sp.Symbol)
            and not isinstance(member.lhs, StringLiteral)
            and member.lhs not in fixed
            and isinstance(member.rhs, sp.Expr)
            and not member.rhs.free_symbols
            and not member.rhs.has(sp.nan)
        ):
            fixed[member.lhs] = slot, member.rhs
            pending.extend(sorted(variables.pop(member.lhs, set()) - {slot}))
    return in_written_order(head, [slots[slot] for slot in sorted(slots)])


def _algebra(expression: Boolean) -> sp.Basic:
    """Choose a Boolean form from the truth function on its essential inputs.

    An inessential variable has identical columns for both of its
    values. Drop it before minimizing. The same ordered variables and
    table are then recovered from either spelling, even if a variable
    present in the input disappears. Form both sums of products and
    products of sums from that table. Factor shared conjuncts and
    prefer the former on a tie, as for p XOR q.

    A comparison counts as a single input. Its arithmetic symbols
    count separately only if they also occur as propositions.
    """
    if not isinstance(expression, BooleanFunction):
        return expression
    pending = [expression]
    predicates = set()
    while pending:
        term = pending.pop()
        if isinstance(term, BooleanFunction):
            pending.extend(term.args)
        elif not isinstance(term, BooleanAtom):
            predicates.add(term)
            if len(predicates) > _BOOLEAN_VARIABLES:
                return expression
    if not predicates:
        return expression
    variables = sorted(predicates, key=sp.default_sort_key)
    table = list(sp.logic.boolalg.truth_table(expression, variables, input=False))
    for index in reversed(range(len(variables))):
        bit = 1 << (len(variables) - 1 - index)
        if all(table[i] == table[i ^ bit] for i in range(len(table)) if not i & bit):
            del variables[index]
            table = [value for i, value in enumerate(table) if not i & bit]
    if not variables:
        return sp.true if table[0] else sp.false
    rows = [i for i, value in enumerate(table) if value]
    forms = (_common_conjuncts_out(form(variables, rows)) for form in (sp.SOPform, sp.POSform))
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
        expanded = sp.to_dnf(expression)
        disjuncts = expanded.args if isinstance(expanded, sp.Or) else (expanded,)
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
    # A finite set of excluded points is already a range description.
    # Interval decomposition would repeat every excluded endpoint twice.
    if all(isinstance(part, sp.Unequality) and part.lhs == variable for part in parts):
        return None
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


def _expression(expression: sp.Basic, context: Context) -> sp.Basic:
    """`_simplified_expression`, remembered for the rest of the command (see
    `_simplified_already`)."""
    return _remembered(expression, context, _simplified_expression)


def _remembered(
    expression: sp.Basic, context: Context, compute: Callable,
) -> sp.Basic:
    """Each operation has its own entries in the command's scalar DAG.

    Function arguments are smaller trees, but a new logarithm argument
    can be constructed during collection. Reaching a pending request
    keeps that operand intact and prevents caching a path-dependent
    answer in any of its callers.
    """
    memo = _simplified_already.get()
    if memo is None:
        with _simplified_already.set(_Simplified()):
            return _remembered(expression, context, compute)
    key = compute, expression
    try:
        found = memo.answers.get(key)
    except TypeError:
        return compute(expression, context)
    conditions = memo.conditions(context)
    if found is not None:
        if found[1] is None:
            memo.recursions += 1
            return expression
        if found[0] == conditions:
            return found[1]
    before = memo.recursions
    memo.answers[key] = conditions, None
    try:
        result = compute(expression, context)
    finally:
        del memo.answers[key]
    if before == memo.recursions:
        memo.answers[key] = conditions, result
    return result


def _simplified_expression(expression: sp.Basic, context: Context) -> sp.Basic:
    """Construct a scalar answer. Numbers needing only approximation
    and plain polynomials can go straight to their own arithmetic."""
    expression = _summed(expression)
    if _approximated_at_once(expression, context):
        return _approximated_finally(expression, context)
    return _simplified_fully(expression, context)


def _plain_polynomial_form(expression: sp.Basic, context: Context) -> sp.Basic | None:
    """What Simplify makes of a polynomial with integer coefficients (see
    `_plain_polynomial`), or None for any other expression: its normal form, which no
    other step changes. Values a program computes are often such polynomials, and
    the other steps of Simplify cost many times what the normal form does.

    Its result still goes through the same arithmetic constructors
    as every other scalar."""
    if not _plain_polynomial(expression):
        return None
    return normal_form_in(expression, context)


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


def _simplified_fully(expression: sp.Basic, context: Context) -> sp.Basic:
    """Construct an exact scalar, write it, then apply the requested precision.

    The answer of a `FACTOR`, `EXPAND` or `SOLVE` head is the form the author asked for,
    and arithmetic could undo it, for instance by multiplying a prime decomposition
    back out. So each such answer is sealed during construction (see
    `sealing`) and put back before approximation.

    Inside a sum this applies only to numeric answers, since a sum is put in normal
    form regardless: `FACTOR(x^2 - 1) + x^3` is `x^3 + x^2 - 1`, while
    `FACTOR(12) + 1` keeps its `2^2*3`.

    SymPy routines such as `cancel` can multiply out their operands.
    A polynomial such as `(x + 1)^(10^400)` could not be built, so they run with each
    power past reach sealed too (see `sealing.REACH`). The normal form, which keeps to
    what it can build, sees the powers themselves. The arithmetic view supplies
    the relations it knows and keeps all other calls opaque.
    """
    expression, answers = sealing.sealed(expression, {sealing.ANSWER})
    # A rational multiplies the rows of a lone sum. In a product
    # with other factors it belongs to the monomial, so (x+1)/2
    # and x/2+1/2 agree while y*(x+1)/2 retains its bracket.
    expression = _constructed(expression, context)
    expression = answers.restored(expression, "simplify")
    expression = _unwrapped(expression)
    return _approximated_finally(expression, context)


def _unwrapped(expression: sp.Basic) -> sp.Basic:
    """`expression` with each command's answer unwrapped, in the command's form."""
    found = _commands(expression)
    if not found:
        return expression
    return expression.xreplace({command: command.args[0] for command in found})


def _finished(value: sp.Basic, context: Context) -> sp.Basic:
    """Construct the exact value of a kernel argument. This is the one entry
    by which an argument is finished before the kernel around it is built.

    Finishing an operand can start a smaller arithmetic region. An argument
    finished already is found again. The same table guards against
    requests still in progress (see `_remembered`).

    An argument is finished exactly, whatever the precision, so that it is written
    alike in every mode, and the answer is approximated as a whole at the end:
    approximated alone, an argument would be rounded before the value around it is
    computed, and `LN(1 + SQRT(2)*10^(-300))` would be 0.

    A calculus head standing in the argument was tried when it was built, and is
    sealed meanwhile, as for `_argument`: in the cases of a definite integral over the
    sign of a parameter, finishing each case would try its integral again.
    """
    if not isinstance(value, sp.Expr) or is_simple(value):
        return value
    if context.precision is not Precision.EXACT:
        context = context.with_precision(Precision.EXACT)
    try:
        return _argument(value, context)
    except Exception:
        return value


def _approximated_finally(expression: sp.Basic, context: Context) -> sp.Basic:
    """The last steps of `_simplified_expression`: the precision mode applied, and
    decimal coefficients spread as a decimal notation shows them."""
    decimal = context.precision is Precision.APPROXIMATE or context.notation in (
        Notation.DECIMAL,
        Notation.SCIENTIFIC,
    )
    if context.precision == Precision.APPROXIMATE:
        expression = forced(expression, _one_exponential)
    if decimal:
        expression = bounded(expression, contents_joined)
    expression = approximated(expression, context)
    if decimal:
        # After the numbers are rounded, so that spreading a coefficient changes only
        # the form, never how a number is approximated.
        expression = bounded(expression, _decimal_coefficients)
    return expression


def _one_exponential(expression: sp.Basic) -> sp.Basic:
    """Powers of numbers over multiples of one exponent as one exponential, and the
    constant part of an exponential's exponent as a factor.

    Under Approximate, powers like `2^(-t/3)*5^(t/3)` can share an exponential.
    A single power stays. In particular collecting LN(5) - LN(2) exactly
    before approximation gives one base 5/2, written as 2.5.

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


def _cases_under_their_tests(cases: sp.Piecewise, context: Context) -> sp.Basic:
    """Each case of a conditional simplified knowing that its test holds and the tests
    before it fail; each test in the shorter of its boolean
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

    # A conditional closed form can recur in its own else case. Merge
    # adjacent alternatives so unreachable cases disappear.
    last, condition = cases.args[-1]
    if condition is sp.true and isinstance(last, sp.Piecewise):
        cases = sp.Piecewise(*cases.args[:-1], *last.args)
        if not isinstance(cases, sp.Piecewise):
            return cases
    converter = Converter(context)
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
            for fact in failed:
                test = _with_fact(test, fact, converter)
        if test is sp.false:
            continue
        facts = _facts(test) + failed
        for fact in facts:
            value = _with_fact(value, fact, converter)
        rebuilt.append((value, test))
        known_facts.append(facts)
        if test is sp.true:
            break
        failed += _facts(sp.to_nnf(sp.Not(test)))
    return sp.Piecewise(*_absorbed_cases(rebuilt, known_facts, converter))


def _conditional_product(product: sp.Mul, context: Context) -> sp.Basic:
    pieces = [factor for factor in product.args if isinstance(factor, sp.Piecewise)]
    if len(pieces) != 1:
        return product
    rest = sp.Mul(*(factor for factor in product.args if factor is not pieces[0]))
    if rest.has(sp.Piecewise):
        return product
    converter = Converter(context)
    pushed = [
        (scalar_form(converter.product([rest, value]), context), test)
        for value, test in pieces[0].args
    ]
    candidate = sp.Piecewise(*pushed)
    if isinstance(candidate, sp.Piecewise):
        candidate = _cases_under_their_tests(candidate, context)
    if isinstance(candidate, sp.Piecewise) and len(candidate.args) == len(pushed):
        return product
    return candidate


def _absorbed_cases(
    cases: list[tuple[sp.Basic, sp.Basic]], facts: list[list[Relational]], converter: Converter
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
            there = _with_fact(there, fact, converter)
        try:
            same = value == there or scalar_form(value - there, converter.context) == 0
        except Exception:
            same = False
        if not same:
            break
        del cases[-2]
    return cases


def _facts(test: sp.Basic) -> list[Relational]:
    """The relations a test implies on its own: itself, or each relation of a
    conjunction."""
    if isinstance(test, Relational):
        return [test]
    if isinstance(test, sp.And):
        return [part for part in test.args if isinstance(part, Relational)]
    return []


def _with_fact(value: sp.Basic, fact: Relational, converter: Converter) -> sp.Basic:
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
            restricted = _restricted(value, variable, values, converter)
            if restricted != value:
                return restricted
    if not isinstance(fact, sp.Eq):
        return value
    # Orient an equality once. A substitution cannot introduce an
    # unrelated parameter, or exchange x and y back and forth.
    new, old = sorted(fact.args, key=sp.default_sort_key)
    if old.is_number or new.has(old) or not new.free_symbols <= value.free_symbols:
        return value
    found = _at(value, old, new, converter)
    return value if found is None else found


def _restricted(
    value: sp.Basic, variable: sp.Symbol, values: sp.Set, converter: Converter
) -> sp.Basic:
    """`value` where `variable` is restricted to the real `values` (see `_with_fact`)."""
    if isinstance(values, sp.FiniteSet) and len(values) == 1:
        found = _at(value, variable, values.args[0], converter)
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
            return _from_an_end(converter, value, variable, left.sup, 1, "nonzero")
        return value
    if not isinstance(values, sp.Interval):
        return value
    if values.sup is sp.oo and values.inf.is_finite:
        sign = "positive" if values.left_open else "nonnegative"
        return _from_an_end(converter, value, variable, values.inf, 1, sign)
    if values.inf is sp.S.NegativeInfinity and values.sup.is_finite:
        sign = "positive" if values.right_open else "nonnegative"
        return _from_an_end(converter, value, variable, values.sup, -1, sign)
    return value


def _from_an_end(
    converter: Converter, value: sp.Basic, variable: sp.Symbol, end: sp.Basic,
    side: int, sign: str,
) -> sp.Basic:
    """Settle signs and tests on a ray or a punctured line.

    Translation by an endpoint is a proof device. Use it to discharge
    a conditional or orient a denominator by a known sign. Leave the
    remaining arithmetic in its original variable.
    """
    unknown = sp.Dummy("t", real=True, **{sign: True})
    shifted = end + side * unknown

    def decide(part: sp.Basic) -> sp.Basic:
        if part.is_Atom or not part.has(variable) or _binds(part):
            return part
        if part.is_Pow and part.exp.is_negative and part.exp.is_odd and part.base.is_Add:
            base = _at(part.base, variable, shifted, converter)
            if base is not None and base.is_negative:
                return -converter.raised(-decide(part.base), part.exp)
        if isinstance(part, (Relational, sp.sign, sp.Abs, sp.Heaviside, sp.Min, sp.Max)) or (
            part.is_Pow and part.base == 0
        ):
            found = _at(part, variable, shifted, converter)
            if found is not None and found.func != part.func:
                result = _at(found, unknown, side * (variable - end), converter)
                if result is not None:
                    return result
        args = tuple(map(decide, part.args))
        return part if args == part.args else converter.rebuilt(part, args)

    return decide(value)


def _binds(part: sp.Basic) -> bool:
    return isinstance(part, (*_BOUND, Antidifference, sp.Lambda)) or binds_values(part)


#: Values that show a substitution met something undefined.
_UNDEFINED = (sp.nan, sp.zoo, sp.oo, sp.S.NegativeInfinity, sp.AccumBounds)


def _at(
    value: sp.Basic, old: sp.Basic, new: sp.Basic, converter: Converter
) -> sp.Basic | None:
    """`value` with `old` replaced by `new`, or None if a part of it becomes undefined
    or infinite there or a variable would be captured."""
    touched = old.free_symbols | new.free_symbols

    def put(part: sp.Basic) -> sp.Basic:
        if part == old:
            return new
        if part.is_Atom or not part.has(old):
            return part
        if _binds(part):
            bound = getattr(part, "variables", None)
            if bound is None or touched.intersection(bound):
                raise ValueError("bound")
        rebuilt = converter.rebuilt(part, tuple(map(put, part.args)))
        if rebuilt.has(*_UNDEFINED) and not part.has(*_UNDEFINED):
            raise ValueError("undefined")
        return rebuilt

    try:
        return put(value)
    except Exception:
        return None


def _divergent(series: sp.Sum, context: Context) -> sp.Basic:
    """Replace each unevaluated divergent series over a declared variable with its
    infinity.

    A series whose terms tend to a nonzero limit diverges to `inf` or `-inf` by the
    limit's sign. Sympy finds the limit of `h^k` only when it knows which side of one
    `h` lies, so the limit is taken over the declared range of `h`, expressed through a
    positive variable (see `covering`). `SUM(h^k, k, 0, inf)` is thus `inf` for `h`
    declared above one, the else case of the closed form's conditional.
    """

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


def _absorbed_by_infinity(total: sp.Add) -> sp.Basic:
    """Drop the terms with variables from each sum with a real infinite term.

    Derive takes a variable for a finite value, so `inf - 1/x` is `inf`, like
    `inf - x`, where sympy keeps `1/x` as possibly infinite. Terms holding an infinity
    themselves stay, so `inf - inf*x` is not decided.
    """
    infinities = (sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan)

    kept = [
        term
        for term in total.args
        if not term.free_symbols or term.has(*infinities) or not term.is_Atom
        and term.has(sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.Derivative)
    ]
    return total if len(kept) == len(total.args) else sp.Add(*kept)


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
        if not expression.has(Commanded):
            return expression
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


def _difference(relation: Relational, context: Context) -> sp.Basic | None:
    """A test and its subsequent simplification can ask for the same difference."""
    return attempt(
        relation, lambda r: _remembered(r.lhs - r.rhs, context, _constructed)
    )


def _truths(test: sp.Basic, context: Context) -> Iterator[sp.Basic]:
    """Forms of `test` worth checking, easiest first.

    A difference that is a number is also multiplied out, which a complex one needs:
    `(2 + 3*#i)^2 = 1` is decided by `-6 + 12*#i` being nonzero.
    """
    yield test
    if not isinstance(test, Relational):
        return
    reading = attempt(test, lambda t: t.func(t.lhs, t.rhs))
    if reading is not None:
        yield reading
    if isinstance(test.lhs, sp.MatrixExpr) or isinstance(test.rhs, sp.MatrixExpr):
        # A difference of vector variables is a matrix expression, which sympy takes
        # for unequal to zero.
        return
    difference = _difference(test, context)
    if difference is None:
        return
    reading = attempt(test, lambda t: t.func(difference, 0))
    if reading is not None:
        yield reading
    if difference.is_number and not difference.is_Number:
        reading = attempt(test, lambda t: t.func(sp.expand(difference), 0))
        if reading is not None:
            yield reading


# -- the calculus heads ------------------------------------------------------


def _evaluate(head: sp.Basic, context: Context) -> sp.Basic:
    """Evaluate one calculus head, or return it unchanged if it won't evaluate.

    Called on each head as it is built, with operands already evaluated. This lets an
    `IF` test contain one: ODE1.MTH uses `DIF(u, x)` to ask whether `u` depends on `x`,
    and needs the derivative, not a `Derivative`.

    A head that doesn't evaluate is retried with its operands spelled as an answer would
    spell them. Derive integrates over the exponentials defining `COSH`.
    For example, BESSEL.MTH's
    `INT(#e^(-z*COSH(t))*COSH(n*t), t, 0, inf)` becomes two integrals of exponentials,
    as Derive prints. Left as `COSH`, the integral would stand and later rewrites would
    change its integrand.

    Exponents that are constant are made so first; see `_constant_exponents`. A `MOD`
    is worked on as its definition, a floor, and an answer's floors that make up a
    `MOD` are collected into one again.
    """
    # A deferred simulation is no ordinary function of its free names.
    # In particular its formal derivatives have no worksheet meaning.
    if has_deferred_draws(head):
        return head
    written = forced(head, _constant_exponents)
    head = residues_as_floors(written)
    value = _answer_in_words(head, context)
    if value is not None:
        return floors_as_residues(value)
    spelled = attempt(head, _by_definition)
    if spelled is not None and spelled != head and _retryable(spelled):
        again = _answer_in_words(spelled, context)
        if again is not None:
            return floors_as_residues(again)
    if isinstance(head, (sp.Integral, Antidifference)):
        return forced(written, lambda h: _integral_of_operand(h, context))
    return written


def _retryable(head: sp.Basic) -> bool:
    """Limit the search on a rewritten body separately from its bounds.

    A long symbolic endpoint need not complicate finding a sum or an
    antiderivative. The whole calculation must still fit the expansion limits.
    """
    body = head.function if isinstance(head, (sp.Sum, sp.Product, sp.Integral)) else head
    return not larger_than(body, 200) and manageable(head)


def _integral_of_operand(head: sp.Basic, context: Context) -> sp.Basic:
    """Try a remaining integral or antidifference with its operand simplified.

    The original factors are often essential for integration, so try them
    first. Conversely, SQRT(1 - SIN(t)^2) becomes ABS(COS(t)), whose
    integral over [0, pi/2] is immediate. Do this at the binder itself.
    Newly returned integrals and unevaluated alternatives are values.
    """
    function, *rest = head.args
    normal = _finished(function, context)
    if normal == function:
        return head
    roots = Roots(whatever=context.branch is Branch.ANY)
    if roots.written(normal) == roots.written(function):
        return head
    candidate = head.func(roots_joined(normal), *rest)
    answer = _answer_in_words(candidate, context)
    if answer is None or answer.has(head, candidate):
        return head
    return floors_as_residues(answer)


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
    if isinstance(head, (sp.Limit, Taylor)):
        expression, variable, point = head.args[:3]
        direction = str(head.args[3]) if isinstance(head, sp.Limit) else "+-"
        points = {variable: point}
        if not fixed_sheets(expression, points, direction):
            # Keep each logarithm's phase in its surroundings. Two jumps can
            # cancel and the one-sided limits of a square can agree.
            if not point.is_real or not manageable(expression) or not any(
                variable in node.free_symbols and node.has(sp.I)
                for node in expression.atoms(sp.log)
            ):
                return head
            split = _finished(expression, context)
            if split == expression or not fixed_sheets(split, points, direction):
                return head
            expression = split
            head = head.func(expression, *head.args[1:])
        if isinstance(head, Taylor) and any(phases_at_cut(expression, points)):
            # A series from one side need not represent the principal phase
            # on the other side, even when both derivatives agree.
            return head
    if isinstance(head, sp.Integral):
        pieces = _integral_by_branches(head, context)
        if pieces is None:
            pieces = _integral_by_pieces(head, context)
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
        value = _integral_in_context(head, context)
        if context.branch is Branch.ANY:
            # Under Branch Any a logarithm of a power is split with no absolute value:
            # `INT((TAN(t)^2 + 1)/TAN(t), t)`, found as `LN(TAN(t)^2)/2`, is
            # `LN(TAN(t))`, and its exponential is not `ABS(TAN(t))`.
            return forced(value, lambda e: scalar_form(e, context))
        return value
    if isinstance(head, (sp.Sum, sp.Product)):
        closed = _closed_by_rule(head, context)
        if closed is not None:
            return closed
    if isinstance(head, (sp.Sum, sp.Product)) and not _searchable(head):
        return head
    if isinstance(head, sp.Product):
        return _closed_product(head, context)
    if isinstance(head, sp.Sum):
        return _summation(head)
    if isinstance(head, sp.Limit):
        geometric = _geometric_terms_limit(*head.args[:3], context)
        return _limit(head, context) if geometric is None else geometric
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
    value = None
    if head.expr.has(sp.RootSum) and len(head.variable_count) == 1:
        ((variable, count),) = head.variable_count
        if count == 1 and isinstance(variable, sp.Symbol):
            value = attempt(head.expr, lambda e: _by_residues(e, variable))
    if value is None:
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


def _by_residues(expression: sp.Basic, variable: sp.Symbol) -> sp.Basic | None:
    """Differentiate logarithmic sums over poles separately from the other terms."""
    fractions, rest = [], []
    for term in sp.Add.make_args(expression):
        scale, total = term.as_independent(variable, as_Add=False)
        if isinstance(total, sp.RootSum):
            fraction = derivative_over_poles(total, variable)
            if fraction is not None:
                fractions.append(scale * fraction)
                continue
        rest.append(term)
    if not fractions:
        return None
    value = sp.Add(*fractions)
    if rest:
        value += sp.Derivative(sp.Add(*rest), variable, evaluate=False).doit(deep=False)
    return value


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
    return isinstance(part, (AppliedUndef, sp.Pow, Power, RealPower)) or (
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


def _integral_in_context(head: sp.Integral, context: Context) -> sp.Basic:
    """Pass the declared intervals of a definite integral's parameters to
    the check of its answer. The integration variable is bound here."""
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return integral(head)
    parameters = head.function.free_symbols - {head.limits[0][0]}
    bounded = [
        p
        for p in parameters
        if isinstance(p, sp.Symbol)
        and not isinstance(p, sp.Dummy)
        and p.is_real
        and context.domain(p.name).has_interval
    ]
    if not bounded:
        return integral(head)
    converter = Converter(context)
    ranges = tuple((p, converter.declared_range(p)) for p in sp.ordered(bounded))
    return integral(head, ranges)


def _integral_by_pieces(head: sp.Integral, context: Context) -> sp.Basic | None:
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
        piece = sp.Integral(case, (variable, stretch.start, stretch.end))
        part = _integral_in_context(piece, context)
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
    spread = waves_as_sums(total)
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
    `3*y^3/2 - y^2 + y` in expanded form.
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
    separately. A polynomial in waves can itself be a short linear combination.
    Find that combination before handing any terms to sympy's search.
    """
    index, low, high = head.limits[0]
    if low.has(sp.oo, -sp.oo) or high.has(sp.oo, -sp.oo):
        return None
    expanded = attempt(head.function, sp.expand)
    if expanded is None:
        return None
    calls = {f for f in expanded.atoms(TrigonometricFunction) if f.has(index)}
    if not calls or _telescoping(expanded, index):
        return None
    terms = [t for t in sp.Add.make_args(expanded) if t.has(*calls)]
    if any(t.as_independent(index, as_Add=False)[1] not in calls for t in terms):
        # A finite Fourier series has constant amplitudes. Keep poles and
        # index-dependent coefficients out of the wave calculation.
        polynomial = sp.Add(*terms)
        if not all(isinstance(f, (sp.sin, sp.cos)) for f in calls):
            return None
        axes = {call: sp.Dummy() for call in calls}
        named = polynomial.xreplace(axes)
        if named.has(index) or not named.is_polynomial(*axes.values()):
            return None
        series = bounded(polynomial, lambda p: trigonometry.region(p, context))
        # Each frequency costs one geometric sum and possibly a condition
        # on its step. Do not generate more of them than there were terms.
        if sum(f.has(index) for f in series.atoms(TrigonometricFunction)) > len(terms):
            return None
        expanded = expanded - polynomial + series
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


def _closed_product(head: sp.Product, context: Context) -> sp.Basic:
    """A product, by sympy first and then by definition.

    Sympy can't do infinite products like `PRODUCT(1 - 1/k^2, k, 2, inf)` directly, but
    it can take the limit of the partial products, which is the definition. So an
    infinite product sympy leaves standing goes to `_partial_products`.
    """
    # SymPy issue, still in 1.15.x: Product._eval_product assumes
    # prod(f(k)^r) = prod(f(k))^r even for fractional r and signed f.
    # This loses phases on any branch. Count such products directly.
    if any(
        p.base.has(*head.variables) and not p.exp.has(*head.variables)
        and not p.exp.is_integer and not positivity.nonnegative(p.base)
        for p in head.function.atoms(sp.Pow)
    ):
        if len(head.limits) != 1 or not _counted(head):
            return head
        index, low, high = head.limits[0]
        total = counted_total(
            "PRODUCT", [low, high],
            lambda k: replaced(head.function, {index: k}), context, lambda: False,
        )
        return head if total is None else total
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


def _additive_phase(expression: sp.Basic, phase: sp.Basic, variable: sp.Basic) -> bool:
    """Can the finite limit of this phase be taken separately?

    Sums and constant multiples preserve a vanishing error. In a quotient
    such as (ATAN(y, -1) + pi)/y the error can determine the entire limit.
    """
    if expression == phase or not expression.has(phase):
        return True
    if expression.is_Add:
        return all(_additive_phase(term, phase, variable) for term in expression.args)
    if expression.is_Mul:
        varying = [factor for factor in expression.args if factor.has(variable)]
        return len(varying) == 1 and _additive_phase(varying[0], phase, variable)
    return False


# SymPy issue, still in 1.15.0rc3: the left limits of arg(-1 + I*y) and
# atan2(sin(y), -1) at zero are pi instead of -pi.
def _limit_at_cut(head: sp.Limit, context: Context | None) -> sp.Basic | None:
    """Follow a phase to the negative real axis from the side its path takes.

    An analytic ordinate with a nonzero leading coefficient has an isolated
    zero. Its sign on each side follows from the parity of the order. For a
    fixed abscissa distinguish zero explicitly: the phase of x + i*y tends
    to +/-pi/2 there, even when x is a nonnegative parameter such as a^2.

    Inside a larger expression keep the whole angle for cancellations. At a
    negative abscissa, follow each side on its own continuous branch. A phase
    with a fixed abscissa can also contribute its limit as an additive term.
    """
    expression, variable, point, direction = head.args
    right, left = {}, {}
    conditional = False
    for phase, x, y in phases_at_cut(expression, {variable: point}):
        if not (real_where_defined(x) and real_where_defined(y)):
            return head
        t = sp.Dummy(real=True)
        shifted = y.subs(variable, point + t)
        if not manageable(shifted):
            return head
        if not entire(shifted, shifted.free_symbols):
            # A quotient of entire functions is analytic away from its poles.
            if shifted.has(sp.tan):
                shifted = shifted.replace(sp.tan, lambda a: sp.sin(a) / sp.cos(a))
            num, den = shifted.as_numer_denom()
            if not (
                entire(num, num.free_symbols)
                and entire(den, den.free_symbols)
                and positivity.nonzero(den.subs(t, 0))
            ):
                return head
        coefficient, order = shifted.leadterm(t)
        sign = positivity.sign(coefficient)
        if not sign or not (order.is_Integer and order.is_positive):
            return head
        if not x.has(variable) and _additive_phase(expression, phase, variable):
            # SIGN(0) is ±1 on the worksheet. A vertical approach gives
            # exactly pi/2 from above. Keep the direction outside the
            # cases so the phases of conjugates can cancel.
            angle = sp.Piecewise((0, x > 0), (sp.pi, x < 0), (sp.pi / 2, True))
            right[phase] = sign * angle
            left[phase] = -right[phase] if order.is_odd else right[phase]
            if order.is_odd and positivity.sign(x) is None:
                conditional = True
            continue
        # Near a strictly negative abscissa, measure from the negative axis.
        # This leaves a continuous ratio even when the ordinate vanishes.
        if entire(x, x.free_symbols) and positivity.negative(x.subs(variable, point)):
            offset = sp.atan(y / x)
            right[phase] = offset + sign * sp.pi
            left[phase] = offset - sign * sp.pi if order.is_odd else right[phase]
            continue
        # A parameter in the quotient can change its order of vanishing.
        # For instance, (a^2 + y)/y tends to 1 at a = 0 only.
        if x.free_symbols - {variable}:
            return head
        right[phase] = left[phase] = sp.pi * sp.sign(y) / 2 - sp.atan(x / y)
    if not right:
        return None

    def along(side: str) -> sp.Basic:
        beside = expression.xreplace(left if side == "-" else right)
        # Collect before comparing the two sides. For instance, the
        # modulus can contribute log(4)/2 - log(2) on both sides.
        answer = _limit(sp.Limit(beside, variable, point, dir=side), context)
        if context is not None and not answer.has(sp.Limit):
            answer = _finished(answer, context)
        return bounded(answer, sp.signsimp)

    if str(direction) == "+-" and right != left:
        answer = _joined_limits(head, along("+"), along("-"))
        # A jump for negative x need not rule out a limit for positive x.
        return head if conditional and answer is sp.nan else answer
    answer = along(str(direction))
    return head if answer.has(sp.Limit) else answer


def _limit(head: sp.Limit, context: Context | None = None) -> sp.Basic:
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
    if point.is_real and expression.has(sp.arg, sp.atan2):
        try:
            phase_limit = _limit_at_cut(head, context)
        except Exception:
            return head
        if phase_limit is not None:
            return phase_limit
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
    vanished = attempt(denominator, lambda d: trigonometry.pythagorean(sp.expand(d)))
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
    value = value.xreplace(
        {s: sign_head(s) for s in value.atoms(sp.sign) if s.args[0].is_Pow}
    )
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

    return expression.replace(
        lambda c: isinstance(c, (sp.sign, sp.Abs)) and isinstance(c.args[0], sp.AccumBounds),
        _bounds_head,
    )


def _bounds_head(node: sp.Basic) -> sp.Basic:
    bounds = node.args[0]
    low, high = bounds.args
    if not (low.is_extended_real and high.is_extended_real):
        return node
    if isinstance(node, sp.sign):
        return sp.AccumBounds(sp.sign(low), sp.sign(high))
    if low.is_extended_nonnegative:
        return bounds
    if high.is_extended_nonpositive:
        return sp.AccumBounds(-high, -low)
    return sp.AccumBounds(0, sp.Max(-low, high))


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
        isinstance(factor, sp.sign) and real_where_defined(factor.args[0])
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
    return _joined_limits(head, *sides)


def _joined_limits(head: sp.Limit, right: sp.Basic, left: sp.Basic) -> sp.Basic:
    """Combine the two one-sided limits with the worksheet's ± convention."""
    if right.has(sp.Limit) or left.has(sp.Limit):
        return head
    if right == left:
        return right
    if right != -left:
        return sp.nan
    # Opposite infinite sides make unsigned infinity, which Derive writes `±inf`.
    return sp.zoo if _real_infinity(right) else PlusMinus(right)


# -- the FACTOR, EXPAND and SOLVE heads ---------------------------------------


def solution_form(answer: sp.Basic | None, context: Context) -> sp.Basic | None:
    """Publish a solution through the same arithmetic constructor as a scalar."""
    return solutions_written(answer, context, _Builder(context).spell)


def _commanded(
    name: str, values: list, divisors: list, context: Context
) -> sp.Basic:
    """Run `FACTOR`, `EXPAND`, `RATE` or one of the solving functions on its evaluated
    arguments.

    `FACTOR(u, amount, x, y, ...)`, `EXPAND(u, amount, x, y, ...)` and `SOLVE(u, x)`
    are the in-expression forms of those commands, so simplifying them runs the
    command, as in the original.

    The operand is prepared at exact precision, as the command itself would do.
    Solving uses `_solver_operand` to retain the equation and its denominators.
    Factoring and expansion also leave an equation undecided. The result is wrapped in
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
    if name in _SOLVING_HEADS and values:
        args = [_solver_operand(values[0], exact), *values[1:]]
    else:
        args = [
            _transform(value, exact, decide=False) if not place or name == "RATE" else value
            for place, value in enumerate(values)
        ]

    def decide(value: sp.Basic) -> sp.Basic:
        return _transform(value, exact, decide=True)

    match name:
        case "SOLVE":
            vector = isinstance(values[0], Vector) if values else False
            answer = solve_head(args, divisors, context, decide, vector)
            answer = solution_form(answer, exact)
        case "SOLUTIONS":
            answer = solutions_head(args, divisors, context, decide)
            answer = solution_form(answer, exact)
        case "NSOLVE" | "NSOLUTIONS":
            answer = nsolve_head(args, context, name == "NSOLUTIONS")
        case "RATE":
            return _rate_head(args, context)
        case _:
            answer = _decided_form(_factor_head(name, args, context), exact)
    if answer is None:
        return Commanded(_command_head(name, args))
    return Commanded(answer)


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
    A word that names no valid amount is read as a variable. A matrix amount on
    anything but a matrix leaves the call as written:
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
        values = [value for value in values if positivity.nonnegative(value)]
        values = [value for value in values if positivity.nonnegative(1 - value)]
    return values[0] if len(values) == 1 else None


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


#: Express both functions as factorial ratios. `COMB(z, w)` is `z!/(w!*(z - w)!)`
#: and `PERM(z, w)` is `z!/(z - w)!`.
_AS_FACTORIALS: dict[type, Callable[..., sp.Basic]] = {
    sp.binomial: _as_binomial,
    sp.ff: _as_falling,
}


# SymPy issue, still in 1.15.0rc3: the hypergeometric search doesn't return on
# `Sum(factorial(n)/(factorial(k)*factorial(n - k)), (k, 0, n))`, which it sums at once
# written as `binomial(n, k)`. The same cause as at `_searchable`.
# Leave COMB under a calculus head alone. See _Builder.build.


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
    if fraction is sp.S.Half:
        return coefficient * sp.sqrt(sp.pi) / 2
    return coefficient * sp.factorial(fraction)


# -- operations on finished operands ------------------------------------------


def _distributed(expression: sp.Basic) -> sp.Basic:
    """Distribute every matrix product over the sums inside it.

    `a . (b + c)` becomes `a . b + a . c`, and `(b + c) . a` becomes `b . a + c . a`.
    Distribute even when doing so adds an operation.

    This is deliberately the only rewrite applied to expressions containing a matrix.
    The others are written for scalars and mangle matrices (`radsimp` returns a plain
    product of two matrices sympy can't work with). Sympy handles the remaining
    simplifications during matrix construction.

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


#: Rewrite hyperbolic functions using exponentials and their inverses using logarithms.
_HYPERBOLIC = (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)

def _as_arc_cosh(argument: sp.Basic) -> sp.Basic:
    """`ACOSH(z)` as `2*LN(SQRT(z + 1) + SQRT(z - 1)) - LN(2)`.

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
    """`ACOTH(z)` as `LN((z + 1)/(z - 1))/2`.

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

#: The definitions that put equations in the solver's vocabulary.
_SOLVER_DEFINITIONS = {
    sp.Min: sp.Abs,
    sp.Max: sp.Abs,
    **{head: sp.exp for head in _HYPERBOLIC},
}

#: Map each function to the one used to express it. `SEC`, `CSC`, `ASEC` and `ACSC`
#: are reciprocals and their arcs. Hyperbolic functions and their inverses use
#: exponentials and logarithms. `ERFC` is the complement of `ERF`. `STEP` is a half
#: plus half a sign. `MIN` and `MAX` are the midpoint minus or plus half the distance.
#: A reciprocal tangent is a signed multiplicity in `factored`. Both exports use COT.
_DEFINED_OVER: dict[type, type] = {
    sp.cot: sp.tan,
    sp.sec: sp.cos,
    sp.csc: sp.sin,
    sp.asec: sp.acos,
    sp.acsc: sp.asin,
    sp.erfc: sp.erf,
    sp.Heaviside: sp.sign,
    **_SOLVER_DEFINITIONS,
    **{head: sp.log for head in INVERSE_HYPERBOLIC},
}


def _by_definition(expression: sp.Basic) -> sp.Basic:
    """The vocabulary of a calculus search. Leave factorial ratios
    intact under the binder (see _searchable)."""
    return _definitions(in_vocabulary(expression), _DEFINED_OVER)


def _definitions(expression: sp.Basic, definitions: dict[type, type]) -> sp.Basic:
    """Translate a solver or calculus input without worksheet simplifications."""
    if not expression.has(*definitions):
        return expression
    return expression.replace(
        lambda node: type(node) in definitions,
        lambda node: forced(node, lambda n: _defined_head(n, definitions)),
    )


def _defined_head(node: sp.Basic, definitions: dict[type, type]) -> sp.Basic:
    """Translate just this head. Rewriting the arguments could turn a
    cosine inside a hyperbolic function into exponentials too."""
    over = definitions.get(type(node))
    if over is None:
        return node
    if definitions is _DEFINED_OVER and type(node) in _WRITTEN_AS:
        written = _WRITTEN_AS[type(node)](*node.args)
        if written != node:
            return written
    standing = [sp.Dummy(**_known(arg)) for arg in node.args]
    written = node.func(*standing).rewrite(over)
    return written.xreplace(dict(zip(standing, node.args)))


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


# -- scalar construction ----------------------------------------------------


class _Builder:
    """Construct one connected region, sharing repeated expressions.

    A kernel's operands go to `_finished`, which handles their arithmetic.
    Sums, products and integer powers share the enclosing region.
    Source recursion descends into proper subtrees. Definitions,
    such as SEC in terms of COS, generate operations in a smaller
    vocabulary. They share completed subtrees with the input.
    """

    def __init__(self, context: Context):
        self.converter = Converter(context)
        self.beyond = sealing.Seal({sealing.REACH})
        self.context = context
        self.memo: dict[sp.Basic, sp.Basic] = {}

    def finish(self, argument: sp.Basic) -> sp.Basic:
        return _finished(argument, self.context)

    def zero(self, expression: sp.Expr) -> bool:
        """Check a potential zero before inversion or a sign decision.

        Equal rows have already met. Arithmetic can expose cancellation
        inside a bracket or between logarithms with shared coordinates.
        For a wave identity only the Laurent numerator matters. Choosing
        a frequency basis belongs to the whole quotient.
        """
        value = self.operands(expression)
        if value.is_Mul:
            return zero_product(value)
        if value.is_Add and (
            any(term.has(sp.Add) for term in value.args)
            or len(value.atoms(sp.log)) > 1
        ):
            value = scalar_form(value, self.context, finish=self.finish)
        return value == 0 or (
            value.is_Add and trigonometry.involves_waves(value) and wave_values.vanishes(value)
        )

    def scalar(self, expression: sp.Basic) -> sp.Basic:
        if isinstance(expression, (sp.Symbol, sp.Rational)):
            return expression
        polynomial = _plain_polynomial_form(expression, self.context)
        if polynomial is not None:
            return self.spell(polynomial)
        if expression.has(sp.MatrixExpr, Vector):
            return self.collect(forced(expression, _distributed))
        return self.region(self.operands(expression))

    def collect(self, value: sp.Basic) -> sp.Basic:
        """Bounded arithmetic on input that bypassed construction."""
        return self.spell(scalar_form(value, self.context, finish=self.finish))

    def operands(self, expression: sp.Basic) -> sp.Basic:
        expression = self.beyond.sealed(expression)
        if expression.has(*POLAR):
            expression = forced(expression, sp.unpolarify)
        operands = self.build(expression)
        return self.beyond.restored(operands, "constructing operands")

    def region(self, operands: sp.Basic) -> sp.Basic:
        collected = scalar_form(
            operands, self.context, finish=self.finish,
            constructed=True,
        )
        return self.spell(collected)

    def spell(self, value: sp.Basic) -> sp.Basic:
        if not isinstance(value, sp.Expr) or not value.is_commutative or value.has(Vector):
            return value
        arithmetic = factored.read(self.beyond.sealed(value), self.beyond.kernels, make=self.join)
        return floors_as_residues(factored.layout(
            arithmetic, apart=self.context.exponential is Direction.EXPAND,
        ))

    def join(self, value: factored.Value) -> factored.Value:
        """A new coefficient is an operand, irrespective of how it arose.

        A zero row can leave one product, a canceled denominator can
        leave one sum, and a perfect square can leave one absolute
        value. Dispatch on the surviving rows and powers. No constructor
        here enters the collector or makes another frequency choice.
        """
        if isinstance(value, factored.Sum):
            if any(
                isinstance(base, (sp.atan, sp.arg))
                for row in value.terms for base, _ in row.powers
            ):
                node = factored.expression(value, inert=True)
                result = self.sum(node)
                if result != node:
                    value = factored.read(result)
            value = factored.grouped(value)
        if isinstance(value, factored.Sum) or not value.powers:
            return value
        heads = {type(b) for b, _ in value.powers}
        signed = heads.intersection((sp.Abs, sp.sign, sp.conjugate))
        if not signed and not heads.intersection((PlusMinus, sp.Pow, sp.exp, RealPower)):
            return value
        node = factored.expression(value, inert=True)
        result = sign_head(node) if signed else node
        if result.is_Mul:
            result = self.product(result)
        if isinstance(result, (sp.Abs, sp.sign)):
            result = settled_head(result, self.context)
        return value if result == node else factored.read(result)

    def build(self, node: sp.Basic) -> sp.Basic:
        if node.is_Atom:
            return node
        if node not in self.memo:
            construct = self.held if _binds(node) else self.construct
            self.memo[node] = forced(node, construct)
        return self.memo[node]

    def held(self, node: sp.Basic) -> sp.Basic:
        """A binder is opaque to its surroundings. Its body can have
        identities of its own. Never reopen the calculus search here."""
        if isinstance(node, sp.Sum):
            answer = _divergent(node, self.context)
            if answer != node:
                return answer
            # The summation rule already considered the wave coordinates.
            # Changing them after declining the sum could turn a held
            # product into a new geometric sum on the next read.
            if any(f.has(*node.variables) for f in node.function.atoms(TrigonometricFunction)):
                return node
        if isinstance(node, sp.Subs):
            # Keep the substituted names bound, including any integral
            # whose free parameter is awaiting this substitution.
            return sp.Subs(self.build(node.expr), node.variables, node.point)
        if not isinstance(node, (sp.Integral, sp.Sum, sp.Product, Antidifference)):
            return node
        body, *rest = node.args
        # The summation search terminates on COMB but can hang on its
        # definition as a factorial quotient. Leave that form intact.
        if body.has(*_AS_FACTORIALS):
            return node
        if isinstance(node, sp.Integral):
            # A failed search leaves the integrand in its original
            # coordinates. In particular splitting a denominator here can
            # conceal an integrable singularity or create a new search.
            written = _by_definition(body)
            if written.has(sp.gamma):
                written = written.replace(sp.gamma, _as_factorial)
        else:
            written = self.finish(body)
        return node if written == body else node.func(written, *rest)

    def construct(self, node: sp.Basic) -> sp.Basic:
        """Consume information that lowering an operand would destroy."""
        if isinstance(node, sp.Piecewise):
            return self.cases(node)
        if isinstance(node, (sp.asin, sp.acos, sp.atan)) and node.has(sp.I):
            # A vertical strip can settle the inverse before its inner
            # function is written in real and imaginary parts.
            inverse = settled_head(node, self.context)
            if inverse != node:
                return self.build(inverse)
        if isinstance(node, sp.log) and node.has(sp.I):
            extracted = complex_forms.logarithm_of_root(node.args[0])
            if extracted is not None:
                return self.build(extracted)
        if node.is_Mul and node.has(sp.sign):
            node = self.sign_factors(node)
        node = sign_head(node, self.finish)
        if (node.is_Add or node.is_Mul) and node.has(sp.I, sp.S.NegativeOne):
            node = _among_small_operands(node, complex_forms.siblings)
        if node.is_Atom:
            return node
        if node.is_Add or node.is_Mul:
            args = complex_forms.factors(node, self.build)
        else:
            operand = self.finish if is_kernel(node, rational=True) else self.build
            args = tuple(map(operand, node.args))
        if args != node.args:
            rebuilt = self.converter.rebuilt(node, args)
            if isinstance(node, Application) and rebuilt.func != node.func:
                # A call can evaluate as soon as its argument is known.
                # In particular an odd function of -u produces a product
                # whose inner call still needs its definition.
                return self.build(rebuilt)
            node = rebuilt
        return self.apply(node)

    def apply(self, node: sp.Basic) -> sp.Basic:
        """The constructor is determined by the surviving operation."""
        if (node.is_Add or node.is_Mul) and any(
            isinstance(a.base if a.is_Pow else a, _COMBINATORIAL) for a in node.args
        ):
            node = _among_small_operands(node, _combinatorial)
        if (node.is_Add or node.is_Mul) and node.has(sp.factorial) and node.has(sp.sin):
            node = _among_small_operands(node, _reflected_factorials)
        if node.is_Add:
            return self.sum(node)
        if node.is_Mul:
            return self.product(node)
        if isinstance(node, (sp.Pow, sp.exp)):
            return self.power(node)
        return node if node.is_Atom else self.call(node)

    def sign_factors(self, product: sp.Mul) -> sp.Basic:
        """A sum can supply or consume a sign in a product. Keep the
        parity of a hyperbolic factor until the sign is available, before
        its definition replaces it with exponentials.
        """
        if not any(a.is_Add for a in product.args):
            return product
        hidden = sealing.Seal({sealing.HYPERBOLIC}, self.finish)
        args = tuple(
            hidden.restored(self.finish(hidden.sealed(a)), "product coefficient")
            if a.is_Add else a for a in product.args
        )
        return product if args == product.args else self.converter.rebuilt(product, args)

    def cases(self, node: sp.Piecewise) -> sp.Basic:
        cases = settled_head(node, self.context)
        if cases == node:
            cases = bounded(node, lambda c: _cases_under_their_tests(c, self.context))
        if not isinstance(cases, sp.Piecewise):
            return self.build(cases)
        return sp.Piecewise(*(sealing.finished_operand(pair, self.finish) for pair in cases.args))

    def power(self, node: sp.Pow | sp.exp) -> sp.Basic:
        branch = powers.on_branch(node, self.context.branch)
        if branch != node:
            return branch
        value = complex_forms.head(node)
        if value != node:
            return value
        if node.is_Pow:
            phase = trigonometry.phase_power(node)
            if phase is not None:
                return phase
            root = trigonometry.half_angle_root(node)
            if root != node:
                return root
        return self.generated(powers.power(node, self.context), node)

    def sum(self, node: sp.Add) -> sp.Basic:
        if sp.oo in node.args or sp.S.NegativeInfinity in node.args:
            return _absorbed_by_infinity(node)
        if node.has(sp.atan):
            reduced = trigonometry.arc_tangent_sum(node)
            if reduced != node:
                return reduced
        return polar_logarithm(node) if node.has(sp.arg) else node

    def product(self, node: sp.Mul) -> sp.Basic:
        if any(isinstance(a, PlusMinus) for a in node.args):
            return ambiguous_product(node)
        if any(isinstance(a, sp.Piecewise) for a in node.args):
            reduced = bounded(node, lambda p: _conditional_product(p, self.context))
            if reduced != node:
                return reduced
        return self.generated(powers.product(node, self.context), node)

    @staticmethod
    def generated(joined: sp.Expr, node: sp.Expr) -> sp.Expr:
        if joined == node:
            return node
        # Splitting an exponent or joining powers can expose a
        # root of unity. The generated power already has a sheet.
        # Only the rectangular constructor applies to it.
        return sp.Mul(*(
            complex_forms.head(f) if f not in node.args and isinstance(f, (sp.Pow, sp.exp))
            else f for f in sp.Mul.make_args(joined)
        ))

    def call(self, node: sp.Basic) -> sp.Basic:
        if isinstance(node, (sp.Abs, sp.sign)) and isinstance(node.args[0], sp.AccumBounds):
            return _bounds_head(node)
        settled = settled_head(node, self.context)
        if settled != node:
            return settled
        if isinstance(node, complex_forms.RECTANGULAR_CALLS):
            value = complex_forms.head(node)
            if value != node:
                # The real components of a complex angle can contain
                # hyperbolic functions. Lower these with their real arguments.
                return self.build(value)
        if isinstance(node, (sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan, sp.atan2)):
            return trigonometry.call(node, self.context)
        if isinstance(node, sp.gamma):
            return _as_factorial(node.args[0])
        if isinstance(node, sp.factorial):
            argument = node.args[0]
            if argument.is_Rational and not argument.is_integer:
                return _as_factorial(argument + 1)
        written = _AS_FACTORIALS.get(type(node))
        if written is not None:
            quotient = written(*node.args)
            return node if quotient == node else self.apply(quotient)
        if type(node) in _DEFINED_OVER:
            # Edges of _DEFINED_OVER point to the lower vocabulary.
            # Build the generated operations, sharing their arguments.
            definition = _defined_head(node, _DEFINED_OVER)
            return node if definition == node else self.build(definition)
        return vocabulary_head(node)


def _constructed(expression: sp.Basic, context: Context) -> sp.Basic:
    local = _simplified_already.get()
    builder = local.builder if local else None
    if builder is None or builder.context is not context:
        builder = _Builder(context)
    return builder.scalar(_degrees_beside_pi(expression))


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


def _among_small_operands(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """Apply a local identity to the terms or factors that can be expanded."""
    if manageable(expression):
        return forced(expression, rewrite)
    if not expression.is_commutative or larger_than(expression, 1000):
        return expression
    small, held = [], []
    for arg in expression.args:
        (small if manageable(arg) else held).append(arg)
    if not held or len(small) < 2:
        return expression
    part = expression.func(*small)
    result = bounded(part, rewrite)
    return expression if result == part else expression.func(result, *held)


def _reflected_factorials(expression: sp.Basic) -> sp.Basic:
    """Reconcile x! (-x)! with pi*x/sin(pi*x) where the sine is already
    present. Reflection alone introduces 0/0 at x = 0. Only use it when
    the denominator cancels or was already required by the expression."""
    if sp.count_ops(expression) > _COMBSIMP:
        return expression
    for factorial in sorted(expression.atoms(sp.factorial), key=sp.default_sort_key):
        x = factorial.args[0]
        if x.could_extract_minus_sign() or not x.free_symbols:
            continue
        sine = sp.sin(sp.pi * x)
        if not expression.has(sine):
            continue
        pair = factorial * sp.factorial(-x)
        # Match only factors of the terms here, never inside another call.
        reflected = sp.pi * x / sine
        changed = []
        for term in sp.Add.make_args(expression):
            factors = term.as_powers_dict()
            if all(factors[f] == 1 for f in pair.args):
                term = term / pair * reflected
            elif all(factors[f] == -1 for f in pair.args):
                term = term * pair / reflected
            changed.append(term)
        result = sp.Add(*changed)
        if result != expression:
            old = expression.as_numer_denom()[1]
            new = result.as_numer_denom()[1]
            if (old / new).as_numer_denom()[1].is_Number:
                expression = result
    return expression


def _separate_factorials(
    expression: sp.Basic, back: dict[sp.Basic, sp.Basic]
) -> sp.Basic:
    """Give -x its own name inside factorials where reflection would make
    1/(x! (5-x)!) a sine over a polynomial, undefined at all six integers
    where the binomial is used. Shifts on either side, such as (x+1)!/x!
    and (5-x)!/(4-x)!, still simplify. Add the names to the substitutions
    `back` that restore the original operands."""
    factorials = expression.atoms(sp.factorial)
    apart = {}
    for left, right in combinations(factorials, 2):
        a, b = left.args[0], right.args[0]
        size = a + b
        if not size.is_Integer or not a.free_symbols:
            continue
        _, term = a.as_coeff_Add()
        if size >= 0:
            if not term.could_extract_minus_sign():
                term = -term
        elif size == -1 and expression.is_Mul:
            # A factor may complete the pair: x*(x-1)!*(-x)! should
            # shift to x!*(-x)! before reflection can intervene.
            if a + 1 in expression.args:
                term = -term
            elif b + 1 not in expression.args:
                continue
        else:
            continue
        if term not in apart:
            apart[term] = sp.Dummy()
    if apart:
        shifted = {}
        for factorial in factorials:
            offset, term = factorial.args[0].as_coeff_Add()
            if term in apart:
                shifted[factorial] = sp.factorial(offset + apart[term])
        expression = expression.xreplace(shifted)
        back.update({name: term.xreplace(back) for term, name in apart.items()})
    return expression


def _combinatorial(expression: sp.Basic) -> sp.Basic:
    """`combsimp`, if the expression is combinatorial and small enough.

    Not where a binomial `COMB(n, k)` has `n - k` a negative integer and `k` may be 0:
    `combsimp` makes it 0, but `COMB(k - 1, k)` is 1 at `k = 0`.

    The operands have their individual definitions, including the
    factorial quotients of the binomial and permutation functions.
    """
    if sp.count_ops(expression) > _COMBSIMP:
        return expression
    # SymPy issue, in 1.14 (1.15 not checked): `gammasimp` reduces every gamma of a
    # fraction to one of a number in (0, 1) with `expand_func`, which multiplies the
    # factors out as a polynomial in a dummy variable, so `combsimp((10^6/3)!)` doesn't
    # return in minutes. `_as_factorial` reduces the nearer ones first, at no such cost.
    if _has_far_factorial(expression):
        return expression
    for binomial in expression.atoms(sp.binomial):
        top, bottom = binomial.args
        below = top - bottom
        if below.is_integer and below.is_negative and bottom.is_zero is not False:
            return expression
    # combsimp searches below arbitrary calls. Let it see factorials and
    # shifts of their arguments, with the same name for a non-arithmetic
    # operand inside a shift and beside the factorial.
    leaves = kernel_names([expression], rational=True)
    visible = [leaf for leaf in leaves if isinstance(leaf, _COMBINATORIAL)]
    if not visible:
        return expression
    names = kernel_names([arg for leaf in visible for arg in leaf.args], rational=True)
    names.update({k: v for k, v in leaves.items() if k not in visible})
    names = {k: v for k, v in names.items() if not k.is_Atom}
    # A power can supply the factor for a factorial shift too:
    # n^(1-x)*(n-1)! = n^(-x)*n!. Keep the variable part of the
    # exponent out of combsimp just as for an unshifted power.
    back = {name: leaf for leaf, name in names.items()}
    substitutions = dict(names)
    for power, name in names.items():
        if not power.is_Pow or not power.base.is_Symbol:
            continue
        offset, _ = power.exp.as_coeff_Add()
        if offset.is_Integer and offset > 0 and sp.factorial(power.base - 1) in visible:
            substitutions[power] = power.base * name
            back[name] = power.base ** (power.exp - 1)
    lowered = expression.xreplace(substitutions)
    lowered = _separate_factorials(lowered, back)
    # A shift can consume k + 1 beside k!, but has no say in how
    # (1 - x)**(-k - 1)/(1 - x) is multiplied. Include only factors
    # or terms depending on a factorial or one of its arguments.
    variables = set().union(*(f.free_symbols for f in lowered.atoms(*_COMBINATORIAL)))
    separate, related = lowered.as_independent(*_COMBINATORIAL, *variables)
    answer = sp.combsimp(related)
    if answer.has(sp.gamma):
        answer = answer.replace(sp.gamma, _as_factorial)
    # A shorter way of writing an unrelated polynomial is not a
    # factorial identity. Leave its content to the arithmetic writer.
    if answer.atoms(*_COMBINATORIAL) == related.atoms(*_COMBINATORIAL):
        return expression
    return lowered.func(separate, answer).xreplace(back)
