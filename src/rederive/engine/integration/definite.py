"""Definite integrals: fixes for what sympy gets wrong between limits.

Sympy integrates through interior singularities, handles step functions only partially,
and answers under parameter conditions it could have split on. These functions examine
the integrand before sympy runs and fix its answer afterwards. The dispatch in
`indefinite` calls them, and any integral they need goes back through it.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, NamedTuple

import mpmath
import sympy as sp
from sympy.core import evalf as sympy_evalf
from sympy.core.cache import cacheit
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.simplify.fu import TR8

# Import the module rather than its names, since `indefinite` imports from this one.
from rederive.engine.integration import indefinite
from rederive.engine.integration.form import parametric_divisors
from rederive.engine.integration.proof import (
    Stretch,
    agrees,
    agrees_at,
    breaks_in_waves,
    positive_where_defined,
    proved_zero,
    unbroken,
)
from rederive.engine.integration.waves import waving, zeros_between, zeros_in_a_period
from rederive.engine import positivity
from rederive.engine.fresh import forgotten
from rederive.engine.ranges import Range, range_of
from rederive.engine.reach import expands_within_reach, manageable
from rederive.engine.rewriting import attempt
from rederive.engine.signs import folded_signs

__all__ = [
    "CONVERGENT",
    "UNDECIDED",
    "VERDICTS",
    "ParameterRanges",
    "across_the_steps",
    "at_the_singularities",
    "between_the_ends",
    "between_the_steps",
    "beyond_convergence",
    "breaks_endlessly",
    "by_reflection",
    "by_the_antiderivative",
    "by_the_place_of_the_poles",
    "by_the_sign_of_a_parameter",
    "convergent_toward",
    "definite",
    "end_verdict",
    "ends",
    "held_at",
    "in_increasing_order",
    "jumps_between",
    "odd_about_the_middle",
    "off_the_polar_plane",
    "past_a_singular_end",
    "real_where_real",
    "unresolved",
    "up_to_the_steps",
    "waves_as_sums",
    "with_moving_poles",
    "with_steps_settled",
    "within_each_case",
]


# SymPy issue, still in 1.15.0rc3: `expand` distributes an integral between finite limits
# over the terms of its integrand, so `Integral(1/sin(x) - 1/x, (x, 0, 1)).expand()` is
# two integrals that both diverge at 0. `factor`, `cancel` and `combsimp` expand what
# they are given, and so does `Integral.doit` where it found no antiderivative.
def _expanded_whole(self: sp.Integral, **hints: Any) -> sp.Basic:
    """Sympy's expansion of an integral, with an integral between limits kept whole: one
    integral of the expanded integrand, not one integral per term.

    The integral of a sum is the sum of the integrals only where each of them exists.
    `INT((#e^(-t) - 1)*t^(z - 1), t, 0, w)` converges for `z > -1`, its integrand being
    near `-t^z` at 0, while the integrals of `#e^(-t)*t^(z - 1)` and of `t^(z - 1)`
    both diverge there unless `z > 0`. Sympy keeps an integral whole only where a limit
    is infinite. Whether every term's integral exists is for integration to find out
    (see `indefinite._by_linearity`), so here none is assumed to.

    An antiderivative is distributed as sympy does it, since the antiderivative of a
    sum is the sum of the antiderivatives wherever the integrand is defined.
    """
    if all(len(limit) == 1 for limit in self.limits):
        return _sympy_expand_basic(self, **hints)
    integrand = self.function.expand(**hints)
    if isinstance(integrand, sp.MatrixBase):
        return integrand.applyfunc(lambda entry: self.func(entry, *self.limits))
    return self if integrand == self.function else self.func(integrand, *self.limits)


# Sympy expands an integral wherever one is among the operands of what it multiplies
# out, cancels or factors, so only the integral's own expansion sees every such place.
_sympy_expand_basic = sp.Integral._eval_expand_basic
sp.Integral._eval_expand_basic = _expanded_whole


# SymPy issue, still in 1.15.0rc3: `Integral(floor(t)*exp(-t), (t, 0, 3)).evalf()` raises
# AttributeError: quadrature gives the variable as an mpmath number, and rounding asks it
# whether it is a whole number as it would a sympy one. Sympy approximates an integral
# that stands also to order the terms of a sum.
def _integer_part(
    expression: sp.Basic, rounding: int, options: dict[str, Any], return_ints=False
) -> Any:
    """Sympy's floor or ceiling of a number, with the values of the variables given as
    sympy's own numbers."""
    values = options.get("subs")
    if values and any(isinstance(value, mpmath.mpf) for value in values.values()):
        options = {
            **options,
            "subs": {
                symbol: sp.Float(value, precision=max(53, value.man.bit_length()))
                if isinstance(value, mpmath.mpf)
                else value
                for symbol, value in values.items()
            },
            "_cache": {},
        }
    return _sympy_integer_part(expression, rounding, options, return_ints)


_sympy_integer_part = sympy_evalf.get_integer_part
sympy_evalf.get_integer_part = _integer_part


type ParameterRanges = tuple[tuple[sp.Symbol, sp.Set], ...]


# SymPy issue, still in 1.15.0rc3: `integrate(log(x)/(x + 1), (x, 0, 1))` is
# `-pi**2/12 + 2*I*pi*log(2)`: the antiderivative crosses a branch cut. Reported as
# https://github.com/sympy/sympy/issues/13850.
# Also in 1.15.0rc3, integrate((1 - exp(a*x))/x, (x, 0, 1)) for real a
# gives log(a) - Ei(a) + EulerGamma, complex for a < 0 and undefined at 0.
def real_where_real(
    head: sp.Basic, value: sp.Basic, ranges: ParameterRanges = ()
) -> sp.Basic:
    """A definite integral's value, rejected if the integral is real but the value is not
    proved real.

    Sympy answers `INT(LN(x)/(x + 1), x, 0, 1)` with an imaginary part, from evaluating
    an antiderivative across a branch cut. If `Stretch` proves the integrand real on
    the interval, a value with `#i` is kept only if its imaginary part is proved zero,
    and is otherwise replaced by `by_the_antiderivative` or left unevaluated. A value
    with an infinite or unevaluated imaginary part is rejected too, since evaluating it
    can take minutes.

    A logarithm can introduce an imaginary part without an explicit `#i`.
    Check the arguments of parameter-dependent logarithms in each case.
    Their imaginary parts may cancel, as in LN(a + 1) - LN(a) for a < -1.
    If their sign depends on one threshold, recompute on both sides and
    at the threshold, where a removable singularity can hide a finite
    integral. Otherwise leave an unproved answer unevaluated.

    Real limits whose order isn't known, as in `INT((1 - #e^(-u))/u, u, 0, z)`, may lie
    anywhere on the real line, so there the integrand must be real on all of it.
    """
    if not definite(head) or value == head or not value.has(sp.I, sp.log):
        return value
    variable, low, high = head.limits[0]
    if not (low.is_extended_real and high.is_extended_real):
        return value
    # A logarithm of an endpoint alone can be the antiderivative itself,
    # as in INT(1/x, x, 1, x).
    parameters = head.function.free_symbols - {variable}
    unsigned = _unsigned_logs(value, parameters)
    if not unsigned and not value.has(sp.I):
        return value
    orientation = _orientation(low, high)
    if orientation is None:
        bounds = (sp.S.NegativeInfinity, sp.S.Infinity)
    else:
        bounds = (low, high) if orientation > 0 else (high, low)
    if not Stretch(variable, *bounds).real(head.function):
        return value
    if isinstance(value, sp.Piecewise) and _real_in_each_case(value, parameters, ranges):
        return value
    if unsigned:
        # In INT(ATAN(x/y), x, 0, 1), the integrand already excludes
        # y = 0, so LN(1 + 1/y^2) needs no separate case there.
        if not value.has(sp.I) and all(
            positive_where_defined(arg, head.function) for arg in unsigned
        ):
            return value
        if not value.has(sp.Piecewise, sp.Integral, sp.oo, -sp.oo, sp.zoo, sp.nan):
            if _real_within(value, sp.S.Reals):
                return value
            if ranges and _real_over_ranges(value, unsigned, ranges):
                return value
            # Substitution can still settle a sign that interval arithmetic
            # loses by treating occurrences of one parameter independently.
            for symbol, where in ranges:
                if symbol in parameters and _real_within(value, where, symbol):
                    return value
        # Splitting on several parameters would triple the work for each.
        thresholds = {_log_threshold(argument) for argument in unsigned}
        if len(thresholds) != 1 or None in thresholds:
            return head
        parameter, threshold = thresholds.pop()
        found = _on_each_side(head, parameter, threshold, partial=True)
        return head if found is None else found
    if value.has(sp.Integral, sp.oo, -sp.oo, sp.zoo, sp.nan):
        return head
    if _real_within(value, sp.S.Reals):
        return value
    return by_the_antiderivative(head) or head


def _unsigned_logs(value: sp.Basic, parameters: set) -> set[sp.Basic]:
    """Arguments of logarithms that need a sign proof, outside standing integrals."""
    arguments = set()
    if not parameters or not value.has(sp.log):
        return arguments
    parts = sp.preorder_traversal(value)
    for part in parts:
        if isinstance(part, sp.Integral):
            parts.skip()
        elif isinstance(part, sp.log):
            argument = part.args[0]
            if argument.free_symbols & parameters and not argument.is_positive:
                arguments.add(argument)
    return arguments


def _real_over_ranges(
    value: sp.Basic, arguments: set[sp.Basic], ranges: ParameterRanges
) -> bool:
    """Prove the logarithms real or their imaginary parts cancelling over
    all declared intervals together. For a, b > 1, the range of a*b - 1
    starts at an open zero, which neither declaration implies alone.

    Only the sign of each argument is needed. Leave the real part of its
    logarithm arbitrary and account for the imaginary part on the cut.
    """
    box = {
        symbol: Range(span.start, span.end, span.left_open, span.right_open)
        for symbol, span in ranges
        if isinstance(span, sp.Interval)
    }
    logs = {}
    for argument in sorted(arguments, key=sp.default_sort_key):
        try:
            reach = range_of(argument, box)
        except Exception:
            return False
        if reach is None:
            return False
        real = sp.Dummy("r", real=True)
        if positivity.sign(reach.low) == 1 or (reach.low == 0 and reach.low_open):
            logs[sp.log(argument)] = real
        elif positivity.sign(reach.high) == -1 or (reach.high == 0 and reach.high_open):
            logs[sp.log(argument)] = real + sp.I * sp.pi
        else:
            return False
    written = attempt(value, lambda v: v.xreplace(logs))
    return written is not None and written.is_real is True


def _log_threshold(argument: sp.Basic) -> tuple[sp.Symbol, sp.Basic] | None:
    """The parameter and its distance from the zero of a linear argument or a
    power of one. Only split a parameter whose sign isn't already fixed."""
    _, base = argument.as_coeff_Mul()
    if base.is_Pow and base.exp.is_Integer:
        base = base.base
    offset, term = base.as_coeff_Add()
    scale, parameter = term.as_coeff_Mul()
    if not parameter.is_Symbol or not _of_unknown_sign(parameter):
        return None
    return parameter, parameter + offset / scale


def _real_in_each_case(
    value: sp.Piecewise, parameters: set, ranges: ParameterRanges
) -> bool:
    """Whether each case of a conditional value is real where it applies, as decided
    by `_real_within`, its divergences aside.

    `with_moving_poles` gives `INT(1/(1 - a*z), a, 0, 1)` as infinite at `z = 1`,
    undefined for `z > 1`, and `-LN(z - 1)/z + pi*#i/z` otherwise, which for `z < 1` is
    the real `-LN(1 - z)/z`. A case applies where its condition holds and no earlier
    one does; conditions are on one variable.
    """
    # A condition on a product such as a*b needs only the sign of that
    # product. Prove the cases for every real value of it.
    first = value.args[0][1]
    if isinstance(first, Relational) and first.rhs == 0:
        argument = first.lhs
        if argument.free_symbols and not argument.is_Symbol and argument.is_real:
            held = sp.Dummy("r", real=True)
            change = {argument: held, -argument: -held}
            value = attempt(value, lambda v: v.xreplace(change))
            if not isinstance(value, sp.Piecewise):
                return False
            parameters = parameters | {held}
    symbols = set().union(*(condition.free_symbols for _, condition in value.args))
    if len(symbols) != 1:
        return False
    (symbol,) = symbols
    domain = dict(ranges).get(symbol, sp.S.Reals)
    taken = sp.S.EmptySet
    for case, condition in value.args:
        where = attempt(condition, lambda c: c.as_set() & domain)
        applies = None if where is None else attempt(where, lambda w: w - taken)
        if applies is None:
            return False
        taken = sp.Union(taken, where)
        if case in (sp.oo, -sp.oo, sp.nan):
            continue
        unsigned = _unsigned_logs(case, parameters)
        if not case.has(sp.I) and not unsigned:
            continue
        if applies is sp.S.EmptySet:
            continue
        if case.has(sp.Integral, sp.oo, -sp.oo, sp.zoo, sp.nan):
            return False
        pieces = applies.args if isinstance(applies, sp.Union) else (applies,)
        for piece in pieces:
            if _real_within(case, piece, symbol):
                continue
            # Use this case's interval together with the other declarations.
            if not unsigned or not _real_over_ranges(
                case, unsigned, (*ranges, (symbol, piece))
            ):
                return False
    return True


def _real_within(value: sp.Basic, where: sp.Set, *parameter: sp.Basic) -> bool:
    """Whether the value's imaginary part is proved zero for the parameter in `where`,
    an interval or the reals.

    Over an interval with an infinite end, the parameter is written as that end's
    finite neighbor plus or minus a positive variable, so that `LN(z - 1)` for `z < 1`
    is `LN(-p)`, whose imaginary part is `pi`.
    """
    if parameter and where != sp.S.Reals:
        if not isinstance(where, sp.Interval):
            return False
        (symbol,) = parameter
        # The substitution covers the open interval. Don't overlook a
        # zero or pole of a logarithm's argument at an included endpoint.
        for endpoint in where.boundary:
            if where.contains(endpoint) is sp.true:
                for argument in _unsigned_logs(value, {symbol}):
                    at = attempt(argument, lambda v: v.subs(symbol, endpoint))
                    if at is None or not at.is_finite or at.is_zero is not False:
                        return False
        p = sp.Dummy("p", positive=True)
        if where.start.is_finite and where.end is sp.oo:
            value = value.xreplace({symbol: where.start + p})
        elif where.end.is_finite and where.start is -sp.oo:
            value = value.xreplace({symbol: where.end - p})
        elif where.start.is_finite and where.end.is_finite:
            value = value.xreplace(
                {symbol: (where.start + where.end * p) / (1 + p)}
            )
        else:
            return False
    arguments = [log.args[0] for log in value.atoms(sp.log)]
    if arguments and not value.has(sp.I) and all(arg.is_positive for arg in arguments):
        return True
    if any(arg.is_zero is not False for arg in arguments):
        return False
    imaginary = attempt(value, lambda v: sp.im(sp.expand_complex(v)))
    return imaginary is not None and proved_zero(imaginary)


def odd_about_the_middle(head: sp.Basic) -> bool:
    """Whether a convergent integral over a finite interval is zero because its
    parameter-free integrand changes sign when reflected about the middle.

    This handles `INT(LN(TAN(x)), x, 0, pi/2)`, which has no antiderivative sympy
    finds. The integrand plus its reflection is proved zero: its derivative is zero, it
    is continuous, and it is zero at the middle.
    """
    variable, low, high = head.limits[0]
    integrand = head.function
    if integrand.free_symbols != {variable} or not (low.is_finite and high.is_finite):
        return False
    orientation = _orientation(low, high)
    if orientation is None:
        return False
    balance = integrand + integrand.subs(variable, low + high - variable)
    at_middle = attempt(integrand.subs(variable, (low + high) / 2), sp.simplify)
    if at_middle != 0:
        return False
    slope = attempt(balance, lambda b: sp.simplify(sp.diff(b, variable)))
    if slope != 0:
        return False
    bounds = (low, high) if orientation > 0 else (high, low)
    return unbroken(balance, variable, *bounds)


def by_reflection(head: sp.Basic, convergent: bool) -> sp.Basic | None:
    """A definite integral over a finite interval from `a` to `b`, by the integrand `F`
    averaged with its reflection about the middle, `G = (F(x) + F(a + b - x))/2`, or
    None.

    The two integrals are equal wherever the first exists, so `G` is integrated if it is
    zero or free of `x`, or else if it is smaller than `F` and integrates in closed
    form: `INT(SIN(x)^n/(SIN(x)^n + COS(x)^n), x, 0, pi/2)` is `pi/4`, and the odd
    `x^3*COS(x)*SQRT(1 - x^2)` integrates to 0 from `-c` to `c`, whatever `c`.

    `G` is simplified with the variable inside the interval (see `_on_the_interval`).
    That `F` is integrable must be proved: it is if `convergent` (a verdict of
    `at_the_singularities`), if it is continuous on a neighborhood of the closed
    interval, or, for a constant `G`, if `F` and its reflection have one sign on the
    interval, which bounds `F` by `2*G`.
    """
    if not definite(head) or _reflecting.get():
        return None
    variable, low, high = head.limits[0]
    integrand = head.function
    if not (low.is_finite and high.is_finite) or integrand.has(sp.Piecewise):
        return None
    if not integrand.has(variable) or _orientation(low, high) is None and (
        low.free_symbols | high.free_symbols
    ) & integrand.free_symbols:
        return None
    reflected = attempt(integrand, lambda f: f.subs(variable, low + high - variable))
    if reflected is None or reflected == integrand:
        return None
    orientation = _orientation(low, high)
    if orientation is None:
        bounds = (sp.S.NegativeInfinity, sp.S.Infinity)
    else:
        bounds = (low, high) if orientation > 0 else (high, low)
    stretch = Stretch(variable, *bounds)
    average = _on_the_interval(stretch, (integrand + reflected) / 2)
    if average is None:
        return None
    constant = not average.has(variable)
    if not constant and sp.count_ops(average) >= sp.count_ops(integrand):
        return None
    continuous = _continuous_around(integrand, variable, low, high, orientation)
    if not (convergent or continuous):
        if not constant or average.is_finite is not True:
            return None
        signs = {_sign_on(stretch, integrand), _sign_on(stretch, reflected)}
        if len(signs) != 1 or None in signs:
            return None
    if constant:
        return average * (high - low)
    token = _reflecting.set(True)
    try:
        value = indefinite.integral(sp.Integral(average, (variable, low, high)))
    finally:
        _reflecting.reset(token)
    return None if value.has(sp.Integral) or value.is_finite is False else value


#: Set while the average of an integrand and its reflection is integrated, which is its
#: own reflection.
_reflecting: ContextVar[bool] = ContextVar("reflecting", default=False)


def _on_the_interval(stretch: Stretch, expression: sp.Basic) -> sp.Basic | None:
    """`expression` over one denominator and cancelled, with the variable inside the
    interval of `stretch`, or None.

    If that leaves the variable in, each function of the variable that `stretch` proves
    positive or negative there is written as a positive or negative unknown first, and
    cotangents, secants and cosecants as reciprocals, so that
    `1/(1 + TAN(x)^r) + 1/(1 + COT(x)^r)` is 1 on `(0, pi/2)`.
    """
    variable = stretch.variable
    # The reflected terms may supply the two logs of a product, as in
    # LN(x)/LN(x*(1 - x)) on (0, 1). Split it only on a proof of both signs.
    split = {}
    for logarithm in expression.atoms(sp.log):
        argument = logarithm.args[0]
        if (
            len(logarithm.args) == 1
            and argument.is_Mul
            and argument.has(variable)
            and all(stretch.positive(factor) for factor in argument.args)
        ):
            split[logarithm] = sp.Add(*(sp.log(factor) for factor in argument.args))
    expression = expression.xreplace(split)
    plain = _cancelled(expression)
    if plain is None or not plain.has(variable):
        return plain
    written = attempt(
        expression,
        lambda e: e.replace(
            lambda f: isinstance(f, (sp.cot, sp.sec, sp.csc)) and f.has(variable),
            lambda f: 1 / {sp.cot: sp.tan, sp.sec: sp.cos, sp.csc: sp.sin}[f.func](
                f.args[0]
            ),
        ),
    )
    if written is None:
        return None
    kernels = {
        kernel
        for kernel in written.atoms(sp.Function)
        if kernel.has(variable) and not isinstance(kernel, sp.Piecewise)
    }
    stand_ins: dict[sp.Basic, sp.Basic] = {}
    back: dict[sp.Basic, sp.Basic] = {}
    for kernel in sorted(kernels, key=sp.default_sort_key):
        sign = _sign_on(stretch, kernel)
        if sign is None:
            return plain
        stand_in = sp.Dummy("k", positive=True)
        stand_ins[kernel] = sign * stand_in
        back[stand_in] = sign * kernel
    if not stand_ins:
        return plain
    replaced = attempt(written, lambda e: e.xreplace(stand_ins))
    simplified = _cancelled(replaced)
    if simplified is None:
        return plain
    restored = attempt(simplified, lambda e: e.xreplace(back))
    return plain if restored is None else restored


def _cancelled(expression: sp.Basic) -> sp.Basic | None:
    """`expression` over one denominator and cancelled, or None if that fails or would
    multiply out too many terms.

    Cancelling multiplies out the numerator and the denominator, which for a power of a
    long sum is past reach: the reflection of `(3*x^2 + 10*x^27)^12` about `1/2` raises
    a sum of 28 terms to the 12th power, billions of terms.
    """
    combined = attempt(expression, sp.together)
    if combined is None or not all(
        expands_within_reach(part) for part in sp.fraction(combined)
    ):
        return None
    return attempt(combined, sp.cancel)


def _sign_on(stretch: Stretch, expression: sp.Basic) -> int | None:
    """1 if `expression` is proved positive throughout the interval of `stretch`, -1 if
    negative, None if neither is proved; by the signs of its parts where it is a sum,
    product or power."""
    if not expression.has(stretch.variable):
        if expression.is_positive:
            return 1
        return -1 if expression.is_negative else None
    if isinstance(expression, sp.Add):
        signs = {_sign_on(stretch, term) for term in expression.args}
        return signs.pop() if len(signs) == 1 and None not in signs else None
    if isinstance(expression, sp.Mul):
        total = 1
        for factor in expression.args:
            sign = _sign_on(stretch, factor)
            if sign is None:
                return None
            total *= sign
        return total
    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        sign = _sign_on(stretch, base)
        if sign == 1 and exponent.is_extended_real:
            return 1
        if sign == -1 and exponent.is_integer:
            if exponent.is_even:
                return 1
            if exponent.is_odd:
                return -1
        return None
    if expression == stretch.variable or isinstance(expression, sp.Function):
        if stretch.positive(expression):
            return 1
        if stretch.positive(-expression):
            return -1
    return None


def _continuous_around(
    integrand: sp.Basic,
    variable: sp.Basic,
    low: sp.Basic,
    high: sp.Basic,
    orientation: int | None,
) -> bool:
    """Whether the integrand is proved continuous on an open interval containing both
    ends, the whole line if their order isn't known."""
    if orientation is None:
        return unbroken(integrand, variable, sp.S.NegativeInfinity, sp.S.Infinity)
    left, right = (low, high) if orientation > 0 else (high, low)
    return unbroken(integrand, variable, left - 1, right + 1)


def by_the_antiderivative(head: sp.Basic) -> sp.Basic | None:
    """A definite integral sympy left unevaluated, as the endpoint difference of
    Simplify's antiderivative if `unbroken` proves that correct, or None.

    Sympy has no antiderivative for `INT(SIN(x)/SQRT(1 + q^2*COS(x)^2), x, 0, pi)`, but
    `u = COS(x)` makes it elementary. Integrands `within_reach` rules out are skipped.

    The proof says nothing where the parameters make the antiderivative undefined, so a
    value that is defined there is rejected: for `SIN(m*x)*SIN(2*x)` from `0` to `pi`,
    the generic answer `0` is wrong at `m = 2`.
    """
    if head.function.has(sp.Piecewise) or indefinite.within_reach(head):
        return None
    variable, low, high = head.limits[0]
    if _orientation(low, high) is None:
        return None
    antiderivative = indefinite.integral(sp.Integral(head.function, variable))
    return between_the_ends(head, antiderivative)


def between_the_ends(
    head: sp.Basic, antiderivative: sp.Basic, anywhere: bool = False
) -> sp.Basic | None:
    """A definite integral as the endpoint difference of an antiderivative of its
    integrand if `unbroken` proves that correct, or None; see `by_the_antiderivative`.

    Limits whose order isn't known, as in `INT(COS(x)*(SIN(x) + 2)^12, x, 0, a)`, are
    taken only for an antiderivative continuous on the whole real line and without a
    parameter in a divisor, and the ends are then substituted. With `anywhere`, finite
    ends in known order are substituted too where the antiderivative is such, and
    otherwise their limits are taken as usual.
    """
    if antiderivative.has(sp.Integral, sp.Piecewise):
        return None
    variable, low, high = head.limits[0]
    orientation = _orientation(low, high)
    whole_line = orientation is None or (
        anywhere and low.is_finite is True and high.is_finite is True
    )
    if whole_line:
        if parametric_divisors(antiderivative, variable) or not unbroken(
            antiderivative, variable, -sp.oo, sp.oo
        ):
            if orientation is not None:
                return between_the_ends(head, antiderivative)
            return None
        at_ends = [
            attempt(antiderivative, lambda a: a.subs(variable, end))
            for end in (high, low)
        ]
        if None in at_ends:
            return None
        value = at_ends[0] - at_ends[1]
        return None if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo) else value
    bounds = (low, high) if orientation > 0 else (high, low)
    if unbroken(antiderivative, variable, *bounds):
        pieces = [(low, high)]
    else:
        points = _between_the_jumps(antiderivative, variable, *bounds)
        if points is None:
            return None
        if orientation < 0:
            points.reverse()
        pieces = list(zip(points, points[1:]))
    value = sp.S.Zero
    for start, stop in pieces:
        at_ends = ends(antiderivative, variable, start, stop)
        if at_ends is None:
            return None
        value += at_ends[0] - at_ends[1]
    if value.has(sp.Limit, sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    if _defined_past(value, antiderivative, variable):
        return None
    return value


def _between_the_jumps(
    antiderivative: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> list[sp.Basic] | None:
    """The ends and the points between them where a step in the antiderivative jumps, in
    increasing order, if `unbroken` proves it continuous between each two, or None.

    Away from its steps' jumps an antiderivative is one on each stretch between them, so
    the integral is the sum of its endpoint differences there, each end approached from
    inside: `INT(ASIN(2*x/(x^2 + 1)), x)` has `SIGN(x - 1)*SIGN(x + 1)*LN(x^2 + 1)`, so
    from 0 to `SQRT(3)` it is taken up to 1 and from 1. The limits must be numbers, so
    that the jumps are.
    """
    if low.free_symbols or high.free_symbols or not (low.is_finite and high.is_finite):
        return None
    steps = [step for step in antiderivative.atoms(*_STEPS) if step.has(variable)]
    if not steps:
        return None
    jumps: set = set()
    for step in steps:
        try:
            found = jumps_between(step, variable, low, high)
        except (TypeError, ValueError, NotImplementedError):
            return None
        if found is None:
            return None
        jumps |= found
        if len(jumps) >= _STEP_PIECES:
            return None
    if not jumps:
        return None
    points = in_increasing_order(jumps | {low, high})
    if points is None:
        return None
    if not all(
        unbroken(antiderivative, variable, left, right)
        for left, right in zip(points, points[1:])
    ):
        return None
    return points


def _defined_past(value: sp.Basic, antiderivative: sp.Basic, variable: sp.Basic) -> bool:
    """Whether the value is (or may be) defined at a parameter value where the
    antiderivative divides by zero; see `by_the_antiderivative`.
    """
    for divisor in parametric_divisors(antiderivative, variable):
        for parameter in sorted(divisor.free_symbols, key=sp.default_sort_key):
            try:
                roots = sp.solve(divisor, parameter)
            except Exception:
                return True
            for root in roots:
                there = attempt(value, lambda v: v.subs(parameter, root))
                if there is None or not there.has(sp.nan, sp.zoo):
                    return True
    return False


def definite(head: sp.Basic) -> bool:
    """Whether this is an integral over one variable between two limits."""
    return len(head.limits) == 1 and len(head.limits[0]) == 3


# SymPy issue, still in 1.15.0rc3: `integrate(exp(-t)*(sign(sin(t)) + 1)/2, (t, 0, oo))`
# is `-exp(-pi) + exp(-2*pi)/2 + 1`, with the jumps of the first period alone, and
# `integrate(exp(-t)*atan(tan(t)), (t, 0, oo))` is 1, with none (`1 - pi` in 1.14). The
# same cause as https://github.com/sympy/sympy/issues/15402.
def breaks_endlessly(head: sp.Basic) -> bool:
    """Whether the integrand has a break that may come again and again between limits of
    the integral, as `breaks_in_waves` tells it: the sign of a wave, or a floor, or, over
    an infinite range, a root or a logarithm of a wave.

    Sympy's antiderivative is then right only near the origin, so its methods aren't
    asked for the definite integral, whether its range holds finitely many of the breaks
    or not: where `between_the_steps` finds them all, it has answered already.
    """
    for variable, *bounds in head.limits:
        if len(bounds) != 2:
            continue
        low, high = bounds
        orientation = _orientation(low, high)
        infinite = low.is_infinite or high.is_infinite
        if orientation is None:
            low, high = sp.S.NegativeInfinity, sp.S.Infinity
        elif orientation < 0:
            low, high = high, low
        if breaks_in_waves(head.function, variable, low, high, roots=bool(infinite)):
            return True
    return False


def with_steps_settled(head: sp.Basic) -> sp.Basic | None:
    """A definite integral with each arctangent that gives an angle back written as the
    floor it is, and each step proved not to jump on the interval as what it is there, or
    None if there is none.

    `ATAN(TAN(u))` is `u - pi*FLOOR(u/pi + 1/2)`, and `ATAN(SIN(u), COS(u))` the same with
    `2*pi`, but for its value at its jumps, so they are written so only for an angle `u`
    that varies whatever the parameters are. `FLOOR(1/t)` is 0 from 1 to infinity, and
    `ABS(SIN(t))` is `SIN(t)` from 0 to `pi`.
    """
    variable, low, high = head.limits[0]
    orientation = _orientation(low, high)

    def turned(arc: sp.Basic) -> sp.Basic:
        wave = arc.args[0]
        angle, turn = wave.args[0] if wave.args else wave, sp.pi
        if isinstance(arc, sp.atan2):
            turn = 2 * sp.pi
            if arc.args == (sp.cos(angle), sp.sin(angle)):
                angle = sp.pi / 2 - angle
            elif arc.args != (sp.sin(angle), sp.cos(angle)):
                return arc
        elif not isinstance(wave, sp.tan):
            # SIN(u)/(1 + COS(u)) has exactly the poles of TAN(u/2).
            numerator, denominator = sp.fraction(wave)
            if not isinstance(numerator, sp.sin):
                return arc
            u = numerator.args[0]
            if denominator != 1 + sp.cos(u):
                return arc
            angle = u / 2
        if not (angle.is_real and angle.is_polynomial(variable)):
            return arc
        if not angle.has(variable) or sp.LC(angle, variable).is_zero is not False:
            return arc
        return angle - turn * sp.floor(angle / turn + sp.S.Half)

    function = head.function.replace(
        lambda e: isinstance(e, (sp.atan, sp.atan2)), turned
    )
    if orientation is not None:
        stretch = Stretch(variable, *((low, high) if orientation > 0 else (high, low)))
        settled = {}
        for step in function.atoms(sp.floor, sp.sign, sp.Abs, sp.Heaviside):
            if not step.has(variable):
                continue
            there = held_at(step, variable, stretch.middle)
            if there is None:
                continue
            argument = step.args[0]
            if isinstance(step, sp.floor):
                above = argument - there
                steady = stretch.nonnegative(above) and stretch.positive(1 - above)
            else:
                steady = stretch.continuous(argument) and stretch.nonzero(argument)
            if steady:
                settled[step] = there
        function = function.xreplace(settled)
    return None if function == head.function else head.func(function, *head.limits)


# SymPy limitation, still in 1.15.0rc3: `limit(atan((cos(a) + x)/Abs(sin(a))), x, oo)` is
# left unevaluated.
def ends(
    antiderivative: sp.Basic,
    variable: sp.Basic,
    low: sp.Basic,
    high: sp.Basic,
    near: Callable[[sp.Basic], sp.Basic] | None = None,
) -> list[sp.Basic] | None:
    """The antiderivative's limits at the upper and then the lower end, approached from
    inside, or None if either can't be computed.

    Inside is the side of the other end. Where the antiderivative is undefined beyond an
    end, the limit from outside can be finite and wrong: the antiderivative of
    `x*SQRT(1 + x)/SQRT(1 - x)` tends to `-pi/2` at `-1` from above, but to `pi/2` from
    below, where its square root is imaginary. Ends whose order isn't known are taken as
    increasing.

    Sympy leaves the limit of `ATAN((COS(a) + x)/ABS(SIN(a)))` at infinity unevaluated,
    not knowing `ABS(SIN(a))` is nonzero, so `_positively` retries with it assumed
    positive. If given, `near(end)` supplies the form to take the limit of at each end.
    """
    sides = ("+", "-") if _orientation(low, high) == -1 else ("-", "+")
    ends = []
    for point, side in zip((high, low), sides):
        written = antiderivative if near is None else near(point)
        end = attempt(written, lambda a: _limit(a, variable, point, side))
        if end is not None and end.has(sp.Limit):
            end = _positively(written, variable, point, side) or end
        if end is None:
            return None
        ends.append(end)
    return ends


# SymPy issue, still in 1.15.0rc3: `limit(Ei(-x) - log(-x), x, 0, "-")` is `EulerGamma +
# 2*I*pi`, though `limit(Ei(-x) - log(x), x, 0, "+")`, the same limit with `x` negated,
# is the correct `EulerGamma`.
@cacheit
def _limit(
    expression: sp.Basic, variable: sp.Basic, point: sp.Basic, side: str
) -> sp.Basic:
    """The limit of `expression` as `variable` approaches `point` from `side`.

    At a finite point a limit from below is taken as one from above, of the expression
    with `variable` reflected about the point: sympy gets some limits from below wrong
    (see above).
    """
    if side == "+" or point.is_infinite or point.has(sp.oo, -sp.oo, sp.zoo):
        return sp.limit(expression, variable, point, side)
    distance = sp.Dummy("d", positive=True)
    return sp.limit(expression.subs(variable, point - distance), distance, 0, "+")


def _positively(
    antiderivative: sp.Basic, variable: sp.Basic, point: sp.Basic, side: str
) -> sp.Basic | None:
    """The limit of an antiderivative with absolute values and square roots of parameters
    assumed positive, or None; see `ends`.

    Valid only if the antiderivative and the limit are both undefined when each of them
    is zero. Square roots qualify only if their radicand is never negative.
    """
    kernels = {
        sp.sqrt(call.base) if isinstance(call, sp.Pow) else call
        for call in antiderivative.atoms(sp.Abs, sp.Pow)
        if not call.has(variable) and call.free_symbols
        if isinstance(call, sp.Abs) or call.exp.is_Rational and call.exp.q == 2
    }
    stand_ins = {
        kernel: sp.Dummy(positive=True)
        for kernel in sp.ordered(kernels)
        if _never_negative(kernel)
    }
    if not stand_ins:
        return None
    written = attempt(antiderivative, lambda a: a.subs(stand_ins))
    if written is None or not written.has(variable):
        return None
    end = attempt(written, lambda a: _limit(a, variable, point, side))
    if end is None or end.has(sp.Limit):
        return None
    for stand_in in stand_ins.values():
        if not written.has(stand_in):
            continue
        for expression in (written, end):
            vanished = attempt(expression, lambda e: e.subs(stand_in, 0))
            if vanished is None or not vanished.has(sp.zoo, sp.nan):
                return None
    return end.xreplace({stand_in: call for call, stand_in in stand_ins.items()})


# SymPy issue, still in 1.15.0rc3: `integrate(1/x**2, (x, 0, alpha))` is `oo - 1/alpha`,
# which is `oo` also for `alpha < 0`, where the integral is `-oo`.
def past_a_singular_end(head: sp.Basic, value: sp.Basic) -> sp.Basic | None:
    """A definite integral from a singular endpoint to a symbolic one, valued by how it
    diverges there, or None.

    `INT(1/x^2, x, 0, alpha)` comes back as `inf - 1/alpha`, correct only for positive
    `alpha`. If the endpoint is the integrand's only real singularity and the integrand
    is real on both sides, the integral diverges to the infinity `end_verdict` finds,
    whatever the other end: `INT(COS(a*x)/x, x, 0, alpha)` is `inf`. If the two sides
    disagree, the integral is left unevaluated.
    """
    if not definite(head) or value in (sp.oo, -sp.oo):
        return None
    if not value.has(sp.oo, -sp.oo) or value.has(sp.Integral):
        return None
    variable, low, high = head.limits[0]
    numbers = [end for end in (low, high) if not end.free_symbols]
    if len(numbers) != 1 or not (numbers[0].is_extended_real and numbers[0].is_finite):
        return None
    (point,) = numbers
    integrand = head.function
    poles = attempt(integrand, lambda f: sp.singularities(f, variable, sp.Reals))
    if poles != sp.FiniteSet(point):
        return None
    distance = sp.Dummy("d", positive=True)
    for side in (1, -1):
        near = attempt(integrand, lambda f: f.subs(variable, point + side * distance))
        if near is None or near.is_extended_real is not True:
            return None
    above = end_verdict(integrand, variable, point, 1)
    below = end_verdict(integrand, variable, point, -1)
    if above not in (sp.oo, -sp.oo) or below not in (sp.oo, -sp.oo):
        return None
    # Integrating up from the singular end on its upper side, or down to it from there.
    beyond, before = (above, -below) if point == low else (-above, below)
    return beyond if beyond == before else head


# SymPy limitation, still in 1.15.0rc3: Meijer G answers `integrate(exp(t*(1 - s)), (t, 0,
# oo))` under `Abs(arg(1 - s) + pi) < pi/2`, which is false for every real `s`, so at `s =
# 2` the integral stays unevaluated.
def off_the_polar_plane(head: sp.Basic, value: sp.Basic) -> sp.Basic:
    """A definite integral's case split with conditions on a polar argument rewritten as
    conditions on the real part.

    Sympy's Meijer G route states conditions on the argument of a number on the
    Riemann surface of the logarithm, where `-1` may have argument `-pi`, and its
    answer for `INT(#e^(t*(1 - s)), t, 0, inf)` holds where `ABS(PHASE(1 - s) + pi) <
    pi/2`. With `PHASE` taken on the principal branch that is never true for real `s`.
    On the surface, `ABS(arg(X) + k*pi) < pi/2` says that some argument of `X` is
    within `pi/2` of `-k*pi`, which is `(-1)^k*RE(X) > 0`. That reading holds where
    the integrand and the case are single-valued in the parameters, since then neither
    depends on which argument `X` is given. For `k = 0` both readings agree.
    """
    if not definite(head) or not value.has(sp.Piecewise):
        return value
    parameters = head.free_symbols
    single = _single_valued(head.function, parameters)

    def rewritten(condition: sp.Basic, anywhere: bool) -> sp.Basic:
        if not isinstance(condition, sp.StrictLessThan):
            return condition
        if not isinstance(condition.lhs, sp.Abs):
            return condition
        quarters = condition.rhs / (sp.pi / 2)
        if not (quarters.is_Rational and quarters.is_positive):
            return condition
        turn = _turn(sp.expand(condition.lhs.args[0] / quarters))
        if turn is None or turn[1] != 0 and not anywhere:
            return condition
        argument, turns = turn
        return sp.StrictGreaterThan((-1) ** turns * sp.re(argument), 0)

    def cases(piecewise: sp.Piecewise) -> sp.Piecewise:
        found = []
        for case, condition in piecewise.args:
            anywhere = single and _single_valued(case, parameters)
            condition = condition.replace(
                lambda e: isinstance(e, sp.StrictLessThan),
                lambda e: rewritten(e, anywhere),
            )
            found.append((case, condition))
        return sp.Piecewise(*found)

    found = attempt(
        value, lambda v: v.replace(lambda e: isinstance(e, sp.Piecewise), cases)
    )
    return value if found is None else found


def _turn(angle: sp.Basic) -> tuple[sp.Basic, int] | None:
    """`(X, k)` for an angle `arg(X) + k*pi` with integer `k`, or None."""
    turns, rest = angle.as_independent(sp.arg, as_Add=True)
    if not isinstance(rest, sp.arg):
        return None
    count = turns / sp.pi
    if not count.is_Integer:
        return None
    return rest.args[0], int(count)


#: The functions single-valued in their argument, for `_single_valued`.
_SINGLE_VALUED = (
    sp.exp, sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh, sp.tanh, sp.gamma, sp.factorial,
)


def _single_valued(expression: sp.Basic, parameters: set) -> bool:
    """Whether an expression is built from the parameters by arithmetic, integer powers
    and functions in `_SINGLE_VALUED`, so that it has one value for each value of
    them."""
    for node in sp.preorder_traversal(expression):
        if not node.has(*parameters) or node.is_Symbol:
            continue
        if node.is_Add or node.is_Mul or isinstance(node, _SINGLE_VALUED):
            continue
        if node.is_Pow and (
            node.exp.is_Integer or (not node.base.has(*parameters) and node.base.is_positive)
        ):
            continue
        return False
    return True


def beyond_convergence(head: sp.Basic, value: sp.Basic) -> sp.Basic | None:
    """A definite integral with its divergent case evaluated, if it diverges to a signed
    infinity.

    Sympy answers `INT(x^n, x, 1, inf)` with `-1/(n + 1)` for `n < -1` and the
    unevaluated integral otherwise, where Derive prints `inf`. The complement of the
    condition is expressed as substitutions (`n = -1 - s` with positive `s`, and `n =
    -1`), and if the integral is the same infinity under each, that is the value.
    Otherwise it is left alone: a convergence test proves nothing about divergence, and
    an oscillating integrand diverges to no signed infinity.

    Derive 6.10 leaves `INT(#e^(-s*t), t, 0, inf)` and `INT(SIN(t)*#e^(-s*t), t, 0,
    inf)` standing. Rederive gives `IF(s > 0, 1/s, inf)` and `IF(s > 0, 1/(s^2 + 1),
    INT(#e^(-s*t)*SIN(t), t, 0, inf))`, the value case by case, which is right for every
    value of `s`. This departure is the maintainer's decision, made after reviewing
    Derive's answer; don't change it to follow Derive without asking.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    folded = attempt(value, sp.piecewise_fold)
    if not isinstance(folded, sp.Piecewise) or len(folded.args) != 2:
        return None
    (converged, condition), (standing, otherwise) = folded.args
    if otherwise is not sp.true or standing != head:
        return None
    outcomes = set()
    for parameter, point in _complement(condition):
        found = attempt(head, lambda h: indefinite.integral(h.subs(parameter, point)))
        if found is None or not found.is_infinite or found.is_extended_real is not True:
            return None
        outcomes.add(found)
    if len(outcomes) != 1:
        return None
    return sp.Piecewise((converged, condition), (outcomes.pop(), sp.true))


#: The inequalities used in convergence conditions, and the only ones whose complement
#: can be expressed by giving the parameter a sign.
_INEQUALITIES = (sp.StrictLessThan, sp.StrictGreaterThan, sp.LessThan, sp.GreaterThan)


def _complement(condition: sp.Basic) -> list[tuple[sp.Basic, sp.Basic]]:
    """Where a one-parameter inequality fails, as values of its parameter.

    The complement of `g > 0` is `g = -s` for positive `s`, plus `g = 0` if the
    inequality is strict. Any other condition gives an empty list.
    """
    if not isinstance(condition, _INEQUALITIES) or len(condition.free_symbols) != 1:
        return []
    (parameter,) = condition.free_symbols
    if isinstance(condition, (sp.StrictGreaterThan, sp.GreaterThan)):
        excess = condition.lhs - condition.rhs
    else:
        excess = condition.rhs - condition.lhs
    if excess.is_polynomial(parameter) is not True:
        return []
    shortfall = sp.Dummy("s", positive=True)
    targets = [-shortfall]
    if isinstance(condition, (sp.StrictLessThan, sp.StrictGreaterThan)):
        targets.append(sp.S.Zero)
    points = []
    for target in targets:
        try:
            solutions = sp.solve(sp.Eq(excess, target), parameter)
        except Exception:
            return []
        if len(solutions) != 1:
            return []
        points.append((parameter, solutions[0]))
    return points


#: What `at_the_singularities` returns for an integral with no infinity found: every
#: end examined converges, or some end could not be decided.
CONVERGENT = sp.Symbol("convergent")
_UNSETTLED = sp.Symbol("unsettled")
UNDECIDED = sp.Symbol("undecided")
VERDICTS = (CONVERGENT, _UNSETTLED, UNDECIDED)

#: The maximum number of singularities in an interval to examine.
_POLES = 40


# SymPy issue, still in 1.15.0rc3: integrate goes straight through a singularity inside
# the interval: `integrate(exp(1/x), (x, -1, 1))` comes out finite, and
# `integrate(1/Abs(x), (x, -1, 1))` as `oo + I*pi`.
def at_the_singularities(head: sp.Basic) -> sp.Basic | None:
    """A definite integral decided by the integrand's behavior at its singularities.

    An integral across a singularity exists only if both improper halves do, but an
    antiderivative taken straight through gives a number anyway: sympy finds
    `INT(#e^(1/x), x, -1, 1)` finite, though it diverges at zero. So the interval is cut
    at every singularity sympy can locate, and `end_verdict` examines each side and any
    infinite end. One infinity with all other ends converging is the integral; two of
    opposite signs give `?`. If everything converges, the parts are integrated
    separately, since an antiderivative can jump at an interior singularity; with no
    interior cut the result is `CONVERGENT`, meaning sympy should be asked.

    `UNDECIDED` means an end diverges with unknown sign (`a/x^2` at zero), so sympy's
    answer is unusable. `_UNSETTLED` means an end couldn't be decided (`1/(x*LN(x))` at
    zero), and sympy's answer is used unless infinite.

    The ends and singularities may be symbolic where their order is known: between
    `a - 1` and `a + 1` the pole of `1/(x - a)^2` is at `a`, wherever that is. Returns
    None if no singularity is known to be in the interval, or the order of the ends and
    the singularities isn't known.
    """
    if not definite(head):
        return None
    variable, low, high = head.limits[0]
    integrand = head.function
    orientation = _orientation(low, high)
    if orientation is None:
        return None
    if orientation < 0:
        low, high = high, low
    poles = _poles_between(integrand, variable, low, high)
    if not poles:
        return None
    ends = in_increasing_order({low, high, *poles})
    if ends is None:
        return None
    verdicts = []
    for left, right in zip(ends, ends[1:]):
        for end, side in ((left, 1), (right, -1)):
            if end in poles or end.is_infinite:
                verdicts.append(end_verdict(integrand, variable, end, side))
    infinities = {verdict for verdict in verdicts if verdict.is_infinite}
    if len(infinities) > 1:
        return sp.nan
    for verdict in (UNDECIDED, _UNSETTLED):
        if verdict in verdicts:
            return verdict
    if infinities:
        return orientation * infinities.pop()
    if len(ends) == 2:
        return CONVERGENT
    total = sp.S.Zero
    for left, right in zip(ends, ends[1:]):
        part = indefinite.integral(sp.Integral(integrand, (variable, left, right)))
        if part.has(sp.Integral) or part.is_finite is not True:
            return CONVERGENT
        total += part
    return orientation * total


def _poles_between(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> list[sp.Basic] | None:
    """The integrand's singularities from `low` up to `high`, or None if they can't be
    found, there are too many, or one isn't known to be inside or outside.

    Where the singularities on the whole line are a finite set of real points, each is
    placed by the signs of its distances to the ends, which sympy decides more often
    than whether a point is in an interval with symbolic ends. Otherwise, as for the
    poles of `TAN(x)`, only the interval is searched.
    """
    every = _real_poles(integrand, variable)
    if every is not None:
        inside = []
        for pole in every:
            above, below = _sign(pole - low), _sign(high - pole)
            if above is None or below is None:
                return None
            if above >= 0 and below >= 0:
                inside.append(pole)
        return inside
    interval = attempt(low, lambda bound: sp.Interval(bound, high))
    if not isinstance(interval, sp.Interval):
        return None
    poles = attempt(integrand, lambda f: sp.singularities(f, variable, interval))
    if not isinstance(poles, sp.FiniteSet) or len(poles) > _POLES:
        return None
    if not all(pole.is_extended_real and pole.is_finite for pole in poles):
        return None
    return list(poles)


def _real_poles(integrand: sp.Basic, variable: sp.Basic) -> list[sp.Basic] | None:
    """The integrand's singularities on the real line, or None unless they are finitely
    many and each is known to be real and finite."""
    poles = attempt(integrand, lambda f: sp.singularities(f, variable, sp.S.Reals))
    if not isinstance(poles, sp.FiniteSet) or len(poles) > _POLES:
        return None
    if not all(pole.is_extended_real and pole.is_finite for pole in poles):
        return None
    return sorted(poles, key=sp.default_sort_key)


#: The most values of a parameter at which `by_the_place_of_the_poles` splits it.
_CUTS = 4


# SymPy issue, still in 1.15.0rc3: for a real `c`, `integrate(1/x**2, (x, -c, c))` is
# `-2/c`, though the pole at 0 is between the ends for every nonzero `c`.
def by_the_place_of_the_poles(head: sp.Basic, value: sp.Basic) -> sp.Basic | None:
    """A definite integral split on where the integrand's poles lie relative to its
    ends, or None if its answer `value` holds as it is.

    Sympy takes the antiderivative's difference at the ends without asking whether a
    pole lies between them, and `at_the_singularities` can only look where the order of
    the ends and the poles is known. Where it isn't, a parameter is cut at the values
    that put a pole on an end or on another pole, and the integral is computed at each
    cut and on each stretch between cuts that may have a pole between the ends, with
    the parameter written as an expression that keeps it there: `INT(1/x^2, x, -c, c)`
    is `inf` for `c > 0`, `-inf` for `c < 0`, and 0 at `c = 0`. On a stretch with no
    pole between the ends, `value` holds. One parameter is cut at a time, at values
    that may hold the others, so `INT(1/(x - a)^2, x, a - 1, b)` is split on `b` at
    `a`, and each case splits on the others in turn. If the cuts of no parameter can be
    ordered, or no case has an answer, the integral is left unevaluated, and so is a
    case without one.

    An end holding the integration variable itself, as in `INT(1/y^2, y, y0, y)`, is
    left alone: that is how Derive's utility files write the antiderivative that
    vanishes at `y0`, ODE1.MTH's `SEPARABLE` among them, and it is evaluated as that
    antiderivative there. Poles real only for some parameter values, as those of
    `1/(x^2 - a)`, and infinitely many poles, as those of `TAN(x)`, aren't followed. A
    rational integrand between numeric ends is left to `with_moving_poles`, which
    follows both.
    """
    if not definite(head) or not head.free_symbols or _moving(head) is not None:
        return None
    variable, low, high = head.limits[0]
    if low.has(variable) or high.has(variable):
        return None
    poles = _real_poles(head.function, variable)
    if not poles:
        return None
    relations = [pole - end for pole in poles for end in (low, high) if end.is_finite]
    relations += [
        pole - other for i, pole in enumerate(poles) for other in poles[i + 1 :]
    ]
    undecided = [relation for relation in relations if _sign(relation) is None]
    if not undecided:
        return None
    parameters = {
        symbol
        for relation in undecided
        for symbol in relation.free_symbols
        if not isinstance(symbol, sp.Dummy) and symbol.is_extended_real
    }
    for parameter in sorted(parameters, key=sp.default_sort_key):
        cuts = _cuts(undecided, parameter)
        if cuts is not None:
            return _on_each_stretch(head, value, parameter, cuts, poles)
    return head


def _sign(difference: sp.Basic) -> int | None:
    """1, -1 or 0 as the difference is known to be positive, negative or zero, else
    None. The factored form is asked too: `(a*s + a + 1)/(s + 1) - a` for a positive
    `s`."""
    form: sp.Basic | None = difference
    for _ in range(2):
        if form is None:
            return None
        if form.is_zero:
            return 0
        if form.is_extended_positive:
            return 1
        if form.is_extended_negative:
            return -1
        form = attempt(difference, sp.factor)
    return None


def _cuts(relations: list[sp.Basic], parameter: sp.Basic) -> list[sp.Basic] | None:
    """The values of the parameter where a relation with it becomes or stops being
    zero, inside its declared domain and in increasing order, or None if they can't be
    found or ordered, or there is nowhere to split."""
    cuts: set[sp.Basic] = set()
    for relation in relations:
        if not relation.has(parameter):
            continue
        found = attempt(relation, lambda r: sp.solveset(r, parameter, sp.S.Reals))
        # Where a pole stays on an end, as `ABS(a)` on `a` for `a >= 0`, the stretch
        # is cut at its ends.
        if found is not None and not isinstance(found, sp.FiniteSet):
            found = attempt(found, lambda f: f.boundary)
        if not isinstance(found, sp.FiniteSet):
            return None
        cuts |= {cut for cut in found if not cut.is_infinite}
    if not all(cut.is_extended_real for cut in cuts):
        return None
    lower, upper, from_lower, to_upper = _domain(parameter)
    inside = set()
    for cut in cuts:
        above, below = _sign(cut - lower), _sign(upper - cut)
        if above is None or below is None:
            return None
        if above > 0 and below > 0:
            inside.add(cut)
    # A cut at a closed end of the domain is a case of its own anyway.
    closed = (from_lower and lower in cuts) or (to_upper and upper in cuts)
    if not (inside or closed) or len(inside) > _CUTS:
        return None
    return in_increasing_order(inside)


def _domain(parameter: sp.Basic) -> tuple[sp.Basic, sp.Basic, bool, bool]:
    """The ends of the interval a real parameter is declared in, and whether each is in
    it."""
    if parameter.is_positive:
        return sp.S.Zero, sp.oo, False, False
    if parameter.is_nonnegative:
        return sp.S.Zero, sp.oo, True, False
    if parameter.is_negative:
        return -sp.oo, sp.S.Zero, False, False
    if parameter.is_nonpositive:
        return -sp.oo, sp.S.Zero, False, True
    return -sp.oo, sp.oo, False, False


class _Piece(NamedTuple):
    """Part of a parameter's domain: the values from `left` to `right`, a single one if
    they are equal, with the parameter as written there, the expression giving `size`
    back in terms of the parameter on a stretch, and the integral's answer there."""

    left: sp.Basic
    right: sp.Basic
    point: sp.Basic
    back: sp.Basic | None
    answer: sp.Basic | None = None


def _on_each_stretch(
    head: sp.Basic,
    value: sp.Basic,
    parameter: sp.Basic,
    cuts: list[sp.Basic],
    poles: list[sp.Basic],
) -> sp.Basic | None:
    """The integral as one answer for every value of the parameter, combined from its
    answers at the cuts and on the stretches of the parameter's domain between them,
    or None if `value` holds on all of them. A case without an answer is left
    unevaluated.

    On a stretch, the parameter is written as the end of the stretch plus or minus a
    positive `s`, or between ends `l` and `r` as `(l*s + r)/(s + 1)`, so the order of
    the poles and the ends is known there. Where no pole is between the ends, `value`
    is the answer if it has no unevaluated part; elsewhere the integral is computed and
    written back in the parameter. A stretch takes the answer of an earlier one with an
    infinite end where the two agree, a cut takes a neighbor's, and an answer that
    agrees everywhere is the whole integral.
    """
    lower, upper, from_lower, to_upper = _domain(parameter)
    size = sp.Dummy("s", positive=True)
    _, low, high = head.limits[0]
    pieces = []
    bounds = [lower, *cuts, upper]
    for i, (left, right) in enumerate(zip(bounds, bounds[1:])):
        if i or from_lower:
            pieces.append(_Piece(left, left, left, None))
        if left.is_infinite:
            pieces.append(_Piece(left, right, right - size, right - parameter))
        elif right.is_infinite:
            pieces.append(_Piece(left, right, left + size, parameter - left))
        else:
            point = (left * size + right) / (size + 1)
            back = (right - parameter) / (parameter - left)
            pieces.append(_Piece(left, right, point, back))
    if to_upper:
        pieces.append(_Piece(upper, upper, upper, None))

    def holds_a_pole(point: sp.Basic) -> bool:
        there = [attempt(e, lambda e: e.subs(parameter, point)) for e in (low, high)]
        there += [attempt(pole, lambda p: p.subs(parameter, point)) for pole in poles]
        if None in there:
            return True
        start, end, *inside = there
        if _sign(end - start) == 0:
            return False
        for pole in inside:
            above, below = _sign(pole - start), _sign(pole - end)
            if above is None or below is None or above * below <= 0:
                return True
        return False

    held = [holds_a_pole(piece.point) for piece in pieces]
    if not any(held):
        return None
    usable = not value.has(sp.Integral, sp.Limit)
    # For each stretch with an infinite end, its computed answer in `size`, and the
    # signed distance from the cut that `size` stands for.
    raw: dict[int, tuple[sp.Basic, sp.Basic]] = {}
    for i, piece in enumerate(pieces):
        if piece.back is not None and usable and not held[i]:
            pieces[i] = piece._replace(answer=value)
            continue
        span = attempt(high - low, lambda h: h.subs(parameter, piece.point))
        if piece.back is None and span is not None and _sign(span) == 0:
            # Over no length, even where the integrand is undefined.
            pieces[i] = piece._replace(answer=sp.S.Zero)
            continue
        found = attempt(
            head, lambda h: indefinite.integral(h.subs(parameter, piece.point))
        )
        if found is None or not _clean(found, size):
            continue
        if piece.back is not None:
            if piece.left.is_infinite or piece.right.is_infinite:
                raw[i] = (found, piece.back)
            found = attempt(found, lambda f: f.subs(size, piece.back))
        pieces[i] = piece._replace(answer=found)
    if all(piece.answer is None for piece in pieces):
        return head

    def agreeing(candidate: sp.Basic, i: int) -> bool:
        piece = pieces[i]
        if piece.back is None:
            return agrees_at(candidate, parameter, piece.point, piece.answer)
        if piece.answer.is_infinite or piece.answer is sp.nan:
            return False
        there = attempt(candidate, lambda c: c.subs(parameter, piece.point))
        answer = attempt(piece.answer, lambda a: a.subs(parameter, piece.point))
        return there is not None and answer is not None and agrees(there, answer)

    def everywhere(candidate: sp.Basic) -> bool:
        return all(
            piece.answer is candidate or agreeing(candidate, i)
            for i, piece in enumerate(pieces)
        )

    if all(piece.answer is not None for piece in pieces):
        if usable and everywhere(value):
            return None
        candidates = []
        for found, distance in raw.values():
            if found.is_infinite or found is sp.nan:
                continue
            magnitude = found.subs(size, sp.Abs(distance))
            sign = sp.sign(distance)
            candidates += [found.subs(size, distance), magnitude, sign * magnitude]
        for candidate in candidates:
            if everywhere(candidate):
                return candidate
    outer = {
        i: pieces[i].answer
        for i in raw
        if pieces[i].answer is not None
        and not pieces[i].answer.is_infinite
        and pieces[i].answer is not sp.nan
    }
    for i, piece in enumerate(pieces):
        if piece.back is None or piece.answer is None or piece.answer is value:
            continue
        for j, candidate in outer.items():
            if j == i:
                break
            if agreeing(candidate, i):
                pieces[i] = piece._replace(answer=candidate)
                break
    # A single value takes a neighbor's answer if that holds there.
    for i, piece in enumerate(pieces):
        if piece.back is not None or piece.answer is None:
            continue
        for j in (i - 1, i + 1):
            near = pieces[j].answer if 0 <= j < len(pieces) else None
            if near is None or near.is_infinite or near is sp.nan:
                continue
            if agreeing(near, i):
                pieces[i] = piece._replace(answer=near)
                break
    return _cases(head, parameter, pieces, lower, upper)


def _cases(
    head: sp.Basic,
    parameter: sp.Basic,
    pieces: list[_Piece],
    lower: sp.Basic,
    upper: sp.Basic,
) -> sp.Basic:
    """A case split over the parameter's domain from its pieces in increasing order,
    neighbors with one answer merged, a piece without one left as the integral. The
    case with the most stretches is the last, holding wherever the others don't."""
    runs: list[tuple[sp.Basic, sp.Basic, bool, sp.Basic, bool]] = []
    for piece in pieces:
        answer = head if piece.answer is None else piece.answer
        single = piece.left == piece.right
        if runs and runs[-1][0] == answer:
            runs[-1] = (*runs[-1][:3], piece.right, single)
        else:
            runs.append((answer, piece.left, single, piece.right, single))
    groups: dict[sp.Basic, list[sp.Basic]] = {}
    for answer, left, from_left, right, to_right in runs:
        if left == right:
            condition = sp.Eq(parameter, left)
        else:
            above = sp.true
            if left != lower:
                above = (sp.GreaterThan if from_left else sp.StrictGreaterThan)(
                    parameter, left
                )
            below = sp.true
            if right != upper:
                below = (sp.LessThan if to_right else sp.StrictLessThan)(
                    parameter, right
                )
            condition = sp.And(above, below)
        groups.setdefault(answer, []).append(condition)
    ordered = sorted(groups.items(), key=lambda group: len(group[1]))
    cases = [(answer, sp.Or(*conditions)) for answer, conditions in ordered]
    cases[-1] = (cases[-1][0], sp.true)
    return sp.Piecewise(*cases)


# SymPy issue, still in 1.15.0rc3: `integrate(1/(x - a)**2, (x, 0, 2))` is `-1/(2 - a) -
# 1/a` for every `a`, even one declared positive, which is -2 at `a = 1`, where the
# integral is `oo`.
def with_moving_poles(head: sp.Basic, value: sp.Basic) -> sp.Basic | None:
    """A definite integral of a rational function whose poles move with a parameter, split
    on where the poles are, or None if no pole can be in the interval.

    `INT(1/(x - a)^2, x, 0, 2)` via its antiderivative is `-2/(a*(2 - a))`, wrong for
    `a` in `[0, 2]`, where the non-integrable pole is inside. The parameter values that
    put a real pole in the interval are cut wherever the integral's behavior can change
    (a pole reaching an end, poles meeting, cancelling or going to infinity), and the
    integral is computed at each cut and one sample per stretch. The existing answer
    covers the remaining values. Poles real only at isolated parameter values are left
    to the formula, which blows up there too.
    """
    parameter = _moving(head)
    if parameter is None:
        return None
    variable, low, high = head.limits[0]
    integrand = head.function
    orientation = _orientation(low, high)
    if orientation is None:
        return None
    if orientation < 0:
        low, high = high, low
    together = attempt(integrand, lambda f: sp.cancel(sp.together(f)))
    if together is None:
        return None
    numerator, denominator = sp.fraction(together)
    try:
        polynomial = sp.Poly(denominator, variable)
        poles = sp.roots(polynomial, multiple=False)
    except Exception:
        return None
    if not poles or sum(poles.values()) != polynomial.degree():
        return None
    region = sp.S.EmptySet
    critical = []
    for pole in poles:
        if not pole.has(parameter):
            continue
        found = _real_pole(pole, parameter)
        if found is None:
            return head
        if isinstance(found, sp.FiniteSet):
            continue
        for end, relation, at in ((low, sp.Ge, pole), (high, sp.Le, pole)):
            if not end.is_finite:
                continue
            part = attempt(
                at, lambda p: sp.solveset(relation(p, end), parameter, sp.S.Reals)
            )
            if part is None or part.has(sp.ConditionSet):
                return head
            found = sp.Intersection(found, part)
            critical.append(pole - end)
        region = sp.Union(region, found)
    if region is sp.S.EmptySet or isinstance(region, sp.FiniteSet):
        return None
    try:
        critical += [
            sp.resultant(numerator, denominator, variable),
            sp.discriminant(polynomial),
            polynomial.LC(),
        ]
    except Exception:
        return head
    cuts = set()
    for equation in critical:
        if equation == 0:
            continue
        found = attempt(equation, lambda e: sp.solveset(e, parameter, sp.S.Reals))
        if found is None or not isinstance(found, sp.FiniteSet):
            if found is not None and found.is_empty:
                continue
            return head
        cuts |= {cut for cut in found if region.contains(cut) is sp.true}
    stretches = attempt(region, lambda r: r - sp.FiniteSet(*cuts))
    if stretches is None or len(cuts) > _POLES:
        return head
    pieces = stretches.args if isinstance(stretches, sp.Union) else (stretches,)
    if not all(isinstance(piece, sp.Interval) for piece in pieces):
        return head
    if value.has(sp.Integral, sp.Limit):
        return None
    answers: dict[sp.Basic, sp.Basic] = {}
    agreeing = True
    for where, sample in [
        *((sp.FiniteSet(cut), cut) for cut in cuts),
        *((piece, _inside(piece)) for piece in pieces),
    ]:
        found = attempt(head, lambda h: indefinite.integral(h.subs(parameter, sample)))
        divergent = found is sp.nan or found in (sp.oo, -sp.oo)
        if found is None or found.has(sp.Integral) or not divergent and where.is_open:
            return head
        answers[found] = sp.Union(answers.get(found, sp.S.EmptySet), where)
        there = attempt(value, lambda v: v.subs(parameter, sample))
        agreeing = (
            agreeing
            and there is not None
            and (there == found if divergent else agrees(there, found))
        )
    if agreeing:
        return None
    cases = []
    for answer, where in answers.items():
        condition = attempt(where, lambda w: w.as_relational(parameter))
        if condition is None:
            return head
        cases.append((answer, condition))
    if region != sp.S.Reals:
        cases.append((value, sp.true))
    else:
        cases[-1] = (cases[-1][0], sp.true)
    return sp.Piecewise(*cases)


def _moving(head: sp.Basic) -> sp.Basic | None:
    """The parameter `with_moving_poles` splits an integral on: the only one in a
    rational integrand, of unknown sign, between numeric ends. None if there isn't
    one."""
    if not definite(head):
        return None
    variable, low, high = head.limits[0]
    integrand = head.function
    if low.free_symbols or high.free_symbols:
        return None
    parameters = integrand.free_symbols - {variable}
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    if not _of_unknown_sign(parameter):
        return None
    if integrand.is_rational_function(variable) is not True:
        return None
    return parameter


# SymPy issue, still in 1.15.0rc3:
# `solveset((sqrt(cos(a)**2 - 1) - cos(a))**2 >= 0, a, Reals)` is Reals, though at `a = 1`
# the square isn't real.
def _real_pole(pole: sp.Basic, parameter: sp.Basic) -> sp.Basic | None:
    """The parameter values for which a pole is real, or None if they can't be found.

    Radicands are checked rather than the square of the pole where possible, since
    sympy considers the square of `SQRT(COS(a)^2 - 1) - COS(a)` nonnegative for every
    `a`. A periodic pole is solved over one period, so only isolated points are
    accepted.
    """
    if pole.has(sp.I):
        conditions = [sp.Ge(pole**2, 0)]
    else:
        conditions = [
            sp.Ge(power.base, 0)
            for power in pole.atoms(sp.Pow)
            if power.exp.is_Rational and not power.exp.is_integer
        ]
    found = sp.S.Reals
    for condition in conditions:
        part = attempt(condition, lambda c: sp.solveset(c, parameter, sp.S.Reals))
        if part is None or part.has(sp.ConditionSet):
            return None
        found = sp.Intersection(found, part)
    periodic = any(call.has(parameter) for call in pole.atoms(TrigonometricFunction))
    if periodic and not isinstance(found, sp.FiniteSet):
        return None
    return found


def _never_negative(call: sp.Basic) -> bool:
    """Whether the call is an absolute value, or a square root whose radicand is a
    function of one real parameter that is nonnegative for every value of it."""
    if isinstance(call, sp.Abs):
        return True
    if not isinstance(call, sp.Pow) or call.exp != sp.S.Half:
        return False
    if len(call.free_symbols) != 1:
        return False
    (parameter,) = call.free_symbols
    if parameter.is_extended_real is not True:
        return False
    below = attempt(
        call.base, lambda r: sp.solveset(sp.Lt(r, 0), parameter, sp.S.Reals)
    )
    return below is not None and below.is_empty is True


def _inside(stretch: sp.Interval) -> sp.Basic:
    """A number inside an interval."""
    start, end = stretch.start, stretch.end
    if start.is_finite and end.is_finite:
        return (start + end) / 2
    if start.is_finite:
        return start + 1
    if end.is_finite:
        return end - 1
    return sp.S.Zero


def _orientation(low: sp.Basic, high: sp.Basic) -> int | None:
    """1 for limits in increasing order, -1 for decreasing, None where not known."""
    span = attempt(high, lambda h: h - low)
    if span is None or high == low:
        return None
    sign = _sign(span)
    return sign or None


def in_increasing_order(points: set) -> list[sp.Basic] | None:
    """Real numbers in increasing order, or None if they can't be ordered. Points are
    compared by the sign of their difference, so `p` and `2*p` work for positive `p`.
    """
    ordered: list[sp.Basic] = []
    for point in points:
        place = 0
        for other in ordered:
            difference = attempt(point, lambda p: p - other)
            if difference is None or point == other:
                return None
            sign = _sign(difference)
            if sign == 1:
                place += 1
            elif sign != -1:
                return None
        ordered.insert(place, point)
    return ordered


#: Powers of the distance used to show convergence at an end: an integrand bounded by
#: such a power of the reciprocal distance to a point, or of the reciprocal variable
#: toward an infinite end, is integrable there.
_NEAR = (sp.Rational(1, 2), sp.Rational(9, 10))
_FAR = (sp.Integer(2), sp.Rational(11, 10))


def end_verdict(
    integrand: sp.Basic, variable: sp.Basic, end: sp.Basic, side: int
) -> sp.Basic:
    """How the integral behaves at one end of a part of the interval.

    `side` is the direction of approach (`1` from above), and `distance` is the
    distance to the end, or the variable's magnitude at an infinite end. If the
    integrand times the distance tends to a nonzero value, the part diverges to the
    infinity of its sign (`UNDECIDED` if unknown). If it stays bounded times a power of
    the distance below 1 (above 1 at infinity), the part converges by comparison.
    Otherwise it is `_UNSETTLED`.

    Sympy's limits don't see steps that jump endlessly toward the end. There the part
    converges where it does with bounded steps, as `SIGN(SIN(1/t))` at 0, replaced by
    constants. An integrand linear in one floor, as `FLOOR(1/t)`, lies between itself
    with the floor's argument in its place, and that less 1, and is settled where both
    have the same verdict.
    """
    # Each comparison can require a series at the endpoint. Bound the input
    # before separating the bounded steps or trying the three comparison powers.
    if not manageable(integrand, nodes=256, power=256):
        return _UNSETTLED
    endless = _endless_toward(integrand, variable, end, side)
    if endless:
        parts = _beside_bounded_steps(integrand, variable, end, side, endless)
        if parts and all(
            end_verdict(part, variable, end, side) is CONVERGENT for part in parts
        ):
            return CONVERGENT
        bounds = _with_the_floor_bounded(integrand, variable, endless)
        verdicts = {end_verdict(bound, variable, end, side) for bound in bounds}
        return verdicts.pop() if len(verdicts) == 1 else _UNSETTLED
    if end.is_infinite:
        distance = variable if end is sp.oo else -variable
        powers = _FAR
        direction = "-" if end is sp.oo else "+"
    else:
        distance = side * (variable - end)
        powers = _NEAR
        direction = "+" if side > 0 else "-"

    def approached(weight: sp.Basic) -> sp.Basic | None:
        found = attempt(
            integrand, lambda f: sp.limit(f * weight, variable, end, direction)
        )
        if found is None or found.has(sp.AccumBounds, sp.nan, sp.zoo, sp.Limit):
            return None
        return found

    leading = approached(distance)
    if leading is not None and leading != 0:
        if leading.is_extended_positive:
            return sp.oo
        if leading.is_extended_negative:
            return -sp.oo
        return UNDECIDED
    for power in powers:
        bounded = approached(distance**power)
        if bounded is not None and bounded.is_finite:
            return CONVERGENT
    return _UNSETTLED


def _endless_toward(
    integrand: sp.Basic, variable: sp.Basic, end: sp.Basic, side: int
) -> set[sp.Basic]:
    """The waves and floors, in the steps of the integrand or as steps themselves, whose
    argument isn't known to tend to a finite limit at an end, so that the steps may jump
    endlessly toward it."""
    inside = {
        call
        for step in integrand.atoms(
            *_STEPS, sp.Max, sp.Min, sp.Piecewise, sp.atan, sp.acot, sp.asin, sp.acos,
            sp.atan2,
        )
        for call in step.atoms(TrigonometricFunction, *_ROUNDING)
        if call.has(variable)
    }

    def tends(call: sp.Basic) -> bool:
        limit = attempt(
            call.args[0], lambda a: sp.limit(a, variable, end, "+" if side > 0 else "-")
        )
        return limit is not None and limit.is_finite is True

    return {call for call in inside if not tends(call)}


def _beside_bounded_steps(
    integrand: sp.Basic,
    variable: sp.Basic,
    end: sp.Basic,
    side: int,
    endless: set[sp.Basic],
) -> list[sp.Basic]:
    """The coefficients of an integrand that is a polynomial in bounded functions with the
    `endless` waves and floors inside them, or none: the integral converges absolutely
    toward an end if those of the coefficients do."""
    bounded: dict[sp.Basic, sp.Dummy] = {}
    distance = sp.Dummy("d", positive=True)
    if end.is_infinite:
        near = distance if end is sp.oo else -distance
    else:
        near = end + side * distance

    def real(argument: sp.Basic) -> bool:
        beside = attempt(argument, lambda a: a.subs(variable, near))
        return beside is not None and beside.is_extended_real is True

    def held(part: sp.Basic) -> sp.Basic:
        if not part.has(*endless):
            return part
        wave = part.args[0] if isinstance(part, sp.Abs) else part
        if (
            isinstance(wave, (sp.sin, sp.cos, sp.sign, sp.Heaviside, sp.atan, sp.frac))
            and real(wave.args[0])
        ):
            return bounded.setdefault(part, sp.Dummy("w", real=True))
        return part.func(*map(held, part.args)) if part.args else part

    written = attempt(integrand, held)
    if written is None or not bounded or written.has(*endless):
        return []
    if written.is_polynomial(*bounded.values()) is not True:
        return []
    return sp.Poly(written, *bounded.values()).coeffs()


def _with_the_floor_bounded(
    integrand: sp.Basic, variable: sp.Basic, endless: set[sp.Basic]
) -> list[sp.Basic]:
    """Two functions the integrand lies between, for one linear in its only endless
    floor, as `end_verdict` takes them, or none."""
    written = attempt(integrand, _in_signs_and_floors)
    if written is None or not all(isinstance(call, _ROUNDING) for call in endless):
        return []
    floors = [call for call in written.atoms(sp.floor) if call.has(variable)]
    if len(floors) != 1:
        return []
    (floor,) = floors
    level = sp.Dummy("w", real=True)
    written = written.xreplace({floor: level})
    if sp.diff(written, level).has(level) or written.has(sp.sign, sp.Piecewise):
        return []
    argument = floor.args[0]
    return [sp.expand(written.subs(level, argument - below)) for below in (0, 1)]


def convergent_toward(integrand: sp.Basic, variable: sp.Basic, end: sp.Basic) -> bool:
    """Whether the integral of `integrand` is known to converge toward the infinite
    `end`.

    It does absolutely where `end_verdict` bounds the integrand's magnitude by a power
    of the variable below -1, or where `1/(x*LN(x)^(3/2))` bounds it, as it does
    `x/(x^2*LN(x)^2 + 1)`. Otherwise, by Dirichlet's test, it does where the
    integrand is `g` times a sine or cosine of an argument linear in the variable with
    a real slope, and `g` is real (no logarithm or fractional power of a negative
    number) and tends to 0 monotonically: `INT(SIN(x)/LN(x), x, #e, inf)`. `g` must be
    built from powers, exponentials and logarithms, whose limits sympy's Gruntz
    algorithm decides, so that the sign its derivative tends to is the sign it keeps
    from some point on.
    """
    side = -1 if end is sp.oo else 1
    if not manageable(integrand, nodes=256, power=256):
        return False
    if end_verdict(integrand, variable, end, side) is CONVERGENT:
        return True
    distance = -side * variable
    bound = distance * sp.log(distance) ** sp.Rational(3, 2)
    approached = attempt(integrand, lambda f: sp.limit(f * bound, variable, end))
    if approached is not None and approached.is_finite:
        return True
    oscillating = [
        call for call in integrand.atoms(sp.sin, sp.cos) if call.has(variable)
    ]
    if len(oscillating) != 1:
        return False
    (wave,) = oscillating
    argument = wave.args[0]
    if not (argument.is_polynomial(variable) and sp.degree(argument, variable) == 1):
        return False
    slope = sp.Poly(argument, variable).LC()
    if slope.is_extended_real is not True or slope.is_zero is not False:
        return False
    factors = sp.Mul.make_args(integrand)
    if factors.count(wave) != 1:
        return False
    amplitude = sp.Mul(*(factor for factor in factors if factor != wave))
    if amplitude.has(wave) or any(
        not isinstance(call, (sp.exp, sp.log)) for call in amplitude.atoms(sp.Function)
    ):
        return False
    # Toward either infinity as a positive variable tends to infinity.
    far = sp.Dummy("far", positive=True)
    amplitude = amplitude.subs(variable, -side * far)
    if amplitude.has(sp.I) or not all(
        call.args[0].is_positive for call in amplitude.atoms(sp.log)
    ):
        return False
    if not all(
        power.base.is_positive
        for power in amplitude.atoms(sp.Pow)
        if not power.exp.is_integer
    ):
        return False

    limit = attempt(amplitude, lambda g: sp.limit(g, far, sp.oo))
    if limit != 0:
        return False
    derivative = attempt(amplitude, lambda g: sp.diff(g, far))
    if derivative is None or not manageable(derivative, nodes=256, power=256):
        return False
    slope = attempt(derivative, lambda d: sp.limit(sp.sign(d), far, sp.oo))
    return slope in (sp.S.One, sp.S.NegativeOne)


#: Step functions at whose jumps an integrand is split. Between jumps, each is a
#: constant or its argument times a constant sign.
_STEPS = (sp.floor, sp.ceiling, sp.frac, sp.sign, sp.Abs, sp.Heaviside)
_ROUNDING = (sp.floor, sp.ceiling, sp.frac)

#: The maximum number of parts an interval is split into at step jumps.
_STEP_PIECES = 64


# SymPy issue, still in 1.15.0rc3: `integrate(Abs(sin(x)), (x, 0, 10*pi))` is 4 rather
# than 20, since the antiderivative holds only near the origin. Reported as
# https://github.com/sympy/sympy/issues/15402.
# SymPy limitation, still in 1.15.0rc3: `integrate(floor(x), (x, 0, 3))` is left
# unevaluated, the feature request https://github.com/sympy/sympy/issues/12234.
def between_the_steps(head: sp.Basic) -> sp.Basic | None:
    """A definite integral of a step function, as a sum over the steps.

    Sympy has no antiderivative for `INT(FLOOR(x), x, 0, 3)`. With numeric limits there
    are finitely many jumps, so each piece is integrated with the steps replaced by
    their values there. Only integrands sympy mishandles are split: those with a
    rounding function, or a sign or absolute value of a non-polynomial, where sympy's
    antiderivative is valid only near the origin (`INT(ABS(SIN(x)), x, 0, 10*pi)` gives
    4 instead of 20). Step arguments must be parameter-free, and for rounding functions
    at most quadratic, so the jumps are exact numbers.
    """
    if not definite(head):
        return None
    variable, low, high = head.limits[0]
    if low.free_symbols or high.free_symbols or not (low.is_finite and high.is_finite):
        return None
    steps = [step for step in head.function.atoms(*_STEPS) if step.has(variable)]
    if not any(
        isinstance(step, _ROUNDING) or not step.args[0].is_polynomial(variable)
        for step in steps
    ):
        return None
    orientation = _orientation(low, high)
    if orientation is None:
        return None
    if orientation < 0:
        low, high = high, low
    jumps: set = set()
    for step in steps:
        try:
            found = jumps_between(step, variable, low, high)
        except (TypeError, ValueError, NotImplementedError):
            return None
        if found is None:
            return None
        jumps |= found
        if len(jumps) >= _STEP_PIECES:
            return None
    ends = in_increasing_order(jumps | {low, high})
    if ends is None:
        return None
    total = sp.S.Zero
    for left, right in zip(ends, ends[1:]):
        middle = (left + right) / 2
        held = {step: held_at(step, variable, middle) for step in steps}
        if any(value is None for value in held.values()):
            return None
        piece = attempt(head.function, lambda f: f.xreplace(held))
        if piece is None:
            return None
        piece = _with_waves_in_sums(piece, variable)
        constant, rest = piece.as_independent(variable, as_Add=False)
        value = indefinite.integral(sp.Integral(rest, (variable, left, right)))
        if value.has(sp.Integral):
            return None
        if constant.is_number or not value.has(sp.oo, -sp.oo, sp.nan):
            value *= constant
        else:
            # An infinite integral has the sign of the constant.
            value = indefinite.integral(sp.Integral(piece, (variable, left, right)))
        total += value
    return orientation * total


# SymPy slowness, gone in 1.15.0rc3, which leaves it unevaluated:
# `Integral(exp(-t)*sin(t)*sin(2*t), (t, 0, pi)).doit(meijerg=False, heurisch=False)` runs
# for more than a minute, where that of `exp(-t)*(cos(t) - cos(3*t))/2` takes a second.
def _with_waves_in_sums(piece: sp.Basic, variable: sp.Basic) -> sp.Basic:
    """A product of an exponential and more than one sine or cosine, with the sines and
    cosines as a sum of them, and any other `piece` as it is."""
    exponentials, rest = sp.sift(
        sp.Mul.make_args(piece), lambda factor: isinstance(factor, sp.exp), binary=True
    )

    if not exponentials:
        return piece
    written = waves_as_sums(sp.Mul(*rest), variable)
    return piece if written is None else sp.Mul(*exponentials) * written


def waves_as_sums(function: sp.Basic, variable: sp.Basic | None = None) -> sp.Basic | None:
    """Expand small products of waves into sums. For integration only try
    where a product contains two waves of the integration variable.

    TR8 lists the factors of a power individually. A product of n waves
    yields up to 2^(n-1) terms, including products in denominators.
    """
    if variable is not None and not function.has(sp.sin, sp.cos):
        return None
    if not manageable(function, nodes=256, power=64):
        return None
    needed = variable is None
    for product in function.atoms(sp.Mul, sp.Pow):
        count = varying = 0
        for factor in sp.Mul.make_args(product):
            base, power = factor.as_base_exp()
            if isinstance(base, (sp.sin, sp.cos)) and power.is_Integer:
                count += abs(int(power))
                if variable is not None and power > 0 and base.has(variable):
                    varying += int(power)
        if count > 12:
            return None
        needed |= varying >= 2
    return attempt(function, lambda f: sp.expand(TR8(f))) if needed else None


def jumps_between(
    step: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> set | None:
    """The points strictly between the limits where a step function jumps, or None if
    they can't be found as exact numbers."""
    argument = step.args[0]
    if argument.free_symbols - {variable}:
        return None
    if isinstance(step, _ROUNDING):
        if not manageable(argument, power=256):
            return None
        try:
            polynomial = sp.Poly(argument, variable)
        except sp.PolynomialError:
            return None
        coefficients = polynomial.all_coeffs()
        if polynomial.degree() > 2 or not all(
            c.is_Rational or (polynomial.degree() == 1 and c.is_extended_real)
            for c in coefficients
        ):
            return None
        turns = [
            point
            for point in sp.solve(polynomial.diff(variable).as_expr(), variable)
            if low < point < high
        ]
        values = [argument.subs(variable, point) for point in (low, high, *turns)]
        levels = range(int(sp.floor(min(values))), int(sp.ceiling(max(values))) + 1)
        if len(levels) > _STEP_PIECES:
            return None
        crossings = set()
        for level in levels:
            roots = sp.solve(argument - level, variable)
            crossings |= {root for root in roots if root.is_real and low < root < high}
        return crossings
    poles = _poles_of_a_step(argument, variable, low, high)
    if poles is None:
        return None
    if waving(argument, variable):
        listed = zeros_between(argument, variable, low, high)
        if listed is None or len(listed) > _STEP_PIECES:
            return None
        return set(listed) | poles
    zeros = attempt(
        argument, lambda a: sp.solveset(a, variable, sp.Interval.open(low, high))
    )
    if zeros is sp.S.EmptySet:
        return poles
    if not isinstance(zeros, sp.FiniteSet) or len(zeros) > _STEP_PIECES:
        return None
    return set(zeros) | poles


def _poles_of_a_step(
    argument: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> set | None:
    """The points strictly between the limits where the argument of a step breaks, as
    `TAN(x)` does at `pi/2` with a change of sign, or None if they can't be found. The
    breaks of the steps inside it are found as those steps' own jumps."""
    inner = {step: sp.Dummy("w", real=True) for step in argument.atoms(*_STEPS)}
    argument = argument.xreplace(inner)
    if unbroken(argument, variable, low, high):
        return set()
    poles = attempt(
        argument,
        lambda a: sp.singularities(a, variable, sp.Interval.open(low, high)),
    )
    if not isinstance(poles, sp.FiniteSet) or len(poles) > _STEP_PIECES:
        return None
    points = in_increasing_order({low, high, *poles})
    if points is None or not all(
        unbroken(argument, variable, left, right)
        for left, right in zip(points, points[1:])
    ):
        return None
    return set(poles)


#: The maximum number of jumps of a step within one period of its argument.
_PERIOD_JUMPS = 16


class _Lattice(NamedTuple):
    """The jumps of a step function at `start + k*spacing` for every integer `k`.

    `values(k)` is the step's value after the `k`-th jump, `count` is `k` as a function
    of the variable, and `alternating` is true for a sign rather than a floor.
    """

    start: sp.Basic
    spacing: sp.Basic
    values: Callable[[sp.Basic], sp.Basic]
    count: sp.Basic
    alternating: bool


# SymPy issue, still in 1.15.0rc3: for real `x`, `integrate(Abs(sin(x)), x)` is
# `Piecewise((cos(x), x <= 0), (2 - cos(x), x <= pi), (cos(x) + 4, True))`, an
# antiderivative only on `[-pi, 2*pi]`. Reported as
# https://github.com/sympy/sympy/issues/15402.
def across_the_steps(head: sp.Basic) -> sp.Basic | None:
    """An indefinite integral of a step function, valid across all of its jumps.

    Sympy's antiderivative of `ABS(SIN(x))` is valid only between `-pi` and `2*pi`. For
    a step with infinitely many jumps, this returns an antiderivative on the whole line
    or the unevaluated integral.

    Between jumps at `start + k*spacing`, the step is a constant `w` (an alternating
    sign or the integer `k`), so the integrand is an ordinary function `G(x, w)`.
    Adding a constant `C(k)` to each stretch with `C(k + 1) - C(k)` equal to the drop
    in `G` makes it continuous, and that sum has a closed form when the drop is
    polynomial in `k`, possibly times `(-1)^k`. Writing `k` as a `FLOOR` and `(-1)^k`
    as a sign gives `2*FLOOR(x/pi) - COS(x)*SIGN(SIN(x))` for `ABS(SIN(x))`.

    Returns None if no step has infinitely many jumps.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable = head.limits[0][0]
    if variable.is_real is not True or not _endless_steps(head.function, variable):
        return None
    total = sp.S.Zero
    for term in sp.Add.make_args(head.function):
        if not _endless_steps(term, variable):
            part = indefinite.integral(sp.Integral(term, variable))
        else:
            part = _over_the_lattice(term, variable)
        if part is None or part.has(sp.Integral):
            return head
        total += part
    constant, _ = sp.expand(total).as_independent(variable, as_Add=True)
    return folded_signs(sp.expand(total - constant))


# SymPy issue, still in 1.15.0rc3: for a positive `phi`, `integrate(Abs(cos(t)), (t, 0,
# phi))` is built from `Min(pi/2, phi)` up to `Min(2*pi, phi)`, so it is wrong past
# `2*pi`: 4 at `phi = 5*pi` rather than 10. The same cause as
# https://github.com/sympy/sympy/issues/15402; this form is
# https://github.com/sympy/sympy/issues/27379.
def up_to_the_steps(head: sp.Basic) -> sp.Basic | None:
    """A definite integral of a step function with a symbolic limit, or over more jumps
    than `between_the_steps` takes one by one, as the difference of `across_the_steps` at
    the limits, or None if no step has infinitely many jumps or a limit is infinite.

    ELLIPTIC.MTH's `ELLIPTIC_E(phi, 1)` is `INT(ABS(COS(t)), t, 0, phi)`, which is
    `SIGN(COS(phi))*SIN(phi) + 2*FLOOR(phi/pi + 1/2)` for every `phi`. Sympy's answer,
    like its antiderivative, holds only over the first few jumps, so if the steps
    can't be integrated across, the integral is left unevaluated.
    """
    if not definite(head):
        return None
    variable, low, high = head.limits[0]
    if low.is_infinite or high.is_infinite or low.has(variable) or high.has(variable):
        return None
    if variable.is_real is not True or not _endless_steps(head.function, variable):
        return None
    if not (low.is_extended_real is not False and high.is_extended_real is not False):
        return None
    # Between numbers, the methods that prove their antiderivative unbroken are left to
    # try.
    unanswered = head if low.free_symbols or high.free_symbols else None
    antiderivative = across_the_steps(sp.Integral(head.function, variable))
    if antiderivative is None:
        return None
    if antiderivative.has(sp.Integral):
        return unanswered
    at_ends = [_at(antiderivative, variable, end) for end in (high, low)]
    if None in at_ends:
        return unanswered
    value = at_ends[0] - at_ends[1]
    return unanswered if value.has(sp.nan, sp.zoo, sp.Limit) else value


def _at(antiderivative: sp.Basic, variable: sp.Basic, end: sp.Basic) -> sp.Basic | None:
    """The value of a continuous antiderivative from `across_the_steps` at an end, or
    None.

    At a jump its steps take the value between their sides, so at a numeric end each
    step is replaced by what it holds just above the end, and just below, and the two
    must agree: `INT(ABS(SIN(t)), t, 0, b)` needs `-1` at 0, where `-SIGN(SIN(t))*COS(t)
    + 2*FLOOR(t/pi)` is 0. The steps' jumps are a lattice spaced far wider than
    `_BESIDE`.

    A symbolic end may fall on a jump, where a `SIGN` is `+-1`, so there each sign is
    written as its value just above, `(-1)^k` times its first value with `k` the floor
    counting the jumps: `INT(ABS(COS(t)), t, 0, u)` is `(-1)^FLOOR(u/pi + 1/2)*SIN(u) +
    2*FLOOR(u/pi + 1/2)`, which is 1 at `u = pi/2`. The floors are already the values
    just above, and the antiderivative is continuous, so that is its value at a jump.
    """
    if end.free_symbols:
        above = {}
        for step in antiderivative.atoms(sp.sign):
            if not step.has(variable):
                continue
            lattice = _lattice(step, variable)
            if lattice is None or not lattice.alternating:
                return None
            above[step] = lattice.values(lattice.count)
        return attempt(antiderivative, lambda a: a.xreplace(above).subs(variable, end))
    steps = [step for step in antiderivative.atoms(*_STEPS) if step.has(variable)]
    sides = []
    for near in (end + _BESIDE, end - _BESIDE):
        held = {step: held_at(step, variable, near) for step in steps}
        if any(value is None for value in held.values()):
            return None
        value = attempt(
            antiderivative, lambda a: sp.expand(a.xreplace(held).subs(variable, end))
        )
        if value is None:
            return None
        sides.append(value)
    return sides[0] if attempt(sides[0] - sides[1], sp.simplify) == 0 else None


#: How far from a numeric end `_at` reads the steps.
_BESIDE = sp.Rational(1, 10**9)


def _endless_steps(integrand: sp.Basic, variable: sp.Basic) -> bool:
    """Whether a step in the integrand may jump infinitely often: a rounding
    function, or a sign or absolute value of something other than a polynomial."""
    return any(
        step.has(variable)
        and (isinstance(step, _ROUNDING) or not step.args[0].is_polynomial(variable))
        for step in integrand.atoms(*_STEPS)
    )


def _over_the_lattice(term: sp.Basic, variable: sp.Basic) -> sp.Basic | None:
    """The integral of one term of `across_the_steps`, containing one step, or None."""
    level = sp.Dummy("w", real=True)
    index = sp.Dummy("k", integer=True)
    written = attempt(term, _in_signs_and_floors)
    if written is None:
        return None
    steps = {step for step in written.atoms(sp.sign, sp.floor) if step.has(variable)}
    if len(steps) != 1:
        return None
    (step,) = steps
    lattice = _lattice(step, variable)
    if lattice is None:
        return None
    smooth = written.xreplace({step: level})
    if any(inner.has(variable) for inner in smooth.atoms(*_STEPS)):
        return None
    antiderivative = indefinite.integral(sp.Integral(smooth, variable))
    if antiderivative.has(sp.Integral, sp.Piecewise, sp.nan, sp.zoo):
        return None
    jump = lattice.start + (index + 1) * lattice.spacing
    drop = attempt(
        antiderivative,
        lambda g: sp.expand(
            g.subs({variable: jump, level: lattice.values(index)})
            - g.subs({variable: jump, level: lattice.values(index + 1)})
        ),
    )
    if drop is None or drop.has(sp.nan, sp.zoo):
        return None
    cumulative = _cumulative(drop, index, lattice.alternating)
    if cumulative is None:
        return None
    plain, alternate = cumulative
    value = antiderivative.subs(level, step) + plain.subs(index, lattice.count)
    if lattice.alternating:
        # Between two jumps, `(-1)^k` is the step's sign times its initial sign.
        value += lattice.values(0) * step * alternate.subs(index, lattice.count)
    return value


def _in_signs_and_floors(term: sp.Basic) -> sp.Basic:
    """The term with every step written as a sign or floor, valid between jumps:
    `ABS(u)` is `u*SIGN(u)`, `STEP(u)` is `(1 + SIGN(u))/2`, `CEILING(u)` is
    `FLOOR(u) + 1`, and the fractional part is `u - FLOOR(u)`."""
    return (
        term.replace(sp.Abs, lambda u: u * sp.sign(u))
        .replace(sp.Heaviside, lambda u, *_: (1 + sp.sign(u)) / 2)
        .replace(sp.ceiling, lambda u: sp.floor(u) + 1)
        .replace(sp.frac, lambda u: u - sp.floor(u))
    )


def _lattice(step: sp.Basic, variable: sp.Basic) -> _Lattice | None:
    """The jumps of a sign or floor of a function of the variable alone, as a lattice, or
    None if they aren't equally spaced.

    A floor needs a linear argument. A sign needs a continuous periodic argument whose
    zeros are equally spaced with the sign alternating, as for a sine of a linear
    argument.
    """
    argument = step.args[0]
    if argument.free_symbols != {variable}:
        return None
    if isinstance(step, sp.floor):
        if not manageable(argument, power=256):
            return None
        try:
            polynomial = sp.Poly(argument, variable)
        except sp.PolynomialError:
            return None
        if polynomial.degree() != 1:
            return None
        slope, offset = polynomial.all_coeffs()
        if slope.is_extended_positive:
            return _Lattice(-offset / slope, 1 / slope, lambda k: k, step, False)
        if slope.is_extended_negative:
            return _Lattice(
                -offset / slope, -1 / slope, lambda k: -k - 1, -step - 1, False
            )
        return None
    periodic = zeros_in_a_period(argument, variable)
    if periodic is None:
        return None
    period, ordered = periodic
    if not 0 < len(ordered) <= _PERIOD_JUMPS or len(ordered) % 2:
        return None
    if not unbroken(argument, variable, -sp.oo, sp.oo):
        return None
    spacing = period / len(ordered)
    if any(
        sp.simplify(right - left - spacing) != 0
        for left, right in zip(ordered, [*ordered[1:], ordered[0] + period])
    ):
        return None
    start = ordered[0] if ordered[0] == 0 else ordered[0] - spacing
    middles = [start + (2 * i + 1) * spacing / 2 for i in range(len(ordered))]
    signs = [
        attempt(argument, lambda a: sp.sign(a.subs(variable, middle)))
        for middle in middles
    ]
    first = signs[0]
    if first not in (1, -1) or any(s != first * (-1) ** i for i, s in enumerate(signs)):
        return None
    count = sp.floor(sp.expand((variable - start) / spacing))
    return _Lattice(start, spacing, lambda k: first * (-1) ** k, count, True)


def _cumulative(
    difference: sp.Basic, index: sp.Basic, alternating: bool
) -> tuple[sp.Basic, sp.Basic] | None:
    """`C(k)` with `C(0) = 0` and `C(k + 1) - C(k)` equal to the difference, as
    polynomials `P` and `Q` with `C(k) = P(k) + (-1)^k*Q(k)`, or None if the difference
    isn't of that form. Found by undetermined coefficients and verified.
    """
    parity = sp.Dummy("s")
    signed = difference.replace(
        lambda e: isinstance(e, sp.Pow) and e.base == -1 and e.exp.has(index),
        lambda e: _parity(e.exp, index, parity),
    )
    if signed.has(sp.Pow) and any(
        power.base == -1 and power.exp.has(index) for power in signed.atoms(sp.Pow)
    ):
        return None
    reduced = attempt(signed, lambda d: sp.rem(sp.expand(d), parity**2 - 1, parity))
    if reduced is None:
        return None
    plain_part = reduced.coeff(parity, 0)
    signed_part = reduced.coeff(parity, 1)
    if signed_part != 0 and not alternating:
        return None
    parts = []
    for part, shift in ((plain_part, 1), (signed_part, -1)):
        if part.is_polynomial(index) is not True:
            return None
        degree = sp.degree(part, index) if part != 0 else 0
        degree = max(degree, 0) + (1 if shift == 1 else 0)
        coefficients = sp.symbols(f"c0:{degree + 1}", cls=sp.Dummy)
        ansatz = sum(c * index**i for i, c in enumerate(coefficients))
        equation = sp.expand(shift * ansatz.subs(index, index + 1) - ansatz - part)
        try:
            solved = sp.solve(
                sp.Poly(equation, index).all_coeffs(), coefficients, dict=True
            )
        except Exception:
            return None
        if not solved:
            return None
        found = ansatz.subs(solved[0]).subs({c: 0 for c in coefficients})
        parts.append(found)
    plain, alternate = parts
    total = (
        plain
        - plain.subs(index, 0)
        + (-1) ** index * alternate
        - alternate.subs(index, 0)
    )
    check = attempt(
        total,
        lambda t: sp.simplify(t.subs(index, index + 1) - t - difference),
    )
    if check != 0:
        return None
    return plain - plain.subs(index, 0) - alternate.subs(index, 0), alternate


def _parity(exponent: sp.Basic, index: sp.Basic, parity: sp.Basic) -> sp.Basic:
    """`(-1)^exponent` for an exponent linear in the index, written in terms of `parity`
    standing for `(-1)^index`; unchanged for any other exponent."""
    try:
        polynomial = sp.Poly(exponent, index)
    except sp.PolynomialError:
        return sp.Pow(-1, exponent)
    if polynomial.degree() != 1:
        return sp.Pow(-1, exponent)
    slope, offset = polynomial.all_coeffs()
    if not slope.is_Integer:
        return sp.Pow(-1, exponent)
    return parity**slope * sp.Pow(-1, offset)


def held_at(step: sp.Basic, variable: sp.Basic, point: sp.Basic) -> sp.Basic | None:
    """What a step function equals between two jumps, judged by its value at a point
    between them, or None if that value is undecided."""
    argument = step.args[0]
    if isinstance(step, sp.Abs):
        sign = attempt(argument, lambda a: sp.sign(a.subs(variable, point)))
        return sign * argument if sign in (1, -1) else None
    if isinstance(step, sp.frac):
        level = attempt(argument, lambda a: sp.floor(a.subs(variable, point)))
        return argument - level if level is not None and level.is_Integer else None
    value = attempt(step, lambda s: s.subs(variable, point))
    return value if value is not None and value.is_Number else None


#: The maximum number of thresholds to split an integral's parameter on.
_THRESHOLDS = 3


# SymPy issue, still in 1.15.0rc3: with `s > 0` and `meijerg=False`,
# `integrate(t**n*exp(-s*t), (t, 0, oo))` is `s**(-n - 1)*gamma(n + 1)` unconditionally,
# though at `n = -3/2` the integral diverges.
# SymPy limitation, still in 1.15.0rc3: `integrate(x**n, (x, 0, 1))` leaves `0**(n + 1)`
# unresolved.
# SymPy issue, still in 1.15.0rc3: `integrate(a*x**b, (x, 0, 1))` is `oo*sign(a)` at `b =
# -1`, undefined at `a = 0`, where the integral is 0.
def by_the_sign_of_a_parameter(head: sp.Basic, value: sp.Basic) -> sp.Basic | None:
    """A definite integral with a parameter, computed separately for each sign of the
    parameter.

    Without knowing a sign, sympy answers under conditions or leaves expressions like
    `ATAN(+/-inf/a)` or `0^(n + 1)`; given the sign, it answers. So the integral is
    recomputed with the parameter above, below and at a threshold: the exponent of a
    power of zero, a condition sympy wrote, the exponent plus one of a power of the
    variable, or the parameter itself. If one expression matches all three answers (in
    the threshold, its absolute value, or that times its sign), it is the answer, as
    `pi/(2*ABS(a))`; otherwise it is a case split like `IF(a > 0, 1/a, inf)`.

    An integral sympy couldn't do at all isn't retried, since without the sign it could
    still have answered under a condition.

    With several parameters of unknown sign, where sympy answered with a power of zero
    or an unsigned infinity, one is split on a threshold the answer or the integrand
    shows, and each side's integral splits on the others in turn: `INT(n*x^b, x, 0,
    1)` is `n/(b + 1)` for `b > -1` and otherwise diverges as the sign of `n` says, or
    is 0. Failing that, a split that answers only some sides leaves the others
    unevaluated, which is still better than sympy's `0^(n + 1)`. With one parameter
    the cases sympy gave are kept instead, since a side may fail for an answer split on
    the parameter again: `INT(ABS(a)*x^a, x, 0, 1)` for `a > -1`. An integral sympy
    didn't answer isn't split on several parameters, since each side's integral can
    take as long again, and each of those splits once more: `INT((x^t - x^s)/LN(x), x,
    0, 1)`.

    Other parameters may take part if their signs are known. An unconditional answer
    for a power of the variable with a parameter of unknown sign in its exponent, from
    zero, is split too, at the exponent's threshold only, and left unevaluated if it
    can't be: with `s` positive, sympy gives `INT(t^n*#e^(-s*t), t, 0, inf)` as
    `s^(-n - 1)*n!`, which is right only for `n > -1`, as it takes the incomplete gamma
    function at 0 to be the complete one.
    """
    if not definite(head):
        return None
    hidden = not unresolved(head, value)
    if hidden and not _at_zero_unconditionally(head, value):
        return None
    variable = head.limits[0][0]
    parameters = sorted(
        (p for p in head.free_symbols if not _signed(p)), key=sp.default_sort_key
    )
    if not parameters or not all(map(_of_unknown_sign, parameters)):
        return head if hidden else None
    several = len(parameters) > 1
    if several and not _undecidedly_written(value):
        return head if hidden else None
    # The exponent's threshold comes first for an unconditional answer, and is the only
    # one it can depend on.
    count = 1 if hidden else _THRESHOLDS
    splits = [
        (parameter, threshold)
        for parameter in parameters
        for threshold in _thresholds(head, value, parameter, variable, not several)[
            :count
        ]
    ]
    for parameter, threshold in splits:
        found = _on_each_side(head, parameter, threshold)
        if found is not None:
            return found
    if hidden:
        return head
    if not several:
        signed = attempt(value, lambda v: _with_signed_conditions(v, parameters[0]))
        return None if signed is None or signed == value else signed
    for parameter in parameters:
        thresholds = _thresholds(head, value, parameter, variable, bare=False)
        found = thresholds and _on_each_side(head, parameter, thresholds[0], True)
        if found:
            return found
    return None


def _signed(parameter: sp.Basic) -> bool:
    """Whether a parameter is known to be positive, or known to be negative."""
    return bool(parameter.is_positive or parameter.is_negative)


def _of_unknown_sign(parameter: sp.Basic) -> bool:
    """Whether a parameter is real and may be positive, negative or zero."""
    return (
        bool(parameter.is_extended_real)
        and parameter.is_zero is None
        and parameter.is_positive is None
        and parameter.is_negative is None
    )


def _at_zero_unconditionally(head: sp.Basic, value: sp.Basic) -> bool:
    """Whether an answer has no conditions, though the integral starts or ends at zero
    and its integrand has a power of the variable whose exponent has a parameter of
    unknown sign, on which convergence at zero depends. It doesn't where the declared
    domains keep the exponent above -1: `t^(m + 1)` with `m` a nonnegative integer."""
    variable, low, high = head.limits[0]
    if sp.S.Zero not in (low, high) or value.has(sp.Piecewise, sp.Integral):
        return False
    return any(
        power.base == variable
        and any(not _signed(p) for p in power.exp.free_symbols - {variable})
        and not (power.exp + 1).is_positive
        for power in head.function.atoms(sp.Pow)
    )


def _with_signed_conditions(value: sp.Basic, parameter: sp.Basic) -> sp.Basic:
    """A case split over a real parameter with each condition rewritten as a sign test.

    Sympy writes `ABS(PHASE(a)) < pi/2`, which for real `a` is `a > 0`. Conditions
    decided for positive, negative and zero values are replaced; a condition undecided
    only at zero is taken as false there if every later case is the unevaluated
    integral, which is never wrong.
    """
    size = sp.Dummy("p", positive=True)

    def signed(condition: sp.Basic, standing: bool) -> sp.Basic:
        if condition.free_symbols != {parameter}:
            return condition
        truths = [
            attempt(condition, lambda c: c.subs(parameter, point))
            for point in (size, -size, sp.S.Zero)
        ]
        if truths[2] not in (sp.true, sp.false) and standing:
            truths[2] = sp.false
        if not all(truth in (sp.true, sp.false) for truth in truths):
            return condition
        return _SIGNED[tuple(bool(truth) for truth in truths)](parameter)

    def cases(piecewise: sp.Piecewise) -> sp.Piecewise:
        args = piecewise.args
        rewritten = []
        for i, (case, condition) in enumerate(args):
            standing = all(later.has(sp.Integral) for later, _ in args[i + 1 :])
            rewritten.append((case, signed(condition, standing)))
        return sp.Piecewise(*rewritten)

    return value.replace(lambda e: isinstance(e, sp.Piecewise), cases)


def within_each_case(value: sp.Basic) -> sp.Basic:
    """A case split with each case simplified where its condition makes a radicand
    positive.

    `INT(1/SQRT(a - y^2), y, -SQRT(a), SQRT(a))` is `2*ASIN(SQRT(a)*SQRT(1/a))` where
    `a > 0`, which for such `a` is `pi`. A radicand is positive there if the condition
    says so, or if the condition is on one real variable and its set lies where the
    radicand is positive, as `-1 < x < 1` for `1 - x^2`. The radicand is replaced by a
    positive variable and back, so sympy's evaluation does the work.
    """

    def positive_under(radicand: sp.Basic, condition: sp.Basic) -> bool:
        if isinstance(condition, sp.StrictGreaterThan) and condition.rhs == 0:
            if condition.lhs == radicand:
                return True
        if isinstance(condition, sp.StrictLessThan) and condition.lhs == 0:
            if condition.rhs == radicand:
                return True
        symbols = condition.free_symbols
        if len(symbols) != 1 or not radicand.free_symbols <= symbols:
            return False
        (symbol,) = symbols
        if not symbol.is_extended_real:
            return False
        inside = attempt(condition, lambda c: c.as_set())
        where = attempt(
            radicand,
            lambda r: sp.solveset(sp.StrictGreaterThan(r, 0), symbol, sp.S.Reals),
        )
        return (
            inside is not None and where is not None and inside.is_subset(where) is True
        )

    def signed(case: sp.Basic, condition: sp.Basic) -> sp.Basic:
        if condition in (sp.true, sp.false) or not condition.free_symbols:
            return case
        radicands = {
            power.base
            for power in case.atoms(sp.Pow)
            if power.exp.is_Rational and not power.exp.is_Integer
        }
        radicands = {
            radicand.base if radicand.is_Pow and radicand.exp == -1 else radicand
            for radicand in radicands
        }
        for radicand in sorted(radicands, key=sp.default_sort_key):
            if radicand.is_number or not positive_under(radicand, condition):
                continue
            stand_in = sp.Dummy("p", positive=True)
            within = attempt(case, lambda c: c.xreplace({radicand: stand_in}))
            if within is None or within.has(sp.nan, sp.zoo):
                continue
            case = within.xreplace({stand_in: radicand})
        return case

    def cases(piecewise: sp.Piecewise) -> sp.Piecewise:
        return sp.Piecewise(
            *((signed(case, test), test) for case, test in piecewise.args)
        )

    if not value.has(sp.Piecewise):
        return value
    found = attempt(
        value, lambda v: v.replace(lambda e: isinstance(e, sp.Piecewise), cases)
    )
    return value if found is None else found


#: The comparison with zero that holds exactly when the parameter is positive,
#: negative, and zero, as the key flags say.
_SIGNED = {
    (True, False, False): lambda a: sp.StrictGreaterThan(a, 0),
    (False, True, False): lambda a: sp.StrictLessThan(a, 0),
    (True, True, False): lambda a: sp.Ne(a, 0),
    (True, False, True): lambda a: sp.GreaterThan(a, 0),
    (False, True, True): lambda a: sp.LessThan(a, 0),
    (False, False, True): lambda a: sp.Eq(a, 0),
    (True, True, True): lambda a: sp.true,
    (False, False, False): lambda a: sp.false,
}


def unresolved(head: sp.Basic, value: sp.Basic) -> bool:
    """Whether an integral's answer depends on an unknown sign."""
    if value == head or value.has(sp.Integral, sp.Limit, sp.zoo, sp.nan):
        return True
    return any(_zero_power(power) for power in value.atoms(sp.Pow)) or any(
        gamma.args[1] == 0 for gamma in value.atoms(sp.uppergamma)
    )


def _undecidedly_written(value: sp.Basic) -> bool:
    """Whether an answer has a power of zero, or an infinity or undefined value of
    unknown sign, so that a partly unevaluated one is better."""
    return value.has(sp.zoo, sp.nan) or any(
        _zero_power(power) for power in value.atoms(sp.Pow)
    )


def _zero_power(power: sp.Pow) -> bool:
    """Whether this is a power of zero, which is 0 or infinite depending on its
    exponent's sign."""
    return power.base == 0 and bool(power.exp.free_symbols)


def _thresholds(
    head: sp.Basic,
    value: sp.Basic,
    parameter: sp.Basic,
    variable: sp.Basic,
    bare: bool = True,
) -> list[sp.Basic]:
    """The quantities an integral's answer may depend on, each the parameter plus a
    number, most likely first. The parameter itself is the last, unless not `bare`.

    Those of one kind come in sympy's canonical order, not in the order a set happens
    to hold them in: the first threshold may be the only one split on."""
    candidates = [
        power.exp for power in sp.ordered(value.atoms(sp.Pow)) if _zero_power(power)
    ]
    candidates += [gamma.args[0] for gamma in sp.ordered(value.atoms(sp.uppergamma))]
    candidates += [
        relation.lhs - relation.rhs
        for relation in sp.ordered(value.atoms(Relational))
        if relation.free_symbols == {parameter}
    ]
    candidates += [
        power.exp + 1
        for power in sp.ordered(head.function.atoms(sp.Pow))
        if power.base == variable and power.exp.has(parameter)
    ]
    if bare:
        candidates.append(parameter)
    thresholds: list[sp.Basic] = []
    for candidate in candidates:
        try:
            polynomial = sp.Poly(candidate, parameter)
        except sp.PolynomialError:
            continue
        if polynomial.degree() != 1 or not all(
            c.is_Rational for c in polynomial.all_coeffs()
        ):
            continue
        threshold = sp.expand(candidate / polynomial.LC())
        if threshold not in thresholds:
            thresholds.append(threshold)
    return thresholds


def _on_each_side(
    head: sp.Basic, parameter: sp.Basic, threshold: sp.Basic, partial: bool = False
) -> sp.Basic | None:
    """The integral as one answer for every parameter value, combined from its answers
    where `threshold` (the parameter plus a number) is positive, negative and zero.

    If `partial`, a side without a clean answer is left as the unevaluated integral, as
    long as some side has one: `INT(t^(n + 1)/(1 - x), t, 0, x)` is `x^(n + 2)/((n +
    2)*(1 - x))` for `n > -2`, where for smaller `n` it diverges in a way that depends
    on `x`.
    """
    shift = threshold - parameter
    size = _SIZES.get((head, parameter, threshold))
    if size is None:
        if len(_SIZES) >= _SIZES_KEPT:
            _SIZES.clear()
        size = _SIZES[head, parameter, threshold] = sp.Dummy("p", positive=True)
    answers = []
    for point in (size - shift, -size - shift, -shift):
        answer = attempt(head, lambda h: indefinite.integral(h.subs(parameter, point)))
        if answer is None or not _clean(answer, size):
            if not partial:
                return None
            answer = None
        answers.append(answer)
    if answers == [None] * 3:
        return None
    above, below, at = answers
    if None in answers:
        upper = head if above is None else above.subs(size, threshold)
        lower = head if below is None else below.subs(size, -threshold)
        return _split_at(parameter, -shift, upper, lower, head if at is None else at)
    candidates = [
        above.subs(size, threshold),
        above.subs(size, sp.Abs(threshold)),
        sp.sign(threshold) * above.subs(size, sp.Abs(threshold)),
    ]
    for candidate in candidates:
        if agrees(candidate.subs(parameter, -size - shift), below) and agrees_at(
            candidate, parameter, -shift, at
        ):
            return candidate
    return _split_at(
        parameter, -shift, above.subs(size, threshold), below.subs(size, -threshold), at
    )


#: The positive dummy that stands for the distance of a parameter from a threshold in
#: `_on_each_side`, for each integral, parameter and threshold split on during this
#: command. An integral is split on one threshold both whole and, after a side had no
#: clean answer, with that side left standing; written with one dummy, the sides the
#: first split answered are remembered for the second (see `indefinite.integral`).
_SIZES: dict[tuple[sp.Basic, sp.Basic, sp.Basic], sp.Dummy] = {}
forgotten(_SIZES.clear)

#: The most dummies `_SIZES` keeps: a command of a program may split thousands of
#: integrals. A split asked again past them is computed again.
_SIZES_KEPT = 1000


def _split_at(
    parameter: sp.Basic,
    point: sp.Basic,
    upper: sp.Basic,
    lower: sp.Basic,
    at: sp.Basic,
) -> sp.Basic:
    """The case split of a value that is `upper` above the point, `lower` below it, and
    `at` there, with equal neighboring cases merged."""
    over = sp.StrictGreaterThan(parameter, point)
    under = sp.StrictLessThan(parameter, point)
    if upper == lower:
        return sp.Piecewise((upper, sp.Ne(parameter, point)), (at, True))
    if lower == at:
        return sp.Piecewise((upper, over), (at, True))
    if upper == at:
        return sp.Piecewise((lower, under), (at, True))
    return sp.Piecewise((upper, over), (lower, under), (at, True))


def _clean(answer: sp.Basic, size: sp.Basic) -> bool:
    """Whether an answer is fully evaluated, with an infinity or undefined value only
    as the whole answer, or as a whole case of a split on other parameters than the
    one `size` stands in for."""
    if answer is sp.nan:
        return True
    if isinstance(answer, sp.Piecewise):
        return all(
            not condition.has(size) and _clean(case, size)
            for case, condition in answer.args
        )
    if answer.has(sp.Integral, sp.Piecewise, sp.zoo, sp.nan, sp.uppergamma):
        return False
    if any(_zero_power(power) for power in answer.atoms(sp.Pow)):
        return False
    return answer in (sp.oo, -sp.oo) or not answer.has(sp.oo, -sp.oo)
