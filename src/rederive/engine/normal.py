"""Recursive collection of sums and quotients in worksheet variable order.

A real sign is a quadratic generator s with s² = 1. Its two coefficients
are collected before rectangular separation and variable ordering. This
prevents those operations from duplicating a sign at a jump. Unlike the
imaginary unit, this extension has zero divisors (see `zero_product`).

Choose the first variable in the support of a sum, including occurrences
inside calls. All generators depending on that variable index the rows.
For example, `x` and `SIN(x)` belong to one axis even when `x` first
appears through the reduction of `ABS(x)^2`. Terms on this axis share a
rational calculation. Where possible we cancel the gcd and divide out
the polynomial part. Coefficients and the entire constant row, including
terms independent of this axis from the start, use the remaining variables.

So `(x + 1)^9 + y` is a ninth-degree polynomial in `x` plus `y`, while `(y + 1)^9 + x`
is `x + (y + 1)^9`, the power being free of `x`. This is why `Manage Ordering`
changes Simplify's answers. The same choice keeps
`3*x*(2*y + 1)^2` in powers of `2*y + 1` rather than multiplied out in `y`.

Ordinary products retain their factors through cancellation. `2*x*(x - 3)^2`, `(x
+ 1)*(y + 1)` and `(x + 1)^2/y` are unchanged, and `(x^2 + 2*x*y + y^2)/(x^2 - y^2)`
becomes `(x + y)/(x - y)`, not `1 + 2*y/(x - y)`. This is what makes it a normal form
rather than a full expansion.

Two further rules shape a sum. If some term has a sum as a factor, a factor common to
all terms is taken outside: `2*(x^2 - y^2)^6 - (x^2 - y^2)^5*(2*x^2 - 3)` becomes
`(x^2 - y^2)^5*(3 - 2*y^2)`, while a sum of monomials keeps its terms. And a
denominator free of the generator (a coefficient's denominator) shared by two or more
terms puts the sum over it: `(x + 1)^2/y + z` is `(x^2 + 2*x + y*z + 1)/y`, while `x/y +
z` stays. A term over another denominator stays a term: `x/a + y/a + z/b` is `(x + y)/a +
z/b`.

For example, the rows of `LN(x)*(y + 1)^2 + LN(x)*z` have the same key
on the `x` axis. Their coefficient is collected on `y`, giving
`(y^2 + 2*y + z + 1)*LN(x)`.

`#i` is a quadratic generator with `#i^2 = -1`. We collect the two coefficients
of `A + #i*B` first and write each in normal form. For example, `(a +
#i*b)^2` is `a^2 - b^2 + 2*#i*a*b`. The policies above hold for it, with two exceptions:

* The factors that hold `#i` are multiplied together, and a denominator with it is
  rationalized: `(x + #i*y)*(x - #i*y)` is `x^2 + y^2`. A real factor stays a factor, as
  in any product: `x*(y + #i)`.
* Each part has its own denominator, shared or not: `1/(a + #i*b)` is `a/(a^2 + b^2) -
  #i*b/(a^2 + b^2)`. Only where a factor other than a rational number stands before the
  two parts are all over one line, `c*(a - #i*b)/(a^2 + b^2)`.

A sum typed with its two parts apart stays so, unless a common factor is taken out of it
as out of any sum: `(a + b)*x + #i*(a + b)` is `(a + b)*(x + #i)`. What multiplying out
would make too long to read stays a product, or a power (see `_MULTIPLIED_OUT`).

Collecting a sum in `#i` only uses `#i^2 = -1`, even when a coefficient can itself
be complex. Expanding a standalone product or power into rectangular form requires
real coefficients. So does inversion by the norm, even inside a sum. For example
`(a + #i*b)/(SQRT(x) + #i)` stays whole because the conjugate vanishes at `x = -1`.

A generator that stands under roots is written over the least of them, `t = x^(1/n)`,
of which `x` is the power `t^n` (see `roots.with_root_symbols`). A sum or quotient is then
a rational function of `t`, collected and cancelled as one of `x` is, so that roots behave
as the variable does: `(x - 1)/(x^(1/3) - 1)` is `x^(2/3) + x^(1/3) + 1` and `1/SQRT(x) +
1/x` is `(SQRT(x) + 1)/x`, while `SQRT(x)/(SQRT(x) + 1)` and `x^(1/3)*(1 - x^(2/3))` stay,
as `x/(x + 1)` and `x*(1 - x^2)` do. So are the other bases under roots in a quotient, as
its factors are cancelled: `((x + 1)^(1/3) - 1)/((x + 1)^(1/6) - 1)` is `(x + 1)^(1/6) +
1`. In a sum a root of a composite base d can also supply a relation t^n = d.
Terms whose exponents of d differ by integers share one coefficient, so a pole
can cancel without treating the whole sum as a polynomial in that root.

A square root `r` of `u` obeys `r^2 = u`. A sum holding it has a conjugate, and their
product, the norm, is free of the root (see `conjugates`). Seven choices write a quotient,
or a product, over roots, denominators and exponentials. Each step holds wherever the
quotient is defined, whatever the signs; two writings of one value may both stay.

1. A factor below the line crosses it, as its conjugate, when its norm is a number or is
   cancelled by what stands above: `y/(SQRT(x + 1) + SQRT(x))` is `y*(SQRT(x + 1) -
   SQRT(x))` and `(q^2 + 1)/(SQRT(q^2 + 2) - 1)` is `SQRT(q^2 + 2) + 1`.
2. A factor above the line crosses it when its norm is cancelled by what stands below:
   `(SQRT(q^2 + 2) + 1)/(q^2 + 1)` is `1/(SQRT(q^2 + 2) - 1)`.
3. Two factors on one side whose product is free of a root that both hold are multiplied
   out: `(SQRT(q^2 + 1) + q)^2*(SQRT(q^2 + 1) - q)` is `SQRT(q^2 + 1) + q`.
4. A sum above the line that a factor below divides is divided by it, as any common factor
   is cancelled; over a root the division comes out only with `r^2` written as `u`.
5. Any other quotient over roots stays: `(SQRT(u) - SQRT(v))/(SQRT(u) + SQRT(v))`.
6. A quotient is put over one line where a sum below it, or a power of a sum, has a
   denominator with a variable, and where a factor cancels one in a sum beside it:
   `1/(1 + 1/x)` is `x/(x + 1)`, `(1 + 1/x)^2` is `(x + 1)^2/x^2` and `x*(1/x + 1/y)` is
   `(x + y)/y`, while `(1/x + 1)/(y + 1)` stays. The rational content of a
   bracket belongs to the product, as in `(x - 1)*(y + 1)/2`. Layout can
   return a common denominator to the individual rows (see `factored`).
7. Exponentials of one base are powers of `#e^x` for each term `x` of their exponents, of
   which a negative one is a denominator below the line and a factor above it (see
   `exponentials`): `1/(1 + #e^(-x))` is `#e^x/(#e^x + 1)`, `(#e^(2*x) - 1)*#e^(-x)` is
   `#e^x - #e^(-x)`, and sums of them are multiplied out in a sum, and in a product where
   terms add up or cancel: `(#e^x - #e^(-x))*(#e^x + #e^(-x))` is `#e^(2*x) - #e^(-2*x)`.

A quotient in a sum is divided out only where the leading coefficient of its denominator,
without the factors common to all its coefficients, is a number: `x/(a*x + a) + y` is `y +
1/a - 1/(a*(x + 1))`, but `x/(a*x + 1) + y` stays, where `y + 1/a - 1/(a*(a*x + 1))` would
be undefined for `a = 0`.

The writer constructs parents from finished operands. Newly exposed coefficients
and factors can themselves need writing. A polynomial operation is optional and
bounded (see `coordinates`). A declined operation retains the factors it received.
Stability in a given view depends on recovering the same coordinates on input.

The normal form sees the roots, exponentials and signs it has arithmetic for.
All other calls have their arguments finished first and stay sealed (see
`sealing`). Within a polynomial operation every call, including an exponential or
a power to a symbolic exponent, is a generator (see `generators`). Its variables
rank it, but the operation cannot change its arguments. The equations needed by
that operation are supplied separately. Thus collecting about x sees ABS(x+1)
as one generator t with t² = (x+1)², and multiplying out a polynomial in t
cannot multiply out the argument of the absolute value.

A sum with piecewise factors can use one polynomial coefficient for each
product of SIGN, ABS and CHI calls. For real x, ABS(x) and SIGN(x) then
share the generator SIGN(x), so ABS(x) + SIGN(x) is (x + 1)*SIGN(x).

A number built from square roots is written by `surds`, as a sum: `1/(SQRT(5) - 1)` is
`SQRT(5)/4 + 1/4`. In a product all such numbers are one factor, `(SQRT(5) + 1)*x/4`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from itertools import combinations

import sympy as sp
from sympy.core.cache import cacheit
from sympy.core.function import AppliedUndef
from sympy.core.mul import _keep_coeff

from rederive.engine import factored, positivity, sealing
from rederive.engine.conjugates import conjugates, free_product
from rederive.engine.context import Branch, Context, Direction
from rederive.engine.enclosure import proved_sign
from rederive.engine.coordinates import (
    Calls, Coordinate, cofactors, collect, depends, exact_quotient, factors_reduced,
)
from rederive.engine.expanding import _BOUND
from rederive.engine.exponentials import (
    exponential_rows,
    exponential_generators,
    exponential_powers,
    exponentials_multiplied_in,
    exponentials_taken_out,
    exponentials_written,
    is_exponential,
    one_base,
    sums_multiplied,
)
from rederive.engine.generators import (
    Quadratic,
    common_factors,
    has_symbols,
    is_compound,
    is_kernel,
    multiplied_out,
    operands,
    over_common_denominator,
    with_kernel_symbols,
)
from rederive.engine.ordering import ORDER_LIST
from rederive.engine.reach import (
    POWER_DIGITS,
    digits,
    expanded_terms,
    expands_within_reach,
    operation_count,
)
from rederive.engine.roots import (
    Roots,
    field_degree,
    is_root,
    radicals,
    root_order,
    with_generators,
    with_root_symbols,
)
from rederive.engine.sealing import Sealed, kernel_of, variables
from rederive.engine.signs import folded_product, real_where_defined
from rederive.engine.surds import factors_with_surds, is_surd_number, surds_written
from rederive.engine.vectors import Vector, mapped

__all__ = [
    "arithmetic_in",
    "normal_form",
    "normal_form_in",
    "over_one_denominator",
    "zero_product",
]


def normal_form(
    expression: sp.Basic,
    order: Sequence[str] = ORDER_LIST,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
    whatever: bool = False,
    apart: bool = False,
) -> sp.Basic:
    """`expression` with every sum and quotient in it written in Derive's normal form.

    `order` is the session's variable order list, which decides each sum's generator.

    `finish` finishes the argument of a kernel before the kernel is sealed; without it,
    the argument is written in normal form.

    Rational scales belong to the coefficient rows. Sharing a numeric
    denominator is a layout choice for the completed scalar.

    `whatever` is Branch Any, under which a root takes a power out whatever the sign of
    its base (see `roots`).

    `apart` is Exponential Expand, under which a product of exponentials is not written
    as one: `#e^x*#e^y`, not `#e^(x + y)` (see `exponentials`).

    A failed rewrite is skipped. Polynomial operations check expansion size
    and coefficient growth in their formal coordinates before starting.
    """
    if finish is None:
        def finish(argument: sp.Basic) -> sp.Basic:
            return normal_form(argument, order, None, whatever, apart)

    writer = _Writer(tuple(order), finish, whatever, apart)
    return writer.finished(expression)


def normal_form_in(
    expression: sp.Basic,
    context: Context,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
) -> sp.Basic:
    """Normal form in the session's order, branch and exponential mode."""
    return normal_form(
        expression, context.order, finish,
        context.branch is Branch.ANY, context.exponential is Direction.EXPAND,
    )


def arithmetic_in(
    context: Context,
    prepare: Callable[[sp.Basic], sp.Basic] | None,
) -> _Writer:
    """One constructor for all presentations of a scalar region.

    A change of basis can introduce a new product or quotient. Keep
    the names and already constructed coefficients of the region.
    """
    return _Writer(
        tuple(context.order), prepare,
        context.branch is Branch.ANY, context.exponential is Direction.EXPAND,
    )


#: The kinds of kernel the normal form seals: all but roots, exponentials and absolute
#: values (see the module docstring).
_SEALED = sealing.KINDS - {sealing.ROOT, sealing.EXPONENTIAL, sealing.SIGN}


def over_one_denominator(expression: sp.Basic) -> sp.Basic:
    """`expression` over the least common denominator of its terms, with the factors it
    shares with the numerator cancelled.

    Only the top level is combined, and nothing is multiplied out: the denominator is
    the product of the powers of its terms' denominators, each power the highest that
    occurs, and the numerator is cancelled against it factor by factor (see
    `_cancelled`). So `1/(x*(x - 1)) + 1/(x^2*(x - 1))` is `(x + 1)/(x^2*(x - 1))`, and
    `(x + 1)/(x - 1) - 2/(x - 1)` is 1.

    Never raises; what can't be combined is returned as it is.
    """
    combined = _attempt(expression, over_common_denominator)
    if combined is None:
        return expression
    if not (isinstance(combined, sp.Expr) and combined.is_Mul and combined.is_commutative):
        return combined
    tops, bottoms = _fraction(combined)
    if all(bottom.is_Number for bottom in bottoms):
        return combined
    try:
        cancelled = _cancelled(tops, bottoms)
    except Exception:
        return combined
    if cancelled is None:
        return combined
    return sp.Mul(*cancelled[0]) / sp.Mul(*cancelled[1])


class _Writer:
    """One walk of the normal form, with a memo of what it has written.

    The memo is purely a cache, so a coefficient appearing in several places is
    written once. It is keyed by equality, and equal expressions need not be the same
    object (sympy does not intern its numbers), so an expression written as it is
    comes back as the very object asked about: a caller rebuilds an expression whose
    parts are not the ones it has, with evaluation, which decides `0 > 4`.
    """

    def __init__(
        self,
        order: tuple[str, ...],
        finish: Callable[[sp.Basic], sp.Basic] | None = None,
        whatever: bool = False,
        apart: bool = False,
    ) -> None:
        self.order = order
        self.apart = apart
        self.calls = Calls()
        self.seal = sealing.Seal(_SEALED, finish)
        self.roots = Roots(self.written, whatever)
        self.memo: dict[sp.Basic, sp.Basic | None] = {}
        #: What `separated` has found, asked of a term once for each sum around it.
        self.separations: dict[sp.Basic, _Separated | None] = {}

    def finished(self, expression: sp.Basic) -> sp.Basic:
        """`expression` written with its kernels sealed. Only clients with
        unfinished arguments supply a constructor to the seal."""
        hidden = self.seal.sealed(expression)
        answer = self.written(hidden)
        if (
            self.seal.finish is None and self.seal.kernels
            and isinstance(answer, sp.Expr) and answer.is_commutative
        ):
            # This is still a computational expression. The scalar
            # builder imports its final arithmetic after the choice of
            # basis and after restoring the logarithm coefficients.
            back = answer.xreplace(self.seal.kernels)
        else:
            back = self.seal.restored(answer, "the normal form")
        # The very object asked about, where nothing changed (see the class docstring).
        return expression if back == expression else back

    def written(self, expression: sp.Basic) -> sp.Basic:
        try:
            found = self.memo[expression]
        except (KeyError, TypeError):
            pass
        else:
            return expression if found is None else found
        answer = self._written(expression)
        if isinstance(answer, sp.Expr):
            answer = self.calls.intern(answer)
        try:
            self.memo[expression] = None if answer is expression else answer
        except TypeError:
            pass
        return answer

    def _written(self, expression: sp.Basic) -> sp.Basic:
        if isinstance(expression, Vector):
            entries = _attempt(expression, lambda v: mapped(v, self.written))
            return expression if entries is None else entries
        if not isinstance(expression, sp.Basic) or expression.is_Atom:
            return expression
        if not expression.args or isinstance(expression, _BOUND):
            # Don't reach into heads that bind their own variable: not all their
            # arguments are operands.
            return expression
        algebraic = isinstance(expression, sp.Expr) and bool(expression.is_commutative)
        if self.apart and algebraic and is_exponential(expression):
            split = exponentials_written(expression, True, self.written)
            if split.is_Mul:
                return self.written(split)
        if algebraic and expression.is_Add and expression.has(sp.sign):
            signed = _attempt(expression, self._signed)
            if signed is not None:
                return signed
        if algebraic and expression.has(sp.I):
            value = self.rectangular(expression)
            if value is not None:
                return value
        if algebraic and not has_symbols(expression) and not expression.has(*_BOUND):
            return self._number(expression)
        if algebraic and is_root(expression):
            return self.roots.root(*map(self.written, expression.args))
        parts = expression.args
        if algebraic and isinstance(expression, sp.Mul):
            parts = self._numbers_together(expression)
        factors = algebraic and isinstance(expression, sp.Mul)
        write = self._factor if factors else self.written
        arguments = [write(argument) for argument in parts]
        if algebraic and (
            isinstance(expression, (sp.Add, sp.Mul)) or _power_of_sum(expression)
        ):
            return self._step(expression.func(*arguments))
        if all(new is old for new, old in zip(arguments, expression.args)):
            return expression
        rebuilt = _attempt(arguments, lambda parts: expression.func(*parts))
        return expression if rebuilt is None else rebuilt

    def _factor(self, factor: sp.Basic) -> sp.Basic:
        """A factor of a product that is not written as real and imaginary part (see
        `rectangular`). Of a denominator only the sum is written: what becomes of the
        quotient depends on what stands above it."""
        reciprocal = _reciprocal_sum(factor) and bool(factor.free_symbols)
        if reciprocal or _stays_whole(factor):
            return sp.Pow(self.written(factor.base), factor.exp)
        return self.written(factor)

    def _numbers_together(self, product: sp.Mul) -> tuple[sp.Basic, ...]:
        """Give a closed coefficient the same arithmetic as a standalone number.

        In `(pi + 1)*(pi - 1)*x` the two sums form a single coefficient,
        so the constant writer can produce `pi^2 - 1`. Its choice also
        covers complex factors. Keep a rational multiplier separate
        because SymPy could distribute it into a sum.
        """
        factors = factors_with_surds(product.args)
        # A definite integral has no free variable, but it is no number to multiply
        # out, as in `_written`.
        numbers, others = sp.sift(
            factors,
            lambda f: f.is_number and not f.is_Rational and not f.has(*_BOUND),
            binary=True,
        )
        if len(numbers) < 2:
            return factors
        return (*sp.Mul.make_args(self.written(sp.Mul(*numbers))), *others)

    def _step(self, built: sp.Basic) -> sp.Basic:
        """A sum or product of written parts, written in turn.

        Dispatches on the built result, which may differ from the input: sympy turns a
        number times a sum into a sum.
        """
        if not (isinstance(built, sp.Expr) and built.is_commutative):
            return built
        if built.is_Add:
            rewrite = self._sum
        elif built.is_Mul or _power_of_sum(built):
            rewrite = self._product
        else:
            return built
        answer = _attempt(built, rewrite)
        return built if answer is None else answer

    def _number(self, number: sp.Expr) -> sp.Basic:
        """A number, its parts built from square roots written as `surds` writes them.

        Prefer an evaluated power. For other constants compare the
        costs of collecting, expanding and removing common content.
        """
        if number.is_Add and number.has(sp.asin, sp.acos, sp.atan):
            number = self.calls.complementary(number, self.written)
        number = surds_written(self.roots.written(number))
        if is_surd_number(number):
            return number
        value = _attempt(number, _arithmetic)
        if value is None:
            return number
        value = surds_written(self.roots.written(value))
        if _power_evaluated(number, value):
            return value
        # A sum of radicals can share an irrational factor. Consider
        # its content on the same footing as expanding the product.
        content = _content(number) if number.is_Add and not number.has(sp.Function) else number
        return min(
            number, value, content, _constants_divided(number), key=operation_count
        )

    # -- products -----------------------------------------------------------

    def _product(self, product: sp.Basic) -> sp.Basic:
        """A product, cancelled, and multiplied out only where conjugates or exponentials
        meet (see the module's docstring).

        Common factors of numerator and denominator are cancelled, so `(x^2 + 2*x*y +
        y^2)/(x^2 - y^2)` becomes `(x + y)/(x - y)`. The denominator keeps its original
        factors minus what cancelled: `1/((x^2 + y^2 + 6*y + 18)*(x^2 + y^2 - 6*y +
        18))` is not expanded into a quartic. A constant other than a number is a
        factor like any other: `(pi - pi*ERF(z))/pi` is `1 - ERF(z)`.
        """
        if not (product.is_Mul or _power_of_sum(product)):
            return product
        # An undecidable four-argument `IF` can put a truth value in a product; only
        # expressions have numerators.
        if not all(isinstance(factor, sp.Expr) for factor in product.args):
            return product
        if product.is_Mul and zero_product(product):
            return sp.S.Zero
        joined = self.roots.product(product)
        joined = exponentials_written(joined, self.apart, self.written)
        if joined != product:
            return self.written(joined)
        tops, bottoms = map(exponentials_taken_out, _fraction(product))
        cleared = _over_one_line(tops, bottoms)
        if cleared is not None:
            above, below = (list(map(self.written, side)) for side in cleared)
            if _denominators_in(above + below) < _denominators_in(tops + bottoms):
                return self.written(sp.Mul(*above, *(1 / part for part in below)))
        tops, bottoms = _constants_cancelled(tops, bottoms)
        tops, bottoms = _symbolic_quotient(tops, bottoms, self.written)
        if not all(bottom.is_Number for bottom in bottoms):
            cancelled = _cancelled(tops, bottoms)
            if cancelled is not None:
                # Factors left after cancelling a gcd are new and must be written.
                tops = [self._factor(factor) for factor in cancelled[0]]
                bottoms = [self._factor(factor) for factor in cancelled[1]]
        multiplied = exponentials_multiplied_in(tops)
        if multiplied is not None:
            return self.written(sp.Mul(*multiplied, *(1 / bottom for bottom in bottoms)))
        crossed = _conjugates_crossed(tops, bottoms)
        if crossed is not None:
            tops, bottoms = crossed
            return self.written(sp.Mul(*tops, *(1 / bottom for bottom in bottoms)))
        answer = _quotient(tops, bottoms)
        # A root or a cancellation can introduce a signed power in
        # this product. The solver also uses the writer on its own.
        if answer.has(sp.Abs, sp.sign):
            folded = folded_product(answer)
            if folded is not None:
                answer = folded
        # Cancelling the whole denominator can leave a number times a sum, which sympy
        # turns into a sum, so write it as one.
        if answer.is_Add:
            return self._step(answer)
        return answer

    # -- the imaginary unit ---------------------------------------------------

    def rectangular(self, expression: sp.Expr) -> sp.Basic | None:
        """`expression`, a sum, product or integer power holding `#i`, written about it
        (see the module's docstring), or None where it has no such form."""
        if not _over_unit(expression) or not expands_within_reach(expression):
            return None
        if expression.has(*_NOT_FINITE):
            return None
        written = _attempt(expression, self._about_unit)
        if written is None:
            return None
        return expression if written == expression else written

    def _about_unit(self, expression: sp.Expr) -> sp.Basic | None:
        """Write the rectangular part of a sum alongside any terms that couldn't
        be separated."""
        if expression.is_Add:
            whole, terms = [], []
            for term in expression.args:
                separable = not term.has(sp.I) or self.separated(term) is not None
                (terms if separable else whole).append(term)
            if not any(term.has(sp.I) for term in terms):
                return None
            value = self._join_written(self._parts(terms))
            return sp.Add(value, self.written(sp.Add(*whole))) if whole else value
        separated = self.separated(expression)
        if separated is None:
            return None
        tops, bottoms, parts = separated
        # A standalone product or power is worth expanding only when
        # the two coefficients really are its rectangular components.
        if not all(map(real_where_defined, (*tops, *bottoms, *parts))):
            return None
        factors = (*tops, *(1 / bottom for bottom in bottoms))
        if not expression.free_symbols:
            return self._step(self._number(sp.Mul(*factors, self._joined(parts))))
        # Cancelling the real multiplier decides which form to build.
        # With no real factor left above the line the two parts each
        # get their own quotient. Otherwise they form one numerator.
        # Keep a number out of a sum until all the factors are present.
        numbers, others = sp.sift(factors, lambda f: f.is_Rational, binary=True)
        scale = self.written(sp.Mul(*others))
        if all(top.is_Rational for top in _fraction(scale)[0]):
            scale *= sp.Mul(*numbers)
            scaled = Quadratic(scale * parts.constant, scale * parts.linear)
            return self._joined(scaled, original=expression)
        return self._product(sp.Mul(*numbers, scale, self._joined(parts)))

    def _joined(self, parts: Quadratic, original: sp.Expr | None = None) -> sp.Basic:
        return self._join_written(Quadratic(*map(self.written, parts)), original)

    def _join_written(self, parts: Quadratic, original: sp.Expr | None = None) -> sp.Basic:
        """A common bracket puts both coefficients over one denominator.

        Use the same primitive factors as the sum constructor. This also
        identifies `#e + 1` in the coefficient `-1 - #e`.
        """
        value = parts.constant + sp.I * parts.linear
        if not value.is_Add:
            return value
        rows = factored.read(value)
        if isinstance(rows, factored.Sum):
            grouped = factored.grouped(rows)
            if isinstance(grouped, factored.Term):
                # Factoring the scale back out of the two coefficients
                # can recover the very product we just separated.
                product = factored.expression(grouped)
                return original if product == original else self.written(product)
        return value

    def _parts(self, terms: Sequence[sp.Expr]) -> Quadratic:
        """Written coefficients of 1 and `#i` in a sum of separable terms."""
        real, imaginary = [], []
        for term in terms:
            separated = self.separated(term) if term.has(sp.I) else None
            if separated is None:
                real.append(term)
                continue
            tops, bottoms, parts = separated
            # In one product, or sympy would multiply a number into a sum beside it.
            scale = (*tops, *(1 / bottom for bottom in bottoms))
            real.append(sp.Mul(*scale, parts.constant))
            imaginary.append(sp.Mul(*scale, parts.linear))

        def component(terms: list[sp.Expr]) -> sp.Expr:
            total = sp.Add(*terms)
            result = self.written(total)
            # Collection can create a compound coefficient that exposes
            # a common factor across the remaining rows.
            if result != total and result.is_Add and any(map(is_compound, result.args)):
                if (generator := self._main(result)) is not None:
                    common = self._common_factor(result, generator)
                    if common is not None:
                        return common
            return result

        return Quadratic(component(real), component(imaginary))

    def separated(self, expression: sp.Expr) -> _Separated | None:
        """Scalar factors and a pair of coefficients modulo `t^2 + 1`,
        evaluated at `t = #i`. A coefficient can itself be complex.
        Only inversion by the conjugate needs a proof of reality.
        """
        if expression not in self.separations:
            self.separations[expression] = self._separated(expression)
        return self.separations[expression]

    def _separated(self, expression: sp.Expr) -> _Separated | None:
        if not expression.has(sp.I):
            # A closed radical can contribute an imaginary unit to
            # the product even when its radicand is real.
            if is_root(expression) and expression.is_number:
                written = self.written(expression)
                if written.has(sp.I):
                    return self.separated(written)
            return *_fraction(expression), Quadratic(sp.S.One, sp.S.Zero)
        if expression is sp.I:
            return [], [], Quadratic(sp.S.Zero, sp.S.One)
        if expression.is_Add:
            if any(self.separated(term) is None for term in expression.args):
                return None
            return [], [], self._parts(expression.args)
        if expression.is_Mul:
            tops, bottoms, value = [], [], Quadratic(sp.S.One, sp.S.Zero)
            for factor in expression.args:
                cleared = _over_the_line(self.separated(factor))
                if cleared is None:
                    return None
                above, below, parts = cleared
                tops += above
                bottoms += below
                product = value.times(parts, sp.S.NegativeOne)
                if value.linear != 0 and parts.linear != 0:
                    # Measure the collected coefficients. Many products
                    # of terms can contribute to one power of a variable.
                    if not all(map(expands_within_reach, product)):
                        return None
                    product = Quadratic(*map(self.written, product))
                    if sum(expanded_terms(c) for c in product if c != 0) > _MULTIPLIED_OUT:
                        return None
                value = product
            return tops, bottoms, value
        if isinstance(expression, sp.Pow) and expression.exp.is_Integer:
            base, exponent = expression.base, int(expression.exp)
            if abs(exponent) > 1 and base.is_number:
                # A number's power is a number, however many terms it is multiplied out
                # from.
                base = _arithmetic(base ** abs(exponent))
                if base is None or digits(base) > POWER_DIGITS or _over_power(base):
                    return None
                exponent = 1 if exponent > 0 else -1
            separated = self.separated(base)
            if separated is None or exponent == 1:
                return separated
            cleared = _over_the_line(separated)
            return None if cleared is None else self._raised(cleared, exponent)
        return None

    def _raised(self, separated: _Separated, exponent: int) -> _Separated | None:
        """An integer power of a separated value, a negative one by the conjugate: `1/(p
        + #i*q)` is `(p - #i*q)/(p^2 + q^2)`. A factor common to `p` and `q` is taken out
        first, or it would stand squared below the line."""
        tops, bottoms, parts = separated
        # A complex coefficient can make the conjugate zero when
        # the original is nonzero, as in 1/(SQRT(x) + #i) at x = -1.
        if exponent < 0 and not all(map(real_where_defined, parts)):
            return None
        real, imaginary = parts
        times = abs(exponent)
        if times >= _MULTIPLIED_OUT:
            return None
        if real == 0:
            tops, imaginary = [*tops, imaginary], sp.S.One
        elif exponent < 0 and imaginary != 0:
            split = cofactors(real, imaginary)
            if split is not None and not split[0].is_number:
                common, real, imaginary = split
                tops = [*tops, common]
        parts = Quadratic(real, imaginary)
        if exponent < 0:
            tops, bottoms = bottoms, tops
            norm = parts.norm(sp.S.NegativeOne)
            if expanded_terms(norm) > _MULTIPLIED_OUT:
                return None
            norm = self.written(norm)
            if norm != 1:
                bottoms = [*bottoms, norm]
            parts = parts.conjugate()
        value = parts.raised(times, sp.S.NegativeOne, _MULTIPLIED_OUT)
        if value is None:
            return None
        return [t**times for t in tops], [b**times for b in bottoms], value

    # -- sums ---------------------------------------------------------------

    def _signed(self, total: sp.Add) -> sp.Basic | None:
        """A real sign indexes two rows before any other axis.

        For s = SIGN(u) the worksheet has s² = 1, including the two
        possible signs at zero. Thus ABS(u) = u*s. A factor such as
        (1+s) contributes to both rows. Separating first on x or #i
        could duplicate s, introducing independent choices at zero.
        Each coefficient uses strictly fewer visible signs.
        """
        signs = {
            f for term in total.args for f in sp.Mul.make_args(term)
            if isinstance(f, sp.sign) and real_where_defined(f.args[0])
            and not f.args[0].has(sp.AccumBounds)
        }
        if not signs or not expands_within_reach(total):
            return None

        def order(s):
            axis = self._main(s)
            return self._rank(axis.name if axis is not None else ""), sp.default_sort_key(s)

        sign = min(signs, key=order)
        parts = _sign_parts(total, sign)
        if parts is None:
            return None
        # Construct the coefficient before attaching its sign. It may
        # itself have a sign axis, even across a rectangular pair.
        term = self.written(sign * self.written(parts.linear))
        if not term.has(sign):
            # As for any eliminated generator, a surviving term such
            # as x*SIGN(x) = ABS(x) joins the constant coefficient.
            return self.written(parts.constant + term)
        return self.written(parts.constant) + term

    def _piecewise(self, total: sp.Add) -> sp.Basic:
        """Group powers of ABS and interval indicators exposed by collection."""
        if not total.has(sp.sign, sp.Abs, Sealed, AppliedUndef):
            return total
        if total.has(sp.sign):
            signed = _attempt(total, self._signed)
            if signed is not None:
                return signed
        groups, others = {}, []
        for term in total.args:
            pieces, coefficient = [], []
            for factor in sp.Mul.make_args(term):
                base = factor.base if factor.is_Pow and factor.exp.is_Integer else factor
                if _piecewise_kernel(base):
                    pieces.append(factor)
                else:
                    coefficient.append(factor)
            if pieces:
                groups.setdefault(sp.Mul(*pieces), []).append(sp.Mul(*coefficient))
            else:
                others.append(term)
        for kernel, rows in groups.items():
            value = sp.Add(*rows) * kernel
            others.append(value if len(rows) == 1 else self.written(value))
        return sp.Add(*others)

    def _sum(self, total: sp.Basic) -> sp.Basic:
        """Preserve any common compound factor before collecting the sum.

        The remaining terms are rows in the main generator. The scalar
        constructors combine the resulting coefficients and generators.
        """
        if not total.is_Add:
            return total
        total = self.calls.complementary(total, self.written)
        if not total.is_Add:
            return total
        generator = self._main(total)
        if generator is None:
            return total
        common = self._common_factor(total, generator)
        if common is not None:
            return common
        answer = self._about(total, generator)
        # Expanding an auxiliary sum into more terms does not collect
        # any rows. Preserve its factors (especially powers of LN(6))
        # until the owner of the coordinates writes them.
        if isinstance(generator, Coordinate) and answer.is_Add and len(answer.args) > len(total.args):
            return total
        # Collection can remove a parameter and leave just one
        # exponential axis. Combine its poles before spelling any rows.
        if answer.is_Add:
            answer = exponential_rows(answer, _quotient)
        return self._piecewise(answer) if answer.is_Add else answer

    def _about(self, total: sp.Add, generator: sp.Basic) -> sp.Basic:
        """`total` as a rational function of `generator`, or of its root where it stands
        under roots, the rest about the next."""
        holding, free = sp.sift(total.args, lambda t: depends(t, generator), binary=True)
        order = root_order(sp.Add(*holding), generator)
        written = collect(holding, generator, order, self.written)
        if written is None:
            # Not a rational function of the generator (`1/SQRT(x + 1) + 1/x`, `(x + 1)^n
            # + y`), or too large to multiply out: keep the terms holding it as is.
            return self._shared(sp.Add(*holding, self.written(sp.Add(*free))))
        terms, constant = written
        # Collect the entire constant coefficient on the remaining axes.
        terms.append(self.written(sp.Add(constant, *free)))
        return self._shared(sp.Add(*terms))

    def _common_factor(self, total: sp.Add, generator: sp.Basic) -> sp.Basic | None:
        """A sum of compound products with a factor in common, written with it outside.

        `2*(x^2 - y^2)^6 - (x^2 - y^2)^5*(2*x^2 - 3)` becomes `(x^2 - y^2)^5*(3 -
        2*y^2)`, as in Derive, rather than a degree-twelve polynomial in `x`. A factor
        is common if every term has it, with the lowest power shared, or a power to a
        symbolic exponent as it is: `x*(a + b)^n + y*(a + b)^n` is `(x + y)*(a + b)^n`.

        Exponentials can always come out. A common piecewise kernel
        has just one coefficient, even if it is not polynomial. This
        keeps `x - pi*FLOOR(x/pi)` together beside `SIGN(SIN(x))`.
        Other factors come out only if some term has a sum as a factor.
        Extracting a common factor from a sum
        of monomials is factoring, Factor's job: `x^2 + 2*x`, `2*x + 2*y` and `y*x^2 +
        2*y*x + 2*y` are left alone.

        Ordinary kernels on the current axis index rows even when a
        bracket is present. For example, `x^2 + 2*x*(a + 1)^10` keeps
        both powers of x. The piecewise and exponential columns above
        carry their own coefficients.
        """
        compound = any(map(is_compound, total.args))
        factors, rest = common_factors(
            total,
            lambda b: _piecewise_kernel(b) or is_exponential(b, finite=False)
            or compound and (not is_kernel(b) or not depends(b, generator)),
        )
        if not factors:
            return None
        return self._step(sp.Mul(*factors, self.written(rest)))

    def _shared(self, total: sp.Basic) -> sp.Basic:
        """A sum whose terms share a coefficient's denominator, written over it.

        So `(x + 1)^2/y + z` becomes `(x^2 + 2*x + y*z + 1)/y` (three terms over `y`),
        while `x/y + z` stays (only one). A term over a denominator that doesn't divide
        the shared one stays a term: `x/a + y/a + z/b` is `(x + y)/a + z/b`. Two terms
        suffice: `(u - v)/h*(x - a) + w` becomes `(x*(u - v) - a*(u - v) + h*w)/h`.

        A pole in the generator can gather only terms with that same
        denominator. Other terms have already had their rational division.
        The coordinates of one coefficient can share a symbolic
        denominator with other fractions in the same variable. Their
        number alone cannot bring a polynomial term under it, so
        splitting LN(2*x) in x/2 + LN(2*x)/a cannot move x/2.
        Rational denominators stay with their terms.
        A repeated constant such as pi can gather its own numerators,
        without drawing unrelated terms into the fraction.
        """
        if not total.is_Add:
            return total
        generator = self._main(total)
        carried = []
        seen: dict[sp.Basic, list[sp.Expr]] = {}
        for term in total.args:
            if not isinstance(term, sp.Expr):
                return total
            carried.append(_carried(term))
            denominator = carried[-1][1]
            if denominator.is_Rational:
                continue
            seen.setdefault(denominator, []).append(term)
        # Keep the exact multipliers that proved divisibility. Clearing
        # fractions by a product and cancelling it again would lose
        # the evidence that a denominator was a power of another one.
        best = {}
        for shared, terms in seen.items():
            if len(terms) < 2:
                continue
            same_only = (
                generator is not None and depends(shared, generator)
                or not variables(shared)
            )
            row = bool(shared.free_symbols) and Coordinate.one_row(terms)
            scales = {shared: sp.S.One}
            selected = {}
            for index, (_, d) in enumerate(carried):
                if d not in scales and not same_only and not (row and d.is_number):
                    scales[d] = _multiplier(d, shared)
                if scales.get(d) is not None:
                    selected[index] = scales[d]
            if len(selected) > len(best):
                best, denominator = selected, shared
        if not best:
            return total
        apart = [term for i, term in enumerate(total.args) if i not in best]
        tops = []
        for i, multiplier in best.items():
            top, d = carried[i]
            tops.append(top * multiplier)
            if denominator.is_Add and (power := d * multiplier).is_Pow:
                denominator = power
        combined = self._over_denominator(sp.Add(*tops), denominator)
        return self._shared(sp.Add(combined, *apart)) if apart else combined

    def _over_denominator(self, numerator: sp.Expr, denominator: sp.Expr) -> sp.Basic:
        """A sum of scaled numerators over the shared denominator.

        Division uses rational coefficients. Clear the scalars left by
        that division, so (x + y + 2*z/3)/2 is (3*x + 3*y + 2*z)/6.
        """
        numerator, scale = _divided_apart(over_common_denominator(numerator))
        denominator *= scale
        numerator = self.written(numerator)
        if not denominator.free_symbols and numerator.is_Add:
            return _keep_coeff(1 / denominator, numerator)
        # A newly assembled quotient has the same cancellations and
        # conjugates as one supplied by the user.
        return self._product(numerator / denominator)

    def _main(self, total: sp.Basic) -> sp.Basic | None:
        """Choose the first variable in the support of the region.

        A column is indexed by the powers of *all* generators that
        depend on that variable. Choosing a particular call when the
        variable is absent as a factor gives an unstable order. For
        example the relation ABS(x-1)^2 = (x-1)^2 can expose x in a
        polynomial in ABS(x-1) and SIN(x). Both calls must already
        share the x axis before reducing that relation.
        """
        names = [s for s in variables(total) if type(s) is sp.Symbol]
        if names:
            return min(names, key=lambda s: self._rank(s.name))
        # A formal coordinate can stand for a closed number.
        return min(total.atoms(Coordinate), key=lambda c: str(c.kernel), default=None)

    def _rank(self, name: str) -> tuple[int, str]:
        if name in self.order:
            return self.order.index(name), ""
        return len(self.order), name


def zero_product(product: sp.Mul) -> bool:
    """Prove that a product vanishes on both branches of a real sign.

    In the algebra s² = 1, evaluation at s = ±1 gives two ordinary
    products. Each is zero if any one factor vanishes. Multiplicity
    does not matter. Testing the factors separately avoids expanding
    the product, even for (ABS(x)-x)^1000 * (ABS(x)+x).
    """
    if not product.has(sp.Abs, sp.sign):
        return False
    factors = {}
    for factor in product.args:
        if factor.is_Pow and factor.exp.is_Integer and factor.exp > 0:
            factor = factor.base
        if not factor.is_Add or not expands_within_reach(factor):
            continue
        for node in operands([factor], rational=True):
            if isinstance(node, (sp.Abs, sp.sign)):
                factors.setdefault(node.args[0], {})[factor] = None
    for argument, rows in factors.items():
        if len(rows) < 2 or not real_where_defined(argument) or argument.has(sp.AccumBounds):
            continue
        sign = sp.sign(argument, evaluate=False)
        positive = negative = False
        for factor in rows:
            parts = _sign_parts(factor, sign)
            if parts is not None:
                positive |= parts.constant + parts.linear == 0
                negative |= parts.constant - parts.linear == 0
                if positive and negative:
                    return True
    return False


def _sign_parts(value: sp.Expr, sign: sp.sign) -> Quadratic | None:
    """Collect A + B*s in the polynomial algebra. Its zero divisors
    preclude division. Never reach through a call or nonintegral power.
    """
    if value == sign:
        return Quadratic(sp.S.Zero, sp.S.One)
    if isinstance(value, sp.Abs) and value.args == sign.args:
        return Quadratic(sp.S.Zero, sign.args[0])
    if not value.has(sign, sp.Abs):
        return Quadratic(value, sp.S.Zero)
    if value.is_Pow:
        if not value.exp.is_Integer or value.exp < 0:
            return None if value.has(sign) else Quadratic(value, sp.S.Zero)
        base = _sign_parts(value.base, sign)
        if base is None:
            return None
        if not base.linear and base.constant == value.base:
            return Quadratic(value, sp.S.Zero)
        return base.raised(int(value.exp), sp.S.One, _MULTIPLIED_OUT)
    if not (value.is_Add or value.is_Mul):
        return Quadratic(value, sp.S.Zero)
    parts = [_sign_parts(a, sign) for a in value.args]
    if None in parts:
        return None
    if value.is_Add:
        return Quadratic(*(sp.Add(*row) for row in zip(*parts)))
    result = Quadratic(sp.S.One, sp.S.Zero)
    for part in parts:
        result = result.times(part, sp.S.One)
    return result


def _piecewise_kernel(base: sp.Basic) -> bool:
    """A sign, absolute value or standing interval indicator."""
    call = kernel_of(base)
    if isinstance(call, (sp.sign, sp.Abs)):
        return not call.args[0].is_number
    return isinstance(call, AppliedUndef) and call.func.__name__ == "CHI"


# -- the imaginary unit ----------------------------------------------------------

#: Factors above and below the line, and the two coefficients over t² = -1.
#: A scalar here is free of explicit #i, possibly complex.
_Separated = tuple[list[sp.Expr], list[sp.Expr], Quadratic]


#: What is no number, whose parts would not add up: `inf + #i` is not `inf`.
_NOT_FINITE = (sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan, sp.AccumBounds)


def _over_unit(expression: sp.Basic) -> bool:
    """Whether `expression` is a sum, product or integer power that holds `#i` other than
    inside a root, an exponential or an absolute value."""
    return any(node is sp.I for node in operands([expression], rational=True))


def _stays_whole(factor: sp.Basic) -> bool:
    """Whether `factor`, of a product that has no real and imaginary part, is a power of a
    sum with `#i` and a variable: such a product is left whole, and only the sum is
    written."""
    return factor.is_Pow and _over_unit(factor) and bool(factor.free_symbols)


#: The most terms the factors with `#i` of a product, or a power, are multiplied out to,
#: and the denominator a quotient is rationalized with. About as many as can still be
#: read: a longer product stays one, and `(x + #i)^100` a power.
_MULTIPLIED_OUT = 50


def _over_power(number: sp.Expr) -> bool:
    """Whether `#i` stands under a power in `number`."""
    return any(_over_unit(power) for power in number.atoms(sp.Pow))


def _over_the_line(separated: _Separated | None) -> _Separated | None:
    """Clear the two parts over their lcm, or decline an oversized calculation."""
    if separated is None:
        return None
    tops, bottoms, parts = separated
    (a, d), (b, e) = (sp.fraction(over_common_denominator(c)) for c in parts)
    if d == e == 1:
        return separated
    if d.is_Integer and e.is_Integer:
        common = sp.igcd(d, e)
        left, right = d / common, e / common
    else:
        split = cofactors(d, e)
        if split is None:
            return None
        _, left, right = split
    # d*right = e*left. Preserve the factors of d when the gcd is one.
    factors = sp.Mul.make_args(d * right)
    return tops, [*bottoms, *factors], Quadratic(a * right, b * left)


def _fraction(product: sp.Expr) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """A product's numerator and denominator factors, as lists.

    Kept as lists because sympy distributes a number over a sum when multiplying: the
    numerator of `2*(a + b)/(n + 1)` built alone would be `2*a + 2*b`. A reciprocal
    exponential is a factor above the line, where sympy takes it for a denominator.
    """
    tops, bottoms = [], []
    for factor in sp.Mul.make_args(product):
        top, bottom = (factor, 1) if is_exponential(factor) else sp.fraction(factor)
        if top != 1:
            tops.append(top)
        if bottom != 1:
            bottoms.append(bottom)
    return tops, bottoms


def _cancelled(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]] | None:
    """The numerator and denominator factors with common factors cancelled, or None.

    Cancelling factor by factor keeps the rest in shape: `(x + 1)^3*(x + 2)/(x + 1)` is
    `(x + 1)^2*(x + 2)`, not a cubic. A partly cancelled factor is replaced by what
    remains. None if nothing cancels.

    The factors are taken as polynomials in the roots of what stands under roots in them
    (see `with_root_symbols`): over `t = x^(1/3)`, `(x - 1)/(x^(1/3) - 1)` is `(t^3 -
    1)/(t - 1)`, which is `x^(2/3) + x^(1/3) + 1`. A number under a root is then a number
    of the field the gcd works over: `(x - 2)/(SQRT(x) - SQRT(2))` is `SQRT(x) +
    SQRT(2)`.

    Factors too large to expand are skipped, since gcd works on the expanded
    polynomial: `(v + w + x + y + z)^60/q` would be six hundred thousand terms.
    """
    factors, back = with_generators([*tops, *bottoms])
    above, below, back = exponential_generators(
        factors[: len(tops)], factors[len(tops) :], back
    )
    highs = [list(factor.as_base_exp()) for factor in above]
    lows = [list(factor.as_base_exp()) for factor in below]
    changed = False
    for low in lows:
        if not _cancellable(low):
            continue
        for high in highs:
            if not (low[1] > 0 and _cancellable(high)):
                continue
            bases = high[0], low[0]
            reduced = factors_reduced(*bases, _field(bases))
            if reduced is None:
                continue
            shared = min(high[1], low[1])
            for side, sides, rest in ((high, highs, reduced[0]), (low, lows, reduced[1])):
                side[1] -= shared
                if rest != 1:
                    sides.append([rest, shared])
            changed = True
    if not changed:
        return None
    above, below = _powers(highs), _powers(lows)
    if not back:
        return above, below
    tops = [f.xreplace(back) for f in above]
    bottoms = []
    for factor in below:
        restored = factor.xreplace(back)
        # Clear the monomial used for a Laurent polynomial back to a
        # reciprocal exponential above the line, as in _fraction.
        if is_exponential(restored):
            tops.append(1 / restored)
        else:
            bottoms.append(restored)
    return tops, bottoms


#: The most numeric roots a gcd is taken over the field of, and the largest degree of that
#: field: two cube roots, or a square root and a sixth root. Over `2^(1/7)` and `3^(1/8)`,
#: of degree 56, the gcd of two short sums takes seconds.
_SURDS = 2
_FIELD_DEGREE = 12


def _field(factors: Sequence[sp.Expr]) -> tuple[sp.Expr, ...]:
    """Numeric generators to adjoin to QQ for cancellation, subject to a degree cap."""
    surds = {
        power
        for factor in factors
        for power in factor.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer and power.is_number
    }
    imaginary = (sp.I,) if any(f.has(sp.I) for f in factors) else ()
    if not 0 < len(surds) <= _SURDS or not all(
        surd.base.is_Rational and surd.base.is_positive for surd in surds
    ):
        return imaginary
    if field_degree(surds) * (2 if imaginary else 1) > _FIELD_DEGREE:
        return imaginary
    return (*imaginary, *sp.ordered(surds))


def _symbolic_quotient(
    tops: list[sp.Expr], bottoms: list[sp.Expr], write: Callable = lambda v: v,
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Translate a sum's exponents by a single factor of the denominator.

    A symbolic denominator can go into a sum if it cancels one term's
    power entirely. Otherwise remove just the common positive power,
    keeping the residual denominator intact. Polynomial powers are
    handled by the gcd.
    """
    above, below = list(tops), []
    for bottom in bottoms:
        base, power = bottom.as_base_exp()
        if not base.is_Symbol:
            below.append(bottom)
            continue
        for i, top in enumerate(above):
            if not top.is_Add:
                continue
            orders = [t.as_powers_dict().get(base, sp.S.Zero) for t in top.args]
            if power.is_Number and all(e.is_Number for e in orders):
                continue
            if not power.is_Number and any(_exponent(e - power) == 0 for e in orders):
                shift = power
            else:
                shift = _least([*orders, power])
                if shift is None or not shift.is_positive:
                    continue
            shifted = []
            for term, order in zip(top.args, orders):
                rest = [f for f in sp.Mul.make_args(term) if f.as_base_exp()[0] != base]
                shifted.append(sp.Mul(*rest, base**_exponent(order - shift)))
            above[i] = write(sp.Add(*shifted))
            power = _exponent(power - shift)
            if power == 0:
                break
        if power != 0:
            below.append(base**power)
    return above, below


# -- conjugates --------------------------------------------------------------------


def _conjugates_crossed(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]] | None:
    """The factors of a quotient after one step with a conjugate (see the module's
    docstring), or None where there is none to take: two conjugates on one side of the
    line multiplied, a factor taken across the line, or one that divides a sum above it
    cancelled. What the terms of a sum above the line have in common is a factor of its
    own, as `_quotient` writes it."""
    if any(bottom.free_symbols for bottom in bottoms):
        tops = [part for top in tops for part in sp.Mul.make_args(_content(top))]
    above = _conjugates_multiplied(tops)
    if above is not None:
        return above, bottoms
    below = _conjugates_multiplied(bottoms)
    if below is not None:
        return tops, below
    for place, bottom in enumerate(bottoms):
        rest = bottoms[:place] + bottoms[place + 1 :]
        for base, times, conjugate, norm in _conjugate_powers(bottom):
            crossing = conjugate**times
            left = [*rest, bottom / base**times]
            if norm.is_number:
                if proved_sign(norm) is not None:
                    return [*tops, crossing], [*left, norm**times]
                continue
            found = _cancelled_by(norm**times, tops)
            if found is not None:
                return [*found, crossing], left
            for index, top in enumerate(tops):
                divided = _divided_over_roots(top, base, conjugate, norm)
                if divided is not None:
                    others = tops[:index] + tops[index + 1 :]
                    return [*others, divided], [*rest, bottom / base]
    for place, top in enumerate(tops):
        if top.has(sp.I):
            # The imaginary unit does not go below the line.
            continue
        for base, times, conjugate, norm in _conjugate_powers(top):
            if norm.is_number:
                continue
            found = _cancelled_by(norm**times, bottoms)
            if found is not None:
                others = tops[:place] + tops[place + 1 :]
                return [*others, top / base**times], [*found, conjugate**times]
    return None


def _conjugate_powers(
    factor: sp.Expr,
) -> Iterator[tuple[sp.Expr, sp.Integer, sp.Expr, sp.Expr]]:
    """The base of a factor, a power of a sum over square roots, with a power of it to
    take across the line, all of it and then one, and the conjugate and the norm of the
    base over each root."""
    base, power = factor.as_base_exp()
    if not (base.free_symbols and power.is_Integer and power > 0):
        return
    for conjugate, norm in conjugates(base):
        for times in sorted({power, sp.S.One}, reverse=True):
            yield base, times, conjugate, norm


def _cancelled_by(norm: sp.Expr, factors: list[sp.Expr]) -> list[sp.Expr] | None:
    """`factors`, on the other side of the line, after they cancel all of `norm` but a
    number, or None where they don't."""
    found = _cancelled(factors, [norm])
    if found is None or any(left.free_symbols for left in found[1]):
        return None
    return [*found[0], *(1 / left for left in found[1])]


def _divided_over_roots(
    top: sp.Expr, base: sp.Expr, conjugate: sp.Expr, norm: sp.Expr
) -> sp.Expr | None:
    """`top`, a sum, divided by the sum `base`, where that leaves no denominator, or None:
    the norm of `base` then divides `top` times the conjugate. Multiplied back, the
    quotient is `top`, so it is the value of `top/base` wherever that is defined."""
    if not top.is_Add or not radicals(top):
        return None
    if expanded_terms(top) * expanded_terms(conjugate) > _DIVIDED_TERMS:
        return None
    parts, back = with_generators([multiplied_out(top * conjugate), norm])
    reduced = exact_quotient(*parts, _field(parts))
    if reduced is None:
        return None
    quotient = multiplied_out(reduced.xreplace(back))
    return quotient if multiplied_out(quotient * base - top) == 0 else None


#: The most terms a sum times a conjugate may have, multiplied out, before terms are
#: collected, for the sum to be divided over the root.
_DIVIDED_TERMS = 200


def _conjugates_multiplied(factors: list[sp.Expr]) -> list[sp.Expr] | None:
    """`factors` with two sums multiplied out where their product is free of a root that
    both hold, or None where no two are such.

    `(SQRT(x + 1) - SQRT(x))*(SQRT(x + 1) + SQRT(x))` is 1 and `(SQRT(a) + 1)^2*(SQRT(a)
    - 1)` is `(SQRT(a) + 1)*(a - 1)`. This holds wherever the factors are defined; sums
    in a fractional power are multiplied where they are positive: `SQRT(SQRT(x^2 + 1) +
    x)*SQRT(SQRT(x^2 + 1) - x)` is 1. A product of sums without roots, `(x - 1)*(x + 1)`,
    stays, but for sums of exponentials (see `exponentials.sums_multiplied`).
    """
    powers = [factor.as_base_exp() for factor in factors]
    sums = [
        place
        for place, (base, power) in enumerate(powers)
        if base.is_Add and power.is_Rational and power > 0
    ]
    for i, j in combinations(sums, 2):
        (first, power), (second, other) = powers[i], powers[j]
        if not (power.is_Integer and other.is_Integer) and not (
            positivity.positive(first) and positivity.positive(second)
        ):
            continue
        product = free_product(first, second)
        if product is None:
            product = sums_multiplied(first, second)
        if product is None or product == 0:
            continue
        shared = min(power, other)
        rest = [factor for place, factor in enumerate(factors) if place not in (i, j)]
        return [
            *rest,
            product**shared,
            first ** (power - shared),
            second ** (other - shared),
        ]
    return None


# -- denominators under the line ---------------------------------------------------


#: A denominator: the power of each base in it. An exponential counts by the terms of its
#: exponent, so `#e^(2*x + y)` is `#e^x` twice and `#e^y` once.
_Denominator = dict[tuple[sp.Expr, sp.Expr | None], sp.Rational]


def _over_one_line(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]] | None:
    """The factors of a quotient with each sum above and below the line put over its
    denominator, or None. That is done where a sum below has a denominator with a
    variable, where a sum above that is raised to a power does, and where a factor beside
    a sum above cancels some of its denominator: `(1/x + 1)/(1/y + 1)` is `y*(x + 1)/(x*(y
    + 1))`, `(1/x + 1)^2` is `(x + 1)^2/x^2` and `x*(1/x + 1/y)` is `(x + y)/y`, while
    `(1/x + 1)/(y + 1)` stays.

    A reciprocal exponential above the line is a denominator only for a factor beside it
    or a sum below to cancel: `(#e^(-y) + 1/x)/(1/x + 1)` is `(x*#e^(-y) + 1)/(x + 1)`."""
    sums = [
        (base, power) if base.is_Add and power.is_Integer else (factor, sp.S.One)
        for factor in (*tops, *bottoms)
        for base, power in [factor.as_base_exp()]
    ]
    own = [_denominator(base) if base.is_Add else {} for base, _ in sums]
    below = {key for denominator in own[len(tops) :] for key in denominator}
    shared = list(own)
    needed = bool(below)
    for place, denominator in enumerate(own[: len(tops)]):
        if not denominator:
            continue
        beside = [
            _over(base, own[other])
            for other, (base, _) in enumerate(sums[: len(tops)])
            if other != place
        ]
        plain = {key: power for key, power in denominator.items() if key[1] is None}
        exponentials = {
            key: power
            for key, power in denominator.items()
            if key not in plain
            and (key in below or any(exponential_powers(b).get(key, 0) > 0 for b in beside))
        }
        shared[place] = plain | exponentials
        needed = needed or bool(exponentials)
        if plain and not needed:
            needed = sums[place][1] > 1 or any(
                _cancelled([numerator], _product_of(plain)) is not None
                for numerator in beside
            )
    if not needed:
        return None
    sides: tuple[list[sp.Expr], list[sp.Expr]] = ([], [])
    for place, ((base, power), denominator) in enumerate(zip(sums, shared)):
        side = int(place >= len(tops))
        sides[side].append(_over(base, denominator) ** power)
        sides[1 - side].extend(part**power for part in _product_of(denominator))
    # Only where that leaves fewer denominators in the sums, so that it is never done
    # again for want of an effect.
    left = _denominators_in([*sides[0], *sides[1]])
    return sides if left < _denominators_in([*tops, *bottoms]) else None


def _denominators_in(factors: Sequence[sp.Expr]) -> int:
    """How many bases the denominators of the sums among `factors` have in all."""
    return sum(
        len(_denominator(base))
        for factor in factors
        for part in sp.Mul.make_args(factor)
        for base in part.as_base_exp()[:1]
        if base.is_Add
    )


def _denominator(expression: sp.Expr) -> _Denominator:
    """The denominator with variables of `expression`, the least one common to the terms
    of a sum as their factors are written.

    An exponential has one for each negative term of its exponent, if one of these has a
    variable, being never zero: `#e^(-x)` and `#e^(1 - x)` have `#e^x`. `x^(-n)` has none:
    it is 0 at `x = 0` for a negative `n`, where `x^n` is undefined. Nor have the
    exponentials of a sum with those of two bases (see `exponentials`)."""
    if not expression.free_symbols:
        return {}
    if expression.is_Add:
        shared: _Denominator = {}
        for term in expression.args:
            for key, power in _denominator(term).items():
                shared[key] = max(shared.get(key, power), power)
        if any(term is not None for _, term in shared) and not one_base([expression]):
            return {key: power for key, power in shared.items() if key[1] is None}
        return shared
    if expression.is_Mul:
        # The exponentials as one, since a reciprocal one may be cancelled by another.
        below = _reciprocals(expression)
        for factor in expression.args:
            if is_exponential(factor):
                continue
            for key, power in _denominator(factor).items():
                below[key] = below.get(key, sp.S.Zero) + power
        return below
    base, exponent = expression.as_base_exp()
    if exponent.is_Rational and exponent < 0:
        return {(base, None): -exponent}
    if exponent.is_Integer:
        return {} if exponent == 1 else {
            key: power * exponent for key, power in _denominator(base).items()
        }
    return _reciprocals(expression)


def _reciprocals(product: sp.Expr) -> _Denominator:
    """The denominator the exponentials among the factors of `product` have."""
    powers = exponential_powers(product)
    below = {key: -power for key, power in powers.items() if power.is_negative}
    return below if any(term.free_symbols for _, term in below) else {}


def _over(expression: sp.Expr, denominator: _Denominator) -> sp.Expr:
    """`expression` times `denominator`, a multiple of all or a part of its own, the terms
    of a sum each multiplied."""
    if not denominator:
        return expression
    if expression.is_Add:
        return sp.Add(*(_over(term, denominator) for term in expression.args))
    left = dict(denominator)
    factors = []
    for factor in sp.Mul.make_args(expression):
        base, exponent = factor.as_base_exp()
        if base.is_Add and exponent.is_Integer and exponent > 0:
            own = {key: p for key, p in _denominator(base).items() if key in left}
            factor = _over(base, own) ** exponent
            left = {k: power - exponent * own.get(k, 0) for k, power in left.items()}
        factors.append(factor)
    return sp.Mul(*factors, *_product_of(left))


def _product_of(denominator: _Denominator) -> list[sp.Expr]:
    """The factors of a denominator."""
    factors = []
    exponents: dict[sp.Expr, list[sp.Expr]] = {}
    for (base, term), power in denominator.items():
        if term is None:
            factors.append(base**power)
        else:
            exponents.setdefault(base, []).append(power * term)
    return factors + [sp.Pow(base, sp.Add(*parts)) for base, parts in exponents.items()]


def _exponent(exponent: sp.Expr) -> sp.Expr:
    """An exponent multiplied out, so that its terms cancel, where that is within reach
    (see `reach`); otherwise as it is."""
    return multiplied_out(exponent) if expands_within_reach(exponent) else exponent


def _least(exponents: list[sp.Expr]) -> sp.Expr | None:
    """The exponent no greater than any other, if that can be told."""
    for candidate in exponents:
        if all((exponent - candidate).is_nonnegative for exponent in exponents):
            return candidate
    return None


def _constants_cancelled(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors with a constant common to a numerator sum's terms merged into the
    constant factors, if that leaves fewer irrational factors.

    `(SQRT(2)*x + SQRT(2))/SQRT(2)` is `SQRT(2)*(SQRT(2)*x + SQRT(2))/2` to sympy, and
    is `x + 1`; `SQRT(pi)*(SQRT(pi)*x + SQRT(pi)*y)` is `pi*(x + y)`.
    """
    constants = [top for top in tops if not top.free_symbols]
    numbers = [bottom for bottom in bottoms if not bottom.free_symbols]
    if not constants or all(top.is_Rational for top in constants):
        return tops, bottoms
    constant = sp.Mul(*constants) / sp.Mul(*numbers)
    rest = [top for top in tops if top.free_symbols]
    for index, top in enumerate(rest):
        if not top.is_Add:
            continue
        split = _attempt(top, _factored_terms)
        if split is None:
            continue
        common, primitive = split.as_independent(
            *top.free_symbols, as_Add=False
        )
        merged = constant * common
        if _irrationals(merged) >= _irrationals(constant) + _irrationals(common):
            continue
        rest[index] = primitive
        return [merged, *rest], [b for b in bottoms if b.free_symbols]
    return tops, bottoms


def _irrationals(constant: sp.Expr) -> int:
    """How many factors of `constant` are not rational."""
    return sum(not factor.is_Rational for factor in sp.Mul.make_args(constant))


def _cancellable(factor: list[sp.Basic]) -> bool:
    base, exponent = factor
    return (
        bool(exponent.is_Integer)
        and exponent > 0
        and not base.is_Number
        and expands_within_reach(base)
    )


def _powers(factors: list[list[sp.Basic]]) -> list[sp.Expr]:
    return [base**exponent for base, exponent in factors if exponent != 0 and base != 1]


def _quotient(tops: list[sp.Expr], bottoms: list[sp.Expr]) -> sp.Expr:
    """Numerator factors over denominator factors, written as Derive writes a quotient.

    Over a denominator with a variable, a sum on either side has its common factor
    taken out, as a gcd leaves it: `(n^2 + n)/(x + 1)` is `n*(n + 1)/(x + 1)`, and
    `(4*x + 6)/(x^2 + 1)` is `2*(2*x + 3)/(x^2 + 1)`. This is not full factoring:
    `(x^2 - 1)/(y + 1)` stays. Beside an exponential the common factor is taken out too,
    but for a number: `#e^x*(a*x + a)` is `a*#e^x*(x + 1)`.

    Rational content on either side belongs to the single scale
    of the product. If a lone bracket remains, that scale acts on
    its rows. For example, `(x - 1)*(6*x^2 + 12*x)/6` is
    `(x - 1)*(x^2 + 2*x)`.
    """
    under = any(bottom.free_symbols for bottom in bottoms)
    if under or any(map(is_exponential, tops)):
        tops = [part for top in tops for part in sp.Mul.make_args(_content(top))]
    if under:
        bottoms = [_content(bottom) for bottom in bottoms]
        # A negative scalar beside a single numerator bracket
        # can orient a difference. All-negative rows give the sign
        # back when the product extracts primitive content.
        if len(tops) == 2 and tops[0].is_Rational and tops[0] < 0 and tops[1].is_Add:
            tops = [-tops[0], -tops[1]]
    # Pull `#i` out of an all-imaginary sum, for the number in front to absorb:
    # `SQRT(pi)*(#i*ERF(x) - #i*ERFI(x))` is `#i*SQRT(pi)*(ERF(x) - ERFI(x))`, and
    # `#i*z*(#i*b + 2*#i)` is `-z*(b + 2)`.
    imaginary = [_all_imaginary(top) for top in tops]
    if any(imaginary):
        tops = [
            sp.Add(*(term / sp.I for term in top.args)) if turn else top
            for top, turn in zip(tops, imaginary)
        ]
        tops.append(sp.I ** sum(imaginary))
    # All extractions precede the single product. Primitive brackets
    # already account for their signs and their rational content.
    factors = factors_with_surds([*tops, *(sp.Pow(b, -1) for b in bottoms)])
    return factored.expression(factored.product((factored.read(f), 1) for f in factors))


def _power_of_sum(expression: sp.Basic) -> bool:
    """Whether `expression` is a sum to an integer power, a product or quotient alone."""
    return (
        isinstance(expression, sp.Pow)
        and expression.base.is_Add
        and bool(expression.exp.is_Integer)
    )


def _reciprocal_sum(expression: sp.Basic) -> bool:
    """Whether `expression` is a sum to a negative integer power, a quotient alone."""
    return _power_of_sum(expression) and expression.exp < 0


def _all_imaginary(factor: sp.Expr) -> bool:
    return isinstance(factor, sp.Add) and all(
        sp.I in sp.Mul.make_args(term) for term in factor.args
    )


def _factored_terms(total: sp.Expr) -> sp.Expr:
    """Take out common factors without factoring arguments of calls."""
    (written,), back = with_kernel_symbols([total])
    return sp.factor_terms(written).xreplace(back)


@cacheit
def _content(top: sp.Expr) -> sp.Expr:
    if not isinstance(top, sp.Add):
        return top
    (written,), roots = with_root_symbols([top], variables=True)
    content = _attempt(written, _factored_terms)
    if isinstance(content, sp.Pow):
        return content.xreplace(roots)
    if isinstance(content, sp.Mul) and not content.as_coeff_Mul()[1].is_Add:
        return content.xreplace(roots)
    return top


def _under_the_line(factor: sp.Expr) -> bool:
    """Whether the factor is a power with a negative numeric exponent, written in the
    denominator. `y^(-n)` and `#e^(-x)` don't qualify."""
    exponent = factor.as_base_exp()[1]
    return bool(exponent.is_Number and exponent.is_negative)


def _multiplier(divisor: sp.Expr, denominator: sp.Expr) -> sp.Expr | None:
    """The factor taking a term to the shared denominator, preserving powers."""
    quotient = denominator / divisor
    if sp.denom(quotient).is_number:
        return quotient
    return exact_quotient(denominator, divisor)


def _carried(term: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """A term's numerator and denominator, including denominators inside coefficients.

    `b*(1 - 1/n)` has denominator `n` just like `a/n`, so together they become `(a +
    b*(n - 1))/n`. A reciprocal exponential is no denominator of a term: `x*#e^(-y) +
    #e^(-y) + y` stays.
    """
    above, below = _divided_apart(term)
    if not any(
        factor.is_Add
        and any(_divided_apart(part)[1].free_symbols for part in factor.args)
        for factor in sp.Mul.make_args(above)
    ):
        return above, below
    combined = _attempt(term, over_common_denominator)
    return (above, below) if combined is None else _divided_apart(combined)


def _divided_apart(term: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """The numerator and the denominator of a product, but for the powers to symbolic
    exponents, all of which stay in the numerator."""
    below, above = sp.sift(
        sp.Mul.make_args(term),
        lambda f: _under_the_line(f) or f.is_Rational and f.q != 1,
        binary=True,
    )
    tops, bottoms = zip(*map(sp.fraction, below)) if below else ((), ())
    return sp.Mul(*above, *tops), sp.Mul(*bottoms)


# -- sizes ---------------------------------------------------------------------


def _power_evaluated(number: sp.Expr, value: sp.Expr) -> bool:
    """Whether `value` is `number` with its powers of sums of roots evaluated.

    An integer power of a sum of rationals, `#i` and roots of rationals lies in the
    field the roots span, and Simplify answers with its value there, shorter or not:
    `(1 + 2^(1/3))^3` is `3*2^(2/3) + 3*2^(1/3) + 3`. Only for fully algebraic numbers (so
    `pi*(1 + 2^(1/3))^2` keeps its power), when no such power remains and the digits stay
    readable.
    """
    if not (_algebraic(number) and _algebraic(value)):
        return False
    if not any(_power_of_surds(power) for power in number.atoms(sp.Pow)):
        return False
    if any(_power_of_surds(power) for power in value.atoms(sp.Pow)):
        return False
    return digits(value) <= POWER_DIGITS


def _power_of_surds(power: sp.Pow) -> bool:
    return power.exp.is_Integer and abs(power.exp) > 1 and power.base.is_Add


def _algebraic(number: sp.Expr) -> bool:
    """Whether `number` is arithmetic on rationals, `#i` and roots of rationals."""
    return not number.atoms(sp.Function, sp.NumberSymbol) and all(
        power.exp.is_Rational and (power.exp.is_Integer or power.base.is_Rational)
        for power in number.atoms(sp.Pow)
    )


def _arithmetic(number: sp.Expr) -> sp.Expr | None:
    """A number multiplied out and rationalized, or None if that gets too large.

    Rationalizing multiplies the numerator by the conjugate, which for a least-squares
    fit's coefficients (quotients of sums of `SIN(4)` and `ATAN(4)`) yields far too
    many terms.

    Nor if multiplying out inside function arguments more than doubles the number,
    whose result would then be kept only if shorter: the third Newton step for `COS(x)
    - x` from 1, a tower of 150 operations, multiplies out to 2,700 and rationalizes
    for minutes.
    """
    if not expands_within_reach(number):
        return None
    expanded = sp.expand(number, log=False)
    if operation_count(expanded) > 2 * operation_count(number) + _GROWTH:
        return None
    rationalized = sp.radsimp(expanded)
    if not expands_within_reach(rationalized):
        return None
    return multiplied_out(rationalized)


def _constants_divided(number: sp.Expr) -> sp.Expr:
    """A number with symbolic constants, such as `pi` and `#e`, as a quotient of
    polynomials in them with the common factors cancelled, or the number itself.

    `(4*#e*pi^2 + #e)/(4*pi^2 + 1)` is `#e`. The cancelled factors are factors of the
    denominator, so nonzero wherever the number is defined. Only for numbers built of
    such constants and rationals by arithmetic, which the polynomial gcd handles.
    """
    if not number.atoms(sp.NumberSymbol) or number.atoms(sp.Function):
        return number
    if any(not power.exp.is_Integer for power in number.atoms(sp.Pow)):
        return number
    if not expands_within_reach(number):
        return number

    def divided(value: sp.Expr) -> sp.Expr:
        top, bottom = value.as_numer_denom()
        if not bottom.atoms(sp.NumberSymbol):
            return value
        # Only a factor other than a rational: otherwise `pi/2 + 1/2` would merely be
        # put over its denominator.
        reduced = factors_reduced(top, bottom)
        return value if reduced is None else reduced[0] / reduced[1]

    cancelled = _attempt(number, divided)
    return number if cancelled is None else cancelled


#: Operations a number may gain by `_arithmetic` multiplying it out, beyond doubling.
_GROWTH = 20


def _attempt(expression, rewrite):
    """Keep only a completed symbolic rewrite."""
    try:
        candidate = rewrite(expression)
    except Exception:
        return None
    return candidate if isinstance(candidate, sp.Basic) else None
