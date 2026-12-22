"""Derive's normal form: every sum and quotient written partially factored, recursively.

Derive writes every sum as a rational function of its most main generator. The terms
containing it go over one denominator, the gcd is cancelled, long division extracts
the polynomial part, and that polynomial is collected by powers of the generator.
Meanwhile everything free of the generator is an opaque coefficient, and each
coefficient is then normalized the same way about its own generator. Terms free of
the generator are untouched; they join the constant term, and that sum is written
about the next generator.

So `(x + 1)^9 + y` is a ninth-degree polynomial in `x` plus `y`, while `(y + 1)^9 + x`
is `x + (y + 1)^9`, the power being free of `x`. This is the manual's section 4.3
demonstration, and why `Manage Ordering` changes Simplify's answers. It also keeps
`3*x*(2*y + 1)^2` in powers of `2*y + 1` rather than multiplied out in `y`.

Products are never distributed, only cancelled factor by factor: `2*x*(x - 3)^2`, `(x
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

The generator is a kernel, not just a variable: a maximal subexpression that isn't a
sum, product, or power with numeric exponent, ranked by its most main variable, plain
variables first. `LN(x)*(y + 1)^2 + LN(x)*z` is collected on `LN(x)` into `(y^2 + 2*y
+ z + 1)*LN(x)`, since `LN(x)` is the most main thing the sum is a polynomial in.

`#i` is a generator too, the most main one of every sum, with `#i^2 = -1`. So a value is
written `A + #i*B`, its real part and its imaginary part each in normal form: `(a +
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

This holds where `#i` stands under sums, products and integer powers and every other
kernel is proved real (see `_Writer.separated`). A product with any other kernel is left
whole, `(a + #i*b)/(SQRT(x) + #i)`, and so is such a term of a sum, beside the others.

A generator that stands under roots is written over the least of them, `t = x^(1/n)`,
of which `x` is the power `t^n` (see `roots.with_root_symbols`). A sum or quotient is then
a rational function of `t`, collected and cancelled as one of `x` is, so that roots behave
as the variable does: `(x - 1)/(x^(1/3) - 1)` is `x^(2/3) + x^(1/3) + 1` and `1/SQRT(x) +
1/x` is `(SQRT(x) + 1)/x`, while `SQRT(x)/(SQRT(x) + 1)` and `x^(1/3)*(1 - x^(2/3))` stay,
as `x/(x + 1)` and `x*(1 - x^2)` do. So are the other bases under roots in a quotient, as
its factors are cancelled: `((x + 1)^(1/3) - 1)/((x + 1)^(1/6) - 1)` is `(x + 1)^(1/6) +
1`. A sum is written over a root only where the base is its generator, which is never a
sum: `1/SQRT(x + 1) + 1/(x + 1)`, whose generator is `x`, stays.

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
   `(x + y)/y`, while `(1/x + 1)/(y + 1)` stays. Numeric denominators go over one line
   wherever sums are multiplied: `(x/2 - 1/2)*(y + 1)` is `(x - 1)*(y + 1)/2`.
7. Exponentials of one base are powers of `#e^x` for each term `x` of their exponents, of
   which a negative one is a denominator below the line and a factor above it (see
   `exponentials`): `1/(1 + #e^(-x))` is `#e^x/(#e^x + 1)`, `(#e^(2*x) - 1)*#e^(-x)` is
   `#e^x - #e^(-x)`, and sums of them are multiplied out in a sum, and in a product where
   terms add up or cancel: `(#e^x - #e^(-x))*(#e^x + #e^(-x))` is `#e^(2*x) - #e^(-2*x)`.

A quotient in a sum is divided out only where the leading coefficient of its denominator,
without the factors common to all its coefficients, is a number: `x/(a*x + a) + y` is `y +
1/a - 1/(a*(x + 1))`, but `x/(a*x + 1) + y` stays, where `y + 1/a - 1/(a*(a*x + 1))` would
be undefined for `a = 0`.

The walk is a single bottom-up pass. Every argument is normalized before its parent,
and writing a node only builds sums from already written parts, so the result is a
fixed point without repeating the walk.

A kernel's arguments are finished before the sum around it is written, and the kernel is
then sealed (see `sealing`): the algebra of the sum sees one opaque generator and does
not rewrite inside it. So `a + SIN((a^2 + 1)*(t^2 - 4))` keeps the sine's argument as it
is alone, where multiplying out the sum about `a` would multiply out the argument too.
A sealed kernel still depends on the variables in it, which rank it and decide which
sums hold it. Roots of sums, exponentials and absolute values are read, being powers to
sympy, which it multiplies as such: the normal form relates a root to its radicand, as in
`x^2/(1 - x^2)^(3/2) + 1/SQRT(1 - x^2)`, which is `1/(1 - x^2)^(3/2)`, and sympy joins a
root with a power of its radicand, squares `#e^x` into `#e^(2*x)` and `ABS(b)` into
`b^2`, which no placeholder can do.

A root's radicand is then within reach of the sum around it, but what the sum does to it
makes no difference: every root the normal form builds is written by `roots`, which
multiplies the radicand out and splits it, so that the root depends on its value alone.

A number built from square roots is written by `surds`, as a sum: `1/(SQRT(5) - 1)` is
`SQRT(5)/4 + 1/4`. In a product all such numbers are one factor, `(SQRT(5) + 1)*x/4`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import reduce
from itertools import combinations
from math import lcm, prod

import sympy as sp
from sympy.core.mul import _keep_coeff
from sympy.core.intfunc import integer_log

from rederive.engine import budget, positivity, sealing
from rederive.engine.budget import within
from rederive.engine.conjugates import conjugates, free_product, multiplied_out
from rederive.engine.context import Branch, Context, Direction
from rederive.engine.expanding import _BOUND
from rederive.engine.exponentials import (
    exponential_powers,
    exponentials_multiplied_in,
    exponentials_taken_out,
    exponentials_written,
    is_exponential,
    is_sum_of_exponentials,
    one_base,
    sums_multiplied,
)
from rederive.engine.ordering import ORDER_LIST
from rederive.engine.reach import (
    POWER_DIGITS,
    digits,
    expanded_terms,
    expands_within_reach,
    explodes,
)
from rederive.engine.roots import (
    Roots,
    field_degree,
    is_root,
    radicals,
    root_order,
    with_root_symbols,
)
from rederive.engine.sealing import Sealed, kernel_of, variables
from rederive.engine.signs import folded_product, real_where_defined
from rederive.engine.surds import factors_with_surds, is_surd_number, surds_written
from rederive.engine.vectors import Vector, mapped

__all__ = [
    "in_lowest_terms",
    "normal_form",
    "normal_form_in",
    "over_one_denominator",
    "rectangular_form",
]


def normal_form(
    expression: sp.Basic,
    order: Sequence[str] = ORDER_LIST,
    over_numbers: bool = True,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
    whatever: bool = False,
    apart: bool = False,
) -> sp.Basic:
    """`expression` with every sum and quotient in it written in Derive's normal form.

    `order` is the session's variable order list, which decides each sum's generator.

    `finish` finishes the argument of a kernel before the kernel is sealed; without it,
    the argument is written in normal form.

    `over_numbers` says whether a sum is put over a *numeric* denominator shared by
    several terms. Derive keeps a quotient produced by a computation, as when solving
    divides by a coefficient: `x = (1 - z)/2`, not `x = 1/2 - z/2`. But an authored sum
    keeps its terms apart: `x^2/6 + x/2` and `1/2 + SIN(x)/2` stay as written. So the
    pipeline passes `False` and solving uses the default. Denominators containing a
    variable are combined either way.

    `whatever` is Branch Any, under which a root takes a power out whatever the sign of
    its base (see `roots`).

    `apart` is Exponential Expand, under which a product of exponentials is not written
    as one: `#e^x*#e^y`, not `#e^(x + y)` (see `exponentials`).

    Never raises; a failed rewrite is skipped. One that does more work than
    `budget.NORMALIZING` is skipped too, and the sums and quotients around the sealed
    kernels are left as they were if writing them does more than `budget.NORMAL_FORM`:
    on a large expression, a cancellation over many variables or an expansion may not
    end. Finishing a kernel's arguments is not counted in that budget, being work of
    its own.
    """
    writer = _Writer(tuple(order), over_numbers, finish, whatever, apart)
    return writer.finished(expression)


def normal_form_in(
    expression: sp.Basic,
    context: Context,
    over_numbers: bool = True,
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
) -> sp.Basic:
    """`normal_form` under the settings of `context`: its variable order, its branch and
    its direction for exponentials."""
    whatever = context.branch is Branch.ANY
    apart = context.exponential is Direction.EXPAND
    return normal_form(
        expression, context.order, over_numbers, finish, whatever, apart
    )


#: The kinds of kernel the normal form seals: all but roots, exponentials and absolute
#: values (see the module docstring).
_SEALED = sealing.KINDS - {sealing.ROOT, sealing.EXPONENTIAL, sealing.SIGN}


def rectangular_form(expression: sp.Basic, context: Context) -> sp.Basic:
    """`expression` with each sum, product and power holding `#i` written about it, as
    the normal form writes it, and everything else as it is."""

    def walked(node: sp.Basic, whole: bool = False) -> sp.Basic:
        if not node.args or not node.has(sp.I) or isinstance(node, _BOUND):
            return node
        if isinstance(node, sp.Expr) and node.is_commutative and not whole:
            found = writer.rectangular(node)
            if found is not None:
                return found
        arguments = [
            walked(argument, node.is_Mul and _stays_whole(argument))
            for argument in node.args
        ]
        if all(new is old for new, old in zip(arguments, node.args)):
            return node
        return node.func(*arguments)

    if not expression.has(sp.I):
        return expression
    writer = _Writer(
        ORDER_LIST,
        False,
        whatever=context.branch is Branch.ANY,
        apart=context.exponential is Direction.EXPAND,
    )
    writer.imaginary = True
    return walked(expression)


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
    combined = _attempt(expression, sp.together)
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
        over_numbers: bool,
        finish: Callable[[sp.Basic], sp.Basic] | None = None,
        whatever: bool = False,
        apart: bool = False,
    ) -> None:
        self.order = order
        self.apart = apart
        self.over_numbers = over_numbers
        self.finish = self.finished if finish is None else finish
        self.roots = Roots(self.written, whatever)
        self.memo: dict[sp.Basic, sp.Basic | None] = {}
        #: What `separated` has found, asked of a term once for each sum around it.
        self.separations: dict[sp.Basic, _Separated | None] = {}
        #: Whether the expression holds `#i` outside its sealed kernels.
        self.imaginary = False

    def finished(self, expression: sp.Basic) -> sp.Basic:
        """`expression` written with its kernels sealed, each kernel's arguments
        finished first by `finish`."""
        hidden, seal = sealing.sealed(expression, _SEALED, self.finish)
        written = within(budget.NORMAL_FORM, lambda: self._over_kernels(hidden))
        back = seal.restored(hidden if written is None else written, "the normal form")
        # The very object asked about, where nothing changed (see the class docstring).
        return expression if back == expression else back

    def _over_kernels(self, hidden: sp.Basic) -> sp.Basic:
        """`hidden`, whose kernels are sealed, written. Its roots are written first, since
        one of a negative radicand holds `#i`."""
        self.imaginary = isinstance(hidden, sp.Basic) and hidden.has(sp.I)
        hidden = self.roots.written(hidden)
        self.imaginary = isinstance(hidden, sp.Basic) and hidden.has(sp.I)
        return self.written(hidden)

    def written(self, expression: sp.Basic) -> sp.Basic:
        try:
            found = self.memo[expression]
        except (KeyError, TypeError):
            pass
        else:
            return expression if found is None else found
        answer = self._written(expression)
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
        if self.imaginary and algebraic:
            value = self.rectangular(expression)
            if value is not None:
                return value
        if algebraic and not expression.free_symbols and not expression.has(*_BOUND):
            rebuilt = _attempt(expression, _rebuilt)
            return self._number(expression if rebuilt is None else rebuilt)
        if algebraic and is_root(expression):
            return self._rooted(self.roots.root(*map(self.written, expression.args)))
        parts = expression.args
        if algebraic and isinstance(expression, sp.Mul):
            parts = self._numbers_together(expression)
        factors = algebraic and isinstance(expression, sp.Mul)
        write = self._factor if factors else self.written
        arguments = [write(argument) for argument in parts]
        if algebraic and (
            isinstance(expression, (sp.Add, sp.Mul)) or _power_of_sum(expression)
        ):
            written = self._step(expression.func(*arguments))
            if self.imaginary and written.is_Add and expression.is_Add:
                # The powers of a sum with `#i` that stand in a sum are multiplied out
                # there like any others, and leave a sum to be written about it.
                value = self.rectangular(written)
                return written if value is None else value
            return written
        if all(new is old for new, old in zip(arguments, expression.args)):
            return expression
        rebuilt = _attempt(arguments, lambda parts: expression.func(*parts))
        return expression if rebuilt is None else rebuilt

    def _rooted(self, value: sp.Basic) -> sp.Basic:
        """`value`, which `roots` wrote, noting whether that brought `#i` in."""
        self.imaginary = self.imaginary or value.has(sp.I)
        return value

    def _factor(self, factor: sp.Basic) -> sp.Basic:
        """A factor of a product that is not written as real and imaginary part (see
        `rectangular`). Of a denominator only the sum is written: what becomes of the
        quotient depends on what stands above it."""
        reciprocal = _reciprocal_sum(factor) and bool(factor.free_symbols)
        if reciprocal or self.imaginary and _stays_whole(factor):
            return sp.Pow(self.written(factor.base), factor.exp)
        return self.written(factor)

    def _numbers_together(self, product: sp.Mul) -> tuple[sp.Basic, ...]:
        """The factors of `product`, its numbers built from square roots taken together
        (see `surds`), and its irrational numbers multiplied into one if that is shorter,
        those with `#i` in any case.

        Written one by one, numbers would never meet: `(pi + 1)*(pi - 1)*x` is `(pi^2 -
        1)*x` only once the two sums are one number for `_number`. A rational stays apart,
        since sympy multiplies it into a sum: `(SQRT(13) + 9)*x/68` keeps its sum.
        """
        factors = factors_with_surds(product.args)
        # A definite integral has no free variable, but it is no number to multiply
        # out, as in `_written`.
        numbers, others = sp.sift(
            factors,
            lambda f: f.is_number and not f.is_Rational and not f.has(*_BOUND),
            binary=True,
        )
        if self.imaginary:
            complex_numbers, real = sp.sift(numbers, lambda n: n.has(sp.I), binary=True)
            if len(complex_numbers) > 1:
                numbers = [self.written(sp.Mul(*complex_numbers)), *real]
                factors = (*numbers, *others)
        if len(numbers) < 2:
            return factors
        joined = self.written(sp.Mul(*numbers))
        if sp.count_ops(joined) >= sp.count_ops(sp.Mul(*numbers, evaluate=False)):
            return factors
        return (joined, *others)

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

        Any other number is multiplied out only if that is shorter: `(#e^pi/2 -
        #e^(-pi)/2)/pi` is better left as Simplify writes `SINH(pi)/pi`.
        """
        number = surds_written(self.roots.written(number))
        if is_surd_number(number):
            return number
        value = _attempt(number, _arithmetic)
        if value is None:
            return number
        value = surds_written(self.roots.written(value))
        if _power_evaluated(number, value):
            return value
        value = min(value, _constants_divided(number), key=sp.count_ops)
        try:
            shorter = sp.count_ops(value) < sp.count_ops(number)
        except Exception:
            shorter = False
        return value if shorter else number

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
        joined = self._rooted(self.roots.product(product))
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
        tops, bottoms = _shared_powers_cancelled(tops, bottoms)
        tops, bottoms = _symbolic_powers_multiplied_in(tops, bottoms)
        multiplied = exponentials_multiplied_in(tops)
        if multiplied is not None:
            return self.written(sp.Mul(*multiplied, *(1 / bottom for bottom in bottoms)))
        if not all(bottom.is_Number for bottom in bottoms):
            cancelled = _cancelled(tops, bottoms)
            if cancelled is not None:
                # Factors left after cancelling a gcd are new and must be written.
                tops = [self._factor(factor) for factor in cancelled[0]]
                bottoms = [self._factor(factor) for factor in cancelled[1]]
        crossed = _conjugates_crossed(tops, bottoms)
        if crossed is not None:
            tops, bottoms = crossed
            return self.written(sp.Mul(*tops, *(1 / bottom for bottom in bottoms)))
        answer = _quotient(tops, bottoms)
        # Cancelling the whole denominator can leave a number times a sum, which sympy
        # turns into a sum, so write it as one.
        if answer.is_Add:
            return self._step(answer)
        # The bars a root leaves beside what they hold: `u/ABS(u)` is `SIGN(u)`.
        if any(isinstance(f.as_base_exp()[0], sp.Abs) for f in sp.Mul.make_args(answer)):
            folded = folded_product(answer)
            if folded is not None:
                return self.written(folded)
        return _folded(answer)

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
        written = written.replace(
            lambda e: e.is_Mul and _UNIT in e.args,
            self._step,
        )
        value = written.xreplace({_UNIT: sp.I})
        return expression if value == expression else value

    def _about_unit(self, expression: sp.Expr) -> sp.Basic | None:
        """`expression` written with `_UNIT` for `#i`, but for the terms of a sum that
        have `#i` and no real and imaginary part: they stand beside the others, written
        as they are without them."""
        if expression.is_Add:
            whole, terms = [], []
            for term in expression.args:
                separable = not term.has(sp.I) or self.separated(term) is not None
                (terms if separable else whole).append(term)
            if not any(term.has(sp.I) for term in terms):
                return None
            value = self._step(sp.Add(*self._parts(terms)))
            return sp.Add(value, self.written(sp.Add(*whole))) if whole else value
        separated = self.separated(expression)
        if separated is None:
            return None
        tops, bottoms, *parts = separated
        value = self._scaled(parts, sp.S.One)
        factors = (*tops, value, *(1 / bottom for bottom in bottoms))
        if expression.free_symbols:
            product = self._product(sp.Mul(*factors, evaluate=False))
        else:
            product = self._step(self._number(sp.Mul(*factors)))
        tops, bottoms = _fraction(product)
        others = [top for top in tops if not top.has(_UNIT)]
        if product.is_Add or not product.has(_UNIT):
            return product
        if all(bottom.is_Rational for bottom in bottoms):
            return product
        if not all(other.is_Rational for other in others):
            return product
        # Only the two parts stand above the line, and each is a quotient of its own.
        (value,) = (top for top in tops if top.has(_UNIT))
        imaginary, real = sp.sift(
            sp.Add.make_args(value), lambda term: term.has(_UNIT), binary=True
        )
        return self._scaled(
            (sp.Add(*real), sp.Add(*imaginary)), sp.Mul(*others) / sp.Mul(*bottoms)
        )

    def _scaled(self, parts: Sequence[sp.Expr], scale: sp.Expr) -> sp.Basic:
        """The sum of the two `parts`, each multiplied by `scale` and written."""
        return self._step(sp.Add(*(self.written(scale * part) for part in parts)))

    def _parts(self, terms: Sequence[sp.Expr]) -> tuple[sp.Basic, sp.Basic]:
        """The sum of `terms`, each separable or free of `#i`, as its real part and its
        imaginary part times `_UNIT`, both written. A term free of `#i` belongs to the
        first, proved real or not."""
        real, imaginary = [], []
        for term in terms:
            separated = self.separated(term) if term.has(sp.I) else None
            if separated is None:
                real.append(term)
                continue
            tops, bottoms, *parts = separated
            # In one product, or sympy would multiply a number into a sum beside it.
            scale = (*tops, *(1 / bottom for bottom in bottoms))
            real.append(sp.Mul(*scale, parts[0]))
            imaginary.append(sp.Mul(*scale, parts[1]))
        return self.written(sp.Add(*real)), self.written(sp.Add(*imaginary))

    def separated(self, expression: sp.Expr) -> _Separated | None:
        """`expression` as a product of real factors and a sum of two parts (see
        `_Separated`); None unless it is made of `#i` and kernels proved real by sums,
        products and integer powers.

        That the kernels are real is what makes a sum and its conjugate zero together:
        rationalized, `1/(SQRT(x) + #i)` would be undefined at `x = -1`, where it is
        `-#i/2`.
        """
        if expression not in self.separations:
            self.separations[expression] = self._separated(expression)
        return self.separations[expression]

    def _separated(self, expression: sp.Expr) -> _Separated | None:
        if not expression.has(sp.I):
            if not real_where_defined(expression):
                return None
            return *_fraction(expression), sp.S.One, sp.S.Zero
        if expression is sp.I:
            return [], [], sp.S.Zero, _UNIT
        if expression.is_Add:
            if any(self.separated(term) is None for term in expression.args):
                return None
            return [], [], *self._parts(expression.args)
        if expression.is_Mul:
            factors = [self.separated(factor) for factor in expression.args]
            if None in factors:
                return None
            tops, bottoms, *value = [], [], sp.S.One, sp.S.Zero
            length = 1
            for above, below, *parts in map(_over_the_line, factors):
                tops += above
                bottoms += below
                length *= expanded_terms(sp.Add(*parts))
                if length > _MULTIPLIED_OUT and value[1] != 0 and parts[1] != 0:
                    return None
                value = _multiplied(value, parts)
            return tops, bottoms, *value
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
            return self._raised(_over_the_line(separated), exponent)
        return None

    def _raised(self, separated: _Separated, exponent: int) -> _Separated | None:
        """An integer power of a separated value, a negative one by the conjugate: `1/(p
        + #i*q)` is `(p - #i*q)/(p^2 + q^2)`. A factor common to `p` and `q` is taken out
        first, or it would stand squared below the line."""
        tops, bottoms, real, beside = separated
        imaginary = beside / _UNIT
        times = abs(exponent)
        if expanded_terms(sp.Add(real, beside) ** times) > _MULTIPLIED_OUT:
            return None
        if real == 0:
            tops, imaginary = [*tops, imaginary], sp.S.One
        elif exponent < 0 and imaginary != 0:
            common = sp.gcd(real, imaginary)
            if not common.is_number:
                tops = [*tops, common]
                real, imaginary = sp.quo(real, common), sp.quo(imaginary, common)
        if exponent < 0:
            tops, bottoms = bottoms, tops
            norm = sp.Add(real**2, imaginary**2)
            if expanded_terms(norm) > _MULTIPLIED_OUT:
                return None
            norm = self.written(norm)
            if norm != 1:
                bottoms = [*bottoms, norm]
            imaginary = -imaginary
        parts = _powered(real, imaginary, times)
        return [t**times for t in tops], [b**times for b in bottoms], *parts

    # -- sums ---------------------------------------------------------------

    def _sum(self, total: sp.Basic) -> sp.Basic:
        """One sum written about its generator, and its free part about the next.

        A common factor is sought twice, before and after writing, since collecting
        can create one (`phi*x*y - y*(phi + omega)`), and the result must be stable
        under the rule.
        """
        if not total.is_Add:
            return total
        unified = _unified_kernels(total)
        if unified is not total:
            # Unified kernels may cancel, leaving something other than a sum.
            return self._step(unified)
        *exponentials, rest = exponentials_taken_out([total])
        if exponentials:
            return self._step(sp.Mul(*exponentials, self.written(rest)))
        generator = self._main(total)
        if generator is None:
            return total
        common = self._common_factor(total, generator)
        if common is not None:
            return common
        answer = self._about(total, generator)
        if not answer.is_Add:
            return answer
        generator = self._main(answer)
        common = None if generator is None else self._common_factor(answer, generator)
        return answer if common is None else common

    def _about(self, total: sp.Add, generator: sp.Basic) -> sp.Basic:
        """`total` as a rational function of `generator`, or of its root where it stands
        under roots, the rest about the next."""
        holding = [term for term in total.args if _holds(term, generator)]
        free = [term for term in total.args if not _holds(term, generator)]
        spread = [_exponentials_spread(term, generator) for term in holding]
        if spread != holding:
            return self.written(sp.Add(*spread, *free))
        if generator is _UNIT:
            # Its first power is the only one, and the parts have a quotient each.
            if len(holding) > 1:
                imaginary = self.written(sp.Add(*(term / _UNIT for term in holding)))
                holding = [self._step(_UNIT * imaginary)]
            return self._shared(sp.Add(*holding, self.written(sp.Add(*free))))
        holder = _Holder(generator, root_order(sp.Add(*holding), generator))
        symbol = holder.symbol
        frozen = sp.Add(*map(holder.frozen, holding))

        def thaw(part: sp.Basic) -> sp.Basic:
            return self.written(part.xreplace(holder.held))

        written = None
        if _thaws_back(frozen, holder, holding) and expands_within_reach(frozen):
            try:
                written = _rational_in(frozen, symbol, thaw)
            except Exception:
                written = None
        if written is None:
            # Not a rational function of the generator (`1/SQRT(x + 1) + 1/x`, `(x + 1)^n
            # + y`), or too large to multiply out: keep the terms holding it as is.
            terms = list(holding)
            rest = self.written(sp.Add(*free))
            shared = self._shared(sp.Add(*terms, rest))
            combined = _over_one_denominator(shared)
            # Combined, the sum is a new quotient, written as any other is.
            return shared if combined is shared else self.written(combined)
        terms, constant = written
        # The constant term joins the terms free of the generator, and that sum is
        # written about its own most main generator.
        terms.append(self.written(constant.xreplace(holder.held) + sp.Add(*free)))
        return self._shared(sp.Add(*terms))

    def _common_factor(self, total: sp.Add, generator: sp.Basic) -> sp.Basic | None:
        """A sum of compound products with a factor in common, written with it outside.

        `2*(x^2 - y^2)^6 - (x^2 - y^2)^5*(2*x^2 - 3)` becomes `(x^2 - y^2)^5*(3 -
        2*y^2)`, as in Derive, rather than a degree-twelve polynomial in `x`. A factor
        is common if every term has it, with the lowest power shared, or a power to a
        symbolic exponent as it is: `x*(a + b)^n + y*(a + b)^n` is `(x + y)*(a + b)^n`.

        Only if some term has a sum as a factor. Extracting a common factor from a sum
        of monomials is factoring, Factor's job: `x^2 + 2*x`, `2*x + 2*y` and `y*x^2 +
        2*y*x + 2*y` are left alone.

        Never a power of the generator itself, since the sum is a polynomial in it: `x^2
        + 2*x*(a + 1)^10` is already in normal form, and taking `x` out would give a
        different one.
        """
        if not any(_is_compound(term) for term in total.args):
            return None
        shares = [_positive_powers(term) for term in total.args]
        common = {
            base: min(share[base] for share in shares)
            for base in shares[0]
            if base != generator and all(base in share for share in shares[1:])
        }
        if not common:
            return None
        factor = sp.Mul(*(base**exponent for base, exponent in common.items()))
        quotients = [term / factor for term in total.args]
        if not _divided_out(quotients, shares, common):
            quotients = [_without(term, common) for term in total.args]
        if not _divided_out(quotients, shares, common):
            # The factor didn't divide out, as when the exponent of an exponential is
            # written in a form sympy doesn't cancel against its negation: taking it
            # out again and again would never end.
            return None
        rest = self.written(sp.Add(*quotients))
        return self._step(sp.Mul(factor, rest))

    def _shared(self, total: sp.Basic) -> sp.Basic:
        """A sum whose terms share a coefficient's denominator, written over it.

        So `(x + 1)^2/y + z` becomes `(x^2 + 2*x + y*z + 1)/y` (three terms over `y`),
        while `x/y + z` stays (only one). A term over a denominator that doesn't divide
        the shared one stays a term: `x/a + y/a + z/b` is `(x + y)/a + z/b`. Two terms
        suffice: `(u - v)/h*(x - a) + w` becomes `(x*(u - v) - a*(u - v) + h*w)/h`.

        Denominators containing the generator are excluded, having been handled by
        the rational step. Without `over_numbers`, numeric denominators are excluded
        too, being just rational coefficients.
        """
        if not total.is_Add:
            return total
        generator = self._main(total)
        separate = generator is _UNIT
        if separate:
            # The two parts share no denominator with a variable: each is a quotient of
            # its own. Over a number they are combined about the next generator, which
            # a number does not have.
            generator = self._main(total.xreplace({_UNIT: sp.S.One}))
            if generator is None:
                return total
        carried = []
        seen: dict[sp.Basic, int] = {}
        for term in total.args:
            if not isinstance(term, sp.Expr):
                return total
            carried.append(_carried(term))
            denominator = carried[-1][1]
            if denominator == 1:
                continue
            if denominator.free_symbols:
                if separate:
                    continue
                if generator is not None and _holds(denominator, generator):
                    continue
            elif not self.over_numbers:
                continue
            seen[denominator] = seen.get(denominator, 0) + 1
        # The terms each repeated denominator takes; the one that takes the most is taken.
        taking = [
            [_divides(denominator, shared) for _, denominator in carried]
            for shared, count in seen.items()
            if count > 1
        ]
        if not taking:
            return total
        taken = max(taking, key=sum)
        apart = [term for term, along in zip(total.args, taken) if not along]
        combined = self._over_denominator(
            [pair for pair, along in zip(carried, taken) if along], generator
        )
        return self._shared(sp.Add(combined, *apart)) if apart else combined

    def _over_denominator(
        self, carried: list[tuple[sp.Expr, sp.Expr]], generator: sp.Basic | None
    ) -> sp.Basic:
        """The sum of quotients, given as numerators and denominators, over their least
        common denominator."""
        holder = _Holder(generator)
        # Freeze the numerators but not the denominators, which are combined over.
        parts = []
        for numerator, denominator in carried:
            if generator is not None:
                numerator = holder.frozen(numerator)
            parts.append(numerator / denominator)
        numerator, denominator = _divided_apart(sp.together(sp.Add(*parts)))
        numerator = numerator.xreplace(holder.held)
        bottoms = list(sp.Mul.make_args(denominator))
        if denominator.free_symbols:
            # `together` multiplies the terms' denominators, which needn't be coprime:
            # over `a^2 + 1` and `a^4 + 2*a^2 + 1` the least common one is the second.
            try:
                cancelled = _cancelled([numerator], bottoms)
            except Exception:
                cancelled = None
            if cancelled is not None:
                numerator, bottoms = sp.Mul(*cancelled[0]), cancelled[1]
        numerator = self.written(numerator)
        if not any(bottom.free_symbols for bottom in bottoms) and isinstance(
            numerator, sp.Add
        ):
            # Keep the number outside, or sympy would multiply it into the sum.
            return _keep_coeff(1 / sp.Mul(*bottoms), numerator)
        return _quotient(list(sp.Mul.make_args(numerator)), bottoms)

    def _main(self, total: sp.Basic) -> sp.Basic | None:
        """The most main generator of `total`, by the order list.

        A kernel ranks by its most main variable, plain variables before compound
        kernels with the same one: `x` before `LN(x)` before `y`.
        """
        best = None
        for kernel in _kernels(total):
            names = [s.name for s in variables(kernel) if type(s) is sp.Symbol]
            if not names:
                continue
            inner = kernel_of(kernel)
            key = (min(map(self._rank, names)), not inner.is_Symbol, str(inner))
            if best is None or key < best[0]:
                best = (key, kernel)
        return None if best is None else best[1]

    def _rank(self, name: str) -> tuple[int, str]:
        if name == _UNIT.name:
            return -1, ""
        if name in self.order:
            return self.order.index(name), ""
        return len(self.order), name


# -- the imaginary unit ----------------------------------------------------------

#: `#i` while a sum or product is written about it: sympy takes `I` for a number, where
#: the normal form collects the powers of a symbol. No variable has the name.
_UNIT = sp.Symbol("#i", real=True)

#: A value as a product of real factors, those above the line and those below it, and a
#: sum of two parts: a real one, and a real one times `_UNIT`.
_Separated = tuple[list[sp.Expr], list[sp.Expr], sp.Expr, sp.Expr]


#: What is no number, whose parts would not add up: `inf + #i` is not `inf`.
_NOT_FINITE = (sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan, sp.AccumBounds)


def _over_unit(expression: sp.Basic) -> bool:
    """Whether `expression` is a sum, product or integer power that holds `#i` other than
    inside a root, an exponential or an absolute value."""
    if isinstance(expression, (sp.Add, sp.Mul)):
        return any(arg is sp.I or _over_unit(arg) for arg in expression.args)
    return (
        isinstance(expression, sp.Pow)
        and bool(expression.exp.is_Integer)
        and _over_unit(expression.base)
    )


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


def _multiplied(
    first: Sequence[sp.Expr], second: Sequence[sp.Expr]
) -> tuple[sp.Expr, sp.Expr]:
    """The parts of the product of two values given by their parts."""
    (a, b), (c, d) = first, second
    return a * c - (b / _UNIT) * (d / _UNIT), a * d + b * c


def _powered(real: sp.Expr, imaginary: sp.Expr, times: int) -> tuple[sp.Expr, sp.Expr]:
    """The parts of `(real + #i*imaginary)^times`, by the binomial theorem."""
    parts: tuple[list[sp.Expr], list[sp.Expr]] = ([], [])
    for power in range(times + 1):
        sign = -1 if power % 4 > 1 else 1
        coefficient = sign * sp.binomial(times, power)
        parts[power % 2].append(
            coefficient * real ** (times - power) * imaginary**power
        )
    return sp.Add(*parts[0]), _UNIT * sp.Add(*parts[1])


def _over_the_line(separated: _Separated) -> _Separated:
    """A separated value with the denominators of its two parts, where they hold a
    variable, multiplied out of them: `x/y + #i` is `(x + #i*y)/y`."""
    tops, bottoms, *parts = separated
    lows = [sp.fraction(sp.together(part))[1] for part in parts]
    if not any(low.free_symbols for low in lows):
        return separated
    shared = sp.lcm(*lows)
    real, beside = (sp.cancel(part * shared) for part in parts)
    return tops, [*bottoms, *sp.Mul.make_args(sp.factor_terms(shared))], real, beside


def _rational_in(
    frozen: sp.Expr, generator: sp.Basic, thaw: Callable[[sp.Basic], sp.Basic]
) -> tuple[list[sp.Basic], sp.Basic]:
    """The terms holding the generator, as a polynomial in it plus a proper part.

    Everything free of the generator is frozen, so denominators free of it belong to
    coefficients and are handled when those are written. That leaves `x/y + z`
    alone while `1/(x + 1) + 1/(x + 2) + y` becomes `(2*x + 3)/((x + 1)*(x + 2)) + y`.

    Returns the written terms and the constant term, still frozen, to which the terms
    free of the generator are added. Raises if there is no ratio of polynomials in
    the generator, as in `SIN(x)/(x + 1)`.
    """
    # Hide roots of quotients behind symbols during the algebra, since their bases
    # are written separately: the root of `(x + 1)/(x - 1)` would otherwise become
    # the root of `2/(x - 1) + 1`. And reciprocal exponentials, which are no
    # denominators of a sum: over `#e^(2*x)`, `x*(#e^x - #e^(-x))^2` is no polynomial
    # in `x`.
    hidden: dict[sp.Basic, sp.Basic] = {}
    frozen = _hidden_from_division(frozen, hidden)
    shown = {symbol: root for root, symbol in hidden.items()}
    numerator, denominator = sp.fraction(sp.together(frozen))
    numerator = multiplied_out(numerator)
    cancelled = _cancelled([numerator], list(sp.Mul.make_args(denominator)))
    if cancelled is not None:
        numerator = multiplied_out(sp.Mul(*cancelled[0]))
        denominator = sp.Mul(*cancelled[1])
    if _frozen_holds(denominator, generator):
        if any(_sealed_holding(part, generator) for part in (numerator, denominator)):
            raise sp.PolynomialError("a kernel holds the generator")
        if not _leads_with_number(denominator, generator, thaw):
            # Divided out, the terms would be over that coefficient: `x/(a*x + 1)` would
            # be `1/a - 1/(a*(a*x + 1))`.
            quotient = multiplied_out(
                sp.Add(
                    *(
                        term
                        for term in sp.Add.make_args(frozen)
                        if not _frozen_holds(sp.fraction(term)[1], generator)
                    )
                )
            )
            remainder = multiplied_out(numerator - quotient * denominator)
        else:
            quotient, remainder = sp.div(numerator, denominator, generator)
    else:
        # A denominator free of the generator is a coefficient and divides each term:
        # `(x + y*z)/y` is `x/y + z`, a polynomial in `x`.
        quotient, remainder = multiplied_out(numerator / denominator), sp.S.Zero
    terms, constant = _collected(quotient.xreplace(shown), generator, thaw)
    if remainder != 0:
        rest, rest_constant = _collected(
            multiplied_out(remainder).xreplace(shown), generator, thaw
        )
        # A new quotient, written as any other is: the frozen gcd saw only the generator.
        top = sp.Add(*rest, thaw(rest_constant))
        bottoms = [
            thaw(factor.xreplace(shown)) for factor in sp.Mul.make_args(denominator)
        ]
        terms.append(thaw(sp.Mul(top, *(1 / bottom for bottom in bottoms))))
    return terms, constant


def _leads_with_number(
    polynomial: sp.Expr, generator: sp.Basic, thaw: Callable[[sp.Basic], sp.Basic]
) -> bool:
    """Whether the leading coefficient of a frozen polynomial, without the factors common
    to all its coefficients, is a number."""
    coefficients = sp.Poly(polynomial, generator).coeffs()
    if coefficients[0].is_number:
        return True
    leading, *others = map(thaw, coefficients)
    common = sp.gcd_list([leading, *others])
    return bool(sp.cancel(leading / common).is_number)


def _collected(
    polynomial: sp.Basic, generator: sp.Basic, thaw: Callable[[sp.Basic], sp.Basic]
) -> tuple[list[sp.Basic], sp.Basic]:
    """A multiplied-out polynomial collected by each term's generator-dependent part.

    Usually that is a power of the generator, and each coefficient is thawed and
    written with numeric content inside: `6*x*y^2*z + 2*x*z^3` is `x*(6*y^2*z +
    2*z^3)`, as the manual's LAPLACIAN answers. The generator may also appear inside
    a kernel like `(1 + i)^n` or `LN(x)`, collected likewise: the annuity equation's
    `v*(1 + i)^n + p*t*(1 + i)^n - (p*t + v)*(1 + i)^n` collects to zero. Terms free
    of the generator are returned separately as the constant term.
    """
    groups: dict[sp.Basic, list[sp.Basic]] = {}
    constant = []
    for term in sp.Add.make_args(polynomial):
        if not _frozen_holds(term, generator):
            constant.append(term)
            continue
        holding, rest = [], []
        for factor in sp.Mul.make_args(term):
            (holding if _frozen_holds(factor, generator) else rest).append(factor)
        groups.setdefault(sp.Mul(*holding), []).append(sp.Mul(*rest))
    terms = [
        thaw(sp.Mul(sp.Add(*coefficients), key)) for key, coefficients in groups.items()
    ]
    return terms, sp.Add(*constant)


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
    factors, roots = with_root_symbols([*tops, *bottoms])
    highs = [list(factor.as_base_exp()) for factor in factors[: len(tops)]]
    lows = [list(factor.as_base_exp()) for factor in factors[len(tops) :]]
    changed = False
    for low in lows:
        if not _cancellable(low):
            continue
        for high in highs:
            if not (low[1] > 0 and _cancellable(high)):
                continue
            power = min(_power_in(high[0], low[0]), low[1]) if high[0].is_Add else 0
            if high[1] == 1 and power > 0:
                # Term by term: the gcd would multiply out the products in the sum.
                high[0] = _divided_by(high[0], low[0], power)
                low[1] -= power
                changed = True
                if low[1] == 0:
                    continue
            if _seen_coprime(high[0], low[0]):
                continue
            over = _field([high[0], low[0]])
            try:
                common = sp.gcd(high[0], low[0], **over)
            except Exception:
                continue
            if common.is_Number or (common.has(sp.I) and not low[0].has(sp.I)):
                # `x - #i` divides `x^2 + 1`, but leaves `#i` below the line.
                continue
            # The gcd of the bases cancels as often as the lesser power has it, and
            # what is left of each base keeps that power.
            shared = min(high[1], low[1])
            for side, sides in ((high, highs), (low, lows)):
                rest = sp.quo(side[0], common, **over)
                side[1] -= shared
                if rest != 1:
                    sides.append([rest, shared])
            changed = True
    if not changed:
        return None
    above, below = _powers(highs), _powers(lows)
    if not roots:
        return above, below
    return [f.xreplace(roots) for f in above], [f.xreplace(roots) for f in below]


def in_lowest_terms(expression: sp.Expr, variable: sp.Symbol) -> sp.Expr:
    """A quotient of polynomials in `variable` with `#i` in it, without the factors that
    its numerator and denominator have in common; anything else as it is.

    The normal form rationalizes a denominator with `#i`, which multiplies both by its
    conjugate: `1/(x + SQRT(3)*#i) - 2` is `x/(x^2 + 3) - 2 - SQRT(3)*#i/(x^2 + 3)`. At
    `x = SQRT(3)*#i`, where the first is defined, the numerator of the second is zero.

    A number other than a root, as `COS(pi/13)` or `LN(2)`, is first a variable to the
    gcd: a factor found so is one whatever its value. That misses a factor that takes an
    identity, as where `COS(pi/9)^2` is written over `COS(2*pi/9)`, so cosines and sines
    are then taken as numbers of the field, where that is small.
    """
    if not expression.has(sp.I) or not expression.is_rational_function(variable):
        return expression
    standing: dict[sp.Expr, sp.Dummy] = {}

    def held(node: sp.Expr) -> sp.Expr:
        if node.is_Rational or node is sp.I:
            return node
        if isinstance(node, (sp.Add, sp.Mul)) or (
            isinstance(node, sp.Pow) and node.exp.is_Rational
        ):
            return node.func(*map(held, node.args))
        return standing.setdefault(node, sp.Dummy()) if node.is_number else node

    found = _without_common_factor(held(expression), variable, 1, _FIELD_DEGREE)
    if found is not None:
        return found.xreplace({dummy: number for number, dummy in standing.items()})
    degree = _wave_degree(standing)
    if 1 < degree <= _WAVE_DEGREE:
        found = _without_common_factor(expression, variable, degree, _WAVE_DEGREE)
    return expression if found is None else found


#: The largest degree of a field with cosines in it that `in_lowest_terms` takes a gcd
#: over: beside `SQRT(2)`, sympy takes a second with `COS(pi/9)`, of degree 3, half a
#: minute with `COS(pi/11)`, of degree 5, and minutes with `COS(pi/13)`, of degree 6.
_WAVE_DEGREE = 6


def _wave_degree(numbers: Iterable[sp.Expr]) -> int:
    """A bound on the degree of the field that `numbers` span if all are cosines and sines
    of rational multiples of `pi`, else one past `_WAVE_DEGREE`. A cosine is half the sum
    of a root of unity and its reciprocal, and these span half the field that it does."""
    order = 1
    for number in numbers:
        if not isinstance(number, (sp.cos, sp.sin)):
            return _WAVE_DEGREE + 1
        turn = number.args[0] / (2 * sp.pi)
        if isinstance(number, sp.sin):
            turn = sp.Rational(1, 4) - turn
        if not turn.is_Rational:
            return _WAVE_DEGREE + 1
        order = lcm(order, turn.q)
    return max(int(sp.totient(order)) // 2, 1)


def _without_common_factor(
    expression: sp.Expr, variable: sp.Symbol, degree: int, limit: int
) -> sp.Expr | None:
    """The quotient that `expression` is, with what its numerator and denominator have in
    common cancelled, or None where that is free of `variable`. The gcd is taken over the
    field of the numbers in it where its degree is within `limit`; `degree` is that of the
    numbers other than roots."""
    (quotient,), roots = with_root_symbols([sp.together(expression)])
    top, bottom = sp.fraction(sp.together(quotient))
    if not bottom.has(variable) or not all(map(expands_within_reach, (top, bottom))):
        return None
    # Every root in a number counts here, nested ones too: over a field of degree 12 the
    # gcd of short sums takes about a second, and over one of degree 24 half a minute.
    surds = {
        power
        for power in quotient.atoms(sp.Pow)
        if power.is_number and power.exp.is_Rational and not power.exp.is_Integer
    }
    plain = {surd for surd in surds if surd.base.is_Rational and surd.base.is_positive}
    degree *= field_degree(plain) * prod(int(surd.exp.q) for surd in surds - plain)
    over = {"extension": True} if 1 < degree <= limit else {}
    try:
        common = sp.gcd(top, bottom, **over)
        if not common.has(variable):
            return None
        top, bottom = (sp.quo(side, common, **over) for side in (top, bottom))
    except Exception:
        return None
    return (top / bottom).xreplace(roots)


def _power_in(part: sp.Expr, base: sp.Expr) -> sp.Rational:
    """The power of `base` that is a factor of `part`, as `part` is written: of each term
    of a sum, in a product or alone."""
    if part.is_Add:
        return min(_power_in(term, base) for term in part.args)
    if part.is_Mul:
        return sp.Add(*(_power_in(factor, base) for factor in part.args))
    inner, exponent = part.as_base_exp()
    return exponent if inner == base and exponent.is_Rational else sp.S.Zero


def _divided_by(part: sp.Expr, base: sp.Expr, power: sp.Rational) -> sp.Expr:
    """`part` divided by a power of `base` no greater than `_power_in` finds."""
    if part.is_Add:
        return sp.Add(*(_divided_by(term, base, power) for term in part.args))
    if part.is_Mul:
        factors = []
        for factor in part.args:
            taken = min(max(_power_in(factor, base), 0), power)
            factors.append(_divided_by(factor, base, taken) if taken else factor)
            power -= taken
        return sp.Mul(*factors)
    return part / base**power


#: The most numeric roots a gcd is taken over the field of, and the largest degree of that
#: field: two cube roots, or a square root and a sixth root. Over `2^(1/7)` and `3^(1/8)`,
#: of degree 56, the gcd of two short sums takes seconds.
_SURDS = 2
_FIELD_DEGREE = 12


def _field(factors: Sequence[sp.Expr]) -> dict[str, bool]:
    """The option that has a gcd of `factors` taken over the field of the numeric roots in
    them, where these are few and of low order."""
    surds = {
        power
        for factor in factors
        for power in factor.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer and power.is_number
    }
    if not 0 < len(surds) <= _SURDS or not all(
        surd.base.is_Rational and surd.base.is_positive for surd in surds
    ):
        return {}
    return {"extension": True} if field_degree(surds) <= _FIELD_DEGREE else {}


#: The terms of a sum above which `_seen_coprime` looks at it before the gcd does.
_LONG = 30


def _seen_coprime(total: sp.Expr, divisor: sp.Expr) -> bool:
    """Whether `total` is quickly seen to have no factor in common with `divisor`.

    A variable divides only what is zero where the variable is. A factor common to a long
    sum and `divisor` is free of the generators that are in the sum alone, so it divides
    the coefficient of each of their monomials, and one or two of those tell. The gcd
    itself takes seconds for a sum of a thousand terms over a dozen roots."""
    if divisor.is_Symbol:
        rest = multiplied_out(total.xreplace({divisor: sp.S.Zero}))
        return rest != 0 and not rest.has(*_NOT_FINITE)
    if len(sp.Add.make_args(total)) <= _LONG:
        return False
    try:
        common, terms = sp.Poly(divisor), sp.Poly(total)
    except sp.PolynomialError:
        return False
    places = [
        terms.gens.index(gen) if gen in terms.gens else None for gen in common.gens
    ]
    groups: dict[tuple, dict[tuple, sp.Expr]] = {}
    for powers, coefficient in terms.terms():
        shared = tuple(0 if place is None else powers[place] for place in places)
        alone = tuple(p for place, p in enumerate(powers) if place not in places)
        groups.setdefault(alone, {})[shared] = coefficient
    for group in groups.values():
        common = common.gcd(sp.Poly.from_dict(group, *common.gens))
        if common.is_ground:
            return True
    return False


def _shared_powers_cancelled(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors with the power of a variable that every term of a numerator sum has
    cancelled against its power in the denominator, where an exponent is symbolic.

    The gcd knows nothing of symbolic exponents, so it finds nothing common to `x^(2*k +
    3) + x^(4*k + 3)` and `x^(4*k + 3)`, where for positive `k` the quotient is
    `x^(-2*k) + 1`.
    """
    lows = {}
    for index, bottom in enumerate(bottoms):
        base, exponent = bottom.as_base_exp()
        if base.is_Symbol and base not in lows:
            lows[base] = index
    if not lows:
        return tops, bottoms
    tops, bottoms = list(tops), list(bottoms)
    for place, top in enumerate(tops):
        if not top.is_Add:
            continue
        for variable, index in lows.items():
            low = bottoms[index].as_base_exp()[1]
            exponents = [term.as_powers_dict().get(variable, sp.S.Zero) for term in top.args]
            if all(exponent.is_Number for exponent in (*exponents, low)):
                continue
            shared = _least([*exponents, low])
            if shared is None or not shared.is_positive:
                continue
            top = sp.Add(*(_lowered(term, variable, shared) for term in top.args))
            bottoms[index] = variable ** _exponent(
                bottoms[index].as_base_exp()[1] - shared
            )
        tops[place] = top
    return tops, [bottom for bottom in bottoms if bottom != 1]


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
                if positivity.nonzero(norm):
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
        if top.has(sp.I, _UNIT):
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
    parts, roots = with_root_symbols([multiplied_out(top * conjugate), norm])
    try:
        quotient, remainder = sp.div(*parts, **_field(parts))
    except sp.PolynomialError:
        return None
    if remainder != 0:
        return None
    quotient = multiplied_out(quotient.xreplace(roots))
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


def _exponentials_spread(term: sp.Expr, generator: sp.Basic) -> sp.Expr:
    """A term of a sum about `generator` with the sums of exponentials among its factors
    multiplied out, where that is few enough terms (see `_MULTIPLIED_OUT`): exponentials
    of multiples of one exponent are powers of one thing, and are collected as the powers
    of a variable are."""
    sums, others = [], []
    for factor in sp.Mul.make_args(term):
        base, power = factor.as_base_exp()
        spread = power.is_Integer and is_sum_of_exponentials(base)
        if spread and power < 0 or _under_the_line(factor) and _holds(factor, generator):
            return term
        (sums if spread else others).append(factor)
    if not sums or expanded_terms(sp.Mul(*sums)) > _MULTIPLIED_OUT:
        return term
    product = multiplied_out(sp.Mul(*sums))
    return sp.Add(*(sp.Mul(*others, part) for part in sp.Add.make_args(product)))


def _symbolic_powers_multiplied_in(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors with a reciprocal power of a variable to a symbolic exponent
    multiplied into a numerator sum with a term in that very power, as Derive writes
    it: `x^(-2*k)*(x^(2*k)*(1 - 4*v^2)/4 + z^2)` is `z^2*x^(-2*k) - v^2 + 1/4`. A
    numeric power stays a denominator: `(x^2 + z)/x^2`.
    """
    tops, bottoms = list(tops), list(bottoms)
    for bottom in list(bottoms):
        base, exponent = bottom.as_base_exp()
        if not base.is_Symbol or exponent.is_Number:
            continue
        for place, top in enumerate(tops):
            # Only where a term is left free of the power, so that the sum does not
            # share it again for the common factor to take back out.
            if top.is_Add and any(
                _exponent(term.as_powers_dict().get(base, sp.S.Zero) - exponent) == 0
                for term in top.args
            ):
                tops[place] = sp.Add(*(term / bottom for term in top.args))
                bottoms.remove(bottom)
                break
    return tops, bottoms


def _lowered(term: sp.Expr, variable: sp.Symbol, shared: sp.Expr) -> sp.Expr:
    """`term` with the power of `variable` in it lowered by `shared`."""
    rest = [f for f in sp.Mul.make_args(term) if f.as_base_exp()[0] != variable]
    total = term.as_powers_dict().get(variable, sp.S.Zero)
    return sp.Mul(*rest, variable ** _exponent(total - shared))


def _exponent(exponent: sp.Expr) -> sp.Expr:
    """An exponent multiplied out, so that its terms cancel, where that is within reach
    (see `reach`); otherwise as it is."""
    return sp.expand(exponent) if expands_within_reach(exponent) else exponent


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
        factored = _attempt(top, sp.factor_terms)
        if factored is None:
            continue
        common, primitive = factored.as_independent(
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

    Over a denominator with a variable, a sum in the numerator has its common factor
    taken out, as a gcd leaves it: `(n^2 + n)/(x + 1)` is `n*(n + 1)/(x + 1)`, and
    `(4*x + 6)/(x^2 + 1)` is `2*(2*x + 3)/(x^2 + 1)`. This is not full factoring:
    `(x^2 - 1)/(y + 1)` stays. Beside an exponential the common factor is taken out too,
    but for a number: `#e^x*(a*x + a)` is `a*#e^x*(x + 1)`.

    Over a number, a number alone beside a sum in the numerator is multiplied in, as
    sympy multiplies it in anyway, and the integer content of a numerator sum cancels
    against the number: `(x - 1)*(6*x^2 + 12*x)/6` is `(x - 1)*(x^2 + 2*x)`.
    """
    tops, bottoms = _cleared(tops, bottoms)
    if not any(bottom.free_symbols for bottom in bottoms):
        tops, bottoms = _denominators_joined(tops, bottoms)
    if bottoms and all(bottom.is_Integer for bottom in bottoms):
        tops, bottoms = _contents_cancelled(tops, bottoms)
    if any(bottom.free_symbols for bottom in bottoms):
        tops, bottoms = _numbers_taken_out(tops, bottoms)
        tops = [part for top in tops for part in sp.Mul.make_args(_content(top))]
        numbers = [top for top in tops if top.is_Number]
        sums = [top for top in tops if top.is_Add]
        if len(numbers) == len(sums) == 1 == len(tops) - 1 and numbers[0] < 0:
            # The sign of a number beside a lone sum goes into the sum: `(a^2 -
            # 2*x^2)/x`, not `-(2*x^2 - a^2)/x`. An all-negative sum gives it back
            # below.
            tops = [-numbers[0], -sums[0]]
    elif bottoms and len(tops) == 2 and sum(top.is_Number for top in tops) == 1:
        tops = [sp.Add(*map(_folded, sp.Add.make_args(sp.Mul(*tops))))]
    elif any(map(is_exponential, tops)):
        tops = [part for top in tops for part in sp.Mul.make_args(_content(top))]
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
    # Pull the sign out of an all-negative sum, `-z*(b + 2)` not `z*(-b - 2)`, which
    # is also how the text reads back.
    negated = [_all_negated(top) for top in tops]
    if any(negated):
        tops = [-top if flip else top for top, flip in zip(tops, negated)]
        tops.append(sp.Integer(-1) ** sum(negated))
    # The numbers that the steps above took out of sums are one with those beside them.
    under = any(bottom.free_symbols for bottom in bottoms)
    factors = [*tops, *(sp.Pow(bottom, -1) for bottom in bottoms)]
    return _coefficient_spelled(sp.Mul(*factors_with_surds(factors, content_out=under)))


def _denominators_joined(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors over a number with the numeric denominators of the sums above the line
    taken out into it: `(x/6 - y/6)*(y + z)` is `(x - y)*(y + z)/6` and `(x/2 - 1/2)^2` is
    `(x - 1)^2/4`. A power whose denominator would have too many digits to read (see
    `POWER_DIGITS`) stays as it is. Where there is one sum, no power of it and no number
    below, its coefficients decide (see `_coefficient_spelled`)."""
    powers = [top.as_base_exp() for top in tops]
    sums = [
        exponent if base.is_Add and exponent.is_Integer else sp.S.Zero
        for base, exponent in powers
    ]
    if sum(sums) < (1 if bottoms else 2):
        return tops, bottoms
    joined, number = [], sp.S.One
    for top, (base, _), times in zip(tops, powers, sums):
        shared = sp.Integer(_shared_denominator(base.args) if times else 1)
        if shared != 1 and len(str(shared)) * times <= POWER_DIGITS:
            top = sp.Add(*(_multiplied_by(shared, term) for term in base.args)) ** times
            number *= shared**times
        joined.append(top)
    if number == 1:
        return tops, bottoms
    number = sp.Mul(*(top for top in joined if top.is_Rational)) / number
    for bottom in bottoms:
        number = number / bottom if bottom.is_Rational else number
    rest = [top for top in joined if not top.is_Rational]
    below = [bottom for bottom in bottoms if not bottom.is_Rational]
    return [sp.Integer(number.p), *rest], [*below, sp.Integer(number.q)]


def _contents_cancelled(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors over an integer denominator with the part of each numerator sum's
    integer content that divides the denominator cancelled.

    Only what cancels is taken out, so a sum keeps its coefficients otherwise:
    `(x - 1)*(2*x + 4)/6` is `(x - 1)*(x + 2)/3`.
    """
    denominator = int(sp.Mul(*bottoms))
    tops = list(tops)
    for index, top in enumerate(tops):
        if not top.is_Add:
            continue
        content, primitive = top.as_content_primitive()
        if not content.is_Integer:
            continue
        shared = sp.igcd(int(content), denominator)
        if shared == 1:
            continue
        tops[index] = sp.Add(*(term / shared for term in top.args))
        denominator //= shared
    if denominator == int(sp.Mul(*bottoms)):
        return tops, bottoms
    return tops, [] if denominator == 1 else [sp.Integer(denominator)]


def _folded(product: sp.Expr) -> sp.Expr:
    """An integer coefficient that is a power of a power's base, folded into the power.

    Sympy folds `2*2^n` into `2^(n + 1)` but leaves `-2*2^n`, yet `- 2*2^n*u` reads
    back as the former. So the coefficient is folded regardless of sign: `-4*2^n`
    becomes `-2^(n + 2)`, as the next Simplify would read it.
    """
    if not product.is_Mul:
        return product
    coefficient, rest = product.as_coeff_Mul()
    if not (coefficient.is_Integer and abs(coefficient) > 1):
        return product
    factors = list(sp.Mul.make_args(rest))
    for index, factor in enumerate(factors):
        base, exponent = factor.as_base_exp()
        if base.is_Integer and base > 1 and not exponent.is_Number:
            power, exact = integer_log(abs(int(coefficient)), int(base))
            if exact:
                sign = 1 if coefficient > 0 else -1
                others = factors[:index] + factors[index + 1 :]
                return sp.Mul(sign, *others, sp.Pow(base, exponent + power))
    return product


def _cleared(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors with fractional coefficients cleared from sums in the denominator.

    A denominator has no denominators of its own, even numeric: `2/(u/2 + w/2)` is
    `4/(u + w)`, the one canonical form among all scalings. Otherwise the two could
    appear side by side as terms that cancel without looking like it.
    """
    cleared, scale = [], sp.S.One
    for bottom in bottoms:
        base, exponent = bottom.as_base_exp()
        if base.is_Add and exponent.is_Integer and exponent > 0:
            numbers = [term.as_coeff_Mul()[0] for term in base.args]
            if all(number.is_Rational for number in numbers):
                shared = _shared_denominator(base.args)
                if shared != 1 and not explodes(sp.Integer(shared), exponent):
                    base = sp.Add(*(_multiplied_by(shared, term) for term in base.args))
                    scale *= sp.Integer(shared) ** exponent
                    bottom = base**exponent
        cleared.append(bottom)
    if scale == 1:
        return tops, bottoms
    number = sp.Mul(scale, *(top for top in tops if top.is_Number))
    return [number, *(top for top in tops if not top.is_Number)], cleared


def _numbers_taken_out(
    tops: list[sp.Expr], bottoms: list[sp.Expr]
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """The factors with the numeric content of each sum taken out of it, above and below
    the line, and combined into one number in front.

    Derive writes a sum in a quotient with coprime integer coefficients and its content
    in front: `(3 - 4*x)/(2*x^2 + 2)` is `(3 - 4*x)/(2*(x^2 + 1))`, and `(4*x + 6)/(x^2
    + 1)` is `2*(2*x + 3)/(x^2 + 1)`. The contents then cancel: `(2*x + 2)/(4*x^2 + 8)`
    is `(x + 1)/(2*(x^2 + 2))`. A denominator sum gives up its sign with its content,
    while a numerator's sign is settled by `_quotient`.
    """
    number = sp.S.One
    taken_above = []
    for top in tops:
        if top.is_Number:
            number *= top
            continue
        content, rest = _numeric_content(top, False)
        number *= content
        taken_above.append(rest)
    taken_below = []
    for bottom in bottoms:
        if bottom.is_Number:
            number /= bottom
            continue
        content, rest = _numeric_content(bottom, True)
        base, exponent = rest.as_base_exp()
        if _all_negated(base) and exponent.is_Integer:
            content, rest = content * (-1) ** exponent, (-base) ** exponent
        number /= content
        taken_below.append(rest)
    return [number, *taken_above], taken_below


def _numeric_content(factor: sp.Expr, below: bool) -> tuple[sp.Expr, sp.Expr]:
    """The numeric content of a sum, or of a positive integer power of one, and the rest.

    `(4*x + 6)^2` is `4` and `(2*x + 3)^2`. Above the line the content may be a
    fraction, `(x/2 + 1/3)` giving `1/6` and `3*x + 2`; below it only an integer is
    taken, as `_cleared` has already cleared what fractions it can.
    """
    base, exponent = factor.as_base_exp()
    if not (base.is_Add and exponent.is_Integer and exponent > 0):
        return sp.S.One, factor
    content = base.as_content_primitive()[0]
    if not (content.is_Integer if below else content.is_Rational) or content == 1:
        return sp.S.One, factor
    if explodes(content, exponent):
        return sp.S.One, factor
    primitive = sp.Add(*(_divided(term, content) for term in base.args))
    return content**exponent, primitive**exponent


def _divided(term: sp.Expr, number: sp.Rational) -> sp.Expr:
    """`term` divided by `number`, a divisor of its numeric content.

    The content of a sum inside the term counts, but the sum gives up only what the
    term's coefficient can't: in `2*x*(4*y + 6) + 2` the coefficient takes the 2, and in
    `x*(8*y + 12) + 2` the sum does, becoming `x*(4*y + 6) + 1`. Sympy's primitive part
    would take all of a sum's content out, `2*x*(2*y + 3) + 1`, though a coefficient
    keeps it inside where there is no number to divide (see `_collected`).

    A whole number takes the fractions of a sum inside the term with it: `12*x*(1 - y/3)`
    is `4*x*(3 - y)`. Into a sum of numbers it goes as a whole, being one number with it,
    which is written as `surds` does where it is built from square roots.
    """
    coefficient, rest = term.as_coeff_Mul()
    quotient = coefficient / number
    factors = list(sp.Mul.make_args(rest))
    if any(factor.is_Add and is_surd_number(factor) for factor in factors):
        return sp.Mul(*factors_with_surds([quotient, *factors]))
    if quotient.is_Integer:
        for index, factor in enumerate(factors):
            if not factor.is_Add:
                continue
            shared = _shared_denominator(factor.args)
            if quotient % shared:
                continue
            taken = quotient if factor.is_number else shared
            factors[index] = sp.Add(*(taken * part for part in factor.args))
            quotient /= taken
        return _keep_coeff(quotient, sp.Mul(*factors))
    for index, factor in enumerate(factors):
        if factor.is_Add:
            spread = [quotient * part for part in factor.args]
            if all(part.as_coeff_Mul()[0].is_Integer for part in spread):
                factors[index] = sp.Add(*spread)
                return sp.Mul(*factors)
    content, primitive = term.as_content_primitive()
    return _divided(_keep_coeff(content / number, primitive), sp.S.One)


def _multiplied_by(number: int, term: sp.Expr) -> sp.Expr:
    """`term` times a whole number, which goes into it as `_divided` puts one."""
    return _divided(term, sp.Rational(1, number))


def _shared_denominator(terms: Sequence[sp.Expr]) -> int:
    """The least common denominator of the rational coefficients of `terms`."""
    return reduce(sp.ilcm, (term.as_coeff_Mul()[0].q for term in terms), 1)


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


def _all_negated(factor: sp.Expr) -> bool:
    return isinstance(factor, sp.Add) and all(
        term.could_extract_minus_sign() for term in factor.args
    )


def _all_imaginary(factor: sp.Expr) -> bool:
    return isinstance(factor, sp.Add) and all(
        sp.I in sp.Mul.make_args(term) for term in factor.args
    )


def _content(top: sp.Expr) -> sp.Expr:
    if not isinstance(top, sp.Add):
        return top
    (written,), roots = with_root_symbols([top], variables=True)
    content = _attempt(written, sp.factor_terms)
    if isinstance(content, sp.Mul) and not content.as_coeff_Mul()[1].is_Add:
        return content.xreplace(roots)
    return top


def _coefficient_spelled(product: sp.Expr) -> sp.Expr:
    """A product containing one sum, with its rational coefficient inside or in front.

    Inside if that gives some term an integer coefficient, as in Derive's answer to
    the manual's difference equation, `(m^2/2 + m/2 + 1)*(m - 1)!`. In front if the
    fraction would go under every term: `x*(x - 1)/2`. Also in front if the product
    has a non-numeric denominator, so the sum keeps integer coefficients:
    `(4*x + 3)/(2*(x + 1)^2)`, not `(2*x + 3/2)/(x + 1)^2`.

    The terms' common denominator is taken out first, so `x*(x/2 - 1/2)` also becomes
    `x*(x - 1)/2`, and the product has one form regardless of input.
    """
    if not product.is_Mul:
        return product
    coefficient, rest = product.as_coeff_Mul()
    factors = sp.Mul.make_args(rest)
    sums = [factor for factor in factors if factor.is_Add]
    if not coefficient.is_Rational or len(factors) < 2 or len(sums) != 1:
        return product
    others = [factor for factor in factors if not factor.is_Add]
    # The sign stays in front rather than negating every term of the sum.
    sign = -1 if coefficient < 0 else 1
    coefficient = abs(coefficient)
    terms = list(sums[0].args)
    numbers = [term.as_coeff_Mul()[0] for term in terms]
    if not all(number.is_Rational for number in numbers):
        return product
    shared = _shared_denominator(terms)
    if shared != 1:
        terms = [_multiplied_by(shared, term) for term in terms]
        coefficient = coefficient / shared
    under = any(map(_under_the_line, others))
    if under:
        # The number common to the sum's terms goes in front, where it cancels with
        # the denominator: `(4*x + 6)/y` is `2*(2*x + 3)/y` and `(4*x + 6)/(4*y)` is
        # `(2*x + 3)/(2*y)`. A term's number includes content inside brackets or
        # denominators: `(2*b - 2*c)*u` has a 2, `4/(2*v + 2)` is `2/(v + 1)`.
        contents = [term.as_content_primitive() for term in terms]
        if all(content.is_Integer for content, _ in contents):
            common = reduce(sp.igcd, (content for content, _ in contents), 0)
            if common != 1 or shared != 1:
                terms = [content / common * rest for content, rest in contents]
                coefficient = coefficient * common
    rewritten = terms != list(sums[0].args)
    if coefficient.q == 1:
        if not under and not any(
            other.free_symbols or sp.fraction(other)[0] != 1 for other in others
        ):
            # An integer beside only denominators with no variable goes into the
            # sum, matching `_quotient` and how it reads back.
            if not rewritten and coefficient == 1:
                return product
            spread = sp.Add(*(_folded(coefficient * term) for term in terms))
            return sp.Mul(sign, *others, spread)
        if not rewritten:
            return product
        return sp.Mul(sign * coefficient, *others, sp.Add(*terms))
    spread = [coefficient * term for term in terms]
    if not under and any(term.as_coeff_Mul()[0].is_integer for term in spread):
        return sp.Mul(sign, *others, sp.Add(*spread))
    return sp.Mul(sign * coefficient, *others, sp.Add(*terms))


def _under_the_line(factor: sp.Expr) -> bool:
    """Whether the factor is a power with a negative numeric exponent, written in the
    denominator. `y^(-n)` and `#e^(-x)` don't qualify."""
    exponent = factor.as_base_exp()[1]
    return bool(exponent.is_Number and exponent.is_negative)


def _divides(divisor: sp.Expr, denominator: sp.Expr) -> bool:
    """Whether `denominator` is a multiple of `divisor`, but for a number."""
    return divisor.is_number or not (
        sp.fraction(sp.cancel(denominator / divisor))[1].free_symbols
    )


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
    combined = _attempt(term, sp.together)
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


def _over_one_denominator(total: sp.Basic) -> sp.Basic:
    """A sum whose terms are all over powers of the same base, combined over it.

    For a sum that isn't a rational function of its generator, a repeated denominator
    is still worth combining, since the lower power divides the higher: `x^2/(1 -
    x^2)^(3/2) + 1/SQRT(1 - x^2)` is `1/(1 - x^2)^(3/2)`, Derive's answer to
    `DIF(x/SQRT(1 - x^2), x)`. (Derive leaves that sum alone when authored; of the two
    fixed points, this picks the one it gives to the derivative.)

    Every term must have the denominator, and combining must shorten the sum. The
    first rules out `b*SQRT(b^2 - 4*a*c)/(4*a) - c*LN(b + SQRT(b^2 - 4*a*c)) -
    b^2/(4*a)`, Derive's answer to an integral. The second rules out `x/SQRT(x + 1) +
    1/(x + 1)` over `(x + 1)^(3/2)`.
    """
    if not total.is_Add:
        return total
    bases = set()
    roots: set[sp.Basic] | None = None
    for term in total.args:
        if not isinstance(term, sp.Expr):
            return total
        denominator = sp.fraction(term)[1]
        if denominator == 1:
            return total
        bases.add(denominator.as_base_exp()[0])
        found = {
            base
            for base, exponent in (
                factor.as_base_exp() for factor in sp.Mul.make_args(denominator)
            )
            if exponent.is_Rational and not exponent.is_Integer and base.free_symbols
        }
        roots = found if roots is None else roots & found
    if len(bases) != 1 and not roots:
        return total
    combined = _attempt(total, sp.together)
    if combined is not None and roots:
        combined = _attempt(combined, lambda found: _radicands_divided(found, roots))
    if combined is None or sp.count_ops(combined) >= sp.count_ops(total):
        return total
    return combined


def _radicands_divided(quotient: sp.Expr, radicands: set[sp.Basic]) -> sp.Expr:
    """`quotient` with each of `radicands` divided out of its numerator as often as it
    divides, each time raising the radicand's power below by one.

    `t*(r^2 - t^2)/(r^2*SQRT(r^2 - t^2))` is `t*SQRT(r^2 - t^2)/r^2`. For an integer
    `k`, `u^k*u^e` is `u^(k + e)` for every `u` and principal power `u^e`, so this holds
    wherever the quotient is defined.
    """
    numerator, denominator = sp.fraction(quotient)
    for radicand in radicands:
        for _ in range(_DIVISIONS):
            divided = sp.cancel(numerator / radicand)
            if sp.fraction(divided)[1].free_symbols:
                break
            numerator, denominator = divided, denominator / radicand
    return numerator / denominator


#: The most times `_radicands_divided` divides a radicand out of a numerator.
_DIVISIONS = 4


# -- freezing what is free of the generator --------------------------------------


class _Holder:
    """Placeholders for one sum's coefficients, and the map back.

    Each distinct coefficient gets one placeholder, so the same quantity in two terms
    is the same symbol to gcd and collecting: `x*(a + b) + (a + b)` has one
    coefficient, not two that happen to be equal.

    `symbol` is the symbol to do the algebra in: the generator itself where it is a
    variable or a sealed kernel, or else a placeholder sealing it, a power to a symbolic
    exponent, so that nothing reaches inside it. Where the generator stands under roots,
    whose exponents have the common denominator `order`, it is `t =
    generator^(1/order)`, of which the generator is the power `t^order`.
    """

    def __init__(self, generator: sp.Basic | None, order: int = 1) -> None:
        self.held: dict[sp.Symbol, sp.Basic] = {}
        self.placeholders: dict[sp.Basic, sp.Dummy] = {}
        self.generator = generator
        self.order = order
        self.symbol = generator
        if order > 1:
            self.symbol = sp.Dummy("root")
            self.held[self.symbol] = generator ** sp.Rational(1, order)
        elif generator is not None and not isinstance(generator, sp.Symbol):
            self.symbol = self.sealing(generator)

    def hold(self, expression: sp.Basic) -> sp.Basic:
        # Numbers aren't held, so `(2 + 3)^2` still evaluates to 25.
        if expression.is_number:
            return expression
        placeholder = self.placeholders.get(expression)
        if placeholder is None:
            placeholder = self.placeholders[expression] = sp.Dummy()
            self.held[placeholder] = expression
        return placeholder

    def sealing(self, kernel: sp.Basic) -> sp.Symbol:
        """The placeholder sealing `kernel`, which holds the generator."""
        placeholder = self.placeholders.get(kernel)
        if placeholder is None:
            placeholder = self.placeholders[kernel] = Sealed(kernel)
            self.held[placeholder] = kernel
        return placeholder

    def frozen(self, expression: sp.Basic) -> sp.Basic:
        """`expression` with the generator written over `symbol` and every maximal part
        free of it replaced by a placeholder.

        In a sum or product, all parts free of the generator share one placeholder, so
        `x + 2*y + 1` becomes `x + d` and `(x + 2*y + 1)^3` about `x` is in powers of
        `2*y + 1`. A product's numeric factor stays outside, being the coefficient
        collecting looks for, as does a power's numeric exponent. Heads binding their own
        variable are replaced whole, generator and all; see `expanding._BOUND`.
        """
        generator = self.generator
        if expression == generator:
            return self.symbol**self.order
        if not _holds(expression, generator) or isinstance(expression, _BOUND):
            return self.hold(expression)
        if isinstance(expression, Sealed):
            # A kernel holding the generator, as `LN(x)` holds `x`: no coefficient.
            return expression
        if isinstance(expression, (sp.Add, sp.Mul)):
            involved, free = [], []
            for argument in expression.args:
                (involved if _holds(argument, generator) else free).append(argument)
            parts = [self.frozen(argument) for argument in involved]
            if isinstance(expression, sp.Mul):
                numbers = [part for part in free if part.is_Number or part is _UNIT]
                parts.extend(numbers)
                free = [argument for argument in free if argument not in numbers]
            if free:
                parts.append(self.hold(expression.func(*free)))
            return expression.func(*parts)
        if isinstance(expression, sp.Pow):
            base, exponent = expression.args
            if base == generator and exponent.is_Rational:
                return self.symbol ** (self.order * exponent)
            if _holds(exponent, generator):
                exponent = self.frozen(exponent)
            elif not exponent.is_Number:
                exponent = self.hold(exponent)
            return sp.Pow(self.frozen(base), exponent)
        if not expression.args:
            return self.hold(expression)
        if self.order > 1:
            # A call holds the generator itself, not its root: `ABS(x)`.
            return self.sealing(expression)
        return expression.func(*map(self.frozen, expression.args))


def _thaws_back(frozen: sp.Basic, holder: _Holder, terms: list[sp.Basic]) -> bool:
    """Whether restoring the placeholders gives back the frozen terms.

    `_frozen` rebuilds unknown heads from rewritten arguments, and a head that doesn't
    survive that loses content (a `RootSum` once lost its sum entirely). If the check
    fails, the terms are left as is.
    """
    try:
        return frozen.xreplace(holder.held) == sp.Add(*terms)
    except Exception:
        return False


def _holds(expression: sp.Basic, generator: sp.Basic) -> bool:
    """Whether `expression` depends on `generator`, through the kernels sealed in it
    too: `LN(x)` holds `x`."""
    if isinstance(generator, sp.Symbol) and not isinstance(generator, Sealed):
        return generator in variables(expression)
    if expression.has(generator):
        return True
    inner = kernel_of(generator)
    return any(
        isinstance(symbol, Sealed) and symbol.kernel.has(inner)
        for symbol in expression.free_symbols
    )


def _sealed_holding(expression: sp.Basic, generator: sp.Symbol) -> bool:
    """Whether a frozen `expression` has a sealed kernel holding the generator, other
    than the generator itself: `_frozen` holds every other as a coefficient."""
    return any(
        isinstance(symbol, Sealed) and symbol != generator
        for symbol in expression.free_symbols
    )


def _frozen_holds(expression: sp.Basic, generator: sp.Symbol) -> bool:
    """Whether a frozen `expression` holds the generator, itself or in a kernel."""
    return expression.has(generator) or _sealed_holding(expression, generator)


def _kernels(expression: sp.Basic) -> set[sp.Basic]:
    """The maximal parts of `expression` that are not sums, products or powers.

    Powers with rational exponents are looked through, so `(x + 1)^(3/2)` and `SQRT(x
    + 1)` both have kernel `x` and can share a denominator. A power with a non-numeric
    exponent, like `(1 + i)^n`, is a kernel itself, as is a sealed one.
    """
    if isinstance(expression, (sp.Add, sp.Mul)):
        return {kernel for argument in expression.args for kernel in _kernels(argument)}
    if isinstance(expression, sp.Pow) and expression.exp.is_Rational:
        return _kernels(expression.base)
    if isinstance(expression, Sealed):
        return {expression}
    if not expression.free_symbols or isinstance(expression, sp.Dummy):
        return set()
    return {expression}


def _unified_kernels(total: sp.Add) -> sp.Basic:
    """`total` with kernels differing only in how their arguments are written unified.

    Products aren't multiplied out, so two normal-form arguments can be the same
    polynomial written differently: `2*x*(y + 1) + y` and `x*(2*y + 2) + y`. Their
    calls then look distinct, and `#e^(2*x*(y + 1) + y) - #e^(2*x*y + 2*x + y)` would
    not cancel. Each such group is replaced by its shortest member. Returns `total`
    itself if nothing is unified.
    """
    groups: dict[tuple, list[sp.Basic]] = {}
    for kernel in _calls(total):
        inner = kernel_of(kernel)
        if not all(expands_within_reach(a) for a in inner.args):
            continue
        try:
            key = (inner.func, tuple(multiplied_out(a) for a in inner.args))
        except Exception:
            continue
        group = groups.setdefault(key, [])
        if kernel not in group:
            group.append(kernel)
    replacements = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        chosen = min(
            group,
            key=lambda k: (sp.count_ops(kernel_of(k)), sp.default_sort_key(kernel_of(k))),
        )
        replacements.update({k: chosen for k in group if k != chosen})
    if not replacements:
        return total
    return total.xreplace(replacements)


def _calls(expression: sp.Basic) -> list[sp.Basic]:
    """The function calls and symbolic powers in `expression` containing a variable,
    sealed or not.

    Like the walk, this doesn't look inside heads that bind a variable.
    """
    found = []
    if isinstance(expression, Sealed):
        held = sealing.kind(expression.kernel) in (sealing.ANSWER, sealing.CALCULUS)
        return found if held else [expression]
    if isinstance(expression, _BOUND) or expression.is_Atom:
        return found
    if isinstance(expression, (sp.Function, sp.exp)) or (
        isinstance(expression, sp.Pow) and not expression.exp.is_Number
    ):
        if expression.free_symbols and isinstance(expression, sp.Expr):
            found.append(expression)
    for argument in expression.args:
        found.extend(_calls(argument))
    return found


def _is_compound(term: sp.Basic) -> bool:
    """Whether a term has a sum as a factor, or a power of one to a positive integer or to
    a symbolic exponent."""
    for factor in sp.Mul.make_args(term):
        base, exponent = factor.as_base_exp()
        if base.is_Add and (
            exponent > 0 if exponent.is_Integer else not exponent.is_number
        ):
            return True
    return False


def _positive_powers(term: sp.Basic) -> dict[sp.Basic, sp.Basic]:
    """A term's numerator factors containing a variable, as a base-to-exponent map."""
    powers: dict[sp.Basic, sp.Basic] = {}
    for factor in sp.Mul.make_args(term):
        base, exponent = factor.as_base_exp()
        if not exponent.is_Number:
            # A power with a non-numeric exponent is shared whole: `(1 + i)^n`, not
            # some power of `1 + i`.
            base, exponent = factor, sp.S.One
        if not base.free_symbols:
            continue
        if exponent.is_Rational and exponent > 0:
            powers[base] = powers.get(base, sp.S.Zero) + exponent
    return powers


def _divided_out(
    quotients: list[sp.Basic],
    shares: list[dict[sp.Basic, sp.Basic]],
    common: dict[sp.Basic, sp.Basic],
) -> bool:
    """Whether each quotient has less of each common factor than its term had."""
    for quotient, share in zip(quotients, shares, strict=True):
        left = _positive_powers(quotient)
        if any(left.get(base, sp.S.Zero) >= share[base] for base in common):
            return False
    return True


def _without(term: sp.Basic, common: dict[sp.Basic, sp.Basic]) -> sp.Basic:
    """`term` divided by the product of `common`'s powers, factor by factor as
    `_positive_powers` takes them apart, so that a factor goes even where its written
    form isn't the one sympy would cancel: `-2*t` in an exponent may be written
    `(-1)*2*t`, so that `#e^(-2*t)/#e^(-2*t)` stays."""
    left = dict(common)
    factors = []
    for factor in sp.Mul.make_args(term):
        base, exponent = factor.as_base_exp()
        if not exponent.is_Number:
            base, exponent = factor, sp.S.One
        taken = left.pop(base, None)
        if taken is None:
            factors.append(factor)
        elif exponent != taken:
            factors.append(base ** (exponent - taken))
    if left:
        return term / sp.Mul(*(base**exponent for base, exponent in left.items()))
    return sp.Mul(*factors)


# -- sizes ---------------------------------------------------------------------


def _hidden_from_division(
    expression: sp.Basic, hidden: dict[sp.Basic, sp.Basic]
) -> sp.Basic:
    """`expression` with each non-integer power of a base with a variable in its
    denominator, and each reciprocal exponential, replaced by a symbol, recorded in
    `hidden`."""
    if not expression.free_symbols or expression.is_Atom:
        return expression
    if isinstance(expression, sp.Pow) and not expression.exp.is_Integer:
        if sp.denom(sp.together(expression.base)).free_symbols:
            return hidden.setdefault(expression, sp.Dummy())
    if is_exponential(expression) and _denominator(expression):
        return hidden.setdefault(expression, sp.Dummy())
    return expression.func(
        *(_hidden_from_division(argument, hidden) for argument in expression.args)
    )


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
    if sp.count_ops(expanded) > 2 * sp.count_ops(number) + _GROWTH:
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
        if sp.gcd(top, bottom).is_Rational:
            return value
        return sp.cancel(value)

    cancelled = _attempt(number, divided)
    return number if cancelled is None else cancelled


#: Operations a number may gain by `_arithmetic` multiplying it out, beyond doubling.
_GROWTH = 20


def _rebuilt(expression: sp.Basic) -> sp.Basic:
    """Every sum and product in `expression` rebuilt with evaluation.

    A rewrite may return an unevaluated product such as `(SQRT(2) + SQRT(2)*#i)/2`, a
    number in front of a sum, which the notation can't represent: it reads back
    distributed.
    """
    if not expression.args or isinstance(expression, _BOUND):
        return expression
    arguments = [_rebuilt(argument) for argument in expression.args]
    if all(new is old for new, old in zip(arguments, expression.args)):
        if not isinstance(expression, (sp.Add, sp.Mul)):
            return expression
    return expression.func(*arguments)


def _attempt(expression, rewrite):
    """`rewrite(expression)`, or None if it fails or runs out of work (see
    `budget.NORMALIZING`)."""
    try:
        candidate = within(budget.NORMALIZING, lambda: rewrite(expression))
    except Exception:
        return None
    return candidate if isinstance(candidate, sp.Basic) else None
