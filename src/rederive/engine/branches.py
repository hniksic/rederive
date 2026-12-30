"""Worksheet powers whose value can differ from a SymPy principal power.

Every ordinary Pow means the principal power, including powers generated
by algebra and calculus. Only a worksheet exponent (or a substitution
into one) selects a different sheet. This distinction must survive even
an operation such as a matrix determinant that uses ordinary SymPy
multiplication internally.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import sympy as sp

from rederive.engine import positivity
from rederive.engine.reach import explodes
from rederive.engine.signs import real_where_defined


def needs_real_choice(base: sp.Expr, exponent: sp.Expr) -> bool:
    """Could worksheet ^ give a different result now or after substitution?

    An even denominator or a provably irrational exponent always uses
    the principal sheet. A principal power of exponent strictly between
    -1 and 1 cannot lie on the negative real ray.
    """
    if exponent.is_Rational:
        if exponent.q == 1 or exponent.q % 2 == 0:
            return False
    elif exponent.is_integer or exponent.is_rational is False:
        return False
    if base.is_Pow and base.exp.is_Rational and -1 < base.exp < 1:
        return False
    return base.is_extended_real is not False and not positivity.nonnegative(base)


class RealPower(sp.Function):
    """u^(p/q) for q odd, or u^a while a can specialize to such an exponent.

    An operand like LN(x) may later become negative real or complex.
    The sign/absolute value representation is valid only on the real
    line. While undecided, both operands remain visible to substitution.
    """

    nargs = 2

    @classmethod
    def eval(cls, base: sp.Expr, exponent: sp.Expr) -> sp.Expr | None:
        if explodes(base, exponent):
            return None
        if not needs_real_choice(base, exponent):
            return base**exponent
        if exponent.is_Rational:
            if positivity.nonpositive(base):
                return sp.S.NegativeOne**exponent.p * (-base)**exponent
            if (
                isinstance(base, cls) and base.exp.is_Rational
                or base.is_Pow and base.exp.is_Integer
            ) and real_where_defined(base.base):
                return cls(base.base, base.exp * exponent)
            if base.is_Mul:
                c, rest = base.as_coeff_Mul(rational=True)
                # Positive scaling preserves the phase even when
                # rest may be complex. Flipping the sign needs a
                # radicand known to be real.
                if c != 1 and (c > 0 or real_where_defined(rest)):
                    return cls(c, exponent) * cls(rest, exponent)
        elif exponent.as_coeff_Mul()[0].is_negative:
            # Opposite exponents are reciprocals on either sheet.
            return 1 / cls(base, -exponent)
        return None

    @property
    def base(self) -> sp.Expr:
        return self.args[0]

    @property
    def exp(self) -> sp.Expr:
        return self.args[1]

    def _eval_is_extended_real(self) -> bool | None:
        if self.exp.is_Rational and real_where_defined(self.base):
            return True

    def _eval_is_finite(self) -> bool | None:
        if self.exp.is_Rational and self.base.is_finite and (
            self.exp > 0 or self.base.is_zero is False
        ):
            return True

    def _eval_is_extended_nonnegative(self) -> bool | None:
        if (
            self.exp.is_Rational and self.exp.p % 2 == 0
            and real_where_defined(self.base) and (self.exp > 0 or self.base.is_zero is False)
        ):
            return True

    def _eval_power(self, n: sp.Expr) -> sp.Expr | None:
        if not self.exp.is_Rational:
            return None
        if n.is_Integer:
            return RealPower(self.base, self.exp * n)
        if n.is_Rational and self.exp.p % 2 == 0 and real_where_defined(self.base):
            return sp.Abs(self.base)**(self.exp * n)
        return None

    def _eval_derivative(self, symbol: sp.Symbol) -> sp.Expr | None:
        if self.exp.has(symbol):
            return None
        return self.exp * RealPower(self.base, self.exp - 1) * self.base.diff(symbol)

    def _eval_rewrite_as_Abs(self, base, exponent, **hints):
        """A faithful ordinary SymPy expression wherever u is real."""
        if exponent.is_Rational and real_where_defined(base):
            return sp.sign(base)**(exponent.p % 2) * sp.Abs(base)**exponent
        return None

    def _eval_nseries(self, x, n, logx, cdir=0):
        ordinary = self.rewrite(RealPower, sp.Abs)
        if ordinary.has(RealPower):
            raise NotImplementedError
        return ordinary._eval_nseries(x, n, logx, cdir=cdir)


def entire(value: sp.Basic, variables: set[sp.Basic]) -> bool:
    """Whether `value` is an entire function of `variables`, by its form: built from
    them and finite numbers by sums, products, powers to nonnegative integers, powers of
    nonzero rationals and `#e`, and EXP, SIN, COS, SINH and COSH. Anything else, a
    variable in a denominator, under a root or in a logarithm, isn't recognized."""
    if not value.free_symbols:
        return bool(value.is_number) and not value.has(
            sp.oo, sp.S.NegativeInfinity, sp.zoo, sp.nan
        )
    if isinstance(value, sp.Symbol):
        return value in variables
    if isinstance(value, (sp.Add, sp.Mul)):
        return all(entire(term, variables) for term in value.args)
    if isinstance(value, sp.Pow):
        base, exponent = value.args
        if isinstance(exponent, sp.Integer) and exponent >= 0:
            return entire(base, variables)
        constant = base is sp.E or (isinstance(base, sp.Rational) and not base.is_zero)
        return constant and entire(exponent, variables)
    if isinstance(value, (sp.exp, sp.sin, sp.cos, sp.sinh, sp.cosh)):
        return entire(value.args[0], variables)
    return False


def phases_at_cut(
    expression: sp.Basic, points: Mapping[sp.Basic, sp.Basic]
) -> Iterator[tuple[sp.Basic, sp.Basic, sp.Basic]]:
    """Phases whose ordinate varies and may reach the nonpositive real axis.

    The value on the negative axis is pi even when the path arrives from below.
    Return both coordinates so a limit can follow the path instead of substituting.
    """
    if not expression.has(sp.arg, sp.atan2):
        return
    for phase in expression.atoms(sp.arg, sp.atan2):
        if not phase.free_symbols.intersection(points):
            continue
        if isinstance(phase, sp.arg):
            x, y = phase.args[0].as_real_imag()
        else:
            y, x = phase.args
        if not y.has(*points) or positivity.nonzero(y.subs(points)):
            continue
        if not positivity.positive(x.subs(points)):
            yield phase, x, y


def _horizontal_logs(total: sp.RootSum, points: Mapping[sp.Basic, sp.Basic]) -> bool:
    """Whether the only variation in the summand is LN(x - t) away from every pole.

    For real x the imaginary part of x - t is constant. A nonreal root stays off the
    cut, and a real root keeps the argument on the same real half-axis locally.
    """
    if len(points) != 1:
        return False
    ((x, point),) = points.items()
    (t,), body = total.fun.args
    if not x.is_real or not point.is_real or x == t or x in total.poly.free_symbols:
        return False
    _, varying = body.as_independent(x, as_Add=False)
    return varying == sp.log(x - t) and positivity.nonzero(total.poly.as_expr(point))


def fixed_sheets(
    expression: sp.Basic, points: Mapping[sp.Basic, sp.Basic], direction: str = "+-"
) -> bool:
    """A sufficient proof for local calculus to keep the sheet fixed.

    On the negative real ray two things may change the sheet arbitrarily
    close to the center. A variable exponent may become an odd fraction
    (try (-1)^x along 1/(2n+1) and 2/(2n+1)). Even a fixed odd root may
    approach the ray through complex values, as in (-1 + i*x)^(1/3).
    The latter issue also applies to the principal logarithm and all
    principal powers defined through it. On a real path the principal
    argument on the negative axis stays pi, even for a varying exponent.
    """
    if not expression.has(RealPower, sp.Pow, sp.log):
        return True
    # Cover each local path by the appropriate real half-line, or
    # the whole real axis where a side cannot be chosen.
    path = {}
    for variable, point in points.items():
        if point.is_positive or point.is_zero and direction == "+":
            path[variable] = sp.Dummy(positive=True)
        elif point.is_negative or point.is_zero and direction == "-":
            path[variable] = sp.Dummy(negative=True)
        elif point.is_extended_real:
            path[variable] = sp.Dummy(real=True)
        else:
            path[variable] = sp.Dummy()
    nodes = sp.preorder_traversal(expression)
    for node in nodes:
        if isinstance(node, sp.RootSum) and _horizontal_logs(node, points):
            nodes.skip()
            continue
        if not isinstance(node, (RealPower, sp.Pow, sp.log)):
            continue
        if isinstance(node, sp.Pow) and node.exp.is_integer:
            continue
        argument = node.args[0]
        varying_choice = isinstance(node, RealPower) and node.exp.has(*points)
        if not varying_choice and not argument.has(*points):
            continue
        base = argument.xreplace(path)
        if not varying_choice and real_where_defined(base):
            continue
        if positivity.positive(base):
            continue
        # At a finite point an entire function is continuous, so a
        # value off the closed negative ray certifies a neighborhood.
        if not all(p.is_finite for p in points.values()) or not entire(
            argument, argument.free_symbols
        ):
            return False
        center = argument.subs(points)
        if not center.is_finite or not (
            positivity.positive(center) or positivity.nonzero(sp.im(center))
        ):
            return False
    return True
