"""Euler coordinates for rational expressions in waves.

Both the harmonic calculation and the one-axis WaveRatio use laurent.
The polynomial variables exp(i*t) are temporary. Each retains the
frequency t it represents. A WaveRatio then forgets the original
lattice by reducing the surviving exponent support.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from math import gcd
from typing import NamedTuple

import sympy as sp
from sympy.functions.elementary.trigonometric import TrigonometricFunction

from rederive.engine.coordinates import bounded_dense, bounded_polynomial, support
from rederive.engine.generators import is_kernel, kernel_names, operands
from rederive.engine.reach import expanded_terms, operation_count

AXES = 3
MULTIPLE_ANGLE = 12

# Limits on the scratch polynomials and the resulting Fourier series.
# In particular the multiple of a phase is bounded *before* exponentiation.
_DEGREE = 192
_ORDER = 24
_BITS = 8192
_Z = sp.Symbol("_z")
_ONE = sp.Poly(1, _Z, domain=sp.QQ_I)


class Wave(NamedTuple):
    """The angle of a circular function, or the amplitude and angle of A*exp(i*t)."""

    angle: sp.Expr
    amplitude: sp.Expr | None = None


type Waves = dict[sp.Expr, Wave]


#: The input and expansion limits of both circle and Laurent arithmetic.
WAVE_OPERATIONS = 400
WAVE_TERMS = 2000


def bounded_ratio(value: sp.Basic) -> bool:
    """Bound coefficient growth before expanding a rational expression."""
    bare = value.xreplace(kernel_names([value], rational=True))
    parts = sp.fraction(sp.together(bare))
    return all(bounded_polynomial(p, WAVE_TERMS) for p in parts)


def frequencies(waves: Waves) -> tuple[dict, list]:
    """The rational coordinates of all angles and their common axes."""
    primitive = {}
    for call, wave in waves.items():
        t = wave.angle
        shift = t.coeff(sp.pi) if t.is_Add else sp.S.Zero
        shift = shift if shift.is_Rational else sp.S.Zero
        n, unit = (t - shift*sp.pi).as_content_primitive()
        if unit.could_extract_minus_sign():
            n, unit = -n, -unit
        primitive[call] = (n, unit, shift)
    if len({u for _, u, _ in primitive.values()}) == 1:
        # Multiples of an entire sum still require just one generator.
        parts = {c: {u: n} for c, (n, u, _) in primitive.items()}
        for c, (_, _, shift) in primitive.items():
            if shift:
                parts[c][sp.pi] = shift
    else:
        parts = {}
        for call, wave in waves.items():
            angle = wave.angle
            # x*y, y and y*(x-1) span two axes.
            if angle.is_Mul and expanded_terms(angle) <= MULTIPLE_ANGLE:
                angle = sp.expand_mul(angle, deep=False)
            parts[call] = angle.as_coefficients_dict()
    return parts, list(sp.ordered({u for row in parts.values() for u in row}))


def _images(waves: Waves, single: bool) -> tuple[dict, dict] | None:
    """Map all participating leaves into one Laurent ring. The inverse
    map records the angle of a unit step on each frequency axis."""
    parts, axes = frequencies(waves)
    # A rational multiple of pi with a known sine and cosine is a
    # coefficient of the series, not an independent frequency.
    rotations = {}
    if sp.pi in axes:
        for call, row in parts.items():
            turns = row.get(sp.pi, sp.S.Zero)
            if single:
                # The Gaussian field contains quarter turns. For a
                # tangent the square of the rotation suffices.
                multiple = 4 if isinstance(call, (sp.tan, sp.cot)) else 2
                if not (multiple * turns).is_Integer:
                    return None
            offset = sp.pi * turns
            rotation = sp.cos(offset) + sp.I * sp.sin(offset)
            if rotation.has(TrigonometricFunction):
                return None
            rotations[call] = rotation
        axes.remove(sp.pi)
    if single and (len(axes) != 1 or not axes[0].free_symbols):
        return None
    if not axes or len(axes) > AXES:
        return None
    steps = [
        reduce(sp.gcd, (abs(row[u]) for row in parts.values() if u in row))
        for u in axes
    ]
    symbols = [_Z] if single else [sp.Dummy("z") for _ in axes]
    images = {}
    for call, row in parts.items():
        powers = [row.get(u, 0) / step for u, step in zip(axes, steps)]
        if sum(map(abs, powers)) > (_DEGREE // 2 if single else MULTIPLE_ANGLE):
            return None
        rising = sp.Mul(*(z**n for z, n in zip(symbols, powers)))
        unit = rotations.get(call, sp.S.One)
        amplitude = waves[call].amplitude
        if amplitude is None:
            forward, backward = unit, unit.conjugate()
            if single and isinstance(call, (sp.tan, sp.cot)) and unit != 1:
                # Multiplying both Euler terms by the same rotation
                # leaves the tangent unchanged. An eighth turn now
                # has Gaussian coefficients without a square root.
                forward, backward = sp.expand(unit**2), sp.S.One
            images[call] = wave_as_power(call, forward*rising, backward/rising, sp.I)
        else:
            images[call] = amplitude * unit * rising
    return images, {z: step * u for z, step, u in zip(symbols, steps, axes)}


def _cancelled(
    lifted: sp.Expr, symbols: tuple[sp.Symbol, ...], single: bool,
) -> tuple[sp.Expr, sp.Expr] | None:
    """Cancel Laurent polynomials before determining the remaining axes."""
    reduced = sp.together(lifted)
    if not single:
        # A series can leave its monomial denominator as an exponent
        # shift. For a durable pair every common z must be removed
        # before computing the gcd of the surviving exponents.
        top, bottom = sp.fraction(reduced)
        poly = sp.Poly(bottom, *symbols)
        varying = [z for z, powers in zip(symbols, zip(*poly.monoms()))
                   if min(powers) != max(powers)]
        if not varying:
            return top, bottom
        # Keep unrelated harmonics out of a fraction. The separate groups
        # can be collected without introducing that pole into their coefficients.
        if lifted.is_Add and lifted.as_independent(*varying)[0].has(*symbols):
            return None
    return cancel_ratio(reduced, symbols, single=single)


def cancel_ratio(
    value: sp.Expr, waves: tuple[sp.Expr, ...], *, single: bool = False,
) -> tuple[sp.Expr, sp.Expr] | None:
    """Use SymPy's sparse ring and check the size before a dense gcd.

    Keep coefficients and Laurent variables in the same polynomial
    ring. In SymPy 1.14 and 1.15.0rc3, univariate division over a
    polynomial coefficient ring raises entire symbolic coefficients
    to powers at every step on the third derivative in TAYLOR_SOLVE.
    """
    coefficients = sp.ordered(value.free_symbols.difference(waves))
    options = dict(domain=sp.QQ_I) if single else {}
    _, (p, q) = sp.sring(sp.fraction(value), *coefficients, *waves, **options)
    if not q or (min(len(p), len(q)) > 1 and not (bounded_dense(p) and bounded_dense(q))):
        return None
    if single:
        if max(p.degree(), q.degree()) > _DEGREE:
            return None
        for part in (p, q):
            for amount in part.values():
                for c in (amount.x, amount.y):
                    if max(int(c.numerator).bit_length(), int(c.denominator).bit_length()) > _BITS:
                        return None
    p, q = p.cancel(q)
    return p.as_expr(), q.as_expr()


def wave_as_power(
    call: sp.Basic, rising: sp.Basic, falling: sp.Basic, imaginary: sp.Basic
) -> sp.Basic:
    """Euler's formula, shared by harmonics and exact angles in a cyclotomic field."""
    head = call.func
    if head in (sp.cos, sp.sec):
        cosine = (rising + falling) / 2
        return cosine if head is sp.cos else 1 / cosine
    sine = (rising - falling) / (2 * imaginary)
    if head is sp.sin:
        return sine
    if head is sp.csc:
        return 1 / sine
    cosine = (rising + falling) / 2
    if head is sp.tan:
        return sine / cosine
    if head is sp.cot:
        return cosine / sine
    raise KeyError(head)


def laurent(
    expression: sp.Expr, waves: Waves, *, single: bool = False,
) -> tuple[sp.Expr, sp.Expr, dict] | None:
    """The common Euler homomorphism, denominator clearing and cancellation.

    The one-axis coefficient field has a separate degree and bit bound.
    A general Laurent calculation also needs the dense multivariate
    limits on axes, multiplication and gcd.
    """
    if operation_count(expression) > WAVE_OPERATIONS:
        return None
    if single:
        if any(w.amplitude not in (None, 1) for w in waves.values()):
            return None
        for node in operands([expression], rational=True):
            if node.is_Rational:
                if max(abs(node.p).bit_length(), node.q.bit_length()) > _BITS:
                    return None
            elif node.is_Pow and node.exp.is_Integer and abs(node.exp) > _DEGREE:
                return None
            elif is_kernel(node, rational=True) and node not in waves and node != sp.I:
                return None
    elif any(p.base.has(*waves) and abs(p.exp) > MULTIPLE_ANGLE for p in expression.atoms(sp.Pow)):
        return None
    maps = _images(waves, single)
    if maps is None:
        return None
    images, axes = maps
    lifted = expression.xreplace(images)
    if lifted.has(sp.zoo, sp.nan) or not bounded_ratio(expression) or not bounded_ratio(lifted):
        return None
    reduced = _cancelled(lifted, tuple(axes), single)
    if reduced is None or any(part.has(sp.zoo, sp.nan) for part in reduced):
        return None
    return *reduced, axes


def vanishes(value: sp.Expr) -> bool:
    """Prove a wave relation is zero without choosing a trigonometric basis.

    Only the visible waves participate. In the field of rational functions
    of one independent wave no additional relation is possible. With two
    or more, the numerator in the common Euler coordinates can vanish.
    """
    waves = {}
    for node in operands([value], rational=True):
        if isinstance(node, TrigonometricFunction):
            waves[node] = Wave(node.args[0])
        elif isinstance(node, sp.exp):
            phase = node.args[0].as_coefficient(sp.I)
            if phase is not None:
                waves[node] = Wave(phase, sp.S.One)
    if len(waves) < 2:
        return False
    ratio = laurent(value, waves)
    if ratio is None:
        return False
    numerator, _, axes = ratio
    columns = support(numerator, axes)
    return columns is not None and not columns[0]


def _monomial(n: int) -> sp.Poly:
    return sp.Poly.from_dict({(n,): 1}, _Z, domain=sp.QQ_I)


@dataclass(frozen=True, slots=True)
class WaveRatio:
    """Coprime P/Q with monic Q and primitive joint exponent support.

    If two readings use different rational steps, pass to their common
    refinement. Substitution z -> z**n preserves coprimality by the
    polynomial Bezout identity. It multiplies *every* exponent by n.
    Removing their gcd and multiplying the step by it therefore gives
    identical data in either reading. A constant has no step at all.

    A printer may use half angles, products, or any of the circle
    identities. Each is a polynomial identity under the Euler map, after
    clearing the displayed denominators. Thus whenever the reading
    fits the bounds, those spellings reconstruct this very pair.
    """

    angle: sp.Expr | None
    top: sp.Poly
    bottom: sp.Poly

    @classmethod
    def read(
        cls, value: sp.Expr, angles: dict[sp.Expr, sp.Expr], phases: set[sp.Expr],
    ) -> WaveRatio | None:
        """Read a rational combination of waves on one common axis.

        Each angle has already been constructed. A rational multiplier
        and a rotation are taken out of that argument. A common polynomial
        argument need not be expanded, even when it is a sum.
        """
        waves = {w: Wave(t, sp.S.One if w in phases else None) for w, t in angles.items()}
        return cls.from_waves(value, waves)

    @classmethod
    def from_waves(cls, value: sp.Expr, waves: Waves) -> WaveRatio | None:
        if not waves:
            if value.is_Rational or value == sp.I:
                return cls(None, _ONE.mul_ground(value), _ONE)
            return None
        pair = laurent(value, waves, single=True)
        if pair is None:
            return None
        p, q, axes = pair
        top = sp.Poly(p, _Z, domain=sp.QQ_I)
        bottom = sp.Poly(q, _Z, domain=sp.QQ_I)
        top = top.quo_ground(bottom.LC())
        bottom = bottom.monic()
        stride = gcd(*(n for poly in (top, bottom) for n, in poly.monoms()))
        if not stride:
            return cls(None, top, bottom)
        if stride > 1:
            def shrink(poly: sp.Poly) -> sp.Poly:
                return sp.Poly.from_dict(
                    {(n // stride,): c for (n,), c in poly.terms()}, _Z, domain=sp.QQ_I,
                )
            top, bottom = shrink(top), shrink(bottom)
        if max(top.degree(), bottom.degree()) > 2 * _ORDER:
            return None
        return cls(stride * axes[_Z], top, bottom)

    @property
    def center(self) -> sp.Rational:
        return sp.Rational(self.bottom.degree() + self.bottom.monoms()[-1][0], 2)

    def factors(
        self, part: sp.Poly, *, fundamental: bool = False,
    ) -> tuple[sp.Expr, sp.Poly, sp.Rational]:
        """Extract complete sine and cosine factors, largest multiple first.

        z^n - 1 = 2i z^(n/2) sin(n*t/2) and similarly for cosine.
        Each division decreases degree. Removing the phase from the
        quotient of the two residuals changes the center on each side
        by half the degree removed there. Never introduce a fractional
        angle just to factor a polynomial.
        """
        factor = sp.S.One
        center = self.center
        for n in range(1 if fundamental else part.degree(), 0, -1):
            t = n * self.angle / 2
            if t.as_content_primitive()[0].q > self.angle.as_content_primitive()[0].q:
                continue
            for sign, head, scale in ((-1, sp.sin, 2*sp.I), (1, sp.cos, 2)):
                divisor = _monomial(n) + sign
                while part.degree() >= n:
                    quotient, remainder = part.div(divisor)
                    if not remainder.is_zero:
                        break
                    part = quotient
                    center -= sp.Rational(n, 2)
                    factor *= scale * head(t)
        return factor, part, center

    def poles(self) -> tuple[sp.Expr, sp.Poly, sp.Poly] | None:
        """Separate tangent and cotangent terms from the rational function.

        For D=z^n+1 or z^n-1 the pole has numerator 2i modulo D.
        If Q=D*B, removing k times that pole is possible exactly when
        P mod D = 2i*k*(B mod D). Subtract and divide both sides by D.
        No pole is introduced because D divides the current denominator.
        """
        p, q = self.top, self.bottom
        poles = sp.S.Zero
        for n in range(q.degree(), 0, -1):
            for sign, head in ((1, sp.tan), (-1, sp.cot)):
                divisor = _monomial(n) + sign
                b, r = q.div(divisor)
                if not r.is_zero:
                    continue
                a, c = p.rem(divisor), b.rem(divisor)
                if c.is_zero or a.monic() != c.monic():
                    continue
                multiple = sp.expand_mul(a.LC() / c.LC())
                poles += multiple/(2*sp.I) * head(n*self.angle/2)
                # The numerator of the pole is (2-sign*D)*i for
                # tangent and (2+D)*i for cotangent.
                p = (p - b.mul_ground(multiple)).exquo(divisor) + b.mul_ground(sign*multiple/2)
                q = b
        if poles != 0:
            return poles, p, q
        return None
