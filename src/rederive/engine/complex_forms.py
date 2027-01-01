"""Complex arithmetic at the operation that owns the choice.

Factors can share a phase. A single power on its own can instead use
nested radicals. The solver uses the same identities with the additional
constraint that nested algebraic roots stay intact.
"""

from __future__ import annotations

from collections.abc import Callable
from math import prod

import sympy as sp

from rederive.engine import positivity, sealing
from rederive.engine.context import Context, Precision
from rederive.engine.coordinates import cofactors
from rederive.engine.generators import multiplied_out, rational_gcd
from rederive.engine.normal import normal_form_in
from rederive.engine.reach import expands_within_reach, manageable
from rederive.engine.rewriting import bounded
from rederive.engine.surds import is_numeric_root
from rederive.engine.signs import real_where_defined


def complex_value_written(value: sp.Basic, context: Context) -> sp.Basic:
    """A solution that holds a complex number, as Simplify writes a complex value: its
    roots of complex numbers taken apart into their real and imaginary parts, and the
    whole then in the normal form, which writes it about `#i` and every root in it.

    The identities for functions are not tried. The solver has written the functions of
    a solution as it does in a real one, `#i*TANH(a)`, and trying the trigonometric
    identities on each of the many roots of a high degree costs far more than writing it.

    A root with a root of a complex number under it stays whole. With the inner one taken
    apart, the outer is in general a root of a complex number still, in a longer form:
    in the solutions of a system that hold cube roots, several times as long.
    """
    exact = context.with_precision(Precision.EXACT)
    whole = {
        power: sealing.Sealed(power)
        for power in value.atoms(sp.Pow)
        if is_numeric_root(power)
        and any(
            _is_complex_power(inner) or _is_off_the_line(inner)
            for inner in power.base.atoms(sp.Pow)
        )
    }
    value = bounded(value.xreplace(whole), _rectangular)
    value = value.xreplace({sealed: power for power, sealed in whole.items()})
    return normal_form_in(value, exact)


def _rectangular(expression: sp.Basic) -> sp.Basic:
    """Write a non-real numeric power in rectangular form.

    In rectangular form `(1 + #i)^3` is `-2 + 2*#i` and the principal cube root
    of `-8` is `1 + SQRT(3)*#i`. Sympy leaves both as powers.

    A numeric power qualifies when both parts come out plainly written: the seventh
    root of -1 would be `COS(pi/7) + #i*SIN(pi/7)`, polar form in disguise, and the
    fifth root needs nested radicals, so both are left alone. A half-integer power of
    `a + b*#i` with parts made of rationals and their roots is the exception: its parts
    are square roots of sums of square roots (see `_root_parts`), which is how Derive 6
    writes them, `SQRT(1 + 2*#i)` being `SQRT(2*SQRT(5) + 2)/2 + #i*SQRT(2*SQRT(5) -
    2)/2`. Only numeric powers qualify here, since `(-x)^(1/3)` depends on `x`; a square
    root with a variable in it is taken apart where that holds for every value of the
    variables, by `_symbolic_root_in_rectangular`.

    Powers multiplied together are taken as one number first (see
    `_product_in_rectangular`), since their product can be plainly written where none
    of them is.
    """
    def written(node: sp.Basic, nested: bool = True) -> sp.Basic:
        if not (node.is_Add or node.is_Mul or node.is_Pow):
            return node
        if node.is_Add or node.is_Mul:
            node = siblings(node)
        # A product still in polar form gains nothing by writing one of its
        # factors in nested radicals. This choice belongs to the product.
        # Another occurrence of the very same root stands on its own.
        together = _shared_phase(node)
        args = tuple(written(arg, not together) for arg in node.args)
        if args != node.args:
            node = node.func(*args)
        if _is_symbolic_complex_root(node):
            return bounded(node, _symbolic_root_in_rectangular)
        if _is_complex_power(node) or (_is_off_the_line(node) and node.exp.q == 2):
            return _in_rectangular(node, nested)
        return node

    return written(expression)


def _shared_phase(node: sp.Basic) -> bool:
    return node.is_Mul and sum(
        _is_complex_power(f) or _is_turn(f) or _is_off_the_line(f)
        for f in node.args
    ) > 1


def siblings(node: sp.Basic) -> sp.Basic:
    """Combine phases before expanding individual powers."""
    if not node.has(sp.I, sp.S.NegativeOne):
        return node
    if node.is_Mul:
        node = _product_in_rectangular(node)
    return _one_part_cancelled(node) if node.is_Add or node.is_Mul else node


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
    # Only arithmetic participates in the cancellation. Keep calls in
    # a real coefficient opaque even while multiplying out both parts.
    if not (expands_within_reach(real) and expands_within_reach(imaginary)):
        return None
    real, imaginary = multiplied_out(real), multiplied_out(imaginary)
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
    sign = positivity.sign(imaginary)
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
        radicand = _roots_folded(sp.expand(scale**2 * root.base))
        content, primitive = radicand.primitive()
        # `content` is `square^2*free/q^2` with `free` square-free.
        free = prod(
            prime
            for prime, power in sp.factorint(content.p * content.q).items()
            if power % 2
        )
        square = sp.sqrt(content / free)
        return sign * square * sp.Mul(*outside) * sp.sqrt(sp.expand(free * primitive))

    return sp.Add(*(folded(term) for term in sp.Add.make_args(value)))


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
    exactly: the signs of the parts of `z` by `positivity`, the angle from the
    arctangent of their ratio. `#e^(#i*pi*r)` is its own polar form."""
    if _is_turn(power):
        return sp.Integer(1), power.args[0] / (sp.I * sp.pi)
    real, imaginary = power.base.as_real_imag()
    across, up = positivity.sign(real), positivity.sign(imaginary)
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
    parts = plain_parts(power.base)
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
    square = real**2 + imaginary**2
    if not expands_within_reach(square):
        return power
    modulus = sp.sqrt(square)
    half = sp.sqrt(2) / 2
    return half * sp.sqrt(modulus + real) + sp.I * sign * half * sp.sqrt(modulus - real)


def plain_parts(value: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """Read a visible imaginary part without introducing RE or IM calls.

    Each term must be real or #i times a real wherever the argument is defined.
    """
    if not value.has(sp.I):
        return None
    real: list[sp.Basic] = []
    imaginary: list[sp.Basic] = []
    for term in sp.Add.make_args(value):
        coefficient = term.as_coefficient(sp.I)
        if coefficient is not None and real_where_defined(coefficient):
            imaginary.append(coefficient)
        elif real_where_defined(term):
            real.append(term)
        else:
            return None
    if not imaginary:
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
    argument = expression.args[0]
    if _has_complex_power(argument):
        return expression.func(argument.replace(_is_split_power, _as_exponential))
    return expression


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


def logarithm_of_root(argument: sp.Expr) -> sp.Expr | None:
    """Use a principal root's phase before the root introduces radicals.

    For -1 < r < 1 the argument of z raised to r stays strictly between
    -pi and pi. A positive multiplier preserves it. RealPower has its
    own branch and does not qualify as a principal power.
    """
    factors = sp.Mul.make_args(argument)
    for i, root in enumerate(factors):
        if (
            root.is_Pow and root.exp.is_Rational and -1 < root.exp < 1
            and root.base.has(sp.I)
        ):
            scale = sp.Mul(*factors[:i], *factors[i + 1:])
            if positivity.nonnegative(scale):
                return sp.log(scale) + root.exp * sp.log(root.base)
    return None


def _positive_scale(factor: sp.Expr) -> bool:
    if factor.is_Pow and factor.exp.is_Rational and factor.exp.is_negative:
        return positivity.nonnegative(1 / factor)
    return positivity.nonnegative(factor)


def phase_coordinates(x: sp.Expr, y: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Cancel a positive scale without losing a quadrant.

    A shared nonnegative factor must be positive wherever the phase is
    defined. At zero both coordinates would vanish.
    """
    if not x or not y:
        return sp.S.One, x, y
    a, left = x.as_coeff_Mul(rational=True)
    b, right = y.as_coeff_Mul(rational=True)
    scale = rational_gcd([a, b])
    first, second = left.as_powers_dict(), right.as_powers_dict()
    for base in first.keys() & second.keys():
        m, n = first[base], second[base]
        if m.is_Integer and n.is_Integer:
            # Even powers can be shared by terms of different degrees.
            # An odd power of a signed base must retain its sign.
            power = min(m, n)
            if power.is_positive and power.is_odd and not positivity.nonnegative(base):
                power -= 1
        elif m == n:
            power = m
        else:
            continue
        factor = base**power
        if _positive_scale(factor):
            scale *= factor
    if scale != 1:
        x, y = x / scale, y / scale
    if (x.is_Add or y.is_Add) and not x.free_symbols.isdisjoint(y.free_symbols):
        reduced = cofactors(x, y)
        if reduced and reduced[0] != 1 and _positive_scale(reduced[0]):
            factor, x, y = reduced
            scale *= factor
    return scale, x, y


def phase_of_parts(real: sp.Basic, imaginary: sp.Basic) -> sp.Basic:
    """Measure from the imaginary axis when the ordinate has a known nonzero sign.

    Keep both coordinates when the ordinate can vanish. On the negative real axis
    the principal phase is pi, even when approaching from below would give -pi.
    """
    if imaginary.could_extract_minus_sign() and (
        positivity.nonnegative(real) or positivity.nonzero(imaginary)
    ):
        return -phase_of_parts(real, -imaginary)
    if real == 0:
        return sp.pi * sp.sign(imaginary) / 2
    phase = sp.atan2(imaginary, real)
    if isinstance(phase, sp.atan2) and (side := positivity.sign(imaginary)):
        return side * (sp.pi / 2 - sp.atan(real / (side * imaginary)))
    return phase


_WAVES = (
    sp.sin, sp.cos, sp.tan, sp.cot, sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch,
)
RECTANGULAR_CALLS = (sp.re, sp.im, sp.arg, sp.log, *_WAVES)


def _elementary(node: sp.Basic) -> sp.Basic:
    """Split only explicit real coordinates. A complex name stays a single name."""
    (argument,) = node.args
    # Each enclosing function can duplicate both parts of its argument.
    if not manageable(argument, nodes=100) or not expands_within_reach(argument):
        return node
    parts = plain_parts(argument)
    if parts is None and argument.is_Mul:
        expanded = sp.expand_mul(argument, deep=False)
        if manageable(expanded, nodes=100):
            parts = plain_parts(expanded)
    if parts is None:
        return node
    x, y = parts
    if isinstance(node, sp.log):
        scale, x, y = phase_coordinates(x, y)
        real = sp.log(sp.Abs(y)) if x == 0 else sp.log(x**2 + y**2) / 2
        return sp.log(scale) + real + sp.I * phase_of_parts(x, y)
    # A fractional multiple of a logarithm would introduce two powers
    # of its argument, duplicating the radicals of inverse functions.
    hyperbolic = y if isinstance(node, (sp.sin, sp.cos, sp.tan, sp.cot)) else x
    coefficient, unit = hyperbolic.as_coeff_Mul()
    if isinstance(unit, sp.log) and not coefficient.is_Integer:
        return node
    if isinstance(node, sp.sin):
        return sp.sin(x) * sp.cosh(y) + sp.I * sp.cos(x) * sp.sinh(y)
    if isinstance(node, sp.cos):
        return sp.cos(x) * sp.cosh(y) - sp.I * sp.sin(x) * sp.sinh(y)
    if isinstance(node, sp.sinh):
        return sp.sinh(x) * sp.cos(y) + sp.I * sp.cosh(x) * sp.sin(y)
    if isinstance(node, sp.cosh):
        return sp.cosh(x) * sp.cos(y) + sp.I * sp.sinh(x) * sp.sin(y)
    if isinstance(node, sp.sech):
        return 1 / sp.cosh(argument)
    if isinstance(node, sp.csch):
        return 1 / sp.sinh(argument)
    if isinstance(node, sp.cot):
        return (sp.sin(2 * x) - sp.I * sp.sinh(2 * y)) / (sp.cosh(2 * y) - sp.cos(2 * x))
    if isinstance(node, sp.coth):
        return (sp.sinh(2 * x) - sp.I * sp.sin(2 * y)) / (sp.cosh(2 * x) - sp.cos(2 * y))
    if isinstance(node, sp.tanh):
        denominator = sp.cosh(2 * x) + sp.cos(2 * y)
        return (sp.sinh(2 * x) + sp.I * sp.sin(2 * y)) / denominator
    assert isinstance(node, sp.tan)
    denominator = sp.cos(2 * x) + sp.cosh(2 * y)
    return (sp.sin(2 * x) + sp.I * sp.sinh(2 * y)) / denominator


def _is_complex_constant(expression: sp.Basic) -> bool:
    if isinstance(expression, sp.Pow):
        return bool(
            expression.base.is_number
            and expression.exp.is_number
            and expression.exp.is_real is False
        )
    if isinstance(expression, sp.exp):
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
    return _rectangular_exponential(expression)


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


def head(node: sp.Basic) -> sp.Basic:
    """Evaluate the complex part of a single operation, on its chosen branch."""
    if isinstance(node, (sp.re, sp.im)):
        return bounded(node, _parts_of_powers)
    if isinstance(node, sp.arg):
        parts = plain_parts(node.args[0])
        return node if parts is None else phase_of_parts(*parts)
    if _is_complex_constant(node):
        return bounded(node, _principal_value)
    if isinstance(node, (sp.log, *_WAVES)):
        if not node.has(sp.I):
            return node
        return bounded(node, _elementary)
    if _is_complex_power(node) or (_is_off_the_line(node) and node.exp.q == 2):
        return bounded(node, _in_rectangular)
    if _is_symbolic_complex_root(node):
        return bounded(node, _symbolic_root_in_rectangular)
    return node


def factors(node: sp.Basic, build: Callable[[sp.Basic], sp.Basic]) -> tuple:
    """Decide on nested radicals with all factors of the product in scope."""
    if not _shared_phase(node):
        return tuple(map(build, node.args))
    return tuple(
        bounded(a, lambda v: _in_rectangular(v, False))
        if _is_complex_power(a) else build(a)
        for a in node.args
    )
