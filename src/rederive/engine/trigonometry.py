"""Choose coordinates for one rational expression in trigonometric calls.

Read the collected arithmetic region. The history of a cancellation
or expansion is absent from the worksheet. No second expression from
before that operation can take part in the choice of basis.

On one axis WaveRatio gives a reduced rational function over Q(i).
The surviving exponents fix a primitive frequency. Each of the finite
series, tangent and polynomial charts is obtained directly from this
pair. Products can have several independent axes. More general
coefficient fields use the bounded multi-axis Laurent calculation.

Arithmetic treats calls as independent indeterminates. This module owns
the additional relations between them. Previously, a search could win
simply by factoring a coefficient or clearing a denominator, even when
the arithmetic writer subsequently undid the change. Auto now uses a
single order on wave supports. Collect requests
the frequencies and Expand the addition formulas. Outside these bounded
algebras leave the original waves alone.
"""

from __future__ import annotations

from functools import lru_cache, reduce
from itertools import combinations, product
from math import prod

import sympy as sp
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.simplify.fu import TR2, TR2i

from rederive.engine import positivity, sealing
from rederive.engine.complex_forms import phase_coordinates
from rederive.engine.context import Context, Direction, TrigPower
from rederive.engine.coordinates import (
    Calls, bounded_polynomial, cofactors, factorization, support,
)
from rederive.engine.exponentials import exponent_terms
from rederive.engine.fresh import forgotten
from rederive.engine.generators import (
    common_factors, kernel_names, multiplied_out, operands, rational_content, rational_gcd,
    squares_reduced,
)
from rederive.engine.intervals import decided
from rederive.engine.reach import (
    expanded_terms, expands_within_reach, manageable, operation_count,
)
from rederive.engine.rewriting import attempt, bounded
from rederive.engine.roots import joined_product
from rederive.engine.signs import real_where_defined
from rederive.engine.to_sympy import arc_off_the_line, within_an_octant
from rederive.engine.wave_values import (
    AXES, MULTIPLE_ANGLE, WAVE_OPERATIONS, WAVE_TERMS, Wave, WaveRatio, Waves,
    bounded_ratio, cancel_ratio, frequencies, laurent, wave_as_power,
)


def _phase(power: sp.exp) -> Wave | None:
    """Read exp(a + i*t) with a real amplitude exp(a).
    Euler's formula is valid even when t is complex."""
    exponent = power.args[0]
    # A product of phases can supply several terms with overlapping
    # angles. Collect them before constructing sine and cosine.
    if not exponent.is_Add and (direct := exponent.as_coefficient(sp.I)) is not None:
        return Wave(direct, sp.S.One)
    real, angles = [], []
    for term in exponent_terms(exponent):
        if (angle := term.as_coefficient(sp.I)) is not None:
            angles.append(angle)
        elif term.is_real:
            real.append(term)
        else:
            return None
    if not angles:
        return None
    return Wave(sp.Add(*angles), sp.exp(sp.Add(*real)))


def _visible(expression: sp.Basic, waves: Waves) -> Waves:
    """Restrict the region's coordinates to the generators of one part."""
    return {w: waves[w] for w in operands([expression], rational=True) if w in waves}


def _circular(expression: sp.Basic) -> Waves:
    return {w: Wave(w.args[0]) for w in expression.atoms(TrigonometricFunction)}


def _choose(
    value: sp.Expr, alternatives: list[sp.Expr], waves: Waves, *, linear: bool = False,
) -> sp.Expr:
    """Compare the supports in one coordinate system, preferring the input.

    In a polynomial over the *independent* calls s and c, s³ + 2s² + 4s
    and s(s² + 2s + 4) occupy exactly the same columns. Only a relation
    such as s² + c² = 1 can remove a column. Never reward a choice of
    factors, common denominator or coefficient spelling here.
    """
    forms = dict.fromkeys((value, *alternatives))
    if len(forms) == 1:
        return value

    def compare(original: sp.Expr) -> sp.Expr:
        choices = {}
        for form in forms:
            active = _circular(form) | _visible(form, waves)
            columns = support(form, active)
            if columns is None:
                if form == original:
                    return original
                continue
            if columns not in choices:
                score = _rank(form, active, columns)
                # Leave a linear Fourier series linear unless some
                # other basis eliminates a wave factor.
                choices[columns] = (score[:-1] if linear else score), form
        return min(choices.values(), key=lambda entry: entry[0])[1]

    return bounded(value, compare)


def _rank(form: sp.Expr, active: Waves, columns: tuple) -> tuple:
    """Prefer fewer variables, a real answer and then a finite series.

    Eliminating the denominator of sin(5t)/sin(t) warrants more terms.
    Counting angles in a denominator did not count poles: expanding
    tan(t) + tan(4t) in powers of cos(t) hides them on a single axis.
    Among like cases prefer fewer factors (sin(2t) over sin(t)cos(t)),
    then fewer columns (sin(t)² over 1-cos(2t), up to scale).
    """
    top, bottom = columns
    factors = [(w, n) for side in columns for m in side for w, n in m]
    poles = {w for m in bottom for w, _ in m}
    poles.update(w for w, n in factors if n < 0 or isinstance(w, (sp.tan, sp.cot)))
    polar = any(active[w].angle.free_symbols for w in poles)
    imaginary = form.has(sp.I) or any(active[w].amplitude is not None for w, _ in factors)
    return len(sealing.variables(form)), imaginary, polar, len(factors), len(top) + len(bottom)


def _called_denominator(expression: sp.Basic) -> bool:
    """Whether a trigonometric call stands in a denominator of `expression`."""
    return any(
        power.exp.is_negative and power.base.has(TrigonometricFunction)
        for power in expression.atoms(sp.Pow)
    )


#: The variable minimal polynomials are written in.
_ROOT = sp.Dummy("root")

#: Maximum field degree for evaluating trigonometric constants: the degree of the
#: cyclotomic field of their angles times the orders of accompanying roots, which
#: bounds the minimal polynomial's cost. Sympy writes a cosine past a quarter turn as a
#: sine with twice the denominator, so pi/11 becomes pi/22, needing degree 20.
_TRIGONOMETRIC_DEGREE = 24
_TRIGONOMETRIC_SIZE = 10**12


def for_solving(value: sp.Basic) -> sp.Basic:
    """Preserve trigonometric poles for validation by the solver."""
    if _called_denominator(value):
        return value
    return bounded(value, pythagorean)


def call(node: sp.Basic, context: Context) -> sp.Basic:
    """A direct or inverse trigonometric function of a finished angle."""
    if isinstance(node, (*_ARCS, sp.atan2)):
        return bounded(node, lambda arc: _inverse(arc, context))
    if _is_arc_multiple(node) or _shifted_arc(node):
        return bounded(node, lambda wave: sp.expand_trig(wave, deep=False))
    if isinstance(node, (sp.sin, sp.cos)) and node.args[0].has(sp.pi):
        # A generated angle, e.g. an algebraic root of unity, has the
        # same representative as an angle entered on the worksheet.
        # A factored angle can hide an offset of a quarter turn.
        angle = node.args[0]
        if angle.is_Mul and angle.has(sp.Add) and expands_within_reach(angle):
            expanded = sp.expand_mul(angle, deep=False)
            offset = expanded.as_coefficients_dict()[sp.pi]
            if offset.is_Rational and (2 * offset).is_Integer and offset:
                node = node.func(expanded)
        return within_an_octant(node)
    return node


def _inverse(node: sp.Basic, context: Context) -> sp.Basic:
    if isinstance(node, sp.atan2):
        y, x = node.args
        if real_where_defined(x) and real_where_defined(y):
            _, a, b = phase_coordinates(x, y)
            if (x, y) != (a, b):
                node = sp.atan2(b, a)
                if not isinstance(node, sp.atan2):
                    return node
    triangle = _triangle_arc(node, context)
    if triangle is not None:
        return triangle
    if isinstance(node, sp.atan2):
        return _axis_phase(node)
    return arc_off_the_line(node)


def involves_waves(value: sp.Basic) -> bool:
    """Quick eligibility test before naming the region's visible leaves."""
    return value.has(TrigonometricFunction) or value.has(sp.I) and value.has(sp.exp)


def region(value: sp.Basic, context: Context, *, calls: Calls | None = None) -> sp.Basic:
    """One trigonometric calculation on a sum, product or power and its calls.

    The trigonometric functions have already received finished arguments. The
    angle algebra needs sums, rational multiples and pi. Give other terms names
    so expansion cannot rewrite a nested call. Unrelated calls are coefficients,
    even when they themselves contain trigonometric functions.
    """
    if not isinstance(value, sp.Expr) or not value.is_commutative:
        return value
    if not involves_waves(value):
        return value
    leaves = kernel_names([value], rational=True)
    phases: Waves = {}
    names = {}
    if calls is None:
        calls = Calls()

    def name(term: sp.Basic) -> sp.Basic:
        if term not in names:
            names[term] = sealing.Sealed(term)
        return names[term]

    def angle(argument: sp.Basic) -> sp.Basic:
        argument = calls.multiple(argument)
        # Keep the identities of the terms in an angle sum. Expose pi
        # and rational multiples for special angles and harmonics.
        terms = []
        for term in sp.Add.make_args(argument):
            number, unit = term.as_coeff_Mul()
            if not unit.has(sp.Function) and (unit.has(sp.pi) or not unit.has(sp.Add)):
                terms.append(term)
            else:
                terms.append(number * name(unit))
        return sp.Add(*terms)

    replacements = {}
    for leaf in leaves:
        if isinstance(leaf, TrigonometricFunction):
            replacements[leaf] = leaf.func(angle(leaf.args[0]))
        elif isinstance(leaf, sp.exp) and leaf.has(sp.I) and (phase := _phase(leaf)):
            # Use the same names for the angle terms and for an amplitude
            # that also occurs as an ordinary scalar in this region.
            amplitude = phase.amplitude
            if amplitude != 1:
                amplitude = name(amplitude)
            symbol = replacements[leaf] = name(leaf)
            phases[symbol] = Wave(angle(phase.angle), amplitude)
        elif not leaf.is_Atom and not (leaf.is_number and not leaf.has(sp.Function)):
            replacements[leaf] = name(leaf)
    # A power too large for polynomial arithmetic can still be a coefficient
    # of a wave identity. Give it one coordinate wherever it occurs.
    for part in operands([value], rational=True):
        if part.is_Pow and part.exp.is_Integer and not manageable(part):
            replacements[part] = name(part)
    restore = {symbol: term for term, symbol in names.items()}
    original = expression = value.xreplace(replacements)
    if expression.has(sp.pi) and expression.has(sp.Add, sp.Mul):
        expression = bounded(expression, _trigonometric_constants)
    waves = phases | _circular(expression)
    if waves:
        expression = _trig_form(expression, context, waves)
    # Constructing waves over temporary names can change their spelling.
    # Keep the original calls unless two different leaves shared a name,
    # in which case they may already have cancelled at construction.
    if expression == original and len(set(replacements.values())) == len(replacements):
        return value
    return expression.xreplace(restore)


def phase_power(power: sp.Pow) -> sp.Expr | None:
    """De Moivre's formula on an explicitly written unit phase.

    Integer powers of an exponential combine at construction. Combine
    the matching rectangular powers before they enter the same sum.
    """
    base, n = power.args
    if not (n.is_Integer and base.is_Add and len(base.args) == 2 and base.has(sp.I)):
        return None
    for cosine, other in (base.args, base.args[::-1]):
        if not isinstance(cosine, sp.cos):
            continue
        angle = cosine.args[0]
        if not real_where_defined(angle):
            return None
        for sign in (1, -1):
            if other == sign * sp.I * sp.sin(angle):
                return sp.exp(sign * sp.I * n * angle)
    return None


def _phase_power_quotient(
    top: sp.Expr, bottom: sp.Expr, phases: dict[sp.Dummy, sp.Expr]
) -> sp.Expr | None:
    """Clear a repeated pole while the phases are still Laurent monomials.

    On the unit circle the conjugate of z is 1/z. Multiply the numerator
    by the conjugate power, but form the norm just once and keep its power
    factored. Opposite frequencies then cancel before any angle expansion.
    """
    def series(value: sp.Expr) -> sp.Expr | None:
        terms = []
        for term in sp.Add.make_args(multiplied_out(value)):
            scale, wave = term.as_independent(*phases, as_Add=False)
            powers = wave.as_powers_dict()
            if wave != 1 and not powers.keys() <= phases.keys():
                return None
            angle = sp.Add(*(powers[z] * t for z, t in phases.items()))
            angle = sp.Add(*exponent_terms(angle))
            terms.extend((scale * sp.cos(angle), sp.I * scale * sp.sin(angle)))
        return sp.Add(*terms)

    # A rational primitive or a polynomial division can hand us the
    # expanded power. Recover it in the same bounded coordinates.
    if bottom.is_Add:
        if len(bottom.args) < 3 or not bottom.has(*phases):
            return None
        parts = factorization(bottom)
        if not parts or not any(n > 1 for _, n in parts[1]):
            return None
        unit, powers = parts
        bottom = unit * sp.Mul(*(base**n for base, n in powers))

    conjugates = {sp.conjugate(z): 1 / z for z in phases}
    factors = []
    for factor in sp.Mul.make_args(bottom):
        base, n = factor.as_base_exp()
        if base in phases:
            top /= factor
            continue
        if not (base.is_Add and base.has(*phases)):
            factors.append(factor)
            continue
        if not n.is_Integer or not 1 < n <= MULTIPLE_ANGLE:
            return None
        mirror = sp.conjugate(base).xreplace(conjugates)
        if mirror.has(sp.conjugate) or expanded_terms(base * mirror) > WAVE_TERMS:
            return None
        norm = series(base * mirror)
        if not norm:
            return None
        factors.append(norm**n)
        top *= mirror**n
    if expanded_terms(top) > WAVE_TERMS:
        return None
    numerator = series(top)
    if numerator is None:
        return None
    if numerator.is_Add:
        # Pull out the common amplitude without factoring the angles.
        scale, numerator = common_factors(numerator, lambda b: b.is_Dummy)
        numerator = sp.Mul(*scale, numerator)
    return numerator / sp.Mul(*factors)


def _phase_fraction(value: sp.Expr) -> sp.Expr:
    """Cancel in the Laurent coordinates of amplitudes and unit phases.

    With t = exp(x) and z = exp(i*y), the first two harmonics of
    exp(x+i*y) are t*z and t^2*z^2. Keep that relation through the
    polynomial gcd, before multiplying a denominator by its conjugate.
    """
    if not (value.has(sp.sin) and value.has(sp.cos)):
        return value
    # A real denominator is already in rectangular coordinates.
    poles = [
        p for p in operands([value], rational=True)
        if p.is_Pow and p.exp.is_negative and p.base.is_Add and p.base.has(sp.I)
    ]
    if not poles:
        return value
    leaves = kernel_names([value], rational=True)
    groups = {}
    for leaf in leaves:
        amplitude = leaf is sp.E or isinstance(leaf, sp.exp)
        if not (amplitude or isinstance(leaf, (sp.sin, sp.cos))):
            continue
        angle = sp.S.One if leaf is sp.E else leaf.args[0]
        if not real_where_defined(angle):
            continue
        scale, unit = angle.as_content_primitive()
        if unit.could_extract_minus_sign():
            scale, unit = -scale, -unit
        groups.setdefault((amplitude, unit), {})[leaf] = scale
    amplitudes = any(a for a, _ in groups)
    repeated = amplitudes and any(p.exp < -1 for p in poles)
    if not repeated and not any(len(set(row.values())) > 1 for row in groups.values()):
        return value
    changes = {k: k for k in leaves}
    restore = {}
    phases = {}
    for (amplitude, unit), row in groups.items():
        step = rational_gcd(tuple(row.values()))
        axis = sp.Dummy(positive=True) if amplitude else sp.Dummy()
        if not amplitude:
            phases[axis] = step * unit
        restore[axis] = sp.exp(step * unit * (1 if amplitude else sp.I))
        for leaf, scale in row.items():
            n = scale / step
            if abs(n) > MULTIPLE_ANGLE:
                return value
            power = axis**n
            changes[leaf] = power if amplitude else wave_as_power(leaf, power, 1 / power, sp.I)
    lifted = value.xreplace(changes)
    if lifted.has(sp.zoo, sp.nan) or not manageable(lifted) or not bounded_ratio(lifted):
        return value
    # Bringing two poles together can cancel their leading terms
    # even when there is no polynomial factor left for the gcd.
    top, bottom = sp.fraction(sp.together(lifted))
    result = cofactors(top, bottom, (sp.I,))
    if result is None:
        return value
    common, top, bottom = result
    if amplitudes and phases and (repeated or bottom.is_Add):
        cleared = _phase_power_quotient(top, bottom, phases)
        if cleared is not None:
            return cleared.xreplace(restore)
    reduced = top / bottom
    if common == 1 and operation_count(reduced) >= operation_count(lifted):
        return value
    if bottom != 1 and bottom.as_coeff_Mul()[1].as_powers_dict().keys() <= restore.keys():
        # A monomial denominator shifts every frequency of a finite series.
        reduced = sp.Add(*(term / bottom for term in sp.Add.make_args(top)))
    return reduced.xreplace(restore)


def rectangular_phases(value: sp.Expr, context: Context) -> sp.Expr:
    """Expose the real coordinates of visible phases with real angles.

    An exponential and its sine and cosine must be interchangeable
    before clearing any denominator. A kernel inside a root or a call
    belongs to a different region and keeps its own coordinates.
    """
    if not value.has(sp.I) or not manageable(value):
        return value
    coordinates = _rectangular(value, context)
    reduced = _phase_fraction(coordinates)
    return coordinates if reduced == coordinates else _rectangular(reduced, context)


def _rectangular(value: sp.Expr, context: Context) -> sp.Expr:
    if not value.has(sp.exp) or not value.has(sp.I):
        return value
    leaves = kernel_names([value], rational=True)
    phases = [k for k in leaves if isinstance(k, sp.exp) and k.has(sp.I)]
    if not phases:
        return value
    changes = {}
    for leaf in phases:
        wave = _phase(leaf)
        if not wave or not real_where_defined(wave.angle):
            continue
        # Preserve a compact root of unity or a principal numeric power.
        if leaf.is_number and (
            (wave.angle / sp.pi).is_Rational or wave.angle.has(sp.log)
        ):
            continue
        cosine, sine = sp.cos(wave.angle), sp.sin(wave.angle)
        if isinstance(cosine, TrigonometricFunction):
            cosine = call(cosine, context)
        if isinstance(sine, TrigonometricFunction):
            sine = call(sine, context)
        changes[leaf] = wave.amplitude * (cosine + sp.I * sine)
    if not changes:
        return value
    result = value.xreplace({k: changes.get(k, k) for k in leaves})
    return result if manageable(result) and expands_within_reach(result) else value


def _scaled(value: sp.Basic, waves: Waves) -> tuple[sp.Expr, sp.Expr]:
    """The common scalar and the expression in the active generators.

    A shared coefficient must not affect the preferred angle basis.
    Inspect its actual factors, without dividing by a possible zero.
    """
    if value.is_Add:
        content, primitive = rational_content(value)
        factors, part = common_factors(primitive, lambda base: not base.has(*waves))
        return content * sp.Mul(*factors), part
    return value.as_independent(*waves, as_Add=False)


def _trig_form(expression: sp.Basic, context: Context, waves: Waves) -> sp.Basic:
    scalar, value = _scaled(expression, waves)
    original = value
    mode = context.trigonometry
    if mode is Direction.AUTO:
        value = _automatic(value, waves)
    elif mode is Direction.EXPAND:
        # A norm is quadratic in the original waves. Expanding their
        # angles first can put even that circle relation beyond reach.
        reduced = bounded(value, pythagorean)
        value = bounded(reduced, _expanded_angles)
        phases = any(w.amplitude is not None for w in waves.values())
        # If neither step changed a circular expression, pythagorean
        # already compared exactly these remainders in the same basis.
        compared = not phases and original == reduced == value and manageable(value)
        forms = [] if compared else _circles(value)
        if phases and original not in waves:
            series = _joint(value, waves)
            if series is not None:
                forms.append(bounded(series, _expanded_angles))
        if forms:
            value = _choose(value, forms, waves)
    elif value not in waves:
        series = _joint(value, waves)
        if series is None:
            series, _ = _partition(value, waves, None, mode)
        value = bounded(value if series is None else series, _collected_angles)
        # Frequency collection can leave a norm over separate axes.
        value = bounded(value, pythagorean)
    if context.trigpower is not TrigPower.AUTO:
        value = next(iter(_circles(value, context.trigpower)), value)
    if value != original and value.has(sp.I):
        if mode is Direction.EXPAND:
            value = bounded(value, TR2i)
        if mode is Direction.COLLECT and value.is_Mul:
            # The harmonic numerator can acquire a common scale through
            # cancellation. Give it the same treatment as an input scale.
            top, bottom = sp.fraction(value)
            if top.is_Add and bottom != 1:
                multiplier, numerator = _scaled(top, _circular(top))
                value = multiplier * numerator / bottom
    # The common scale belongs to the calculation. The writer owns
    # factoring, including when a cancellation leaves just this sum.
    return expression if value == original else scalar * value


def _automatic(value: sp.Expr, waves: Waves) -> sp.Expr:
    if value in waves:
        return value
    return _automatic_form(value, tuple(waves.items()))


@lru_cache
def _automatic_form(
    value: sp.Expr, coordinates: tuple[tuple[sp.Expr, Wave], ...]
) -> sp.Expr:
    """Choose once for a value in the same ordered wave coordinates.

    The settings that select this calculation and any subsequent choice of sine
    or cosine powers belong to the caller. A phase's angle and amplitude are part
    of the key even when only its placeholder appears in the expression.
    """
    waves = dict(coordinates)
    reduced = _wave_form(value, waves)
    return reduced if reduced is not None else _choose(value, _auto_forms(value, waves), waves)


forgotten(_automatic_form.cache_clear)


def _wave_form(value: sp.Expr, waves: Waves) -> sp.Expr | None:
    """Choose from the reduced ratio, independently of its source expression."""
    if operation_count(value) > WAVE_OPERATIONS:
        return None
    ratio = WaveRatio.from_waves(value, waves)
    if ratio is None:
        return _independent_product(value, waves)
    # Temporary names of exponential phases have no visible arithmetic
    # chart. Their reduced ratio alone determines the result.
    layout = None if any(w.amplitude is not None for w in waves.values()) else value
    return _wave_spelling(ratio, layout)


def _polynomial_chart(value: sp.Expr, waves: Waves) -> bool:
    """Two forms with no hidden sum of dependent monomials.

    A single sine, cosine or tangent is transcendental in the Laurent
    field. With several letters allow only a single monomial.
    In particular an unreduced quotient or an arbitrary sum containing
    a circle relation cannot carry a presentation preference.
    """
    if _called_denominator(value):
        return False
    if len(waves) == 1:
        return isinstance(next(iter(waves)), (sp.sin, sp.cos, sp.tan, sp.cot))
    return (
        {w.func for w in waves} <= {sp.sin, sp.cos}
        and all(f.as_base_exp()[0] in waves for f in sp.Mul.make_args(value))
    )


def _wave_factors(value: sp.Expr, waves: Waves) -> list[sp.Expr]:
    """Include the waves common to every term, above or below the line."""
    factors = []
    for part in sp.Mul.make_args(value):
        base, power = part.as_base_exp()
        if base.is_Add and power.is_Integer:
            common, rest = common_factors(base, lambda b: b in waves)
            if common:
                factors.extend(f**power for f in common)
                part = rest**power
        factors.append(part)
    return factors


def _independent_product(value: sp.Expr, waves: Waves) -> sp.Expr | None:
    """Split off multiplicatively separate axes, including common factors.

    Each group has strictly fewer waves. A symbolic coefficient on one
    axis must not change the chart of an independent factor over Q(i).
    """
    if len(waves) < 2:
        return None
    # Connected components of the incidence graph of factors and
    # frequencies. A factor containing both x and y ties their other
    # factors together. A constant rotation contributes no variable.
    parts, _ = frequencies(waves)
    groups = {}
    scale = sp.S.One
    for part in _wave_factors(value, waves):
        active = _visible(part, waves)
        axes = {a for w in active for a in parts[w] if a != sp.pi}
        if not axes:
            scale *= part
            continue
        pieces = [part]
        for key in list(groups):
            if not axes.isdisjoint(key):
                axes.update(key)
                pieces.extend(groups.pop(key))
        groups[frozenset(axes)] = pieces
    if len(groups) < 2:
        return None
    for pieces in groups.values():
        factor = sp.Mul(*pieces)
        active = _visible(factor, waves)
        scale *= _automatic(factor, active)
    return scale


def _real_denominator(above: sp.Expr, below: sp.Expr) -> sp.Expr | None:
    """Remove a Gaussian unit after pairing the opposite frequencies.

    A real denominator can acquire a common (1-i) when Q is made monic.
    The coefficients are Gaussian rationals, so any nonzero one fixes
    this rotation exactly.
    """
    if below.has(sp.I):
        atom = sp.Add.make_args(below)[0]
        unit = atom.as_independent(*atom.atoms(sp.sin, sp.cos), as_Add=False)[0]

        def rotated(part: sp.Expr) -> sp.Expr:
            terms = []
            for term in sp.Add.make_args(part):
                coeff, factor = term.as_independent(*term.atoms(sp.sin, sp.cos), as_Add=False)
                terms.append(sp.expand_mul(coeff * unit.conjugate()) * factor)
            return sp.Add(*terms)

        above = rotated(above)
        below = rotated(below)
        if below.has(sp.I):
            return None
    return above / below


def _separate_poles(projection: sp.Expr) -> sp.Expr | None:
    """Split over the two distinct poles of a monomial denominator.

    Homogenize the numerator with s²+c²=1 before dividing. For example
    (1-3*c²)/(s*c²) becomes (s²-2*c²)/(s*c²) = s/c²-2/s.
    """
    top, bottom = sp.fraction(projection)
    calls = projection.atoms(TrigonometricFunction)
    if len(calls) != 2 or len({w.args[0] for w in calls}) != 1:
        return None
    s, c = sorted(calls, key=lambda w: isinstance(w, sp.cos))
    if not isinstance(s, sp.sin) or not isinstance(c, sp.cos):
        return None
    divisor = sp.Poly(bottom, s, c)
    if len(divisor.terms()) != 1 or min(divisor.degree_list()) < 1:
        return None
    numerator = sp.Poly(top, s, c)
    degree = numerator.total_degree()
    if degree > _DEGREE:
        return None
    terms = {}
    for (i, j), a in numerator.terms():
        d = degree - i - j
        if d % 2:
            return None
        for k in range(d // 2 + 1):
            powers = i + 2*k, j + d - 2*k
            terms[powers] = terms.get(powers, 0) + sp.binomial(d//2, k) * a
    return sp.Add(*(a * s**i * c**j / divisor.as_expr() for (i, j), a in terms.items()))


def _pole_forms(ratio: WaveRatio) -> list[sp.Expr]:
    """Only the pole needs the half step. Pair the remainder separately."""
    poles = ratio.poles()
    angles = [ratio.angle]
    if poles is None:
        tangent = _tangent_coordinate(ratio.top, ratio.bottom, angles)
        return [] if tangent is None else [tangent]
    terms, p, q = poles
    center = sp.Rational(q.degree() + q.monoms()[-1][0], 2)
    if not center.is_integer:
        return []
    above = _series(p, (center,), angles)
    if above is None:
        return []
    if len(q.terms()) == 1:
        return [terms + f for f in (above, *_charts(above, above))]
    below = _series(q, (center,), angles)
    if below is None or below == 0:
        return []
    rest = _real_denominator(above, below)
    return [] if rest is None else [terms + rest]


def _wave_product(ratio: WaveRatio) -> sp.Expr | None:
    """Extract binomials before pairing the remaining frequencies."""
    left, p, a = ratio.factors(ratio.top)
    right, q, b = ratio.factors(ratio.bottom)
    if left == right == 1:
        return None
    u, v = _series(p, (a,), [ratio.angle]), _series(q, (b,), [ratio.angle])
    if u is None or v is None or v == 0:
        return None
    product = _real_denominator(left * u, right * v)
    return None if product is None else TR2i(product)


def _wave_spelling(ratio: WaveRatio, layout: sp.Expr | None = None) -> sp.Expr | None:
    """Every chart is an identity of the same P(z)/Q(z).

    The centered quotient cancels a monomial on both sides. A tangent
    term uses a proven divisor of Q. A product extracts exact binomial
    factors before expanding the remaining frequencies. Circle division
    and Chebyshev projection apply to these derived forms only.
    """
    if ratio.angle is None:
        return ratio.top.LC()
    top, bottom = ratio.top, ratio.bottom
    finite = len(bottom.terms()) == 1
    forms = [] if finite else _pole_forms(ratio)
    linear = False
    letters = {} if layout is None else _circular(layout)

    def choose() -> sp.Expr | None:
        if not forms:
            return None
        if not finite:
            forms.sort(key=lambda f: len(f.atoms(TrigonometricFunction)))
        if layout is not None:
            if _polynomial_chart(layout, letters):
                # Equal support can retain a one-letter polynomial or
                # a monomial. The chart survives in the exact syntax.
                forms.insert(0, layout)
            elif not finite:
                # A quotient with genuine poles need not be shortest
                # over one denominator. Admit its arithmetic chart only
                # if strictly smaller than the ratio's presentations.
                forms.append(layout)
        return _choose(forms[0], forms[1:], {}, linear=linear)

    # An odd span would refine the lattice for *every* frequency. A
    # partial fraction with the same poles needs no such refinement.
    if forms and not ratio.center.is_integer and ratio.angle.as_content_primitive()[0].p % 2:
        return choose()
    above = _series(top, (ratio.center,), [ratio.angle])
    below = _series(bottom, (ratio.center,), [ratio.angle])
    if above is None or below is None or below == 0:
        return None
    series = _real_denominator(above, below)
    if series is not None:
        if finite:
            forms.append(series)
            linear = series.is_Add and not series.as_independent(
                *series.atoms(sp.sin, sp.cos), as_Add=True,
            )[0]
            # The surviving frequencies fix the fundamental sine and
            # cosine. Prefer a monomial if their powers exhaust P.
            paired, rest, offset = ratio.factors(top, fundamental=True)
            if rest.monoms() == [(offset,)]:
                forms.append(paired * rest.LC())
        projection = _projection(series)
        if projection is not None:
            # A quadratic on an existing circle can retain the
            # cosine square, leaving square content in a radical.
            # It is then a visible one-letter polynomial on input.
            t = ratio.angle / 2
            if (
                finite and sp.sin(t) in letters and sp.cos(t) in letters
                and series.atoms(TrigonometricFunction) == {sp.cos(ratio.angle)}
            ):
                forms.insert(0, projection)
            separated = _separate_poles(projection)
            if separated is not None:
                forms.append(separated)
            forms.extend((projection, *_circles(projection)))
        forms.extend((series, *_circles(series)))
    product = _wave_product(ratio)
    if product is not None:
        forms.append(product)
    return choose()


def _joint(value: sp.Expr, waves: Waves) -> sp.Expr | None:
    return attempt(value, lambda e: _harmonics(e, waves))


def _auto_forms(value: sp.Expr, waves: Waves) -> list[sp.Expr]:
    """Project the mixed series and its frequency groups."""
    series = _joint(value, waves)
    combined, forms = _partition(value, waves, series, Direction.AUTO)
    if series is None and combined is not None:
        # Both charts start with the same circle remainders. Without a joint
        # series those remainders are the entire second chart.
        circles = _circles(value)
        forms.extend(_charts(value, combined, circles))
        forms.extend(circles)
    else:
        forms.extend(_charts(value, series))
    return forms


def _charts(
    value: sp.Expr, series: sp.Expr | None, circles: list[sp.Expr] | None = None
) -> list[sp.Expr]:
    """Project both representations before comparing their supports.

    Cancellation can expose an even harmonic, while a local tangent
    can hide the original common frequency. Neither representation
    subsumes the other. Reduce circles on the input and on each
    distinct Chebyshev projection.
    """
    forms = _circles(value) if circles is None else circles.copy()
    if series is not None:
        forms.append(series)
        for basis in dict.fromkeys((series, value)):
            projection = _projection(basis)
            if projection is not None and projection != value and projection not in forms:
                forms.extend((projection, *_circles(projection)))
    return forms


def _partition(
    value: sp.Expr, waves: Waves, series: sp.Expr | None, mode: Direction
) -> tuple[sp.Expr | None, list[sp.Expr]]:
    """One local basis per frequency group, chosen jointly.

    Keep the powers in a monomial on one axis together. Expanding
    sin(t)² and cos(t)² separately would miss their interaction. A
    sum used as a factor can itself reduce, even to a constant.

    If the joint lattice is too large, combine the individual series
    before projecting. Cancellation between groups can leave a single
    harmonic. A constant uses no frequency and consumes no axis.
    """
    if not (value.is_Add or value.is_Mul) or operation_count(value) > WAVE_OPERATIONS:
        return series, []

    value = sp.Mul(*_wave_factors(value, waves))
    parts, axes = frequencies(waves)
    groups = {}
    for term in value.args:
        active = _visible(term, waves)
        if value.is_Mul and term.as_base_exp()[0].is_Add:
            key = term
        elif series is None and len(axes) == 1:
            key = frozenset(w.angle for w in active.values())
        else:
            key = frozenset(a for w in active for a in parts[w] if a != sp.pi)
        groups.setdefault(key, []).append(term)
    pieces = [value.func(*g) for g in groups.values()]
    if len(pieces) < 2 or len(pieces) > AXES + (frozenset() in groups):
        return series, []
    harmonics, choices = [], []
    for part in pieces:
        active = _visible(part, waves)
        if mode is Direction.AUTO and active and part not in waves:
            # A rational factor has the same reduced data inside a
            # mixed product as on its own. Use that chart even when
            # another factor depends on some of the same frequencies.
            reduced = _wave_form(part, active)
            if reduced is not None:
                harmonics.append(reduced)
                choices.append(dict.fromkeys((part, reduced)))
                continue
        result = None
        if active and part not in waves:
            result = attempt(part, lambda e: _harmonics(e, active))
        harmonics.append(part if result is None else result)
        if mode is Direction.AUTO:
            choices.append(dict.fromkeys((part, *_charts(part, result))))
    if series is None:
        series = value.func(*harmonics)
    if not choices or prod(map(len, choices)) > _CHARTS:
        return series, []
    return series, [value.func(*items) for items in product(*choices)]


def _small_angles(value: sp.Basic) -> bool:
    """Bound the degrees before a multiple-angle expansion allocates a
    polynomial, and bound the number of additions before distributing."""
    for wave in value.atoms(TrigonometricFunction):
        terms = sp.Add.make_args(wave.args[0])
        if len(terms) > MULTIPLE_ANGLE:
            return False
        for term in terms:
            n, _ = term.as_coeff_Mul()
            if n.is_Integer and abs(n) > _DEGREE:
                return False
    return True


def _expanded_angles(expression: sp.Basic) -> sp.Basic:
    """Expand only the visible waves. Expand tangents via sine and
    cosine so that poles of tangent at a summand are never introduced."""
    if not _small_angles(expression):
        return expression
    waves = {}
    for wave in expression.atoms(TrigonometricFunction):
        angle = wave.args[0]
        n, _ = angle.as_coeff_Mul()
        if isinstance(wave, (sp.tan, sp.cot)) and (angle.is_Add or n.is_Integer and abs(n) > 1):
            wave_value = TR2(wave)
        else:
            wave_value = wave
        waves[wave] = sp.expand_trig(wave_value)
    return expression.xreplace(waves)


def _linear_form(
    value: sp.Basic, waves: tuple[sp.Basic, ...]
) -> tuple[sp.MatrixBase, sp.Basic] | None:
    """The wave coefficients and constant of an affine combination."""
    try:
        row, rhs = sp.linear_eq_to_matrix(value, waves)
    except ValueError:
        return None
    return row, -rhs[0]


def _collected_angles(expression: sp.Basic) -> sp.Basic:
    """Collect products into harmonics, then gather both coefficients of
    each frequency before choosing its phase. An inner pair of terms is
    never phased while a larger linear combination still owns it."""
    def collected(value: sp.Basic) -> sp.Basic:
        if not (value.is_Add or value.is_Mul or value.is_Pow):
            return value
        waves = tuple(value.atoms(sp.sin, sp.cos))
        if len(waves) < 2:
            return value
        if value.is_Add:
            linear = _linear_form(value, waves)
            if linear is not None:
                row, constant = linear
                columns = {}
                for wave, coefficient in zip(waves, row):
                    columns.setdefault(wave.args[0], {})[wave.func] = coefficient
                return sp.Add(
                    constant,
                    *(_phase_angle(t, pair) for t, pair in columns.items()),
                )
        return value.func(*(collected(arg) for arg in value.args))

    return TR2i(collected(expression))


def _phase_angle(angle: sp.Basic, coefficients: dict) -> sp.Basic:
    """Write a real nonzero vector as amplitude and phase."""
    a = coefficients.get(sp.sin, sp.S.Zero)
    b = coefficients.get(sp.cos, sp.S.Zero)
    if a and b:
        # A scale can emerge only after cancellation. Taking it out of
        # the two coefficients keeps the phase defined even at its zeros.
        scale, u, v = cofactors(a, b) or (sp.S.One, a, b)
        radius = u**2 + v**2
        if real_where_defined(u) and real_where_defined(v) and positivity.positive(radius):
            phase = sp.atan2(v, u)
            if isinstance(phase, sp.atan2):
                phase = _axis_phase(phase)
            return scale * sp.sqrt(radius) * sp.sin(angle + phase)
    return a * sp.sin(angle) + b * sp.cos(angle)


def _trigonometric_constants(expression: sp.Basic) -> sp.Basic:
    """Write sums and products of trigonometric values at rational multiples of pi as
    rationals or quadratic surds, where they are.

    `COS(pi/7) - COS(2*pi/7) + COS(3*pi/7)` is 1/2 and
    `SIN(pi/7)*SIN(2*pi/7)*SIN(3*pi/7)` is `SQRT(7)/8`, though no single call
    simplifies. Each value is algebraic; if its minimal polynomial has degree one or
    two, it is solved. `_quadratic_minimal` finds that polynomial exactly, and when
    there are two roots of different sign, the one with the sign of the constant is kept.

    Single calls are skipped: sympy already evaluates those it can, and the rest have no
    degree-two form.
    """
    return expression.replace(
        lambda part: isinstance(part, sp.Add | sp.Mul),
        _trigonometric_part,
        simultaneous=False,
    )


def _trigonometric_part(part: sp.Add | sp.Mul) -> sp.Basic:
    """Evaluate the constant, gathering numeric factors from a product."""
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
        sign = positivity.sign(part)
        signs = [positivity.sign(candidate) for candidate in candidates]
        if sign is None or None in signs or signs.count(sign) != 1:
            return part
        candidates = [candidates[signs.index(sign)]]
    (candidate,) = candidates
    return candidate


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
        written[call] = wave_as_power(call, rising, falling, power(sp.Rational(1, 2)))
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


# -- inverse functions --------------------------------------------------------


#: Limits for combining arctangents of numbers: the number of terms searched for
#: subsets that add up to a multiple of pi (the whole sum is always tried), the integer
#: multiple each may carry, and the bit size the Gaussian integer products may reach.
_ARCTANGENTS = 8
_ARCTANGENT_MULTIPLE = 12
_ARCTANGENT_BITS = 4096


def _complementary_phase(expression: sp.Add) -> sp.Basic:
    """Measure a real phase from the imaginary axis where x/y is defined.

    Only combine an existing pair. Introducing x/y into ATAN(y, x) would
    lose the value on the real axis. If y canceled out of x/y, the sum
    itself can be defined at y = 0 and the identity need not hold there.
    """
    terms = expression.as_coefficients_dict()
    for phase, weight in terms.items():
        if not isinstance(phase, sp.atan2):
            continue
        y, x = phase.args
        if not (real_where_defined(x) and real_where_defined(y)) or y.is_zero:
            continue
        ratio = x / y
        if sp.fraction(ratio)[1] not in (y, -y):
            continue
        sign, arc = sp.atan(ratio).as_coeff_Mul()
        if isinstance(arc, sp.atan) and terms.get(arc) == sign * weight:
            return expression + weight * (sp.pi * sp.sign(y) / 2 - phase - sign * arc)
    return expression


def arc_tangent_sum(expression: sp.Add) -> sp.Basic:
    """Combine a phase with its complement and arctangents of rationals.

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
    if expression.has(sp.atan2):
        expression = _complementary_phase(expression)
        if not expression.is_Add:
            return expression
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


def _triangle_arc(expression: sp.Basic, context: Context) -> sp.Basic | None:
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
        root = joined_product(root)
        if not (isinstance(root, sp.Pow) and root.exp is sp.S.Half):
            continue
        square = root.base + other**2
        if not expands_within_reach(square):
            continue
        square = multiplied_out(square)
        if other.free_symbols and square.has(*other.free_symbols):
            continue
        if positivity.positive(square):
            return arc(other / sp.sqrt(square))
    return None


def _over_a_root(argument: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`u` and `v` where `argument` is `u/SQRT(v)`, a number before the root being in
    `u`. A finished denominator may already have taken the square root,
    as in `SQRT(1 - COS(t)^2) = ABS(SIN(t))`."""
    numerator, denominator = sp.fraction(sp.together(argument))
    number, root = joined_product(denominator).as_independent(
        *denominator.free_symbols, as_Add=False
    )
    if isinstance(root, sp.Pow) and root.exp is sp.S.Half:
        return numerator / number, root.base
    if root != 1 and root.is_nonnegative:
        return numerator / number, root**2
    return None


def _vanishes(difference: sp.Basic) -> bool:
    """Whether this difference expands to zero.

    Recognizing the triangle in `(x + 1)/SQRT(x^2 + 2*x + 2)` requires expanding rather
    than comparing trees.
    """
    if not expands_within_reach(difference):
        return False
    difference = multiplied_out(difference)
    if difference.has(sp.sin, sp.cos):
        difference = bounded(difference, pythagorean)
    return bool(difference.is_zero)


#: Arcs whose small multiples under a sine or cosine are expanded, and the largest
#: multiple. `TAN` is expanded only over the arctangent, the one arc whose multiple
#: tangent is a rational function.
_ARCS = (sp.asin, sp.acos, sp.atan)
_ARC_MULTIPLE = 4

#: The largest multiple of an arc of a real rational number that is expanded. Its sine
#: and cosine are a power of a number in a quadratic field, so the value stays small
#: for multiples far above `_ARC_MULTIPLE`.
_RATIONAL_ARC_MULTIPLE = 64


def _shifted_arc(expression: sp.Basic) -> bool:
    """An arc shifted by a standard angle, both with simple exact values
    for the addition formula, as in COS(ATAN(1/3) - pi/4)."""
    if not isinstance(expression, (sp.sin, sp.cos, sp.tan)):
        return False
    angle = expression.args[0]
    if not angle.is_Add or len(angle.args) != 2:
        return False
    arc, offset = angle.as_independent(sp.pi, as_Add=True)
    multiple, arc = arc.as_coeff_Mul()
    if abs(multiple) != 1 or not isinstance(arc, _ARCS) or not _is_real_rational_arc(arc):
        return False
    turns = offset.as_coefficient(sp.pi)
    return turns is not None and turns.is_Rational and turns.q in (3, 4, 6)


def _is_arc_multiple(expression: sp.Basic) -> bool:
    """Expand a sine, cosine or tangent of a multiple of an arc algebraically.

    Sympy writes `SIN(ACOS(x))` as `SQRT(1 - x^2)`, and the multiple-angle formulas
    extend that to `SIN(2*ACOS(x))` = `2*x*SQRT(1 - x^2)`. This holds on the whole
    plane, since the formulas are identities. An arc of a real rational number is
    expanded up to a larger multiple: `SIN(5*ATAN(3/2))` is `-597*SQRT(13)/2197`.
    """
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


def half_angle_root(power: sp.Pow) -> sp.Basic:
    """Take a square root of `a*(1 ± COS(u))` using the real half angle.

    The square is `2*a*COS(u/2)^2` or `2*a*SIN(u/2)^2`. Taking its root
    introduces the absolute value, so `SQRT((1 + COS(6))/2)` is `-COS(3)`
    and `SQRT((1 + COS(y))/2)` is `ABS(COS(y/2))` for real `y`.
    """
    base = power.base
    if not (power.exp.is_Rational and power.exp.q == 2 and base.is_Add and base.has(sp.cos)):
        return power
    cosines = [k for k in kernel_names([base], rational=True) if isinstance(k, sp.cos)]
    if len(cosines) != 1:
        return power
    (cosine,) = cosines
    half = cosine.args[0] / 2
    if not real_where_defined(half):
        return power
    constant, term = base.as_independent(cosine, as_Add=True)
    slope = term.as_coefficient(cosine)
    if slope is None or constant.is_zero is not False:
        return power
    if slope == constant:
        return (2 * constant * sp.cos(half) ** 2) ** power.exp
    if slope == -constant:
        return (2 * constant * sp.sin(half) ** 2) ** power.exp
    return power


def _axis_phase(call: sp.atan2) -> sp.Basic:
    """Measure from the imaginary axis for a unit ordinate, or locate a real point."""
    ordinate, abscissa = call.args
    if ordinate in (1, -1) and real_where_defined(abscissa):
        return ordinate * (sp.pi / 2 - sp.atan(abscissa))
    if ordinate == 0:
        if positivity.positive(abscissa):
            return sp.S.Zero
        if positivity.positive(-abscissa):
            return sp.pi
    return call


#: Bounds on the number of charts and the order of the resulting series.
_CHARTS = 64
_DEGREE = 4 * MULTIPLE_ANGLE


def pythagorean(expression: sp.Basic) -> sp.Basic:
    """A standalone circle calculation for limits, arcs and solving."""
    return _choose(expression, _circles(expression), {})


def _circles(expression: sp.Expr, basis: TrigPower = TrigPower.AUTO) -> list[sp.Expr]:
    """The two remainders modulo s²+c²=1 and an admissible tangent chart.

    Multiplication and clearing denominators are internal to division.
    Only a change by a circle relation supplies a candidate.
    """
    if (
        not expression.has(sp.sin, sp.cos)
        or operation_count(expression) > WAVE_OPERATIONS
    ):
        return []
    return _remainders(expression, basis)


def _remainders(expression: sp.Expr, basis: TrigPower) -> list[sp.Expr]:
    names = kernel_names([expression], rational=True)
    pairs = {}
    for call in names:
        if isinstance(call, (sp.sin, sp.cos)):
            pairs.setdefault(call.args[0], {})[call.func] = names[call]
    if not pairs:
        return []
    bare = expression.xreplace(names)
    back = {symbol: call for call, symbol in names.items()}
    for angle, pair in pairs.items():
        for head in (sp.sin, sp.cos):
            if head not in pair:
                symbol = pair[head] = sp.Dummy()
                back[symbol] = head(angle)
    ratio = sp.fraction(sp.together(bare))
    if not all(bounded_polynomial(part, WAVE_TERMS) for part in ratio):
        return []
    expanded = list(map(sp.expand, ratio))

    candidates = []
    # Prefer the original denominator on a tie, even if a different
    # circle remainder admits the same tangent coordinate.
    denominators = [expanded[1]]
    for choice, squared, other in (
        (TrigPower.COSINES, sp.sin, sp.cos), (TrigPower.SINES, sp.cos, sp.sin),
    ):
        if basis not in (TrigPower.AUTO, choice):
            continue
        rules = [(pair[squared], 1 - pair[other] ** 2) for pair in pairs.values()]
        parts = [
            squares_reduced(part, rules, WAVE_TERMS)
            for part in expanded
        ]
        if None in parts or parts[1] == 0:
            return []
        if parts != expanded:
            denominators.append(parts[1])
            candidates.append((parts[0] / parts[1]).xreplace(back))
    if basis is TrigPower.AUTO and len(pairs) == 1:
        angle, pair = next(iter(pairs.items()))
        for denominator in dict.fromkeys(denominators):
            projected = _projective(expanded[0], denominator, pair, angle)
            if projected is not None:
                candidates.append(projected.xreplace(back))
    return candidates


def _projective(
    top: sp.Basic, bottom: sp.Basic, pair: dict, angle: sp.Basic
) -> sp.Basic | None:
    """Project the numerator over a common power of v onto t = u/v.

    A factor v^d in every denominator term guarantees the pole already
    exists. Read the monomial gcd so 2c³-c and c(2c²-1) give the same
    chart, leaving 2c²-1 below the line. Homogenize the numerator to
    degree d using u²+v²=1 and divide by v^d. A term u^i v^j gives
    t^i (1+t²)^((d-i-j)/2).
    """
    s, c = pair[sp.sin], pair[sp.cos]
    (p, q), rest = sp.Poly(bottom, s, c, domain=sp.EXRAW).terms_gcd()
    if bool(p) == bool(q) or max(p, q) > _DEGREE:
        return None
    u, v, d, wave = (s, c, q, sp.tan) if q else (c, s, p, sp.cot)
    t = sp.Dummy()
    terms = []
    for (i, j), coefficient in sp.Poly(top, u, v, domain=sp.EXRAW).terms():
        k = d - i - j
        if k < 0 or k % 2:
            return None
        terms.append(coefficient * t**i * (1 + t**2)**(k // 2))
    polynomial = sp.Add(*terms)
    if not bounded_polynomial(polynomial, WAVE_TERMS):
        return None
    return sp.expand(polynomial).xreplace({t: wave(angle)}) / rest.as_expr()


def _tangent_coordinate(top: sp.Poly, bottom: sp.Poly, angles: list[sp.Expr]) -> sp.Expr | None:
    """Split a Laurent quotient into its finite series and a simple pole.

    The difference of two exponent vectors defines a single frequency,
    possibly a sum or difference of angles. In its rotated coordinate
    v = exp(i*t), 1/(v+1) = (1-i*tan(t/2))/2. Only the pole requires
    the half step. Centering the entire fraction there would also turn
    an adjacent cos(t) into harmonics of t/2.
    """
    if len(bottom.terms()) != 2:
        return None
    (m, c), (n, d) = bottom.terms()
    # The ratio of the coefficients fixes the pole. Carry their common
    # scalar along in the denominator of the result.
    symbols = c.free_symbols | d.free_symbols
    c, scale = c.as_independent(*symbols, as_Add=False)
    d, other = d.as_independent(*symbols, as_Add=False)
    if scale != other or c.has(sp.Function) or d.has(sp.Function):
        return None
    width = max(expanded_terms(c), expanded_terms(d))
    if width**2 > WAVE_TERMS:
        return None
    norm = multiplied_out(d * d.conjugate())
    rotation = multiplied_out(c * d.conjugate() / norm)
    phase = sp.arg(rotation)
    if not (phase / sp.pi).is_Rational:
        return None
    if multiplied_out(rotation - sp.cos(phase) - sp.I*sp.sin(phase)) != 0:
        return None
    # Set v = (c/d) z^(m-n). Divide out d z^n from both sides,
    # leaving P(v)/(v + 1) if the numerator lies on the same lattice.
    step = tuple(i - j for i, j in zip(m, n))
    axis = next(i for i, s in enumerate(step) if s)
    angle = sum(s*a for s, a in zip(step, angles)) + phase
    terms = {}
    size = 0
    for powers, amount in top.terms():
        k = (powers[axis] - n[axis]) // step[axis]
        if abs(k) > _DEGREE or any(i - j != k*s for i, j, s in zip(powers, n, step)):
            return None
        unit = sp.cos(k*phase) - sp.I*sp.sin(k*phase)
        coefficient = amount * unit * d.conjugate() / norm
        # (v^k - (-1)^k)/(v + 1) has |k| terms. Count the residue too.
        size += (abs(k) + 1) * expanded_terms(coefficient)
        if size > WAVE_TERMS:
            return None
        terms[k] = multiplied_out(coefficient)

    # P(v) - P(-1) is divisible by v + 1 even for Laurent P.
    # Shift to nonnegative exponents for ordinary polynomial division.
    residue = sum(-a if k % 2 else a for k, a in terms.items())
    terms[0] = terms.get(0, 0) - residue
    offset = -min(terms)
    v = sp.Dummy()
    poly = sp.Poly.from_dict({(k + offset,): f for k, f in terms.items()}, v, domain=sp.EXRAW)
    quotient = poly.exquo(sp.Poly(v + 1, v, domain=sp.EXRAW))
    finite = _series(quotient, (offset,), [angle])
    if finite is None:
        return None
    return (finite + residue/2 - multiplied_out(sp.I*residue/2)*sp.tan(angle/2)) / scale


def _harmonics(expression: sp.Basic, waves: Waves | None = None) -> sp.Basic | None:
    """The quotient of two finite Fourier series for a rational function of waves.

    For each independent term t in the angles, use z = exp(I*t) at
    the common rational step of its multiples. A sum of angles is a
    product of these generators. A monomial denominator after cancellation
    means the whole answer is a finite series. Separate a simple pole
    in a combined frequency when possible. For the remaining quotients,
    pair powers around the denominator's middle frequency.
    """
    if waves is None:
        waves = _circular(expression)
    pair = laurent(expression, waves)
    if pair is None:
        return None
    numerator, denominator, axes = pair
    # Cancellation can leave a one-dimensional series or a constant.
    # Choose the projections from the remaining frequencies.
    present = numerator.free_symbols | denominator.free_symbols
    support = {z: angle for z, angle in axes.items() if z in present}
    if not support:
        return numerator / denominator
    symbols = list(support)
    angles = list(support.values())
    top, bottom = (sp.Poly(part, *symbols) for part in (numerator, denominator))
    if bottom.is_zero:
        return None
    terms = bottom.terms()
    if len(terms) == 1:
        [(shift, scale)] = terms
        return _series(top, shift, angles, scale)
    tangent = _tangent_coordinate(top, bottom, angles)
    if tangent is not None:
        return tangent
    # The remaining quotient chart centers one axis. Combining distinct
    # poles here would spread each across the other wave's coefficients.
    bounds = [(min(ns), max(ns)) for ns in zip(*bottom.monoms())]
    if sum(lo != hi for lo, hi in bounds) > 1:
        return None
    shift = tuple(sp.Rational(lo + hi, 2) for lo, hi in bounds)
    above = _series(top, shift, angles)
    if above is None:
        return None
    below = _series(bottom, shift, angles)
    if below is None or below == 0:
        return None
    # Centering a conjugate pair can leave an overall imaginary unit
    # (z - 1/z = 2*i*sin(t)). Remove it before rationalizing.
    if below.has(sp.I) and not (rotated := sp.expand_mul(-sp.I * below, deep=False)).has(sp.I):
        above, below = sp.expand_mul(-sp.I * above, deep=False), rotated
    complex_input = expression.has(sp.I) or any(w.amplitude is not None for w in waves.values())
    if (
        len(angles) == 1 and below.has(sp.I) and complex_input
        and real_where_defined(angles[0])
    ):
        # A real angle gives conjugate(z) = 1/z. Rationalize in the
        # Laurent ring, while products are still convolutions. Doing
        # this after reading out the waves introduces new products of
        # half angles into a supposedly collected answer.
        degree = bottom.degree()
        mirror = sp.Poly.from_dict({
            (degree - k,): sp.conjugate(c) for (k,), c in terms
        }, *symbols)
        if mirror.as_expr().has(sp.conjugate) or not all(
            bounded_ratio(p.as_expr() * mirror.as_expr()) for p in (top, bottom)
        ):
            return None
        above = _series(top * mirror, (degree,), angles)
        below = _series(bottom * mirror, (degree,), angles)
        if above is None or below is None or below == 0:
            return None
    elif any(n.q != 1 for n in shift):
        # A half step can be internal to rationalization. Centering alone
        # supplies no reason to refine the output frequency lattice.
        return None
    quotient = above / below
    if not bounded_ratio(quotient):
        return None
    # Polynomial cancellation in z fixes a common scalar only up to
    # a unit. Remove it in the wave coordinates before asking whether
    # coefficients are real (e.g. both may carry 1 - I).
    if quotient.has(sp.I) and not complex_input:
        reduced = cancel_ratio(quotient, tuple(sp.ordered(quotient.atoms(sp.sin, sp.cos))))
        return None if reduced is None else reduced[0] / reduced[1]
    return quotient


def _series(
    poly: sp.Poly, shift: tuple, angles: list, scale: sp.Expr = sp.S.One
) -> sp.Basic | None:
    """Pair opposite frequencies about the same origin in both polynomials."""
    coefficients = poly.terms()
    if len(coefficients) > 2 * _DEGREE + 1:
        return None
    terms = {}
    for monomial, value in coefficients:
        frequency = tuple(n - k for n, k in zip(monomial, shift))
        if sum(map(abs, frequency)) > _DEGREE:
            return None
        terms[frequency] = value / scale
    harmonics = terms.pop((0,) * len(angles), sp.S.Zero)
    while terms:
        frequency, forward = terms.popitem()
        backward = terms.pop(tuple(-n for n in frequency), 0)
        t = sum(n * angle for n, angle in zip(frequency, angles))
        if t.is_Add and len(angles) > 1:
            t = sp.factor_terms(t)
        harmonics += sp.expand_mul(forward + backward) * sp.cos(t)
        harmonics += sp.expand_mul(sp.I * (forward - backward)) * sp.sin(t)
    return harmonics


def _projection(fourier: sp.Expr) -> sp.Expr | None:
    """One polynomial chart suffices for both sides of a rational series.

    COS(n*t) gives T_n(c) and SIN(n*t) gives s*U_(n-1)(c), with c = COS(t)
    and s = SIN(t). Ordinary circle division supplies the other chart.
    A single even harmonic can use its half step without introducing
    fractions, e.g. 1 - COS(2*x) = 2*SIN(x)^2.
    """
    parts = {w: w.args[0].as_content_primitive() for w in fourier.atoms(sp.sin, sp.cos)}
    if len({a for _, a in parts.values()}) != 1:
        return None
    step = reduce(sp.gcd, (n for n, _ in parts.values()))
    if len(set(parts.values())) == 1:
        if step.p % 2:
            return None
        step /= 2
    images = {}
    for wave, (multiple, axis) in parts.items():
        n = int(multiple / step)
        if n > _DEGREE:
            return None
        c = sp.cos(step * axis)
        images[wave] = (sp.chebyshevt(n, c) if isinstance(wave, sp.cos)
                        else sp.sin(step * axis) * sp.chebyshevu(n - 1, c))
    projected = fourier.xreplace(images)
    return projected if bounded_ratio(projected) else None
