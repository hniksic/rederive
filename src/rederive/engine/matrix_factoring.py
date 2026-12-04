"""Factoring a matrix into a product of matrices: Factor's tUring and scHmidt amounts.

`FACTOR(A, Turing)` writes an m-by-n matrix as `P . L . D . U . R`: a permutation, a
unit lower triangular matrix, the diagonal of pivots, a unit upper triangular matrix,
and the reduced row echelon form of `A` (the identity when `A` is square and of full
rank). `FACTOR(A, Schmidt)` is the Gram-Schmidt factorization `Q . R`, Q with
orthonormal columns and R upper triangular with a positive diagonal, or `Q . R . P` with
a column permutation P when the columns of `A` are dependent.

Both are exact over the entries given. Elimination may pivot on an entry with variables
that vanishes at some of their values, so the factorization is the generic one: it
holds wherever its entries are defined. Such a pivot must be shown not identically
zero (see `somewhere_nonzero`), and a pivot that is a number must be proved nonzero.

`reduced_echelon` is the elimination of `ROW_REDUCE` and `RANK`, generic for the one and
at every value of the variables for the other.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import sympy as sp

from rederive.engine import budget
from rederive.engine.boundary import Amount
from rederive.engine.vectors import from_matrix, matrix_of

__all__ = [
    "MATRIX_AMOUNTS",
    "Samples",
    "matrix_factors",
    "matrix_product",
    "reduced_echelon",
    "somewhere_nonzero",
    "vanishes",
]

#: The amounts that factor a matrix rather than its elements.
MATRIX_AMOUNTS = (Amount.TURING, Amount.SCHMIDT)

#: Values of a variable in its declared domain, to evaluate an entry at (see
#: `somewhere_nonzero`); empty if there are none to offer.
type Samples = Callable[[sp.Symbol], Sequence[sp.Expr]]

#: How many points `somewhere_nonzero` evaluates an entry at.
_WITNESSES = 4


def matrix_factors(
    value: sp.Basic, amount: Amount, samples: Samples | None = None
) -> list[sp.Basic] | None:
    """The factors of the matrix `value` by `amount`, as vectors of rows, or None when
    `value` is not a matrix, has no such factorization (the zero matrix has no
    Gram-Schmidt factors), or a pivot or a dependence is undecided. `samples` are the
    values of the variables an entry may be evaluated at (see `somewhere_nonzero`)."""
    matrix = matrix_of(value)
    if matrix is None:
        return None
    if amount is Amount.TURING:
        factors = _turing(matrix, samples)
    else:
        factors = _schmidt(matrix, samples)
    if factors is None:
        return None
    return [from_matrix(factor) for factor in factors]


def matrix_product(
    value: sp.Basic,
    amount: Amount,
    finish: Callable[[sp.Expr], sp.Expr] | None = None,
    samples: Samples | None = None,
) -> sp.Basic | None:
    """The factors of the matrix `value` by `amount` as their product `P . L . D . U .
    R`, held unevaluated, or None (see `matrix_factors`). `finish` is applied to each
    entry, as Factor rounds its factors."""
    from rederive.engine.to_sympy import Dot

    factors = matrix_factors(value, amount, samples)
    if factors is None:
        return None
    if finish is not None:
        factors = [
            from_matrix(matrix_of(factor).applyfunc(finish)) for factor in factors
        ]
    product = factors[0]
    for factor in factors[1:]:
        product = Dot(product, factor)
    return product


def _turing(
    matrix: sp.ImmutableMatrix, samples: Samples | None
) -> list[sp.Matrix] | None:
    """`[P, L, D, U, R]` with `matrix = P . L . D . U . R`, or None if a pivot is
    undecided.

    Elimination goes column by column. The pivot of a column is chosen among the entries
    in and below the current row that are proved nonzero, or have variables and are
    shown not identically zero (see `somewhere_nonzero`): a number before a
    symbolic entry, and among numbers the one of largest magnitude (the magnitude only
    chooses; any nonzero pivot gives an exact factorization). A column with no such
    entry but one not proved zero is undecided. A row left without a pivot gets 1 in
    `D`.
    """
    rows, columns = matrix.shape
    work = [list(matrix.row(row)) for row in range(rows)]
    origin = list(range(rows))
    lower = sp.zeros(rows, rows)
    pivots: list[tuple[int, sp.Expr]] = []
    for col in range(columns):
        done = len(pivots)
        if done == rows:
            break
        zeros = {row: vanishes(work[row][col]) for row in range(done, rows)}
        candidates = [
            row
            for row, zero in zeros.items()
            if zero is False
            or (zero is None and somewhere_nonzero(work[row][col], samples))
        ]
        if not candidates:
            if None in zeros.values():
                return None
            continue
        chosen = _pivot_row(candidates, [work[row][col] for row in candidates])
        work[done], work[chosen] = work[chosen], work[done]
        origin[done], origin[chosen] = origin[chosen], origin[done]
        for col_before in range(done):
            lower[done, col_before], lower[chosen, col_before] = (
                lower[chosen, col_before],
                lower[done, col_before],
            )
        pivot = work[done][col]
        for row in range(done + 1, rows):
            multiplier = _tidy(work[row][col] / pivot)
            lower[row, done] = multiplier
            work[row] = [
                _tidy(entry - multiplier * above)
                for entry, above in zip(work[row], work[done], strict=True)
            ]
            work[row][col] = sp.S.Zero
        pivots.append((col, pivot))
    permutation = sp.zeros(rows, rows)
    for position, row in enumerate(origin):
        permutation[row, position] = 1
    unit_lower = lower + sp.eye(rows)
    diagonal = sp.diag(
        *(pivot for _, pivot in pivots), *([sp.S.One] * (rows - len(pivots)))
    )
    scaled = [
        [_tidy(entry / pivots[row][1]) for entry in work[row]]
        if row < len(pivots)
        else work[row]
        for row in range(rows)
    ]
    unit_upper = sp.eye(rows)
    for row in range(len(pivots)):
        for later in range(row + 1, len(pivots)):
            unit_upper[row, later] = scaled[row][pivots[later][0]]
    echelon = (unit_upper.inv() * sp.Matrix(scaled)).applyfunc(_tidy)
    return [permutation, unit_lower, diagonal, unit_upper, echelon]


def _pivot_row(rows: list[int], entries: list[sp.Expr]) -> int:
    """Which of `rows` holds the pivot: the first number of largest magnitude, or the
    first entry if none is a number."""
    numbers = [
        (row, entry) for row, entry in zip(rows, entries, strict=True) if entry.is_number
    ]
    if not numbers:
        return rows[0]
    best, _ = max(numbers, key=lambda pair: abs(complex(sp.N(pair[1], 30))))
    return best


def _schmidt(
    matrix: sp.ImmutableMatrix, samples: Samples | None
) -> list[sp.Matrix] | None:
    """`[Q, R]` with `matrix = Q . R`, or `[Q, R, P]` with `matrix = Q . R . P` when the
    columns are dependent; None for the zero matrix, or if a column's dependence is
    undecided.

    Each column in turn is made orthogonal to the unit vectors found so far; one left
    with nothing is dependent and goes after the independent ones, which `P` records.
    One left with an entry proved nonzero, or with variables and shown not identically
    zero (see `somewhere_nonzero`), is independent; one left with no such
    entry but one not proved zero is undecided.
    """
    rows, columns = matrix.shape
    # Over real entries nothing is conjugated: a norm of symbolic entries would be, and
    # the conjugate of its root does not simplify.
    real = all(entry.is_real for entry in matrix)
    units: list[sp.Matrix] = []
    independent: list[int] = []
    dependent: list[int] = []
    norms: list[sp.Expr] = []
    for col in range(columns):
        column = sp.Matrix(matrix.col(col))
        residual = column
        for unit in units:
            residual = residual - _inner(unit, column, real) * unit
        residual = residual.applyfunc(_tidy)
        zeros = [vanishes(entry) for entry in residual]
        if all(zeros):
            dependent.append(col)
            continue
        if not any(
            zero is False or (zero is None and somewhere_nonzero(entry, samples))
            for zero, entry in zip(zeros, residual, strict=True)
        ):
            return None
        norm = _tidy(sp.sqrt(sp.factor(_inner(residual, residual, real))))
        units.append(residual.applyfunc(lambda entry, norm=norm: _tidy(entry / norm)))
        norms.append(norm)
        independent.append(col)
    if not units:
        return None
    order = independent + dependent
    orthonormal = sp.Matrix.hstack(*units)
    triangular = sp.zeros(len(units), columns)
    for row, unit in enumerate(units):
        triangular[row, row] = norms[row]
        for position in range(row + 1, columns):
            triangular[row, position] = _tidy(
                _inner(unit, sp.Matrix(matrix.col(order[position])), real)
            )
    if not dependent:
        return [orthonormal, triangular]
    permutation = sp.zeros(columns, columns)
    for position, col in enumerate(order):
        permutation[position, col] = 1
    return [orthonormal, triangular, permutation]


def _inner(left: sp.Matrix, right: sp.Matrix, real: bool) -> sp.Expr:
    """The inner product of two columns, conjugating the left one unless they are
    `real`."""
    pairs = zip(left, right, strict=True)
    return _tidy(sum(a * b if real else sp.conjugate(a) * b for a, b in pairs))


def _tidy(entry: sp.Expr) -> sp.Expr:
    """An entry in lowest terms, a number with the radicals of its denominator
    rationalized and in rectangular form.

    Only a number is rationalized: `radsimp` takes `ABS(x + 6)` for `x + 6`.
    """
    entry = sp.cancel(sp.together(entry))
    if not entry.is_number:
        return entry
    if entry.has(sp.I):
        entry = sp.expand(entry)
    if any(not power.exp.is_Integer for power in entry.atoms(sp.Pow)):
        entry = sp.radsimp(entry)
    return entry


# SymPy behavior, as documented: rref and rank take an entry they can't prove zero for
# nonzero, and the matrices tutorial leaves a better zero test to the caller's
# `iszerofunc`: `Matrix([[1, 0], [0, acos(1/3) - 2*atan(sqrt(2)/2)]])`, whose second entry
# on the diagonal is 0, has rank 2, and `Matrix([[atan(sinh(x)) - asin(tanh(x)), 1], [0,
# 0]])` for real `x` is divided by an entry that is identically 0.
def reduced_echelon(
    matrix: sp.MatrixBase, generic: bool, samples: Samples | None = None
) -> tuple[sp.ImmutableMatrix, list[int]]:
    """The reduced row echelon form of `matrix` by Gauss-Jordan elimination, and the
    columns of its pivots.

    A column's pivot is the first entry left in it that is proved nonzero for every
    value of its variables, and a column whose entries left are all proved zero has
    none. Otherwise there is no pivot that holds at every value. If `generic`, the
    first entry with variables shown not identically zero is then the pivot
    (see `somewhere_nonzero`, which evaluates an entry at `samples`), and the form is
    the generic one, that of the matrix over the functions of its variables: at a value
    where that pivot vanishes, the form at that value differs. A number has no generic
    value, and an entry not shown to be anything but zero can't be divided by, so where
    no entry with variables can be the pivot, or if not `generic`, the form is
    undecided, and ValueError is raised.
    """
    rows = [list(matrix.row(row)) for row in range(matrix.rows)]
    pivots: list[int] = []
    for col in range(matrix.cols):
        done = len(pivots)
        if done == len(rows):
            break
        zeros = [vanishes(rows[row][col]) for row in range(done, len(rows))]
        if False in zeros:
            chosen = done + zeros.index(False)
        else:
            symbolic = (
                done + index
                for index, zero in enumerate(zeros)
                if zero is None
                and generic
                and somewhere_nonzero(rows[done + index][col], samples)
            )
            found = next(symbolic, None)
            if found is not None:
                chosen = found
            elif None in zeros:
                raise ValueError("undecided pivot")
            else:
                for row in range(done, len(rows)):
                    rows[row][col] = sp.S.Zero
                continue
        rows[done], rows[chosen] = rows[chosen], rows[done]
        lead = rows[done][col]
        rows[done] = [_reduced_entry(entry / lead) for entry in rows[done]]
        rows[done][col] = sp.S.One
        for row in range(len(rows)):
            factor = rows[row][col]
            if row == done or factor == 0:
                continue
            rows[row] = [
                _reduced_entry(entry - factor * above)
                for entry, above in zip(rows[row], rows[done], strict=True)
            ]
            rows[row][col] = sp.S.Zero
        pivots.append(col)
    return sp.ImmutableMatrix(rows), pivots


def _reduced_entry(entry: sp.Expr) -> sp.Expr:
    """An entry of a matrix being reduced, over one denominator in lowest terms."""
    return sp.cancel(sp.together(entry))


def somewhere_nonzero(entry: sp.Expr, samples: Samples | None) -> bool:
    """Whether `entry` is shown to have variables and not to be identically zero, so
    that the generic form may divide by it: it is nonzero at some values of them, and
    may still vanish at others.

    Simplifying an entry that is zero at every value doesn't always show it, as for
    `ATAN(SINH(x)) - ASIN(TANH(x))`, so not being proved zero shows nothing. A rational
    function of the variables is not identically zero if its numerator in lowest terms
    has a coefficient proved nonzero: such a polynomial is not zero everywhere on an
    interval, nor at every integer.
    Any entry is not identically zero if it is proved nonzero at a point, exactly: the
    variables are given values from `samples`, each at a different place in its values,
    at up to `_WITNESSES` points.
    """
    symbols = sorted(entry.free_symbols, key=sp.default_sort_key)
    if not symbols:
        return False
    if entry.is_rational_function(*symbols):
        numerator, _ = sp.fraction(_reduced_entry(entry))
        try:
            coefficients = sp.Poly(numerator, *symbols).coeffs()
        except sp.PolynomialError:
            coefficients = []
        if any(vanishes(coefficient) is False for coefficient in coefficients):
            return True
    if samples is None:
        return False
    values = [samples(symbol) for symbol in symbols]
    if not all(values):
        return False
    for attempt in range(_WITNESSES):
        point = {
            symbol: options[(attempt + place) % len(options)]
            for place, (symbol, options) in enumerate(zip(symbols, values, strict=True))
        }
        if _nonzero_at(entry, point):
            return True
    return False


def _nonzero_at(entry: sp.Expr, point: dict[sp.Symbol, sp.Expr]) -> bool:
    """Whether `entry` is defined at `point` and proved nonzero there."""

    def decided() -> bool:
        value = entry.subs(point)
        if not value.is_number or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            return False
        return vanishes(value) is False

    try:
        return bool(budget.within(budget.DECIDING, decided))
    except Exception:
        return False


def vanishes(entry: sp.Expr) -> bool | None:
    """Whether `entry` is zero for every value of its variables, False if for none,
    None if neither or undecided.

    A number that simplifying leaves undecided is decided by its minimal polynomial, if
    it is algebraic and that is found within a budget: it is zero exactly if the
    polynomial is the variable.
    """
    known = entry.is_zero
    if known is not None:
        return known
    simplified = sp.simplify(entry)
    known = simplified.is_zero
    if known is not None or not simplified.is_number:
        return known
    unknown = sp.Dummy()
    try:
        minimal = budget.within(
            budget.DECIDING, lambda: sp.minimal_polynomial(simplified, unknown)
        )
    except Exception:
        return None
    return None if minimal is None else minimal == unknown
