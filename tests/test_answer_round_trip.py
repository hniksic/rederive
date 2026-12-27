"""The text of an answer reads back as the answer's tree.

The engine builds an answer's tree from the value it computed and writes the text from
the tree (`from_sympy`). Nothing reads the text back on the way, so this is the check
that the writer and the parser agree on what the engine builds: a worksheet that is
saved, or an answer that is edited, must read back as the tree it was, spans and
all.

These values exercise forms the corpus sample in `test_simplify_corpus.py` may
miss. Check them under the settings that change how the engine writes them.
"""

from __future__ import annotations

import pytest
import sympy as sp
from reading_back import SETTINGS, has_decimal, reads_back

from rederive.engine.computing import from_sympy
from rederive.engine.to_sympy import PlusMinus, StringLiteral, Transposed, Vector
from rederive.syntax import ParseState


x, y, k = sp.symbols("x y k", real=True)

#: Values of heads and forms the corpus sample may not reach.
VALUES = [
    sp.Rational(-3, 4) * x,
    PlusMinus(x) + 1,
    sp.zoo * x,
    -sp.oo,
    sp.nan,
    sp.Piecewise((x, x > 0), (-x, True)),
    sp.And(x > -2, x < 2),
    sp.Or(sp.And(sp.Eq(x, 1), sp.Eq(y, 2)), sp.Eq(x, 3)),
    sp.Not(sp.Eq(x, y)),
    sp.Implies(x > 0, y > 0),
    sp.Interval(0, 1),
    sp.EmptySet,
    Vector(x, Vector(1, 2), StringLiteral("text")),
    sp.Symbol("x SUB 1", real=True) * sp.Symbol("α", real=True),
    sp.Sum(x**k, (k, 0, sp.Symbol("n"))),
    sp.Integral(sp.exp(-(x**2)), (x, 0, sp.oo)),
    sp.Derivative(sp.Function("f")(x), x, 2),
    sp.Limit(sp.sin(x) / x, x, 0, "+"),
    sp.factorial(sp.factorial(x)),
    sp.exp(sp.exp(x)) + x ** (x**2) + x ** sp.sqrt(2),
    sp.Float("1.5e-7") * x,
    sp.Rational(1, 10**7),
    sp.Mul(2, 3, 3, evaluate=False),
    sp.RootSum(sp.Poly(x**5 + x + 1), sp.Lambda(x, x**2)),
    sp.CRootOf(x**5 + x + 1, 0),
    2 * Transposed(x) ** 2 * sp.sin(Transposed(y)) + Transposed(y),
]


@pytest.mark.parametrize("value", VALUES, ids=str)
@pytest.mark.parametrize("setting", ["exact", "decimal", "hexadecimal"])
def test_a_value_reads_back_as_its_tree(value, setting, unreadable_answers):
    context = SETTINGS[setting]
    answer = from_sympy(value, context)
    if context.input_base != 10 and has_decimal(answer.node):
        return
    reads_back(answer.node, answer.text, ParseState(input_base=context.input_base))

