"""Fresh worksheet reads of finished statements and their enclosing roles."""

from itertools import permutations

import pytest
import sympy as sp

from rederive.engine import pipeline
from simplifying import simp


def test_a_long_dependency_chain_binds_each_variable_once(monkeypatch):
    # The source of a binding needn't precede its users. Count predicate
    # construction so that rescanning the conjunction cannot satisfy this.
    names = "xyzabcdef"
    links = [f"{v} = {u}" for u, v in zip(names, names[1:])]
    source = " AND ".join([*reversed(links), "x = 2"])
    expected = " AND ".join(f"{v} = 2" for v in reversed(names))
    visits = []
    relation = pipeline._relation

    def counted(value, *args, **kwargs):
        visits.append(value)
        return relation(value, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_relation", counted)
    assert simp(source) == expected
    assert len(set(visits)) == len(visits) == 2 * len(names) - 1
    visits.clear()
    assert simp(expected) == expected
    assert len(visits) == len(names)


@pytest.mark.parametrize(("source", "expected"), [
    ("x=y AND y=z AND z=x", "x = y AND y = z AND z = x"),
    ("x=y AND y=z AND z=x AND x=2 AND z=3", "false"),
    ("x=2 AND y=x+1 AND z=y^2 AND z>8", "x = 2 AND y = 3 AND z = 9"),
    ("x=2 AND y=x+1 AND z=y^2 AND z<8", "false"),
    ("x=1 AND (x=2 OR y=2) AND z=y", "x = 1 AND y = 2 AND z = 2"),
    ("z=y AND (x<=0 OR y=2) AND x>0", "z = 2 AND y = 2 AND x > 0"),
    ("x=1 OR x/=1 AND y=3 OR y/=3 AND z=4", "x = 1 OR y = 3 OR z = 4"),
    ("x=2 AND y=3 AND z=x*y", "x = 2 AND y = 3 AND z = 6"),
    ("(x>0 AND p) OR (x>0 AND q)", "x > 0 AND (p OR q)"),
    ("(x=0 AND y=1) OR (x=0 AND y=2)", "x = 0 AND (y = 1 OR y = 2)"),
    ("(x<0 AND x>z) OR (z<x AND x<1)", "x > z AND (x < 0 OR x < 1)"),
    ("x>y AND y>x", "y < x < y"),
    ("x+2 < 2*x+2", "x > 0"),
    ("x+y+2 < 2*x+2*y+2", "x + y > 0"),
    ("x^2>1 AND x^2<4", "-2 < x < -1 OR 1 < x < 2"),
    ("x>2*y AND x<3", "x > 2*y AND x < 3"),
    ("x>y+1 AND x<3", "x > y + 1 AND x < 3"),
    ("x+2=5", "x + 2 = 5"),
    ("[x+2=5, 2=2]", "[x = 3, true]"),
    ("3=3 AND x+2=5", "x = 3"),
    ("(y=2 OR x=1) AND 2*z=z+z", "y = 2 OR x = 1"),
    ("[x,y]=[2,x]", "x = 2 AND y = 2"),
    ("SOLVE(x^2=4,x) AND x>0", "x = 2"),
    ("SOLVE(x^2=4,x) OR x=7", "x = -2 OR x = 2 OR x = 7"),
    ("x=7 OR SOLVE(x^2=4,x)", "x = 7 OR x = -2 OR x = 2"),
    ("SOLVE([x=1,y=2],[y,x])", "[y = 2 AND x = 1]"),
])
def test_statement_constructor(source, expected):
    assert simp(source) == expected
    assert simp(expected) == expected


def test_pairing_chains_is_independent_of_neighboring_links():
    # An upper bound and a lower bound can both move when a chain
    # replaces its links. The pairs are determined by their endpoints.
    for links in permutations(("x > 0", "3 > x", "x > a", "x < b")):
        result = simp(" AND ".join(links))
        assert set(result.split(" AND ")) == {"0 < x < 3", "a < x < b"}
        assert simp(result) == result


def test_a_decided_predicate_does_not_consume_a_truth_table_column(monkeypatch):
    monkeypatch.setattr(pipeline, "_BOOLEAN_VARIABLES", 2)
    assert simp("(x+x=2*x) XOR p XOR q") == simp("p IFF q")


def test_truth_table_depends_only_on_essential_variables():
    p, q, extra = sp.symbols("p q r")
    for truth in range(16):
        rows = [i for i in range(4) if truth & (1 << i)]
        product = sp.POSform([p, q], rows)
        total = sp.SOPform([p, q], rows)
        # This presentation includes a redundant proposition.
        result = pipeline._algebra(product & (extra | ~extra))
        assert extra not in result.free_symbols
        assert result == pipeline._algebra(total) == pipeline._algebra(result)
        for i in range(4):
            value = result.xreplace({p: sp.sympify(bool(i & 2)), q: sp.sympify(bool(i & 1))})
            assert bool(value) == (i in rows)
