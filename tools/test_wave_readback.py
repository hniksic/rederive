"""Check fresh readback of 714 wave cases, 636 mixed cases and 128 pairs of spellings.

Run from the repository root. To check a different revision, set
PYTHONPATH to that checkout's src directory before running the same command.

    PYTHONHASHSEED=0 uv run python -m pytest -n0 tools/test_wave_readback.py

These check stability. tests/test_wave_laws.py also checks the mathematics
and relationships between different inputs.
"""

import pytest

from tests.simplifying import simp


def cases():
    for wave in (
        "1-COS(x)", "1-COS(2*x)", "1-COS(4*x)", "1+COS(x)", "1+COS(2*x)",
        "1-SIN(x)", "1+SIN(x)", "SIN(x)+COS(x)", "SIN(x)^2+2*SIN(x)+1",
        "SIN(x)^2-COS(x)^2", "1-COS(x)^2", "SIN(x)^4-COS(x)^4",
        "SIN(2*x)/SIN(x)", "COS(x)/(1+SIN(x))", "SIN(x)/(1+COS(x))",
        "SIN(x)*COS(x)", "COS(x)^2+SIN(x)^2",
    ):
        for scale in (
            "-1", "1/2", "2", "-2", "2/3", "SQRT(2)", "a", "a/2",
            "1/a", "LN(3)", "x+1", "COS(y)",
        ):
            yield f"({scale})*({wave})"

    for s in ("SIN(x)", "SIN(2*x)", "COS(x)"):
        for a in ("1", "2", "x", "1/x", "1/a", "a", "LN(2)", "1/2", "2/3", "x^2"):
            for polynomial in (
                f"{s}^3 + 2*{s}^2 + 4*{s}", f"{s}^3 + {s}^2 + {s}", f"{s}^2+2*{s}+1",
                f"1-{s}^2", f"{s}^3-{s}", f"1-{s}", f"1+{s}",
            ):
                yield f"({a})*({polynomial}) + x"

    for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
        for call in ("SIN", "COS"):
            for angle in ("x", "2*x", "x/2", "x*y", "x+1"):
                wave = f"{call}({angle})"
                yield f"{wave}^{n}+{wave}^2"
                yield f"1-{call}({n}*({angle}))"
                yield f"({wave}^{n}-1)/({wave}-1)"


def mixed():
    """Exercise coefficients and enclosing operations across a basis change."""
    for wave in (
        "(COS(x)+#i*SIN(x))^2", "(COS(x)+#i*SIN(x))^3",
        "(#e^(#i*x)+#e^(-#i*x))/2", "(SIN(x)+COS(x))^2",
        "2*SIN(x)*COS(x)", "1-COS(2*x)", "SIN(x)^2+COS(x)^2",
        "SIN(x)/(1+COS(x))", "SIN(3*x)/SIN(x)", "COS(x)/(1+SIN(x))",
        "TAN(2*x)", "SIN(x)*COS(2*x)",
    ):
        for other in (
            "SIN(x)", "COS(x)", "TAN(x)", "SIN(2*x)", "COS(2*x)", "#e^(#i*x)",
            "#e^(2*#i*x)", "LN(6)", "LN(2)", "SINH(x)", "SIGN(x)",
        ):
            for op in ("*", "-", "/"):
                yield f"({wave}){op}({other})"
        for func in ("LN", "SIN", "SQRT", "SIGN", "ABS"):
            yield f"{func}(({wave})^2)"

    arguments = ("(a+1)*(x+1)", "a*x+a+x+1", "LN(6)", "LN(2)+LN(3)", "x+1", "x")
    for left in arguments:
        for right in arguments:
            for pattern in (
                "SIN({})*COS({})", "SIGN({})*SINH({})", "ABS({})*SIGN({})",
                "LN(({})^2)-LN(({})^2)", "#e^({})/#e^({})",
            ):
                yield pattern.format(left, right)


@pytest.mark.parametrize("text", [*cases(), *mixed()])
def test_simplifying_a_wave_twice(text):
    once = simp(text)
    assert simp(once) == once


def spellings():
    factors = (
        "COS(x)", "SIN(x)", "TAN(x)", "TAN(2*x)", "COS(y)", "COS(x)+1",
        "1/SIN(x)", "1/COS(x)",
    )
    for factor in factors:
        for a, b in (
            ("1", "-COS(2*x)"), ("SIN(x)^2", "COS(x)^2"),
            ("SIN(x)/(1+COS(x))", "COS(x)"), ("SIN(x)", "COS(x)"),
            ("1", "SIN(x)"), ("1", "COS(2*y)"), ("COS(x)", "COS(3*x)"),
            ("TAN(x)", "-TAN(2*x)"),
        ):
            yield f"({factor})*({a}+({b}))", f"({factor})*({a})+({factor})*({b})"
        for a, b in (
            ("SIN(x)", "1+COS(x)"), ("COS(x)", "1+SIN(x)"), ("SIN(x)", "COS(x)"),
            ("SIN(2*x)", "COS(x)"), ("SIN(3*x)", "SIN(x)"),
        ):
            yield f"({a}+({factor})*({b}))/({b})", f"({a})/({b})+({factor})"
    for u, v in (("SIN(x)", "COS(x)"), ("COS(x)", "SIN(x)")):
        for m in range(1, 5):
            for n in range(1, 4):
                yield f"{u}^{m}/({v}^{m}*(2*{v}^{n}+1))", f"{u}^{m}/(2*{v}^{m+n}+{v}^{m})"


@pytest.mark.parametrize(("factored", "expanded"), list(spellings()))
def test_readback_after_collecting_or_clearing_denominators(factored, expanded):
    # Equal ranks can preserve distinct inputs. Each answer must stand
    # on its own once its original grouping is no longer available.
    for answer in dict.fromkeys((simp(factored), simp(expanded))):
        assert simp(answer) == answer
