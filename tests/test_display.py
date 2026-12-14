"""The display conformance corpus.

Every block below is the original's output and is therefore the specification: never
edit a block to make an implementation pass. All sections were checked against the
original.

Two blocks carry a marked correction, where the transcription we received disagrees with
the program itself and with the rest of the corpus.

Tests may import from inside `rederive.display`; the rule against that applies to the
application, not its tests.
"""

from __future__ import annotations

from textwrap import dedent

import pytest
from sexpr import to_sexpr

from rederive.display import DisplayOptions, boxes, glyphs, render
from rederive.syntax import ParseState, names, parse_expression

DEFAULTS = DisplayOptions()


def layout_of(text: str, options: DisplayOptions = DEFAULTS):
    return render(parse_expression(text, ParseState()).node, options)


def rendered(text: str, options: DisplayOptions = DEFAULTS) -> list[str]:
    return [line.rstrip() for line in layout_of(text, options).lines]


def block(text: str) -> list[str]:
    return [line.rstrip() for line in dedent(text).strip("\n").split("\n")]


def check(text: str, expected: str, options: DisplayOptions = DEFAULTS) -> None:
    """Compare a render against its block, rstripped.

    A line diff of multi-row renders is unreadable, so failures print the two blocks one
    above the other.
    """
    actual = rendered(text, options)
    wanted = block(expected)
    if actual != wanted:
        report = "\n".join(
            [f"{text}", "expected:", *wanted, "actual:", *actual, ""]
        )
        pytest.fail(report, pytrace=False)


# -- fractions --------------------------------------------------------------

FRACTIONS = [
    (
        "(x+1)/(x^2+2x+3)",
        """
             x + 1
        ──────────────
          2
         x  + 2·x + 3
        """,
    ),
    (
        "a/b/c/d",
        """
           a
          ───
           b
         ─────
           c
        ───────
           d
        """,
    ),
    (
        "1+1/(1+1/(1+1/x))",
        """
                   1
        1 + ───────────────
                     1
             1 + ─────────
                       1
                  1 + ───
                       x
        """,
    ),
    (
        # Corrected against the program: the reference block puts `x` one column left
        # of center, while every other one-wide numerator (over bars of 3, 5 and 9) is
        # centered exactly.
        "x/(a+b)",
        """
           x
        ───────
         a + b
        """,
    ),
    (
        "SIN(x)/COS(x)",
        """
         SIN(x)
        ────────
         COS(x)
        """,
    ),
    (
        "a/(b/c)",
        """
          a
        ─────
          b
         ───
          c
        """,
    ),
    (
        "x!/(n+1)!",
        """
            x!
        ──────────
         (n + 1)!
        """,
    ),
    (
        "-(a/b)",
        """
           a
        - ───
           b
        """,
    ),
    (
        "a+b/c+d",
        """
             b
        a + ─── + d
             c
        """,
    ),
]

# -- superscripts and subscripts --------------------------------------------

SCRIPTS = [
    (
        "SQRT(x^2+1)",
        """
           2
        √(x  + 1)
        """,
    ),
    (
        "2^(x+1)",
        """
         x + 1
        2
        """,
    ),
    (
        "x^(1/2)",
        """
         1/2
        x
        """,
    ),
    (
        "x^(y^z)",
        """
          z
         y
        x
        """,
    ),
    (
        "(a/b)^(c/d)",
        """
        ⎛ a ⎞c/d
        ⎜───⎟
        ⎝ b ⎠
        """,
    ),
    (
        "x^((a+b)/(c+d))",
        """
         (a + b)/(c + d)
        x
        """,
    ),
    (
        "x^(y^(z^w))",
        """
          z^w
         y
        x
        """,
    ),
    (
        "x^(y^(z^(w^(v^(u^(t^s))))))",
        """
          z^w^v^u^t^s
         y
        x
        """,
    ),
    (
        "x^-1",
        """
         -1
        x
        """,
    ),
    (
        "2^(-x/y)",
        """
         - x/y
        2
        """,
    ),
    (
        "(x^2+1)^3",
        """
          2     3
        (x  + 1)
        """,
    ),
    (
        "(a/b+1)^2",
        """
        ⎛ a     ⎞2
        ⎜─── + 1⎟
        ⎝ b     ⎠
        """,
    ),
    (
        "x^(y+1/z)",
        """
         y + 1/z
        x
        """,
    ),
    (
        "x^(SIN(a/b))",
        """
         SIN(a/b)
        x
        """,
    ),
    (
        "(x^(1/2))/(y+1)",
        """
           1/2
          x
        ───────
         y + 1
        """,
    ),
    (
        "x SUB (n+1)",
        """
        x
         n + 1
        """,
    ),
    (
        "v SUB 1 SUB 2",
        """
        v
         1,2
        """,
    ),
    (
        "SQRT^3 25",
        """
           3
        √25
        """,
    ),
]

# -- fences -----------------------------------------------------------------

FENCES = [
    (
        "SIN(x^2+1)",
        """
             2
        SIN(x  + 1)
        """,
    ),
    (
        "SIN(a SUB (b+c))",
        """
        SIN(a     )
             b + c
        """,
    ),
    (
        "SIN((x+1)/(x-1))",
        """
           ⎛ x + 1 ⎞
        SIN⎜───────⎟
           ⎝ x - 1 ⎠
        """,
    ),
    (
        "SQRT((x+1)/(x-1))",
        """
         ⎛ x + 1 ⎞
        √⎜───────⎟
         ⎝ x - 1 ⎠
        """,
    ),
    (
        "ABS((x+1)/(x-1))",
        """
        │ x + 1 │
        │───────│
        │ x - 1 │
        """,
    ),
    (
        "(x^2+1)(y+1)",
        """
          2
        (x  + 1)·(y + 1)
        """,
    ),
]

# -- vectors and matrices ---------------------------------------------------

VECTORS = [
    (
        "[[1,2],[3,4]]",
        """
        ⎡ 1  2 ⎤
        ⎢      ⎥
        ⎣ 3  4 ⎦
        """,
    ),
    (
        "[[1,2,3],[4,5,6],[7,8,9]]",
        """
        ⎡ 1  2  3 ⎤
        ⎢         ⎥
        ⎢ 4  5  6 ⎥
        ⎢         ⎥
        ⎣ 7  8  9 ⎦
        """,
    ),
    (
        "[[a/b,2],[3,SQRT(x)]]",
        """
        ⎡  a      ⎤
        ⎢ ───   2 ⎥
        ⎢  b      ⎥
        ⎢         ⎥
        ⎣  3   √x ⎦
        """,
    ),
    (
        "[(a+b)/c, d]",
        """
        ⎡ a + b    ⎤
        ⎢───────, d⎥
        ⎣   c      ⎦
        """,
    ),
    (
        "[1,2].[3,4]",
        """
        [1, 2] ∙ [3, 4]
        """,
    ),
]

# -- calculus forms ---------------------------------------------------------

CALCULUS = [
    (
        "INT(x^2/(x+1),x)",
        """
        ╭     2
        │    x
        │ ─────── dx
        ╯  x + 1
        """,
    ),
    (
        "INT(x^2,x,0,1)",
        """
         1
        ╭   2
        ╯  x  dx
         0
        """,
    ),
    (
        "SUM(k^2,k,1,n)",
        """
         n   2
         Σ  k
        k=1
        """,
    ),
    (
        # Corrected against the program: the reference block drops the denominator's
        # `x`, which shares a row with the limit point because `lim` is on the bar row.
        "LIM((SIN x)/x,x,0)",
        """
             SIN(x)
        lim ────────
        x→0     x
        """,
    ),
    (
        "DIF(x^3,x,2)",
        """
        ⎛d ⎞2  3
        ⎜──⎟  x
        ⎝dx⎠
        """,
    ),
    # `d/dx` binds less far right than other forms that end in a body: it fences a
    # product and a sign, which `Σ`, `lim` and `∫` leave bare. No form fences a quotient,
    # since the bar delimits it.
    (
        "DIF(x*y,x)",
        """
        d
        ── (x·y)
        dx
        """,
    ),
    (
        "DIF(-x,x)",
        """
        d
        ── (-x)
        dx
        """,
    ),
    (
        "DIF(x/y,x)",
        """
        d   x
        ── ───
        dx  y
        """,
    ),
    (
        "DIF(SIN(x),x)",
        """
        d
        ── SIN(x)
        dx
        """,
    ),
    (
        "DIF(x*y,x,3)",
        """
        ⎛d ⎞3
        ⎜──⎟  (x·y)
        ⎝dx⎠
        """,
    ),
    (
        "SUM(x*y,x,1,n)",
        """
         n
         Σ  x·y
        x=1
        """,
    ),
    (
        "SUM(-x,x,1,n)",
        """
         n
         Σ  -x
        x=1
        """,
    ),
    (
        "LIM(x*y,x,0)",
        """
        lim x·y
        x→0
        """,
    ),
    (
        "INT(-x,x)",
        """
        ╭
        ╯ -x dx
        """,
    ),
    # Antidifference and antiquotient, built by `Calculus Sum` and `Calculus Product`
    # when both limits are blank: only the index, under the sign.
    (
        "SUM(k^2,k)",
        """
           2
        Σ k
        k
        """,
    ),
    (
        "PRODUCT(k^2,k)",
        """
           2
        Π k
        k
        """,
    ),
    # `Calculus Limit` directions: a sign after the point, or nothing for the two-sided
    # limit (written as a zero).
    (
        "LIM((SIN x)/x,x,0,0)",
        """
             SIN(x)
        lim ────────
        x→0     x
        """,
    ),
    (
        "LIM(ABS(x)/x,x,0,-1)",
        """
              │x│
         lim ─────
        x→0-   x
        """,
    ),
    (
        "LIM(ABS(x)/x,x,0,1)",
        """
              │x│
         lim ─────
        x→0+   x
        """,
    ),
    # A limit point and the bounds of a sum, product or integral are drawn like
    # scripts, so a fraction in them is written on one row, as the original does.
    (
        "LIM(p,v,u+c/2)",
        """
           lim    p
        v→u + c/2
        """,
    ),
    (
        "SUM(k,k,1/2,n/2)",
        """
         n/2
          Σ   k
        k=1/2
        """,
    ),
    (
        "PRODUCT(k,k,1,n/2)",
        """
        n/2
         Π  k
        k=1
        """,
    ),
    (
        "INT(x,x,0,a/2)",
        """
         a/2
        ╭
        ╯    x dx
         0
        """,
    ),
]

CORPUS = FRACTIONS + SCRIPTS + FENCES + VECTORS + CALCULUS


@pytest.mark.parametrize(
    ("text", "expected"), CORPUS, ids=[text for text, _ in CORPUS]
)
def test_corpus(text: str, expected: str) -> None:
    check(text, expected)


# -- single-row forms -------------------------------------------------------

SINGLE_ROW = [
    ("-x-(-y)", "-x - -y"),
    ("3-(-2)", "3 - -2"),
    ("3+-2", "3 + -2"),
    ("a=b<c", "a = b < c"),
    ("x>=1 AND NOT y<2", "x ≥ 1 ∧ ¬ y < 2"),
    # `AND`, `OR` and `XOR` associate to the right, `IMP` and `IFF` to the left, so a
    # chain is drawn flat and only the other nesting keeps its parentheses.
    ("x=1 OR x=2 OR x=3", "x = 1 ∨ x = 2 ∨ x = 3"),
    ("(x=1 OR x=2) OR x=3", "(x = 1 ∨ x = 2) ∨ x = 3"),
    ("a AND b AND c", "a ∧ b ∧ c"),
    ("(a AND b) AND c", "(a ∧ b) ∧ c"),
    ("a XOR b XOR c", "a ⊻ b ⊻ c"),
    ("a IMP b IMP c", "a → b → c"),
    ("(a IMP b) IMP c", "a → b → c"),
    ("a IMP (b IMP c)", "a → (b → c)"),
    ("a IFF (b IFF c)", "a ↔ (b ↔ c)"),
    # A string is shown without its quotes, as Derive 6 shows `["a", " ", "bc"]` as
    # `[a,  , bc]`; the work area draws it in a color of its own.
    ('"hello"', "hello"),
    ('["a", " ", "bc"]', "[a,  , bc]"),
    # A quote in a string, written as Derive 6 writes it, is shown as a quote.
    ('"say \x7f0022hi\x7f0022"', 'say "hi"'),
    ("5%+x", "5% + x"),
    ("x:epsilon Real [0,inf)", "x :ε Real [0, ∞)"),
    # Interval bounds are written in linear author notation, so fractions and powers
    # stay on the row.
    ("x:epsilon Real (1/2, 5)", "x :ε Real (1/2, 5)"),
    ("y:epsilon Real (2^10, 1/3)", "y :ε Real (2^10, 1/3)"),
    ("p:epsilon Real [-2/3, 5)", "p :ε Real [- 2/3, 5)"),
    # A degree sign after an operand is the postfix `DEG`.
    ("90 deg", "90°"),
    ("(-135) DEG", "(-135)°"),
    # Derive 6's word operators: those with a sign in Derive's font as the sign, `SUB SUB`
    # as arrows, the others as words.
    ("p IFF q", "p ↔ q"),
    ("u SUBSET v", "u ⊆ v"),
    ("a-b DOTPRODUCT c+d", "a - b • c + d"),
    ("(a+b) CROSSPRODUCT c", "(a + b) × c"),
    ("m COL [1,2]", "m COL [1, 2]"),
    ("m ROW -1", "m ROW (-1)"),
    ("m SUB SUB 2", "m↓↓2"),
    ("FOO v := SUM(v)", "FOO v := SUM(v)"),
    ("F(x, y := 0) := x+y", "F(x, y := 0) := x + y"),
    ("(RETURN x)+1", "(RETURN(x)) + 1"),
    ("k :+ 1", "k :+ 1"),
    ("{a,b} UNION ({1,...,n}\\c)", "{a, b} ∪ {1, ..., n}\\c"),
    ("u INTERSECTION v", "u ∩ v"),
    ("a /= b", "a ≠ b"),
    ("NOT (p AND q)", "¬ (p ∧ q)"),
    # The quote touches its operand, which is fenced unless a primary.
    ("'(2+3)", "'(2 + 3)"),
    ("''(1+2)", "''(1 + 2)"),
    ("'F(x, 2) + 1", "'F(x, 2) + 1"),
]


@pytest.mark.parametrize(("text", "expected"), SINGLE_ROW)
def test_single_row_forms(text: str, expected: str) -> None:
    assert rendered(text) == [expected]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("NOT p AND q", "¬p∧q"),
        ("p OR q IMP r", "p∨q→r"),
        ("a /= b", "a≠b"),
        ("u UNION v SUBSET w", "u∪v⊆w"),
    ],
)
def test_compressed_format_drops_the_spaces_around_symbols(
    text: str, expected: str
) -> None:
    assert rendered(text, DisplayOptions(compressed=True)) == [expected]


def test_the_layout_says_where_strings_were_drawn() -> None:
    laid = layout_of('["x", y, "ab", ""]/2')
    assert [line.rstrip() for line in laid.lines] == [
        " [x, y, ab, ]",
        "──────────────",
        "       2",
    ]
    assert laid.strings == ((0, 2, 3), (0, 8, 10))


def test_constants_print_as_their_glyphs() -> None:
    check(
        "#e^(#i pi)+?",
        """
         î·π
        ê    + ?
        """,
    )


def test_an_arbitrary_integer_prints_as_its_bold_glyphs() -> None:
    """`@n1` is drawn as a bold n1, which the work area draws in bold; the glyphs read
    as bold n1 wherever the styling is lost. `@1` and `@` print as they are."""
    check(
        "pi/6+2 pi @n12+@1+@",
        """
         π
        ─── + 2·π·𝐧𝟏𝟐 + @1 + @
         6
        """,
    )
    assert glyphs.BOLD["𝐧"] == "n" and glyphs.BOLD["𝟏"] == "1"


def test_a_definition_prints_its_head_on_the_baseline() -> None:
    check(
        "f(x):=x^2/2",
        """
                  2
                 x
        f(x) := ────
                  2
        """,
    )


# -- output options ---------------------------------------------------------

OPTION_CASE = "a b + c/d + (x+1)^2 - SIN(x)"

OPTIONS = [
    (
        DisplayOptions(times="Dot"),
        """
               c           2
        a·b + ─── + (x + 1)  - SIN(x)
               d
        """,
    ),
    (
        DisplayOptions(times="Asterisk"),
        """
               c           2
        a*b + ─── + (x + 1)  - SIN(x)
               d
        """,
    ),
    (
        DisplayOptions(times="Implicit"),
        """
               c           2
        a b + ─── + (x + 1)  - SIN(x)
               d
        """,
    ),
    (
        # The bar's last cell is `╴`, half the width of `─`.
        DisplayOptions(compressed=True, times="Dot"),
        """
             c       2
        a·b+──╴+(x+1) -SIN(x)
             d
        """,
    ),
    (
        DisplayOptions(compressed=True, times="Implicit"),
        """
             c       2
        a b+──╴+(x+1) -SIN(x)
             d
        """,
    ),
]


@pytest.mark.parametrize(("options", "expected"), OPTIONS)
def test_output_options(options: DisplayOptions, expected: str) -> None:
    check(OPTION_CASE, expected, options)


@pytest.mark.parametrize(
    ("text", "base", "expected"),
    [("255", 16, "0FF"), ("255", 10, "255"), ("10", 2, "1010"), ("-14", 16, "-0E")],
)
def test_output_radix(text: str, base: int, expected: str) -> None:
    assert rendered(text, DisplayOptions(output_base=base)) == [expected]


@pytest.mark.parametrize(
    ("value", "base", "expected"),
    [
        ("1.5", 16, "1.8"),
        ("24.5", 16, "18.8"),
        ("-24.5", 2, "-11000.1"),
        # A decimal cut to its digits determines no more digits in another base.
        ("0.3333333333", 16, "0.55555555"),
        ("3.141592653", 16, "3.243F6A8"),
    ],
)
def test_a_numeral_with_a_radix_point_is_written_in_the_output_base(
    value: str, base: int, expected: str
) -> None:
    assert glyphs.numeral(value, base, 10) == expected


def test_a_numeral_with_a_radix_point_is_drawn_in_the_output_base() -> None:
    assert rendered("1.5", DisplayOptions(output_base=16)) == ["1.8"]


@pytest.mark.parametrize(
    ("value", "base", "expected"),
    [("1/3", 10, "1/3"), ("1/3", 3, "1/10"), ("10/3", 16, "0A/3")],
)
def test_output_radix_of_a_ratio(value: str, base: int, expected: str) -> None:
    # A ratio is used when no finite expansion exists, e.g. `1/3` is `1/10` in base
    # three. Both halves are integers, so both convert.
    assert glyphs.numeral(value, base, 6) == expected


# -- notation digits --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.123456789", "0.123456"),
        ("12345.67891", "12345.6"),
        ("1234567.891", "1234567.8"),
        ("0.000123456789", "0.000123456"),
        # Truncated, not rounded.
        ("0.9999999", "0.999999"),
        ("1.9999999", "1.99999"),
        # Trailing zeros left by truncation are shown, since they stand for the digits
        # that follow. An exact tenth is shown as `0.1`.
        ("0.10000000000000001", "0.100000"),
        ("1.0000001", "1.00000"),
        ("0.1", "0.1"),
        # Integers are exact and shown in full.
        ("123456789", "123456789"),
    ],
)
def test_notation_digits(text: str, expected: str) -> None:
    assert rendered(text, DisplayOptions(notation_digits=6)) == [expected]


@pytest.mark.parametrize(
    ("value", "surface", "computed", "expected"),
    [
        # The zeros the engine wrote are digits of the value behind the line.
        ("4.42298841", "4.422988410", True, "4.422988410"),
        ("1", "1.000000000", True, "1.000000000"),
        # Typed, or read from a file, a numeral is the number it spells.
        ("4.42298841", "4.422988410", False, "4.42298841"),
        # Spellings that are not the value followed by zeros after the point.
        ("10", "100", True, "10"),
        ("1", "1.", True, "1"),
        ("7", "007", True, "7"),
        ("15.5", "0F.8", True, "15.5"),
        ("2.5", None, True, "2.5"),
    ],
)
def test_drawn_value(value: str, surface: str | None, computed: bool, expected: str):
    assert glyphs.drawn_value(value, surface, computed) == expected


def test_a_ratio_is_shown_in_full() -> None:
    # A ratio of integers is exact, so nothing is truncated.
    assert glyphs.numeral("1/3", 10, 6) == "1/3"


@pytest.mark.parametrize(
    ("digits", "expected"),
    [(1, "3.1"), (3, "3.14"), (12, "3.14159265358")],
)
def test_notation_digits_is_the_setting(digits: int, expected: str) -> None:
    options = DisplayOptions(notation_digits=digits)
    assert rendered("3.14159265358979", options) == [expected]


# -- the selection tree -----------------------------------------------------

# A route is a tuple of indices into `Region.children`, empty for the whole expression.
# The rectangles follow from the renders above; these tests are about the addresses.


@pytest.mark.parametrize(
    ("text", "route", "rect"),
    [
        # The three terms of `a + b/c + d` are children of the root, and `a + b/c` is
        # not addressable.
        ("a+b/c+d", (), (0, 0, 3, 11)),
        ("a+b/c+d", (0,), (1, 0, 1, 1)),
        ("a+b/c+d", (1,), (0, 4, 3, 3)),
        ("a+b/c+d", (1, 0), (0, 5, 1, 1)),
        ("a+b/c+d", (1, 1), (2, 5, 1, 1)),
        ("a+b/c+d", (2,), (1, 10, 1, 1)),
        # A fraction has two operands, whether built up or linear.
        ("(x+1)/(x^2+2x+3)", (0,), (0, 5, 1, 5)),
        ("(x+1)/(x^2+2x+3)", (1,), (2, 1, 2, 12)),
        # The head isn't an operand, so the argument is `(0,)`.
        ("SIN(x+1)", (0,), (0, 4, 1, 5)),
        ("a^b^c", (1,), (0, 1, 2, 2)),
    ],
)
def test_routes(text: str, route: tuple[int, ...], rect: tuple[int, ...]) -> None:
    region = layout_of(text).at(route)
    assert region is not None
    assert region.rect == rect


def test_a_route_that_leads_nowhere_is_none() -> None:
    assert layout_of("a+b").at((5,)) is None
    assert layout_of("a+b").at((0, 0)) is None


def test_a_route_names_the_subexpression_it_covers() -> None:
    """`Region.node` gives operations the selected subexpression."""
    layout = layout_of("a+b/c+d")
    assert to_sexpr(layout.at(()).node) == "(+ a (/ b c) d)"
    assert to_sexpr(layout.at((1,)).node) == "(/ b c)"
    assert to_sexpr(layout.at((1, 1)).node) == "c"


def test_a_region_is_the_rectangle_a_subexpression_covers() -> None:
    # `b/c` in `a + b/c + d`, including the blanks beside `b` and `c`.
    layout = layout_of("a+b/c+d")
    region = layout.at((1,))
    assert region is not None
    covered = [
        line[region.left : region.left + region.width]
        for line in layout.lines[region.top : region.top + region.height]
    ]
    assert covered == [" b ", "───", " c "]


# -- which operands are selectable ------------------------------------------


def operands(text: str, route: tuple[int, ...] = ()) -> list[str]:
    """What the cursor visits from `route`, in order."""
    region = layout_of(text).at(route)
    assert region is not None
    return [to_sexpr(child.node) for child in region.children]


def covers(text: str, route: tuple[int, ...]) -> list[str]:
    """The cells a route's rectangle covers, rstripped."""
    layout = layout_of(text)
    region = layout.at(route)
    assert region is not None
    return [
        line[region.left : region.left + region.width].rstrip()
        for line in layout.lines[region.top : region.top + region.height]
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a+b+c", ["a", "b", "c"]),
        # The sign belongs to the run, so the third term is `c`, not `-c`.
        ("a+b-c", ["a", "b", "c"]),
        ("a b c", ["a", "b", "c"]),
        ("a*b*c", ["a", "b", "c"]),
        # `/` and the dot product are binary, so they form their own groups.
        ("a*b/c", ["(* a b)", "c"]),
        ("a*b/c*d", ["(/ (* a b) c)", "d"]),
        ("[1,2].[3,4]", ["(vec 1 2)", "(vec 3 4)"]),
        # Parentheses start a separate run, whatever operator they group.
        ("a-(b-c)", ["a", "(- b c)"]),
        ("a+(b+c)", ["a", "(+ b c)"]),
        ("a*(b*c)", ["a", "(* b c)"]),
        # A chain of `AND`, `OR` or `XOR` is a run too, as Derive 6 highlights it,
        # though its tree nests to the right. `IMP` is not associative, so its
        # grouping stays selectable.
        ("a OR b OR c", ["a", "b", "c"]),
        ("a AND b AND c AND d", ["a", "b", "c", "d"]),
        ("a XOR b XOR c", ["a", "b", "c"]),
        ("(a OR b) OR c", ["(or a b)", "c"]),
        ("a OR b AND c OR d", ["a", "(and b c)", "d"]),
        ("a IMP b IMP c", ["(imp a b)", "c"]),
    ],
)
def test_a_run_offers_its_terms(text: str, expected: list[str]) -> None:
    assert operands(text) == expected


def test_a_chain_of_any_length_is_drawn_as_one_run() -> None:
    """A chain nests as deep as it is long, as the solutions of `x^1000 = 12` do, and
    is drawn in a loop rather than one recursion per operator."""
    text = " OR ".join(f"x = {n}" for n in range(5000))
    layout = layout_of(text)
    assert layout.lines[0].startswith("x = 0 ∨ x = 1 ∨ x = 2 ∨ ")
    assert layout.lines[0].endswith(" ∨ x = 4999")
    assert len(layout.at(()).children) == 5000


def test_a_parenthesised_run_keeps_its_fences() -> None:
    """`a + (b + c)` has two terms in the original, so the parentheses are drawn.

    They are what distinguishes it from the three-term `a + b + c`, even though `+` is
    associative.
    """
    check("a+(b+c)", "a + (b + c)")
    check("a*(b*c)", "a·(b·c)")
    check("a+b+c", "a + b + c")


def test_a_flattened_term_covers_the_term_alone() -> None:
    assert covers("a+b-c", (2,)) == ["c"]
    assert covers("a b c", (1,)) == ["b"]


def test_a_head_is_not_an_operand() -> None:
    assert operands("SIN(x+1)") == ["(+ x 1)"]
    assert operands("SIN x") == ["x"]
    # `SQRT^3 25` offers the application and the exponent, not the name.
    assert operands("SQRT^3 25") == ["(funcpow SQRT 3 25)", "3"]
    assert covers("SQRT^3 25", (0,)) == ["√25"]
    assert operands("SQRT^3 25", (0,)) == ["25"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INT(x^2,x)", ["(^ x 2)", "x"]),
        # Operands follow argument order, though the bounds are drawn first.
        ("INT(x^2,x,0,1)", ["(^ x 2)", "x", "0", "1"]),
        ("SUM(k^2,k,1,n)", ["(^ k 2)", "k", "1", "n"]),
        ("PRODUCT(k,k,1,n)", ["k", "k", "1", "n"]),
        ("LIM((SIN x)/x,x,0)", ["(/ (apply SIN x) x)", "x", "0"]),
        # The direction is drawn as a sign, so it isn't an operand.
        ("LIM((SIN x)/x,x,0,1)", ["(/ (apply SIN x) x)", "x", "0"]),
        ("SUM(k^2,k)", ["(^ k 2)", "k"]),
        ("PRODUCT(k^2,k)", ["(^ k 2)", "k"]),
        ("DIF(x^3,x,2)", ["(^ x 3)", "x", "2"]),
        ("DIF(x,x)", ["x", "x"]),
        ("SQRT(x+1)", ["(+ x 1)"]),
        ("ABS(x+1)", ["(+ x 1)"]),
        ("|x+1|", ["(+ x 1)"]),
    ],
)
def test_a_special_form_names_its_own_operands(text: str, expected: list[str]) -> None:
    assert operands(text) == expected


def test_a_limit_whose_direction_is_no_direction_prints_as_a_call() -> None:
    """A limit whose fourth argument isn't a valid direction prints as a plain call.

    The drawn form can only show the direction as a sign or omit it, so anything else
    would be lost.
    """
    assert rendered("LIM(x,x,0,z)") == ["LIM(x, x, 0, z)"]
    assert rendered("LIM(x,x,0,0)") == ["lim x", "x→0"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x^2", ["x", "2"]),
        ("x SUB 1", ["x", "1"]),
        ("x!", ["x"]),
        ("NOT x", ["x"]),
        ("x AND y", ["x", "y"]),
        ("[a,b,c]", ["a", "b", "c"]),
        ("[[1,2],[3,4]]", ["(vec 1 2)", "(vec 3 4)"]),
        ("x:=1", ["x", "1"]),
        ("x+1=", ["(+ x 1)"]),
    ],
)
def test_everything_else_follows_the_tree(text: str, expected: list[str]) -> None:
    assert operands(text) == expected


def test_a_matrix_offers_rows_and_then_cells() -> None:
    assert operands("[[1,2],[3,4]]", (0,)) == ["1", "2"]
    assert covers("[[1,2],[3,4]]", (0,)) == ["1  2"]


# -- confirmed against the original -----------------------------------------

# Checked against the original: the cells highlighted by Right after authoring the
# expression.


def test_a_subscript_chain_nests_rather_than_flattening() -> None:
    """`v SUB 1 SUB 2` offers `v SUB 1` and `2`, not `v`, `1` and `2`."""
    assert operands("v SUB 1 SUB 2") == ["(sub v 1)", "2"]
    assert covers("v SUB 1 SUB 2", (0,)) == ["v", " 1"]
    assert operands("v SUB 1 SUB 2", (0,)) == ["v", "1"]


def test_a_definition_offers_its_head_and_its_body() -> None:
    """The head selects whole, `f(x)`, and steps into its parameters."""
    assert operands("f(x):=x^2/2") == ["(params x)", "(/ (^ x 2) 2)"]
    assert covers("f(x):=x^2/2", (0,)) == ["f(x)"]
    assert operands("f(x):=x^2/2", (0,)) == ["x"]


def test_a_quotient_of_a_product_offers_the_product_whole() -> None:
    assert operands("a*b/c") == ["(* a b)", "c"]
    assert operands("a*b/c", (0,)) == ["a", "b"]


def test_the_operand_of_a_unary_sign_is_selectable() -> None:
    assert operands("-x") == ["x"]
    assert covers("-x", (0,)) == ["x"]


def test_a_relation_chain_selects_as_nested_pairs() -> None:
    # `(a = b) < c`: two operands at the root, and the left one has its own pair, as in
    # the original.
    assert operands("a=b<c") == ["(rel a = b)", "c"]
    assert covers("a=b<c", (0,)) == ["a = b"]
    assert operands("a=b<c", (0,)) == ["a", "b"]


def test_a_domain_and_its_interval_select_together() -> None:
    assert covers("x:epsilon Real [0,inf)", (1,)) == ["Real [0, ∞)"]
    assert operands("x:epsilon Real [0,inf)") == ["x", '(ivl "[" 0 inf ")")']


# -- routes survive a re-render ---------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        DisplayOptions(),
        DisplayOptions(compressed=True),
        DisplayOptions(times="Implicit"),
        # Forces the fraction into linear form.
        DisplayOptions(height=1),
    ],
)
def test_a_route_names_the_same_node_however_it_is_drawn(
    options: DisplayOptions,
) -> None:
    text = "a+b/c+d"
    node = parse_expression(text, ParseState()).node
    reference = render(node)
    other = render(node, options)
    for route in [(), (0,), (1,), (1, 0), (1, 1), (2,)]:
        here, there = reference.at(route), other.at(route)
        assert here is not None and there is not None, route
        assert here.node is there.node, route


def test_a_degraded_fraction_keeps_its_operands() -> None:
    # The bar becomes a slash, and the operands keep their routes.
    assert rendered("a+b/c+d", DisplayOptions(height=1)) == ["a + b/c + d"]
    node = parse_expression("a+b/c+d", ParseState()).node
    layout = render(node, DisplayOptions(height=1))
    assert to_sexpr(layout.at((1,)).node) == "(/ b c)"
    assert layout.at((1, 0)).rect == (0, 4, 1, 1)


# -- the height budget ------------------------------------------------------


def continued_fraction(depth: int) -> str:
    """`1+1/(1+1/(...))` nested to `depth`, innermost operand `x`."""
    text = "x"
    for _ in range(depth):
        text = f"1+1/({text})"
    return text


@pytest.mark.parametrize(
    ("depth", "height"), [(9, 19), (10, 21), (11, 23)]
)
def test_a_continued_fraction_is_fully_built_up_when_it_may_be(
    depth: int, height: int
) -> None:
    assert len(rendered(continued_fraction(depth))) == height


@pytest.mark.parametrize("depth", [9, 10, 11])
def test_degrading_stops_as_soon_as_the_render_fits(depth: int) -> None:
    lines = rendered(continued_fraction(depth), DisplayOptions(height=19))
    assert len(lines) == 19
    # Outermost first: one linear division per level of overflow, and no more.
    assert lines[1].count("1/") == depth - 9


def test_the_budget_degrades_a_chain_of_divisions() -> None:
    check(
        "1/(2/(3/(4/(5/(6/(7/(8/(9/(a/b)))))))))",
        # The built-up fraction under the linear `/` needs no fences: the bar
        # delimits it.
        """
                   2
        1/───────────────────
                   3
           ─────────────────
                   4
            ───────────────
                   5
             ─────────────
                   6
              ───────────
                   7
               ─────────
                   8
                ───────
                   9
                 ─────
                   a
                  ───
                   b
        """,
        DisplayOptions(height=19),
    )


def test_a_matrix_that_busts_the_budget_falls_back_to_the_flat_form() -> None:
    check(
        "[[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11]]",
        """
        [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11]]
        """,
        DisplayOptions(height=19),
    )


def test_the_outermost_division_degrades_first() -> None:
    check(
        continued_fraction(10),
        # The multi-row operand is fenced because it is a sum, not a fraction.
        """
              ⎛                             1                         ⎞
        1 + 1/⎜1 + ───────────────────────────────────────────────────⎟
              ⎜                               1                       ⎟
              ⎜     1 + ───────────────────────────────────────────── ⎟
              ⎜                                 1                     ⎟
              ⎜          1 + ───────────────────────────────────────  ⎟
              ⎜                                   1                   ⎟
              ⎜               1 + ─────────────────────────────────   ⎟
              ⎜                                     1                 ⎟
              ⎜                    1 + ───────────────────────────    ⎟
              ⎜                                       1               ⎟
              ⎜                         1 + ─────────────────────     ⎟
              ⎜                                         1             ⎟
              ⎜                              1 + ───────────────      ⎟
              ⎜                                           1           ⎟
              ⎜                                   1 + ─────────       ⎟
              ⎜                                             1         ⎟
              ⎜                                        1 + ───        ⎟
              ⎝                                             x         ⎠
        """,
        DisplayOptions(height=19),
    )


def test_two_levels_degrade_when_one_is_not_enough() -> None:
    check(
        continued_fraction(11),
        """
              ⎛      ⎛                             1                         ⎞⎞
        1 + 1/⎜1 + 1/⎜1 + ───────────────────────────────────────────────────⎟⎟
              ⎜      ⎜                               1                       ⎟⎟
              ⎜      ⎜     1 + ───────────────────────────────────────────── ⎟⎟
              ⎜      ⎜                                 1                     ⎟⎟
              ⎜      ⎜          1 + ───────────────────────────────────────  ⎟⎟
              ⎜      ⎜                                   1                   ⎟⎟
              ⎜      ⎜               1 + ─────────────────────────────────   ⎟⎟
              ⎜      ⎜                                     1                 ⎟⎟
              ⎜      ⎜                    1 + ───────────────────────────    ⎟⎟
              ⎜      ⎜                                       1               ⎟⎟
              ⎜      ⎜                         1 + ─────────────────────     ⎟⎟
              ⎜      ⎜                                         1             ⎟⎟
              ⎜      ⎜                              1 + ───────────────      ⎟⎟
              ⎜      ⎜                                           1           ⎟⎟
              ⎜      ⎜                                   1 + ─────────       ⎟⎟
              ⎜      ⎜                                             1         ⎟⎟
              ⎜      ⎜                                        1 + ───        ⎟⎟
              ⎝      ⎝                                             x         ⎠⎠
        """,
        DisplayOptions(height=19),
    )


# -- fencing a special form -------------------------------------------------

# Every block in this section was checked against the original.
#
# A form that ends in its body is fenced when an operator to its right binds tightly
# enough to be read into the body.
# `Σ k + 1` reads as a sum of `k + 1`, so a following `+` needs fences and `=` doesn't.
# `d/dx` stops at a product, so `d/dx x + 1` needs none but `d/dx x · 2` does. This is
# not ordinary precedence: a sum is fenced to the left of `·` but not to its right.
# Commas, closing brackets and an integral's `dx` are terminators and fence nothing.

FORM_FENCES = [
    # An integral is closed by its `dx`, so it is never fenced.
    (
        "INT(x^2,x)+1",
        """
        ╭  2
        ╯ x  dx + 1
        """,
    ),
    (
        "2 INT(x^2,x)",
        """
          ╭  2
        2·╯ x  dx
        """,
    ),
    (
        "INT(x^2/(x+1),x)+1",
        """
        ╭     2
        │    x
        │ ─────── dx + 1
        ╯  x + 1
        """,
    ),
    (
        "INT(SUM(k,k,1,n),x)",
        """
        ╭  n
        │  Σ  k dx
        ╯ k=1
        """,
    ),
    # A sum, a product and a limit end in their body.
    (
        "SUM(k,k,1,n)+1",
        """
        ⎛ n   ⎞
        ⎜ Σ  k⎟ + 1
        ⎝k=1  ⎠
        """,
    ),
    (
        "PRODUCT(k,k,1,n)+1",
        """
        ⎛ n   ⎞
        ⎜ Π  k⎟ + 1
        ⎝k=1  ⎠
        """,
    ),
    (
        "SUM(k,k,1,n)*2",
        """
        ⎛ n   ⎞
        ⎜ Σ  k⎟·2
        ⎝k=1  ⎠
        """,
    ),
    (
        "SUM(k,k,1,n)^2",
        """
        ⎛ n   ⎞2
        ⎜ Σ  k⎟
        ⎝k=1  ⎠
        """,
    ),
    (
        # A relation binds more loosely than the body, so no fences are needed.
        "SUM(k,k,1,n)=1",
        """
         n
         Σ  k = 1
        k=1
        """,
    ),
    (
        # Nothing is drawn to its right.
        "2 SUM(k,k,1,n)",
        """
           n
        2· Σ  k
          k=1
        """,
    ),
    (
        # Nor here: the `+ 1` follows the product, not the sum.
        "2 SUM(k,k,1,n)+1",
        """
           n
        2· Σ  k + 1
          k=1
        """,
    ),
    (
        "1-SUM(k,k,1,n)",
        """
             n
        1 -  Σ  k
            k=1
        """,
    ),
    (
        "-SUM(k,k,1,n)",
        """
           n
        -  Σ  k
          k=1
        """,
    ),
    (
        # The bar delimits the numerator, as it does any operand.
        "SUM(k,k,1,n)/2",
        """
          n
          Σ  k
         k=1
        ───────
           2
        """,
    ),
    (
        # A comma terminates the body.
        "[SUM(k,k,1,n),2]",
        """
        ⎡ n      ⎤
        ⎢ Σ  k, 2⎥
        ⎣k=1     ⎦
        """,
    ),
    (
        # So does the call's closing parenthesis.
        "SIN(SUM(k,k,1,n))",
        """
           ⎛ n   ⎞
        SIN⎜ Σ  k⎟
           ⎝k=1  ⎠
        """,
    ),
    (
        # The radical binds as tightly as a power, so it fences the form.
        "SQRT(SUM(k,k,1,n))",
        """
         ⎛ n   ⎞
        √⎜ Σ  k⎟
         ⎝k=1  ⎠
        """,
    ),
    (
        "SUM(SUM(k,k,1,n),j,1,m)",
        """
         m   n
         Σ   Σ  k
        j=1 k=1
        """,
    ),
    (
        "LIM(x,x,0)+1",
        """
        (lim x) + 1
         x→0
        """,
    ),
    (
        "LIM(x,x,0)*2",
        """
        (lim x)·2
         x→0
        """,
    ),
    (
        "2 LIM(x,x,0)",
        """
        2·lim x
          x→0
        """,
    ),
    # `d/dx` extends only over a product. Its fences carry the order, so the
    # two-argument form has none.
    (
        "DIF(x,x)",
        """
        d
        ── x
        dx
        """,
    ),
    (
        "DIF(x,x)+1",
        """
        d
        ── x + 1
        dx
        """,
    ),
    (
        "DIF(x,x)*2",
        """
        ⎛d   ⎞
        ⎜── x⎟·2
        ⎝dx  ⎠
        """,
    ),
    (
        "2 DIF(x,x)",
        """
          d
        2·── x
          dx
        """,
    ),
    (
        "DIF(x,x)/2",
        """
         d
         ── x
         dx
        ──────
           2
        """,
    ),
    (
        "DIF(x^3,x,2)+1",
        """
        ⎛d ⎞2  3
        ⎜──⎟  x  + 1
        ⎝dx⎠
        """,
    ),
]


@pytest.mark.parametrize(
    ("text", "expected"), FORM_FENCES, ids=[text for text, _ in FORM_FENCES]
)
def test_a_form_is_fenced_by_what_would_be_read_into_its_body(
    text: str, expected: str
) -> None:
    check(text, expected)


# -- the unary sign ---------------------------------------------------------

# Also from the original: the sign abuts a leaf and is spaced from anything else,
# regardless of the operand's height.

SIGNED = [
    ("-x-(-y)", "-x - -y"),
    ("3-(-2)", "3 - -2"),
    ("3+-2", "3 + -2"),
    ("-#e", "-ê"),
    ("-?", "-?"),
    ('-"s"', "-s"),
    ("-SIN(x)", "- SIN(x)"),
    ("-SQRT(x)", "- √x"),
    ("-[1,2]", "- [1, 2]"),
    ("-ABS(x)", "- │x│"),
    ("-x!", "- x!"),
    ("-x y", "- x·y"),
]


@pytest.mark.parametrize(("text", "expected"), SIGNED)
def test_a_sign_abuts_a_leaf_and_stands_off_anything_else(
    text: str, expected: str
) -> None:
    assert rendered(text) == [expected]


def test_a_sign_stands_off_a_raised_or_lowered_operand() -> None:
    check(
        "-x^2",
        """
           2
        - x
        """,
    )
    check(
        "-x SUB 1",
        """
        - x
           1
        """,
    )


def test_a_sign_over_a_quotient_stands_beside_the_bar() -> None:
    """The sign's position follows the tree.

    `-x/y` is `-(x/y)`, whose operand is a quotient, not a leaf, so the sign goes beside
    the bar. `(-x)/y` puts `-x` over the bar. The original draws both this way.
    """
    check(
        "-x/y",
        """
           x
        - ───
           y
        """,
    )
    check(
        "(-x)/y",
        """
         -x
        ────
          y
        """,
    )


# -- the pieces the corpus only exercises indirectly ------------------------


@pytest.mark.parametrize(
    ("field", "width", "offset"),
    [(1, 1, 0), (3, 1, 1), (4, 2, 1), (4, 1, 2), (5, 2, 2)],
)
def test_centering_ties_go_right(field: int, width: int, offset: int) -> None:
    assert boxes.centered(field, width) == offset


def test_a_tie_puts_a_numerator_right_of_centre() -> None:
    # A one-wide numerator over a two-wide denominator: the bar is four wide, leaving
    # three columns of slack, and the tie puts the numerator two columns in.
    check(
        "x/(-a)",
        """
          x
        ────
         -a
        """,
    )


def test_a_two_row_operand_takes_single_character_fences() -> None:
    inner = boxes.Box(3, 1, 0, None, "abc")
    fence = boxes.fenced(inner, glyphs.PARENS)
    assert boxes.paint(_owned(fence)).lines == ("     ", "(abc)")


def test_a_three_row_operand_takes_built_up_fences() -> None:
    inner = boxes.Box(3, 1, 1, None, "abc")
    fence = boxes.fenced(inner, glyphs.PARENS)
    assert boxes.paint(_owned(fence)).lines == ("⎛   ⎞", "⎜abc⎟", "⎝   ⎠")


def test_a_built_up_brace_has_its_point_on_the_baseline() -> None:
    check(
        "{a/b, c}",
        """
        ⎧ a    ⎫
        ⎨───, c⎬
        ⎩ b    ⎭
        """,
    )


def test_a_brace_with_its_baseline_on_top_has_its_point_just_below() -> None:
    inner = boxes.Box(3, 0, 3, None, "abc")
    fence = boxes.fenced(inner, glyphs.BRACES)
    lines = ("⎧abc⎫", "⎨   ⎬", "⎪   ⎪", "⎩   ⎭")
    assert boxes.paint(_owned(fence)).lines == lines


def test_a_two_row_brace_has_no_point() -> None:
    inner = boxes.Box(3, 1, 0, None, "abc")
    fence = boxes.fenced(inner, glyphs.BRACES, threshold=1)
    assert boxes.paint(_owned(fence)).lines == ("⎧   ⎫", "⎩abc⎭")


def _owned(box: boxes.Box) -> boxes.Box:
    """Wrap `box` in a box with a node, which the painter needs to record regions."""
    node = parse_expression("x", ParseState()).node
    inside = (boxes.Placed(box, 0, 0),)
    return boxes.Box(box.width, box.above, box.below, node, "", inside)


def test_a_fraction_is_built_up_at_level_zero_and_linear_above_it() -> None:
    assert rendered("a/b") == [" a", "───", " b"]
    assert rendered("x^(a/b)") == [" a/b", "x"]


def test_a_power_stops_raising_at_the_second_script_level() -> None:
    # Level 0 and level 1 raise; level 2 and deeper print `a^b` linearly.
    assert rendered("y^z") == [" z", "y"]
    assert rendered("x^(y^z)") == ["  z", " y", "x"]
    assert rendered("x^(y^(z^w))") == ["  z^w", " y", "x"]


def test_a_subscript_lowers_at_the_first_script_level() -> None:
    check(
        "x^(a SUB b)",
        """
         a
          b
        x
        """,
    )


def test_the_flat_form_of_a_subscript_writes_an_arrow() -> None:
    # `↓` is the subscript counterpart of `^` in a too-deep script. The original has
    # this glyph at 0x19 of its font.
    check(
        "x^(y^(a SUB b))",
        """
          a↓b
         y
        x
        """,
    )


def test_a_matrix_is_flat_inside_a_script() -> None:
    assert rendered("x^([[1,2],[3,4]])") == [" [[1, 2], [3, 4]]", "x"]


def test_every_name_the_lexer_knows_has_an_output_spelling() -> None:
    """The lexer's and the printer's name tables are separate, so check they agree."""
    for name in names.GREEK_LETTERS:
        assert name in glyphs.NAMES, name
    for name in names.CONSTANTS:
        assert name in glyphs.NAMES, name


# -- matrices beside other things, following the original ---------------------

# Each block follows the original's layout of the same expression.


def test_a_subscript_goes_on_its_own_row_below_a_tall_base() -> None:
    check(
        "[[a,b,c],[1,2,3]]` SUB 3",
        """
        ⎡ a  b  c ⎤
        ⎢         ⎥`
        ⎣ 1  2  3 ⎦
                    3
        """,
    )
    check(
        "(a/b) SUB (c/d) + 1",
        """
        ⎛ a ⎞
        ⎜───⎟    + 1
        ⎝ b ⎠
             c/d
        """,
    )


def test_merged_subscripts_share_the_row_below_a_tall_base() -> None:
    check(
        "x + [[a,b],[c,d]] SUB 1 SUB 2 + y",
        """
            ⎡ a  b ⎤
        x + ⎢      ⎥    + y
            ⎣ c  d ⎦
                    1,2
        """,
    )


def test_an_exponent_follows_the_subscript_of_a_tall_base() -> None:
    check(
        "([[a,b],[c,d]] SUB 1)^2 + 1",
        """
        ⎡ a  b ⎤ 2
        ⎢      ⎥   + 1
        ⎣ c  d ⎦
                1
        """,
    )


def test_a_call_on_one_built_up_matrix_drops_its_parentheses() -> None:
    check(
        "x*DET([[2,3],[a,b]])*y",
        """
              ⎡ 2  3 ⎤
        x·DET ⎢      ⎥·y
              ⎣ a  b ⎦
        """,
    )
    check(
        "DET([a/b,c])",
        """
            ⎡ a    ⎤
        DET ⎢───, c⎥
            ⎣ b    ⎦
        """,
    )


def test_a_call_keeps_parentheses_that_would_be_one_cell_tall() -> None:
    check(
        "DIV([1,2*y,3*z^2])",
        """
            ⎡           2⎤
        DIV(⎣1, 2·y, 3·z ⎦)
        """,
    )
    assert rendered("DET([[a,b]])") == ["DET([ a  b ])"]
    assert rendered("2^DET([[a,b],[c,d]])")[0].strip() == "DET([[a, b], [c, d]])"


def test_a_call_keeps_its_parentheses_around_anything_but_a_lone_matrix() -> None:
    check(
        "DET([[a,b],[c,d]]+1)",
        """
           ⎛⎡ a  b ⎤    ⎞
        DET⎜⎢      ⎥ + 1⎟
           ⎝⎣ c  d ⎦    ⎠
        """,
    )
    check(
        "CHARPOLY([[a,b],[c,d]],x)",
        """
                ⎛⎡ a  b ⎤   ⎞
        CHARPOLY⎜⎢      ⎥, x⎟
                ⎝⎣ c  d ⎦   ⎠
        """,
    )


def test_a_subscripted_call_without_parentheses_is_fenced_whole() -> None:
    check(
        "LN([[a,b],[c,d]]) SUB 1",
        """
        ⎛   ⎡ a  b ⎤⎞
        ⎜LN ⎢      ⎥⎟
        ⎝   ⎣ c  d ⎦⎠
                     1
        """,
    )


def test_a_matrix_cell_centers_its_middle_column_on_the_columns() -> None:
    check(
        "[[12345,1],[12,123],[1234,1]]",
        """
        ⎡ 12345   1  ⎤
        ⎢            ⎥
        ⎢  12    123 ⎥
        ⎢            ⎥
        ⎣ 1234    1  ⎦
        """,
    )


@pytest.mark.parametrize(
    ("script", "lowered"),
    [
        ("y^z", "y^z"),
        ("y SUB z", "y↓z"),
        ("y SUB z SUB w", "y↓z↓w"),
        ("y SUB (z SUB w)", "y↓(z↓w)"),
        ("y^(z SUB w)", "y^z↓w"),
        ("y*z SUB w", "y·z↓w"),
    ],
)
def test_a_lowered_script_is_written_flat(script: str, lowered: str) -> None:
    gap = " " * len(lowered)
    assert rendered(f"x SUB ({script}) + 1") == [f"x{gap} + 1", f" {lowered}"]
