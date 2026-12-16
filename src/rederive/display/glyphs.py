"""Output spellings: one per name, one glyph per mark.

This is separate from `rederive.syntax.names` because input accepts many spellings of a
name while output produces exactly one. A test checks that every name the lexer knows
has a spelling here. Unicode is assumed, so there are no ASCII fallbacks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from rederive.display.options import ASTERISK, DOT, IMPLICIT

#: How the times operator prints, per `options.times`. Implicit is one space.
TIMES: dict[str, str] = {ASTERISK: "*", DOT: "·", IMPLICIT: " "}

#: The dot product, U+2219, distinct from the multiplication dot `·` U+00B7. It keeps a
#: space on each side in both display formats, since `[1, 2]∙[3, 4]` would read as one
#: bracketed expression.
DOT_PRODUCT = " ∙ "

#: How the word operators of Derive 6 are drawn, where not as the word.
INFIX: dict[str, str] = {
    "DOTPRODUCT": "•",
    "CROSSPRODUCT": "×",
    "SUB SUB": "↓↓",
    "SUBSET": "⊆",
}

#: The logical operators, by their word.
LOGICAL: dict[str, str] = {
    "NOT": "¬",
    "AND": "∧",
    "OR": "∨",
    "XOR": "⊻",
    "IMP": "→",
    "IFF": "↔",
}

#: The set operators, by their word. The difference `\` is its own symbol.
SET_OPERATORS: dict[str, str] = {"UNION": "∪", "INTERSECTION": "∩"}

#: The postfix degree sign.
DEGREE = "°"

#: The constants as Derive shows them. Those without a glyph print as their name.
CONSTANTS: dict[str, str] = {
    "pi": "π",
    "inf": "∞",
    "deg": "°",
    "#e": "ê",
    "#i": "î",
    "true": "true",
    "false": "false",
    "euler_gamma": "euler_gamma",
    "unit_circle": "unit_circle",
}

#: The constants the work area and the input lines draw as an italic letter, as Derive 6
#: does, by their glyph above. The text keeps the glyph, since wherever the styling is
#: lost, such as on the clipboard, the bare letter would read as a variable.
ITALIC: dict[str, str] = {"ê": "e", "î": "i"}

#: The Greek letters by name, each as its own letter: the lower-case name for the small
#: letter, the capitalized one for the capital.
GREEK: dict[str, str] = {
    "alpha": "α",
    "Alpha": "Α",
    "beta": "β",
    "Beta": "Β",
    "gamma": "γ",
    "Gamma": "Γ",
    "delta": "δ",
    "Delta": "Δ",
    "epsilon": "ε",
    "Epsilon": "Ε",
    "zeta": "ζ",
    "Zeta": "Ζ",
    "eta": "η",
    "Eta": "Η",
    "theta": "θ",
    "Theta": "Θ",
    "iota": "ι",
    "Iota": "Ι",
    "kappa": "κ",
    "Kappa": "Κ",
    "lambda": "λ",
    "Lambda": "Λ",
    "mu": "μ",
    "Mu": "Μ",
    "nu": "ν",
    "Nu": "Ν",
    "xi": "ξ",
    "Xi": "Ξ",
    "omicron": "ο",
    "Omicron": "Ο",
    "rho": "ρ",
    "Rho": "Ρ",
    "sigma": "σ",
    "Sigma": "Σ",
    "tau": "τ",
    "Tau": "Τ",
    "upsilon": "υ",
    "Upsilon": "Υ",
    "phi": "φ",
    "Phi": "Φ",
    "chi": "χ",
    "Chi": "Χ",
    "psi": "ψ",
    "Psi": "Ψ",
    "omega": "ω",
    "Omega": "Ω",
}

NAMES: dict[str, str] = CONSTANTS | GREEK

#: Operators that print differently from their canonical spelling.
OPERATORS: dict[str, str] = {"<=": "≤", ">=": "≥", "/=": "≠", "+-": "±"}

#: The domain operator, which keeps its spaces in both formats.
DOMAIN = " :ε "

#: The fraction bar. Compressed format ends the bar with a half-width cell, to make it
#: look narrower without changing its column count.
BAR = "─"
HALF_BAR = "╴"

SQRT = "√"
SUM = "Σ"
PRODUCT = "Π"
ARROW = "→"
#: Marks a subscript too deep to lower, as `^` marks a superscript too deep to raise.
#: Derive's font has both arrows.
LOWERED = "↓"
DERIVATIVE = "d"
LIMIT = "lim"

#: How a form is named where it is written as a call on one row, as in a program's
#: lines, where Derive writes `∑(k^2, k, 1, n)` and `∂(y, x)`. The n-ary sum and
#: product are not the Greek capitals the built-up forms use, since `Σ(…)` would read
#: as a call of a function named Sigma.
LINEAR_FORMS: dict[str, str] = {"SUM": "∑", "PRODUCT": "∏", "INT": "∫", "DIF": "∂"}


@dataclass(frozen=True)
class Fence:
    """A pair of delimiters, in both a one-cell and a built-up spelling.

    `left` and `right` are the top, extension and bottom cells of a rail, and `point`,
    if given, the left and right cells for the row of a rail's point, as a brace has.
    """

    short: tuple[str, str]
    left: tuple[str, str, str]
    right: tuple[str, str, str]
    point: tuple[str, str] | None = None


#: Built-up delimiters are assembled from the pieces Unicode has for them, U+239B to
#: U+23AD. Unlike box drawing, which terminals draw themselves, these come from the
#: font, so how cleanly they join depends on the font and the terminal: a faint seam can
#: show where two pieces meet. The web build and a printout draw them themselves, from
#: `SHAPES`.
PARENS = Fence(("(", ")"), ("⎛", "⎜", "⎝"), ("⎞", "⎟", "⎠"))
BRACKETS = Fence(("[", "]"), ("⎡", "⎢", "⎣"), ("⎤", "⎥", "⎦"))
BRACES = Fence(("{", "}"), ("⎧", "⎪", "⎩"), ("⎫", "⎪", "⎭"), ("⎨", "⎬"))
#: Absolute value: the same rail whatever the height.
RAILS = Fence(("│", "│"), ("│", "│", "│"), ("│", "│", "│"))
#: The integral sign, drawn as a rail. It uses box-drawing arcs rather than `⌠` and `⌡`,
#: which terminals clip to the cell so the sign breaks where the pieces meet. Terminals
#: join box-drawing characters seamlessly, as with the absolute value's rails.
INTEGRAL = ("╭", "│", "╯")

#: The pieces of built-up delimiters and the box drawing the layout uses, as SVG paths in
#: fractions of a character cell from its top left, to be stroked as wide as a light
#: box-drawing line. A renderer that can draw lines draws these in place of the font's
#: glyphs, so that pieces in neighboring cells meet exactly: the web build's terminal
#: draws the delimiters (it draws box drawing itself), and a printout draws all of them.
#: The delimiters follow DejaVu Sans Mono's shapes.
SHAPES: dict[str, str] = {
    "⎛": "M.707,0 C.5,.17,.306,.45,.306,1",
    "⎜": "M.306,0 L.306,1",
    "⎝": "M.306,0 C.306,.55,.5,.83,.707,1",
    "⎞": "M.293,0 C.5,.17,.694,.45,.694,1",
    "⎟": "M.694,0 L.694,1",
    "⎠": "M.694,0 C.694,.55,.5,.83,.293,1",
    "⎡": "M.772,.041 L.306,.041 L.306,1",
    "⎢": "M.306,0 L.306,1",
    "⎣": "M.306,0 L.306,.959 L.772,.959",
    "⎤": "M.228,.041 L.694,.041 L.694,1",
    "⎥": "M.694,0 L.694,1",
    "⎦": "M.694,0 L.694,.959 L.228,.959",
    "⎧": "M.5,1 L.5,.22 C.5,.1,.6,.037,.76,.037 L.987,.037",
    "⎨": "M.5,0 L.5,.2 C.5,.42,.35,.5,.04,.5 C.35,.5,.5,.58,.5,.8 L.5,1",
    "⎩": "M.5,0 L.5,.78 C.5,.9,.6,.963,.76,.963 L.987,.963",
    "⎪": "M.5,0 L.5,1",
    "⎫": "M.5,1 L.5,.22 C.5,.1,.4,.037,.24,.037 L.013,.037",
    "⎬": "M.5,0 L.5,.2 C.5,.42,.65,.5,.96,.5 C.65,.5,.5,.58,.5,.8 L.5,1",
    "⎭": "M.5,0 L.5,.78 C.5,.9,.4,.963,.24,.963 L.013,.963",
    BAR: "M0,.5 L1,.5",
    HALF_BAR: "M0,.5 L.5,.5",
    "│": "M.5,0 L.5,1",
    "╭": "M1,.5 C.72,.5,.5,.72,.5,1",
    "╯": "M.5,0 C.5,.28,.28,.5,0,.5",
}

_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def name(canonical: str) -> str:
    """How a name prints. Names not listed here print unchanged."""
    return NAMES.get(canonical, canonical)


def operator(canonical: str) -> str:
    return OPERATORS.get(canonical, canonical)


def numeral(value: str, base: int, digits: int) -> str:
    """`value`, decimal text from the parser, written in the output base.

    Above base ten the digits run A to Z, and a numeral starting with a letter gets a
    leading zero so it can't be read as a variable: fourteen is `0E` in hexadecimal, not
    `E`. A value with a radix point is cut to `digits` significant digits, of the
    output base: 24.5 is `18.8` in hexadecimal. A ratio (used for numerals with no
    finite decimal form) has each half converted.
    """
    if "." in value:
        if base == 10:
            return _fraction(value, digits)
        return _fraction_in_base(value, base, digits)
    if base == 10:
        return value
    return "/".join(_whole(part, base) for part in value.split("/"))


def drawn_value(value: str, surface: str | None, computed: bool) -> str:
    """The decimal text a numeral whose value is `value`, written `surface`, is drawn
    from: under `computed` (see `DisplayOptions.computed`), its surface where that is
    the value followed by zeros after the point, `4.422988410` for `4.42298841` or
    `1.000000000` for `1`; otherwise the value. A surface differing in anything else,
    such as one typed with leading zeros or in another input base, is not the value's
    digits.
    """
    if not computed or surface is None or not surface.startswith(value):
        return value
    rest = surface[len(value) :]
    if "." not in value:
        if not rest.startswith("."):
            return value
        rest = rest[1:]
    return surface if rest and not rest.strip("0") else value


def _fraction(value: str, digits: int) -> str:
    """A numeral with a radix point, cut to `digits` significant digits.

    Truncated, never rounded, and never into the whole part, with at least one
    fractional digit kept: `12345.67891` becomes `12345.6` and `1234567.891` becomes
    `1234567.8`. Leading zeros don't count, so `0.000123456789` keeps six
    digits after them. Trailing zeros left by the cut are kept because they stand for
    digits that follow: `0.10000000000000001` shows as `0.100000`, while a tenth shows as
    `0.1`.
    """
    integer, _, fraction = value.partition(".")
    whole = integer.lstrip("0")
    if whole:
        keep = max(digits - len(whole), 1)
    else:
        keep = digits + len(fraction) - len(fraction.lstrip("0"))
    return integer + "." + fraction[:keep]


def _fraction_in_base(value: str, base: int, digits: int) -> str:
    """A decimal numeral with a radix point written in `base`, cut to `digits`
    significant digits of that base, truncated as in `_fraction`, with at least one
    digit after the point.

    The decimal text may itself be cut, so no more digits are written than its decimal
    digits determine: a third shown as `0.3333333333` is `0.55555555` in hexadecimal.
    """
    sign = "-" if value.startswith("-") else ""
    integer, _, decimals = value.lstrip("-").partition(".")
    significant = len((integer + decimals).lstrip("0")) or 1
    justified = max(int(significant * math.log(10) / math.log(base)), 1)
    exact = Fraction(int(integer + decimals), 10 ** len(decimals))
    whole = exact.numerator // exact.denominator
    rest = exact - whole
    head = _whole(str(whole), base)
    leading = len(head) if whole else 0
    keep = max(min(digits, justified) - leading, 1)
    written = ""
    started = bool(whole)
    while len(written) < keep or not started and rest and len(written) < 64:
        rest *= base
        digit = rest.numerator // rest.denominator
        rest -= digit
        written += _DIGITS[digit]
        started = started or digit != 0
        if not rest and started:
            break
        if not started:
            keep += 1
    return sign + head + "." + (written or "0")


def _whole(value: str, base: int) -> str:
    magnitude = int(value)
    text = ""
    while True:
        text = _DIGITS[magnitude % base] + text
        magnitude //= base
        if not magnitude:
            break
    return "0" + text if text[0].isalpha() else text
