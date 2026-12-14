"""Options passed to the renderer.

Plain data built by whoever owns the settings. The display layer doesn't import
`rederive.model.settings`, so a pane can render with throwaway options without needing a
`Settings` object.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The three values of the `TimesOperator` setting.
ASTERISK = "Asterisk"
DOT = "Dot"
IMPLICIT = "Implicit"


@dataclass(frozen=True)
class DisplayOptions:
    """The settings a render depends on.

    `compressed` is `DisplayFormat := Compressed`, and `notation_digits` is the count of
    significant digits shown for numbers with a radix point: `NotationDigits`, or for an
    answer the count the engine wrote it to (see `model.session.Entry.digits`).
    `height` is the number of rows the pane can show, or `None` for no limit; a render
    that would be taller turns its outermost divisions and matrices into linear forms
    until it fits.

    `computed` says that the expression stands for an exact value the engine computed,
    which its numerals show only to so many digits (see `model.session.Entry.exact`).
    A numeral is then drawn with the trailing zeros the engine wrote, which are digits
    of that value: an approximated `2.75!` is drawn `4.422988410`. Otherwise a
    numeral's value is all there is to it, and its trailing zeros are redundant: a
    typed `4.422988410` is drawn `4.42298841`. Derive 6 draws both so.
    """

    times: str = DOT
    compressed: bool = False
    output_base: int = 10
    notation_digits: int = 10
    height: int | None = None
    computed: bool = False
