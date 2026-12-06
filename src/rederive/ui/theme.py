"""The one place colors are chosen.

The slot names are Derive's, but for the colors of prose, which Derive left to the
author of each text, and of strings, which Derive shows without quotes like names.
`Options Color Work` sets the work area's foreground and background, and the colors of
prose and strings; `Options Color Menu` sets Frame, Option, Prompt, Status, Background,
and Border. Everything on screen uses these ten slots, so a color scheme is just those
ten settings.

Prose can have colors of its own, which are drawn in the nearest of the sixteen, bright
on a dark background and dark on a light one so that they read.

The scheme lives in `Settings`, where `Options Color` can change it, and `Palette`
resolves it to the values Rich and the stylesheet need. The default scheme and its
origin are documented next to the color dialogs in `rederive.model.settings`.
"""

from __future__ import annotations

from rederive.model.settings import COLORS, Settings

#: The 16 EGA text colors, numbered as in Derive's Options Color commands (the order of
#: `COLORS`).
EGA = (
    "#000000",  # 0 black
    "#0000aa",  # 1 blue
    "#00aa00",  # 2 green
    "#00aaaa",  # 3 cyan
    "#aa0000",  # 4 red
    "#aa00aa",  # 5 magenta
    "#aa5500",  # 6 brown
    "#aaaaaa",  # 7 light gray
    "#555555",  # 8 dark gray
    "#5555ff",  # 9 light blue
    "#55ff55",  # 10 light green
    "#55ffff",  # 11 light cyan
    "#ff5555",  # 12 light red
    "#ff55ff",  # 13 light magenta
    "#ffff55",  # 14 yellow
    "#ffffff",  # 15 white
)

NUMBER: dict[str, int] = {color: number for number, color in enumerate(COLORS)}

#: Each color slot on screen, and the setting that fills it.
SLOTS: dict[str, str] = {
    "work-foreground": "WorkColor",  # expressions in the work area
    "work-background": "WorkBackgroundColor",
    "text": "TextColor",  # prose in the work area
    "string": "StringColor",  # strings in expressions
    "frame": "FrameColor",  # window borders, including the rule between panes
    "option": "OptionColor",  # the COMMAND: label and the menu words
    "prompt": "PromptColor",  # the message line
    "status": "StatusColor",  # the whole status line
    "menu-background": "MenuBackgroundColor",
    "border": "BorderColor",  # the background behind those borders, unused
}

#: The settings a repaint has to watch for.
COLOR_SETTINGS = frozenset(SLOTS.values())


#: The EGA colors bright on a dark background: what isn't is the background of a light
#: scheme.
_DARK = frozenset((0, 1, 2, 3, 4, 5, 6, 8))


def _shade(number: int, background: int) -> int:
    """EGA color `number` made bright on a dark `background` and dark on a light one,
    so that it reads; the grays and black and white are left as they are."""
    if number in (0, 7, 8, 15):
        return number
    return number | 8 if background in _DARK else number & 7


class Palette:
    """The color slots, in the forms the widgets and stylesheet use.

    Slots are read on every call rather than cached, so `Options Color` changes need no
    invalidation.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def color(self, slot: str) -> str:
        """The hex color filling `slot`."""
        return EGA[self.number(slot)]

    def number(self, slot: str) -> int:
        value = self._settings[SLOTS[slot]]
        assert isinstance(value, str)
        return NUMBER[value]

    def dimmed(self, slot: str) -> str:
        """The color of `slot` as DOS text mode can render it in a background.

        Only the eight low-intensity colors are available as backgrounds, so inverse
        video drops the intensity bit: yellow 14 becomes brown 6, white 15 becomes light
        gray 7. That's why the highlighted menu option is orange rather than yellow.
        """
        return EGA[self.number(slot) & 7]

    def nearest(self, color: str | None) -> str:
        """The color to draw prose of `color`, `#rrggbb`, in; None is the color of
        prose.

        It is the EGA color nearest to it, made bright on a dark background and dark on
        a light one; if that is the background, the color of prose instead.
        """
        if color is None:
            return self.color("text")
        red, green, blue = (int(color[at : at + 2], 16) for at in (1, 3, 5))
        number = min(
            range(len(EGA)),
            key=lambda each: sum(
                (int(EGA[each][at : at + 2], 16) - value) ** 2
                for at, value in ((1, red), (3, green), (5, blue))
            ),
        )
        background = self.number("work-background")
        number = _shade(number, background)
        if number == background:
            return self.color("text")
        return EGA[number]

    def edit_inks(self) -> tuple[str, str]:
        """The colors of the expression being edited: on the work background, and under
        the highlight.

        Derive 6 hatches it; here its letters take the prompt's color, which shows
        under the highlight too and matches the message line naming the edit. Like
        prose, it is bright on a dark background and dark on a light one. Where a scheme
        makes that color a background or the letters on one, the first of the option,
        string and status colors that isn't is used, failing those the first EGA color.
        """
        work = self.number("work-background")
        letters = self.number("work-foreground")
        highlight = letters & 7
        candidates = [
            self.number(slot) for slot in ("prompt", "option", "string", "status")
        ]
        for number in [*candidates, *range(len(EGA))]:
            plain, marked = _shade(number, work), _shade(number, highlight)
            if plain not in (work, letters) and marked not in (highlight, work):
                return EGA[plain], EGA[marked]
        raise AssertionError("every EGA color is a background or its letters")

    def inverse(self, slot: str, over: str) -> str:
        """A solid inverse-video block of `slot`, lettered in `over` (R-COL4)."""
        return f"{self.color(over)} on {self.dimmed(slot)}"

    @property
    def styles(self) -> dict[str, str]:
        """Rich style strings for the runs of text that widgets build up."""
        return {
            "work": self.color("work-foreground"),
            "selection": self.inverse("work-foreground", over="work-background"),
            "text": self.color("text"),
            "string": self.color("string"),
            "frame": self.color("frame"),
            "option": self.color("option"),
            "option-highlight": self.inverse("option", over="menu-background"),
            # A word of a popup menu that can't be invoked, greyed.
            "option-disabled": f"{self.color('option')} dim",
            # The word under the mouse pointer. An attribute rather than a color, so it
            # doesn't compete with the highlight or need a ninth slot, and it combines
            # with the highlight when the pointer rests on the highlighted word.
            "option-pointed": "underline",
            "prompt": self.color("prompt"),
            "status": self.color("status"),
        }

    def css_variables(self) -> dict[str, str]:
        """Palette slots as Textual CSS variables, e.g. `$rd-option`."""
        variables = {f"rd-{slot}": self.color(slot) for slot in SLOTS}
        variables["rd-selection-background"] = self.dimmed("work-foreground")
        # The highlighted menu option's background, for highlights drawn in CSS.
        variables["rd-option-highlight-background"] = self.dimmed("option")
        return variables
