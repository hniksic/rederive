"""The palette's colors for what the scheme has no slot for."""

from rederive.model.settings import Settings
from rederive.ui.theme import EGA, Palette


def palette(**colors):
    settings = Settings()
    settings.apply(colors)
    return Palette(settings)


def test_the_edit_ink_is_the_prompt_color_bright_on_black_and_dark_on_gray():
    """The default scheme lets white letters on black be highlighted black on light
    gray, so the red prompt is light red off the highlight and red under it."""
    assert palette().edit_inks() == (EGA[12], EGA[4])


def test_the_edit_ink_falls_back_when_the_prompt_is_the_letters_color():
    """Pink letters would make a pink ink unreadable as a mark: the option color,
    yellow, takes over, bright both on black and on the red highlight."""
    inks = palette(PromptColor="Pink", WorkColor="Pink", OptionColor="Yellow")
    assert inks.edit_inks() == (EGA[14], EGA[14])
