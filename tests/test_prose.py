"""Styled text and the HTML subset a math file holds it in."""

import pytest

from rederive.model.prose import (
    Align,
    Paragraph,
    Run,
    Script,
    Style,
    markup,
    paragraph_of,
)

BOLD = Style(bold=True)
RED = Style(color="#ff0000")


def plain(text):
    return Paragraph((Run(text),))


@pytest.mark.parametrize(
    "text",
    [
        "x < 3 and y > 2",
        "a & b",
        '"quoted"',
        "<b>not bold</b>",
        "<br> is a tag, <brr> is not",
        "&amp; &lt; &quot; &Tab; &nbsp; &",
        "<p align=center>not a paragraph tag",
        "<li>not an item",
        "<font color=#123456>not a font</font>",
        "EIF_AUX1(x*y, z_1)",
        r"C:\Derive6\Math\vector.mth",
        "{braces} [brackets] ~tilde; semicolon",
        "a\tb\nc",
        "  leading and trailing blanks  ",
        "ä α ∫ ≤ “curly”",
        "<",
        "&",
        "<b",
        "<<b>>",
    ],
)
def test_plain_text_round_trips(text):
    assert paragraph_of(markup(plain(text))) == plain(text)


def test_only_what_would_be_misread_is_escaped():
    assert markup(plain("x < 3 & y > 2")) == "x < 3 & y > 2"
    assert markup(plain('say "<b>" & "&amp;"')) == (
        "say &quot;&lt;b>&quot; & &quot;&amp;amp;&quot;"
    )
    assert markup(plain("a\tb\nc")) == "a&Tab;b<br>c"


def test_styles_nest_and_close_in_order():
    paragraph = Paragraph(
        (
            Run("bold ", BOLD),
            Run("both", Style(bold=True, italic=True)),
            Run(" red", RED),
            Run(" big", Style(color="#ff0000", larger=True)),
            Run("2", Style(script=Script.SUPER)),
            Run("k", Style(script=Script.SUB, underline=True)),
        )
    )
    written = markup(paragraph)
    assert written == (
        "<b>bold <i>both</i></b><font color=#ff0000> red</font>"
        "<font color=#ff0000 size=+1> big</font><sup>2</sup><u><sub>k</sub></u>"
    )
    assert paragraph_of(written) == paragraph


def test_paragraph_layout_round_trips():
    paragraph = Paragraph(
        (Run("item"),), align=Align.CENTER, indent=2, hang=1, bullet=True
    )
    assert markup(paragraph) == "<p align=center indent=2 hang=1><li>item"
    assert paragraph_of(markup(paragraph)) == paragraph


def test_an_empty_paragraph_is_an_empty_string():
    assert markup(Paragraph()) == ""
    assert paragraph_of("") == Paragraph()


def test_a_paragraph_tag_counts_only_at_the_start():
    assert paragraph_of("x <p align=center>") == plain("x <p align=center>")
    assert paragraph_of("<li><p indent=1>x") == Paragraph(
        (Run("<p indent=1>x"),), bullet=True
    )


def test_an_unclosed_tag_ends_with_the_paragraph():
    assert paragraph_of("a <b>bold") == Paragraph((Run("a "), Run("bold", BOLD)))


def test_a_stray_closing_tag_is_dropped():
    assert paragraph_of("a</b> b</font>") == plain("a b")


def test_a_malformed_tag_is_text():
    assert paragraph_of("<b >x <font colour=red>y</b") == plain(
        "<b >x <font colour=red>y</b"
    )


def test_fonts_nest():
    assert paragraph_of(
        "<font color=#00ff00>g<font size=+1>G</font>g</font>"
    ) == Paragraph(
        (
            Run("g", Style(color="#00ff00")),
            Run("G", Style(color="#00ff00", larger=True)),
            Run("g", Style(color="#00ff00")),
        )
    )
