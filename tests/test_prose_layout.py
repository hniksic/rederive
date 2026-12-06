"""Laying out styled text on terminal rows: wrapping, tabs, indents and alignment."""

from rederive.display.prose import BULLET, TAB, lay_out
from rederive.model.prose import Align, Paragraph, Prose, Run, Script, Style, paragraph_of


def rows(*paragraphs, width=30):
    """The rows the paragraphs, in the HTML subset, are laid out on."""
    text = Prose(tuple(paragraph_of(each) for each in paragraphs))
    return [line.rstrip() for line in lay_out(text, width).lines]


def test_words_wrap_at_the_width():
    assert rows("The quick brown fox jumps over the lazy dog.", width=16) == [
        "The quick brown",
        "fox jumps over",
        "the lazy dog.",
    ]


def test_a_word_longer_than_a_row_is_broken():
    assert rows("ab abcdefghijkl", width=5) == ["ab", "abcde", "fghij", "kl"]


def test_blanks_starting_a_paragraph_are_kept_but_not_where_a_row_is_broken():
    assert rows("  two  blanks   wrapped here", width=14) == [
        "  two  blanks",
        "wrapped here",
    ]


def test_a_line_break_and_an_empty_paragraph_start_rows():
    assert rows("one<br>two", "", "three") == ["one", "two", "", "three"]


def test_tabs_go_to_the_next_stop():
    assert rows("a&Tab;b&Tab;&Tab;c", "abcdefg&Tab;h") == [
        "a" + " " * (TAB - 1) + "b" + " " * (2 * TAB - 1) + "c",
        "abcdefg" + " " * (2 * TAB - 7) + "h",
    ]


def test_an_indented_paragraph_wraps_to_its_indent():
    assert rows("<p indent=1>one two three four", width=TAB + 10) == [
        " " * TAB + "one two",
        " " * TAB + "three four",
    ]


def test_a_hanging_item_tabs_to_the_indent_and_wraps_there():
    assert rows("<p indent=2 hang=1>o&Tab;Syntax of itself", width=2 * TAB + 12) == [
        " " * TAB + "o" + " " * (TAB - 1) + "Syntax of",
        " " * 2 * TAB + "itself",
    ]


def test_a_bullet_item_hangs_its_text_after_the_bullet():
    assert rows("<li>first item text", width=12) == [
        f"{BULLET} first item",
        "  text",
    ]
    assert rows("<p indent=1 hang=1><li>a bbbbb", width=2 * TAB) == [
        BULLET + " " * (TAB - 1) + "a",
        " " * TAB + "bbbbb",
    ]


def test_an_indent_takes_at_most_half_the_row():
    assert rows("<p indent=3>a b", width=10) == ["     a b"]


def test_centered_and_right_aligned_rows_move_across():
    assert rows("<p align=center>mid", "<p align=right>end", width=11) == [
        "    mid",
        "        end",
    ]


def test_superscripts_and_subscripts_use_their_characters_where_they_have_them():
    assert rows("x<sup>2</sup> a<sub>k</sub> e<sup>-n</sup>") == ["x² ak e⁻ⁿ"]


def test_the_layout_keeps_each_run_s_style():
    bold = Style(bold=True)
    text = Prose((Paragraph((Run("a "), Run("bold", bold), Run(" word"))),))
    laid = lay_out(text, 30)
    assert laid.lines == ("a bold word",)
    styled = [(span.start, span.end) for span in laid.spans[0] if span.style == bold]
    assert styled == [(2, 6)]


def test_the_layout_measures_its_rows():
    text = Prose((paragraph_of("one two three"), Paragraph(align=Align.LEFT)))
    laid = lay_out(text, 8)
    assert (laid.height, laid.width) == (3, 7)


def test_a_word_wraps_whole_across_a_change_of_style():
    text = Prose((Paragraph((Run("abc x"), Run("2", Style(script=Script.SUPER)))),))
    assert lay_out(text, 4).lines == ("abc", "x²")
