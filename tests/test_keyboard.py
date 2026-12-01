"""Screening terminal input before Textual parses it: Alt-Enter from a terminal without
the keyboard protocol, and the text on an Alt key."""

from textual._xterm_parser import XTermParser

from rederive.ui.keyboard import screened


def test_alt_enter_is_rewritten_as_the_protocol_reports_it():
    assert screened("x\x1b\ry") == "x\x1b[13;3uy"


def test_keys_the_protocol_reports_pass_unchanged():
    assert screened("\x1b[13;2u\x1b[97;5u") == "\x1b[13;2u\x1b[97;5u"


def test_alt_with_the_keys_own_letter_loses_the_text():
    assert screened("\x1b[101;3;101u") == "\x1b[101;3u"


def test_alt_shift_with_the_capital_loses_the_text():
    assert screened("\x1b[101;4;69u") == "\x1b[101;4u"


def test_a_character_alt_composed_keeps_the_text():
    assert screened("\x1b[101;3;233u") == "\x1b[101;3;233u"


def test_text_without_alt_is_kept():
    assert screened("\x1b[101;2;69u") == "\x1b[101;2;69u"


def test_textual_reads_alt_e_from_xterm_js_as_alt_e():
    data = screened("\x1b[101;3;101u")
    assert [event.key for event in XTermParser().feed(data)] == ["alt+e"]
