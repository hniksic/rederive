"""Saving and loading expressions: the file format, and the Transfer commands.

The expected band text, message lines and file layout match the original. How an
expression is spelled in a file is tested in `test_writer`. Where Rederive differs on
purpose (it reports lines that fail to parse), the test says why.
"""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from dfwsheet import Sheet, rtf
from screen import (
    annotation,
    band,
    chosen,
    completions,
    entries,
    highlighted,
    highlighted_expression,
    in_view,
    laid_out,
    listing_title,
    message,
    prompt,
    resized,
    text_of,
)
from textual import events

from rederive import fetch, library
from rederive.model import worksheet
from rederive.model.demonstration import Action, Computed, Defined, Shown, script
from rederive.model.markdown import escaped
from rederive.model.session import Session
from rederive.platform.desktop import DesktopStorage
from rederive.syntax import LANGUAGES, write_expression
from rederive.ui import menu as menus
from rederive.ui.app import ENTER_FILE, REPLACE_PROMPT, RederiveApp
from rederive.ui.menu import mnemonic


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    """Run each test in its temporary directory, so files can be named without a path.

    Tests where the absolute path matters (the file list's title, walking down a tree)
    spell it out.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def session():
    return Session()


@pytest.fixture
def app():
    return RederiveApp()


@pytest.fixture
def file(tmp_path):
    return tmp_path / "work.mth"


def written(session, path, *block):
    session.save(path, *block)
    return path.read_text(encoding="utf-8")


def annotations(session):
    return [entry.annotation for entry in session.entries]


def texts(session):
    return [entry.text for entry in session.entries]


# -- what a file looks like --------------------------------------------------


def test_a_file_is_an_expression_a_line_with_blanks_between(session, file):
    session.author("x^2 + 1")
    session.author("SIN(x)/2")
    assert written(session, file) == "x^2 + 1\n\nSIN(x)/2\n"


def test_an_entry_is_written_from_its_tree_and_not_from_its_text(session, file):
    """A file records the expressions, not how they were typed.

    The spellings themselves are tested in `test_writer`; this checks that saving uses
    them.
    """
    session.author("x (x + 1)")
    session.author("2 (8 + 7) / 3^2")
    assert written(session, file) == "x*(x + 1)\n\n2*(8 + 7)/3^2\n"


async def test_an_annotation_is_the_comment_above_its_expression(session, file):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    assert written(session, file) == "SIN(x)/2\n\n;Simp(#1)\nSIN(x)/2\n"


def test_a_line_the_user_wrote_needs_no_comment_to_say_so(session, file):
    session.author("x")
    assert ";" not in written(session, file)


async def test_the_annotation_option_leaves_the_comments_out(session, file):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    session.settings.apply({"SaveAnnotation": "Omit"})
    assert written(session, file) == "SIN(x)/2\n\nSIN(x)/2\n"


def test_the_range_option_writes_the_block_it_is_given(session, file):
    for text in ("a", "b", "c", "d"):
        session.author(text)
    assert written(session, file, 2, 3) == "b\n\nc\n"


def test_a_long_line_is_broken_and_continued_with_a_tilde(session, file):
    session.author("(a+b)^3 (c+d)^3 (e+f)^3 (g+h)^3 (i+j)^3")
    session.settings.apply({"SaveLength": 30})
    assert written(session, file) == (
        "(a + b)^3*(c + d)^3*(e + f)^3~\n*(g + h)^3*(i + j)^3\n"
    )


def test_a_continued_line_reads_back_as_the_one_expression(session, file):
    session.author("(a+b)^3 (c+d)^3 (e+f)^3 (g+h)^3 (i+j)^3")
    session.settings.apply({"SaveLength": 30})
    session.save(file)
    other = Session()
    other.load(file)
    assert texts(other) == ["(a + b)^3*(c + d)^3*(e + f)^3*(g + h)^3*(i + j)^3"]


def test_a_name_with_no_extension_is_a_math_file():
    assert worksheet.path_of("work") == worksheet.path_of("work.mth")
    assert str(worksheet.path_of("work")).endswith(".mth")
    # An explicit extension is kept.
    assert str(worksheet.path_of("notes.txt")).endswith("notes.txt")


# -- completing a half-typed name --------------------------------------------


def test_a_name_completes_to_the_file_it_could_be(tmp_path):
    (tmp_path / "work.mth").touch()
    assert worksheet.completions(f"{tmp_path}/wo") == [f"{tmp_path}/work.mth"]


def test_every_name_on_offer_comes_back_in_order(tmp_path):
    for name in ("beta.mth", "alpha.mth"):
        (tmp_path / name).touch()
    assert worksheet.completions(f"{tmp_path}/") == [
        f"{tmp_path}/alpha.mth",
        f"{tmp_path}/beta.mth",
    ]


def test_only_the_files_the_command_can_use_are_offered(tmp_path):
    (tmp_path / "work.txt").touch()
    (tmp_path / "work.dat").touch()
    assert worksheet.completions(f"{tmp_path}/wo") == []
    offered = worksheet.completions(f"{tmp_path}/wo", worksheet.DATA_SUFFIX)
    assert offered == [f"{tmp_path}/work.dat"]


def test_an_extension_is_matched_however_it_is_cased(tmp_path):
    """The original's shipped files have upper-case names."""
    (tmp_path / "TRIG.MTH").touch()
    assert worksheet.completions(f"{tmp_path}/TR") == [f"{tmp_path}/TRIG.MTH"]


def test_a_directory_completes_with_the_separator_after_it(tmp_path):
    (tmp_path / "utility").mkdir()
    assert worksheet.completions(f"{tmp_path}/uti") == [f"{tmp_path}/utility/"]


def test_a_name_nothing_could_grow_from_completes_to_nothing(tmp_path):
    (tmp_path / "work.mth").touch()
    # A complete name, no matching file, and a missing directory.
    assert worksheet.completions(f"{tmp_path}/work.mth") == []
    assert worksheet.completions(f"{tmp_path}/nothing") == []
    assert worksheet.completions(f"{tmp_path}/gone/wo") == []


def test_a_hidden_name_is_offered_only_to_a_dot(tmp_path):
    (tmp_path / ".hidden.mth").touch()
    assert worksheet.completions(f"{tmp_path}/") == []
    assert worksheet.completions(f"{tmp_path}/.") == [f"{tmp_path}/.hidden.mth"]


def test_what_was_typed_is_kept_as_it_was_typed(tmp_path, monkeypatch):
    """A `~` is used for completion but not expanded in the result."""
    # Set both, since POSIX expands `~` from HOME and Windows from USERPROFILE;
    # otherwise Windows would use the real home directory.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "work.mth").touch()
    assert worksheet.completions("~/wo") == ["~/work.mth"]


def test_a_name_typed_out_in_full_is_still_one_of_the_matches(tmp_path):
    """Matches (shown in the list) differ from completions (what Tab can add).

    A fully typed name has no completions, but it still matches, so the list keeps
    showing it after a name is taken from it.
    """
    for name in ("work.mth", "workbook.mth"):
        (tmp_path / name).touch()
    assert worksheet.matches(f"{tmp_path}/work.mth") == [f"{tmp_path}/work.mth"]
    assert worksheet.completions(f"{tmp_path}/work.mth") == []
    assert worksheet.matches(f"{tmp_path}/work") == [
        f"{tmp_path}/work.mth",
        f"{tmp_path}/workbook.mth",
    ]


def test_matches_answers_the_same_questions_completions_does(tmp_path):
    """Apart from the exact name, matches and completions apply the same rules."""
    (tmp_path / "utility").mkdir()
    (tmp_path / "work.txt").touch()
    (tmp_path / ".hidden.mth").touch()
    assert worksheet.matches(f"{tmp_path}/") == [f"{tmp_path}/utility/"]
    assert worksheet.matches(f"{tmp_path}/.") == [f"{tmp_path}/.hidden.mth"]
    assert worksheet.matches(f"{tmp_path}/gone/wo") == []


# -- a name is a file in the working directory and nowhere else ---------------


def test_a_name_means_a_file_of_your_own():
    """Names resolve relative to the working directory."""
    worksheet.path_of("aardvark").write_text("x\n", encoding="utf-8")
    assert worksheet.path_of("aardvark") == worksheet.path_of("aardvark.mth")
    assert not worksheet.path_of("aardvark").is_absolute()
    assert worksheet.matches("") == ["aardvark.mth"]


# -- loading -----------------------------------------------------------------


def test_loading_replaces_the_history_and_numbers_it_again(session, file):
    session.author("a")
    session.author("b")
    session.save(file)
    session.author("c")
    assert not session.load(file)
    assert texts(session) == ["a", "b"]
    assert [entry.number for entry in session.entries] == [1, 2]
    assert session.selected == 1 and session.route == ()


async def test_an_annotation_comes_back_with_its_expression(session, file):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    session.save(file)
    session.load(file)
    assert annotations(session) == ["User", "Simp(#1)"]
    assert [entry.centered for entry in session.entries] == [False, True]


async def test_alignment_survives_when_the_annotation_does_not_identify_an_answer(
    session, file
):
    session.author("2+2=4")
    await session.show_value("2+2=")
    session.annotate(1, "Simp(User)")
    assert written(session, file) == (
        ";Align Left\n;Simp(User)\n2 + 2 = 4\n\n;Align Center\n;User\n2 + 2 = 4\n"
    )
    session.load(file)
    assert annotations(session) == ["Simp(User)", "User"]
    assert [entry.centered for entry in session.entries] == [False, True]


async def test_what_a_loaded_line_defines_reaches_the_next_command(session, file):
    session.author("f(y) := y^2 - 1")
    session.author("f(3)")
    session.save(file)
    other = Session()
    other.load(file)
    assert (await other.simplify("#2")).text == "8"


def test_derive_6_forms_are_saved_so_they_read_back(session, file):
    """Definition heads with defaults or one bare parameter, updates, element targets,
    `RETURN`, `exit`, the word operators and matrix rows each survive a save and a load
    as the same entry."""
    lines = [
        "SUMSQ(x, y := 0, z := 0) := x^2 + y^2 + z^2",
        "Block commands := commands SUB DIM(commands)",
        "F() := 5",
        "IF(k > n, exit, RETURN [k, n])",
        "k :+ 1",
        "c SUB 2 SUB k := c SUB 2 SUB k + 1",
        "p IFF q AND u SUBSET v",
        "m ROW 2 + m COL [1, 2] + m SUB SUB (-1) + a DOTPRODUCT b CROSSPRODUCT c",
        "(-135) DEG",
        "[a, b; c, d]",
    ]
    for line in lines:
        session.author(line)
    saved = written(session, file)
    other = Session()
    assert not other.load(file)
    assert texts(other) == texts(session)
    other.save(file)
    assert file.read_text(encoding="utf-8") == saved


def test_a_setting_a_loaded_line_assigns_takes_effect(session, file):
    session.author("Notation := Mixed")
    session.save(file)
    other = Session()
    other.load(file)
    assert other.settings["Notation"] == "Mixed"


def test_a_file_is_read_in_word_mode(session, file):
    """As in the original, whatever the session's mode: `ab` is one name in a file.

    The session stays in Character mode, so the same text typed afterwards splits.
    """
    file.write_text("ab + y1\n")
    session.load(file)
    session.merge(file)
    assert texts(session) == ["ab + y1", "ab + y1"]
    assert session.author("ab + y1").text == "a*b + y*1"


async def test_a_file_that_sets_the_input_mode_is_still_read_in_word_mode(session, file):
    """As in Derive 6.10: the whole file is read in Word mode, and the setting is the
    session's once the file is read."""
    file.write_text("InputMode:=Character\nv:=cd+1\nab\n")
    session.load(file)
    assert texts(session) == ["InputMode := Character", "v := cd + 1", "ab"]
    assert session.settings["InputMode"] == "Character"
    assert session.author("ab").text == "a*b"
    assert (await session.simplify("v")).text == "cd + 1"
    file.write_text("InputMode := Word\nab\n")
    session.load_utility(file)
    assert session.settings["InputMode"] == "Word"
    assert session.author("ef").text == "ef"


async def test_a_utility_file_that_sets_the_input_mode_is_read_in_word_mode(session, file):
    file.write_text("InputMode:=Character\nw:=cd+1\n")
    session.load_utility(file)
    assert (await session.simplify("w")).text == "cd + 1"
    assert session.author("ab").text == "a*b"


def test_a_parameter_from_a_utility_file_reads_whole_afterwards(session, file):
    """ODE.MTH's functions take `y1` as a parameter, and its demonstration types `y1`."""
    file.write_text("ODE(y1, u) := y1 + u + qq7\n")
    session.load_utility(file)
    assert session.author("y1 + u + qq7").text == "y1 + u + q*q*7"


def test_blank_lines_separate_nothing(session, file):
    """There is one expression per line; blank lines are only spacing."""
    file.write_text("x+1\ny+2\nz+3\n")
    session.load(file)
    assert texts(session) == ["x + 1", "y + 2", "z + 3"]


def test_the_conventions_of_a_file_the_original_wrote_are_read(session, file):
    """CRLF line endings, a Ctrl-Z ending the file, and a tilde continuation."""
    file.write_bytes(b";Mine\r\na+~\r\nb\r\n\r\nc*d\r\n\x1a")
    assert not session.load(file)
    assert texts(session) == ["a + b", "c*d"]
    assert annotations(session) == ["Mine", "User"]


def test_a_file_written_in_code_page_437_reads(session, file):
    """Rederive writes UTF-8, but the original wrote code page 437, where 0xE9 is the
    capital theta in the name `Θn` that its GRAPHICS.MTH uses. A file is read in Word
    mode, so `Θn` is one name, shown as the original shows it."""
    file.write_bytes(b"\xe9n + 1\r\n\x1a")
    assert not session.load(file)
    assert texts(session) == ["Θn + 1"]


def test_a_dos_file_s_symbols_read_as_derive_for_dos_read_them(session, file):
    """Older files, such as Douros's ODE.MTH, name variables `¿` and `£`, store byte
    0x19 for `SUB` and 0xD2 for the product sign, and use a bare `@` as a name."""
    file.write_bytes(b"\xa8:=v\x19i+\x9c\xf7\r\n\xd2(u\x19j,j,1,n)+@\r\n\x1a")
    assert not session.load(file)
    assert texts(session) == ["¿ := v SUB i + £≈", "PRODUCT(u SUB j, j, 1, n) + @"]
    session.save(file)
    assert not session.load(file)
    assert texts(session) == ["¿ := v SUB i + £≈", "PRODUCT(u SUB j, j, 1, n) + @"]


def test_a_string_split_by_a_wrap_is_joined_before_comments_are_looked_for(session, file):
    """Derive breaks a line by length alone, so a `;` may land in either half of a
    string; it is data in both."""
    file.write_bytes(
        b'"drawing, labeling & numbering~\r\n axes in the field X:-8..8; Y:-6..6 ==="'
        b"\r\n\r\nx+1\r\n"
        b'o1:=APPEND(o1,["s(x1-x2~\r\n);","Z:"])\r\n'
    )
    assert not session.load(file)
    assert texts(session) == [
        '"drawing, labeling & numbering axes in the field X:-8..8; Y:-6..6 ==="',
        "x + 1",
        'o1 := APPEND(o1, ["s(x1-x2);", "Z:"])',
    ]


def test_what_follows_the_end_marker_is_not_read(session, file):
    file.write_bytes(
        b'names:=["#","$","@","[","\\","]","^","`","{","|","}","~"]\r\n'
        b"\x1ajunk that is not Derive text\r\n"
    )
    assert not session.load(file)
    assert texts(session) == [
        'names := ["#", "$", "@", "[", "\\", "]", "^", "`", "{", "|", "}", "~"]'
    ]


def test_a_tilde_is_data_unless_it_ends_a_line(session, file):
    file.write_bytes(b'["~",[[1.6,7],[inf,~\r\ninf]]]\r\n')
    assert not session.load(file)
    assert texts(session) == ['["~", [[1.6, 7], [inf, inf]]]']


def test_the_last_annotation_line_before_an_expression_is_its_annotation(session, file):
    file.write_bytes(b";Simp(#1)\n;Approx(#1)\n0.5\n")
    assert not session.load(file)
    assert annotations(session) == ["Approx(#1)"]


def test_an_empty_annotation_is_kept(session, file):
    """A bare `;` says nothing of how the line arose, so it is not the user's."""
    file.write_bytes(b";\r\nx\r\n")
    assert not session.load(file)
    assert annotations(session) == [""]
    assert written(session, file) == ";\nx\n"


def test_a_comment_after_an_expression_is_left_out(session, file):
    """DOS files write `expr ; comment`; a `;` in a string is data."""
    file.write_bytes(b'x+1 ; a DOS comment\r\n\r\n"a ; b"\r\n')
    assert not session.load(file)
    assert texts(session) == ["x + 1", '"a ; b"']


def test_a_hand_broken_line_is_joined_with_the_indentation_of_its_tail(session, file):
    file.write_bytes(b"CUBE(t):=~\r\n t^3\r\n")
    assert not session.load_utility(file)
    assert "CUBE" in session.functions


def test_escapes_and_a_byte_order_mark_are_read(session, file):
    file.write_bytes(b"\xef\xbb\xbffl\x7f00e4che:=\x7fe7c2*r^2\r\n")
    assert not session.load(file)
    assert texts(session) == ["fläche := pi*r^2"]


def test_a_derive_6_file_s_middle_dot_is_multiplication(session, file):
    """Derive 6 writes code page 1252, where 0xB7 is the middle dot; a file with an
    escape is Derive 6's, and without one the byte is still the dot, not `╖`."""
    file.write_bytes(b"3\xb7x + \x7fe7c2\xb7\xe4\r\n")
    assert not session.load(file)
    assert texts(session) == ["3*x + pi*ä"]
    file.write_bytes(b"3\xb7x + \xe0\r\n")
    assert not session.load(file)
    assert texts(session) == ["3*x + alpha"]


def test_a_greek_letter_of_code_page_437_is_part_of_a_name(session, file):
    file.write_bytes(b"z\xe0:=1\r\n")
    assert not session.load(file)
    assert texts(session) == ["zα := 1"]


def test_an_escape_for_a_control_character_is_left_as_written(session, file):
    """The line can't be read, so it is kept as a string."""
    file.write_bytes(b"\x7f0001+1\r\n")
    assert str(session.load(file)) == "1 line kept as strings (#1)"
    assert texts(session) == ['"\x7f0001+1"']


async def test_a_quote_in_a_string_is_read_and_saved_as_derive_6_writes_it(
    session, file
):
    """Derive 6 writes a quote in a string as DEL and `0022`, as its IntegrationPlus
    help text does; a bare quote would end the string. It is a quote of the string, and
    a saved file writes it so again."""
    file.write_bytes(b's:="say \x7f0022hi\x7f0022 now"\r\n')
    assert not session.load(file)
    answer = await session.simplify("s")
    assert answer.node.value == 'say "hi" now'
    assert (await session.simplify("STRING?(s)")).text == "true"
    codes = await session.simplify("NAME_TO_CODES(s)")
    assert codes.text == "[115, 97, 121, 32, 34, 104, 105, 34, 32, 110, 111, 119]"
    assert written(session, file).splitlines()[0] == 's := "say \x7f0022hi\x7f0022 now"'
    session.load(file)
    assert (await session.simplify("s")).node.value == 'say "hi" now'


def test_a_quote_in_a_demonstrations_comment_is_read():
    text = ';Type \x7f0022a\x7f0022\r\nx\r\n"the \x7f0022b\x7f0022"\r\ny\r\n'
    assert script(text, Action.PLOT) == (
        Computed("x", 'Type "a"', Action.PLOT),
        Computed("y", 'the "b"', Action.PLOT),
    )


# -- settings in files -------------------------------------------------------


def test_a_settings_vector_applies_every_setting_in_it(session, file):
    file.write_bytes(
        b";\r\n[InputMode:=Word,Precision:=Approximate,PrecisionDigits:=10,"
        b"Notation:=Scienti~\r\nfic,NotationDigits:=8]\r\n"
    )
    assert not session.load(file)
    assert session.settings["Precision"] == "Approximate"
    assert session.settings["Notation"] == "Scientific"
    assert session.settings["NotationDigits"] == 8


def test_a_derive_setting_never_becomes_a_variable(session, file):
    """`DisplaySteps` is recognized and has no effect; `ScientificThreshold`, which
    Rederive lacks, is ignored and reported."""
    file.write_bytes(
        b"variableorder:=[y,x,z]\r\n\r\nDisplaySteps:=false\r\n\r\n"
        b"ScientificThreshold:=5\r\n"
    )
    assert str(session.load(file)) == "1 setting ignored"
    assert texts(session) == [
        "VariableOrder := [y, x, z]",
        "DisplaySteps := false",
        "ScientificThreshold := 5",
    ]
    assert session.order == ("y", "x", "z")
    assert not session.assignments
    assert not session.state.variables


def test_a_setting_value_that_is_not_one_of_its_choices_is_ignored(session, file):
    file.write_bytes(b"Angle:=Turn\r\n\r\nDisplaySteps:=maybe\r\n")
    assert str(session.load(file)) == "2 settings ignored"
    assert session.settings["Angle"] == "Radian"
    assert not session.assignments


def test_a_setting_name_in_another_case_with_no_value_is_a_variable(session, file):
    """`angle:=` is an empty declaration of a user variable: a setting line in another
    case spelling needs a value the setting takes."""
    file.write_bytes(b"angle:=\r\n\r\nbranch:=\r\n\r\nangle:=30\r\n")
    assert not session.load(file)
    assert texts(session) == ["angle :=", "branch :=", "angle := 30"]
    assert session.settings["Angle"] == "Radian"
    assert session.settings["Branch"] == "Principal"
    assert "angle" in session.assignments


def test_a_built_in_word_may_stand_as_a_setting_value(session, file):
    # `GRAD` is a function, but here only a word that is no value of `Angle`.
    file.write_bytes(b"Angle:=Grad\r\n")
    assert str(session.load(file)) == "1 setting ignored"
    assert texts(session) == ["Angle := Grad"]
    assert session.settings["Angle"] == "Radian"


def test_a_definition_of_a_built_in_is_refused_and_reported(session, file):
    """A file can't redefine a built-in; the line is kept as a string, reported by
    name, and the rest loads."""
    file.write_bytes(b"SORT(v):=v\r\n\r\nFIRST(v):=v SUB 1\r\n\r\nsort(v):=v\r\n")
    report = session.load(file)
    assert str(report) == "2 refused as built-in (SORT, FIRST)"
    assert texts(session) == ['"SORT(v):=v"', '"FIRST(v):=v SUB 1"', "sort(v) := v"]
    assert set(session.functions) == {"sort"}


async def test_a_utility_file_cannot_redefine_an_added_built_in(session, file):
    """Derive 3.14's EXP_INT.MTH defines `SI`, which is built in here."""
    file.write_bytes(
        b"SI(z):=INT(SIN(t_)/t_,t_,0,z)\r\n\r\nEN(n,z):=INT(#e^(-z*t_)/t_^n,t_,1,inf)\r\n"
    )
    assert str(session.load_utility(file)) == "1 refused as built-in (SI)"
    assert set(session.functions) == {"EN"}
    assert (await session.simplify("SI(inf)")).text == "pi/2"


async def test_an_undeclared_name_multiplies_a_single_argument(session, file):
    """The later definition of k leaves the product in g's body alone."""
    file.write_bytes(
        b"g(x):=k(x)+d\r\n\r\nk(x):=x^2\r\n\r\ng(2)\r\n\r\n"
        b'EXTR_DEC(a,s,r,h):=IF(DER_2ND(a,s,r,h)<0,"Maximum","Minimum")\r\n\r\n'
        b"AreaUnder(x^2,x,0,1)\r\n\r\nm:=3\r\n\r\nm(b+c)\r\n\r\n"
        b"#e^(2x(y+1)+y) - #e^(2 x y+2x+y)\r\n"
    )
    assert not session.load(file)
    assert texts(session)[3:5] == [
        'EXTR_DEC(a, s, r, h) := IF(DER_2ND(a, s, r, h) < 0, "Maximum", "Minimum")',
        "AreaUnder(x^2, x, 0, 1)",
    ]
    assert (await session.simplify("#3")).text == "d + 2*k"
    assert (await session.simplify("#5")).text == "AreaUnder(x^2, x, 0, 1)"
    assert (await session.simplify("#7")).text == "3*b + 3*c"
    assert (await session.simplify("#8")).text == "0"


def test_a_failed_definition_does_not_declare_a_function(session, file):
    file.write_text("k(x) := x +\nk(y+1)\n")
    assert session.load(file).strings == [1]
    assert texts(session)[1] == "k*(y + 1)"
    assert session.author("k(y+1)").text == "k*(y + 1)"


def test_a_radix_may_be_assigned_as_a_number(session, file):
    file.write_bytes(b"OutputBase:=16\r\n\r\nInputBase:=10\r\n")
    assert not session.load(file)
    assert session.settings["OutputBase"] == "Hexadecimal"
    assert session.settings["InputBase"] == "Decimal"


def test_the_input_base_of_a_file_reads_the_numbers_after_it(session, file):
    file.write_bytes(b"InputBase:=Binary\r\n\r\n[101,11]\r\n")
    session.load(file)
    numbers = session.entries[1].node.children
    assert [number.value for number in numbers] == ["5", "3"]


def test_a_case_mode_in_a_file_keeps_names_apart_after_it(session, file):
    file.write_bytes(
        b"InputMode:=Word\r\n\r\nCaseMode:=Sensitive\r\n\r\nRg:=R1+R2*RL/(R2+RL)\r\n\r\n"
        b"rg:=1\r\n"
    )
    assert not session.load(file)
    assert session.assignments.keys() == {"Rg", "rg"}


def test_a_line_that_does_not_parse_is_kept_as_a_string(session, file):
    """As in Derive, so that it can be corrected and entered again. It keeps its number
    and annotation, so references to the lines after it still mean them, and the rest of
    the file loads."""
    file.write_text('x^2+1\n\n;Simp(#1)\ny + "a" +\n\nz\n\n#3 + 1\n')
    report = session.load(file)
    assert texts(session) == ["x^2 + 1", "\"y + 'a' +\"", "z", "z + 1"]
    assert annotations(session) == ["User", "Simp(#1)", "User", "User"]
    assert str(report) == "1 line kept as strings (#2)"


def test_the_report_names_at_most_five_lines(session, file):
    file.write_text("x +\n" * 7)
    assert str(session.load(file)) == "7 lines kept as strings (#1, #2, #3, #4, #5, ...)"


def test_a_file_that_is_not_there_leaves_the_history_alone(session, file):
    session.author("x")
    with pytest.raises(FileNotFoundError):
        session.load(file.with_name("nothing.mth"))
    assert texts(session) == ["x"]
    assert session.file is None


def test_the_session_remembers_the_file_it_used(session, file):
    session.author("x")
    session.save(file)
    assert session.file == file


# -- merging -----------------------------------------------------------------


def test_merging_appends_and_carries_the_numbering_on(session, file):
    session.author("a")
    session.author("b")
    session.save(file)
    assert not session.merge(file)
    assert texts(session) == ["a", "b", "a", "b"]
    assert [entry.number for entry in session.entries] == [1, 2, 3, 4]


async def test_a_merged_annotation_names_the_entry_it_now_means(session, file):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    session.save(file)
    session.merge(file)
    # The file says Simp(#1); merged after two entries, that entry is #3.
    assert annotations(session) == ["User", "Simp(#1)", "User", "Simp(#3)"]


def test_a_reference_in_a_merged_file_names_an_entry_of_the_session(session, file):
    file.write_text("p\n#1 + 2\n")
    for text in ("a", "b", "c"):
        session.author(text)
    session.merge(file)
    assert texts(session) == ["a", "b", "c", "p", "a + 2"]


def test_a_reference_in_a_loaded_file_names_a_line_of_the_file(session, file):
    file.write_text("p\n#1 + 2\n")
    session.load(file)
    assert texts(session) == ["p", "p + 2"]


def test_a_reference_to_no_entry_keeps_its_line_a_string(session, file):
    """The second line would be #3 itself."""
    session.author("a")
    file.write_text("#1 + 1\n#3\n#9 + 1\np\n")
    report = session.merge(file)
    assert texts(session) == ["a", "a + 1", '"#3"', '"#9 + 1"', "p"]
    assert str(report) == "2 lines kept as strings (#3, #4)"


async def test_a_saved_line_holds_the_expression_its_reference_named(session, file):
    session.author("p")
    session.author("#1 + 2")
    session.save(file, 2, 2)
    session.load(file)
    assert texts(session) == ["p + 2"]


# -- clearing ----------------------------------------------------------------


def test_clearing_expressions_starts_the_numbering_again(session):
    session.author("a")
    session.author("b")
    session.clear_expressions()
    assert texts(session) == [] and session.selected is None
    session.author("c")
    assert [entry.number for entry in session.entries] == [1]


async def test_clearing_expressions_leaves_what_they_defined(session):
    """Per the manual, these are four separate commands, not levels of one."""
    session.author("v := 7")
    session.clear_expressions()
    session.author("v + 1")
    assert (await session.simplify("#1")).text == "8"


async def test_clearing_variables_leaves_the_expressions(session):
    session.author("v := 7")
    session.author("v + 1")
    session.clear_variables()
    assert texts(session) == ["v := 7", "v + 1"]
    assert (await session.simplify("#2")).text == "v + 1"


async def test_clearing_functions_takes_the_body_away(session):
    """The name is forgotten, so `F(3)` parses as a product, like any undefined name
    before a parenthesis, rather than as nine."""
    session.author("F(u) := u^2")
    session.author("F(3)")
    assert (await session.simplify("#2")).text == "9"
    session.clear_functions()
    session.author("F(3)")
    assert (await session.simplify("#4")).text == "3*f"


async def test_clearing_all_is_the_other_three_at_once(session):
    session.author("v := 7")
    session.author("F(u) := u^2")
    session.clear_all()
    assert texts(session) == []
    session.author("v + F(3)")
    assert (await session.simplify("#1")).text == "3*f + v"


# -- hidden definitions ------------------------------------------------------


def hidden(session):
    return [write_expression(tree) for tree in session.hidden()]


def round_trip(session, file):
    """The visible page and saved text both survive a load and another save."""
    saved = written(session, file)
    again = Session()
    assert not again.load(file)
    assert texts(again) == texts(session)
    assert written(again, file) == saved
    return again


async def test_a_call_before_a_later_redefinition(session, file):
    session.author("k(x) := x^2")
    session.author("g(x) := k(x) + d")
    session.author("k(x) := x^3")
    session.remove(1, 1)
    again = round_trip(session, file)
    assert file.read_text() == ";Hidden\nk(x) :=\n\ng(x) := k(x) + d\n\nk(x) := x^3\n"
    assert (await again.simplify("g(2)")).text == "d + 8"


async def test_a_hidden_function_leaves_an_earlier_variable_alone(session, file):
    session.author("y - 50 = c")
    session.author("y(x) := x^2")
    session.remove(2, 2)
    again = round_trip(session, file)
    assert file.read_text() == "y - 50 = c\n\n;Hidden\ny(x) := x^2\n"
    assert (await again.simplify("y(3)")).text == "9"


async def test_a_variable_then_a_call_of_a_hidden_function(session, file):
    session.author("y - 50 = c")
    session.author("y(x) := x^2")
    session.author("y(3)")
    session.remove(2, 2)
    session.settings.apply({"SaveAnnotation": "Omit"})
    again = round_trip(session, file)
    assert file.read_text() == (
        "y - 50 = c\n\n;Hidden\ny(x) :=\n\ny(3)\n\n;Hidden\ny(x) := x^2\n"
    )
    assert (await again.simplify("#2")).text == "9"


async def test_a_variable_declaration_ends_the_previous_function(session, file):
    for line in ("f(x) := x", "f :=", "f - 1", "f(x) := x^2", "f(3)", "f(x) := x^3"):
        session.author(line)
    session.remove(4, 4)
    again = round_trip(session, file)
    assert (await again.simplify("#4")).text == "27"


async def test_an_earlier_hidden_definition_calls_a_later_one(session, file):
    session.author("z(t, n := 2) := t^n")
    session.author("a(t) := z(t) + z(t + 1)")
    session.remove(1, 2)
    again = round_trip(session, file)
    assert file.read_text() == (
        ";Hidden\nz(t, n) :=\n\n;Hidden\na(t) := z(t) + z(t + 1)\n\n"
        ";Hidden\nz(t, n := 2) := t^n\n"
    )
    assert (await again.simplify("a(2)")).text == "13"


async def test_a_removed_definition_is_saved_hidden_and_made_without_an_entry(
    session, file
):
    """Removing a line leaves what it defined in effect, as in Derive 6, so a save
    writes that definition too, after the entries; read back, it is made without being
    shown, and the entry that calls it reads as a call."""
    session.author("f(x) := x^2")
    session.author("f(3)")
    session.remove(1, 1)
    assert written(session, file) == (
        ";Hidden\nf(x) :=\n\nf(3)\n\n;Hidden\nf(x) := x^2\n"
    )
    other = Session()
    assert not other.load(file)
    assert texts(other) == ["f(3)"]
    assert (await other.simplify("#1")).text == "9"


def test_a_definition_an_entry_makes_is_not_saved_again(session, file):
    session.author("f(x) := x^2")
    session.author("v := 7")
    session.author("y :epsilon Integer")
    assert written(session, file) == "f(x) := x^2\n\nv := 7\n\ny :epsilon Integer\n"


def test_a_hidden_definition_is_written_whatever_the_annotation_option(session, file):
    session.author("v := 7")
    session.author("v")
    session.remove(1, 1)
    session.settings.apply({"SaveAnnotation": "Omit"})
    assert written(session, file) == "v\n\n;Hidden\nv := 7\n"


async def test_an_overridden_definition_removed_is_saved_as_it_is_in_effect(
    session, file
):
    """The later line's definition is in effect, and the hidden one comes after the
    line that would otherwise override it on reading."""
    session.author("f(x) := x^2")
    session.author("f(x) := x^3")
    session.author("f(2)")
    session.remove(2, 2)
    assert written(session, file) == "f(x) := x^2\n\nf(2)\n\n;Hidden\nf(x) := x^3\n"
    other = Session()
    other.load(file)
    assert (await other.simplify("#2")).text == "8"


def test_a_definition_brought_back_by_unremove_is_no_longer_hidden(session):
    session.author("f(x) := x^2")
    session.remove(1, 1)
    assert hidden(session) == ["f(x) := x^2"]
    session.unremove()
    assert hidden(session) == []


def test_clearing_the_expressions_hides_every_definition(session, file):
    session.author("v := 7")
    session.clear_expressions()
    session.author("v")
    assert written(session, file) == "v\n\n;Hidden\nv := 7\n"


def test_the_librarys_definitions_and_a_variable_without_a_value_are_not_hidden(
    session, tmp_path
):
    """A worksheet's state holds copies of the utility functions it used, which every
    session has anyway, and `x :=` holds nothing."""
    utility = tmp_path / "lib.mth"
    utility.write_text(f"{library.text('NEWTON')}\n\nx :=\n\nCUBE(t) := t^3\n")
    session.load_utility(utility)
    assert hidden(session) == ["CUBE(t) := t^3"]


def test_a_library_function_with_its_parameters_renamed_is_not_hidden(
    session, tmp_path
):
    """SolvePlus.dfw's state holds NEWTON with `a` for the library's `x0`."""
    utility = tmp_path / "lib.mth"
    utility.write_text("NEWTON(u, x, a, n) := ITERATES(x - u/DIF(u, x), x, a, n)\n")
    session.load_utility(utility)
    assert hidden(session) == []
    assert session.clear_hidden() == 0


def test_a_renaming_that_would_capture_a_name_is_another_definition(
    session, tmp_path
):
    """Renamed `x0`, the parameter `a` would become the name `x0` the body uses, but
    this NEWTON iterates from that variable, whatever its fourth argument."""
    utility = tmp_path / "lib.mth"
    text = "NEWTON(u, x, a, n) := ITERATES(x - u/DIF(u, x), x, x0, n)"
    utility.write_text(f"{text}\n")
    session.load_utility(utility)
    assert hidden(session) == [text]
    assert session.clear_hidden() == 1


def test_a_redefinition_of_a_library_function_is_hidden(session, tmp_path):
    utility = tmp_path / "lib.mth"
    utility.write_text("NEWTON(u, x, x0, n) := u\n")
    session.load_utility(utility)
    assert hidden(session) == ["NEWTON(u, x, x0, n) := u"]


async def test_a_domain_declaration_is_saved_hidden(session, file):
    session.author("x :epsilon Real (0, inf)")
    session.author("SQRT(x^2)")
    session.remove(1, 1)
    assert written(session, file) == (
        "SQRT(x^2)\n\n;Hidden\nx :epsilon Real (0, inf)\n"
    )
    other = Session()
    other.load(file)
    assert texts(other) == ["SQRT(x^2)"]
    assert other.declared_interval("x") == "Positive"
    assert (await other.simplify("#1")).text == "x"


def test_a_value_hidden_goes_with_the_domain_declared_after_it(session, file):
    """Read back, the value alone would take away the domain."""
    session.author("x :epsilon Integer")
    session.author("x := 5")
    session.author("x :epsilon Integer")
    session.remove(2, 2)
    assert hidden(session) == ["x := 5", "x :epsilon Integer"]


async def test_what_a_load_line_loaded_is_not_hidden(session, tmp_path, file):
    """The line loads the file again when it is read; once it is removed, what it
    loaded is hidden."""
    (tmp_path / "lib.mth").write_text("CUBE(t) := t^3\n\nk := 11\n")
    session.author('LOAD("lib")')
    session.author("CUBE(k)")
    assert written(session, file) == 'LOAD("lib")\n\nCUBE(k)\n'
    session.remove(1, 1)
    assert hidden(session) == ["CUBE(t) := t^3", "k := 11"]


def test_a_block_and_the_other_formats_are_saved_without_hidden_definitions(
    session, tmp_path, file
):
    session.author("f(x) := x^2")
    session.author("f(3)")
    session.remove(1, 1)
    assert written(session, file, 2, 2) == "f(3)\n"
    assert "x^2" not in markdown(session, tmp_path / "work.md")
    python = next(each for each in LANGUAGES if each.word == "Python")
    session.save_source(tmp_path / "work.py", python)
    assert (tmp_path / "work.py").read_text() == "f(3)\n"


def test_a_shared_link_holds_the_hidden_definitions(session):
    session.author("v := 7")
    session.author("v")
    session.remove(1, 1)
    assert session.written() == "v\n\n;Hidden\nv := 7\n"


async def test_a_worksheets_hidden_functions_survive_a_save(session, tmp_path, file):
    """A Derive 6 worksheet's functions defined and then deleted from the page, as
    SolvePlus.dfw's are, are in its state block, with the utility functions they use.
    Saved as a math file and read back, they work as they did."""
    sheet = Sheet(
        state=[
            "DESCENT(u, v, v0, n):=ITERATES(v - u, v, v0, n)",
            library.text("NEWTON"),
            "SQUARES(a, b):=a^2 + b^2",
        ]
    )
    sheet.expression("SQUARES(3, 4)").write(tmp_path / "plus.dfw")
    session.load(tmp_path / "plus.dfw")
    assert written(session, file) == (
        ";Hidden\nSQUARES(a, b) :=\n\nSQUARES(3, 4)\n\n"
        ";Hidden\nDESCENT(u, v, v0, n) := ITERATES(v - u, v, v0, n)\n\n"
        ";Hidden\nSQUARES(a, b) := a^2 + b^2\n"
    )
    other = Session()
    assert not other.load(file)
    assert texts(other) == ["SQUARES(3, 4)"]
    assert (await other.simplify("#1")).text == "25"
    assert hidden(other) == hidden(session)


def test_hidden_definitions_are_saved_by_name_so_a_save_read_back_saves_the_same(
    session, tmp_path
):
    session.author("z := 3")
    session.author("f(x) := x^2")
    session.author("B(t) := t + 1")
    session.author("a := 1")
    session.author("f(z)")
    session.remove(1, 4)
    saved = written(session, tmp_path / "first.mth")
    assert saved == (
        ";Hidden\nf(x) :=\n\nf(z)\n\n;Hidden\na := 1\n\n;Hidden\nB(t) := t + 1\n\n"
        ";Hidden\nf(x) := x^2\n\n;Hidden\nz := 3\n"
    )
    other = Session()
    assert not other.load(tmp_path / "first.mth")
    assert written(other, tmp_path / "second.mth") == saved


def test_a_worksheet_saved_read_back_and_saved_again_is_the_same(session, tmp_path):
    """As in SolvePlus.dfw, the page defines `f2` with `0.1` and the state, which is
    last in force, with `1/10`, so that `f2` is hidden. The state defines it last;
    read back, the page's line defines it first."""
    sheet = Sheet(
        state=[
            "SQUARES(a, b):=a^2 + b^2",
            "DESCENT(u, v, v0, n):=ITERATES(v - u, v, v0, n)",
            "NEWTON(u, x, a, n):=ITERATES(x - u/DIF(u, x), x, a, n)",
            "f2(x):=x - 1/10",
        ]
    )
    sheet.expression("f2(x):=x - 0.1").expression("SQUARES(3, 4)")
    sheet.write(tmp_path / "plus.dfw")
    session.load(tmp_path / "plus.dfw")
    saved = written(session, tmp_path / "first.mth")
    assert saved == (
        "f2(x) := x - 0.1\n\n;Hidden\nSQUARES(a, b) :=\n\nSQUARES(3, 4)\n\n"
        ";Hidden\nDESCENT(u, v, v0, n) := ITERATES(v - u, v, v0, n)\n\n"
        ";Hidden\nf2(x) := x - 1/10\n\n"
        ";Hidden\nSQUARES(a, b) := a^2 + b^2\n"
    )
    other = Session()
    assert not other.load(tmp_path / "first.mth")
    assert written(other, tmp_path / "second.mth") == saved


async def test_merging_makes_the_hidden_definitions_without_showing_them(
    session, file
):
    session.author("f(x) := x^2")
    session.author("f(3)")
    session.remove(1, 1)
    session.save(file)
    other = Session()
    other.author("a")
    assert not other.merge(file)
    assert texts(other) == ["a", "f(3)"]
    assert (await other.simplify("#2")).text == "9"


async def test_a_utility_file_takes_hidden_definitions_like_any_other(session, file):
    file.write_text("x\n\n;Hidden\nCUBE(t) := t^3\n")
    assert not session.load_utility(file)
    assert texts(session) == []
    assert (await session.simplify("CUBE(2)")).text == "8"


def test_a_line_annotated_hidden_that_defines_nothing_is_an_entry(session, file):
    """The user may annotate an expression so."""
    file.write_text(";Hidden\nx + 1\n")
    session.load(file)
    assert texts(session) == ["x + 1"]


def test_a_hidden_definition_that_does_not_read_is_reported(session, file):
    file.write_text("x\n\n;Hidden\nSQ(t) := t^\n")
    assert str(session.load(file)) == "1 definition not restored (SQ)"
    assert texts(session) == ["x"]


async def test_names_and_parameters_of_every_kind_read_back(session, file):
    """A file is read in Word input mode, where every name reads whole."""
    session.settings.apply({"InputMode": "Word"})
    session.author('GRADIENT(u, "s", k := 3) := u + k')
    session.author("VECTORED v := v")
    session.author("area := 2")
    session.author("z")
    session.remove(1, 3)
    assert written(session, file) == (
        "z\n\n;Hidden\narea := 2\n\n"
        ';Hidden\nGRADIENT(u, "s", k := 3) := u + k\n\n'
        ";Hidden\nVECTORED v := v\n"
    )
    other = Session()
    other.load(file)
    assert hidden(other) == hidden(session)
    assert (await other.simplify('GRADIENT(1, "s")')).text == "4"
    assert (await other.simplify("VECTORED(1, 2)")).text == "[1, 2]"


async def test_clearing_hidden_definitions_forgets_what_no_entry_makes(session):
    session.author("g(x) := x + 1")
    session.author("v := 7")
    session.author("w := 1")
    session.remove(1, 2)
    assert session.clear_hidden() == 2
    assert hidden(session) == []
    assert texts(session) == ["w := 1"]
    assert (await session.simplify("g(1) + v + w")).text == "g + v + 1"


async def test_clearing_hidden_definitions_puts_back_the_one_the_page_shows(session):
    """The page's line defines `f` as it is drawn again, as reading a save of the page
    would."""
    session.author("f(x) := x^2")
    session.author("f(x) := x^3")
    session.remove(2, 2)
    session.clear_hidden()
    assert hidden(session) == []
    assert (await session.simplify("f(2)")).text == "4"


async def test_clearing_hidden_definitions_gives_a_library_function_back(
    session, tmp_path
):
    utility = tmp_path / "lib.mth"
    utility.write_text("NEWTON(u, x, x0, n) := 0\n")
    session.load_utility(utility)
    session.clear_hidden()
    assert "NEWTON" not in session.functions
    answer = await session.simplify("NEWTON(x^2 - 2, x, 1, 1)")
    assert answer.text == "[1, 3/2]"


def test_after_clearing_hidden_definitions_the_session_is_its_save_read_back(
    session, file
):
    session.author("f(x) := x^2")
    session.author("f(x) := x^3")
    session.author("u := 1")
    session.author("y :epsilon Integer")
    session.remove(2, 3)
    session.clear_hidden()
    session.save(file)
    other = Session()
    other.load(file)
    assert hidden(other) == []
    assert session.function_definition("f") == other.function_definition("f")
    assert session.assignments == other.assignments == {}
    assert session.domains.keys() == other.domains.keys() == {"y"}

# -- loading a utility file --------------------------------------------------


async def test_a_utility_file_defines_without_being_displayed(session, file):
    file.write_text("CUBE(t) := t^3\n\nk := 11\n")
    assert not session.load_utility(file)
    assert texts(session) == []
    session.author("CUBE(k)")
    assert (await session.simplify("#1")).text == "1331"


def test_a_utility_file_does_not_become_the_session_file(session, file):
    """It is a library, not the worksheet, so the status line keeps naming the open
    worksheet."""
    session.author("x")
    session.save(file)
    other = file.with_name("lib.mth")
    other.write_text("CUBE(t) := t^3\n")
    session.load_utility(other)
    assert session.file == file


def test_a_utility_line_that_does_not_parse_is_reported_by_its_name(session, file):
    file.write_text("CUBE(t) := t^3\n\ny +\n\nSQ(t) := t^\n")
    assert str(session.load_utility(file)) == "2 lines not readable (SQ)"


async def test_a_utility_files_names_are_read_whole(session, file):
    """A library is always read in Word input mode.

    The session here is in Character mode, where `ab` is `a*b`, but in the file `ab` is
    one variable. This is what makes SOLVE.MTH's `xk` a variable rather than a product.
    """
    file.write_text("SECOND(ab, cd) := cd - ab\n")
    assert not session.load_utility(file)
    assert (await session.simplify("SECOND(2, 5)")).text == "3"


async def test_loading_a_utility_file_leaves_the_input_mode_alone(session, file):
    """Word mode applies only while reading the file; the session's setting is kept."""
    file.write_text("CUBE(t) := t^3\n")
    session.load_utility(file)
    assert (await session.simplify("ab")).text == "a*b"


# -- loading a data file -----------------------------------------------------


def test_each_block_of_a_data_file_is_one_matrix(session, file):
    file.write_text("1 2 3\n4 5 6\n\n7 8\n9 10\n")
    assert session.load_data(file) == 0
    assert texts(session) == ["[[1, 2, 3], [4, 5, 6]]", "[[7, 8], [9, 10]]"]


def test_a_block_of_one_line_is_a_vector(session, file):
    """As in the original, rather than a one-row matrix."""
    file.write_text("1 2 3\n")
    session.load_data(file)
    assert texts(session) == ["[1, 2, 3]"]


def test_a_data_file_appends_to_what_is_already_there(session, file):
    file.write_text("1 2\n")
    session.author("z")
    session.load_data(file)
    assert texts(session) == ["z", "[1, 2]"]


def test_numbers_may_be_parted_by_spaces_or_commas_or_both(session, file):
    file.write_text("1, 2 3 ,4\n")
    session.load_data(file)
    assert texts(session) == ["[1, 2, 3, 4]"]


def test_an_exponent_becomes_the_power_it_means(session, file):
    """Derive's syntax has no exponent notation, so `-2.325E-7` is written as a power of
    ten."""
    file.write_text("-2.325E-7 1.5D3 4.5\n")
    session.load_data(file)
    assert texts(session) == ["[-2.325*10^-7, 1.5*10^3, 4.5]"]


def test_a_block_that_is_not_numbers_is_left_out_and_counted(session, file):
    file.write_text("1 2\n\nx y\n\n3 4\n")
    assert session.load_data(file) == 1
    assert texts(session) == ["[1, 2]", "[3, 4]"]


# -- the state file ----------------------------------------------------------


def test_a_state_file_is_the_settings_as_assignments(session, file):
    session.settings.apply({"Notation": "Mixed", "PrecisionDigits": 12})
    session.save_state(file)
    lines = file.read_text().splitlines()
    assert "Notation := Mixed" in lines
    assert "PrecisionDigits := 12" in lines


def test_a_state_file_reads_back_as_the_settings_that_wrote_it(session, file):
    session.settings.apply({"Notation": "Mixed", "TimesOperator": "Asterisk"})
    session.save_state(file)
    other = Session()
    assert other.load_state(file) == 0
    assert other.settings["Notation"] == "Mixed"
    assert other.settings["TimesOperator"] == "Asterisk"


def test_a_state_file_holds_decimal_numerals_whatever_the_radix(session, file):
    """The file may be read by a session with any radix, so it can't use the base it
    selects."""
    session.settings.apply({"OutputBase": 16, "SaveLength": 60})
    session.save_state(file)
    assert "SaveLength := 60" in file.read_text().splitlines()


def test_a_state_file_leaves_the_history_and_the_file_alone(session, file):
    session.author("x")
    session.save(file)
    session.save_state(file.with_name("state.ini"))
    assert texts(session) == ["x"] and session.file == file


def test_a_line_of_a_state_file_that_sets_nothing_is_counted(session, file):
    file.write_text("Notation := Mixed\nNoSuchThing := 3\nNotation := Nonsense\n")
    assert session.load_state(file) == 2
    assert session.settings["Notation"] == "Mixed"


# -- the menus ---------------------------------------------------------------


async def test_transfer_lists_the_commands_the_original_lists(app):
    """Word for word: Derive lists `Load Save Merge Clear Demo Print`."""
    async with app.run_test() as pilot:
        await pilot.press("t")
        assert band(app) == [" TRANSFER: Load Save Merge Clear Demo Print"]
        assert highlighted(app) == "Load"
        await pilot.press("l")
        assert band(app) == [" TRANSFER LOAD: Derive State daTa Utility"]
        await pilot.press("escape", "c")
        assert band(app) == [
            " TRANSFER CLEAR: All Expressions Functions Hidden Variables"
        ]


async def test_the_save_targets_are_languages_of_this_century(app):
    """The original's targets are Basic, C, Fortran and Pascal, updated here.

    Each word must still have its own mnemonic letter.
    """
    async with app.run_test() as pilot:
        await pilot.press("t", "s")
        assert band(app) == [" TRANSFER SAVE: Derive C Python Julia Markdown Options State"]
        letters = [mnemonic(word) for word in menus.TRANSFER_SAVE.words]
        assert len(set(letters)) == len(letters)


# -- the save options dialog -------------------------------------------------


async def test_the_save_options_are_the_original_s_three_and_the_state(app):
    """The fourth is Derive 6's "Save State Variables": the settings, saved first."""
    async with app.run_test() as pilot:
        await pilot.press("t", "s", "o")
        assert band(app) == [
            " TRANSFER SAVE OPTIONS: Range: All Some  Annotation:(Save)Omit  Length: 79",
            "                        State: Save(Omit)",
        ]
        assert message(app) == "Select save range"
        await pilot.press("tab")
        assert message(app) == "Select annotation mode"
        await pilot.press("tab")
        assert message(app) == "Enter line length"
        await pilot.press("tab")
        assert message(app) == "Select whether the settings are saved"


async def test_the_save_options_leave_their_own_menu_up(app):
    """They configure the next save, so, as in the original, the save menu stays up,
    unlike after an Options dialog."""
    async with app.run_test() as pilot:
        await pilot.press("t", "s", "o", "s", "enter")
        assert app.settings["SaveRange"] == "Some"
        assert band(app)[0].startswith(" TRANSFER SAVE:")
        # Nothing is recorded in the worksheet: these are not system settings.
        assert entries(app) == []


# -- saving through the app --------------------------------------------------


async def test_saving_asks_for_a_name_and_writes_the_file(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2+1", "enter")
        await pilot.press("t", "s", "d")
        assert prompt(app) == ("TRANSFER SAVE DERIVE file:", "")
        assert message(app) == "Enter filename (TAB completes, opens the list)"
        await pilot.press(*file.name, "enter")
        assert file.read_text() == "x^2 + 1\n"
        assert message(app) == "Enter option"
        # The command ran, so the menus return to the top.
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_save_says_how_many_hidden_definitions_it_wrote(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", *"f(x):=x^2", "enter")
        await pilot.press("a", *"v:=7", "enter")
        await pilot.press("a", *"f(3)", "enter")
        app.session.remove(1, 2)
        await pilot.press("t", "s", "d", *file.name, "enter")
        assert message(app) == "Saved 1 expression and 2 hidden definitions"


async def test_the_status_line_names_the_file_the_session_is_on(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "s", "d", *file.name, "enter")
        status = text_of(app.query_one("#status")).plain
        assert "work.mth" in status
        # Shown beside the annotation, not instead of it.
        assert annotation(app) == "User"


async def test_the_file_last_used_is_offered_back(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "s", "d", *file.name, "enter")
        await pilot.press("t", "s", "d")
        assert prompt(app) == ("TRANSFER SAVE DERIVE file:", file.name)
        # The offered name is selected, so typing replaces it.
        await pilot.press("q")
        assert prompt(app)[1] == "q"


async def test_the_history_keys_walk_without_touching_the_name(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("a", *"y", "enter")
        await pilot.press("t", "s", "d", *file.name, "enter")
        await pilot.press("t", "s", "d")
        await pilot.press("up")
        # The highlight moves as under any prompt, but a file name is not a label, so
        # the line is unchanged.
        assert highlighted_expression(app) == "x"
        assert prompt(app) == ("TRANSFER SAVE DERIVE file:", file.name)


async def test_a_history_with_nothing_in_it_is_not_written(app):
    async with app.run_test() as pilot:
        beeps = []
        app.bell = lambda: beeps.append("beep")
        await pilot.press("t", "s", "d")
        assert beeps == ["beep"]
        assert band(app)[0].startswith(" TRANSFER SAVE:")


async def test_a_page_with_only_hidden_definitions_is_written(app, tmp_path, file):
    """A utility file's definitions are made without entries; a save writes them
    alone, and reading it back makes them again."""
    (tmp_path / "lib.mth").write_text("CUBE(t) := t^3\n\nk := 11\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "u", *"lib.mth", "enter")
        assert entries(app) == []
        await pilot.press("t", "s", "d", *file.name, "enter")
        assert message(app) == "Saved 2 hidden definitions"
    assert file.read_text() == ";Hidden\nCUBE(t) := t^3\n\n;Hidden\nk := 11\n"
    other = Session()
    assert not other.load(file)
    assert texts(other) == []
    assert (await other.simplify("CUBE(k)")).text == "1331"


async def test_the_some_range_asks_which_block_before_the_name(app, file):
    async with app.run_test() as pilot:
        for text in ("a", "b", "c"):
            await pilot.press("a", *text, "enter")
        await pilot.press("t", "s", "o", "s", "enter")
        await pilot.press("d")
        # The whole history is offered, and the two fields keep their columns.
        assert band(app) == [" TRANSFER SAVE DERIVE: Start: 1      End: 3"]
        assert message(app) == "Enter label number"
        await pilot.press("2", "tab", "3", "enter")
        assert prompt(app)[0] == "TRANSFER SAVE DERIVE file:"
        await pilot.press(*file.name, "enter")
        assert file.read_text() == "b\n\nc\n"


# -- loading and merging through the app -------------------------------------


async def test_loading_replaces_what_is_on_screen(app, file):
    file.write_text("a\n\nb\n")
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "l", "d")
        assert prompt(app) == ("TRANSFER LOAD DERIVE file:", "")
        assert message(app) == "Enter filename (TAB completes, opens the list)"
        await pilot.press(*file.name, "enter")
        assert entries(app) == ["a", "b"]
        assert message(app) == "Enter option"


async def test_ctrl_enter_simplifies_every_expression_it_reads(app, file):
    file.write_text("2+3\n\n4 5\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d", *file.name)
        await pilot.press("ctrl+j")
        assert entries(app) == ["2 + 3", "4*5", "5", "20"]
        assert message(app).startswith("Compute time:")


async def test_merging_adds_to_what_is_on_screen(app, file):
    file.write_text("a\n\nb\n")
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "m")
        assert prompt(app)[0] == "TRANSFER MERGE file:"
        await pilot.press(*file.name, "enter")
        assert entries(app) == ["z", "a", "b"]


async def test_a_name_that_is_nothing_leaves_the_line_up_to_be_corrected(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "l", "d")
        await pilot.press(*"nothing.mth", "enter")
        assert message(app) == "File not found"
        assert prompt(app)[1].endswith("nothing.mth")
        assert entries(app) == ["z"]
        # Esc returns to the menu the command was chosen from.
        await pilot.press("escape")
        assert band(app)[0].startswith(" TRANSFER LOAD:")


async def test_a_file_with_a_line_that_will_not_parse_says_how_many(app, file):
    file.write_text("x^2+1\n\ny +\n\nz\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d", *file.name, "enter")
        assert entries(app) == ["x^2 + 1", '"y +"', "z"]
        assert message(app) == "1 line kept as strings (#2)"


async def test_loading_a_utility_file_shows_nothing_and_defines_everything(app, file):
    file.write_text("CUBE(t) := t^3\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "u")
        assert prompt(app) == ("TRANSFER LOAD UTILITY file:", "")
        await pilot.press(*file.name, "enter")
        assert entries(app) == []
        await pilot.press("a", *"CUBE(2)", "enter")
        await pilot.press("s", "enter")
        assert entries(app)[-1] == "8"


async def test_loading_a_data_file_puts_its_matrices_on_screen(app, tmp_path):
    numbers = tmp_path / "grid.dat"
    numbers.write_text("1 2\n3 4\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "t")
        assert prompt(app) == ("TRANSFER LOAD DATA file:", "")
        await pilot.press(*numbers.name, "enter")
        assert entries(app) == ["[[1, 2], [3, 4]]"]


async def test_a_name_with_no_extension_gets_the_one_its_command_reads(app, tmp_path):
    """As in the original, the extension (MTH, DAT or DMO) depends on the command."""
    (tmp_path / "grid.dat").write_text("1 2\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "t", *"grid", "enter")
        assert entries(app) == ["[1, 2]"]


# -- completing a name on the line -------------------------------------------


async def test_parent_row_lists_siblings_even_from_an_empty_directory(app):
    Path("math/notes").mkdir(parents=True)
    Path("math/one").mkdir()
    async with app.run_test() as pilot:
        await pilot.press(*"tldmath/n", "tab")
        assert completions(app) == [".."]
        assert "No matching files" in message(app)
        await pilot.press("up", "enter")
        assert prompt(app)[1] == "math/"
        assert completions(app) == ["..", "notes/", "one/"]
        await pilot.press("up", "enter")
        assert prompt(app)[1] == ""
        assert completions(app) == ["..", "math/"]
        await pilot.press("up", "enter")
        assert prompt(app)[1] == "../"


async def test_tab_on_the_offered_file_browses_its_directory(app):
    Path("math").mkdir()
    Path("math/one.mth").write_text("x\n")
    Path("math/two.mth").write_text("y\n")
    async with app.run_test() as pilot:
        await pilot.press(*"tldmath/one", "enter", *"tld", "tab")
        assert completions(app) == ["..", "one.mth", "two.mth"]
        assert chosen(app) == "one.mth"
        await pilot.press("down", "enter", "enter")
        assert entries(app) == ["y"]
        # Typing after Tab replaces the offered basename, keeping its directory.
        await pilot.press(*"tld", "tab", "o")
        assert prompt(app)[1] == "math/o"
        assert completions(app) == ["one.mth"]


async def test_going_above_home_shows_its_parent(app, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    async with app.run_test() as pilot:
        await pilot.press(*"tld~", "tab", "up", "enter")
        assert prompt(app)[1] == tmp_path.as_posix() + "/"
        assert completions(app) == ["..", "home/"]


@pytest.mark.parametrize("prefix,key", [("", "W"), ("Wx", "backspace")])
async def test_tab_waits_for_the_edit_sent_with_it(app, prefix, key):
    """Insertion and deletion take different routes through Textual."""
    Path("Demos").mkdir()
    Path("Worksheets").mkdir()
    async with app.run_test() as pilot:
        await pilot.press(*"tld", "tab", *prefix)
        app.post_message(events.Key(key, "W" if key == "W" else None))
        app.post_message(events.Key("tab", "\t"))
        await pilot.pause()
        assert prompt(app)[1] == "Worksheets/"


async def test_down_sent_with_tab_moves_in_the_list(app, file):
    file.touch()
    async with app.run_test() as pilot:
        await pilot.press(*"tld")
        app.post_message(events.Key("tab", "\t"))
        app.post_message(events.Key("down", None))
        await pilot.pause()
        assert chosen(app) == file.name


async def test_enter_without_a_choice_keeps_the_typed_save_name(app):
    """A previously loaded file can be replaced without a question."""
    Path("workbook.mth").write_text("x\n")
    Path("worksheet.mth").write_text("y\n")
    async with app.run_test() as pilot:
        await pilot.press(*"tldworkbook", "enter", *"tldworksheet", "enter")
        await pilot.press(*"tsdwork", "tab", "enter", "enter")
        assert Path("workbook.mth").read_text() == "x\n"
        assert Path("work.mth").read_text() == "y\n"


async def test_an_unknown_home_directory_leaves_the_name_editable(app, monkeypatch):
    def unknown(path):
        if str(path).startswith("~"):
            raise RuntimeError("Could not determine home directory")
        return path

    monkeypatch.setattr(Path, "expanduser", unknown)
    async with app.run_test() as pilot:
        await pilot.press(*"tld~unknown/", "tab")
        assert "No matching files" in message(app)
        await pilot.press("escape", "enter")
        assert prompt(app)[1] == "~unknown/"
        assert message(app) == "File not found"


async def test_tab_completes_the_name_and_the_file_reads(app, file):
    file.write_text("a\n\nb\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"wo", "tab")
        assert prompt(app)[1] == file.name
        await pilot.press("enter")
        assert entries(app) == ["a", "b"]


async def test_tab_writes_out_what_the_names_share_and_opens_the_list(app, tmp_path):
    """The line is extended to the common prefix, and the list shows the candidates."""
    for name in ("workbook.mth", "worksheet.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"w", "tab")
        assert prompt(app)[1] == "work"
        assert completions(app) == ["workbook.mth", "worksheet.mth"]
        # Opening the list selects nothing.
        assert chosen(app) is None


async def test_the_list_says_which_directory_it_is_showing(app, tmp_path):
    for name in ("alpha.mth", "beta.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*f"{tmp_path}/", "tab")
        where, _, count = listing_title(app).rpartition(" - ")
        assert count == "3"
        # A directory too long for the border is truncated from the left, keeping the
        # informative end.
        assert f"{tmp_path}/".endswith(where.removeprefix("..."))


async def test_tab_with_the_list_up_steps_through_it(app, tmp_path):
    for name in ("workbook.mth", "worksheet.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"work", "tab")
        assert chosen(app) is None
        await pilot.press("tab")
        assert (chosen(app), prompt(app)[1]) == ("workbook.mth", "workbook.mth")
        await pilot.press("tab")
        assert (chosen(app), prompt(app)[1]) == ("worksheet.mth", "worksheet.mth")
        # The list wraps around.
        await pilot.press("tab")
        assert chosen(app) == "workbook.mth"


async def test_shift_tab_steps_back_through_the_list(app, tmp_path):
    """Unlike the original's completion, overshooting takes one press to undo."""
    for name in ("alpha.mth", "beta.mth", "gamma.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab", "tab", "tab", "tab")
        assert chosen(app) == "gamma.mth"
        await pilot.press("shift+tab")
        assert (chosen(app), prompt(app)[1]) == ("beta.mth", "beta.mth")
        await pilot.press("shift+tab")
        assert chosen(app) == "alpha.mth"
        # It wraps backwards too.
        await pilot.press("shift+tab")
        assert chosen(app) == "gamma.mth"


async def test_the_arrows_walk_the_list_the_same_way(app, tmp_path):
    for name in ("alpha.mth", "beta.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab", "down")
        assert chosen(app) == "alpha.mth"
        await pilot.press("down")
        assert chosen(app) == "beta.mth"
        await pilot.press("up")
        assert chosen(app) == "alpha.mth"


async def test_the_arrows_still_walk_the_history_with_no_list_up(app, tmp_path):
    """Up and Down move in the list only while it is shown."""
    (tmp_path / "work.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("a", *"y", "enter")
        await pilot.press("t", "l", "d")
        assert completions(app) is None
        await pilot.press("up")
        assert highlighted_expression(app) == "x"


async def test_enter_goes_into_a_directory_and_the_list_follows(app, tmp_path):
    """Completing a directory lists its contents for the next choice."""
    (tmp_path / "utility").mkdir()
    (tmp_path / "utility" / "trig.mth").touch()
    (tmp_path / "utility" / "vector.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*f"{tmp_path}/uti", "tab")
        # A single match, so Tab takes it and lists its contents.
        assert prompt(app)[1] == f"{tmp_path}/utility/"
        assert completions(app) == ["..", "trig.mth", "vector.mth"]
        await pilot.press("down", "enter")
        assert prompt(app)[1] == f"{tmp_path}/utility/trig.mth"
        # Choosing a file closes the list without reading the file.
        assert completions(app) is None
        assert app.session.file is None
        await pilot.press("enter")
        assert app.session.file == tmp_path / "utility" / "trig.mth"


async def test_enter_on_a_directory_in_the_list_opens_it(app, tmp_path):
    (tmp_path / "math").mkdir()
    (tmp_path / "math" / "algebra").mkdir()
    (tmp_path / "math" / "algebra" / "groups.mth").touch()
    (tmp_path / "notes.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab")
        assert completions(app) == ["..", "math/", "notes.mth"]
        await pilot.press("down", "enter")
        assert completions(app) == ["..", "algebra/"]
        await pilot.press("down", "enter")
        assert completions(app) == ["..", "groups.mth"]
        assert prompt(app)[1] == "math/algebra/"


async def test_typing_narrows_the_list_without_taking_the_line(app, tmp_path):
    """The list filters as you type, and typed text is never overwritten."""
    for name in ("alpha.mth", "beta.mth", "berry.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab")
        assert completions(app) == ["..", "alpha.mth", "berry.mth", "beta.mth"]
        await pilot.press("b")
        assert completions(app) == ["berry.mth", "beta.mth"]
        assert prompt(app)[1] == "b"
        await pilot.press("e", "t")
        assert completions(app) == ["beta.mth"]
        assert prompt(app)[1] == "bet"


async def test_backspacing_opens_the_list_back_out(app, tmp_path):
    """Backspacing over a separator walks back up the tree."""
    (tmp_path / "utility").mkdir()
    (tmp_path / "utility" / "trig.mth").touch()
    (tmp_path / "work.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"uti", "tab")
        assert completions(app) == ["..", "trig.mth"]
        await pilot.press("backspace")
        assert completions(app) == ["utility/"]
        await pilot.press(*["backspace"] * 7)
        assert prompt(app)[1] == ""
        assert completions(app) == ["..", "utility/", "work.mth"]


async def test_the_list_recovers_when_a_typo_is_corrected(app, tmp_path):
    for name in ("alpha.mth", "beta.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab")
        assert completions(app) == ["..", "alpha.mth", "beta.mth"]
        await pilot.press("z")
        assert completions(app) == []
        assert "No matching files" in message(app)
        await pilot.press("backspace")
        assert completions(app) == ["..", "alpha.mth", "beta.mth"]


async def test_one_name_and_no_other_is_taken_with_no_list_to_look_at(app, tmp_path):
    """A single match is taken without opening the list."""
    (tmp_path / "alpha.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("a", "tab")
        assert prompt(app)[1] == "alpha.mth"
        assert completions(app) is None


async def test_escape_puts_the_list_away_before_it_leaves_the_command(app, tmp_path):
    """The first Escape closes the list; only the second leaves the command."""
    for name in ("apple.mth", "apricot.mth"):
        (tmp_path / name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("a", "tab", "tab")
        assert chosen(app) == "apple.mth"
        await pilot.press("escape")
        assert completions(app) is None
        assert prompt(app)[1] == "ap"
        await pilot.press("escape")
        assert band(app)[0].startswith(" TRANSFER LOAD:")


async def test_a_long_list_scrolls_and_says_how_much_is_showing(app, tmp_path):
    for number in range(40):
        (tmp_path / f"utility{number:02}.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab")
        rows = completions(app)
        assert rows == [".."] + [f"utility{number:02}.mth" for number in range(9)]
        assert listing_title(app).endswith("1-10 of 41")
        # Page Down moves a screenful and the view follows the highlight.
        await pilot.press("pagedown")
        assert chosen(app) == "utility10.mth"
        assert chosen(app) in completions(app)
        # Paging stops at the end rather than wrapping.
        await pilot.press(*["pagedown"] * 6)
        assert chosen(app) == "utility39.mth"
        assert listing_title(app).endswith("32-41 of 41")


@pytest.mark.parametrize("height", [24, 16, 12, 10])
async def test_the_list_gives_up_rows_rather_than_the_line(app, tmp_path, height):
    """A short terminal shortens the list, never the prompt line or bands."""
    for number in range(40):
        (tmp_path / f"utility{number:02}.mth").touch()
    async with app.run_test(size=(80, height)) as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press("tab")
        assert completions(app)
        await laid_out(pilot, app, "#prompt-band")
        # Everything below the list keeps its height, so the list pushed nothing off.
        for identifier, rows in (
            ("#prompt-band", 2),
            ("#message", 1),
            ("#status", 1),
        ):
            assert app.query_one(identifier).size.height == rows, identifier
        listing = app.query_one("#completions")
        assert listing.region.bottom <= app.query_one("#rule").region.y


async def test_a_name_that_completes_to_nothing_is_the_beep(app):
    async with app.run_test() as pilot:
        beeps = []
        app.bell = lambda: beeps.append("beep")
        await pilot.press("t", "l", "d")
        await pilot.press(*"nothing", "tab")
        assert beeps == ["beep"]
        assert prompt(app)[1] == "nothing"


async def test_a_command_completes_to_the_files_it_reads(app, tmp_path):
    """Load Derive offers no data files, and daTa offers only data files."""
    (tmp_path / "numbers.dat").touch()
    (tmp_path / "numbers.mth").touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"num", "tab")
        assert prompt(app)[1] == "numbers.mth"
        await pilot.press("escape")
        await pilot.press("t")
        await pilot.press(*"num", "tab")
        assert prompt(app)[1] == "numbers.dat"


async def test_a_name_being_saved_completes_too(app, file):
    """Completion works when saving, to overwrite an existing file, once the question
    whether to replace it is answered."""
    file.write_text("a\n")
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "s", "d")
        await pilot.press(*"wo", "tab", "enter")
        assert message(app) == REPLACE_PROMPT
        await pilot.press("y")
        assert file.read_text() == "z\n"


async def test_tab_on_a_line_that_names_no_file_leaves_it_alone(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x+1", "enter", "s", "tab")
        assert prompt(app) == ("SIMPLIFY expression:", "#1")


async def test_the_line_offers_the_completion_as_it_is_typed(app, file):
    """The suggestion is shown dimmed after the cursor, and Right accepts it."""
    file.write_text("a\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d")
        await pilot.press(*"wo")
        await pilot.pause()
        await pilot.press("right")
        assert prompt(app)[1] == file.name


# -- saving source code ------------------------------------------------------


async def test_saving_a_language_writes_it_under_that_language_suffix(app, tmp_path):
    async with app.run_test() as pilot:
        await pilot.press("a", *"SQRT(x)+1", "enter")
        await pilot.press("t", "s", "p")
        assert prompt(app) == ("TRANSFER SAVE PYTHON file:", "")
        await pilot.press(*"work", "enter")
        assert (tmp_path / "work.py").read_text() == "math.sqrt(x) + 1\n"
        assert band(app)[0].startswith(" COMMAND:")


@pytest.mark.parametrize(
    "letter, name, expected",
    [
        ("c", "work.c", "pow(x, 2)\n"),
        ("p", "work.py", "x ** 2\n"),
        ("j", "work.jl", "x ^ 2\n"),
    ],
)
async def test_each_language_is_reached_by_its_own_letter(
    app, tmp_path, letter, name, expected
):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "s", letter, *"work", "enter")
        assert (tmp_path / name).read_text() == expected


async def test_an_annotation_goes_behind_the_target_comment_marker(app, tmp_path):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("s", "enter")
        await pilot.press("t", "s", "j", *"work", "enter")
        assert (tmp_path / "work.jl").read_text() == "x ^ 2\n\n# Simp(#1)\nx ^ 2\n"


async def test_a_language_save_writes_the_block_the_range_option_asked_for(
    app, tmp_path
):
    async with app.run_test() as pilot:
        for text in ("a", "b", "c"):
            await pilot.press("a", *text, "enter")
        await pilot.press("t", "s", "o", "s", "enter")
        await pilot.press("c")
        assert band(app) == [" TRANSFER SAVE DERIVE: Start: 1      End: 3"]
        await pilot.press("2", "tab", "3", "enter")
        await pilot.press(*"work", "enter")
        assert (tmp_path / "work.c").read_text() == "b\n\nc\n"


def test_a_language_save_does_not_break_long_lines(session, tmp_path):
    """The line length only applies to math files; none of the languages need it."""
    session.author("(a+b)^3 (c+d)^3 (e+f)^3")
    session.settings.apply({"SaveLength": 20})
    julia = next(l for l in LANGUAGES if l.word == "Julia")
    session.save_source(tmp_path / "work.jl", julia)
    assert (tmp_path / "work.jl").read_text().splitlines() == [
        "(a + b) ^ 3 * (c + d) ^ 3 * (e + f) ^ 3"
    ]


# -- saving a Markdown document --------------------------------------------


def markdown(session, path, *block):
    session.save_markdown(path, *block)
    return path.read_text(encoding="utf-8")


def test_a_markdown_entry_is_its_number_and_a_display_block(session, tmp_path):
    """Each a paragraph of its own, so that every renderer takes the block as math."""
    session.author("x/3 + 1/3")
    session.author("SQRT(x)")
    assert markdown(session, tmp_path / "work.md") == (
        "**\\#1:**\n\n$$\n\\frac{x}{3} + \\frac{1}{3}\n$$\n\n"
        "**\\#2:**\n\n$$\n\\sqrt{x}\n$$\n"
    )


async def test_a_markdown_annotation_is_a_line_of_text_above_the_block(
    session, tmp_path
):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    assert markdown(session, tmp_path / "work.md").split("\n\n")[2:] == [
        "**\\#2:**",
        "Simp(\\#1)",
        "$$\n\\frac{\\sin(x)}{2}\n$$\n",
    ]


async def test_the_annotation_option_leaves_markdown_annotations_out(session, tmp_path):
    session.author("SIN(x)/2")
    await session.simplify("#1")
    session.settings.apply({"SaveAnnotation": "Omit"})
    assert "Simp" not in markdown(session, tmp_path / "work.md")


def test_a_markdown_save_writes_the_block_the_range_option_asked_for(
    session, tmp_path
):
    for text in ("a", "b", "c", "d"):
        session.author(text)
    assert markdown(session, tmp_path / "work.md", 2, 3) == (
        "**\\#2:**\n\n$$\nb\n$$\n\n**\\#3:**\n\n$$\nc\n$$\n"
    )


def test_a_markdown_save_shows_numbers_as_the_screen_does(session, tmp_path):
    session.author("255")
    session.settings.apply({"OutputBase": "Hexadecimal"})
    assert "\\mathrm{0FF}" in markdown(session, tmp_path / "work.md")


def test_a_string_standing_alone_is_a_paragraph_of_text(session, tmp_path):
    """The text of a Derive for Windows worksheet loads as such strings."""
    session.author('"The *roots* of x^2 - 1, #1"')
    assert markdown(session, tmp_path / "work.md") == (
        "**\\#1:**\n\nThe \\*roots\\* of x^2 - 1, \\#1\n"
    )


def test_markdown_text_is_escaped():
    assert escaped("a_b [c] <d> `e` $f$ | & ~ \\") == (
        "a\\_b \\[c\\] \\<d\\> \\`e\\` \\$f\\$ \\| \\& \\~ \\\\"
    )
    assert escaped("- not a list") == "\\- not a list"
    assert escaped("1. not a list") == "1\\. not a list"
    assert escaped("2+3 stays") == "2+3 stays"


async def test_saving_markdown_writes_it_under_its_suffix(app, tmp_path):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x^2", "enter")
        await pilot.press("t", "s", "m")
        assert prompt(app) == ("TRANSFER SAVE MARKDOWN file:", "")
        await pilot.press(*"work", "enter")
        assert (tmp_path / "work.md").read_text() == "**\\#1:**\n\n$$\nx^{2}\n$$\n"
        assert band(app)[0].startswith(" COMMAND:")


# -- the state file through the app ------------------------------------------


async def test_the_state_commands_offer_a_file_of_their_own(app):
    """State commands offer their own file name, separate from the worksheet's."""
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "s", "d", *"work", "enter")
        await pilot.press("t", "s", "s")
        assert prompt(app) == ("TRANSFER SAVE STATE file:", "rederive.ini")


async def test_saving_and_loading_the_state_carries_the_settings_over(app, tmp_path):
    async with app.run_test() as pilot:
        await pilot.press("o", "n", "m", "enter")
        assert app.settings["Notation"] == "Mixed"
        await pilot.press("t", "s", "s", *"state", "enter")
        assert (tmp_path / "state.ini").exists()
        await pilot.press("o", "n", "r", "enter")
        assert app.settings["Notation"] == "Rational"
        await pilot.press("t", "l", "s")
        # The load offers the file just written.
        assert prompt(app) == ("TRANSFER LOAD STATE file:", "state.ini")
        await pilot.press("enter")
        assert app.settings["Notation"] == "Mixed"


async def test_loading_a_state_leaves_the_history_alone(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "s", "s", *"state", "enter")
        await pilot.press("t", "l", "s", "enter")
        assert entries(app) == ["x"]
        assert message(app) == "Enter option"


# -- replacing a file ----------------------------------------------------------


def test_a_session_owns_the_files_it_writes(session, tmp_path):
    session.author("x")
    session.save(tmp_path / "work.mth")
    session.save_source(tmp_path / "work.py", LANGUAGES[0])
    session.save_markdown(tmp_path / "work.md")
    for name in ("work.mth", "work.py", "work.md"):
        assert session.owns(tmp_path / name)
    assert not session.owns(tmp_path / "other.mth")


def test_a_file_is_owned_by_where_it_is_and_not_how_it_was_named(session, tmp_path):
    """The current directory is the temporary one, so the names are the same file."""
    session.author("x")
    session.save(Path("work.mth"))
    assert session.owns(tmp_path / "work.mth")
    assert session.owns(Path("sub/../work.mth"))


def test_a_math_file_loaded_is_the_sessions_own(session, file):
    file.write_text("x\n")
    session.load(file)
    assert session.owns(file)


def test_a_math_file_merged_is_not(session, file):
    """The worksheet didn't come from it, so replacing it is worth a question."""
    file.write_text("x\n")
    session.merge(file)
    assert session.file == file
    assert not session.owns(file)


def test_a_data_or_utility_file_is_not_the_sessions_own(session, tmp_path):
    (tmp_path / "numbers.dat").write_text("1 2\n")
    (tmp_path / "lib.mth").write_text("f(x) := x\n")
    session.load_data(tmp_path / "numbers.dat")
    session.load_utility(tmp_path / "lib.mth")
    assert session.file == tmp_path / "numbers.dat"
    assert not session.owns(tmp_path / "numbers.dat")
    assert not session.owns(tmp_path / "lib.mth")


def test_a_derive_for_windows_worksheet_is_not_and_nor_is_the_name_it_offers(
    session, tmp_path
):
    """The worksheet is saved as a math file of its name, which was never read."""
    Sheet().expression("x").write(tmp_path / "work.dfw")
    session.load(tmp_path / "work.dfw")
    assert session.file == tmp_path / "work.mth"
    assert not session.owns(tmp_path / "work.mth")
    assert not session.owns(tmp_path / "work.dfw")


def test_the_new_half_of_a_split_window_owns_what_the_old_one_did(session, file):
    session.author("x")
    session.save(file)
    other = session.copy()
    assert other.owns(file)
    other.save(file.with_name("other.mth"))
    assert not session.owns(file.with_name("other.mth"))


#: Each command that writes a file: the keys that reach its prompt, the name typed,
#: and the file written.
WRITERS = [
    pytest.param(("t", "s", "d"), "work", "work.mth", id="derive"),
    pytest.param(("t", "s", "p"), "work", "work.py", id="source"),
    pytest.param(("t", "s", "m"), "work", "work.md", id="markdown"),
    pytest.param(("t", "p", "f"), "work", "work.pdf", id="print"),
    pytest.param(("t", "s", "s"), "state", "state.ini", id="state"),
]


async def asked_to_replace(pilot, app, keys, name):
    """Author an expression and save it under `name` with `keys`, to the question."""
    await pilot.press("a", "x", "enter")
    await pilot.press(*keys, *name, "enter")
    assert message(app) == REPLACE_PROMPT


@pytest.mark.parametrize("keys, name, written", WRITERS)
async def test_a_file_already_there_is_replaced_only_after_a_question(
    app, tmp_path, keys, name, written
):
    """The line stays up with the name on it while the question is asked, and Y
    writes the file and ends the command as a save does."""
    path = tmp_path / written
    path.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, keys, name)
        assert prompt(app)[1] == name
        assert app.query_one("#prompt-band").display
        assert not app.query_one("#menu").display
        assert path.read_text() == "old\n"
        await pilot.press("y")
        assert path.read_bytes() != b"old\n"
        assert not app.query_one("#prompt-band").display
        assert band(app)[0].startswith(" COMMAND:")


@pytest.mark.parametrize("keys, name, written", WRITERS)
@pytest.mark.parametrize("answer", ["n", "escape"])
async def test_any_other_answer_keeps_the_file_and_returns_to_the_name(
    app, tmp_path, keys, name, written, answer
):
    """The name is up to be corrected, the line taking the keys as before."""
    path = tmp_path / written
    path.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, keys, name)
        await pilot.press(answer)
        assert path.read_text() == "old\n"
        assert prompt(app)[1] == name
        assert message(app) == ENTER_FILE
        await pilot.press("2", "enter")
        assert prompt(app)[1] == ""
        assert band(app)[0].startswith(" COMMAND:")
        stem, suffix = written.split(".")
        assert (tmp_path / f"{stem}2.{suffix}").exists()


async def test_esc_after_the_question_abandons_the_command_as_usual(app, file):
    file.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        await pilot.press("escape", "escape")
        assert not app.query_one("#prompt-band").display
        assert band(app)[0].startswith(" TRANSFER SAVE:")
        assert file.read_text() == "old\n"


async def test_the_line_comes_back_with_its_cursor_and_selection(app, file):
    file.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        await pilot.press("n")
        await pilot.press("shift+left", "shift+left", "q")
        assert prompt(app)[1] == "woq"
        await pilot.press("enter")
        assert (Path("woq.mth")).exists()


@pytest.mark.parametrize("key", ["x", "2", "tab", "f1", "ctrl+v", "enter", "left"])
async def test_a_key_answers_the_question_without_reaching_the_line(app, file, key):
    """Neither a character nor a key bound on the line acts on it while the question
    is up: the key is the answer, and the name comes back as it was."""
    file.write_text("old\n")
    app._clipboard = "pasted"
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        await pilot.press(key)
        assert prompt(app)[1] == "work"
        assert message(app) == ENTER_FILE
        assert completions(app) is None
        assert file.read_text() == "old\n"
        await pilot.press("s")
        assert prompt(app)[1] == "works"


async def test_a_click_on_the_line_does_not_take_the_keys_from_the_question(app, file):
    file.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        await pilot.click(app.query_one("#prompt-input"), offset=(1, 0))
        assert message(app) == REPLACE_PROMPT
        await pilot.press("y")
        assert file.read_text() == "x\n"


async def test_a_file_that_will_not_be_written_after_y_leaves_the_name_up(
    app, file, monkeypatch
):
    file.write_text("old\n")

    def refused(self, path, text):
        raise PermissionError(path)

    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        with monkeypatch.context() as refusing:
            refusing.setattr(DesktopStorage, "write", refused)
            await pilot.press("y")
        assert message(app) == "Cannot write file"
        assert prompt(app)[1] == "work"
        await pilot.press("2", "enter")
        assert Path("work2.mth").read_text() == "x\n"
        assert file.read_text() == "old\n"


async def test_a_new_file_is_written_without_a_question(app, file):
    async with app.run_test() as pilot:
        await pilot.press("a", "x", "enter")
        await pilot.press("t", "s", "d", *"work", "enter")
        assert file.read_text() == "x\n"
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_directory_is_not_asked_about_and_will_not_be_written(app, tmp_path):
    (tmp_path / "work.mth").mkdir()
    async with app.run_test() as pilot:
        await pilot.press("a", "x", "enter")
        await pilot.press("t", "s", "d", *"work", "enter")
        assert message(app) == "Cannot write file"


async def test_saving_again_is_still_one_keystroke(app, file):
    """What the session wrote, it replaces without asking, also after a question."""
    file.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        await pilot.press("y")
        await pilot.press("a", "y", "enter")
        await pilot.press("t", "s", "d", "enter")
        assert band(app)[0].startswith(" COMMAND:")
        assert file.read_text() == "x\n\ny\n"


async def test_the_math_file_loaded_is_saved_again_without_a_question(app, file):
    file.write_text("x\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d", *"work", "enter")
        await pilot.press("a", "y", "enter")
        await pilot.press("t", "s", "d")
        assert prompt(app)[1] == "work.mth"
        await pilot.press("enter")
        assert band(app)[0].startswith(" COMMAND:")
        assert file.read_text() == "x\n\ny\n"


async def test_the_math_file_a_dfw_worksheet_offers_is_asked_about(app, tmp_path):
    """Loading `work.dfw` offers `work.mth`, which the session never read."""
    Sheet().expression("y").write(tmp_path / "work.dfw")
    (tmp_path / "work.mth").write_text("old\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "d", *"work.dfw", "enter")
        await pilot.press("t", "s", "d")
        assert prompt(app)[1] == "work.mth"
        await pilot.press("enter")
        assert message(app) == REPLACE_PROMPT
        await pilot.press("n")
        assert (tmp_path / "work.mth").read_text() == "old\n"
        # The offered name is still selected, so typing replaces it.
        await pilot.press(*"new")
        assert prompt(app)[1] == "new"


async def test_a_data_file_loaded_is_asked_about_before_a_worksheet_goes_over_it(
    app, tmp_path
):
    (tmp_path / "numbers.dat").write_text("1 2\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "l", "t", *"numbers", "enter")
        await pilot.press("t", "s", "d")
        assert prompt(app)[1] == "numbers.dat"
        await pilot.press("enter")
        assert message(app) == REPLACE_PROMPT
        await pilot.press("n")
        assert (tmp_path / "numbers.dat").read_text() == "1 2\n"


async def test_a_state_file_read_or_written_is_saved_again_without_a_question(
    app, tmp_path
):
    """The default name isn't one until it is: a `rederive.ini` already there is
    asked about until the State commands have read it."""
    (tmp_path / "rederive.ini").write_text(";nothing\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "s", "s", "enter")
        assert message(app) == REPLACE_PROMPT
        await pilot.press("escape", "escape", "escape", "escape")
        assert band(app)[0].startswith(" COMMAND:")
        await pilot.press("t", "l", "s", "enter")
        await pilot.press("t", "s", "s", "enter")
        assert band(app)[0].startswith(" COMMAND:")
        assert "Notation" in (tmp_path / "rederive.ini").read_text()


async def test_leaving_for_the_menu_puts_the_question_and_the_line_away(app, file):
    """As the page's File menu does, from whatever is on screen."""
    file.write_text("old\n")
    async with app.run_test() as pilot:
        await asked_to_replace(pilot, app, ("t", "s", "d"), "work")
        app.at_menu(lambda: None)
        await pilot.pause()
        assert band(app)[0].startswith(" COMMAND:")
        assert app.confirm is None
        await pilot.press("t", "s", "d", *"new", "enter")
        assert Path("new.mth").read_text() == "x\n"


# -- clearing through the app ------------------------------------------------


async def test_clearing_expressions_asks_before_it_throws_them_away(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "c", "e")
        assert message(app) == "Abandon expressions (Y/N)?"
        assert highlighted(app) is None
        await pilot.press("n")
        assert entries(app) == ["x"]
        # Declined, so the Clear menu stays up.
        assert band(app)[0].startswith(" TRANSFER CLEAR:")
        await pilot.press("e", "y")
        assert entries(app) == []
        assert band(app)[0].startswith(" COMMAND:")


async def test_clearing_all_asks_the_same_question(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"x", "enter")
        await pilot.press("t", "c", "a")
        assert message(app) == "Abandon expressions (Y/N)?"
        await pilot.press("y")
        assert entries(app) == []


async def test_a_history_with_nothing_in_it_is_nothing_to_ask_about(app):
    async with app.run_test() as pilot:
        await pilot.press("t", "c", "a")
        assert message(app) == "Enter option"
        assert band(app)[0].startswith(" COMMAND:")


async def test_clearing_variables_and_functions_asks_nothing(app):
    """Nothing on screen is removed, so there is nothing to lose by mistake."""
    async with app.run_test() as pilot:
        await pilot.press("a", *"v:=7", "enter")
        await pilot.press("t", "c", "v")
        assert entries(app) == ["v := 7"]
        assert message(app) == "Enter option"
        await pilot.press("a", *"v+1", "enter")
        await pilot.press("s", "enter")
        assert entries(app)[-1] == "v + 1"


async def test_clearing_hidden_definitions_asks_nothing(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"v:=7", "enter")
        await pilot.press("a", *"v", "enter")
        app.session.remove(1, 1)
        await pilot.press("t", "c", "h")
        assert entries(app) == ["v"]
        assert message(app) == "Enter option"
        await pilot.press("s", "enter")
        assert entries(app)[-1] == "v"


# -- the demonstration -------------------------------------------------------


@pytest.fixture
def demo(tmp_path):
    path = tmp_path / "show.dmo"
    path.write_text("; adds two numbers\n2 + 3\n\n; and a symbolic one\n(x+1)^2\n")
    return path


async def test_a_demonstration_authors_and_simplifies_a_step_at_a_time(app, demo):
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f")
        assert prompt(app) == ("TRANSFER DEMO OTHER file:", "")
        assert message(app) == "Enter filename (TAB completes, opens the list)"
        await pilot.press(*demo.name, "enter")
        # The comment replaces the menu band and waits for a key.
        assert band(app) == [" adds two numbers"]
        assert message(app) == (
            "Press any key to continue, END to run to the end, ESC to stop"
        )
        assert entries(app) == ["2 + 3", "5"]
        await pilot.press("space")
        assert band(app) == [" and a symbolic one"]
        assert entries(app) == ["2 + 3", "5", "(x + 1)^2", "(x + 1)^2"]
        # After the last step, the command ends.
        await pilot.press("space")
        assert band(app)[0].startswith(" COMMAND:")
        assert message(app) == "Enter option"


async def test_end_runs_a_demonstration_to_its_last_step(app, tmp_path):
    path = tmp_path / "three.dmo"
    path.write_text("; one\n1 + 1\n\n; two\n2 + 2\n\n; bad\n2 +\n\n; three\n3 + 3\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert band(app) == [" one"]
        await pilot.press("end")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # The unparsable step is skipped, and the last waits for a key as usual.
        assert entries(app) == ["1 + 1", "2", "2 + 2", "4", "3 + 3", "6"]
        assert band(app) == [" three"]
        assert message(app) == (
            "Press any key to continue, END to run to the end, ESC to stop"
        )
        await pilot.press("space")
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_modifier_alone_does_not_step_a_demonstration(app, demo):
    # Terminals with the kitty keyboard protocol report modifiers pressed on their own.
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *demo.name, "enter")
        await pilot.press("left_shift", "right_control", "left_alt")
        assert band(app) == [" adds two numbers"]
        await pilot.press("space")
        assert band(app) == [" and a symbolic one"]


#: A comment longer than eighty columns, as Derive 6's demonstrations have.
LONG_COMMENT = (
    "Contracting the second index with the third gives a vector, whose components are"
    " the sums over the diagonal of each slice"
)


async def test_a_long_comment_is_broken_between_words_and_kept_whole(app, tmp_path):
    """The band grows as for a long menu, rather than cutting the comment off."""
    path = tmp_path / "long.dmo"
    path.write_text(f"; {LONG_COMMENT}\n1 + 1\n\n; short\n2 + 2\n")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert band(app) == [
            " Contracting the second index with the third gives a vector, whose components",
            " are the sums over the diagonal of each slice",
        ]
        await pilot.press("space")
        assert band(app) == [" short"]


async def test_a_long_comment_that_fits_is_one_row(app, tmp_path):
    path = tmp_path / "long.dmo"
    path.write_text(f"; {LONG_COMMENT}\n1 + 1\n")
    async with app.run_test(size=(140, 24)) as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert band(app) == [f" {LONG_COMMENT}"]


async def test_a_comment_too_long_for_the_band_takes_more_rows(app, tmp_path):
    path = tmp_path / "longer.dmo"
    path.write_text(f"; {LONG_COMMENT}, and then the trace\n1 + 1\n")
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert band(app) == [
            " Contracting the second index with the third gives a vector,",
            " whose components are the sums over the diagonal of each",
            " slice, and then the trace",
        ]
        # The rows are laid out again for a new width.
        await resized(pilot, app, 120, 24)
        wide = " Contracting the second index with the third gives a vector, whose"
        assert band(app) == [
            f"{wide} components are the sums over the diagonal of each",
            " slice, and then the trace",
        ]


def test_a_demonstration_is_read_as_a_math_file_is():
    """A comment goes with the line below it, a continued line is joined, and a comment
    after an expression is left out."""
    text = ";Adding\r\nx+~\r\n y\r\n\r\nz ; aside\r\n\r\nw\r\n"
    assert script(text) == (Computed("x+ y", "Adding"), Computed("z"), Computed("w"))


def test_a_demonstrations_comment_shows_derives_own_characters_as_prose_does():
    """Derive 6 writes its pi as U+E7C2, which no font shows; IntegrationPlus.dmo has
    `Should be √3π/3` in a comment, escaped so."""
    text = ";Should be \x7f221a3\x7fe7c2/3\r\nx\r\n\x7fe7c2\r\ny\r\n"
    assert script(text) == (
        Computed("x", "Should be √3π/3"),
        Computed("\ue7c2"),
        Computed("y"),
    )
    # So is a gallery's caption.
    text = '"\x7fe7c0"\r\ny\r\n'
    assert script(text, Action.PLOT) == (Computed("y", "e", Action.PLOT),)


def test_the_comment_lines_above_an_expression_are_shown_together():
    """As Derive 6.10 runs TensorAlgebra1.dmo, which has a comment of two lines; a bare
    `;` adds nothing."""
    text = ";\r\n;Summing over j;\r\n;(two indices)\r\nT:=1\r\n;\r\n\r\n;Next\r\nT\r\n"
    assert script(text) == (
        Computed("T:=1", "Summing over j; (two indices)"),
        Computed("T", "Next"),
    )


def test_a_string_line_of_a_script_is_an_entry_of_the_step_after_it():
    """As Derive 6.10 runs TensorAlgebra1.dmo: a string line is no comment but an entry
    of its own, appended with the next expression and not simplified."""
    text = (
        ';\r\n"  *** BASIC ***  "\r\n" A simple tensor:"\r\n'
        ";Assign it\r\nE:=[1,2]\r\n\r\nE\r\n"
        '"The end."\r\n'
    )
    assert script(text) == (
        Shown('"  *** BASIC ***  "'),
        Shown('" A simple tensor:"'),
        Computed("E:=[1,2]", "Assign it"),
        Computed("E"),
        Shown('"The end."'),
    )


async def test_a_step_appends_the_strings_before_its_expression(app, tmp_path):
    """The strings after the last expression are appended as the demonstration ends,
    so that no text of the script is lost."""
    path = tmp_path / "strings.dmo"
    path.write_text(
        '"Two numbers"\n";first"\n; add them\n2 + 3\n\n"Now x"\nx + x\n"Done."\n'
    )
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert band(app) == [" add them"]
        assert entries(app) == ['"Two numbers"', '";first"', "2 + 3", "5"]
        await pilot.press("end")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # End stops at the last expression, which waits for a key as usual.
        assert band(app) == [""]
        assert entries(app)[4:] == ['"Now x"', "x + x", "2*x"]
        await pilot.press("space")
        assert band(app)[0].startswith(" COMMAND:")
        assert entries(app)[7:] == ['"Done."']


async def test_a_scripts_hidden_definition_takes_effect_in_order(app, tmp_path):
    path = tmp_path / "cube.dmo"
    path.write_text("f - 2\n\n;Hidden\nf(t) := t^3\n\n; a cube\nf(2)\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert entries(app) == ["f - 2", "f - 2"]
        await pilot.press("space")
        assert entries(app) == ["f - 2", "f - 2", "f(2)", "8"]


def test_a_hidden_definition_is_no_step_of_a_script():
    text = "; a cube\nCUBE(2)\n\n;Hidden\nCUBE(t) := t^3\n"
    assert script(text) == (
        Computed("CUBE(2)", "a cube"),
        Defined("CUBE(t) := t^3", hidden=True),
    )


async def test_a_demonstration_step_is_read_in_the_sessions_input_mode(app, tmp_path):
    """As in Derive, a step is read as if typed, unlike a line of a file read by LOAD."""
    path = tmp_path / "words.dmo"
    path.write_text("; two names\nab + 1\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert entries(app) == ["a*b + 1", "a*b + 1"]
        await pilot.press("space")
        app.session.author("InputMode := Word")
        await pilot.press("t", "d", "f", *path.name, "enter")
        assert entries(app)[-2:] == ["ab + 1", "ab + 1"]


async def test_a_demonstration_reads_the_steps_after_an_input_mode_in_it(app, tmp_path):
    """The step sets the session's mode, as if typed, which the next step is read in."""
    path = tmp_path / "modes.dmo"
    path.write_text("InputMode := Word\nab + 1\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *path.name, "enter", "space")
        assert entries(app)[-2:] == ["ab + 1", "ab + 1"]
    assert app.session.settings["InputMode"] == "Word"


async def test_a_load_a_demonstration_step_simplifies_looks_beside_it(app, tmp_path):
    """Derive 6's demonstrations load their utility file in an `IF`, which loads only
    when the step is simplified; then a name the file defines is read as one, though
    typed in Character mode."""
    folder = tmp_path / "demos"
    folder.mkdir()
    (folder / "Twice.mth").write_text("TWICE(x):=2*x\n")
    path = folder / "twice.dmo"
    path.write_text(
        '; load\nIF(LOAD("Twice.mth"), true, LOAD("..\\Users\\Twice.mth"))\n\n'
        "; use\nTWICE(3)\n"
    )
    async with app.run_test() as pilot:
        app.demonstrate(str(path))
        await pilot.pause()
        await pilot.press("space")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert entries(app)[1:] == ["true", "TWICE(3)", "6"]
        assert app.session.unfound == []


async def test_escape_suspends_a_demonstration_where_it_stands(app, demo):
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *demo.name, "enter")
        await pilot.press("escape")
        assert band(app)[0].startswith(" COMMAND:")
        # Other work is possible, and naming the same file resumes it.
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "d", "f", *demo.name, "enter")
        assert band(app) == [" and a symbolic one"]
        assert entries(app) == ["2 + 3", "5", "z", "(x + 1)^2", "(x + 1)^2"]


async def test_a_demonstration_that_has_run_out_starts_over(app, demo):
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *demo.name, "enter")
        await pilot.press("space", "space")
        await pilot.press("t", "d", "f", *demo.name, "enter")
        assert band(app) == [" adds two numbers"]


async def test_a_demonstration_can_start_from_anywhere_on_the_screen(app, demo):
    """The page's demo menu is clicked, and a click can come on any screen."""
    async with app.run_test() as pilot:
        await pilot.press("a", *"x+")
        app.demonstrate(demo.name)
        await pilot.pause()
        # The interrupted author line is gone, and the step is shown.
        assert band(app) == [" adds two numbers"]
        assert entries(app) == ["2 + 3", "5"]
        # The abandoned line isn't resumed: the demonstration ends at the command menu.
        await pilot.press("space", "space")
        assert band(app)[0].startswith(" COMMAND:")
        assert message(app) == "Enter option"


async def test_a_demonstration_file_that_is_nothing_leaves_the_line_up(app):
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"nothing.dmo", "enter")
        assert message(app) == "File not found"
        assert prompt(app)[0] == "TRANSFER DEMO OTHER file:"


# -- a worksheet as a demonstration -------------------------------------------
#
# Which expressions of a worksheet are computed, and how a step is made, is tested in
# `test_demonstration`; these tests cover how the command takes a worksheet.

PRESS_ANY_KEY = "Press any key to continue, END to run to the end, ESC to stop"


def tour():
    """A worksheet with two answers to recompute, and a plot that is left out."""
    sheet = Sheet(state=["F(x):=x^2 + 1"])
    sheet.text(rtf("Evaluate it:"))
    sheet.expression("F(3)")
    sheet.expression("10", "Simp(#1)")
    sheet.expression("F(1/3)")
    sheet.expression("10/9", "Simp(#3)")
    sheet.text(rtf("The end."))
    sheet.plot()
    return sheet


async def test_a_worksheet_is_stepped_through_as_a_demonstration(app):
    """The band has no comment, the worksheet's text being on screen; when the steps
    are out, the message line says what Load would have said."""
    tour().write(Path("tour.dfw"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"tour.dfw", "enter")
        assert band(app) == [""]
        assert message(app) == PRESS_ANY_KEY
        assert entries(app) == ["Evaluate it:", "F(3)", "10"]
        await pilot.press("end")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert entries(app)[3:] == ["F(1/3)", "10/9"]
        assert message(app) == PRESS_ANY_KEY
        await pilot.press("space")
        assert entries(app)[5:] == ["The end."]
        assert band(app)[0].startswith(" COMMAND:")
        assert message(app) == "1 plot not loaded"


def manual():
    """A worksheet that opens with more text than a pane shows, as a package's does."""
    sheet = Sheet()
    for line in range(1, 41):
        sheet.text(rtf(f"Line {line} of the manual."))
    sheet.expression("1 + 1")
    sheet.expression("2", "Simp(#1)")
    sheet.text(rtf("And again:"))
    sheet.expression("2 + 2")
    sheet.expression("4", "Simp(#3)")
    return sheet


async def paused(pilot, app):
    """Wait until the demonstration waits for a key, and the pane has scrolled."""
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    assert await settled(pilot, lambda: message(app) == PRESS_ANY_KEY)
    await pilot.pause()


async def test_text_longer_than_the_pane_is_read_a_page_at_a_key(app):
    """A step's text is shown from its top, and each key shows the next page; the step
    is computed with the page that ends it. No row goes by unshown."""
    manual().write(Path("manual.dfw"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"manual.dfw", "enter")
        await paused(pilot, app)
        tall = app.work_area.size.height
        assert in_view(app)[0].strip() == "Line 1 of the manual."
        assert entries(app)[-1] == "1 + 1"
        seen = tall
        pages = 1
        while entries(app)[-1] == "1 + 1":
            await pilot.press("space")
            await paused(pilot, app)
            top = round(app.work_area.scroll_y)
            assert top <= seen
            seen = top + tall
            pages += 1
        # Forty lines with a blank row between them, a page at a time.
        assert pages == -(-(80 + 1) // tall)
        assert entries(app)[-1] == "2"
        assert in_view(app)[-1].split() == ["#2:", "2"]
        # A step that fits is shown whole, with its answer, at one key.
        await pilot.press("space")
        await paused(pilot, app)
        assert entries(app)[-3:] == ["And again:", "2 + 2", "4"]
        assert [row.strip() for row in in_view(app)[-5:]] == [
            "And again:",
            "",
            "#3:  2 + 2",
            "",
            "#4:".ljust(42) + "4",
        ]


async def test_end_runs_a_demonstration_past_the_text_still_to_read(app):
    manual().write(Path("manual.dfw"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"manual.dfw", "enter")
        await paused(pilot, app)
        assert entries(app)[-1] == "1 + 1"
        await pilot.press("end")
        await paused(pilot, app)
        assert entries(app)[-2:] == ["2 + 2", "4"]
        assert in_view(app)[-1].split() == ["#4:", "4"]


async def test_a_demonstration_paused_over_its_text_computes_the_step_when_resumed(app):
    manual().write(Path("manual.dfw"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"manual.dfw", "enter")
        await paused(pilot, app)
        await pilot.press("escape")
        assert band(app)[0].startswith(" COMMAND:")
        assert entries(app)[-1] == "1 + 1"
        await pilot.press("t", "d", "f", *"manual.dfw", "enter")
        await paused(pilot, app)
        assert entries(app)[-2:] == ["1 + 1", "2"]
        assert in_view(app)[-1].split() == ["#2:", "2"]


async def test_a_worksheet_is_known_by_its_contents_and_not_its_name(app):
    """A name without an extension is still a script's."""
    tour().write(Path("tour.dmo"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"tour", "enter")
        assert entries(app) == ["Evaluate it:", "F(3)", "10"]


async def test_the_demo_prompt_offers_worksheets_too(app):
    for name in ("talk.dmo", "tour.dfw", "theory.mth"):
        Path(name).touch()
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", "t", "tab")
        assert completions(app) == ["talk.dmo", "tour.dfw"]


async def test_a_downloaded_worksheet_runs_from_its_bytes(app):
    """Approximated, as a worksheet that says to approximate is; nothing is written."""
    sheet = Sheet()
    sheet.text(rtf("Approximate the following."))
    sheet.expression("1/3")
    async with app.run_test() as pilot:
        app.demonstrate("tour.dfw", contents=sheet.bytes(), approximate=True)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert entries(app) == ["Approximate the following.", "1/3", "0.3333333333"]
        assert not Path("tour.dfw").exists()


async def test_undo_takes_back_the_worksheets_state_with_its_first_step(app):
    tour().write(Path("tour.dfw"))
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "f", *"tour.dfw", "enter", "escape")
        assert "F" in app.session.functions
        await pilot.press("ctrl+z")
        assert entries(app) == []
        assert "F" not in app.session.functions


# -- the original's own demonstrations ----------------------------------------
#
# Here the desktop departs from the original's Transfer menu: Derive asked for a file
# name because the demonstrations were on its diskette, while here they are listed by
# name and downloaded. The download itself is tested in `test_demos`; these tests cover
# the menu and what happens to a downloaded demonstration: it is shown and held by the
# storage for the run, and the working directory is left untouched.


SHOW = b"; adds two numbers\r\n2 + 3\r\n\x1a"


@pytest.fixture
def downloaded(monkeypatch):
    """Fake the download, recording which files were requested."""
    asked = []

    def fetched(demo, keep=None):
        asked.append(demo.file)
        if isinstance(brought.get(demo.file, SHOW), OSError):
            raise brought[demo.file]
        for file, data in also.items():
            keep(file, data)
        return brought.get(demo.file, SHOW)

    brought: dict[str, object] = {}
    also: dict[str, bytes] = {}
    monkeypatch.setattr(fetch, "fetched", fetched)
    return SimpleNamespace(asked=asked, brought=brought, also=also)


async def settled(pilot, condition, patience=2.0):
    """Wait for the download task, which runs off the event loop."""
    deadline = time.monotonic() + patience
    while time.monotonic() < deadline and not condition():
        await pilot.pause(0.002)
    return condition()


async def test_the_demonstrations_are_offered_as_a_menu_of_their_own(app):
    """Four groups of demonstrations, each a menu, plus the original's prompt, `File`."""
    async with app.run_test() as pilot:
        await pilot.press("t", "d")
        assert band(app) == [" TRANSFER DEMO: Derive Plots Contributed Worksheets File"]
        assert highlighted(app) == "Derive"
        assert message(app) == "Derive's own demonstrations"


#: Each group's menu, on eighty columns.
GROUP_MENUS = {
    "d": [
        " TRANSFER DEMO DERIVE: Arithmetic alGebra Trigonometry Functions Calculus",
        "                       Matrices",
    ],
    "p": [
        " TRANSFER DEMO PLOTS: 2D-plots Parametric 3D-plots Tilings Bodies pOlyhedra Venn"
    ],
    "c": [
        " TRANSFER DEMO CONTRIBUTED: Tensors Metric Simplex sUbstitution Logic Euler"
    ],
    "w": [" TRANSFER DEMO WORKSHEETS: Integrals Codes Minimization Distributions"],
}


@pytest.mark.parametrize("key", GROUP_MENUS)
async def test_each_group_of_demonstrations_is_a_menu_of_its_own(app, key):
    """At most two lines on eighty columns, a word with its own mnemonic for each."""
    async with app.run_test() as pilot:
        await pilot.press("t", "d", key)
        assert band(app) == GROUP_MENUS[key]
    for menu in (menus.TRANSFER_DEMO, *menus.DEMO_MENUS.values()):
        assert len({mnemonic(word) for word in menu.words}) == len(menu.words)


async def test_the_message_line_says_what_the_highlighted_demonstration_is(app):
    """A word like `Metric` says little; the title and where it is from say more."""
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "c")
        assert highlighted(app) == "Tensors"
        assert message(app) == "Tensor algebra, a demonstration from Derive's users"
        await pilot.press("tab")
        assert message(app) == (
            "The Schwarzschild metric, a demonstration from Derive's users"
        )
        await pilot.press("space", "space")
        assert highlighted(app) == "sUbstitution"
        assert message(app) == (
            "Solving equations by substitution, a demonstration from Derive's users"
        )
        await pilot.press("backspace", "shift+tab", "shift+tab")
        assert message(app) == "Tensor algebra, a demonstration from Derive's users"
        # Esc goes back to the groups, and says what the highlighted group holds.
        await pilot.press("escape")
        assert band(app)[0].startswith(" TRANSFER DEMO: ")
        assert message(app) == "Derive's own demonstrations"
        await pilot.press("shift+tab")
        assert highlighted(app) == "File"
        assert message(app) == "A demonstration or worksheet file of your own"
        await pilot.press("escape")
        assert band(app)[0].startswith(" TRANSFER: ")
        assert message(app) == "Enter option"


async def test_a_contributed_demonstration_loads_the_file_that_came_with_it(
    app, downloaded
):
    """The file is held for the run, not written, but its `LOAD` finds it all the same."""
    downloaded.brought["TensorAlgebra1.dmo"] = (
        b'; load the package\r\nIF(LOAD("TensorAlgebra.mth"), true, false)\r\n'
        b"; use it\r\nSQUARED(3)\r\n\x1a"
    )
    downloaded.also["TensorAlgebra.mth"] = b"SQUARED(u) := u^2\r\n\x1a"
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "c", "t")
        assert await settled(pilot, lambda: band(app) == [" load the package"])
        await pilot.press("space")
        assert await settled(pilot, lambda: band(app) == [" use it"])
        assert await settled(pilot, lambda: entries(app)[-1:] == ["9"])
        assert entries(app)[1] == "true"
        assert downloaded.asked == ["TensorAlgebra1.dmo"]
        assert list(Path().iterdir()) == []


async def test_a_downloaded_worksheet_is_held_as_it_came(app, downloaded):
    """Binary, and approximated where the catalogue says it leaves that to its reader;
    a second viewing needs no download."""
    sheet = Sheet()
    sheet.text(rtf("Approximate the following."))
    sheet.expression("1/3")
    downloaded.brought["SolvePlus.dfw"] = sheet.bytes()
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "w", "m")
        assert await settled(
            pilot, lambda: entries(app)[-1:] == ["0.3333333333"], patience=10.0
        )
        assert entries(app) == ["Approximate the following.", "1/3", "0.3333333333"]
        await pilot.press("space", "t", "d", "w", "m")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert entries(app)[-1:] == ["0.3333333333"]
        assert downloaded.asked == ["SolvePlus.dfw"]
        assert list(Path().iterdir()) == []


async def test_a_demonstration_that_is_not_here_is_downloaded_and_remembered(
    app, downloaded
):
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert entries(app) == ["2 + 3", "5"]
        assert downloaded.asked == ["Arithmetic.dmo"]
        # Nothing is written: the user asked for a demonstration, not a file.
        assert not Path("Arithmetic.dmo").exists()
        # It is kept for the rest of the run, so a second viewing needs no download.
        await pilot.press("space", "t", "d", "d", "a")
        assert band(app) == [" adds two numbers"]
        assert downloaded.asked == ["Arithmetic.dmo"]


async def test_a_demonstration_that_is_here_is_not_downloaded_again(app, downloaded):
    Path("Arithmetic.dmo").write_text("; already here\n1 + 1\n")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert band(app) == [" already here"]
        assert downloaded.asked == []


async def test_the_files_the_download_brought_with_it_are_kept_too(app, downloaded):
    """The other files a download brought are kept, so they aren't downloaded again."""
    downloaded.also["Trigonometry.dmo"] = b"; the sine\r\nSIN(0)\r\n\x1a"
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        # The extra file runs without a download and isn't written to disk either.
        await pilot.press("space", "t", "d", "d", "t")
        assert band(app) == [" the sine"]
        assert downloaded.asked == ["Arithmetic.dmo"]
        assert not Path("Trigonometry.dmo").exists()


async def test_a_demonstration_that_will_not_come_says_so_and_leaves_the_menu(
    app, downloaded
):
    downloaded.brought["Arithmetic.dmo"] = OSError("the server said 503")
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: "503" in message(app))
        assert message(app) == (
            "Arithmetic.dmo could not be downloaded: the server said 503"
        )
        # The menu stays up for another choice.
        assert band(app)[0].startswith(" TRANSFER DEMO DERIVE:")


async def test_a_second_demonstration_waits_for_the_one_on_its_way(app, monkeypatch):
    holding = threading.Event()

    def fetched(demo, keep=None):
        holding.wait(2.0)
        return SHOW

    monkeypatch.setattr(fetch, "fetched", fetched)
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert message(app) == "Fetching Arithmetic.dmo from the Internet Archive..."
        await pilot.press("t", "d", "d", "g")
        assert message(app) == (
            "Arithmetic.dmo is still on its way; the next one can be asked for after"
        )
        holding.set()
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert not Path("Algebra.dmo").exists()


async def test_watching_a_demonstration_writes_nothing_anywhere(
    app, downloaded, monkeypatch
):
    """Not the demonstration's file, nor anything under another name.

    The check is on the storage write that every program write goes through, since a
    write elsewhere would leave the directory looking clean.
    """
    monkeypatch.setattr(
        DesktopStorage, "write", lambda *_: (_ for _ in ()).throw(OSError("read-only"))
    )
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert entries(app) == ["2 + 3", "5"]
        assert list(Path().iterdir()) == []


async def test_the_environments_own_download_is_what_a_demonstration_comes_by(
    app, downloaded
):
    """A tab has no sockets, so the environment supplies the fetcher.

    The fetcher also decides where the bytes go: a page stores them by name, a desktop
    keeps them in memory for the run.
    """
    asked = []

    async def brought(demo):
        asked.append(demo.file)
        return SHOW

    app.fetcher = brought
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert asked == ["Arithmetic.dmo"]
        assert downloaded.asked == []
        assert not Path("Arithmetic.dmo").exists()


async def test_a_gallery_is_refused_before_anything_is_downloaded(
    app, downloaded, monkeypatch
):
    """A gallery needs a plot window, which isn't available here."""
    monkeypatch.setattr("rederive.ui.app.available", lambda: False)
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "p", "3")
        assert message(app) == "Plot: needs a graphical display"
        assert downloaded.asked == []


# -- a demonstration of the catalogue's in a worksheet of its own ---------------
#
# What a demonstration defines or sets would otherwise change the user's worksheet, and
# the next demonstration: a script's `x := [1, 2]` makes the next one's `x` a vector.


async def test_a_demonstration_runs_in_a_worksheet_of_its_own(app, downloaded):
    """Opened over the user's, which is a Window Flip away and as it was."""
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        mine = app.session
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert entries(app) == ["2 + 3", "5"]
        assert app.session is not mine
        assert len(app.windows.windows) == 1
        await pilot.press("space", "ctrl+f2")
        assert app.session is mine
        assert entries(app) == ["z"]


async def test_a_pristine_worksheet_is_the_demonstrations_own(app, downloaded):
    """An empty worksheet with nothing defined has nothing to keep apart."""
    async with app.run_test() as pilot:
        opening = app.session
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert app.session is opening
        assert not app.windows.active.stacked


async def test_a_worksheet_with_only_a_definition_is_not_pristine(app, downloaded):
    async with app.run_test() as pilot:
        app.session.author("f(t) := t^2")
        app.session.clear_expressions()
        assert "f" in app.session.functions
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert app.windows.active.stacked


async def test_what_one_demonstration_defines_does_not_reach_the_next(app, downloaded):
    downloaded.brought["Arithmetic.dmo"] = b"; a vector\r\nx := [1, 2]\r\n\x1a"
    downloaded.brought["Algebra.dmo"] = b"; a variable\r\nx + 1\r\n\x1a"
    async with app.run_test() as pilot:
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" a vector"])
        first = app.session
        await pilot.press("space", "t", "d", "d", "g")
        assert await settled(pilot, lambda: band(app) == [" a variable"])
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert entries(app) == ["x + 1", "x + 1"]
        await pilot.press("space")
        # The first is still there to play with, under the second.
        await pilot.press("ctrl+f2")
        assert app.session is first
        assert "x" in first.assignments


async def test_a_demonstration_starts_from_the_default_settings(app, downloaded):
    """Without an entry for them, and the plot preferences are left alone; nothing is
    put back when it ends, since its names need the modes it set."""
    async with app.run_test() as pilot:
        app.settings.apply({"InputMode": "Word", "PlotGrid": 32})
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        assert entries(app) == ["2 + 3", "5"]
        assert app.settings["InputMode"] == "Character"
        assert app.settings["PlotGrid"] == 32
        await pilot.press("space")
        assert app.settings["InputMode"] == "Character"


async def test_a_demonstration_of_ones_own_runs_where_it_is_asked_for(app):
    """`File` may build on what was loaded before it, as in Derive."""
    Path("mine.dmo").write_text("; adds\nTWO + 1\n")
    async with app.run_test() as pilot:
        app.settings.apply({"InputMode": "Word"})
        await pilot.press("a", *"TWO := 2", "enter")
        mine = app.session
        await pilot.press("t", "d", "f", *"mine", "enter")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert app.session is mine
        assert entries(app) == ["TWO := 2", "TWO + 1", "3"]
        assert app.settings["InputMode"] == "Word"


async def test_a_paused_demonstration_resumes_in_its_own_worksheet(app, downloaded):
    downloaded.brought["Arithmetic.dmo"] = (
        b"; one\r\n1 + 1\r\n; two\r\n2 + 2\r\n\x1a"
    )
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        mine = app.session
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" one"])
        shown = app.session
        await pilot.press("escape", "ctrl+f2")
        assert app.session is mine
        await pilot.press("t", "d", "d", "a")
        assert band(app) == [" two"]
        assert app.session is shown
        assert entries(app) == ["1 + 1", "2", "2 + 2", "4"]
        assert [entry.text for entry in mine.entries] == ["z"]


async def test_a_paused_demonstration_whose_worksheet_closed_starts_afresh(
    app, downloaded
):
    downloaded.brought["Arithmetic.dmo"] = (
        b"; one\r\n1 + 1\r\n; two\r\n2 + 2\r\n\x1a"
    )
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" one"])
        await pilot.press("escape")
        await pilot.press("w", "c", "enter", "y")
        assert entries(app) == ["z"]
        await pilot.press("t", "d", "d", "a")
        assert band(app) == [" one"]
        assert entries(app) == ["1 + 1", "2"]


async def test_undo_takes_back_a_demonstrations_first_step_with_its_settings(
    app, downloaded
):
    async with app.run_test() as pilot:
        await pilot.press("a", *"z", "enter")
        app.settings.apply({"InputMode": "Word"})
        await pilot.press("t", "d", "d", "a")
        assert await settled(pilot, lambda: band(app) == [" adds two numbers"])
        await pilot.press("escape", "ctrl+z")
        assert entries(app) == []
        assert app.settings["InputMode"] == "Word"


def test_a_demonstration_is_its_comments_and_the_lines_under_them():
    text = "; one\na+~\nb\n\nno comment here\n\n; two\nc\n"
    assert script(text) == (
        Computed("a+b", "one"),
        Computed("no comment here"),
        Computed("c", "two"),
    )


def test_a_continuation_is_joined_with_its_leading_blanks():
    """The original breaks a line at a fixed width, here between `m` and `sub`, as in
    FIT_.DMO. The next line goes on exactly where the break was."""
    text = "; fit\n[F(2 x,x,m~\n sub 2 sub 1)]\n"
    assert script(text) == (Computed("[F(2 x,x,m sub 2 sub 1)]", "fit"),)


def test_a_quoted_line_of_a_gallery_is_the_comment_of_the_step_under_it():
    """This is how the original's plot galleries are written."""
    text = '"A spike:"\n\n2*SIN(LN(ABS(x)))\n\n"A saddle:"\n\ny^2-x^2\n'
    assert script(text, Action.PLOT) == (
        Computed("2*SIN(LN(ABS(x)))", "A spike:", Action.PLOT),
        Computed("y^2-x^2", "A saddle:", Action.PLOT),
    )


def test_a_gallery_keeps_the_last_comment_or_caption_above_a_step():
    text = '"A"\n"B"\nx\n;one\n;two\ny\n;three\n"C"\nz\n'
    assert script(text, Action.PLOT) == (
        Computed("x", "B", Action.PLOT),
        Computed("y", "two", Action.PLOT),
        Computed("z", "C", Action.PLOT),
    )


def test_a_line_with_more_on_it_than_a_string_is_a_step():
    """A string combined with anything else is an ordinary expression step."""
    text = '"a" + "b"\n\n["x", 1]\n'
    assert script(text) == (Computed('"a" + "b"'), Computed('["x", 1]'))
    assert script(text, Action.PLOT) == (
        Computed('"a" + "b"', action=Action.PLOT),
        Computed('["x", 1]', action=Action.PLOT),
    )


def test_the_end_of_a_dos_file_is_not_a_step():
    """Every file the original wrote ends with Ctrl-Z, which is not a step."""
    assert script("; one\r\na+b\r\n\x1a") == (Computed("a+b", "one"),)
