"""The math file: a worksheet as plain text.

Rederive's own format, deliberately similar to the original's:

* one expression per line, in the canonical notation `write_expression` produces
  rather than as typed;
* a `;` line holds the annotation of the expression below it. Where the expression's
  alignment differs from what the annotation implies, a `;Align Center` or `;Align Left`
  line precedes the annotation, leaving it last for other readers;
* prose, the text of a Derive for Windows worksheet, as a string per paragraph, in the
  HTML subset of `rederive.model.prose`. The first paragraph of a text is annotated
  `;Text` and each following one `;Text+`, whether or not the annotations are saved,
  so that a text reads back as the one entry it was. Derive reads such a file too,
  showing each paragraph as a string;
* before the first call of a function defined later, a declaration without a
  body, such as `f(x) :=`, annotated `;Hidden` so it takes no entry number;
* after the entries, each definition in effect that no entry makes, annotated
  `;Hidden` whether or not the annotations are saved: one an entry since removed made,
  one a program made, or one a Derive for Windows worksheet's state held. Reading the
  file makes these definitions again without showing them, and since they come last
  they override what the entries define, so the definitions in effect when the file
  was written are in effect when it is read. Derive reads them as expressions;
* a line exceeding the line length is continued with a trailing `~`.

Blank lines are ignored; one is written between records for readability, though not
between the paragraphs of a text. There is no header or version, so files can be
edited and diffed as text, and the original's `.MTH` utility files are already in this
format.

`Source.from_file` in the syntax package reads the text: it joins continuations,
expands escapes, and pairs each expression with its annotation. This module decodes
files and writes them.

Wherever a math file is read, a Derive for Windows worksheet is read too: `read` tells
them apart by content, since the extension is not reliable, and `dfw` reads the binary
format.

All file access goes through `platform.current().storage()` (`pathlib` on the
desktop, a page-local store in a browser); path interpretation stays here.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rederive import platform
from rederive.model import dfw
from rederive.model.prose import Paragraph, Prose, markup, paragraph_of
from rederive.syntax.source import COMMENT, string_text

#: The extension added to a name typed without one.
SUFFIX = ".mth"

#: Extensions of demonstration scripts and data files, which Transfer also reads.
DEMO_SUFFIX = ".dmo"
DATA_SUFFIX = ".dat"

#: The extension of Derive for Windows worksheets, which are read but never written.
DFW_SUFFIX = ".dfw"

#: The extensions offered when choosing a worksheet to read, and a demonstration.
READABLE = (SUFFIX, DFW_SUFFIX)
DEMONSTRATED = (DEMO_SUFFIX, DFW_SUFFIX)

CONTINUATION = "~"

#: A line consisting only of a quoted string is also prose. The original's plot
#: galleries use this for captions, e.g. `"A spike:"` above the expression.
QUOTE = '"'

#: The annotations of the first paragraph of a text and of each one after it.
TEXT = "Text"
MORE_TEXT = "Text+"

#: The annotation of a definition that no entry makes, read without being shown.
HIDDEN = "Hidden"

_CENTER = "Align Center"
_LEFT = "Align Left"

#: The default line length, and the minimum: room for one character and the `~`.
LINE_LENGTH = 79
MINIMUM_LENGTH = 2


@dataclass(frozen=True)
class Record:
    """One expression of a file, with its annotation.

    No annotation (None, the usual case for authored lines) isn't written; an empty one
    is a bare `;`. A paragraph of prose is `prose`, whose annotation says so and is
    written whatever the annotation setting, as is the annotation of a hidden
    definition.
    """

    text: str
    annotation: str | None = None
    prose: bool = False
    centered: bool | None = None


def _answer(annotation: str) -> bool:
    """Whether an annotation alone identifies a computed result, including Derive's
    `User=Simp(User)` for a trailing `=`."""
    return annotation.startswith(("Simp(", "Approx(", "Fctr(", "Expd(", "Solve(")) or (
        "=" in annotation and dfw.typed(annotation)
    )


def centered(comments: Sequence[str]) -> bool:
    """How to align an expression given the comment lines above it."""
    if len(comments) >= 2 and comments[-2] in (_CENTER, _LEFT):
        return comments[-2] == _CENTER
    return bool(comments) and _answer(comments[-1])


def write(
    records: Iterable[Record],
    length: int | None = LINE_LENGTH,
    annotations: bool = True,
    comment: str = COMMENT,
) -> str:
    """The file text for `records`, one record per paragraph, but for the paragraphs of
    one text.

    `comment` is the annotation prefix, and `length` None disables continuation.
    Both exist for the source files written by `Transfer Save C` and similar,
    which use the language's comment marker and allow long lines.
    """
    lines: list[str] = []
    for record in records:
        if lines and not (record.prose and record.annotation == MORE_TEXT):
            lines.append("")
        kept = record.prose or record.annotation == HIDDEN
        if record.annotation is not None and (annotations or kept):
            if (
                record.centered is not None
                and record.centered != _answer(record.annotation)
            ):
                lines.append(comment + (_CENTER if record.centered else _LEFT))
            lines.append((comment + record.annotation).rstrip())
        lines.extend([record.text] if length is None else _continued(record.text, length))
    return "\n".join([*lines, ""]) if lines else ""


def hidden_record(text: str) -> Record:
    """The record of a hidden definition, written as `text`."""
    return Record(text, HIDDEN)


def text_records(text: Prose) -> list[Record]:
    """The records of a text: a string per paragraph, in the HTML subset."""
    return [
        Record(f"{QUOTE}{markup(paragraph)}{QUOTE}", MORE_TEXT if at else TEXT, True)
        for at, paragraph in enumerate(text.paragraphs)
    ]


def paragraph_in(line: str) -> Paragraph | None:
    """The paragraph of prose a line of a file holds, if it is a single string."""
    return paragraph_of(string_text(line[1:-1])) if string_line(line) else None


def _continued(text: str, length: int) -> list[str]:
    """`text` as lines of at most `length`, each but the last ending in `~`.

    As in the original, lines break purely by character count, possibly inside a
    name or number; reading joins them back.
    """
    if length < MINIMUM_LENGTH or len(text) <= length:
        return [text]
    room = length - len(CONTINUATION)
    chunks = [text[at : at + room] for at in range(0, len(text), room)]
    return [chunk + CONTINUATION for chunk in chunks[:-1]] + chunks[-1:]


def decoded(raw: bytes) -> str:
    """Decode a math file as UTF-8, falling back to code page 1252 or 437.

    Rederive writes UTF-8; Derive for DOS and Derive 5 wrote code page 437, which
    matters only for non-ASCII glyphs such as Greek names. A byte order mark is dropped.

    Derive 6 writes Windows code page 1252, and a character beyond it as an escape,
    `\x7f2211` for `∑`. Escapes are left for `Source.from_file`, since a line break may
    fall inside one. Derive for DOS never wrote a DEL, so a file holding one is Derive
    6's and is read as code page 1252: its `3·x` holds byte 0xB7, the middle dot that
    Derive 6 shows and reads as multiplication.

    Without an escape the two code pages can't be told apart, and code page 437 is
    taken, except for byte 0xB7: there it is a box-drawing corner, `╖`, which means
    nothing in an expression, so the byte is read as Derive 6's middle dot. Code page
    437 decodes any byte, so decoding never fails.
    """
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if b"\x7f" in raw:
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            pass
    return raw.decode("cp437").replace("╖", "·")


def text_of(path: Path) -> str:
    """A file's text, decoded by `decoded`. Raises on read errors."""
    return decoded(platform.current().storage().read(path))


def read(path: Path) -> str | dfw.Worksheet:
    """The math file or Derive for Windows worksheet at `path`.

    Raises `OSError` on read errors, including a worksheet that can't be read whole.
    """
    return contents_of(platform.current().storage().read(path))


def contents_of(data: str | bytes) -> str | dfw.Worksheet:
    """What a file holds, from its bytes as `read` tells them apart, or from its text.

    Raises `OSError` for a worksheet that can't be read whole.
    """
    if isinstance(data, str):
        return data
    return dfw.read(data) if dfw.is_worksheet(data) else decoded(data)


def string_line(line: str) -> bool:
    """Whether a line is a single quoted string, which may be prose or a caption.

    Strings inside larger expressions, such as `["x", 1]` or `"a" + "b"`, don't
    count.
    """
    if len(line) < 2 or not line.startswith(QUOTE) or not line.endswith(QUOTE):
        return False
    return QUOTE not in line[1:-1]


#: The separators of the parts of a path as `LOAD` names it, and a drive letter.
_SEPARATORS = re.compile(r"[\\/]")
_DRIVE = re.compile(r"[A-Za-z]:")

#: The subdirectory of the working directory where `LOAD` also looks, as Derive kept its
#: utility files in its `Math` directory.
MATH_DIRECTORY = "math"


def file_name(written: str) -> str:
    """The name of the file a path names, as `LOAD` writes it: its last part."""
    return _SEPARATORS.split(written)[-1]


def located(written: str, near: Sequence[Path] = ()) -> Path | None:
    """The file `LOAD(written)` loads, or None if there is none.

    Derive's worksheets name files by Windows paths of the machine they were made on
    (`C:\\Derive6\\Math\\Number.mth`, `..\\math\\vector`), so the path is split at
    either kind of slash and a drive letter is dropped. It is looked for as given, a
    relative path against the first of `near` (the directory of the file being read),
    or the working directory without one; then by its name alone in each of `near`, the
    working directory and the latter's `Math` subdirectory. Names are compared
    whatever their case, and a name without an extension is looked for with `.mth`,
    then `.dfw`. Only math files and worksheets are loaded: a name with another
    extension finds nothing.
    """
    parts = _SEPARATORS.split(written.strip())
    if parts and _DRIVE.match(parts[0]):
        parts[0] = parts[0][2:]
    *directories, name = parts
    if not name or name in (".", ".."):
        return None
    suffix = Path(name).suffix.lower()
    if suffix and suffix not in READABLE:
        return None
    names = [name] if suffix else [name + extension for extension in READABLE]
    if directories and not directories[0]:
        given = Path(os.sep).joinpath(*directories[1:])
    else:
        given = (near[0] if near else Path()).joinpath(*directories)
    places = [given, *near, Path(), *_math_directories()]
    for place in dict.fromkeys(places):
        found = _named_in(place, names)
        if found is not None:
            return found
    return None


def _math_directories() -> list[Path]:
    """The working directory's `Math` subdirectory, in whatever case it is spelled."""
    storage = platform.current().storage()
    return [
        Path(entry)
        for entry in storage.names(Path())
        if entry.lower() == MATH_DIRECTORY and storage.is_directory(Path(entry))
    ]


def _named_in(directory: Path, names: Sequence[str]) -> Path | None:
    """The file in `directory` with the first of `names`, whatever the case; one with
    the case as written comes first."""
    storage = platform.current().storage()
    entries = storage.names(directory)
    for name in names:
        matching = [entry for entry in entries if entry.lower() == name.lower()]
        for entry in sorted(matching, key=lambda entry: entry != name):
            if not storage.is_directory(directory / entry):
                return directory / entry
    return None


def same_file(one: Path, other: Path) -> bool:
    """Whether two paths name the same file."""
    return absolute(one) == absolute(other)


def absolute(path: Path) -> Path:
    """`path` made absolute, links not resolved, as `same_file` compares paths; a set
    of these holds each file once."""
    return Path(os.path.abspath(path))


def path_of(name: str, suffix: str = SUFFIX) -> Path:
    """The path for a typed file name.

    A name without an extension gets `suffix`, as the original supplied MTH, DAT,
    INI or a language extension. A leading `~` means the home directory.
    """
    path = Path(name.strip()).expanduser()
    return path if path.suffix else path.with_suffix(suffix)


def matches(name: str, suffix: str | tuple[str, ...] = SUFFIX) -> list[str]:
    """All names that `name` could be completed to, in order, including itself.

    Used by file prompts for browsing and completion. Offers files with extension
    `suffix`, or with any of several, case-insensitively since the original's files
    are uppercase, and all directories, with a trailing separator. Dotfiles are
    offered only if `name`'s last component starts with a dot, as in a shell.

    The typed prefix, including `~`, is kept verbatim, so any result can replace
    the input directly. An exact match is included so the list stays consistent
    after a pick.

    Library files are not offered, since save prompts complete from the same list
    and must not suggest overwriting the program's own files. The library is
    reached by typing its names, which the help text and README document.
    """
    storage = platform.current().storage()
    suffixes = tuple(
        offered.lower() for offered in ((suffix,) if isinstance(suffix, str) else suffix)
    )
    head, separator, typed = name.rpartition("/")
    try:
        directory = Path(head + separator).expanduser() if separator else Path()
    except RuntimeError:
        # A partially typed ~user may have no home directory.
        return []
    offered = []
    for entry in storage.names(directory):
        if not entry.startswith(typed):
            continue
        if entry.startswith(".") and not typed.startswith("."):
            continue
        if storage.is_directory(directory / entry):
            offered.append(f"{head}{separator}{entry}/")
        elif entry.lower().endswith(suffixes):
            offered.append(f"{head}{separator}{entry}")
    return offered


def completions(name: str, suffix: str | tuple[str, ...] = SUFFIX) -> list[str]:
    """The matches that extend `name`, i.e. `matches` without `name` itself."""
    return [grown for grown in matches(name, suffix) if len(grown) > len(name)]
