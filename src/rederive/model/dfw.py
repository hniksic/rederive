"""Reading the worksheets Derive for Windows saves: DfW files, which are binary.

Versions 5 and 6 write the same layout:

* a one-line banner, `DERIVE for Windows version 5.06 DfW file saved on ...` or `Derive
  version 6.10 DfW file saved on ...`, ending in CR LF and the DOS end marker Ctrl-Z;
* the state block: a DWORD count, then that many CR LF terminated lines, each a Derive
  expression. They define every function and variable the session knew when it was
  saved (including those of utility files, which the worksheet never shows), declare
  domains, and in version 6 assign the settings;
* the worksheet objects as an MFC `CArchive` list: a WORD count, then each object;
* a trailer: a DWORD (the next expression number), 28 bytes, a DWORD count and that
  many WORDs.

All integers are little-endian. An archived object starts with a WORD tag: 0xFFFF
introduces a class (a WORD schema, a WORD name length and the name) whose object
follows, 0x8000 plus an index is an object of a class seen before, 0x7FFF says the tag
is in the following DWORD instead, and anything else refers back to an object already
read. Classes and objects share one index sequence, starting at 1. A string is a BYTE
length, or 0xFF and a WORD length, or 0xFFFF and a DWORD length; the prefix FF FE FF
marks a UTF-16 string, after which the length prefix repeats.

The objects are:

* `CExpnObj`, an expression: a rectangle, an alignment BYTE, the annotation, a double, the
  expression's number, a DWORD and its text, in the notation of math files;
* `CTextObj` and `CRuleObj`, text: a rectangle, a BYTE and a string holding an RTF
  document;
* `CDispOleObj`, an embedded OLE object: a rectangle, a BYTE and a `CDispItem`, whose
  18 header bytes and DWORD size are followed by an OLE compound file of that size;
* `CPlotObj`, a plot: a rectangle, a BYTE, a WORD dimension and a `C2DPlotView` or
  `C3DPlotView`. The view holds its labels (`C2DText`, `C3DText`), a count of plot
  items, the items themselves and its settings, ending in a snapshot as a BMP image.

The plot items are compiled Derive code whose layout is unknown, so a plot is skipped
by finding the end of its snapshot: the first BMP whose stated size ends where an object
or the trailer starts. The items it passes over still take indexes, one per item and one
per class introduced among them. That is a heuristic, but a wrong guess cannot go
unnoticed: the references that follow would fail to resolve, or the archive would not
end exactly with a well-formed trailer, and either refuses the whole file.

Text is decoded here, so callers see Unicode. Version 6 writes Windows code page 1252,
and characters beyond it as `\\x7fXXXX` escapes, as in its math files; the escape of a
quote in a string is left for the lexer (see `QUOTE_ESCAPE`). Version 5 writes
its own font's codes; see `DERIVE_CHARACTERS`.
"""

from __future__ import annotations

import errno
import re
import struct
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import ClassVar

from rederive.model import prose
from rederive.syntax.names import SETTINGS
from rederive.syntax.source import QUOTE_ESCAPE, lettered, string_text, unescaped

#: The banner that identifies a worksheet, up to and including the end marker.
_BANNER = re.compile(
    rb"(?:DERIVE for Windows|Derive) version (\S+) DfW file saved on [^\r\n]*\r\n\x1a"
)

#: The longest banner looked for; real ones are well under this.
_BANNER_LENGTH = 200

#: Version 5's codes for characters beyond ASCII, the characters of Derive's own font:
#: what Derive 6.10 makes of each code from 0x80 to 0xFF when it opens a version 5
#: worksheet and saves it again, in its definitions and its expressions alike. The codes
#: listed differ from Windows code page 1252; every other code is that code page's
#: character. Where version 6 writes a constant or function in the Private Use Area (the
#: constants e, i and pi, GAMMA, ZETA), so does this table. `NAME_TO_CODES` and
#: `CODES_TO_NAME` use these codes too, as Derive's own programs test them.
DERIVE_CHARACTERS = {
    0x80: "⎛",
    0x81: "⎝",
    0x82: "⎞",
    0x83: "⎠",
    0x84: "⎡",
    0x85: "⎣",
    0x86: "⎤",
    0x87: "⎦",
    0x88: "⌠",
    0x89: "⌡",
    0x8B: "√",
    0x8D: "∩",
    0x8E: "∪",
    0x8F: "∧",
    0x90: "∨",
    0x91: "⊆",
    0x92: "≥",
    0x93: "≤",
    0x94: "≠",
    0x95: "⋅",
    0x96: "∞",
    0x97: "⎯",
    0x98: "→",
    0x99: "↓",
    0x9B: "\ue7c4",
    0x9D: "Δ",
    0x9E: "Θ",
    0xA1: "Λ",
    0xA2: "Ξ",
    0xA3: "∏",
    0xA4: "∑",
    0xA5: "Φ",
    0xA6: "⎮",
    0xA7: "Ψ",
    0xA8: "Ω",
    0xA9: "α",
    0xAA: "γ",
    0xAB: "δ",
    0xAD: "ε",
    0xAE: "\ue7c5",
    0xAF: "η",
    0xB2: "θ",
    0xB3: "ι",
    0xB4: "κ",
    0xB5: "μ",
    0xB8: "ξ",
    0xB9: "\ue7c2",
    0xBA: "ρ",
    0xBC: "τ",
    0xBD: "υ",
    0xBE: "φ",
    0xBF: "λ",
    0xD0: "Υ",
    0xD7: "ψ",
    0xDE: "σ",
    0xDF: "β",
    0xEA: "\ue7c0",
    0xEE: "\ue7c1",
    0xF7: "ω",
    0xFE: "ν",
}
DERIVE_CHARACTERS |= {
    code: bytes([code]).decode("cp1252")
    for code in range(0x80, 0x100)
    if code not in DERIVE_CHARACTERS
}

#: The codes of the letters version 5 writes as code page 1252 does: ASCII's and the
#: Latin letters beyond it.
_LATIN_LETTERS = frozenset(
    code
    for code in range(0x100)
    if (character := bytes([code]).decode("cp1252", "replace")).isalpha()
    and DERIVE_CHARACTERS.get(code, character) == character
)


def _version5_text(stored: bytes) -> str:
    """Version 5 text as Unicode (see `DERIVE_CHARACTERS`).

    The code 0xDF is beta in Derive's font and sharp s in ISO 8859-1, which a German
    user typing text gets: it is sharp s inside a string, and between two letters of a
    word (`"größter Wert"`), and beta otherwise (`β0_`). Derive 6.10 reads it as beta
    everywhere, which turns that text into `"gröβter Wert"`.
    """
    characters = []
    quoted = False
    for place, code in enumerate(stored):
        if code == 0x22:
            quoted = not quoted
        if code == 0xDF and (
            quoted
            or (
                place
                and stored[place - 1] in _LATIN_LETTERS
                and place + 1 < len(stored)
                and stored[place + 1] in _LATIN_LETTERS
            )
        ):
            characters.append("ß")
            continue
        characters.append(DERIVE_CHARACTERS.get(code, chr(code)))
    return "".join(characters)


#: Annotations of expressions the user typed, in the languages Derive was localized to.
#: Derive 6 annotates an expression simplified with a trailing `=` as `User=Simp(User)`,
#: and that is typed too.
_TYPED = frozenset("User Benutzer Utilisateur Utente Nueva Användare".split())

#: The classes of the objects a worksheet lists.
_TOP_CLASSES = ("CExpnObj", "CTextObj", "CRuleObj", "CDispOleObj", "CPlotObj")

#: A line of the state block that assigns a setting, if the name is one.
_SETTING = re.compile(r"\s*([A-Za-z]+)\s*:=(.*)", re.DOTALL)

#: Every class a plot's items were seen to use.
_PLOT_CLASSES = frozenset(
    """
    C2DPlotView C3DPlotView C2DText C3DText CExplicitPlot CPointListPlot
    C3DParametricPlot C3DParaPointPlot CImplicitPlot CParametricPlot C3DExplicitPlot
    C3DDataPointPlot CRelationPlot CXofYPlot
    """.split()
)

#: A class introduced among a plot's items: the new-class tag, a small schema, the name's
#: length and a name of that length.
_NEW_CLASS = re.compile(rb"\xff\xff[\x00-\x0f]\x00([\x01-\x40])\x00(C[A-Za-z0-9]+)")

#: A BMP file header followed by the size of a known info header.
_BITMAP = re.compile(rb"BM(.{4})\x00{4}.{4}[\x28\x6c\x7c]\x00{3}", re.DOTALL)

#: The bytes of the trailer before its list of WORDs.
_TRAILER = 36

#: The signature of an OLE compound file.
_COMPOUND = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

#: Bytes of a `LOGFONT` before its face name, and the face name's characters.
_LOGFONT = 28
_FACE = 32


class Damaged(OSError):
    """A worksheet that can't be read: truncated, corrupt, or of an unknown kind.

    An `OSError`, so it is reported like any other file that can't be read.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(
            errno.EINVAL, f"not a readable Derive for Windows worksheet: {reason}"
        )


@dataclass(frozen=True)
class Expression:
    """An expression object: its number, annotation, text as typed and alignment."""

    number: int
    annotation: str
    text: str
    centered: bool = False

    @property
    def typed(self) -> bool:
        """Whether the user typed the expression rather than a command producing it."""
        return typed(self.annotation)


@dataclass(frozen=True)
class Text:
    """A text object, as its styled paragraphs."""

    prose: prose.Prose


@dataclass(frozen=True)
class Worksheet:
    """What a worksheet holds that Rederive can use.

    `state` has a line of the state block wherever it was decoded with certainty and
    None where it holds bytes that are no text of its version. `objects` are the
    expressions and texts in order, without the plots and embedded objects, of which
    `plots` and `embedded` count how many there were.
    """

    state: tuple[str | None, ...]
    objects: tuple[Expression | Text, ...]
    plots: int = 0
    embedded: int = 0


def typed(annotation: str) -> bool:
    """Whether `annotation` says the user typed the expression, in any of Derive's
    languages: `User`, `Benutzer`, ..., alone or as `User=Simp(User)`, which a typed
    `expr=` gets. A digit glued to the word, as in `Simp(User02)`, is what Derive made of
    a reference to an expression it deleted, and is no such annotation."""
    name, _, rest = annotation.strip().partition("=")
    name = name.strip()
    return name in _TYPED and rest.strip() in ("", f"Simp({name})")


def missing_value(line: str) -> bool:
    """Whether Derive saved an error message instead of a definition's value.

    Some worksheets have been through Derive again, which read the two
    words as a product and wrote them with its multiplication sign.
    """
    return line.endswith((":=Memory Full", ":=Memory·Full"))


def setting_of(line: str) -> tuple[str, str] | None:
    """The setting a state line assigns and its value, or None if it assigns none.

    Derive 6 saves its settings at the end of the state block, as `Name:=Value`.
    """
    found = _SETTING.fullmatch(line)
    if found is None or found.group(1) not in SETTINGS:
        return None
    return found.group(1), found.group(2).strip()


def is_worksheet(raw: bytes) -> bool:
    """Whether `raw` starts with a DfW banner, and so is read here rather than as text."""
    return _BANNER.match(raw[:_BANNER_LENGTH]) is not None


def read(raw: bytes) -> Worksheet:
    """The worksheet `raw` holds. Raises `Damaged` unless all of it reads."""
    banner = _BANNER.match(raw[:_BANNER_LENGTH])
    if banner is None:
        raise Damaged("no banner")
    reader = _Archive(raw, banner.end(), modern=not banner.group(1).startswith(b"5"))
    state = tuple(reader.state_line() for _ in range(reader.count(reader.dword())))
    objects = []
    for _ in range(reader.count(reader.list_length())):
        found = reader.top_object()
        if found is not None:
            objects.append(found)
    reader.trailer()
    return Worksheet(state, tuple(objects), reader.plots, reader.embedded)


class _Archive:
    """A cursor over the file, reading archived values and objects.

    Every read is checked against the data left, so a truncated or corrupt file raises
    `Damaged` rather than reading past its end or taking a garbage count at face value.
    """

    def __init__(self, data: bytes, at: int, modern: bool) -> None:
        self.data = data
        self.at = at
        #: Whether this is version 6, which decides how text is encoded.
        self.modern = modern
        #: The class names by index. Objects take indexes too, so this is sparse.
        self.classes: dict[int, str] = {}
        #: The last index taken.
        self.taken = 0
        #: How many plots and embedded objects were skipped.
        self.plots = 0
        self.embedded = 0

    # -- values -------------------------------------------------------------

    def _take(self, size: int) -> int:
        """Advance over `size` bytes and return where they start."""
        start = self.at
        if size < 0 or size > len(self.data) - start:
            raise Damaged(f"truncated at offset {start}")
        self.at += size
        return start

    def _unpack(self, form: str) -> int | float:
        return struct.unpack_from(form, self.data, self._take(struct.calcsize(form)))[0]

    def byte(self) -> int:
        return int(self._unpack("<B"))

    def word(self) -> int:
        return int(self._unpack("<H"))

    def dword(self) -> int:
        return int(self._unpack("<I"))

    def double(self) -> float:
        return float(self._unpack("<d"))

    def raw(self, size: int) -> bytes:
        start = self._take(size)
        return self.data[start : self.at]

    def skip(self, size: int) -> None:
        self._take(size)

    def count(self, count: int) -> int:
        """`count`, checked against the bytes left, as each counted thing takes one."""
        if count > len(self.data) - self.at:
            raise Damaged(f"impossible count {count} at offset {self.at}")
        return count

    def list_length(self) -> int:
        """An object list's length: a WORD, or 0xFFFF and a DWORD."""
        length = self.word()
        return self.dword() if length == 0xFFFF else length

    def string(self) -> bytes | str:
        """A string: bytes as stored, or text if it was stored as UTF-16."""
        length = self.byte()
        wide = False
        if length == 0xFF:
            length = self.word()
            if length == 0xFFFE:
                wide = True
                length = self.byte()
                if length == 0xFF:
                    length = self.word()
                    if length == 0xFFFF:
                        length = self.dword()
            elif length == 0xFFFF:
                length = self.dword()
        if wide:
            return self.raw(2 * length).decode("utf-16-le", "replace")
        return self.raw(length)

    def text(self, stored: bytes | str) -> str:
        """A string in the file as Unicode, expanding the version 6 escapes, with the
        glyphs that begin a name as letters (see `lettered`)."""
        if isinstance(stored, str):
            decoded = stored
        elif self.modern:
            decoded = stored.decode("cp1252", "replace")
        else:
            decoded = _version5_text(stored)
        return lettered(unescaped(decoded))

    def state_line(self) -> str | None:
        """The next line of the state block, or None if it can't be decoded for certain.

        The state block defines names, and a name with a guessed character is a different
        name, so a line with a byte that code page 1252 lacks, or a DEL that escapes no
        character, is not read at all.
        """
        end = self.data.find(b"\r\n", self.at)
        if end < 0:
            raise Damaged(f"unterminated state line at offset {self.at}")
        line = self.raw(end - self.at)
        self.skip(2)
        if self.modern:
            try:
                decoded = line.decode("cp1252")
            except UnicodeDecodeError:
                return None
        else:
            decoded = _version5_text(line)
        decoded = unescaped(decoded)
        return None if "\x7f" in decoded.replace(QUOTE_ESCAPE, "") else lettered(decoded)

    def rectangle(self) -> None:
        self.skip(16)

    # -- objects ------------------------------------------------------------

    def top_object(self) -> Expression | Text | None:
        """The next object of the worksheet's list, or None for one that is skipped."""
        return self._object(_TOP_CLASSES)

    def _object(self, expected: tuple[str, ...]) -> Expression | Text | None:
        """Read an object whose class must be one of `expected`."""
        start = self.at
        tag = self.word()
        if tag == 0xFFFF:
            self.word()
            name = self.raw(self.word()).decode("ascii", "replace")
            self.taken += 1
            self.classes[self.taken] = name
        else:
            if tag == 0x7FFF:
                tag = self.dword()
                new_object, index = tag & 0x80000000, tag & 0x7FFFFFFF
            else:
                new_object, index = tag & 0x8000, tag & 0x7FFF
            if not new_object:
                raise Damaged(f"unexpected reference at offset {start}")
            if index not in self.classes:
                raise Damaged(f"unknown class {index} at offset {start}")
            name = self.classes[index]
        if name not in expected:
            raise Damaged(f"unexpected {name} at offset {start}")
        self.taken += 1
        return self._readers[name](self)

    def _expression(self) -> Expression:
        self.rectangle()
        # Derive 6.10 writes 1 for a centered answer, even after an edit changes
        # its annotation to User, and 0 for an input simplified in place.
        centered = self.byte() == 1
        annotation = string_text(self.text(self.string()))
        self.double()
        number = self.dword()
        self.dword()
        return Expression(number, annotation, self.text(self.string()), centered)

    def _text(self) -> Text | None:
        """A text object, or None for one that holds no text."""
        self.rectangle()
        self.byte()
        stored = self.string()
        if isinstance(stored, bytes):
            stored = stored.decode("cp1252", "replace")
        found = rtf_prose(stored)
        return None if found is None else Text(found)

    def _embedded(self) -> None:
        self.rectangle()
        self.byte()
        self._object(("CDispItem",))
        self.embedded += 1

    def _embedded_item(self) -> None:
        self.skip(18)
        size = self.dword()
        start = self._take(size)
        if not self.data.startswith(_COMPOUND, start):
            raise Damaged(f"embedded object at offset {start} is not an OLE file")

    def _plot(self) -> None:
        self.rectangle()
        self.byte()
        self.word()
        self._object(("C2DPlotView", "C3DPlotView"))
        self.plots += 1

    def _plot_view(self) -> None:
        """A plot view: labels, then items and settings, skipped as the module says."""
        for _ in range(self.count(self.word())):
            self._object(("C2DText", "C3DText"))
        items = self.word()
        body = self.at
        for found in _BITMAP.finditer(self.data, body):
            end = found.start() + int.from_bytes(found.group(1), "little")
            if found.end() <= end <= len(self.data) and self._resumes(end):
                break
        else:
            raise Damaged(f"no end found for the plot at offset {body}")
        for introduced in _NEW_CLASS.finditer(self.data, body, found.start()):
            name = introduced.group(2)[: introduced.group(1)[0]].decode("ascii")
            if name in _PLOT_CLASSES:
                self.taken += 1
                self.classes[self.taken] = name
        self.taken += items
        self.at = end

    def _resumes(self, at: int) -> bool:
        """Whether an object or the trailer could start at `at`."""
        left = len(self.data) - at
        if _TRAILER <= left and (left - _TRAILER) % 2 == 0:
            words = struct.unpack_from("<I", self.data, at + _TRAILER - 4)[0]
            if 2 * words == left - _TRAILER:
                return True
        if left < 2:
            return False
        tag = struct.unpack_from("<H", self.data, at)[0]
        if tag == 0xFFFF:
            return _NEW_CLASS.match(self.data, at) is not None
        return bool(tag & 0x8000)

    def _plot_label(self) -> None:
        """A plot label: a DWORD, a rectangle, the text, a font and where it is."""
        self.dword()
        self.rectangle()
        wide = isinstance(self.string(), str)
        self.skip(_LOGFONT + _FACE * (2 if wide else 1))
        self.skip(16)

    def _plot_label_3d(self) -> None:
        """The same in 3D, placed by three integers rather than two doubles."""
        self.dword()
        self.rectangle()
        wide = isinstance(self.string(), str)
        self.skip(_LOGFONT + _FACE * (2 if wide else 1))
        self.skip(12)

    #: How to read each class, which `_object` knows by name.
    _readers: ClassVar[dict[str, Callable[[_Archive], Expression | Text | None]]] = {
        "CExpnObj": _expression,
        "CTextObj": _text,
        "CRuleObj": _text,
        "CDispOleObj": _embedded,
        "CDispItem": _embedded_item,
        "CPlotObj": _plot,
        "C2DPlotView": _plot_view,
        "C3DPlotView": _plot_view,
        "C2DText": _plot_label,
        "C3DText": _plot_label_3d,
    }

    def trailer(self) -> None:
        """Read the trailer, which must end the file."""
        self.dword()
        self.skip(_TRAILER - 8)
        self.skip(2 * self.count(self.dword()))
        if self.at != len(self.data):
            raise Damaged(f"{len(self.data) - self.at} bytes after the trailer")


# -- RTF ----------------------------------------------------------------------------

#: An RTF token: a control word with its optional numeric argument and the one space
#: that ends it, a hex-escaped byte, a control symbol, a brace, or a run of plain text.
_RTF_TOKEN = re.compile(
    r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|([^\\{}\r\n]+)|[\r\n]+",
    re.DOTALL,
)

#: Groups whose content is not text.
_RTF_HIDDEN = frozenset(
    """
    stylesheet info pict object header footer headerl headerr footerl footerr
    listtable listoverridetable rsidtbl generator xmlnstbl themedata latentstyles
    datastore filetbl revtbl
    """.split()
)

#: Control words that end a paragraph.
_RTF_PARAGRAPH = frozenset("par sect page row".split())

#: Control words that stand for characters: a tab, and a line break within the
#: paragraph.
_RTF_CHARACTERS = {
    "line": "\n",
    "tab": "\t",
    "cell": "\t",
    "emdash": "\u2014",
    "endash": "\u2013",
    "bullet": "\u2022",
    "lquote": "\u2018",
    "rquote": "\u2019",
    "ldblquote": "\u201c",
    "rdblquote": "\u201d",
}

#: Control symbols that stand for characters; others, such as the optional hyphen `\-`,
#: stand for none. A backslash before a line break is a paragraph mark, handled apart.
_RTF_SYMBOLS = {"\\": "\\", "{": "{", "}": "}", "~": " ", "_": "-"}

#: The control words that underline.
_RTF_UNDERLINES = frozenset(
    "ul uld uldash uldashd uldashdd uldb ulhwave ulldash ulth ulthd ulthdash "
    "ulthdashd ulthdashdd ulthldash ululdbwave ulw ulwave".split()
)

#: The code page of each font character set; the others use the document's.
_RTF_CHARSETS = {
    128: "cp932",
    129: "cp949",
    134: "cp936",
    136: "cp950",
    161: "cp1253",
    162: "cp1254",
    163: "cp1258",
    177: "cp1255",
    178: "cp1256",
    186: "cp1257",
    204: "cp1251",
    222: "cp874",
    238: "cp1250",
    255: "cp437",
}

#: The Symbol font's characters, where they differ from ASCII and code page 1252: Greek
#: for Latin letters, and mathematical signs above.
_SYMBOL_FONT = dict(
    zip(
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖαβχδεφγηιϕκλμνοπθρστυϖωξψζ",
        strict=True,
    )
) | {
    0x22: "∀",
    0x24: "∃",
    0x27: "∋",
    0x2A: "∗",
    0x2D: "−",
    0x40: "≅",
    0x5E: "⊥",
    0xA1: "ϒ",
    0xA2: "′",
    0xA3: "≤",
    0xA5: "∞",
    0xA6: "ƒ",
    0xAB: "↔",
    0xAC: "←",
    0xAD: "↑",
    0xAE: "→",
    0xAF: "↓",
    0xB0: "°",
    0xB1: "±",
    0xB2: "″",
    0xB3: "≥",
    0xB4: "×",
    0xB5: "∝",
    0xB6: "∂",
    0xB7: "•",
    0xB8: "÷",
    0xB9: "≠",
    0xBA: "≡",
    0xBB: "≈",
    0xBC: "…",
    0xC5: "⊕",
    0xC6: "∅",
    0xC7: "∩",
    0xC8: "∪",
    0xC9: "⊃",
    0xCA: "⊇",
    0xCB: "⊄",
    0xCC: "⊂",
    0xCD: "⊆",
    0xCE: "∈",
    0xCF: "∉",
    0xD0: "∠",
    0xD1: "∇",
    0xD5: "∏",
    0xD6: "√",
    0xD7: "⋅",
    0xD8: "¬",
    0xD9: "∧",
    0xDA: "∨",
    0xDB: "⇔",
    0xDC: "⇐",
    0xDD: "⇑",
    0xDE: "⇒",
    0xDF: "⇓",
    0xE5: "∑",
    0xF2: "∫",
}

#: Twips in a tab stop, Derive's half inch, unless the document says otherwise.
_TAB_STOP = 720


@dataclass(frozen=True)
class _Characters:
    """The character formatting in effect: font, size in half points, color index."""

    bold: bool = False
    italic: bool = False
    underline: bool = False
    script: prose.Script = prose.Script.NONE
    color: int = 0
    size: int = 24
    font: int = 0


@dataclass(frozen=True)
class _Group:
    """What an RTF group holds: its formatting, where its text goes and how many
    fallback characters follow a `\\uN`. `destination` is `text`, `hidden`, `fonttbl`,
    `colortbl` or `pntext`, the numbering a list item shows."""

    characters: _Characters
    destination: str = "text"
    fallback: int = 1


class _RtfReader:
    """The state of reading one RTF document; see `rtf_prose`."""

    def __init__(self) -> None:
        self.codepage = "cp1252"
        self.default_font = 0
        #: How each font decodes a byte: its code page, or a table of its own.
        self.fonts: dict[int, str | dict[int, str]] = {}
        self.colors: list[str | None] = []
        self.tab_stop = _TAB_STOP
        #: The font table entry being read: its number, character set and name.
        self.entry: list = [0, 0, ""]
        self.color: dict[str, int] = {}
        #: The paragraph being read: its formatting, its runs and its numbering.
        self.align = prose.Align.LEFT
        self.left = 0
        self.first = 0
        self.bullet = False
        self.runs: list[tuple[str, _Characters]] = []
        self.numbering: list[str] = []
        #: The bytes given as `\\'hh` not yet decoded, and the group they were in.
        self.pending = bytearray()
        self.pending_group: _Group | None = None
        self.paragraphs: list[
            tuple[list[tuple[str, _Characters]], prose.Align, int, int, bool, str]
        ] = []

    def read(self, document: str) -> prose.Prose | None:
        groups = [_Group(_Characters())]
        skipping = 0
        at_group_start = False
        for token in _RTF_TOKEN.finditer(document):
            word, argument, hexadecimal, symbol, brace, plain = token.groups()
            group = groups[-1]
            if hexadecimal is None:
                self._flush()
            if brace == "{":
                groups.append(group)
                at_group_start = True
                continue
            if brace == "}":
                if len(groups) > 1:
                    groups.pop()
                at_group_start = False
                continue
            starting, at_group_start = at_group_start, False
            if symbol == "*" and starting:
                groups[-1] = replace(group, destination="hidden")
                continue
            if word is not None:
                number = None if argument is None else int(argument)
                if word == "pnlvlblt":
                    self.bullet = True
                elif word in ("fonttbl", "colortbl", "pntext"):
                    groups[-1] = replace(group, destination=word)
                elif word in _RTF_HIDDEN:
                    groups[-1] = replace(group, destination="hidden")
                elif group.destination == "fonttbl":
                    self._font_entry(word, number)
                elif group.destination == "colortbl":
                    if word in ("red", "green", "blue") and number is not None:
                        self.color[word] = number
                elif group.destination != "hidden":
                    if word == "uc" and number is not None:
                        groups[-1] = replace(group, fallback=max(0, number))
                    elif word == "u" and number is not None:
                        self._text(chr(number % 0x10000), group)
                        skipping = group.fallback
                    elif word in _RTF_CHARACTERS:
                        self._text(_RTF_CHARACTERS[word], group)
                        skipping = 0
                    elif word in _RTF_PARAGRAPH:
                        self._paragraph()
                        skipping = 0
                    else:
                        characters = self._formatted(word, number, group.characters)
                        groups[-1] = replace(group, characters=characters)
                continue
            if group.destination == "hidden":
                continue
            if hexadecimal is not None:
                if skipping:
                    skipping -= 1
                    continue
                if self.pending_group != group:
                    self._flush()
                self.pending.append(int(hexadecimal, 16))
                self.pending_group = group
            elif symbol is not None:
                if symbol in "\r\n":
                    self._paragraph()
                elif group.destination in ("text", "pntext"):
                    self._text(_RTF_SYMBOLS.get(symbol, ""), group)
            elif plain is not None:
                if group.destination == "fonttbl":
                    self._font_name(plain)
                elif group.destination == "colortbl":
                    for _ in range(plain.count(";")):
                        self._color()
                else:
                    if skipping:
                        dropped = min(skipping, len(plain))
                        plain = plain[dropped:]
                        skipping -= dropped
                    table = self.fonts.get(group.characters.font)
                    if isinstance(table, dict):
                        plain = "".join(table.get(ord(each), each) for each in plain)
                    self._text(plain, group)
        self._flush()
        if self.runs:
            self._paragraph()
        return self._prose()

    def _font_entry(self, word: str, number: int | None) -> None:
        if word == "f" and number is not None:
            self.entry = [number, 0, ""]
        elif word == "fcharset" and number is not None:
            self.entry[1] = number

    def _font_name(self, text: str) -> None:
        """Take the text of a font table entry: its name, ended by a semicolon."""
        name, ended, _ = text.partition(";")
        self.entry[2] += name
        if not ended:
            return
        number, charset, written = self.entry
        written = written.strip()
        if written == "Symbol":
            self.fonts[number] = _SYMBOL_FONT
        elif written.startswith("DfW5"):
            self.fonts[number] = DERIVE_CHARACTERS
        else:
            self.fonts[number] = _RTF_CHARSETS.get(charset, "")
        self.entry = [number, 0, ""]

    def _color(self) -> None:
        """Take a color table entry, ended by a semicolon: black and the default, which
        has no components, are no color."""
        red, green, blue = (self.color.get(name, 0) for name in ("red", "green", "blue"))
        self.colors.append(
            f"#{red:02x}{green:02x}{blue:02x}" if red or green or blue else None
        )
        self.color = {}

    def _formatted(
        self, word: str, number: int | None, characters: _Characters
    ) -> _Characters:
        """`characters` as control `word` leaves them, after doing what else it does."""
        on = number is None or number != 0
        match word:
            case "ansicpg" if number is not None:
                self.codepage = _codepage(number, self.codepage)
            case "deff" if number is not None:
                self.default_font = number
                return replace(characters, font=number)
            case "deftab" if number:
                self.tab_stop = number
            case "pard":
                self.align, self.left, self.first = prose.Align.LEFT, 0, 0
                self.bullet = False
            case "ql" | "qj":
                self.align = prose.Align.LEFT
            case "qc":
                self.align = prose.Align.CENTER
            case "qr":
                self.align = prose.Align.RIGHT
            case "li" if number is not None:
                self.left = number
            case "fi" if number is not None:
                self.first = number
            case "plain":
                return _Characters(font=self.default_font)
            case "b":
                return replace(characters, bold=on)
            case "i":
                return replace(characters, italic=on)
            case "ulnone":
                return replace(characters, underline=False)
            case _ if word in _RTF_UNDERLINES:
                return replace(characters, underline=on)
            case "super":
                return replace(characters, script=prose.Script.SUPER)
            case "sub":
                return replace(characters, script=prose.Script.SUB)
            case "nosupersub":
                return replace(characters, script=prose.Script.NONE)
            case "up" | "dn":
                raised = prose.Script.SUPER if word == "up" else prose.Script.SUB
                return replace(characters, script=raised if on else prose.Script.NONE)
            case "cf" if number is not None:
                return replace(characters, color=number)
            case "fs" if number is not None:
                return replace(characters, size=number)
            case "f" if number is not None:
                return replace(characters, font=number)
        return characters

    def _flush(self) -> None:
        """Take the bytes given as `\\'hh` so far, as the characters they stand for in
        their group's font. They are decoded together, as a character of a font for
        Chinese, Japanese or Korean takes two."""
        if not self.pending or self.pending_group is None:
            return
        group = self.pending_group
        how = self.fonts.get(group.characters.font) or self.codepage
        if isinstance(how, dict):
            text = "".join(
                how.get(code) or bytes([code]).decode(self.codepage, "replace")
                for code in self.pending
            )
        else:
            text = bytes(self.pending).decode(how, "replace")
        self.pending = bytearray()
        self._text(text, group)

    def _text(self, text: str, group: _Group) -> None:
        if not text:
            return
        if group.destination == "pntext":
            self.numbering.append(text)
        elif group.destination == "text":
            self.runs.append((text, group.characters))

    def _paragraph(self) -> None:
        """End the paragraph being read."""
        self.paragraphs.append(
            (
                self.runs,
                self.align,
                self.left,
                self.first,
                self.bullet,
                "".join(self.numbering),
            )
        )
        self.runs = []
        self.numbering = []

    def _prose(self) -> prose.Prose | None:
        """The paragraphs read, styled: a size is only larger than the body's, the size
        most of the text has."""
        sizes: Counter[int] = Counter()
        for runs, *_ in self.paragraphs:
            for text, characters in runs:
                sizes[characters.size] += len(text.strip())
        body = sizes.most_common(1)[0][0] if sizes else 24
        paragraphs = []
        for runs, align, left, first, bullet, numbering in self.paragraphs:
            styled = [prose.Run(numbering)] if numbering and not bullet else []
            styled.extend(
                prose.Run(prose.readable(text), self._style(characters, body))
                for text, characters in runs
            )
            while styled and not styled[-1].text.rstrip(" "):
                styled.pop()
            if styled:
                styled[-1] = prose.Run(styled[-1].text.rstrip(" "), styled[-1].style)
            # The first line starts at the stop at or before where it starts, so that the
            # number or bullet hanging in front of the text stays in front of it.
            indent = _stops(left, self.tab_stop)
            start = min(indent, max(0, (left + first) // self.tab_stop))
            paragraphs.append(
                prose.Paragraph(
                    prose.joined(styled), align, indent, indent - start, bullet
                )
            )
        return prose.trimmed(paragraphs)

    def _style(self, characters: _Characters, body: int) -> prose.Style:
        color = (
            self.colors[characters.color]
            if 0 <= characters.color < len(self.colors)
            else None
        )
        return prose.Style(
            bold=characters.bold,
            italic=characters.italic,
            underline=characters.underline,
            script=characters.script,
            color=color,
            larger=characters.size > body,
        )


def _stops(twips: int, stop: int) -> int:
    """`twips` in tab stops of `stop` twips, to the nearest, a half rounding up, and no
    fewer than none."""
    return max(0, (2 * twips + stop) // (2 * stop))


def rtf_prose(document: str) -> prose.Prose | None:
    """The text of an RTF document as styled paragraphs, or None if it has no text.

    This is as much of RTF as a word processor's text needs: groups that hold no text
    (the font table, pictures) are left out, `\\'hh` is a byte in the code page of the
    font's character set (the Symbol font and Derive 5's own have their own codes), and
    `\\uN` is a character followed by `\\ucN` fallback characters to skip. Of the
    formatting, what `prose.Style` and `prose.Paragraph` hold is kept, the sizes only as
    larger than the body text; a bullet item's bullet is a property of its paragraph,
    and another item's numbering is text. Empty paragraphs at either end are dropped.
    """
    return _RtfReader().read(document)


def _codepage(number: int, current: str) -> str:
    """The Python codec for Windows code page `number`, or `current` if there is none."""
    name = f"cp{number}"
    try:
        "".encode(name)
    except LookupError:
        return current
    return name
