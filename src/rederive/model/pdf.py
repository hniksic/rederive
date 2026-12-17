"""Writing PDF: pages of text in one embedded TrueType font, and stroked lines.

This is the part of PDF a printout needs and no more, written out by hand so that a
printout takes no dependency and works wherever the program runs, the browser included.

The font is embedded as a CID font with the Identity encoding, so text is written as
glyph numbers and any character the font has can be drawn. Only the glyphs a document
uses are embedded: the others are emptied rather than removed, so glyph numbers stay the
font's own and need no mapping. A `ToUnicode` map goes with the font, so that a reader
can search the text and copy it.

A synthetic slant and a synthetic bold stand in for the italic and bold faces, which
would cost a font file each: the text matrix shears the glyphs, and text drawn in fill
and stroke mode thickens them.

The output depends only on what was drawn: it has no dates and no random identifiers, so
the same worksheet prints to the same bytes.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

#: The tables a TrueType font embedded in PDF needs, and keeps.
_KEPT = (b"head", b"hhea", b"maxp", b"hmtx", b"loca", b"glyf", b"cvt ", b"fpgm", b"prep")

#: Flags of a composite glyph's component, from the TrueType specification.
_WORDS = 0x0001
_SCALE = 0x0008
_MORE = 0x0020
_XY_SCALE = 0x0040
_TWO_BY_TWO = 0x0080

#: The shear of synthetic italics: about 11 degrees, as a typical oblique face slants.
SLANT = 0.2

#: How much a synthetic bold thickens a glyph's outline, in ems.
EMBOLDEN = 0.03


class Font:
    """A TrueType font: its metrics, its character map, and its glyphs for embedding."""

    def __init__(self, data: bytes, name: str) -> None:
        self.data = data
        self.name = name
        self._tables = _tables(data)
        head = self._table(b"head")
        self.units = struct.unpack_from(">H", head, 18)[0]
        self.box = struct.unpack_from(">4h", head, 36)
        self._long = struct.unpack_from(">h", head, 50)[0] == 1
        hhea = self._table(b"hhea")
        self.ascender, self.descender = struct.unpack_from(">hh", hhea, 4)
        metrics = struct.unpack_from(">H", hhea, 34)[0]
        self.count = struct.unpack_from(">H", self._table(b"maxp"), 4)[0]
        hmtx = self._table(b"hmtx")
        advances = [each for each, _ in struct.iter_unpack(">Hh", hmtx[: 4 * metrics])]
        self.advances = advances + [advances[-1]] * (self.count - metrics)
        self._offsets = self._locations()
        self.characters = _character_map(self._table(b"cmap"))
        os2 = self._tables.get(b"OS/2")
        if os2 is not None and struct.unpack_from(">H", self.data, os2[0])[0] >= 2:
            self.cap_height = struct.unpack_from(">h", self.data, os2[0] + 88)[0]
        else:
            self.cap_height = self.ascender

    def glyph(self, character: str) -> int:
        """The glyph that draws `character`, or 0, the font's missing glyph."""
        return self.characters.get(ord(character), 0)

    def bounds(self, glyph: int) -> tuple[int, int, int, int]:
        """The outline's box, in font units: least x and y, greatest x and y."""
        start, end = self._offsets[glyph], self._offsets[glyph + 1]
        if start == end:
            return (0, 0, 0, 0)
        offset = self._tables[b"glyf"][0] + start
        return struct.unpack_from(">4h", self.data, offset + 2)

    def subset(self, used: Iterable[int]) -> bytes:
        """The font with every glyph but `used`, and the glyphs they are built from,
        emptied. Glyph numbers don't change."""
        kept = {0}
        waiting = list(used)
        while waiting:
            glyph = waiting.pop()
            if glyph in kept or not 0 <= glyph < self.count:
                continue
            kept.add(glyph)
            waiting.extend(self._components(glyph))
        glyf = bytearray()
        loca = bytearray()
        for glyph in range(self.count):
            loca += struct.pack(">I", len(glyf))
            if glyph in kept:
                glyf += self._outline(glyph)
                glyf += b"\0" * (-len(glyf) % 4)
        loca += struct.pack(">I", len(glyf))
        head = bytearray(self._table(b"head"))
        head[8:12] = b"\0\0\0\0"
        head[50:52] = struct.pack(">h", 1)
        tables = {tag: self._table(tag) for tag in _KEPT if tag in self._tables}
        tables |= {b"head": bytes(head), b"loca": bytes(loca), b"glyf": bytes(glyf)}
        font = bytearray(_sfnt(tables))
        adjustment = (0xB1B0AFBA - _checksum(bytes(font))) & 0xFFFFFFFF
        where = font.index(b"head")
        offset = struct.unpack_from(">I", font, where + 8)[0]
        font[offset + 8 : offset + 12] = struct.pack(">I", adjustment)
        return bytes(font)

    def _table(self, tag: bytes) -> bytes:
        offset, length = self._tables[tag]
        return self.data[offset : offset + length]

    def _locations(self) -> list[int]:
        loca = self._table(b"loca")
        if self._long:
            return list(struct.unpack_from(f">{self.count + 1}I", loca))
        return [2 * each for each in struct.unpack_from(f">{self.count + 1}H", loca)]

    def _outline(self, glyph: int) -> bytes:
        start, end = self._offsets[glyph], self._offsets[glyph + 1]
        offset = self._tables[b"glyf"][0]
        return self.data[offset + start : offset + end]

    def _components(self, glyph: int) -> list[int]:
        """The glyphs a composite glyph is built from, or none for a simple one."""
        outline = self._outline(glyph)
        if len(outline) < 10 or struct.unpack_from(">h", outline, 0)[0] >= 0:
            return []
        found = []
        offset = 10
        while True:
            flags, component = struct.unpack_from(">HH", outline, offset)
            found.append(component)
            offset += 4 + (4 if flags & _WORDS else 2)
            if flags & _SCALE:
                offset += 2
            elif flags & _XY_SCALE:
                offset += 4
            elif flags & _TWO_BY_TWO:
                offset += 8
            if not flags & _MORE:
                return found


def _tables(data: bytes) -> dict[bytes, tuple[int, int]]:
    """Where each table of a TrueType file is: its offset and length, by tag."""
    count = struct.unpack_from(">H", data, 4)[0]
    found = {}
    for index in range(count):
        tag, _, offset, length = struct.unpack_from(">4sIII", data, 12 + 16 * index)
        found[tag] = (offset, length)
    return found


def _character_map(cmap: bytes) -> dict[int, int]:
    """The glyph of each character, from the font's Unicode character map.

    The full repertoire's map (format 12) is preferred to the one limited to the Basic
    Multilingual Plane (format 4), when the font has both.
    """
    count = struct.unpack_from(">H", cmap, 2)[0]
    found: dict[tuple[int, int], int] = {}
    for index in range(count):
        platform, encoding, offset = struct.unpack_from(">HHI", cmap, 4 + 8 * index)
        found[platform, encoding] = offset
    for key in ((3, 10), (0, 4), (0, 6)):
        if key in found and struct.unpack_from(">H", cmap, found[key])[0] == 12:
            return _groups(cmap, found[key])
    for key in ((3, 1), (0, 3), (0, 1), (0, 0)):
        if key in found and struct.unpack_from(">H", cmap, found[key])[0] == 4:
            return _segments(cmap, found[key])
    raise ValueError("the font has no Unicode character map")


def _groups(cmap: bytes, offset: int) -> dict[int, int]:
    """A format 12 character map: groups of consecutive characters and glyphs."""
    count = struct.unpack_from(">I", cmap, offset + 12)[0]
    found = {}
    for index in range(count):
        first, last, glyph = struct.unpack_from(">III", cmap, offset + 16 + 12 * index)
        for character in range(first, last + 1):
            found[character] = glyph + character - first
    return found


def _segments(cmap: bytes, offset: int) -> dict[int, int]:
    """A format 4 character map: segments of characters, each with a delta or a range
    of the glyph array."""
    segments = struct.unpack_from(">H", cmap, offset + 6)[0] // 2
    ends = offset + 14
    starts = ends + 2 * segments + 2
    deltas = starts + 2 * segments
    ranges = deltas + 2 * segments
    found = {}
    for index in range(segments):
        end = struct.unpack_from(">H", cmap, ends + 2 * index)[0]
        start = struct.unpack_from(">H", cmap, starts + 2 * index)[0]
        delta = struct.unpack_from(">h", cmap, deltas + 2 * index)[0]
        shift = struct.unpack_from(">H", cmap, ranges + 2 * index)[0]
        for character in range(start, end + 1):
            if character == 0xFFFF:
                continue
            if shift == 0:
                glyph = (character + delta) & 0xFFFF
            else:
                at = ranges + 2 * index + shift + 2 * (character - start)
                glyph = struct.unpack_from(">H", cmap, at)[0]
                if glyph:
                    glyph = (glyph + delta) & 0xFFFF
            if glyph:
                found[character] = glyph
    return found


def _checksum(data: bytes) -> int:
    padded = data + b"\0" * (-len(data) % 4)
    return sum(struct.unpack(f">{len(padded) // 4}I", padded)) & 0xFFFFFFFF


def _sfnt(tables: dict[bytes, bytes]) -> bytes:
    """A TrueType file of `tables`, in the order of their tags."""
    tags = sorted(tables)
    power = 1
    while power * 2 <= len(tags):
        power *= 2
    selector = power.bit_length() - 1
    header = struct.pack(
        ">IHHHH", 0x00010000, len(tags), 16 * power, selector, 16 * (len(tags) - power)
    )
    directory = bytearray()
    body = bytearray()
    start = len(header) + 16 * len(tags)
    for tag in tags:
        data = tables[tag]
        offset = start + len(body)
        directory += struct.pack(">4sIII", tag, _checksum(data), offset, len(data))
        body += data + b"\0" * (-len(data) % 4)
    return header + bytes(directory) + bytes(body)


# -- pages ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ink:
    """How text is drawn: its color as red, green and blue from 0 to 1, slanted or not,
    bold or not."""

    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    italic: bool = False
    bold: bool = False


PLAIN = Ink()

#: A path to stroke: moves, lines and curves, `M`, `L` or `C` with the points they take.
Path = tuple[tuple[str, tuple[tuple[float, float], ...]], ...]


@dataclass(frozen=True)
class Text:
    """Glyphs from `x`, on the baseline `y`, at `size` points, each its font's advance
    after the last."""

    x: float
    y: float
    size: float
    glyphs: tuple[int, ...]
    ink: Ink


@dataclass(frozen=True)
class Stroke:
    """A path stroked `width` points wide, with flat ends and round joins."""

    path: Path
    width: float
    color: tuple[float, float, float]


@dataclass
class Page:
    """A page being drawn: its size in points, and what is drawn on it so far.

    Coordinates are PDF's: points from the bottom left corner. What is drawn is kept
    as text and strokes rather than as PDF, so that it can also be drawn on a printer.
    """

    width: float
    height: float
    font: Font
    drawn: list[Text | Stroke] = field(default_factory=list)

    def text(
        self, x: float, y: float, size: float, glyphs: Sequence[int], ink: Ink = PLAIN
    ) -> None:
        if glyphs:
            self.drawn.append(Text(x, y, size, tuple(glyphs), ink))

    def stroke(
        self,
        path: Sequence[tuple[str, Sequence[tuple[float, float]]]],
        width: float,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        kept = tuple((command, tuple(points)) for command, points in path)
        self.drawn.append(Stroke(kept, width, color))

    @property
    def used(self) -> set[int]:
        """The glyphs drawn on the page."""
        texts = (each for each in self.drawn if isinstance(each, Text))
        return {glyph for text in texts for glyph in text.glyphs}


def _operators(drawn: Text | Stroke) -> str:
    """The PDF operators that draw `drawn`, in a graphics state of their own."""
    if isinstance(drawn, Stroke):
        path = []
        for command, points in drawn.path:
            coordinates = " ".join(f"{_number(x)} {_number(y)}" for x, y in points)
            path.append(f"{coordinates} {_PATH[command]}")
        width = _number(drawn.width)
        return f"q {_color(drawn.color)} RG {width} w 0 J 1 j {' '.join(path)} S Q"
    ink = drawn.ink
    shown = "".join(f"{glyph:04X}" for glyph in drawn.glyphs)
    slant = SLANT if ink.italic else 0
    operators = [f"{_color(ink.color)} rg"]
    if ink.bold:
        weight = EMBOLDEN * drawn.size
        operators += [f"{_color(ink.color)} RG", f"{_number(weight)} w", "2 Tr"]
    operators += [
        f"BT /F1 {_number(drawn.size)} Tf",
        f"1 0 {_number(slant)} 1 {_number(drawn.x)} {_number(drawn.y)} Tm",
        f"<{shown}> Tj ET",
    ]
    return "q " + " ".join(operators) + " Q"


_PATH = {"M": "m", "L": "l", "C": "c"}


def _number(value: float) -> str:
    """A number as PDF writes it, to a thousandth of a point."""
    written = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if written in ("", "-0") else written


def _color(color: tuple[float, float, float]) -> str:
    return " ".join(_number(each) for each in color)


def document(pages: Sequence[Page], font: Font, title: str | None = None) -> bytes:
    """The PDF file of `pages`, which are drawn in `font`."""
    used = set().union(*(page.used for page in pages)) | {0}
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    def stream(dictionary: str, data: bytes) -> bytes:
        packed = zlib.compress(data, 9)
        return (
            f"<< {dictionary} /Filter /FlateDecode /Length {len(packed)} >>\nstream\n"
        ).encode() + packed + b"\nendstream"

    tag = _subset_tag(used)
    name = f"{tag}+{font.name}"
    scale = 1000 / font.units
    embedded = font.subset(used)
    program = add(stream(f"/Length1 {len(embedded)}", embedded))
    left, bottom, right, top = (round(each * scale) for each in font.box)
    descriptor = add(
        (
            f"<< /Type /FontDescriptor /FontName /{name} /Flags 5"
            f" /FontBBox [{left} {bottom} {right} {top}] /ItalicAngle 0"
            f" /Ascent {round(font.ascender * scale)}"
            f" /Descent {round(font.descender * scale)}"
            f" /CapHeight {round(font.cap_height * scale)} /StemV 80"
            f" /FontFile2 {program} 0 R >>"
        ).encode()
    )
    usual = max(set(font.advances), key=font.advances.count)
    widths = " ".join(
        f"{glyph} [{round(font.advances[glyph] * scale)}]"
        for glyph in sorted(used)
        if font.advances[glyph] != usual
    )
    descendant = add(
        (
            f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name}"
            " /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>"
            f" /FontDescriptor {descriptor} 0 R /DW {round(usual * scale)}"
            f" /W [{widths}] /CIDToGIDMap /Identity >>"
        ).encode()
    )
    unicode = add(stream("", _to_unicode(font, used)))
    type0 = add(
        (
            f"<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H"
            f" /DescendantFonts [{descendant} 0 R] /ToUnicode {unicode} 0 R >>"
        ).encode()
    )
    tree = len(objects) + 2 * len(pages) + 1
    kids = []
    for page in pages:
        content = add(stream("", "\n".join(map(_operators, page.drawn)).encode()))
        kids.append(
            add(
                (
                    f"<< /Type /Page /Parent {tree} 0 R"
                    f" /MediaBox [0 0 {_number(page.width)} {_number(page.height)}]"
                    f" /Resources << /Font << /F1 {type0} 0 R >> >>"
                    f" /Contents {content} 0 R >>"
                ).encode()
            )
        )
    listed = " ".join(f"{kid} 0 R" for kid in kids)
    assert add(f"<< /Type /Pages /Kids [{listed}] /Count {len(kids)} >>".encode()) == tree
    catalog = add(f"<< /Type /Catalog /Pages {tree} 0 R >>".encode())
    information = "/Producer (Rederive)"
    if title is not None:
        information += f" /Title {_string(title)}"
    info = add(f"<< {information} >>".encode())

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    table = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\n"
        f"startxref\n{table}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _subset_tag(used: set[int]) -> str:
    """Six capital letters naming the subset, as PDF requires of an embedded subset:
    from the glyphs in it, so the same document gets the same tag."""
    digest = hashlib.sha256(",".join(map(str, sorted(used))).encode()).digest()
    return "".join(chr(ord("A") + byte % 26) for byte in digest[:6])


def _string(text: str) -> str:
    """`text` as a PDF text string: UTF-16 with a byte order mark, in hex."""
    return "<FEFF" + text.encode("utf-16-be").hex().upper() + ">"


def _to_unicode(font: Font, used: set[int]) -> bytes:
    """The map from the glyphs in `used` back to the characters they draw."""
    characters: dict[int, int] = {}
    for character, glyph in sorted(font.characters.items()):
        if glyph in used:
            characters.setdefault(glyph, character)
    lines = [
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS def /CMapType 2 def",
        "1 begincodespacerange <0000> <FFFF> endcodespacerange",
    ]
    pairs = sorted(characters.items())
    for start in range(0, len(pairs), 100):
        chunk = pairs[start : start + 100]
        lines.append(f"{len(chunk)} beginbfchar")
        for glyph, character in chunk:
            code = chr(character).encode("utf-16-be").hex().upper()
            lines.append(f"<{glyph:04X}> <{code}>")
        lines.append("endbfchar")
    lines += ["endcmap CMapName currentdict /CMap defineresource pop end end"]
    return "\n".join(lines).encode()
