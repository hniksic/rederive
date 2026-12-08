"""Catalog of the original's demonstrations and where to download them.

Derive shipped six demo scripts (alternating comments and expressions), and its DOS
versions also three galleries of expressions to plot. They are still the best way to
show off the program, but they aren't ours to ship, so this module only lists them:
file name, menu title and menu word, kind, and where to download them.

Fetching lives elsewhere, since the browser (`web/demos.js`) and the desktop
(`rederive.fetch`) download differently. Both share this list.

A script step is authored and simplified; a gallery step is authored and plotted.
Scripts happen to be `.dmo` files and galleries `.MTH`.

The scripts are Derive 6.1's, named as that version names them, and come from its
installer (`INSTALLER`). The installer is a Wise package, which the Internet Archive
can't open, but Wise stores each file as a raw deflate stream followed by its CRC-32,
at a fixed place in the file. A file is therefore fetched as the byte range its `Piece`
gives, and checked against the CRC. A file a demonstration loads, its `Companion`, is
fetched with it the same way and kept beside it, where the demonstration's `LOAD`
finds it.

The galleries are only on the DOS diskettes, and the DOS copies of the scripts stand in
when the installer can't be had. `SOURCES` are Internet Archive URLs that extract one
file from an archived image: a rar of Derive 4 and a zip of the Derive 3.14 diskette.
Both contain all the DOS demos, so they can be queried in parallel. Derive 4's answer
is preferred: its scripts are nearly Derive 6's (three are the same file, the others
differ in a few names such as `VAR` for `VARIANCE`), while 3.14's are older. The
galleries are the same on both.

`IMAGE` is the whole 3.14 diskette as a single download, a fallback for when the
archive's extractor (which both `SOURCES` depend on) is down. It is about 300 KB rather
than a few, and must be unzipped locally. It is the 3.14 diskette rather than Derive 4
because neither Python's standard library nor a browser can open a rar.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "DEMOS",
    "GALLERIES",
    "IMAGE",
    "INSTALLER",
    "INSTALLER_WHOLE",
    "SCRIPTS",
    "SOURCES",
    "Companion",
    "Demo",
    "Piece",
    "companion_named",
    "named",
]

#: The Internet Archive item holding Derive 6.1's installer, and the installer's path in
#: it.
_ITEM = "derive-6.1-math-software-product-key-3723-vj-28-f-2-vz-5-j-523"
_SETUP = (
    "Derive%206.1%20Math%20Software%20-%20Product%20Key%203723-VJ28-%20F2VZ-5J523.exe"
)

#: Derive 6.1's installer. A byte range of it is served directly, but without the CORS
#: headers a page needs to read it.
INSTALLER = f"https://archive.org/download/{_ITEM}/{_SETUP}"

#: The same installer through the archive's CORS endpoint, which a page can read. It
#: ignores a byte range and sends the whole 7.5 MB, which holds every file a page needs
#: from it.
INSTALLER_WHOLE = f"https://cors.archive.org/cors/{_ITEM}/{_SETUP}"

#: URL templates for a file inside each archived DOS image, most preferred first. The
#: file name is substituted unescaped, which is fine since every DOS name is plain ASCII
#: like `ALGEBRA.DMO`.
SOURCES = (
    "https://archive.org/download/derive-for-dos-v-4/"
    "DERIVE%20for%20DOS%20V4.rar/DERIVE%20for%20DOS%2F{file}",
    "https://archive.org/download/derive314cas/DERIVE_3.14.zip/{file}",
)

#: The whole Derive 3.14 diskette, containing every DOS demonstration. It bypasses the
#: archive's extractor, which does fail in practice: the `derive-v-3` item's extractor
#: has consistently answered 503.
IMAGE = "https://archive.org/download/derive314cas/DERIVE_3.14.zip"

#: Menu headings for the two kinds of demonstration.
SCRIPTS = "Demonstrations"
GALLERIES = "Plot galleries"


@dataclass(frozen=True)
class Piece:
    """Where a file lies in Derive 6.1's installer."""

    #: Offset of its deflate stream in the installer.
    start: int
    #: Length of the deflate stream, which is the file compressed.
    length: int
    #: CRC-32 of the file, as the installer stores it after the stream.
    crc: int


@dataclass(frozen=True)
class Companion:
    """A file a demonstration loads, fetched with it and kept beside it."""

    #: File name, as the demonstration's `LOAD` names it.
    file: str
    #: Where it lies in Derive 6.1's installer.
    piece: Piece


@dataclass(frozen=True)
class Demo:
    """One of the original's demonstration files, and what to call it."""

    #: File name, used for storing it.
    file: str
    #: Menu title, naming the subject.
    title: str
    #: One-word title for the keyboard menu. Its capital letter is the key that selects
    #: it, as in the program's other menus.
    word: str
    #: Its name on the DOS diskettes, for downloading it from them, or None if it isn't
    #: there.
    dos: str | None = None
    #: Where it lies in Derive 6.1's installer, or None if it isn't there.
    piece: Piece | None = None
    #: Whether its steps are drawn rather than simplified.
    plotting: bool = False
    #: The files it loads, fetched with it.
    companions: tuple[Companion, ...] = ()

    @property
    def group(self) -> str:
        """The menu heading it appears under."""
        return GALLERIES if self.plotting else SCRIPTS

    @property
    def urls(self) -> tuple[str, ...]:
        """All URLs the DOS file can be downloaded from, most preferred first.

        The caller is expected to query them in parallel, and to take an answer once
        every URL before it has failed. A demonstration not on the DOS diskettes has
        none.
        """
        if self.dos is None:
            return ()
        return tuple(source.format(file=self.dos) for source in SOURCES)


#: The catalog in menu order: the six scripts in the original's order, then the three
#: galleries.
DEMOS: tuple[Demo, ...] = (
    Demo(
        "Arithmetic.dmo",
        "Arithmetic",
        "Arithmetic",
        "ARITH.DMO",
        Piece(5214130, 489, 0x0397A0D7),
    ),
    Demo(
        "Algebra.dmo",
        "Algebra",
        "alGebra",
        "ALGEBRA.DMO",
        Piece(5213652, 474, 0x5A44CF13),
    ),
    Demo(
        "Trigonometry.dmo",
        "Trigonometry",
        "Trigonometry",
        "TRIG.DMO",
        Piece(5238180, 754, 0x736B0727),
    ),
    Demo(
        "ElementaryFunctions.dmo",
        "Elementary functions",
        "Functions",
        "FUNCTION.DMO",
        Piece(5218758, 1135, 0x6A4DC5F9),
    ),
    Demo(
        "Calculus.dmo",
        "Calculus",
        "Calculus",
        "CALCULUS.DMO",
        Piece(5215793, 752, 0x0D391010),
    ),
    Demo(
        "VectorMatrix.dmo",
        "Vectors and matrices",
        "Matrices",
        "MATRIX.DMO",
        Piece(5238938, 950, 0x2FE9F5CE),
    ),
    Demo("PLOT2D.MTH", "2D plots", "2D-plots", "PLOT2D.MTH", plotting=True),
    Demo(
        "PLOTPARA.MTH", "Parametric plots", "Parametric", "PLOTPARA.MTH", plotting=True
    ),
    Demo("PLOT3D.MTH", "3D plots", "3D-plots", "PLOT3D.MTH", plotting=True),
)


def named(file: str) -> Demo | None:
    """Return the demonstration with file name `file`, or None.

    The match is case-sensitive, against the catalog's names.
    """
    for demo in DEMOS:
        if demo.file == file:
            return demo
    return None


def companion_named(file: str) -> Companion | None:
    """Return the file some demonstration loads with file name `file`, or None.

    The match is case-sensitive, against the catalog's names.
    """
    for demo in DEMOS:
        for companion in demo.companions:
            if companion.file == file:
                return companion
    return None
