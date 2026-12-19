"""Catalog of the demonstrations Transfer Demo offers and where to download them.

Derive shipped six demo scripts (alternating comments and expressions), and its DOS
versions also three galleries of expressions to plot. Derive 6 shipped files its users
contributed too: scripts, each with a utility file it loads, and worksheets. They are
still the best way to show off the program, but they aren't ours to ship, so this
module only lists them: file name, menu title and menu word, group, what a step does,
and where to download them. Both front ends read it: the keyboard menus
(`rederive.ui.menu`) and the page's menu (`rederive.web.demos`).

Fetching lives elsewhere, since the browser (`web/demos.js`) and the desktop
(`rederive.fetch`) download differently. Both share this list.

A script step is authored and simplified, or approximated; a gallery step is authored
and plotted; a worksheet is stepped through as `rederive.model.demonstration` describes.
Scripts are `.dmo` files, galleries `.MTH` and worksheets `.dfw`. A worksheet can be a
gallery too, of the plots its entry picks.

The scripts and worksheets are Derive 6.1's, named as that version names them, and come
from its installer (`INSTALLER`). The installer is a Wise package, which the Internet
Archive can't open, but Wise stores each file as a raw deflate stream followed by its
CRC-32, at a fixed place in the file. A file is therefore fetched as the byte range its
`Piece` gives, and checked against the CRC. A file a demonstration loads, its
`Companion`, is fetched with it the same way and kept beside it, where the
demonstration's `LOAD` finds it. A worksheet has none: its definitions are in it.

Derive's own galleries are only on the DOS diskettes, and the DOS copies of Derive's own
six scripts stand in when the installer can't be had; the contributed files have none.
`SOURCES` are Internet Archive URLs that extract one file from an archived image: a rar
of Derive 4 and a zip of the Derive 3.14 diskette. Both contain all the DOS demos, so
they can be queried in parallel. Derive 4's answer is preferred: its scripts are nearly
Derive 6's (three are the same file, the others differ in a few names such as `VAR` for
`VARIANCE`), while 3.14's are older. The galleries are the same on both.

`IMAGE` is the whole 3.14 diskette as a single download, a fallback for when the
archive's extractor (which both `SOURCES` depend on) is down. It is about 300 KB rather
than a few, and must be unzipped locally. It is the 3.14 diskette rather than Derive 4
because neither Python's standard library nor a browser can open a rar.
"""

from __future__ import annotations

from dataclasses import dataclass

from rederive.model.demonstration import Action, Pick

__all__ = [
    "CONTRIBUTED",
    "DEMOS",
    "DERIVE",
    "GROUPS",
    "IMAGE",
    "INSTALLER",
    "INSTALLER_WHOLE",
    "PLOTS",
    "SOURCES",
    "WORKSHEETS",
    "Companion",
    "Demo",
    "Group",
    "Piece",
    "companion_named",
    "grouped",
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


@dataclass(frozen=True)
class Group:
    """Demonstrations listed together: a submenu of Transfer Demo, and a heading of the
    page's menu."""

    #: The word on Transfer Demo that opens its submenu. Its capital letter is the key
    #: that selects it.
    word: str
    #: Its heading on the page's menu.
    heading: str
    #: What it holds, for the message line while its word is highlighted.
    about: str
    #: What each of its demonstrations is, after the demonstration's title on the
    #: message line and its file name on the page.
    each: str


#: The groups, in menu order.
DERIVE = Group(
    "Derive",
    "Demonstrations",
    "Derive's own demonstrations",
    "one of Derive's own demonstrations",
)
PLOTS = Group(
    "Plots",
    "Plot galleries",
    "Galleries of plots from Derive and its users",
    "a plot gallery",
)
CONTRIBUTED = Group(
    "Contributed",
    "From Derive's users",
    "Demonstrations contributed by Derive's users",
    "a demonstration from Derive's users",
)
WORKSHEETS = Group(
    "Worksheets",
    "Worksheets",
    "Worksheets contributed by Derive's users",
    "a worksheet from Derive's users",
)
GROUPS = (DERIVE, PLOTS, CONTRIBUTED, WORKSHEETS)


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
    #: The group it is listed in.
    group: Group
    #: Where it lies in Derive 6.1's installer, or None if it isn't there.
    piece: Piece | None = None
    #: Its name on the DOS diskettes, for downloading it from them, or None if it isn't
    #: there.
    dos: str | None = None
    #: What a step does with an expression it computes: Simplify, Plot for a gallery,
    #: or Approximate for a worksheet that leaves that to its reader (see
    #: `rederive.model.demonstration`).
    action: Action = Action.SIMPLIFY
    #: The files it loads, fetched with it.
    companions: tuple[Companion, ...] = ()
    #: Of a worksheet, the expressions to show, in order, or none to step through all of
    #: it.
    picks: tuple[Pick, ...] = ()

    @property
    def plotting(self) -> bool:
        """Whether its steps are drawn rather than computed."""
        return self.action is Action.PLOT

    @property
    def approximate(self) -> bool:
        """Whether its steps are approximated rather than simplified."""
        return self.action is Action.APPROXIMATE

    @property
    def about(self) -> str:
        """What it is, for the message line while its word is highlighted."""
        return f"{self.title}, {self.group.each}"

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


def _derive(file: str, title: str, word: str, dos: str, piece: Piece) -> Demo:
    """One of Derive's own six scripts, with its DOS copy."""
    return Demo(file, title, word, DERIVE, piece, dos)


def _gallery(file: str, title: str, word: str) -> Demo:
    """One of the DOS galleries, named as on the diskette."""
    return Demo(file, title, word, PLOTS, dos=file, action=Action.PLOT)


def _contributed(
    file: str, title: str, word: str, piece: Piece, *companions: Companion
) -> Demo:
    """A script contributed by one of Derive's users, with the files it loads."""
    return Demo(file, title, word, CONTRIBUTED, piece, companions=companions)


def _worksheet(
    file: str, title: str, word: str, piece: Piece, action: Action = Action.SIMPLIFY
) -> Demo:
    """A worksheet contributed by one of Derive's users."""
    return Demo(file, title, word, WORKSHEETS, piece, action=action)


def _picked(file: str, title: str, word: str, piece: Piece, *picks: Pick) -> Demo:
    """A gallery of plots picked from a worksheet of one of Derive's users.

    A pick's caption is in the words the worksheet has for the plot or for the functions
    that make it. The text just above a plot is often no caption but an instruction, to
    choose some command of Derive for Windows's plot window.
    """
    return Demo(file, title, word, PLOTS, piece, action=Action.PLOT, picks=picks)


def _approximated(number: int, caption: str, *definitions: str) -> Pick:
    """A pick of a worksheet that asks for Derive's Approximate Before Plotting.

    Its solids are matrices of points with sines and roots in them. Simplifying those
    exactly can take minutes, and approximating them takes seconds.
    """
    return Pick(number, caption, definitions, approximate=True)


#: The utility file both tensor demonstrations load.
_TENSORS = Companion("TensorAlgebra.mth", Piece(5551265, 4021, 0x9D4A9C8F))

#: The catalog in menu order: Derive's six scripts in the original's order, its three
#: galleries and those picked from worksheets, then the files Derive's users
#: contributed, the two tensor scripts first and the subjects of the scripts before the
#: worksheets.
DEMOS: tuple[Demo, ...] = (
    _derive(
        "Arithmetic.dmo",
        "Arithmetic",
        "Arithmetic",
        "ARITH.DMO",
        Piece(5214130, 489, 0x0397A0D7),
    ),
    _derive(
        "Algebra.dmo",
        "Algebra",
        "alGebra",
        "ALGEBRA.DMO",
        Piece(5213652, 474, 0x5A44CF13),
    ),
    _derive(
        "Trigonometry.dmo",
        "Trigonometry",
        "Trigonometry",
        "TRIG.DMO",
        Piece(5238180, 754, 0x736B0727),
    ),
    _derive(
        "ElementaryFunctions.dmo",
        "Elementary functions",
        "Functions",
        "FUNCTION.DMO",
        Piece(5218758, 1135, 0x6A4DC5F9),
    ),
    _derive(
        "Calculus.dmo",
        "Calculus",
        "Calculus",
        "CALCULUS.DMO",
        Piece(5215793, 752, 0x0D391010),
    ),
    _derive(
        "VectorMatrix.dmo",
        "Vectors and matrices",
        "Matrices",
        "MATRIX.DMO",
        Piece(5238938, 950, 0x2FE9F5CE),
    ),
    _gallery("PLOT2D.MTH", "2D plots", "2D-plots"),
    _gallery("PLOTPARA.MTH", "Parametric plots", "Parametric"),
    _gallery("PLOT3D.MTH", "3D plots", "3D-plots"),
    # The symmetry patterns at the end are made by functions such as plane14, each built
    # from a dozen others, so only the shapes they repeat are shown, and the caption of
    # the first plot that calls one says what it does.
    _picked(
        "2D-plotPatterns.dfw",
        "Tiling patterns",
        "Tilings",
        Piece(5353429, 16322, 0x9E257F09),
        Pick(62, "A pattern based on squares", ("tile_", "squares")),
        Pick(63, "Squares with x^2 and y^2 for x and y"),
        Pick(65, "Squares with quadratics for x and y"),
        Pick(70, "A pattern restricted to a region"),
        Pick(59, "A pattern with absolute values"),
        Pick(69, "Squares with tangents and sines"),
        Pick(68, "Squares with sines for x and y"),
        Pick(60, "Patchwork patterns, overlaid", ("patches",)),
        Pick(61, "A patchwork pattern, rotated", ("sub_", "rot_", "rotate")),
        Pick(64, "Squares with x^2 and y^2, rotated"),
        Pick(
            39,
            "plane14 repeats a shape over a triangle grid, turned 3 ways and mirrored",
            ("flower",),
        ),
        Pick(41, "plane17 turns it 6 ways instead of 3: petals", ("petal",)),
        Pick(
            47, "Plane14 is plane14 for lines as well as regions, here y <= |SIN(xy)|"
        ),
        Pick(55, "Plane14 with the unit square: rhombuses in two colors", ("squ_",)),
        Pick(
            52,
            "Plane1 repeats on a square grid, Displace shifts, Cc turns a leaf 4 ways",
            ("leaf",),
        ),
    ),
    # The functions that do the work, such as ZSCAN, have definitions too long to be read
    # here, and the tables of numbers a body is made from would fill screens, so the
    # caption of the first plot that uses one says what it is.
    _picked(
        "BodyscanPlots.dfw",
        "Scanned bodies",
        "Bodies",
        Piece(5388415, 14627, 0x6EB1BDC9),
        _approximated(
            23, "ZSCAN joins circles, each with its size and height: a cone", "circ"
        ),
        _approximated(25, "A sphere: the circle, scaled by a sine"),
        _approximated(
            30, "ZSCAN with bottlelist, a table of 17 radii and heights: a bottle"
        ),
        _approximated(
            34,
            "SEE_THROUGH draws the bottle's lines of latitude and longitude",
            "SEE_THROUGH",
        ),
        _approximated(
            43,
            "An inkpot: varyz lists sizes and heights, select a circle or square for each",
        ),
        _approximated(
            4,
            "XXYSCAN fills a letter T with strips, ZSCAN makes its sides",
            "t_fill",
            "t_outline",
        ),
        _approximated(
            9, "XYLISTSCAN fills a letter O between outlines", "o_outer", "o_inner"
        ),
        _approximated(
            49, "CURVE_CHASE carries a circle along a curve: a torus", "torus_"
        ),
        _approximated(52, "Circles that grow as CURVE_CHASE carries them up a spiral"),
        _approximated(53, "A segment, half turned on its way: a Mobius strip"),
        _approximated(61, "PARA_SCAN joins a point, a curve and a point with panels"),
        _approximated(60, "A surface between three curves"),
        _approximated(63, "A cone cut by the plane z = x/2", "ellipse_slice"),
        _approximated(
            108, "SPACE_TRAN maps a slanted grid onto a cone", "CONE", "spiralcone"
        ),
        _approximated(
            109, "RPOLY makes a square and STR stretches it: diamonds on a spiral cone"
        ),
        _approximated(
            77,
            "XY_COVER copies a square over a grid, and SPACE_TRAN puts it on a sphere",
            "SPHERE",
            "scc1_",
            "spherepat1",
        ),
        _approximated(
            99,
            "toruspat covers a torus the same way, here with stretched octagons",
            "TORUS",
            "toruspat",
        ),
        _approximated(
            104,
            "spheredspiral makes one spiral strip from pole to pole, ROT turns 18 copies",
            "spheredspiral",
        ),
    ),
    _picked(
        "UniformPolyhedra.dfw",
        "Uniform polyhedra",
        "pOlyhedra",
        Piece(5420959, 23189, 0xFA66CFF3),
        _approximated(
            41,
            "An octahedron: a triangle, turned 8 ways",
            "CYCLIC",
            "OCTA_FACETRAN",
            "octahedron",
        ),
        _approximated(110, "A solid of squares and triangles", "rhombicuboctahedron"),
        _approximated(137, "A snub cube: squares among triangles", "snub_cube"),
        _approximated(82, "Hexagons and pentagons: a soccer ball", "trunc_icosahedron"),
        _approximated(117, "A solid with three kinds of faces", "rhombicosidodecahedron"),
        _approximated(
            100,
            "SEE_THROUGH draws only edges: a solid and its dual",
            "SEE_THROUGH",
            "cuboctahedron_frame",
            "dual_cuboctahedron_frame",
        ),
        _approximated(
            47,
            "STAR_FACE raises the center of a face: a star cube",
            "CUBE_FACETRAN",
            "star_cube",
        ),
        _approximated(105, "A solid with its pentagons raised", "star_icosidodecahedron"),
        _approximated(
            132,
            "Face centers out at radius 5 make a spiked frame, in at 2 a dimpled solid",
            "star_trunc_icosidodecahedron",
            "star_trunc_icosidodecahedron_frame",
        ),
        _approximated(
            175,
            "A dodecahedron with stars for faces",
            "DODECA_FACETRAN",
            "small_stellated_dodecahedron",
        ),
        _approximated(186, "The great icosahedron", "great_icosahedron"),
    ),
    _contributed(
        "TensorAlgebra1.dmo",
        "Tensor algebra",
        "Tensors",
        Piece(5555290, 1975, 0x5BA2CFD4),
        _TENSORS,
    ),
    _contributed(
        "TensorAlgebra2.dmo",
        "The Schwarzschild metric",
        "Metric",
        Piece(5557269, 1224, 0x8EDC4E76),
        _TENSORS,
    ),
    _contributed(
        "SimplexMethod.dmo",
        "The simplex method",
        "Simplex",
        Piece(5511249, 1104, 0x7C99CA08),
        Companion("SimplexMethod.mth", Piece(5512357, 1450, 0x0CAEE5CB)),
    ),
    _contributed(
        "Substitution.dmo",
        "Solving equations by substitution",
        "sUbstitution",
        Piece(5306853, 1017, 0x948E6271),
        Companion("Substitution.mth", Piece(5309204, 988, 0xE5AD3F74)),
    ),
    _contributed(
        "MultiValuedLogic.dmo",
        "Multi-valued logic",
        "Logic",
        Piece(5265904, 669, 0x631E19DC),
        Companion("MultiValuedLogic.mth", Piece(5268341, 868, 0xF056C639)),
    ),
    _contributed(
        "EulerMaclaurinSummation.dmo",
        "Euler-Maclaurin summation",
        "Euler",
        Piece(5520312, 921, 0x06A5E599),
        Companion("EulerMaclaurinSummation.mth", Piece(5521772, 334, 0x47AF74EB)),
    ),
    _worksheet(
        "MultipleIntegration.dfw",
        "Multiple integrals",
        "Integrals",
        Piece(5320918, 7841, 0x679BC58C),
    ),
    _worksheet(
        "ErrorCorrectingCodes.dfw",
        "Error-correcting codes",
        "Codes",
        Piece(5255638, 10262, 0xD00DAE0F),
    ),
    _worksheet(
        "SolvePlus.dfw",
        "Minimization and Newton's method",
        "Minimization",
        Piece(5302325, 4524, 0xDEF8999F),
        Action.APPROXIMATE,
    ),
    _worksheet(
        "ProbabilityDistributions.dfw",
        "F, t and chi-square distributions",
        "Distributions",
        Piece(5473761, 5755, 0xF91E1426),
    ),
)


def grouped(group: Group) -> tuple[Demo, ...]:
    """The demonstrations in `group`, in menu order."""
    return tuple(demo for demo in DEMOS if demo.group == group)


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
