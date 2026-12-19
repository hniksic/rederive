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
from rederive.plot.protocol import Camera, Frame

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

    The worksheet's own text is left out: it is long and terse, and mixed with
    instructions for the menus of Derive for Windows. Notes explain in their place, in
    words of our own checked against the worksheet's definitions: one at the start says
    what the gallery is about, and one where a function or an idea first appears says
    what its arguments are, what it does with them, and how the numbers of the
    expression make the picture. A plot that only varies what has been explained has
    none. A note is a few lines, so that it, the definitions and the expression are on
    a screen of 80 by 24 together wherever they fit on one at all.

    A pick with a note has a caption that only names the picture; one without says in
    its caption what is new in it.

    A definition is shown where it can be read for itself. One that rests on a chain of
    helpers, or a table of numbers that would fill a screen, is left in force unshown,
    and the note says what it does.
    """
    return Demo(file, title, word, PLOTS, piece, action=Action.PLOT, picks=picks)


#: What a picture of the Venn diagrams' circles shows: they reach from -3.95 to 3.95
#: across and from -3.45 to 3.95 up.
_VENN = Frame(-4.5, 4.5, -4.0, 4.5)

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
    # The symmetry patterns at the end are made by functions such as plane14, each
    # resting on a dozen others, so only the shapes they repeat are shown.
    _picked(
        "2D-plotPatterns.dfw",
        "Tiling patterns",
        "Tilings",
        Piece(5353429, 16322, 0x9E257F09),
        Pick(
            62,
            "A checkerboard",
            ("tile_", "squares"),
            note="Each plot here shades a region: the points of the plane where a "
            "condition holds. squares(u, v, s), by way of tile_, holds where MOD(u, "
            "2s) and MOD(v, 2s) are both below s or both above it. With u = x, v = y "
            "and s = 1 that is a checkerboard of unit squares. u and v can be any "
            "formulas in x and y, as the plots after this one show.",
        ),
        Pick(63, "Squares with x^2 and y^2 for x and y"),
        Pick(65, "Squares with quadratics for x and y"),
        Pick(70, "A pattern restricted to a region"),
        Pick(
            59,
            "A pattern with absolute values",
            note="tile_(u, v, j, k, m, n), which squares uses, can be given sizes of "
            "its own: MOD(u, m) is compared with j and MOD(v, n) with k, and a point "
            "is shaded where both are above or both below. Here u repeats every 1 and "
            "is compared with 0.2, v every 2 and is compared with 0.4.",
        ),
        Pick(69, "Squares with tangents and sines"),
        Pick(68, "Squares with sines for x and y"),
        Pick(
            60,
            "Patchwork patterns, overlaid",
            ("patches",),
            note="patches(j, k, m, n) is tile_ with u = x and v = y: a patchwork of "
            "rectangles that repeats every m across and every n up, the shading "
            "changing at j across and k up. Here VECTOR makes seven of them, for j = k "
            "from 0.1 to 0.7, drawn over each other.",
        ),
        Pick(
            61,
            "A patchwork pattern, rotated",
            ("sub_", "rot_", "rotate"),
            note="rotate(u, α) turns a region u about the origin by the angle α. sub_ "
            "substitutes rot_(α)·[x, y] for x and y, so that a point is shaded where "
            "turning it back by α puts it in u. Here patches(2, 1, 3, 2) is turned by "
            "π/6.",
        ),
        Pick(64, "Squares with x^2 and y^2, rotated"),
        Pick(
            39,
            "Flowers on a triangle grid",
            ("flower",),
            note="The rest are symmetry patterns. plane14(u, s) repeats the part of "
            "region u inside a rhombus of side s, with angles of 60 and 120 degrees, "
            "over the whole plane, turns the result three ways, and adds its mirror "
            "image in the x-axis as a second region. Here u is flower, a dot and a "
            "disc, and s = 3.",
        ),
        Pick(41, "plane17 turns it 6 ways instead of 3: petals", ("petal",)),
        Pick(
            47, "Plane14 is plane14 for lines as well as regions, here y <= |SIN(xy)|"
        ),
        Pick(55, "Plane14 with the unit square: rhombuses in two colors", ("squ_",)),
        Pick(
            52,
            "Flowers on a checkerboard",
            ("leaf",),
            note="Plane1(u, 2, 2, 0) repeats u on a grid of squares of side 2, and "
            "Displace(u, [1, 1]) moves u by [1, 1]: the unit square, repeated and "
            "repeated again moved, makes a checkerboard. Cc(leaf, 4) turns leaf, where "
            "two discs overlap, four ways into a flower, which Displace centers in the "
            "unit square, to be repeated the same way.",
        ),
    ),
    # The functions that do the work, such as ZSCAN, rest on chains of helpers, and the
    # tables of numbers a body is made from would fill screens, so neither is shown, and
    # the note of the first plot that uses one says what it does.
    _picked(
        "BodyscanPlots.dfw",
        "Scanned bodies",
        "Bodies",
        Piece(5388415, 14627, 0x6EB1BDC9),
        Pick(
            23,
            "A cone",
            ("circ",),
            note="A body scan builds a solid out of slices. ZSCAN(u, v) takes an "
            "outline u, a list of points, and a list v of [size, height] pairs. It "
            "puts a copy of the outline at each height, scaled to that size, and the "
            "plot joins neighboring copies with panels.\n"
            "Here the outline is circ(20), a circle of 20 straight sides. Size 0 at "
            "height 1, size 1 at height 0, then size 0 at height 0 to close the base: "
            "a cone.",
        ),
        Pick(25, "A sphere: the circle, scaled by a sine"),
        Pick(30, "ZSCAN with bottlelist, a table of 17 radii and heights: a bottle"),
        Pick(
            34,
            "SEE_THROUGH draws the bottle's lines of latitude and longitude",
            ("SEE_THROUGH",),
        ),
        Pick(
            43,
            "An inkpot",
            note="ZSCAN(u, v, w) takes a list u of outlines with the same number of "
            "points, and a list w that says which outline each pair of v uses.\n"
            "Here circX is a circle and squaX a square, of 17 points each, and varyz "
            "holds 9 pairs. select picks the circle for the first three and the square "
            "for the rest: a round neck on a square pot.",
        ),
        Pick(
            4,
            "A letter T",
            ("t_fill", "t_outline"),
            note="XXYSCAN fills a flat shape given as rows: each [x0, x1, y] of t_fill "
            "is the line from x0 to x1 at that y, and the strips between neighboring "
            "lines make a T. Given [size, height] pairs, it draws the T at each "
            "height, here 0 and 1; a negative size reverses the order of the rows. "
            "ZSCAN of the T's outline makes the sides.",
        ),
        Pick(
            9,
            "A letter O",
            ("o_outer", "o_inner"),
            note="XYLISTSCAN fills between two outlines with the same number of "
            "points, joining each point of one to the same point of the other: here "
            "the outer and inner edges of an O. As XXYSCAN does, it draws the filling "
            "at each [size, height] pair, and ZSCAN of both outlines makes the walls. "
            "The O has size 1 at height 0 and 1.5 at height -1: it widens downward.",
        ),
        Pick(
            49,
            "A torus",
            ("torus_",),
            note="CURVE_CHASE(o, v, c, s) carries an object o along a curve c with "
            "parameter s. Each [size, s] pair of v puts a copy of o, scaled to that "
            "size, at that point of the curve, turned to stand across it.\n"
            "Here o is ZSCAN(circ(12), 0), a circle of 12 sides, and c a circle of "
            "radius 4. A copy at every step of π/12 in s makes a torus.",
        ),
        Pick(52, "Circles that grow as CURVE_CHASE carries them up a spiral"),
        Pick(
            53,
            "A Mobius strip",
            note="A fifth argument r turns the object as it goes, by r times the "
            "parameter. Here the object is a segment, the fourth argument names θ as "
            "the parameter, and r = 0.5: as θ goes once round the ellipse, from -π to "
            "π, the segment makes half a turn, which gives a Mobius strip.",
        ),
        Pick(
            55,
            "A Klein bottle",
            ("kbottle",),
            camera=Camera(elevation=45.0, azimuth=165.0),
            note="kbottle(o) chases o along two curves that run from [-3.2, 0, -3.2], "
            "at size 1.6, to [4, 0, 4], at size 1. Along one the size stays 1.6 until "
            "the end: the body. Along the other it narrows to 0.7: the neck. The "
            "curves cross at s = 2, so near there the neck passes through the body's "
            "wall, as a Klein bottle's must in three dimensions. o is a circle of 10 "
            "sides.",
        ),
        Pick(
            56,
            "SEE_THROUGH shows the neck passing through the wall",
            camera=Camera(elevation=45.0, azimuth=195.0),
        ),
        Pick(
            61,
            "Two points and a curve, joined",
            note="PARA_SCAN(u, n, r) joins curves with panels. u lists triples [curve, "
            "start, end], each curve traced from start to end of its parameter and cut "
            "into n pieces, and a panel joins each piece to the same piece of the next "
            "curve. With r > 1 there is a panel only every r pieces, so they stand "
            "apart.\n"
            "Here the point [0, 0, 5], a sine wave and the point [0, 0, -5], in 64 "
            "pieces, a panel every 2.3 pieces.",
        ),
        Pick(60, "A surface between three curves"),
        Pick(63, "A cone cut by the plane z = x/2", ("ellipse_slice",)),
        Pick(
            108,
            "A spiral cone",
            ("CONE", "spiralcone"),
            note="XY_COVER(o, [a, b, m], [c, d, n]) puts copies of o on a grid, from a "
            "to b in steps of m across and from c to d in steps of n up. "
            "SPACE_TRAN(cc, sp, θ, φ, r) bends such a covering onto a surface: each "
            "point's x, y and z become θ, φ and r of sp.\n"
            "spiralcone puts points on a grid, -π to π across and -5 to 5 up, and maps "
            "it with CONE: across goes round, up goes along the cone. SHEAR first "
            "shifts each row across by half its height, which makes the rows spiral.",
        ),
        Pick(
            109, "RPOLY makes a square and STR stretches it: diamonds on a spiral cone"
        ),
        Pick(
            77,
            "XY_COVER copies a square over a grid, and SPACE_TRAN puts it on a sphere",
            ("SPHERE", "scc1_", "spherepat1"),
        ),
        Pick(
            99,
            "toruspat covers a torus the same way, here with stretched octagons",
            ("TORUS", "toruspat"),
        ),
        Pick(
            104,
            "spheredspiral makes one spiral strip from pole to pole, ROT turns 18 copies",
            ("spheredspiral",),
        ),
    ),
    _picked(
        "UniformPolyhedra.dfw",
        "Uniform polyhedra",
        "pOlyhedra",
        Piece(5420959, 23189, 0xFA66CFF3),
        Pick(
            41,
            "An octahedron",
            ("CYCLIC", "OCTA_FACETRAN", "octahedron"),
            note="A uniform polyhedron has regular polygons for faces, alike at every "
            "corner. These are made of faces on the unit sphere, copied by turning: "
            "CYCLIC(x, n) turns x to n places about the z-axis, AROT(x, axis, angle) "
            "gives x and x turned about the axis. octahedron turns the triangle [0, 0, "
            "1], [0, 1, 0], [1, 0, 0] 4 ways, then all 4 over: 8 faces.",
        ),
        Pick(
            110,
            "A rhombicuboctahedron",
            ("rhombicuboctahedron",),
            note="Most uniform polyhedra have faces of more than one kind, each kind "
            "put in place by a function of its own. rhombicuboctahedron lists two: "
            "rhombicuboctahedron_squares, 18 squares, and "
            "rhombicuboctahedron_triangles, 8 triangles.",
        ),
        Pick(137, "A snub cube: squares among triangles", ("snub_cube",)),
        Pick(82, "Hexagons and pentagons: a soccer ball", ("trunc_icosahedron",)),
        Pick(117, "A solid with three kinds of faces", ("rhombicosidodecahedron",)),
        Pick(
            100,
            "A cuboctahedron and its dual, as frames",
            ("SEE_THROUGH", "cuboctahedron_frame", "dual_cuboctahedron_frame"),
            note="cuboctahedron_frame draws the solid's edges only, with SEE_THROUGH, "
            "so that the far side shows through. A name starting with dual_ is the "
            "solid's dual, which has a face for each corner of the solid: the "
            "cuboctahedron's 12 corners make the 12 faces of its dual, drawn here with "
            "it.",
        ),
        Pick(
            47,
            "A star cube",
            ("CUBE_FACETRAN", "star_cube"),
            note="STAR_FACE(i, j, a, b, n) makes a face with its center pulled out to "
            "a point: n corners, starting from the direction a and turned about the "
            "axis b, on the sphere of radius i, and the center on the sphere of radius "
            "j. star_cube puts such a square, with i = 1.5 and j = 5, on each of the 6 "
            "sides of a cube with CUBE_FACETRAN: a cube with a spike on each face.",
        ),
        Pick(105, "A solid with its pentagons raised", ("star_icosidodecahedron",)),
        Pick(
            132,
            "Face centers out at radius 5 make a spiked frame, in at 2 a dimpled solid",
            ("star_trunc_icosidodecahedron", "star_trunc_icosidodecahedron_frame"),
        ),
        Pick(
            175,
            "A small stellated dodecahedron",
            ("DODECA_FACETRAN", "small_stellated_dodecahedron"),
            note="The last two are regular but not convex: their faces cut through "
            "each other. small_stellated_dodecahedron puts a five-pointed star, "
            "small_stellaface_dodecahedron, on each of the 12 faces of a dodecahedron, "
            "with DODECA_FACETRAN.",
        ),
        Pick(186, "The great icosahedron", ("great_icosahedron",)),
    ),
    # The worksheet's numbers and letters, to be dragged into the regions by hand, are
    # left out. The regions are drawn over the three circles, and all of it in a frame
    # that holds the circles, which the default framing cuts at the top and bottom.
    _picked(
        "VennDiagrams.dfw",
        "Venn diagrams",
        "Venn",
        Piece(5451704, 21186, 0x93738644),
        Pick(
            1,
            "Two circles",
            ("A", "B"),
            frame=_VENN,
            note="A Venn diagram draws sets as regions and shades what a set operation "
            "makes of them. Here a set is the inside of a circle, an inequality in x "
            "and y. A is the inside of the left circle, of radius √6 around (-3/2, -1), "
            "and B of the right one, around (3/2, -1). The plot draws their outlines.",
        ),
        Pick(
            2,
            "Three circles",
            ("C",),
            frame=_VENN,
            note="C is the inside of a third circle of radius √6, around (0, 3/2), above "
            "the other two. The three outlines cut the plane into eight parts: inside "
            "all three circles, inside two, inside one, and outside them all.",
        ),
        Pick(
            7,
            "A ∩ B ∩ C: inside all three circles",
            note="From here each plot shades a set over the three circles. ∩ is "
            "intersection, the points in both sets; ∪ is union, the points in either; "
            "a backquote after a set is its complement, the points not in it. ∩ binds "
            "tighter than ∪.",
            over=True,
        ),
        Pick(12, "A ∩ B` ∩ C`: inside A, but neither B nor C", over=True),
        Pick(9, "(A` ∩ B) ∪ C`: inside B but not A, or outside C", over=True),
        Pick(14, "(A ∪ B ∪ C)`: outside all three circles", over=True),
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
