"""Messages exchanged between the app and the plot host.

Like `engine/boundary.py`, this module imports no sympy, numpy or Qt, so the app can
build an `Add` without loading either.

All messages are picklable data sent over a multiprocessing pipe. A request gets a
cheap synchronous reply (an acknowledgement, a window number, or a refusal message),
and the heavy work happens in the host afterwards. Later outcomes, such as a window
closed by the user or a curve that failed to evaluate, arrive as separate events.

`PlotKind` covers every plot kind in the design, including any not yet drawable, so
the app can classify an expression and name it in a refusal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from rederive.engine.boundary import Allowed
from rederive.engine.context import Context
from rederive.model.expr import Node
from rederive.syntax import ParseState

__all__ = [
    "Add",
    "Camera",
    "Closed",
    "Describe",
    "Done",
    "Event",
    "Frame",
    "Member",
    "Open",
    "Options",
    "PlotInfo",
    "PlotKind",
    "Placed",
    "Prefer",
    "Preferred",
    "Refused",
    "Release",
    "Reply",
    "Request",
    "Shutdown",
    "Stepped",
    "Subject",
    "Traced",
    "Trouble",
    "WindowInfo",
    "WindowKind",
    "Windows",
    "DRAWN",
    "PARAMETRIZED",
    "SHAPES",
    "SPATIAL",
    "UNDRAWN",
    "dimension",
    "titled",
]

#: Message ids that are not request numbers: the host's one-time startup handshake,
#: and the tag of asynchronous events. Negative so they can't clash with requests.
READY = -1
EVENT = -2


class PlotKind(StrEnum):
    """How a classified expression is drawn.

    The kind is both the classification (design section 5) and the drawing instruction.
    That's why a 3D family is its own kind: one `Add` carries one expression, and the
    kind says how to read it.

    A parametric surface and a space curve are three-vectors `[x, y, z]` in two
    parameters and in one; unlike a surface, they are drawn as points in space rather
    than as a height over the floor. An implicit surface is an equation in three
    variables, drawn where its two sides are equal, as an implicit curve is in two.

    `POINTS` is the 3D counterpart of `DATA`: points `[x, y, z]` given as numbers, whose
    arrangement says how they are drawn (see `evaluate.figure`). A whole vector of
    such shapes, nested to any depth, is one plot.

    Classification never produces `POLAR`, and no `Add` carries it. Polar coordinates
    are those of a 2D window, which reads every plot in them (see `Plot.reread`); the
    kind marks the plots in its list that are one polar coordinate as a function of
    the other, as a function curve and an equation solved for one variable are.
    """

    CURVE = "curve"
    FAMILY = "family"
    PARAMETRIC = "parametric"
    POLAR = "polar"
    DATA = "data"
    IMPLICIT = "implicit"
    REGION = "region"
    SURFACE = "surface"
    SURFACES = "surfaces"
    PARAMETRIC_SURFACE = "parametric surface"
    SPACE_CURVE = "space curve"
    IMPLICIT_SURFACE = "implicit surface"
    POINTS = "points"


class WindowKind(StrEnum):
    """The kind of window a plot needs. Each window holds plots of one kind."""

    TWO_D = "2D"
    THREE_D = "3D"


#: The window kind for each plot kind, which decides whether a plot goes to a 2D or a
#: 3D window.
DIMENSION: dict[PlotKind, WindowKind] = {
    PlotKind.CURVE: WindowKind.TWO_D,
    PlotKind.FAMILY: WindowKind.TWO_D,
    PlotKind.PARAMETRIC: WindowKind.TWO_D,
    PlotKind.POLAR: WindowKind.TWO_D,
    PlotKind.DATA: WindowKind.TWO_D,
    PlotKind.IMPLICIT: WindowKind.TWO_D,
    PlotKind.REGION: WindowKind.TWO_D,
    PlotKind.SURFACE: WindowKind.THREE_D,
    PlotKind.SURFACES: WindowKind.THREE_D,
    PlotKind.PARAMETRIC_SURFACE: WindowKind.THREE_D,
    PlotKind.SPACE_CURVE: WindowKind.THREE_D,
    PlotKind.IMPLICIT_SURFACE: WindowKind.THREE_D,
    PlotKind.POINTS: WindowKind.THREE_D,
}


def dimension(kind: PlotKind) -> WindowKind:
    """The kind of window `kind` is drawn in."""
    return DIMENSION[kind]


#: The kinds windows can draw, currently all of them. Both sides refuse plots of other
#: kinds. It is kept so that future kinds can be recognized before they are drawable and
#: named in the refusal.
DRAWN = frozenset(PlotKind)

#: Kinds drawn over a parameter, to which the 2D window's range fields apply. They are
#: drawn over one turn until the fields say otherwise.
PARAMETRIZED = frozenset({PlotKind.PARAMETRIC, PlotKind.POLAR})

#: Kinds drawn as points in space rather than as a height over the domain. A parametric
#: surface and a space curve have parameters of their own, to which the 3D window's
#: parameter fields apply: each runs over one turn until the fields say otherwise. The
#: points of numeric shapes are given, so nothing is sampled.
SPATIAL = frozenset(
    {PlotKind.PARAMETRIC_SURFACE, PlotKind.SPACE_CURVE, PlotKind.POINTS}
)

#: Kinds that are shapes in space, drawn at one scale on all three axes, so that a
#: sphere is round: the spatial kinds, and implicit surfaces, which are sampled over
#: the box (see `view.boxed`).
SHAPES = SPATIAL | {PlotKind.IMPLICIT_SURFACE}

#: Refusal for a kind not in `DRAWN`, naming the recognized kind.
UNDRAWN = "{kind} plots are not implemented yet"


#: Window titles, and the mark of the active window, which receives the next plot.
#: Windows are titled by their contents, which is what tells them apart in the taskbar
#: and alt-tab list. Windows with the same contents share a title; the window number
#: is only a protocol key and doesn't appear in it.
TITLE = {WindowKind.TWO_D: "Rederive plot", WindowKind.THREE_D: "Rederive 3D plot"}
CURRENT_MARK = " (current)"

#: Maximum length of a title's contents before truncation with "...", to fit a taskbar
#: button.
TITLE_WIDTH = 60


def titled(kind: WindowKind, contents: Sequence[str] = (), current: bool = False) -> str:
    """The window title of a plot window, listing its plots.

    An empty window is titled by its kind alone.
    """
    text = ", ".join(contents)
    if len(text) > TITLE_WIDTH:
        text = text[: TITLE_WIDTH - 3].rstrip() + "..."
    title = f"{text} - {TITLE[kind]}" if text else TITLE[kind]
    return title + CURRENT_MARK if current else title


@dataclass(frozen=True)
class Member:
    """How one member of a family or a vector of surfaces is drawn.

    The kind and variables are those of the member alone, so `x = 4` in
    `[x = 4, x - 6, x^2]` is an implicit curve beside two functions of x, and each row
    of a matrix of three columns is a parametric surface or a space curve in its own
    parameters. `sliders` are the ones of the whole expression that the member holds, and
    `axes` as in `Options`.
    """

    kind: PlotKind
    variables: tuple[str, ...] = ()
    vertical: str = ""
    sliders: tuple[str, ...] = ()
    axes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Camera:
    """A 3D camera position: elevation, azimuth and distance, as a 3D window's camera
    dialog shows them.

    The angles are in degrees: the elevation above the floor, and the azimuth around
    the vertical axis from the x axis, so that azimuth 0 looks from the positive x side.
    A distance of zero means "keep the current distance": the plane presets only rotate
    the camera.
    """

    elevation: float
    azimuth: float
    distance: float = 0.0


@dataclass(frozen=True)
class Frame:
    """A rectangle of the plane for a 2D window to show: x from `left` to `right` and y
    from `bottom` to `top`, at equal scales, so that one of the ranges is widened to
    the window's shape."""

    left: float
    right: float
    bottom: float
    top: float


@dataclass(frozen=True)
class Options:
    """Optional per-kind extras of an `Add`.

    `variables` are the expression's variables in axis order: the abscissa of a curve,
    the parameter of a parametric or polar curve, the two horizontal axes of a surface,
    or the parameters of a parametric surface or space curve. The host lambdifies over
    them, and the window labels axes with those that are axes.

    `vertical` is the vertical axis name if the expression gives one, like the `z` of
    `z = x^2 + y^2`.

    `sliders` are the expression's other variables, each set by a slider of the window.

    `axes` are the names along the axes of an implicit curve or a region in one variable
    or none, horizontal first: the variable, and a name that the expression doesn't hold
    for an axis along which nothing varies.

    `turned` are the variables the user put on the angle and the distance of polar
    coordinates, "" for either that is left to the usual reading (see `Plot.curve`).

    `texts` are the one-line renderings of a family's elements, made like `text` (see
    `model.plotting.drawn`). `members` says how each element is drawn; without it, every
    element is a curve or a surface in `variables`.

    The rest describe how a data plot draws its points. None means "use the
    preferences", filled in by the host from the last `Prefer` it received.
    """

    variables: tuple[str, ...] = ()
    vertical: str = ""
    texts: tuple[str, ...] = ()
    members: tuple[Member, ...] = ()
    sliders: tuple[str, ...] = ()
    axes: tuple[str, ...] = ()
    turned: tuple[str, str] = ("", "")
    connected: bool | None = None
    point_size: float | None = None


# -- requests -----------------------------------------------------------------


@dataclass(frozen=True)
class Subject:
    """The expression of an `Add` before it is read as a plot of some kind, so that the
    window it lands in can read it (see `model.plotting`).

    `SIN(x)` is a curve in a 2D window and the surface `z = SIN(x)` in a 3D one, and
    `SIN(m*x)` is a curve over x with a slider for m, or over m with one for x where the
    window has m as a variable and x as a number.

    `node` is the whole tree, `variables` its variables, most main first, `relation` the
    relation operator it comes to, if any, and `allowed` the values declared for those
    variables that have a declaration.
    """

    node: Node
    variables: tuple[str, ...] = ()
    relation: str | None = None
    allowed: tuple[Allowed, ...] = ()


@dataclass(frozen=True)
class Add:
    """Plot one expression in the window `window` names.

    With `window` None (the usual case), the plot goes to the active window, the one
    the user last activated, opening one if none exists. A `WindowKind` asks for a new
    window of that kind, and a number names an open window.

    `kind`, `node` and `options` are how the expression is drawn where no window is
    open, in a window of the kind it chooses there. An open window reads `subject` in
    its own way; without one, the request is drawn as it is or not at all.

    `worksheet` is an opaque id of the algebra worksheet the label belongs to. Plots are
    keyed by both, so re-plotting `#3` from the same worksheet replaces its curve, while
    `#3` from another worksheet is a separate plot.

    `text` is the expression on one line, rendered by the syntax writer.

    `state` is the expression's parse state. The window's fields (parameter range,
    surface domain) accept expressions, which the window parses with this state and
    evaluates in the plot's context.

    `demonstrating` marks a demonstration step rather than a user command. The window
    is cleared of other plots first, and shown without taking keyboard focus, because
    the program is waiting for a key to continue. A step marked `over` is drawn over
    the picture instead: the window keeps the plots of the last step that cleared it,
    and loses any other, such as those of an earlier step drawn over them. So a run of
    such steps each shows its plot over the same picture, one at a time.

    `pointwise` says that `node` is no closed form and is evaluated anew at each point,
    programs running (see `engine.plot_form`); otherwise it is converted once and
    evaluated with numpy.

    `camera` is where a 3D window is looked at from once the plot is in it; a 2D window
    has no camera and ignores it. A demonstration step's camera is for that step only:
    the window turns back to where it was looked at from before such a step at the
    next step that has none.

    `frame` is what a 2D window shows once the plot is in it, as if it had been framed
    so by hand: later plots leave it as it is; a 3D window ignores it.
    """

    worksheet: int
    node: Node
    context: Context
    kind: PlotKind
    window: int | WindowKind | None = None
    subject: Subject | None = None
    label: str = ""
    text: str = ""
    options: Options = field(default_factory=Options)
    state: ParseState = field(default_factory=ParseState)
    demonstrating: bool = False
    pointwise: bool = False
    camera: Camera | None = None
    frame: Frame | None = None
    over: bool = False

    @property
    def identity(self) -> tuple[int, str]:
        """What the plots of this expression are known by: its worksheet and label."""
        return self.worksheet, self.label


@dataclass(frozen=True)
class Open:
    """Open a new empty window of `kind` and make it the active window, which takes
    the plots that follow. Answered with `Placed`."""

    kind: WindowKind


@dataclass(frozen=True)
class Describe:
    """Ask which windows are open and what they contain.

    The app keeps no window state of its own and queries it this way when needed, as do
    the tests.
    """


@dataclass(frozen=True)
class Prefer:
    """The sticky plot preferences, as last reported by a host.

    These are separate from `Options`, which describe how one expression is drawn.
    Preferences are the defaults for the next surface and data plot: the grid and
    wireframe of the last surface, and the style the last data plot was left in.

    The host reports changes to sticky controls in a `Preferred` event. The app sends
    the values back in this request when a host starts (a fresh host knows only the
    defaults) and when a loaded state file changes them. They are sent before the next
    request rather than immediately, since they only affect the next plot.

    They are only defaults: open windows keep their grid, and drawn plots keep their
    point size.

    Equal scales is deliberately not a preference. A new window always opens with equal
    scales, and a one-off `1:1` toggle shouldn't change the default.
    """

    grid: int = 64
    connected: bool = False
    point_size: float = 5.0
    wire: bool = False


@dataclass(frozen=True)
class Release:
    """The demonstration is over, so its windows no longer stay on top.

    Demonstration steps arrive with `demonstrating` set and stay above other windows,
    so the waiting terminal doesn't cover them. Only the app knows when the
    demonstration ends: on a key, on Esc, on a refused step, or after the last step.

    `finished` means it ran to the end, and its windows are closed. Otherwise the
    picture stays, so Esc can be used to stop a gallery and keep the current picture.

    Sent only to a running host; there is no point starting one just to release
    nothing.
    """

    finished: bool = False


@dataclass(frozen=True)
class Shutdown:
    """Close every window and end the host, when the app exits."""


Request = Add | Open | Describe | Prefer | Release | Shutdown


# -- replies ------------------------------------------------------------------


@dataclass(frozen=True)
class Done:
    """The request was accepted. Its outcome isn't known yet."""


@dataclass(frozen=True)
class Refused:
    """The request was refused, with a message saying why.

    The app shows the message after `Plot: `, as in `Plot: no plot window`.
    """

    message: str


@dataclass(frozen=True)
class Placed:
    """The number of the window that received the plot, or that was opened.

    `replaced` means the plot replaced one with the same worksheet and label, so the
    acknowledgement says `Replotting`.
    """

    window: int
    replaced: bool = False


@dataclass(frozen=True)
class PlotInfo:
    """One entry of a window's plot list, as `Describe` reports it."""

    worksheet: int
    label: str
    text: str
    kind: PlotKind
    hidden: bool = False


@dataclass(frozen=True)
class WindowInfo:
    """One open window, as `Describe` reports it."""

    number: int
    kind: WindowKind
    title: str
    current: bool
    plots: tuple[PlotInfo, ...] = ()
    xrange: tuple[float, float] = (0.0, 0.0)
    yrange: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class Windows:
    """Every open window, in creation order."""

    windows: tuple[WindowInfo, ...] = ()


Reply = Done | Refused | Placed | Windows


# -- events -------------------------------------------------------------------


@dataclass(frozen=True)
class Closed:
    """The user closed a window. The app reports it on the message line."""

    window: int


@dataclass(frozen=True)
class Trouble:
    """A plot could not be drawn, and why.

    An expression that classifies but won't evaluate (e.g. an operator sympy can't
    evaluate numerically, or a failing lambdify) reports an error rather than silently
    drawing nothing.
    """

    window: int
    label: str
    message: str


@dataclass(frozen=True)
class Traced:
    """A point sent from a plot window to be added as a worksheet entry.

    While tracing, a key appends the point under the marker (or a just-refined root or
    extremum) to the worksheet as a new algebra entry. `worksheet` is the id from the
    plot's `Add`, and `text` is the point exactly as `Ctrl-C` copies it: `[x, y]` with
    six decimals.
    """

    worksheet: int
    text: str


@dataclass(frozen=True)
class Stepped:
    """A key or a click the plot window doesn't use came to it during a demonstration.

    The program prompts for a key to continue, but some desktops (GNOME) give keyboard
    focus to a newly shown window anyway, so the key often lands in the plot window,
    which forwards it.

    Only keys the window doesn't use (Space, Enter and the like) are forwarded. The
    window keeps handling its own keys, so a gallery can be traced, rotated and zoomed,
    and Esc closes the picture rather than ending the demonstration.

    A pane in a browser tab also forwards a click on its picture that isn't a drag,
    since on a phone the pane covers most of the screen and the terminal's clicks are
    hard to reach.
    """


@dataclass(frozen=True)
class Preferred:
    """A sticky control changed in a plot window; these are the new preferences.

    The whole `Prefer` is sent rather than the changed value, so adding a preference
    only means adding a field. The host can't keep these for the session (it starts on
    demand, or never on a machine without a display), so the app stores them and saves
    them in the state file.
    """

    preferences: Prefer


Event = Closed | Trouble | Traced | Stepped | Preferred
