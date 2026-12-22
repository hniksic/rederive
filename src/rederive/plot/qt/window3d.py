"""The 3D plot window: several surfaces in one box, with cheap camera movement.

Surfaces are understood by rotating them, so the window makes that free. The mesh is
built once per box and grid; orbiting, zooming and presets only move the camera, and
nothing the mouse does triggers evaluation. Only typed numbers do (the box and the
parameter ranges of a parametric surface or space curve in the toolbar, and the grid in
its dialog), since they change what is computed.

**The geometry comes from `plot.surface`.** The box, triangles, wireframe and shading
are computed there as toolkit-independent arrays; this module feeds them to a
`GLMeshItem` and draws the tick labels. `GLSurfacePlotItem` isn't used because it
generates faces for the full grid and handles NaN vertices unpredictably, leaving
garbage triangles around a dome.

Since there is essentially one box to look at, `Home` is a fixed camera position.

**A surface is drawn with its mesh lines, solid or wire.** Solid, the default, is the
shaded faces with the lines drawn on them in a dark shade of the surface's color, so
the shape reads from the shading and its curvature from the lines. Wire is the lines
alone, in the surface's shaded color.

**Wireframes hide what is behind them**, as Derive's hidden-line plots did. A
see-through grid is hard to read: the far side of a dome shows through, and two
surfaces blend together. So the wireframe is drawn over its own solid, painted in the
canvas color, which hides the lines behind it. The faces, shaded or in the canvas
color, are pushed back slightly by the polygon offset, so the lines on them win the
depth test.

**A window that can't get an OpenGL context says so.** The context is created when the
window is first shown, inside the Qt event loop, where an exception would kill the
process and every 2D window with it. It is caught and reported on the status bar
instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL import GL
from pyqtgraph.opengl.GLGraphicsItem import GLOptions
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from rederive.engine.context import Context
from rederive.plot import actions, controls, evaluate, forms, protocol, resample, view
from rederive.plot.appearance import (
    BACKGROUND,
    BOX_COLOR,
    CLICK_SLOP_PX,
    CURVE_WIDTH,
    EDGE_ON,
    LABEL_OUT,
    LEGEND_MORE,
    LEGEND_ROWS,
    NAME_OUT,
    PAPER_BOX,
    PAPER_GROUND,
    PAPER_RAY,
    PAPER_TEXT,
    PAPER_TICK,
    RAY_COLOR,
    TICK_COLOR,
    TICK_OUT,
    WIRE_OFFSET,
)
from rederive.plot.model import (
    AXES,
    SOLID_PALETTE,
    SOLID_PAPER,
    Spelled,
    Surface,
    aligned,
    ends,
    entered,
    kept_ranges,
    written,
)
from rederive.plot.qt import theme
from rederive.plot.qt.sheets import Sheet
from rederive.plot.qt.sliders import NameButton, SlidingWindow
from rederive.plot.qt.window2d import (
    LONE_KEYS,
    Legend,
    buttoned,
    commanded,
    loosened,
    rendered,
)
from rederive.plot.surface import (
    HALF,
    TICKS,
    WORLD,
    Box,
    brightened,
    drawing,
    edged,
    extents,
    floored,
    rays,
    spanned,
    ticks,
    upright,
)
from rederive.plot.view import DEFAULT_DOMAIN, DEFAULT_GRID, DEFAULT_ZRANGE
from rederive.syntax import ParseState

__all__ = ["Drawn", "Window3D"]

#: Tick label color, matching the 2D window. The background, box and tick mark colors
#: are in `plot.appearance`, shared with the page.
TEXT_COLOR = "#d0d0d0"

#: GL state of a surface's faces, under its mesh lines: the stock opaque state used by
#: all other items, plus the polygon offset. In wire mode they are the occluder hiding
#: the lines behind them.
WIRE_OCCLUDER = {
    **GLOptions["opaque"],
    GL.GL_POLYGON_OFFSET_FILL: True,
    "glPolygonOffset": WIRE_OFFSET,
}

#: Maximum tick marks per axis. The pool of text items is created once and never
#: grown, since items can't be added to the view while it is painting.
MAX_TICKS = 9

#: Where the plot list of an exported image writes its first name (the baseline, in
#: logical pixels from the top), and how far apart the names stand. The strip above
#: the picture is as tall as the list.
NAME_TOP = 20
NAME_LINE = 14

#: Message shown when OpenGL is unusable, with the toolkit's error as the reason.
NO_OPENGL = "3D drawing is not available: {reason}"


@dataclass
class Drawn(Surface):
    """A surface as held by this window, with its drawing items and sampled grid.

    The fields inherited from `Surface` come from the session; the ones added here
    belong to evaluation and drawing.

    `values` is kept because the mesh is rebuilt whenever the box changes, e.g. when
    another surface is added. For a parametric surface `xs` and `ys` are its
    parameters' samples and `values` its points; for a space curve `xs` holds its
    parameter's samples and `values` its points; for a numeric shape `xs` holds its grids
    and `values` their points (see `evaluate.Figure`). An implicit surface has samples on
    three axes, the third in `zs`, and is sampled anew whenever the box changes, since
    the box is what it is sampled over. A surface is sampled anew whenever the floor
    `Window3D._floor` gives changes, since that is what it is sampled over.
    """

    item: Any = None
    #: The mesh line item, shown over `item`: dark over the shaded faces, or, while
    #: `wire` is on, shaded over faces in the canvas color that hide the lines behind
    #: them.
    wires: Any = None
    #: The lambdified closure, once the sampling thread has built one.
    closure: Callable[..., np.ndarray] | None = None
    xs: np.ndarray = field(default_factory=lambda: np.empty(0))
    ys: np.ndarray = field(default_factory=lambda: np.empty(0))
    values: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    #: Where the surface stops being real, computed on the sampling thread and cached
    #: with the arrays, so the mesh ends exactly at the boundary.
    boundary: evaluate.Boundary | None = None
    #: The evaluation these values came from; results of outdated jobs are dropped.
    generation: int = 0
    #: An implicit surface's samples along the third axis, the box `values` were
    #: sampled over, and the box its last sampling was asked for.
    zs: np.ndarray = field(default_factory=lambda: np.empty(0))
    volume: view.Spans | None = None
    asked: view.Spans | None = None
    #: The floor a surface's last sampling was asked over, its x and y ranges.
    ground: view.Ranges | None = None
    #: Where an implicit surface was found to be, the last time View all searched for
    #: it (see `surface.reach`).
    reach: view.Reach = view.UNREACHED

    @classmethod
    def of(cls, surface: Surface) -> Drawn:
        """Create this window's record of a surface from the session."""
        return cls(
            **{field.name: getattr(surface, field.name) for field in fields(Surface)}
        )


class View(gl.GLViewWidget):
    """The GL view, extended with a camera signal, a right-click menu and a GL guard.

    `moved` is emitted after every camera move, so tick labels can re-anchor. All
    gestures go through `orbit`, `pan`, `setCameraPosition` or `_zoom`, so overriding
    these covers every move.

    The mouse works as in the browser's 3D pane: left drag orbits, Shift- or Ctrl-left,
    right and middle drag pan in the view plane, and the wheel and a trackpad pinch move
    the camera nearer and further. A right click (released within the same slop as in
    the 2D canvas) opens the window's menu.

    A failure in `initializeGL` (no usable OpenGL) would raise inside the Qt event loop
    and kill the process with all plot windows. It is recorded in `broken` instead and
    reported on the status bar.
    """

    moved = QtCore.Signal()

    #: A right click without movement, with its global screen position.
    asked = QtCore.Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.broken = ""
        #: Where the right button was pressed, while it is down.
        self._pressed: Any = None

    def initializeGL(self) -> None:
        try:
            super().initializeGL()
        except Exception as error:
            self.broken = str(error).strip().splitlines()[0]

    def paintGL(self, *arguments: Any, **keywords: Any) -> None:
        if self.broken:
            return
        try:
            super().paintGL(*arguments, **keywords)
        except Exception as error:  # GL failure mid-frame
            self.broken = str(error).strip().splitlines()[0]

    def orbit(self, *arguments: Any, **keywords: Any) -> None:
        super().orbit(*arguments, **keywords)
        self.moved.emit()

    def pan(self, *arguments: Any, **keywords: Any) -> None:
        super().pan(*arguments, **keywords)
        self.moved.emit()

    def setCameraPosition(self, *arguments: Any, **keywords: Any) -> None:
        super().setCameraPosition(*arguments, **keywords)
        self.moved.emit()

    def _zoom(self, factor: float) -> None:
        """Multiply the camera's distance from the center by `factor`."""
        self.opts["distance"] *= factor
        self.update()
        self.moved.emit()

    def wheelEvent(self, ev: Any) -> None:
        """Move nearer or further, at the stock rate, on the vertical turn alone.

        The stock view zooms by the horizontal turn whenever there is one, which makes a
        slightly diagonal two-finger scroll zoom by its sideways part, and with Ctrl it
        changes the field of view, though a trackpad pinch can arrive as Ctrl+wheel.
        """
        self._zoom(0.999 ** ev.angleDelta().y())

    def event(self, ev: Any) -> bool:
        """Zoom on a trackpad pinch, which Qt delivers as a native gesture."""
        if (
            ev.type() == QtCore.QEvent.Type.NativeGesture
            and ev.gestureType() == QtCore.Qt.NativeGestureType.ZoomNativeGesture
        ):
            # The value is the change of scale since the last event (fingers spread by
            # 5% give 0.05), small enough that exp(-value) is close to 1 / (1 + value)
            # without dividing by zero on a wild one.
            self._zoom(float(np.exp(-ev.value())))
            return True
        return super().event(ev)

    def mousePressEvent(self, ev: Any) -> None:
        """Stock behavior, plus recording a right press that may open the menu."""
        super().mousePressEvent(ev)
        if ev.button() == QtCore.Qt.MouseButton.RightButton:
            self._pressed = ev.position()

    def mouseReleaseEvent(self, ev: Any) -> None:
        """Open the menu if the right button is released where it was pressed.

        A right drag pans instead, see `mouseMoveEvent`.
        """
        super().mouseReleaseEvent(ev)
        if ev.button() != QtCore.Qt.MouseButton.RightButton or self._pressed is None:
            return
        moved = ev.position() - self._pressed
        self._pressed = None
        if float(np.hypot(moved.x(), moved.y())) < CLICK_SLOP_PX:
            self.asked.emit(ev.globalPosition().toPoint())

    def mouseMoveEvent(self, ev: Any) -> None:
        """Orbit with the left button, and pan in the view plane otherwise.

        The stock view orbits on a left drag and pans in the view plane on Ctrl-left;
        Shift-left, right and middle drags are added to pan the same way. The stock
        middle drag pans across the horizontal plane instead, which at low elevation
        moves the scene into the screen, where it looks as if nothing moved.
        """
        buttons = ev.buttons()
        button = QtCore.Qt.MouseButton
        shift = ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier
        if buttons in (button.RightButton, button.MiddleButton) or (
            shift and buttons == button.LeftButton
        ):
            here = ev.position()
            moved = here - getattr(self, "mousePos", here)
            self.mousePos = here
            self.pan(moved.x(), moved.y(), 0, relative="view")
            return
        super().mouseMoveEvent(ev)


class Window3D(QtWidgets.QMainWindow, SlidingWindow):
    """A top-level 3D plot window."""

    def __init__(
        self, number: int, session: Any, *, grid: int = DEFAULT_GRID, wire: bool = False
    ) -> None:
        super().__init__()
        self.number = number
        self.kind = protocol.WindowKind.THREE_D
        self.axis_count = 3
        self.session = session
        self.plots: list[Drawn] = []
        self.polar = False
        self.current = False
        #: The floor as last typed into the x and y fields, which the box falls back
        #: to: what surfaces stand on alone, and what a box fitted to shapes holds
        #: beside them (see `view.floored`).
        self.xdomain = DEFAULT_DOMAIN
        self.ydomain = DEFAULT_DOMAIN
        # Start with the sticky grid preference, clamped like a typed one.
        counted = forms.counts((str(grid), str(grid)))
        self.grid = counted if counted is not None else (DEFAULT_GRID, DEFAULT_GRID)
        #: Whether new surfaces are drawn as wireframes: initially the sticky
        #: preference, then this window's `mesh` box.
        self.wired = bool(wire)
        #: The current z range, the whole box (whose x and y are the typed floor unless
        #: a shape is in the window, see `view.boxed`), and the box typed into the
        #: toolbar, if any. A typed box is not autoscaled away when a plot is added.
        self.zrange = DEFAULT_ZRANGE
        self.spans: view.Spans | None = None
        #: The box the meshes were last built for.
        self._standing: Box | None = None
        #: The names on the axes, several on one apart by commas.
        self.axis_names = ("x", "y", "z")
        self._fixed: view.Spans | None = None
        #: The upright edge carrying the z axis, kept from one camera move to the next
        #: (see `surface.upright`).
        self._upright: tuple[float, float] | None = None
        #: The parse state and context for bounds typed in the box fields: those of
        #: the last added surface.
        self._state = ParseState()
        self._context = Context()
        #: Counter of box edits, so results of a superseded edit are discarded.
        self._edit = 0
        #: The exact values the box fields were last typed as, an end of an axis at a
        #: time (see `model.aligned`).
        self._spelled: tuple[Spelled, ...] = ()
        self._counter = 0
        self._message = ""
        #: The number of the last search View all made for implicit surfaces, and the
        #: surfaces it still waits for, so that the box is fitted once, when all are
        #: found, and an older search's answers are dropped.
        self._search = 0
        self._seeking: list[Drawn] = []
        #: The surface whose sampling last failed, and what was said, which is taken
        #: back when a slider gives it something.
        self._failed: tuple[Drawn | None, str] = (None, "")
        #: Visibility of the box and ticks, the axis rays, the tick labels and axis
        #: names, and the legend.
        self._boxed = True
        self._axial = True
        self._named = True
        self._legend = True
        #: The first surface the legend names, where it has no room for all of them.
        self._first = 0
        self._papered = False
        self._inspector: CameraDialog | None = None
        self._gridder: GridDialog | None = None
        #: The surface whose legend row was right-clicked, for that row's menu.
        self._pointed: Drawn | None = None
        #: Whether a demonstration step is showing in this window. While it is, the
        #: window stays on top and forwards unused keys to the program.
        self._demonstrating = False
        #: Where the window was looked at from before a demonstration step that had a
        #: camera of its own, until a step without one turns back to it (see `pose`).
        self._unposed: dict[str, Any] | None = None
        self._build()
        self._enable()
        self.retitle()
        self.home()

    # -- construction ------------------------------------------------------

    def _build(self) -> None:
        self.view = View()
        self.view.setBackgroundColor(BACKGROUND)
        # The window handles the keys: the stock view's arrow bindings use a repeat
        # timer, while ours orbit by a fixed step.
        self.view.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.view.moved.connect(self._anchor)
        self.view.asked.connect(self._menu_at)
        self.legend = Legend(self.view)
        self.legend.move(12, 12)
        self.legend.picked.connect(self._legend_picked)
        self._make_menu()
        self._furnish()
        self.setCentralWidget(self._laid_out())
        for button, name in zip(self.axis_buttons, self.axis_names):
            button.show_names(name)
        self._spin = QtCore.QTimer(self)
        self._spin.setInterval(actions.SPIN_MS)
        self._spin.timeout.connect(lambda: self.view.orbit(-actions.SPIN_DEGREES, 0.0))
        self.resize(760, 620)

    def _laid_out(self) -> QtWidgets.QWidget:
        """The view under two toolbar rows and over the status line.

        The first row has the box fields. The second has the parameter ranges of a
        parametric surface or space curve, shown while there is one, and the buttons at
        its right end, the last of which drops the window's menu, where everything else
        is. The camera is controlled with the mouse.
        """
        holder = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toolbar())
        layout.addWidget(self._lower_bar())
        layout.addWidget(self.view, 1)
        layout.addWidget(self._make_sliders())
        self.status = theme.message()
        self.status.setStyleSheet(f"color: {theme.STATUS_TEXT}; background: transparent;")
        line = QtWidgets.QFrame()
        line.setObjectName("statusline")
        line.setStyleSheet(
            f"QFrame#statusline {{ background: {theme.STATUS};"
            f" border-top: 1px solid {theme.STATUS_EDGE}; }}"
        )
        across = QtWidgets.QHBoxLayout(line)
        across.setContentsMargins(10, 3, 10, 3)
        across.addWidget(self.status, 1)
        layout.addWidget(line)
        return holder

    def _toolbar(self) -> QtWidgets.QWidget:
        """The first toolbar row: the box's x, y and z fields, separated by dividers.

        The names in front of them are those on the axes, which are menus.
        """
        bar = theme.row()
        layout = bar.layout()
        self.axis_buttons: list[NameButton] = []
        self.fields: dict[str, QtWidgets.QLineEdit] = {}
        for piece in forms.BOX.pieces:
            if piece.divider:
                layout.addWidget(theme.divider())
            elif piece.entry:
                layout.addWidget(self._field(forms.BOX.field(piece.entry)))
            elif piece.name:
                at = AXES.index(piece.name)
                self.axis_buttons.append(NameButton(*self._axis_menu(at)))
                layout.addWidget(self.axis_buttons[at])
            else:
                layout.addWidget(theme.word(piece.word))
        layout.addStretch(1)
        self._show_box()
        return bar

    def _lower_bar(self) -> QtWidgets.QWidget:
        """The second toolbar row: the parameter range fields, hidden until a
        parametric surface or space curve is in the window, and the buttons at the
        right end.

        The fields' layout and labels come from `plot.forms`. Their widgets are kept in
        two groups, one per parameter, since a space curve has only the first; the
        hairline between the two belongs to the second, so it goes when that does. The
        buttons are the controls `plot.controls` gives a button, in its order, and
        `buttons` has them by control name. The `view all` button is enabled while the
        window has a plot, and the menu button drops the menu a right click raises,
        under itself.
        """
        bar = theme.row()
        layout = bar.layout()
        self.parameter_fields: dict[str, QtWidgets.QLineEdit] = {}
        self._parameter_names: list[NameButton] = []
        self._parameter_groups: tuple[list[Any], list[Any]] = ([], [])
        group = 0
        for piece in forms.PARAMETERS.pieces:
            if piece.divider:
                group = 1
                widget = theme.divider()
            elif piece.entry:
                one = forms.PARAMETERS.field(piece.entry)
                widget = theme.field(one.width)
                widget.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
                widget.editingFinished.connect(self._parameters_edited)
                self.parameter_fields[one.name] = widget
            elif piece.name:
                widget = NameButton(*self._parameter_menu(self._ranged, group))
                self._parameter_names.append(widget)
            else:
                widget = theme.word(piece.word)
            widget.setVisible(False)
            layout.addWidget(widget)
            self._parameter_groups[group].append(widget)
        layout.addStretch(1)
        # The `mesh` button is what toggles; its key and its menu entry trigger the
        # button.
        handlers = {**self._handlers(), "mesh": self._mesh_mode}
        commands = {}
        self.buttons: dict[str, QtWidgets.QToolButton] = {}
        for one in controls.SOLID:
            if not one.bar and not one.icon:
                continue
            if one.kind is controls.Kind.MENU:
                self.menu_button = self._dropping(one)
                layout.addWidget(self.menu_button)
                continue
            commands[one.name] = buttoned(self, one, handlers[one.name])
            self.buttons[one.name] = theme.button(commands[one.name])
            layout.addWidget(self.buttons[one.name])
        self.all_action = commands["view.all"]
        self.all_action.setEnabled(False)
        self.mesh_action = commands["mesh"]
        self.mesh_action.setChecked(self.wired)
        self.clear_action = commands["clear"]
        theme.dangerous(self.buttons["clear"])
        return bar

    def _dropping(self, one: controls.Control) -> QtWidgets.QToolButton:
        """The menu button, which drops the window's menu under itself.

        It is a button of its own rather than one made for an action, whose tooltip
        would be the action's text: a button drawn as the sign of a menu needs no
        tooltip to say what it is.
        """
        if one.icon:
            button = theme.pictured(one.icon)
            button.setAccessibleName(one.label)
        else:
            button = QtWidgets.QToolButton()
            button.setText(one.bar)
        if one.hint:
            button.setToolTip(one.hint)
        button.setMenu(self.menu)
        button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        # The menu is the button's whole meaning, so it needs no arrow to say so.
        button.setObjectName(theme.DROPPING)
        return button

    def _field(self, one: forms.Field) -> QtWidgets.QLineEdit:
        """A toolbar field that only takes focus when clicked, or by Tab from another.

        The window's keys control the camera (e.g. `1` faces the xy plane), and a
        field focused on open would swallow them. Finishing an edit returns focus to
        the window.
        """
        edit = theme.field(one.width)
        edit.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        edit.editingFinished.connect(self._edited)
        self.fields[one.name] = edit
        return edit

    def _furnish(self) -> None:
        """Create the box, axis rays, tick marks and pool of text items.

        These are created once and never added to, since re-anchoring happens while
        the view is live and its item list must not change. Unused labels are set to
        the empty string rather than removed.
        """
        self.box = gl.GLBoxItem(
            size=QtGui.QVector3D(WORLD, WORLD, WORLD), color=BOX_COLOR
        )
        self.box.translate(-HALF, -HALF, -HALF)
        self.view.addItem(self.box)
        self.rays = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            mode="lines",
            color=pg.glColor(RAY_COLOR),
            width=1,
            antialias=True,
        )
        self.view.addItem(self.rays)
        self.marks = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), mode="lines", antialias=True
        )
        self.view.addItem(self.marks)
        self.labels = [gl.GLTextItem(text="") for _ in range(3 * MAX_TICKS)]
        self.names = [gl.GLTextItem(text="") for _ in range(3)]
        for item in self.labels + self.names:
            item.setData(font=QtGui.QFont("Helvetica", 10))
            # Text is drawn with a painter, ignoring the depth buffer, so it must be
            # drawn last or later surfaces would paint over it. The view draws items
            # in order of depth value.
            item.setDepthValue(10)
            self.view.addItem(item)

    def _make_menu(self) -> None:
        """Build the window's menu and its key bindings.

        The GL view has no menu of its own, so this is the whole menu, raised by a right
        click or dropped by the menu button. It lists every control of the window that
        has an entry, toolbar buttons and keys included, so it is where all of them can
        be found; the toggles of what is shown around the surfaces are in its `Show`
        submenu.

        The surfaces are listed under `Remove` when the menu opens, since they change.
        In an empty window the submenu is shown disabled rather than omitted.
        """
        #: Actions for the menu's keys, by key and modifiers, used by `keyPressEvent`,
        #: and actions for keys without menu entries, by key alone.
        self._keyed: dict[tuple[int, int], Any] = {}
        self._loose: dict[int, Any] = {}
        #: The menu's actions, by control name, those in its submenus included.
        self._offered: dict[str, Any] = {}
        #: The submenus that hold other controls, by control name.
        self._submenus: dict[str, Any] = {}
        #: The actions that move sliders.
        self._sliding: list[Any] = []
        self.menu = QtWidgets.QMenu(self)
        self.menu.aboutToShow.connect(self._read_menu)
        self._make_controls()

    def _make_controls(self) -> None:
        """Create an action for each control, and add menu entries in table order.

        Labels, keys, order, grouping and submenus all come from `plot.controls`.
        """
        handlers = self._handlers()
        group: int | None = None
        for one in controls.SOLID:
            if not one.menu and not controls.keys(one):
                continue
            if one.kind is controls.Kind.LIST:
                self._remove_menu = QtWidgets.QMenu(controls.plain(one), self)
                action = self._remove_menu.menuAction()
            elif one.kind is controls.Kind.SUBMENU:
                self._submenus[one.name] = QtWidgets.QMenu(controls.plain(one), self)
                action = self._submenus[one.name].menuAction()
            else:
                # The sliders' keys mean something else with Shift, so they are matched
                # with their modifiers, as the menu's are.
                exact = one.menu or one in controls.SLIDING
                keyed = self._keyed if exact else None
                action = commanded(self, keyed, one, handlers[one.name])
            if one in controls.SLIDING:
                self._sliding.append(action)
            if not one.menu:
                for key in loosened(one):
                    self._loose.setdefault(key, action)
                continue
            # A key that is a sign rather than a letter is typed with Shift on some
            # keyboards, as `+` is, so it is matched on the key alone too.
            for key, code in zip(controls.keys(one), loosened(one), strict=True):
                if len(key) == 1 and not key.isalnum():
                    self._loose.setdefault(code, action)
            self._offered[one.name] = action
            if one.within:
                self._submenus[one.within].addAction(action)
                continue
            if group is not None and one.group != group:
                self.menu.addSeparator()
            group = one.group
            self.menu.addAction(action)

    def _handlers(self) -> dict[str, Callable[..., None]]:
        """The handler of each of this window's controls, by control name."""
        return {
            "camera.home": self.home,
            "camera.xy": self._facing("camera.xy"),
            "camera.xz": self._facing("camera.xz"),
            "camera.yz": self._facing("camera.yz"),
            "camera.spin": self.spin,
            "view.all": self.view_all,
            "box.double": lambda: self.scale_box(2.0),
            "box.halve": lambda: self.scale_box(0.5),
            "view.inspect": self.inspector,
            "grid.set": self.set_grid,
            "image.copy": self.copy_image,
            "image.export": self.export,
            "clear": self.clear,
            "close": self.close,
            "mesh": lambda: self.mesh_action.trigger(),
            "box": self._toggle_box,
            "axes": self._toggle_axes,
            "names": self._toggle_names,
            "legend": self._toggle_legend,
            "surface.wire": self._wire_pointed,
            "plot.remove": self._remove_pointed,
            **self.slider_handlers(),
        }

    def _facing(self, name: str) -> Callable[[], None]:
        """A handler facing the plane of the given camera preset.

        The plane is taken from the control's `value`, so it is defined alongside the
        preset's label and key.
        """
        plane = controls.control(name, controls.SOLID).value
        return lambda: self.face(plane)

    def _read_menu(self) -> None:
        """Update the menu from the window's state as it opens.

        The entries come from `plot.controls` applied to a snapshot of the window, so
        ticks reflect the actual state (e.g. whether the rotation timer runs or the box
        is shown), even if it was changed by a key or a button. The `Remove` submenu is
        refilled too.
        """
        shown = rendered(self._offered, controls.menu(self.snapshot()))
        self._relist(shown["surface.remove"])

    def _relist(self, entry: controls.Entry) -> None:
        """Fill the `Remove` submenu with the window's current surfaces.

        Items refer to surfaces by their index in the window's plot list.
        """
        self._remove_menu.clear()
        for item in entry.items:
            self._remove_menu.addAction(
                item.label,
                lambda _=False, at=int(item.value or 0): self.remove(self.plots[at]),
            )

    def snapshot(self) -> controls.Solid:
        """A snapshot of this window's state for building its menu."""
        pointed = self._pointed
        return controls.Solid(
            spinning=self._spin.isActive(),
            wired=self.wired,
            boxed=self._boxed,
            axes=self._axial,
            named=self._named,
            legend=self._legend,
            surfaces=tuple(surface.named for surface in self.plots),
            pointed=None
            if pointed is None
            else controls.Pointed(
                named=pointed.named,
                kind=pointed.kind,
                wire=pointed.wire,
            ),
        )

    def _menu_at(self, point: Any) -> None:
        """Open the window's menu at the right-clicked point."""
        self.menu.popup(point)

    # -- the plot list -----------------------------------------------------

    def add(self, surface: Surface, again: bool = False) -> Drawn:
        """Add a surface to the window, replacing one with the same identity.

        One that is only read `again`, over other variables, keeps its place in the
        legend and whether it is shown.
        Returns the window's own record of the surface.
        """
        surface = Drawn.of(surface)
        existing = self.find(surface.worksheet, surface.label)
        at = len(self.plots)
        if existing is not None:
            if again:
                at, surface.hidden = self.plots.index(existing), existing.hidden
            # A replacement keeps the color and wireframe setting of what it
            # replaces, so re-plotting doesn't change the picture's look.
            surface.color, surface.paper = existing.color, existing.paper
            surface.wire = existing.wire
            surface.ranges, surface.spelled = kept_ranges(
                existing, surface, again
            )
            # Where View all found it stays where the box is fitted to, so that plotting
            # it again leaves the box as it is.
            if existing.implicit and surface.implicit:
                surface.reach = existing.reach
            self._take_out(existing)
            at = min(at, len(self.plots))
        else:
            index = self._counter % len(SOLID_PALETTE)
            surface.color, surface.paper = SOLID_PALETTE[index], SOLID_PAPER[index]
            self._counter += 1
            surface.wire = self.wired
        surface.item = gl.GLMeshItem(
            smooth=True, computeNormals=False, shader=None, glOptions="opaque"
        )
        # Hidden until sampling produces a mesh, since an empty item would still be
        # drawn on the next frame.
        surface.item.setVisible(False)
        self.view.addItem(surface.item)
        # The mesh lines, shown over the solid. Opaque rather than blended, so the
        # depth buffer sorts them against all solids, including their own. GL
        # measures line width in device pixels, so the device pixel ratio is
        # multiplied in, as for the 2D pen. The width is best-effort: a core
        # forward-compatible GL profile only supports width one, and pyqtgraph skips
        # setting it there.
        surface.wires = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            mode="lines",
            width=CURVE_WIDTH * self.view.devicePixelRatioF(),
            antialias=True,
            glOptions="opaque",
        )
        surface.wires.setVisible(False)
        self.view.addItem(surface.wires)
        self._state, self._context = surface.state, surface.context
        self.plots.insert(at, surface)
        self._relabel()
        self.retitle()
        self._sync_sliders()
        self._enable()
        self._start(surface)
        if self.view.broken:
            self._quiet()
        return surface

    def find(self, worksheet: int, label: str) -> Drawn | None:
        """The surface with this worksheet and label, if the window has it."""
        for surface in self.plots:
            if surface.worksheet == worksheet and surface.label == label:
                return surface
        return None

    def remove(self, surface: Drawn) -> None:
        """Remove a surface from the window, along with its legend row and the sliders
        no other one has."""
        self._take_out(surface)
        self._sync_sliders()

    def _take_out(self, surface: Drawn) -> None:
        """Remove a surface, leaving its sliders for one that takes its place."""
        if surface.item is not None:
            self.view.removeItem(surface.item)
            surface.item = None
        if surface.wires is not None:
            self.view.removeItem(surface.wires)
            surface.wires = None
        if surface in self.plots:
            self.plots.remove(surface)
        if self._pointed is surface:
            self._pointed = None
        self._relabel()
        self.retitle()
        self._renamed()
        self._frame()

    def clear(self) -> None:
        """Remove all surfaces from the window, and forget what its names were."""
        with self.together():
            for surface in list(self.plots):
                self.remove(surface)
        self.sliders.clear()
        self.note(())

    def _relabel(self) -> None:
        """Rebuild the legend from the current surfaces, as many as it has room for."""
        self._first = actions.listed(self._first, len(self.plots))
        left = len(self.plots) - LEGEND_ROWS
        ink = PAPER_TEXT if self._papered else TEXT_COLOR
        self.legend.rebuild(
            [
                (
                    surface.named,
                    surface.paper if self._papered else surface.color,
                    surface.hidden,
                )
                for surface in self.plots[self._first : self._first + LEGEND_ROWS]
            ],
            paper=self._papered,
            more=(LEGEND_MORE.format(count=left), ink) if left > 0 else None,
        )
        # Hide an empty legend. The toggle state is kept separately from the widget,
        # so a legend the user hid stays hidden when a surface is added.
        self.legend.setVisible(self._legend and bool(self.plots))

    def _show_names(self) -> None:
        """Write the names on the axes at the box and before its fields, and those of
        the parameters before theirs."""
        self.axis_names = tuple(", ".join(names) for names in self.names_on_axes())
        for button, name in zip(self.axis_buttons, self.axis_names):
            button.show_names(name)
        self._show_parameters()
        self._anchor()

    # -- evaluation --------------------------------------------------------

    def _start(self, surface: Drawn, slid: bool = False) -> None:
        """Request sampling of this surface over the grid: a surface over the floor
        `_floor` gives, an implicit surface over the box as it stands.

        After a slider moved (`slid`), the box stays as it is, and so does the floor a
        surface was sampled over, so that what changes in the picture is the surface;
        one that was never drawn still gets its box.

        This is the only place evaluation starts; camera moves never get here.
        """
        surface.generation += 1
        generation = surface.generation
        box = None
        slid = slid and bool(surface.values.size) and self._standing is not None
        if surface.implicit:
            if slid:
                box = self.box_now.spans
            else:
                framed = self._boxed_now(implicit=True)
                assert framed is not None
                box = framed.spans
            surface.asked = box
        floor = self._floor()
        if not surface.shape:
            if slid and surface.ground is not None:
                floor = surface.ground
            surface.ground = floor
        self.sliders.asked(surface)
        self.session.sample(
            resample.keyed(self.number, surface),
            resample.grid_job(surface, *floor, self.grid, box),
            lambda answer: self._sampled(surface, generation, answer, slid),
        )

    def _sampled(
        self, surface: Drawn, generation: int, answer: Any, slid: bool = False
    ) -> None:
        """Take a sampled grid, and sample again if a slider moved meanwhile."""
        if surface.generation != generation or surface not in self.plots:
            return
        self._take(surface, answer, slid)
        if self.sliders.landed(surface):
            self._start(surface, slid=True)

    def _take(self, surface: Drawn, answer: Any, slid: bool) -> None:
        """Handle a sampled grid: reframe the box, unless only a slider moved, and
        report an error.

        A parametric surface or space curve also reports the parameter ranges it was
        sampled over, which is how typed bounds that came to no range revert.
        """
        if isinstance(answer, Exception):
            surface.trouble = str(answer)
            surface.bounds = None
            self.session.trouble(self.number, surface.label, str(answer))
            self._failed = (surface, f"{surface.label}: {answer}")
            self.say(self._failed[1])
            self._show_parameters()
            return
        if surface.implicit:
            (
                surface.closure,
                surface.xs,
                surface.ys,
                surface.zs,
                surface.values,
                surface.volume,
            ) = answer
        else:
            (
                surface.closure,
                surface.xs,
                surface.ys,
                surface.values,
                surface.boundary,
                ranges,
                spelled,
            ) = answer
        if surface.spatial:
            surface.ranges, surface.spelled = ranges, spelled
            surface.bounds = None
            self._show_parameters()
        if slid:
            if self._failed[0] is surface and self._message == self._failed[1]:
                self._quiet()
            self._draw(surface)
        else:
            # What was said before, such as an error, no longer holds.
            self._quiet()
            self._frame(surface)

    def reevaluate(self) -> None:
        """Resample every plot, after a grid change."""
        for surface in self.plots:
            self._start(surface)

    # -- the box -----------------------------------------------------------

    def _frame(self, sampled: Drawn | None = None) -> None:
        """Compute the box, and rebuild every mesh for it.

        All surfaces share one box so they can be compared on the same vertical scale,
        and parametric surfaces and space curves on the same scale along every axis
        (see `view.boxed`). So adding a surface rebuilds the other meshes, without
        re-evaluation, except for what is sampled over the box: an implicit surface,
        sampled anew when the box moves, and a surface, sampled anew when the floor
        moves (see `_floor`). The floor doesn't depend on the surfaces' heights, so
        sampling them anew moves it no further, and the box settles after one round.

        After one surface was `sampled`, the others are rebuilt only if the box moved,
        since a vector of hundreds of curves is as many samplings.
        """
        heights, shapes, implicit = self._measured()
        framed = view.boxed(
            self.xdomain, self.ydomain, heights, shapes, self._fixed, implicit
        )
        if framed is not None:
            self.spans = framed.spans
            self.zrange = self.spans[2]
            for surface in self.plots:
                if surface.implicit and surface.visible and surface.asked != self.spans:
                    self._start(surface)
        else:
            self.spans = None
        self._show_box()
        self._enable()
        self._reshape()
        moved = self.box_now != self._standing
        self._standing = self.box_now
        for surface in self.plots:
            if moved or sampled is None or surface is sampled:
                self._draw(surface)
        self._anchor()
        # Last, since a sampling may answer before `_start` returns and frame the box
        # anew itself.
        floor = self._floor()
        for surface in self.plots:
            if surface.visible and not surface.shape and surface.ground != floor:
                self._start(surface)

    def _measured(
        self,
    ) -> tuple[
        list[view.Span], list[tuple[view.Span, view.Span, view.Span]], list[view.Reach]
    ]:
        """What the shown plots give the box, as `view.boxed` takes it: the spans of
        the surfaces' heights, those of the shapes' points, and the reach of each
        implicit surface."""
        heights: list[view.Span] = []
        shapes: list[tuple[view.Span, view.Span, view.Span]] = []
        implicit: list[view.Reach] = []
        for surface in self.plots:
            if not surface.visible:
                continue
            if surface.implicit:
                implicit.append(surface.reach)
            elif not surface.values.size:
                continue
            elif surface.spatial:
                whole = surface.kind is protocol.PlotKind.POINTS
                found = extents(surface.values, whole)
                if found is not None:
                    shapes.append(found)
            else:
                span = spanned(surface.values)
                if span is not None:
                    heights.append(span)
        return heights, shapes, implicit

    def _floor(self) -> view.Ranges:
        """The floor surfaces are sampled over, as `view.floored` gives it for the
        plots as they stand."""
        _, shapes, implicit = self._measured()
        return view.floored(self.xdomain, self.ydomain, shapes, self._fixed, implicit)

    def _boxed_now(self, implicit: bool = False) -> view.Boxed | None:
        """The box `view.boxed` gives the plots as they stand, with an implicit
        surface in the window if `implicit`."""
        heights, shapes, shown = self._measured()
        if implicit and not shown:
            shown = [view.UNREACHED]
        return view.boxed(
            self.xdomain, self.ydomain, heights, shapes, self._fixed, shown
        )

    def _enable(self) -> None:
        """Enable View all, on the toolbar and the menu and by its key, while the
        window has a plot to fit the box to."""
        self.all_action.setEnabled(bool(self.plots))
        self._offered["view.all"].setEnabled(bool(self.plots))

    @property
    def box_now(self) -> Box:
        """The current x, y and z ranges as a `Box`, which the toolbar shows.

        Until something is sampled, and in a window of surfaces, x and y are the typed
        floor.
        """
        if self.spans is not None and self._spatial():
            return Box(*self.spans)
        return Box(self.xdomain, self.ydomain, self.zrange)

    def _spatial(self) -> bool:
        """Whether a parametric surface, space curve or implicit surface is in the
        window, which makes its box one scale on all axes."""
        return any(surface.shape for surface in self.plots)

    def _reshape(self) -> None:
        """Place the axis rays at the data's origin, clamped to the box.

        As in the 2D window, axes are drawn at zero, or at the box's edge when zero is
        outside it. The box itself is a fixed cube, so only the rays move.
        """
        self.rays.setData(pos=rays(self.box_now))

    def _draw(self, surface: Drawn) -> None:
        """Build a surface's faces and its mesh lines.

        A solid surface is its shaded faces with the lines drawn on them in a dark
        shade of its color (`surface.edged`). A wire surface is the lines alone, in
        their own shading, with hidden lines removed, as in Derive's plotter: the faces
        are still drawn, but in the canvas color, so they are invisible but hide the
        lines behind them, of this and other surfaces and the box, via the depth
        buffer.

        The lines lie exactly on the faces they are depth-tested against, so in either
        mode the faces are pushed slightly back by the polygon offset to let the lines
        win.

        A space curve is only lines, drawn as a wireframe with nothing to occlude. A
        numeric shape can have such lines beside its faces (see `surface.edged`). An
        implicit surface sampled over another box than the window's is not drawn
        until it has been sampled over this one.
        """
        if surface.item is None:
            return
        if surface.implicit and surface.volume != self.box_now.spans:
            surface.item.setVisible(False)
            surface.wires.setVisible(False)
            return
        colors = surface.papers if self._papered else surface.colors
        lined = surface.wire or surface.kind is protocol.PlotKind.SPACE_CURVE
        drawn = drawing(
            surface.kind,
            surface.xs,
            surface.ys,
            surface.values,
            self.box_now,
            surface.boundary,
            surface.zs,
        )
        vertexes, faces, shading = drawn.vertexes, drawn.faces, drawn.shading
        points, shades = drawn.points, drawn.shades
        if lined:
            tints = brightened(shades, colors, drawn.strands)
        else:
            tints = edged(shades, colors, drawn.strands, drawn.lone)
        surface.wires.setData(pos=points, color=tints)
        surface.wires.setVisible(surface.visible and bool(points.size))
        surface.item.setGLOptions(WIRE_OCCLUDER)
        if faces.size and lined:
            # The occluder gets no vertex colors, since those would override the flat
            # canvas color it should be drawn in.
            surface.item.setColor(pg.mkColor(PAPER_GROUND if self._papered else BACKGROUND))
            surface.item.setMeshData(vertexes=vertexes, faces=faces)
        elif faces.size:
            tints = brightened(shading, colors, drawn.parts)
            surface.item.setMeshData(vertexes=vertexes, faces=faces, vertexColors=tints)
        surface.item.setVisible(surface.visible and bool(faces.size))

    def _anchor(self) -> None:
        """Place the tick marks and labels on the box edges on its outline.

        The x and y ticks go on the two floor edges `surface.floored` picks, at the
        bottom of the picture, and the z ticks and name on the upright edge
        `surface.upright` picks: the left one of the two on the box's outline. Edges
        on the outline have nothing of the box in front of them, so no surface hides
        their numbers or stands under them. Each axis name stands beyond its numbers
        at the middle of its edge. These change as the view rotates, so this runs on
        every camera move; it only updates a few dozen positions.

        An axis pointing at the camera gets no tick labels, since they would all pile
        up on one point, but keeps its name.
        """
        box = self.box_now
        floor = -HALF
        camera = self.view.cameraPosition()
        center = self.view.cameraParams()["center"]
        head_on = self._head_on()
        sign_y, sign_x = floored((camera.x(), camera.y(), camera.z()))
        near_y, near_x = sign_y * HALF, sign_x * HALF
        self._upright = upright(
            (camera.x(), camera.y(), camera.z()),
            (center.x(), center.y(), center.z()),
            self._upright,
        )
        side_x, side_y = self._upright[0] * HALF, self._upright[1] * HALF
        out_y, out_x = np.sign(near_y), np.sign(near_x)
        segments: list[tuple[float, float, float]] = []
        numbered: list[tuple[tuple[float, float, float], str]] = []

        for value in self._ticks(box.x) if not head_on[0] else ():
            at = float(box.across(value))
            segments += [
                (at, near_y, floor),
                (at, near_y + out_y * TICK_OUT, floor),
            ]
            numbered.append(((at, near_y + out_y * LABEL_OUT, floor), written(value)))
        for value in self._ticks(box.y) if not head_on[1] else ():
            at = float(box.along(value))
            segments += [
                (near_x, at, floor),
                (near_x + out_x * TICK_OUT, at, floor),
            ]
            numbered.append(((near_x + out_x * LABEL_OUT, at, floor), written(value)))
        # The upright edge is a corner, so its ticks stand out along both floor
        # directions at once, away from the box.
        slant = self._upright[0] * 0.7, self._upright[1] * 0.7
        for value in self._ticks(self.zrange) if not head_on[2] else ():
            at = float(box.up(value))
            segments += [
                (side_x, side_y, at),
                (side_x + slant[0] * TICK_OUT, side_y + slant[1] * TICK_OUT, at),
            ]
            numbered.append(
                (
                    (
                        side_x + slant[0] * LABEL_OUT,
                        side_y + slant[1] * LABEL_OUT,
                        at,
                    ),
                    written(value),
                )
            )

        self.marks.setData(
            pos=np.array(segments, dtype=np.float32).reshape(-1, 3),
            color=pg.glColor(PAPER_TICK if self._papered else TICK_COLOR),
            width=1,
        )
        ink = PAPER_TEXT if self._papered else TEXT_COLOR
        for index, item in enumerate(self.labels):
            if index < len(numbered) and self._named:
                where, text = numbered[index]
                item.setData(pos=np.array(where, dtype=np.float64), text=text, color=ink)
            else:
                item.setData(text="")
        places = (
            (0.0, near_y + out_y * NAME_OUT, floor),
            (near_x + out_x * NAME_OUT, 0.0, floor),
            (side_x + slant[0] * NAME_OUT, side_y + slant[1] * NAME_OUT, 0.0),
        )
        for item, where, name in zip(self.names, places, self.axis_names):
            item.setData(
                pos=np.array(where, dtype=np.float64),
                text=name if self._named else "",
                color=ink,
            )

    def _head_on(self) -> tuple[bool, bool, bool]:
        """Which axes point (nearly) straight at the camera.

        An axis is head-on when it is parallel to the line from the camera to the box's
        center, as happens with each of the plane presets.
        """
        camera = self.view.cameraPosition()
        center = self.view.cameraParams()["center"]
        away = np.array(
            [
                float(camera.x() - center.x()),
                float(camera.y() - center.y()),
                float(camera.z() - center.z()),
            ]
        )
        length = float(np.linalg.norm(away))
        if not length:
            return (False, False, False)
        near = [abs(value) / length > EDGE_ON for value in away]
        return near[0], near[1], near[2]

    def _ticks(self, span: tuple[float, float], count: int = TICKS) -> list[float]:
        """Tick values of an axis, capped at the size of the label pool."""
        return ticks(span[0], span[1], count)[:MAX_TICKS]

    # -- the box -----------------------------------------------------------

    #: The box fields: the low and high end of each axis in turn.
    BOUNDS = ("x0", "x1", "y0", "y1", "z0", "z1")

    def _edited(self) -> None:
        """Apply the edited box fields, or restore the old text if invalid.

        The fields accept expressions such as `-π` and `2π`, parsed with the last
        surface's parse state and evaluated on the sampling thread; the box changes
        when the numbers come back. Emptying one gives the box back to the plots, as
        View all does. Invalid input is reverted.
        """
        texts = [self.fields[name].text().strip() for name in self.BOUNDS]
        if not all(texts):
            self._edit += 1
            self.view_all()
            return
        bounds = forms.parsed(texts, self._state)
        if bounds is None:
            self._show_box()
            self.say(forms.BOX_EXPRESSIONS)
            return
        self._edit += 1
        edit = self._edit
        context = self._context
        known = aligned(
            [end for span in self.box_now.spans for end in span], self._spelled
        )
        edited = forms.edited(texts, self._shown())

        def work(_report: Callable[..., None]) -> Any:
            return tuple(
                evaluate.bound(node, context, default)
                for node, default in zip(bounds, known)
            )

        self.session.sample(
            (self.number, "box"),
            work,
            lambda answer: self._reframe_typed(edit, edited, answer),
        )

    def _reframe_typed(
        self, edit: int, edited: tuple[bool, bool, bool], answer: Any
    ) -> None:
        """Apply the evaluated bounds of the box, or restore the old ones if invalid.

        A bound that failed to evaluate comes back as its previous value, so only an
        inverted range needs rejecting here. Each comes with its exact value, which its
        field shows for as long as the box keeps it.
        """
        if edit != self._edit or isinstance(answer, Exception):
            return
        values = [value for value, _ in answer]
        trouble = forms.bounded(values)
        if trouble:
            self._show_box()
            self.say(trouble)
            return
        self._spelled = tuple(answer)
        x0, x1, y0, y1, z0, z1 = values
        self.reframe((x0, x1), (y0, y1), (z0, z1), edited)

    def _shown(self) -> list[str]:
        """The box as its fields show it: the low and high end of each axis in turn."""
        spans, exact = self.box_now.spans, self._spelled
        return [
            text
            for at, span in enumerate(spans)
            for text in ends(*span, exact[2 * at : 2 * at + 2])
        ]

    def _show_box(self) -> None:
        """Show the window's current box in the fields, leaving alone one being typed
        into."""
        for name, text in zip(self.BOUNDS, self._shown(), strict=True):
            self.fields[name].present(text)

    def reframe(
        self,
        xrange: tuple[float, float],
        yrange: tuple[float, float],
        zrange: tuple[float, float],
        edited: Sequence[bool] | None = None,
    ) -> None:
        """Apply a box typed into the toolbar.

        `edited` says which axes were typed into, as `forms.edited` does; without it,
        an axis is edited if it differs from the box shown, up to the rounding of the
        fields.

        A typed box overrides autoscaling from then on: a user who asked for -1 to 1
        wants the surface cut off at 1, even after the next plot. An edited x or y is
        also the typed floor (see `view.floored`) from then on. In a window of
        surfaces only an edited z fixes the box, since x and y are the floor; with a
        shape in the window, any edit fixes the whole box as typed. Unedited fields
        change nothing, so the autoscaled box isn't frozen by typing elsewhere.

        Surfaces are sampled anew over a floor that moved, and implicit surfaces over a
        box that moved, as `_frame` says.
        """
        typed = (xrange, yrange, zrange)
        if edited is None:
            shown = self.box_now.spans
            edited = [not forms.alike(one, was) for one, was in zip(typed, shown)]
        if not any(edited):
            self._show_box()
            return
        if edited[0]:
            self.xdomain = xrange
        if edited[1]:
            self.ydomain = yrange
        if (self._spatial() and any(edited)) or edited[2]:
            self._fixed = typed
        self._frame()

    def aim(self, texts: Sequence[str], then: Callable[[], None]) -> None:
        """Apply the three fields of the camera dialog: azimuth, elevation and
        distance.

        Like the box fields, they are expressions such as `-π`, parsed with the last
        surface's parse state and evaluated on the sampling thread. `then` is called
        when the answer has been applied or refused, to refill the dialog.
        """
        nodes = forms.parsed(texts, self._state)
        if nodes is None:
            self.say(forms.CAMERA_EXPRESSIONS)
            then()
            return
        context = self._context

        def work(_report: Callable[..., None]) -> Any:
            return tuple(
                evaluate.number(node, context, float("nan")) for node in nodes
            )

        self.session.sample(
            (self.number, "camera"), work, lambda answer: self._aimed(answer, then)
        )

    def _aimed(self, answer: Any, then: Callable[[], None]) -> None:
        """Apply the evaluated camera fields, or report why they are invalid."""
        trouble = (
            forms.NOT_NUMBERS if isinstance(answer, Exception) else forms.aimed(answer)
        )
        if trouble:
            self.say(trouble)
        else:
            azimuth, elevation, distance = answer
            self.view.setCameraPosition(
                distance=max(distance, 0.1), elevation=elevation, azimuth=azimuth
            )
        then()

    def view_all(self) -> None:
        """Fit the box to the plots, undoing a typed one.

        Each implicit surface shown is searched for first (see `surface.reach`), from
        the box the other plots give, and the box is fitted once all are found; an
        implicit surface is not searched for otherwise, so a new one keeps the box.
        """
        self._fixed = None
        self._search += 1
        self._seeking = [one for one in self.plots if one.implicit and one.visible]
        if not self._seeking:
            self._frame()
            return
        heights, shapes, implicit = self._measured()
        start = view.boxed(
            self.xdomain,
            self.ydomain,
            heights,
            shapes,
            implicit=[view.UNREACHED] * len(implicit),
        )
        assert start is not None
        search = self._search
        for surface in self._seeking:
            self.session.sample(
                (self.number, id(surface), "reach"),
                resample.reach_job(surface, start.spans),
                lambda answer, surface=surface: self._reached(search, surface, answer),
            )

    def _reached(self, search: int, surface: Drawn, answer: Any) -> None:
        """Take where an implicit surface was found to be, and fit the box once the
        last one searched for is found. One the search failed for has no reach, and
        the window says why."""
        if search != self._search or surface not in self._seeking:
            return
        self._seeking.remove(surface)
        if isinstance(answer, Exception):
            surface.reach = view.UNREACHED
            self.say(f"{surface.label}: {answer}")
        else:
            surface.closure, surface.reach = answer
        if not self._seeking:
            self._frame()

    def scale_box(self, factor: float) -> None:
        """Double or halve the box on every axis about its center, as if typed into
        the fields, so it holds through later plots and View all undoes it. A box the
        numbers can't hold is refused (see `view.scaled`)."""
        box = view.scaled(self.box_now.spans, factor)
        if box is None:
            self.say(actions.unscaled(factor))
            return
        x, y, z = box
        self._spelled = ()
        self._edit += 1
        self.reframe(x, y, z, (True, True, True))

    # -- the grid ----------------------------------------------------------

    def set_grid(self) -> None:
        """The menu's `Grid...`: type how many points a surface is computed on.

        The window-modal dialog passes its answer to `regrid`. Like `Set range...` in a
        2D window, it is created once and refilled from the window on every open.
        """
        if self._gridder is None:
            self._gridder = GridDialog(self)
            self._gridder.accepted.connect(lambda: self.regrid(self._gridder.typed))
        self._gridder.refresh()
        self._gridder.open()

    def regrid(self, texts: Sequence[str]) -> None:
        """Apply the two counts typed into the `Grid...` dialog, clamped as
        `forms.counts` says, or refuse them if they aren't numbers.

        A changed grid is sticky, for the next 3D window: the preference is one count
        for both axes, so a rectangular grid passes on its finer one. Every plot is
        sampled anew on it. An unchanged grid changes nothing.
        """
        grid = forms.counts(texts)
        if grid is None:
            self.say(forms.GRID_NUMBERS)
            return
        if grid == self.grid:
            return
        self.session.adjusted(grid=max(grid))
        self.grid = grid
        self.reevaluate()

    # -- the parameter ranges ----------------------------------------------

    def _ranged(self) -> Drawn | None:
        """The parametric surface or space curve the parameter fields apply to.

        That is the one whose legend row was last right-clicked, as in the 2D window
        it is the traced curve; otherwise the last one added.
        """
        pointed = self._pointed
        if pointed is not None and pointed in self.plots and pointed.parameters:
            return pointed
        for surface in reversed(self.plots):
            if surface.parameters:
                return surface
        return None

    def _show_parameters(self) -> None:
        """Show the selected plot's parameter ranges, or hide their fields if none.

        A space curve has one parameter, so only the first group shows. A field being
        edited is left alone, so a resample doesn't overwrite typing.
        """
        plot = self._ranged()
        names = plot.parameters if plot is not None else ()
        # The names go in before the fields show: the window widens to fit the row as
        # it is when they show, and the labels' templates are wider than the names.
        for button, parameter in zip(self._parameter_names, names):
            button.show_names(parameter)
        for group, widgets in enumerate(self._parameter_groups):
            for widget in widgets:
                widget.setVisible(len(names) > group)
        if plot is None:
            return
        for at, ((low, high), (first, second)) in enumerate(
            zip(plot.limits, (("u0", "u1"), ("v0", "v1")))
        ):
            exact = plot.spelled[2 * at : 2 * at + 2]
            for field_name, text in zip((first, second), ends(low, high, exact)):
                self.parameter_fields[field_name].present(text)

    def _parameters_edited(self) -> None:
        """Resample the selected plot over the parameter ranges typed in the fields.

        The fields accept expressions such as `-π`, parsed with the plot's parse state
        and evaluated on the sampling thread in the plot's context, as in the 2D
        window's range fields. Text that doesn't parse is reverted; a bound that parses
        but doesn't make a range reverts when sampling finishes.
        """
        plot = self._ranged()
        if plot is None:
            return
        names = ("u0", "u1", "v0", "v1")[: 2 * len(plot.parameters)]
        bounds = forms.parsed(
            [self.parameter_fields[name].text() for name in names], plot.state
        )
        if bounds is None:
            self._show_parameters()
            self.say(
                forms.PARAMETER_EXPRESSIONS.format(
                    parameter=forms.named(plot.parameters)
                )
            )
            return
        plot.bounds = bounds
        self._start(plot)

    # -- the camera --------------------------------------------------------

    def home(self) -> None:
        """Reset to the default camera: a three-quarter view showing the whole cube."""
        self.view.setCameraPosition(
            pos=pg.Vector(0.0, 0.0, 0.0),
            distance=actions.CAMERA.distance,
            elevation=actions.CAMERA.elevation,
            azimuth=actions.CAMERA.azimuth,
        )

    def face(self, plane: str) -> None:
        """Look straight at one of the three coordinate planes."""
        camera = actions.facing(plane)
        self.view.setCameraPosition(
            elevation=camera.elevation, azimuth=camera.azimuth
        )

    def pose(self, camera: protocol.Camera | None, demonstrating: bool = False) -> None:
        """Look at the box's center from `camera`, which came with a plot.

        A demonstration step's camera is that step's alone: the camera it replaces is
        kept, and the next step without one turns back to it, so the steps after it
        arrive as they would have without it. A turn made by hand during the step goes
        with the step. A step or a plot without a camera leaves the camera where it is,
        turned by hand or not.
        """
        if camera is None:
            if demonstrating and self._unposed is not None:
                self.view.setCameraParams(**self._unposed)
                self._unposed = None
            return
        if demonstrating and self._unposed is None:
            standing = self.view.cameraParams()
            standing["center"] = pg.Vector(standing["center"])
            self._unposed = standing
        self.view.setCameraPosition(
            pos=pg.Vector(0.0, 0.0, 0.0),
            distance=camera.distance or None,
            elevation=camera.elevation,
            azimuth=camera.azimuth,
        )

    def spin(self) -> None:
        """Toggle slow automatic rotation."""
        if self._spin.isActive():
            self._spin.stop()
            self._quiet()
            return
        self._spin.start()
        key = controls.keys(controls.control("camera.spin", controls.SOLID))[0]
        self.say(actions.ROTATING.format(key=key))

    def inspector(self) -> None:
        """Open the `Camera...` dialog, which edits the camera numerically."""
        if self._inspector is None:
            self._inspector = CameraDialog(self)
        self._inspector.refresh()
        self._inspector.show()
        self._inspector.raise_()

    # -- the legend --------------------------------------------------------

    def _legend_picked(self, row: int, button: Any) -> None:
        """Handle a legend row click: toggle visibility, or show the row's menu. A click
        on the row for more surfaces turns the legend to those."""
        if row >= self.legend.shown:
            self._first = actions.turned(self._first, len(self.plots))
            self._relabel()
            return
        surface = self.plots[self._first + row]
        if button == QtCore.Qt.MouseButton.RightButton:
            self._pointed = surface
            self._show_parameters()
            handlers = self._handlers()
            menu = QtWidgets.QMenu(self)
            for entry in controls.card(self.snapshot()):
                menu.addAction(entry.label, handlers[entry.name])
            menu.exec(QtGui.QCursor.pos())
            return
        surface.hidden = not surface.hidden
        self._relabel()
        # Recompute the box over the visible surfaces; redrawing also hides or shows
        # the clicked surface's items.
        self._frame()

    def _mesh_mode(self, checked: bool) -> None:
        """The toolbar's `mesh` toggle: draw every surface as wireframe or solid.

        The setting belongs to each surface (the legend's menu can override it for one),
        so this sets it on all of them. It is also stored as the sticky preference for
        new surfaces, here or in new windows.
        """
        self.wired = bool(checked)
        for surface in self.plots:
            surface.wire = self.wired
            self._draw(surface)
        self.session.adjusted(wire=self.wired)

    def toggle_wire(self, surface: Drawn) -> None:
        """Toggle one surface between wireframe and solid, from the legend's menu.

        This is a per-surface exception, so it changes neither the sticky preference
        nor the toolbar's `mesh` toggle.
        """
        surface.wire = not surface.wire
        self._draw(surface)

    def _wire_pointed(self) -> None:
        """Toggle the wireframe of the surface whose legend row was right-clicked."""
        if self._pointed is not None:
            self.toggle_wire(self._pointed)

    def _remove_pointed(self) -> None:
        """Remove the surface whose legend row was right-clicked."""
        if self._pointed is not None:
            self.remove(self._pointed)
            self._pointed = None

    # -- box, axes, labels and legend toggles --------------------------------

    def _toggle_box(self) -> None:
        """Toggle the box and its tick marks."""
        self._boxed = not self._boxed
        for item in (self.box, self.marks):
            item.setVisible(self._boxed)

    def _toggle_axes(self) -> None:
        """Toggle the axis rays."""
        self._axial = not self._axial
        self.rays.setVisible(self._axial)

    def _toggle_names(self) -> None:
        """Toggle the tick labels and axis names."""
        self._named = not self._named
        self._anchor()

    def _toggle_legend(self) -> None:
        """Toggle the legend."""
        self._legend = not self._legend
        self.legend.setVisible(self._legend and bool(self.plots))

    # -- export ------------------------------------------------------------

    def copy_image(self) -> None:
        """Ctrl-C: copy the picture to the clipboard, in paper colors."""
        image = self._photograph()
        if image is None:
            return
        QtWidgets.QApplication.clipboard().setImage(image)
        self.say("Copied the plot to the clipboard")

    def export(self) -> None:
        """Ctrl-S: save the picture to a PNG file, in paper colors.

        pyqtgraph's exporters don't support GL views, so this saves the frame buffer.
        Like the 2D window, it uses paper colors, so the image works in documents.
        """
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the plot", f"plot{self.number}.png", "PNG image (*.png)"
        )
        if not name:
            return
        image = self._photograph()
        if image is None:
            return
        image.save(name)
        self.say(f"Saved {name}")

    def _photograph(self) -> Any:
        """The view as an image, rendered in paper colors on a white background.

        `readQImage` captures only the frame buffer, which lacks the legend (a Qt
        widget over the view), so the plot list is written into a strip of its own
        above the picture.
        """
        if self.view.broken:
            self.say(NO_OPENGL.format(reason=self.view.broken))
            return None
        with _on_paper(self):
            image = self.view.readQImage()
        return self._name_surfaces(image)

    def _name_surfaces(self, image: Any) -> Any:
        """An exported image with the plot list in a strip above the picture.

        The names are written outside the picture rather than over it, since a plot's
        name is often as wide as the window allows and the top of the picture is where
        the box, its z axis and tall surfaces reach. Only the surfaces in the picture
        are named; one switched off in the legend isn't drawn, so it isn't listed. The
        values of their sliders follow the names.
        Without names the image is returned as it is.
        """
        shown = [surface for surface in self.plots if not surface.hidden]
        if not self._legend or not shown:
            return image
        # The frame buffer is in device pixels and the widget in logical ones, so
        # scale for high-DPI displays.
        scale = image.height() / max(self.view.height(), 1)
        names = [(surface.named, surface.paper) for surface in shown[:LEGEND_ROWS]]
        if len(shown) > LEGEND_ROWS:
            more = LEGEND_MORE.format(count=len(shown) - LEGEND_ROWS)
            names.append((more, PAPER_TEXT))
        names += [(line, PAPER_TEXT) for line in self.sliders.lines(shown)]
        strip = NAME_TOP + NAME_LINE * len(names)
        named = QtGui.QImage(
            image.width(), image.height() + round(strip * scale), image.format()
        )
        named.fill(pg.mkColor(PAPER_GROUND))
        painter = QtGui.QPainter(named)
        # Placed by its pixels: the frame buffer's image carries the screen's pixel
        # ratio, and drawn at a point it would shrink by it.
        painter.drawImage(
            QtCore.QRectF(0, round(strip * scale), image.width(), image.height()),
            image,
        )
        painter.scale(scale, scale)
        painter.setFont(QtGui.QFont("Helvetica", 9))
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
        for index, (name, color) in enumerate(names):
            painter.setPen(pg.mkColor(color))
            painter.drawText(16, NAME_TOP + index * NAME_LINE, name)
        painter.end()
        return named

    # -- keys --------------------------------------------------------------

    def keyPressEvent(self, ev: Any) -> None:
        """Handle the window's keys.

        Keys shown in the menu and the sliders' keys are dispatched through one table,
        matched with their modifiers, so they can't fire twice; the sliders' keys are
        also matched on the key alone, through a second. The arrows, which orbit the
        camera, and Esc, which closes the window, are handled directly.

        During a demonstration step, other keys are forwarded to the program, since
        the desktop may have given this window focus: Space and Enter advance the
        demonstration, while the arrows still rotate the surface. A modifier or lock key
        pressed alone isn't forwarded.
        """
        key = ev.key()
        keys = QtCore.Qt.Key
        command = self._command(ev)
        if command is not None:
            command.trigger()
        elif key == keys.Key_Left:
            self.view.orbit(actions.ORBIT_DEGREES, 0.0)
        elif key == keys.Key_Right:
            self.view.orbit(-actions.ORBIT_DEGREES, 0.0)
        elif key == keys.Key_Up:
            self.view.orbit(0.0, actions.ORBIT_DEGREES)
        elif key == keys.Key_Down:
            self.view.orbit(0.0, -actions.ORBIT_DEGREES)
        elif key == keys.Key_Escape:
            self.close()
        elif self._demonstrating and key not in LONE_KEYS:
            self._stepping(ev)
        else:
            super().keyPressEvent(ev)
            return
        ev.accept()

    # -- the rest ----------------------------------------------------------

    def say(self, message: str) -> None:
        """Show a message on the status bar."""
        self._message = message
        self.status.setText(message)

    def _quiet(self) -> None:
        """Clear the status bar, unless OpenGL is broken, which is always reported, or
        it says what names just got sliders."""
        if self._noted and self._message == self._noted:
            return
        self.say(NO_OPENGL.format(reason=self.view.broken) if self.view.broken else "")

    def describe(self) -> protocol.WindowInfo:
        """This window as `Describe` reports it, with the box's x and y as the ranges."""
        return protocol.WindowInfo(
            number=self.number,
            kind=self.kind,
            title=self.windowTitle(),
            current=self.current,
            plots=tuple(
                protocol.PlotInfo(
                    worksheet=surface.worksheet,
                    label=surface.label,
                    text=surface.text,
                    kind=surface.kind,
                    hidden=surface.hidden,
                )
                for surface in self.plots
            ),
            xrange=(float(self.box_now.x[0]), float(self.box_now.x[1])),
            yrange=(float(self.box_now.y[0]), float(self.box_now.y[1])),
        )

    def present(
        self,
        demonstrating: bool = False,
        camera: protocol.Camera | None = None,
        frame: protocol.Frame | None = None,
    ) -> None:
        """Show the window and bring it to the front, as a plot landed in it.

        A demonstration step stays on top until `release`, so the full-screen terminal
        running the demonstration doesn't cover it. The window is looked at from
        `camera`, if given, as `pose` says. A 3D window has no framing of the plane, so
        `frame` changes nothing.

        Keyboard focus is left to the desktop, which tends to focus new windows
        anyway; `keyPressEvent` forwards unused keys to the program during a step.
        """
        self.pose(camera, demonstrating)
        self._keep_in_front(demonstrating)
        self.show()
        self.raise_()
        self.activateWindow()

    def release(self, finished: bool = False) -> None:
        """End the demonstration, making this an ordinary window again.

        The window is shown again because changing the flag hid it. If the
        demonstration `finished`, the window closes instead; one that was stopped
        leaves its picture, so Esc can be used to keep it.

        Windows not showing a demonstration step are left alone.
        """
        if not self._demonstrating:
            return
        if finished:
            self.close()
            return
        self._keep_in_front(False)
        self.show()

    def _keep_in_front(self, demonstrating: bool) -> None:
        """Set or clear stay-on-top.

        Changing a window flag hides the window, so callers show it again.
        """
        if demonstrating == self._demonstrating:
            return
        self._demonstrating = demonstrating
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, demonstrating)

    def _stepping(self, ev: Any) -> None:
        """Forward a key the window doesn't use to the program.

        This makes "any key to continue" work in the plot window too. Keys the window
        uses keep working, so a gallery can still be rotated and zoomed.
        """
        self.session.stepped()
        ev.accept()

    def retitle(self, current: bool | None = None) -> None:
        """Title the window by its contents, marking it if it is the active one.

        Called without an argument when the plot list changes, keeping the mark as it
        was.
        """
        if current is not None:
            self.current = current
        self.setWindowTitle(
            protocol.titled(
                self.kind,
                tuple(surface.text or surface.label for surface in self.plots),
                self.current,
            )
        )

    def changeEvent(self, ev: Any) -> None:
        """Report activation to the session, which makes this window the active one.

        Activation covers clicks, raises and alt-tab, under any focus policy, including
        focus-follows-mouse.
        """
        if (
            ev.type() == QtCore.QEvent.Type.ActivationChange
            and self.isActiveWindow()
        ):
            self.session.touched(self.number)
        super().changeEvent(ev)

    def closeEvent(self, ev: Any) -> None:
        """Stop rotation, close the dialogs, and report the close to the session."""
        self._spin.stop()
        for dialog in (self._inspector, self._gridder):
            if dialog is not None:
                dialog.close()
        self.session.closed(self.number)
        super().closeEvent(ev)


class CameraDialog(Sheet):
    """A dialog for placing the camera numerically.

    Everything here is also reachable with the mouse; the dialog adds precision, e.g. an
    azimuth of exactly 45 degrees. The box is typed into the toolbar.

    The fields and layout come from `plot.forms`' `CAMERA`, and take expressions such
    as `π/4`, as the box fields do. They follow the camera while the dialog is open, as
    its subtitle says.
    """

    #: The field names.
    CAMERA = ("azimuth", "elevation", "distance")

    def __init__(self, window: Window3D) -> None:
        super().__init__(window, forms.CAMERA)
        window.view.moved.connect(self._camera_moved)

    def refresh(self) -> None:
        """Fill the fields from where the camera stands."""
        camera = self._window.view.cameraParams()
        for name in self.CAMERA:
            self.fields[name].setText(entered(float(camera.get(name, 0.0))))

    def _camera_moved(self) -> None:
        """Update the fields when the camera moves, while the dialog is shown."""
        if self.isVisible():
            self.refresh()

    def answered(self, role: forms.Role) -> None:
        """Handle a button: close, or apply the typed values."""
        if role is forms.Role.CLOSE:
            self.close()
        else:
            self._window.aim(self.said(self.CAMERA), self.refresh)


class GridDialog(Sheet):
    """The `Grid...` dialog, for typing how many points a surface is computed on, along
    each of its two directions.

    The fields start with the window's grid, so changing one count leaves the other as
    it is. The window reads and validates them; the dialog just collects two strings.
    """

    #: The two counts, in the order the window reads them.
    ORDER = ("nx", "ny")

    def __init__(self, window: Window3D) -> None:
        super().__init__(window, forms.GRID)

    def refresh(self) -> None:
        """Fill the fields from the window's grid, the first focused and selected."""
        self.fill(dict(zip(self.ORDER, map(entered, self._window.grid), strict=True)))
        first = self.fields[self.ORDER[0]]
        first.setFocus()
        first.selectAll()

    @property
    def typed(self) -> tuple[str, ...]:
        """The texts of the two fields, in `ORDER`."""
        return self.said(self.ORDER)


class _on_paper:
    """Context manager switching the window to paper colors during an export.

    As in the 2D window, the background becomes white, surfaces use the paper palette,
    and the box and labels turn dark. Both switches happen between two paints, and
    `grabFramebuffer` renders offscreen, so the screen keeps showing the dark picture.
    """

    def __init__(self, window: Window3D) -> None:
        self._window = window

    def __enter__(self) -> None:
        window = self._window
        window._papered = True
        window.view.setBackgroundColor(PAPER_GROUND)
        window.box.setColor(PAPER_BOX)
        window.rays.setData(color=pg.glColor(PAPER_RAY))
        for surface in window.plots:
            window._draw(surface)
        window._relabel()
        window._anchor()

    def __exit__(self, *_: Any) -> None:
        window = self._window
        window._papered = False
        window.view.setBackgroundColor(BACKGROUND)
        window.box.setColor(BOX_COLOR)
        window.rays.setData(color=pg.glColor(RAY_COLOR))
        for surface in window.plots:
            window._draw(surface)
        window._relabel()
        window._anchor()

