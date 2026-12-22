"""Plot windows as panes in a page, sampled by the engine worker.

This is the plot session's `Backend` in a browser. It runs on the main thread beside
the app and owns everything without numbers: the plot list, palette colors, which pane
a plot lands in, what `Describe` answers, and routing of the page's callbacks. The
view, gestures and drawing are JavaScript's (`web/plot2d.js` for 2D, `web/plot3d.js`
for 3D), and the samples come from the engine worker. Nothing here imports numpy or
holds an array.

2D and 3D panes are separate classes, as they are separate JS files. A 2D pane is
mostly about the view: framing, gestures and the trace marker. A 3D pane has none of
that; it manages the box the plots sit in and the sampling grid, and rotating is just a
camera move over vertices already on the page.

Panes are created and driven by calling into the page, and the page calls back
through proxied functions with strings and numbers, never arrays. A sampling request
is posted to the worker, which sends the answer straight to the page; the page reports
back only the request number and any error (a `Trouble`). So numbers cross once, from
where they're computed to where they're drawn.

Sampling uses the session's keyed job queue unchanged: a new job replaces a pending one
with the same key, and the executor runs one at a time. One at a time is right because
the worker is single-threaded, and the queue keeps a drag from posting dozens of
samplings for frames nobody will see.

Controls cross rarely. `plot/controls.py` defines each window kind's commands, labels,
keys and order. The page is given the controls this backend supports when a pane is
created, and the current menu on each right click or press of the menu button, and it
answers with a control's name. The view stays on the page, where drags can reach it
directly, and the labels stay in Python.

Input forms work the same way, defined in `plot/forms.py`: view bounds, a curve's
parameter range, a 3D pane's box and grid, the parameter ranges of a parametric surface or
space curve, and the 3D camera are fields, labels and error messages that the page renders
as an overlay and tool row, like the desktop's dialogs and toolbars. Typed text comes back
as text, is parsed here, and is evaluated by the worker, so `-π` works as a bound while
the main thread stays free of math.

The one number a 3D pane computes itself is its box, using `plot/view.py`'s rule for
combining each surface's spans (four numbers for a surface's z, twelve for the x, y and
z of a parametric surface's or space curve's points). So browser and desktop clip
surfaces at the same height and draw shapes at the same scale.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from rederive.engine.context import Angle, Context
from rederive.plot import actions, appearance, controls, forms, protocol, resample, view
from rederive.plot.model import (
    ANGLE,
    FUNCTIONS,
    PALETTE,
    PAPER_PALETTE,
    RADIUS,
    SOLID_PALETTE,
    SOLID_PAPER,
    TURN_SPELLED,
    Plot,
    Spelled,
    Surface,
    ends,
    entered,
    kept_ranges,
    turns,
)
from rederive.plot.protocol import PARAMETRIZED, PlotKind, Prefer, WindowKind
from rederive.plot.session import said
from rederive.plot.sliders import FIELDS as SLIDER_FIELDS
from rederive.plot.sliders import (
    POLAR_NAMES,
    SWAP,
    SWAP_HINT,
    Choice,
    Sliders,
    Sliding,
    tagged,
)
from rederive.plot.web import protocol as asking
from rederive.syntax import ParseState

__all__ = ["Pane", "Shown", "Solid", "Standing", "WebBackend", "WorkerExecutor"]

#: Keys of a pane's own jobs, beside the one per plot. Keying means dragging the trace
#: marker costs one reading rather than one per pixel.
TRACE = "trace"
FEATURES = "features"
#: Keys of the jobs that evaluate typed bounds for a 2D view, a 3D box and a 3D camera,
#: so a form applied twice before the first answer arrives costs one evaluation.
RANGE = "range"
BOX = "box"
CAMERA = "camera"
#: The key of the job that searches for an implicit surface, beside the one that
#: samples it.
REACH = "reach"

#: Messages for copying and exporting. These are the only commands each backend
#: implements entirely on its own, so their messages live here rather than in the
#: shared tables.
COPIED_IMAGE = "Copied the plot to the clipboard"
COPIED_POINT = "Copied {text}"
CLIPBOARD_REFUSED = "The browser did not allow the clipboard: {trouble}"
#: Download message. It names the pixel size because a canvas exports a bitmap at its
#: drawn size, unlike the desktop's vector file.
DOWNLOADED = "Downloaded {name}, {wide} by {tall} pixels"
DOWNLOAD_REFUSED = "The browser refused the download: {trouble}"


class Shown(Plot):
    """A plot as a 2D pane holds it, the browser counterpart of Qt's `Drawn`.

    Samples and drawing belong to the page, so neither is here. A plot's identity (a
    worksheet and a label) is too much to send on every drag frame, so the pane gives
    each plot a serial number that both sides use.
    """

    serial: int = 0
    #: Current resample generation. The page drops answers for older generations.
    generation: int = 0
    #: The slider values this plot was last sampled at, if it was. Data plots are
    #: sampled only once at each, since per `plot/resample.py` a matrix is the same at
    #: every zoom.
    sampled: tuple[float, ...] | None = None
    hidden: bool = False

    @property
    def visible(self) -> bool:
        return not self.hidden


class Standing(Surface):
    """A surface as a 3D pane holds it, the counterpart of `Shown`.

    Surfaces in a pane share one box, since separate scales would misrepresent them. So
    each keeps its own spans and the box it was last built in; when the pane's box
    differs, the mesh is rebuilt.
    """

    serial: int = 0
    #: Current evaluation generation. The page drops answers for older generations.
    generation: int = 0
    #: The spans of this plot's values once evaluated (a surface's z, or the x, y and z
    #: of a parametric surface's or space curve's points), and the box its mesh was
    #: last built in. `plot/view.py` pools the spans of all plots into the latter.
    spans: tuple[view.Span, ...] | None = None
    standing: view.Spans | None = None
    #: The box this plot's last evaluation was asked for (for an implicit surface, the
    #: box it is sampled over), so that one already on its way isn't asked for again;
    #: and likewise the floor a surface's was asked over.
    asked: view.Spans | None = None
    ground: view.Ranges | None = None
    #: Whether its last evaluation was asked for because a slider moved, which leaves
    #: the pane's box as it is.
    slid: bool = False
    #: Where an implicit surface was found to be, the last time View all searched for
    #: it (see `surface.reach`).
    reach: view.Reach = view.UNREACHED


class SlidingPane(Sliding):
    """The sliders of a pane, which the page draws under its picture, and the menus of
    the names on its axes."""

    page: Any

    def _make_sliders(self) -> None:
        self.sliders = Sliders()

    def _slider_commands(self) -> dict[str, Callable[[Any], None]]:
        """The commands of the sliders' keys."""
        return {
            name: lambda _value, run=run: run()
            for name, run in self.slider_handlers().items()
        }

    def _slider_callbacks(self) -> dict[str, Callable[..., Any]]:
        """What the page calls as its sliders are moved, clicked and typed into, and
        for the menus of its names: what one offers, as it is raised, and what was
        chosen there."""
        return {
            "swap": lambda name: self.swap_slider(str(name)),
            "axis": lambda at: _choosing(self.axis_choices(int(at))),
            "put": lambda at, name: self.put(str(name), int(at)),
            "parameter": lambda which: _choosing(
                self.parameter_choices(self._ranged_plot(), int(which))
            ),
            "parametrize": lambda which, name: self._parametrize(int(which), str(name)),
            "slid": lambda name, position: self.slide(str(name), int(position)),
            "selected": lambda name: self.select_slider(str(name)),
            "slider": lambda name, field, text: self.type_slider(
                str(name), str(field), str(text)
            ),
        }

    def say(self, message: str) -> None:
        """Show a message on the pane's status line."""
        self._message = message
        self.page.said(message)

    def _show_sliders(self) -> None:
        """Have the page draw the sliders, and know what a picture says of them."""
        rows = [
            {
                "name": slider.name,
                **dict(zip(SLIDER_FIELDS, slider.texts(), strict=True)),
                "steps": slider.steps,
                "position": slider.position,
                "selected": slider.name == self.sliders.selected,
                "swap": SWAP,
                "hint": SWAP_HINT.format(name=slider.name),
            }
            for slider in self.sliders
        ]
        shown = [plot for plot in self.plots if plot.visible]
        self.page.sliders(_js(rows), _js(list(self.sliders.lines(shown))))

    def _restore_slider(self, name: str, field: str) -> None:
        self._show_sliders()

    def _evaluated(self, key: Any, node: Any, done: Callable[[float], None]) -> None:
        """Have the worker evaluate a typed expression, as it does a form's bounds."""
        request = asking.Numbers(
            pane=self.number, nodes=(node,), context=self._context
        )

        def answered(answer: Any) -> None:
            one = isinstance(answer, (tuple, list)) and len(answer) == 1
            done(float(answer[0]) if one else float("nan"))

        self.session.sample(key, lambda _report: request, answered)

    def _ranged_plot(self) -> Any:
        """The plot the parameter range fields are about, or None."""
        raise NotImplementedError

    def _parametrize(self, which: int, name: str) -> None:
        """Put a name in the place of a parameter of the plot the fields are about."""
        plot = self._ranged_plot()
        if plot is not None and which < len(plot.parameters):
            self.put_parameter(name, plot.parameters[which])

    def _axis_tags(self, names: Sequence[str], end: str) -> Any:
        """The names of the axes as the page shows them: the words, and whether they
        drop a menu."""
        return _js(
            [
                _tag(name, bool(self.axis_choices(at)), end)
                for at, name in enumerate(names)
            ]
        )

    def _parameter_tags(self, plot: Any, names: Sequence[str]) -> Any:
        """The same for the names of a plot's parameters."""
        return _js(
            [
                _tag(name, bool(self.parameter_choices(plot, which)), ":")
                for which, name in enumerate(names)
            ]
        )


class WebBackend:
    """Creates plot windows as panes in the page."""

    def __init__(self, page: Any, solids: Any, engine: Any) -> None:
        #: The page's 2D and 3D plotting modules, which share no drawing code, and the
        #: engine that samplings are posted to.
        self.page = page
        self.solids = solids
        self.engine = engine
        self.panes: dict[int, Any] = {}
        self._proxies: list[Any] = []
        # Visual settings (background, grid, stroke weight, tick offsets) from
        # `plot/appearance.py`, shared with the desktop so the JS modules hardcode none.
        look = _look()
        page.dress(look)
        solids.dress(look)

    def open(
        self, session: Any, kind: WindowKind, number: int, preferences: Prefer
    ) -> Any:
        """Open a pane in the page with the current preferences.

        A 2D pane uses none: it always opens with equal scales, and its polar toggle is
        deliberately not remembered. A 3D pane uses the grid size and wireframe setting,
        so a grid set in one pane carries over to the next.
        """
        if kind is WindowKind.THREE_D:
            pane: Any = Solid(
                session, number, self, preferences.grid, preferences.wire
            )
        else:
            pane = Pane(session, number, self)
        self.panes[number] = pane
        return pane

    def close(self, number: int) -> None:
        """Forget a pane that has closed."""
        self.panes.pop(number, None)

    def stop(self) -> None:
        """Remove every pane from the page when the app exits."""
        for pane in list(self.panes.values()):
            pane.dismiss()
        self.panes.clear()
        self.page.stop()
        self.solids.stop()
        for proxy in self._proxies:
            proxy.destroy()
        self._proxies = []

    def handed(self, table: dict[str, Callable[..., Any]]) -> Any:
        """Convert a table of callbacks into a JS object the page can call.

        The proxies are kept, since the page holds them while a pane is open and an
        unreferenced proxy could be collected.
        """
        import js
        from pyodide.ffi import create_proxy, to_js

        proxies = {name: create_proxy(call) for name, call in table.items()}
        self._proxies.extend(proxies.values())
        return to_js(proxies, dict_converter=js.Object.fromEntries)


class Pane(SlidingPane):
    """One 2D plot window, drawn by the page and tracked here.

    Implements what the session asks of a window, plus callbacks for the page: the
    view moved, a trace or scan was requested, a point was sent home, the pane closed.
    """

    kind = WindowKind.TWO_D

    def __init__(self, session: Any, number: int, backend: WebBackend) -> None:
        self.session = session
        self.number = number
        self.backend = backend
        self.plots: list[Shown] = []
        self.current = False
        self.title = ""
        #: Whether a demonstration step is showing here, which decides whether the pane
        #: closes when the demonstration ends.
        self.demonstrating = False
        #: Whether the pane's expressions use degrees, for polar curves and readings.
        self.degrees = False
        #: Whether the pane's coordinates are polar. Set by the page's toggle, which
        #: rereads every plot immediately.
        self.polar = False
        #: View history and the equal-scales lock. The current ranges live on the page,
        #: where drags change them; the history is here because Back is a command.
        #: `plot/actions.py` turns either into a framing.
        self._framing = actions.Framing()
        #: Parse state and context for typed bounds, taken from the last plot added.
        self._state = ParseState()
        self._context = Context()
        #: The exact values the four bounds of `Set range...` were last typed as (see
        #: `model.aligned`).
        self._spelled: tuple[Spelled, ...] = ()
        self._counter = 0
        self._serial = 0
        #: The plot under the last context menu, which per-plot entries act on. Kept
        #: here, as on the desktop, since the page only knows the serial.
        self._pointed: Shown | None = None
        #: The plot last traced, which selects whose parameter range the tool row shows.
        self._ridden: Shown | None = None
        self._message = ""
        self._make_sliders()
        self.page = backend.page.open(
            number,
            # Resample debounce delay, shared with the desktop via `plot/resample.py`.
            resample.RESAMPLE_DELAY_MS,
            _controls(controls.FLAT, self.commands()),
            _strip(forms.TRANGE),
            backend.handed(
                {
                    "changed": self.changed,
                    "closed": self.dismissed,
                    "touched": self.touched,
                    "stepped": self.stepped,
                    "traced": self.traced,
                    "scanned": self.scanned,
                    "author": self.author,
                    "home": self.home,
                    "fitted": self.fitted,
                    "hide": self.hide,
                    "menu": self.menu,
                    "card": self.card,
                    "command": self.command,
                    "remembered": self.remembered,
                    "centred": self.centred,
                    "typed": self.typed,
                    "ranged": self.ranged,
                    "spanned": self.spanned,
                    "copied": self.copied,
                    "exported": self.exported,
                    **self._slider_callbacks(),
                }
            ),
        )
        # Python owns polar mode, so it lights that button. The page owns the aspect lock
        # (a rubber-band zoom releases it) and lights that one itself.
        self.page.lit("view.polar", self.polar)

    # -- session interface -------------------------------------------------

    def add(self, plot: Plot, again: bool = False) -> Shown:
        """Add a plot to the pane, replacing one with the same identity.

        Replotting the same label updates the existing curve and keeps its color, so
        the picture doesn't reshuffle. One that is only read `again`, over other
        variables, also keeps its place in the legend, its style and whether it is
        shown.
        """
        fields = Plot.__dataclass_fields__
        shown = Shown(**{name: getattr(plot, name) for name in fields})
        existing = self.find(plot.worksheet, plot.label)
        at = len(self.plots)
        if existing is not None:
            shown.color, shown.paper = existing.color, existing.paper
            if again:
                at, shown.hidden = self.plots.index(existing), existing.hidden
                shown.connected = existing.connected
                shown.point_size = existing.point_size
            self._take_out(existing)
            at = min(at, len(self.plots))
        else:
            index = self._counter % len(PALETTE)
            shown.color, shown.paper = PALETTE[index], PAPER_PALETTE[index]
            self._counter += 1
        self._serial += 1
        shown.serial = self._serial
        # The pane takes its angle unit, and the grammar and context for typed bounds,
        # from the latest plot's worksheet.
        self.degrees = plot.context.angle is Angle.DEGREE
        self._state, self._context = plot.state, plot.context
        # A plot is read in the pane's coordinates, polar or Cartesian, and drawn
        # first over one turn in its worksheet's angle unit, as the range fields show
        # before the sampling answers.
        shown.reread(self.polar)
        shown.trange = turns(shown.context, 1)[0]
        if again and existing is not None and existing.parameters == shown.parameters:
            shown.trange, shown.spelled = existing.trange, existing.spelled
        self.plots.insert(at, shown)
        self.page.add(shown.serial, self._spec(shown), at)
        self.retitle()
        self._sync_sliders()
        self._start(shown, fresh=True)
        return shown

    def remove(self, plot: Shown) -> None:
        """Remove one plot from the pane, and the sliders no other plot has."""
        self._take_out(plot)
        self._sync_sliders()

    def _take_out(self, plot: Shown) -> None:
        """Remove a plot, leaving its sliders for one that takes its place."""
        if plot in self.plots:
            self.plots.remove(plot)
            self.page.remove(plot.serial)
        if self._ridden is plot:
            self._ridden = None
        if self._pointed is plot:
            self._pointed = None
        self.retitle()
        self._renamed()

    def clear(self) -> None:
        """Remove all plots, for the Del key and the tool row's `clear`, and forget what
        the pane's names were.

        Axis names and range fields go with the plots that set them.
        """
        with self.together():
            for plot in list(self.plots):
                self.remove(plot)
        self.sliders.clear()
        self.note(())

    def find(self, worksheet: int, label: str) -> Shown | None:
        """Return the plot with this worksheet and label, if the pane has it."""
        for plot in self.plots:
            if plot.worksheet == worksheet and plot.label == label:
                return plot
        return None

    def present(
        self,
        demonstrating: bool = False,
        camera: protocol.Camera | None = None,
        frame: protocol.Frame | None = None,
    ) -> None:
        """Show the pane and bring it to the front after a plot is added.

        A 2D pane has no camera, so `camera` changes nothing. The pane is framed on
        `frame`, if given, at equal scales (see `Framing.framed`).
        """
        if frame is not None:
            ranges = (frame.left, frame.right), (frame.bottom, frame.top)
            self._apply(self._framing.framed(self._where(), ranges))
        self.demonstrating = demonstrating
        self.page.present(demonstrating)

    def release(self, finished: bool = False) -> None:
        """End a demonstration, closing its pane if it ran to completion.

        Unlike a desktop window, a pane hides nothing that needs restoring. A finished
        gallery's pane closes so the page returns to the worksheet; a pane left open is
        told, so that a click on its picture is the pane's own gesture again.
        """
        if not self.demonstrating:
            return
        self.demonstrating = False
        if finished:
            self.close()
        else:
            self.page.released()

    def retitle(self, current: bool | None = None) -> None:
        """Title the pane by its plots, marking whether it receives the next plot."""
        if current is not None:
            self.current = current
        self.title = protocol.titled(
            self.kind,
            tuple(plot.text or plot.label for plot in self.plots),
            self.current,
        )
        self.page.retitle(self.title, self.current)

    def describe(self) -> protocol.WindowInfo:
        """Describe this pane for `Describe`."""
        (left, right), (low, high) = self._where()
        return protocol.WindowInfo(
            number=self.number,
            kind=self.kind,
            title=self.title,
            current=self.current,
            plots=tuple(
                protocol.PlotInfo(
                    worksheet=plot.worksheet,
                    label=plot.label,
                    text=plot.text,
                    kind=plot.kind,
                    hidden=plot.hidden,
                )
                for plot in self.plots
            ),
            xrange=(left, right),
            yrange=(low, high),
        )

    def close(self) -> None:
        """Close this pane and tell the session, as for any other close."""
        self.dismiss()
        self.session.closed(self.number)

    def dismiss(self) -> None:
        """Remove the pane from the page silently, since the session is ending."""
        self.page.dismiss()

    # -- page callbacks ----------------------------------------------------

    def changed(self) -> None:
        """Resample every plot after the view moved.

        The page debounces this and the sampler keys the jobs, so a drag costs one
        sampling per curve rather than one per frame.
        """
        for plot in self.plots:
            self._start(plot)

    def touched(self) -> None:
        """Make this pane the active one after the user clicks in it."""
        self.session.touched(self.number)

    def stepped(self) -> None:
        """Step the demonstration after a click on the picture of its step.

        The page sends this only while a step is showing, and the app drops it once the
        demonstration is over.
        """
        self.session.stepped()

    def dismissed(self) -> None:
        """The user closed this pane."""
        self.session.closed(self.number)

    def author(self, serial: int, text: str) -> None:
        """Author a traced point into its plot's worksheet.

        The text was formatted by the worker when it read the point, so the worksheet
        gets exactly the number the status line showed.
        """
        plot = self._plot(serial)
        if plot is not None and text:
            self.session.author(plot.worksheet, str(text))

    def home(self, width: float, height: float) -> Any:
        """Return the default framing for a canvas of this shape, as four numbers.

        Computed by `plot/view.py`, so the browser opens on the same framing as the
        desktop.
        """
        (left, right), (low, high) = view.home_range(float(width), float(height))
        return _js([left, right, low, high])

    def fitted(self, serial: Any, graph: Any) -> None:
        """Report that the page reframed because a new plot wasn't in view.

        The message comes from `plot/actions.py`, as on the desktop. The page says
        which case applied: a graph is reframed in y only, since its x range is what
        it was sampled over.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        said = actions.AUTOSCALED_Y if graph else actions.AUTOSCALED
        self.say(said.format(named=plot.named))

    def repolar(self, polar: bool) -> None:
        """Switch the pane's coordinates and read every plot again in them.

        The coordinates are tracked here because a plot's reading decides what is
        sampled (see `Plot.reread`). The page is told so its grid and pointer readout
        follow.
        """
        self.polar = bool(polar)
        self.page.polarized(self.polar)
        self.page.lit("view.polar", self.polar)
        for plot in self.plots:
            plot.reread(self.polar)
            plot.trange, plot.bounds = turns(plot.context, 1)[0], None
            plot.spelled = TURN_SPELLED
            plot.sampled = None
            self.page.respec(plot.serial, self._spec(plot))
            self._start(plot)
        # A plot's parameter and axes depend on its reading, so the range fields and
        # axis names change too.
        self._renamed()

    def connect(self, plot: Shown, connected: bool) -> None:
        """Connect or disconnect a data plot's points.

        As on the desktop, the setting carries over to the next data plot, and the app
        is told so the state file keeps it.
        """
        plot.connected = bool(connected)
        self.page.respec(plot.serial, self._spec(plot))
        self.session.adjusted(connected=plot.connected)

    def hide(self, serial: int, hidden: bool) -> None:
        """Hide or show a curve when its legend row is clicked.

        The plot stays in the pane and in `Describe`, and returns on the next click.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        plot.hidden = bool(hidden)
        self.page.respec(plot.serial, self._spec(plot))
        self._show_sliders()
        if not plot.hidden:
            self._start(plot)

    def remembered(self, x0: Any, x1: Any, y0: Any, y1: Any) -> None:
        """Record the current view in the history before the page moves it.

        Called once per gesture, not per frame, as on the desktop. The history is kept
        here because Back is a command handled by `plot/view.py`; the ranges stay on the
        page so a drag never waits on Python.
        """
        self._framing.remember(((float(x0), float(x1)), (float(y0), float(y1))))

    def centred(self, x: Any, y: Any) -> None:
        """Center the view on a double-clicked point.

        The framing comes from `plot/actions.py` and is pushed onto the history, so Back
        undoes an accidental recentering.
        """
        self._apply(self._framing.centred(self._where(), float(x), float(y)))

    def typed(self, name: Any, values: Any, role: Any = None) -> None:
        """Handle an applied form.

        `role` is the form button pressed. A 2D pane's forms have one button, but `role`
        is checked anyway so the interface matches the 3D camera dialog's.

        The form is that of the four view bounds, which are expressions like `-π`, not
        just floats. `plot/forms.py` parses them with the last plot's grammar, and the
        worker evaluates them, since the main thread evaluates nothing.
        """
        if not _applying(role) or str(name) != forms.RANGE.name:
            return
        texts = [str(one) for one in values]
        nodes = forms.parsed(texts, self._state)
        if nodes is None:
            self.say(forms.EXPRESSIONS)
            return
        request = asking.Numbers(
            pane=self.number, nodes=nodes, context=self._context, spelled=True
        )
        self.session.sample((self.number, RANGE), lambda _report: request, self._framed)

    def ranged(self, serial: Any, low: Any, high: Any) -> None:
        """Resample a plot over the parameter range typed into the tool row.

        Parsed like the view bounds. Unparsable text is reported and the fields revert
        to the plot's current range. A bound that parses but has no finite value
        reverts when the sampling answers.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        bounds = forms.parsed((str(low), str(high)), plot.state)
        if bounds is None:
            self._parameter()
            self.say(
                forms.PARAMETER_EXPRESSIONS.format(parameter=plot.parameter)
            )
            return
        plot.bounds = bounds
        self._start(plot)

    def spanned(self, serial: Any, low: Any, high: Any, spelled: Any = None) -> None:
        """Record the parameter range a sampling actually used, as the page reports,
        with the texts of its ends' exact values.

        The range arrived with the arrays at the page, which passes it on (as a 3D pane
        does with a surface's z range). The range fields then show the actual range,
        which is how a bound with no finite value reverts.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        plot.trange = (float(low), float(high))
        plot.spelled = _spelled(plot.trange, spelled)
        plot.bounds = None
        if plot is self._ranged_plot():
            self._parameter()

    def copied(self, text: Any, trouble: Any) -> None:
        """Report the result of copying the picture to the clipboard."""
        _copied(self.page, text, trouble)

    def exported(self, name: Any, wide: Any, tall: Any, trouble: Any) -> None:
        """Report the result of downloading the picture."""
        _exported(self.page, name, wide, tall, trouble)

    def traced(self, serial: int, at: float) -> None:
        """Evaluate one curve at the trace marker's position."""
        plot = self._plot(serial)
        if plot is None:
            return
        if plot is not self._ridden:
            # Tracing a curve selects it, so the range fields follow the marker.
            self._ridden = plot
            self._parameter()
        request = asking.Trace(
            pane=self.number,
            plot=plot.serial,
            generation=plot.generation,
            model=_bare(plot),
            at=float(at),
            degrees=self.degrees,
        )
        self.session.sample((self.number, TRACE), lambda _report: request, self._said)

    def scanned(self, serial: int) -> None:
        """Find every notable point of one curve within the view.

        The whole list is fetched at once, so stepping through with Tab needs no
        round trips to the worker.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        others = tuple(
            _bare(other)
            for other in self.plots
            if other is not plot and other.visible and other.kind in FUNCTIONS
        )
        (left, right), (low, high) = self._where()
        request = asking.Features(
            pane=self.number,
            plot=plot.serial,
            generation=plot.generation,
            model=_bare(plot),
            others=others,
            xrange=(left, right),
            yrange=(low, high),
            size=self._size(),
        )
        key = (self.number, FEATURES, plot.serial)
        self.session.sample(key, lambda _report: request, self._said)

    # -- controls ----------------------------------------------------------

    def commands(self) -> dict[str, Callable[[Any], None]]:
        """Return the dispatch table, keyed by `plot.controls` names.

        Controls missing from this table are left off the menu and the key bindings, so
        the browser doesn't offer what it can't do. Entries either call back into the
        page (which owns the view) or act on the plot list here.
        """
        return {
            "range.set": lambda _value: self._ask_range(),
            "view.all": lambda _value: self._framed_all(),
            "view.home": lambda _value: self._homed(),
            "view.back": lambda _value: self._step(-1),
            "view.forward": lambda _value: self._step(1),
            "view.zoom.in": lambda _value: self.page.zoom(1 / actions.ZOOM_FACTOR),
            "view.zoom.out": lambda _value: self.page.zoom(actions.ZOOM_FACTOR),
            "trace": lambda _value: self.page.trace(),
            "grid": lambda _value: self.page.grid(),
            "legend": lambda _value: self.page.legend(),
            "image.copy": lambda _value: self.page.copy(),
            "image.export": lambda _value: self.page.export(),
            "clear": lambda _value: self.clear(),
            "view.polar": lambda _value: self.repolar(not self.polar),
            "scales.equal": lambda _value: self.page.equalize(),
            "close": lambda _value: self.close(),
            "plot.remove": lambda _value: self._drop(),
            "points.connect": lambda _value: self._reconnect(),
            "points.size": lambda value: self._resize(value),
            **self._slider_commands(),
        }

    def command(self, name: Any, value: Any = None) -> None:
        """Run the control the page named.

        Unknown names are ignored. That happens normally when a menu stays open while
        the pane empties, and raising into a click handler would break the page.
        """
        run = self.commands().get(str(name))
        if run is not None:
            run(_given(value))

    def menu(self, state: Any) -> Any:
        """Return the pane's context menu as it should currently read.

        Built on each click rather than kept, since state like tracing can change by
        other means (a key, Escape), and a stale checkmark would be wrong.
        """
        return _entries(
            controls.menu(self._snapshot(state), page=True, offers=self.commands())
        )

    def card(self, state: Any) -> Any:
        """Return the menu for a legend row, which is about one plot."""
        return _entries(
            controls.card(self._snapshot(state), page=True, offers=self.commands())
        )

    def _snapshot(self, state: Any) -> controls.Flat:
        """Snapshot the pane state that the controls description reads.

        View state comes from the page. The plot under the click arrives as a serial,
        and its details are read from the plot here.
        """
        self._pointed = pointed = self._plot(_field(state, "pointed"))
        return controls.Flat(
            tracing=bool(_field(state, "tracing")),
            grid=bool(_field(state, "grid")),
            legend=bool(_field(state, "legend")),
            polar=self.polar,
            equal=bool(_field(state, "equal")),
            pointed=None
            if pointed is None
            else controls.Pointed(
                named=pointed.named,
                kind=pointed.kind,
                connected=pointed.connected,
            ),
        )

    def _drop(self) -> None:
        """Remove the plot the menu was opened over."""
        if self._pointed is not None:
            self.remove(self._pointed)

    def _reconnect(self) -> None:
        """Toggle `Connect points` for the plot the menu was opened over."""
        if self._pointed is not None:
            self.connect(self._pointed, not self._pointed.connected)

    def _resize(self, value: Any) -> None:
        """Set a data plot's point size from its menu; carries over to later plots."""
        plot = self._pointed
        if plot is None or plot.kind is not PlotKind.DATA:
            return
        plot.point_size = float(value)
        self.page.respec(plot.serial, self._spec(plot))
        self.session.adjusted(point_size=plot.point_size)

    # -- framing -----------------------------------------------------------

    def _apply(self, framed: actions.Framed) -> None:
        """Apply the result of a framing command.

        `plot/actions.py` does the arithmetic and history; this tells the page the new
        ranges and scale lock, and shows any message. With no ranges, the view stays.
        """
        if framed.ranges is not None:
            (left, right), (low, high) = framed.ranges
            self.page.reframe(left, right, low, high, self._framing.equal)
        if framed.message:
            self.say(framed.message)

    def _step(self, direction: int) -> None:
        """Step back or forward through the view history (Backspace, Shift-Backspace)."""
        self._apply(self._framing.stepped(self._where(), direction))

    def _homed(self) -> None:
        """Restore the default framing: x in [-5, 5], origin centered, equal scales.

        The scales relock, so Home always returns to how every pane opens.
        """
        width, height = self._size()
        self._apply(self._framing.home(self._where(), width, height))

    def _framed_all(self) -> None:
        """Frame everything drawn (`View all`) and report the outcome.

        The page computes the framing from bounding rectangles that came with each
        curve's samples; the messages come from `plot/actions.py`.
        """
        self._framing.remember(self._where())
        found = bool(self.page.autoscale())
        self.say(actions.FRAMED_ALL if found else actions.NOTHING_FRAMED)

    def _ask_range(self) -> None:
        """Open the `Set range...` form for the four view bounds.

        Uses `plot/forms.py`'s fields, as the desktop dialog does, prefilled with the
        current view.
        """
        (left, right), (low, high) = self._where()
        exact = self._spelled
        self.page.ask(
            _form(forms.RANGE, self.number),
            _js([*ends(left, right, exact[:2]), *ends(low, high, exact[2:])]),
        )

    def _framed(self, answer: Any) -> None:
        """Frame the view on the evaluated bounds, or report why not.

        Each failure gets its own message, so a bad bound is never silently ignored. A
        string answer is the worker's own error, which is reported as is. Each bound
        comes with its exact value, which the form shows for as long as the view keeps
        the bound.
        """
        if isinstance(answer, str) and answer:
            self.say(answer)
            return
        pairs = _pairs(answer)
        if len(pairs) != 4:
            self.say(forms.NOT_NUMBERS)
            return
        values = tuple(value for value, _ in pairs)
        trouble = forms.framed(values)
        if trouble:
            self.say(trouble)
            return
        self._spelled = pairs
        left, right, bottom, top = values
        self._apply(self._framing.typed(self._where(), ((left, right), (bottom, top))))
        self.say(forms.showing(left, right, bottom, top))

    # -- axes and parameter range ------------------------------------------

    def _show_names(self) -> None:
        """Label the axes, and name the angle and the distance in polar coordinates, as
        the desktop does.

        The vertical axis that no variable is on gets the label of the only curve, or
        nothing if there are several (that's what the legend is for). Kinds without axes
        don't contribute, so a parametric pair beside `SIN(x)` still leaves an x axis.
        In polar coordinates no variable is an axis, and neither is labeled; the two
        coordinates are named beside the button.
        """
        names = [", ".join(each) for each in self.names_on_axes()]
        single = self.plots[0] if len(self.plots) == 1 else None
        labels = ["", ""] if self.polar else list(names)
        if not labels[1] and not self.polar and single and single.kind in FUNCTIONS:
            labels[1] = single.label
        tags = _js([]) if self.polar else self._axis_tags(labels, "")
        self.page.named(*labels, tags)
        polar: list[dict[str, Any]] = []
        if self.polar and any(plot.on_axes for plot in self.plots):
            polar = [
                {**tag, "text": lead + tag["text"]}
                for lead, name, own, at in zip(
                    POLAR_NAMES, names, (ANGLE, RADIUS), (0, 1), strict=True
                )
                for tag in (_tag(name or own, bool(self.axis_choices(at)), ""),)
            ]
        self.page.coordinates(_js(polar))
        self._parameter()

    def _parameter(self) -> None:
        """Tell the page which plot the tool row's range fields describe, if any.

        That's the traced curve, or else the last parametrized plot added. Bounds are
        formatted here with `ends`, like all fields.
        """
        plot = self._ranged_plot()
        if plot is None:
            self.page.parametrized(None, _js([]), "", "")
            return
        self.page.parametrized(
            plot.serial,
            self._parameter_tags(plot, [plot.parameter]),
            *ends(*plot.trange, plot.spelled),
        )

    def _ranged_plot(self) -> Shown | None:
        """Return the plot the range fields describe, or None."""
        ridden = self._ridden
        if ridden is not None and ridden in self.plots and ridden.kind in PARAMETRIZED:
            return ridden
        for plot in reversed(self.plots):
            if plot.kind in PARAMETRIZED:
                return plot
        return None

    # -- sampling ----------------------------------------------------------

    def _start(self, plot: Shown, fresh: bool = False, slid: bool = False) -> None:
        """Request a sampling of this plot over the current view, or at new values of
        its sliders if only those moved (`slid`).

        `plot/resample.py`'s rule that data plots are sampled only once is
        reimplemented here, since it reads samples and this side has none.
        """
        if plot.hidden:
            return
        if plot.kind is PlotKind.DATA and plot.sampled == plot.slider_values:
            return
        plot.generation += 1
        (left, right), (low, high) = self._where()
        request = asking.Sample(
            pane=self.number,
            plot=plot.serial,
            generation=plot.generation,
            model=_bare(plot),
            xrange=(left, right),
            yrange=(low, high),
            size=self._size(),
            degrees=self.degrees,
            slid=slid,
        )
        generation = plot.generation
        self.sliders.asked(plot)
        plot.sampled = plot.slider_values
        self.page.starting(plot.serial, plot.generation, fresh)
        self.session.sample(
            (self.number, plot.serial),
            lambda _report: request,
            lambda answer: self._answered(plot, generation, answer),
        )

    def _answered(self, plot: Shown, generation: int, answer: Any) -> None:
        """Handle a finished sampling, as reported by the page, and sample the plot
        again if a slider moved meanwhile.

        The arrays were already drawn by the page; only an error arrives here, and is
        reported to the app.
        """
        message = _trouble(answer)
        plot.trouble = message
        if message:
            self.session.trouble(self.number, plot.label, message)
        if plot.generation == generation and self.sliders.landed(plot):
            self._start(plot, slid=True)

    def _said(self, answer: Any) -> None:
        """Handle a finished reading or scan, reporting only failures."""
        message = _trouble(answer)
        if message:
            self.session.trouble(self.number, "", message)

    # -- bookkeeping -------------------------------------------------------

    def _plot(self, serial: Any) -> Shown | None:
        if serial is None:
            return None
        for plot in self.plots:
            if plot.serial == int(serial):
                return plot
        return None

    def _spec(self, plot: Shown) -> Any:
        """Describe how the page should draw one plot: appearance and name, no numbers.

        `named` is the app's rendering, cut to one line; the page never renders
        expressions, as desktop windows don't.

        There are two colors, as on the desktop: one for the dark pane and one for the
        white background of copied or exported pictures. Both come from
        `plot/model.py`.
        """
        return _js(
            {
                "kind": str(plot.kind),
                "label": plot.label,
                "name": plot.named,
                "color": plot.color,
                "paper": plot.paper,
                "connected": bool(plot.connected),
                "size": float(plot.point_size),
                "hidden": bool(plot.hidden),
                "trange": [float(plot.trange[0]), float(plot.trange[1])],
            }
        )

    def _where(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the page's current view as x and y ranges."""
        shown = self.page.view()
        return (float(shown[0]), float(shown[1])), (float(shown[2]), float(shown[3]))

    def _size(self) -> tuple[float, float]:
        """Return the canvas size in pixels, which sets the sampling tolerance.

        Sampling works in screen space, so the canvas size decides how finely a curve
        is sampled.
        """
        shown = self.page.view()
        return (max(float(shown[4]), 100.0), max(float(shown[5]), 100.0))


class Solid(SlidingPane):
    """One 3D plot window, drawn by the page and tracked here.

    Like `Pane` but simpler: there's no view to move, trace marker or framing. It owns
    the shared box, the grid resolution and the wireframe setting. Only the box, the
    grid and the parameter ranges of a parametric surface or space curve trigger
    evaluation, as on the desktop, so rotating costs nothing.

    All surfaces in a pane share one box so they can be compared honestly.
    `plot/view.py` pools each surface's spans into the box, and a surface whose mesh
    was built for a different box is rebuilt. A pane with one surface evaluates it
    once.
    """

    kind = WindowKind.THREE_D
    axis_count = 3

    def __init__(
        self, session: Any, number: int, backend: WebBackend, grid: int, wire: bool
    ) -> None:
        self.session = session
        self.number = number
        self.backend = backend
        self.plots: list[Standing] = []
        self.polar = False
        self.current = False
        self.title = ""
        #: Whether a demonstration step is showing here, which decides whether the pane
        #: closes when the demonstration ends.
        self.demonstrating = False
        #: The floor as last typed into the x and y fields, which the box falls back
        #: to: what surfaces stand on alone, and what a box fitted to shapes holds
        #: beside them (see `view.floored`).
        self.xdomain = view.DEFAULT_DOMAIN
        self.ydomain = view.DEFAULT_DOMAIN
        # Start with the session's sticky grid (the last surface's), clamped like a
        # typed one so a pane never samples finer than it can draw.
        square = _grid(grid)
        self.grid = (square, square)
        #: Whether surfaces are drawn as wireframe: initially the sticky setting, then
        #: this pane's toggle.
        self.wired = bool(wire)
        #: The box's z range, the whole box (whose x and y are the typed floor unless a
        #: shape is in the pane, see `view.boxed`), and the box typed into the tool
        #: row, if any. A typed box isn't autoscaled away by the next plot.
        self.zrange = view.DEFAULT_ZRANGE
        self.box: view.Spans | None = None
        self._fixed: view.Spans | None = None
        #: The number of the last search View all made for implicit surfaces, and the
        #: surfaces it still waits for, so that the box is fitted once, when all are
        #: found, and an older search's answers are dropped.
        self._search = 0
        self._seeking: list[Standing] = []
        #: Parse state and context for typed bounds, taken from the last surface added.
        self._state = ParseState()
        self._context = Context()
        #: Counter of box edits, so a superseded edit's result can't override a newer
        #: one.
        self._edit = 0
        #: The exact values the box fields were last typed as, an end of an axis at a
        #: time (see `model.aligned`).
        self._spelled: tuple[Spelled, ...] = ()
        self._counter = 0
        self._serial = 0
        #: The surface under the last context menu, which per-surface entries act on.
        self._pointed: Standing | None = None
        self._message = ""
        self._make_sliders()
        self.page = backend.solids.open(
            number,
            _controls(controls.SOLID, self.commands()),
            _strip(forms.BOX),
            _strip(forms.PARAMETERS),
            _form(forms.CAMERA, number),
            backend.handed(
                {
                    "closed": self.dismissed,
                    "touched": self.touched,
                    "stepped": self.stepped,
                    "framed": self.framed,
                    "ranged": self.ranged,
                    "stood": self.stood,
                    "hide": self.hide,
                    "menu": self.menu,
                    "card": self.card,
                    "command": self.command,
                    "typed": self.typed,
                    "copied": self.copied,
                    "exported": self.exported,
                    **self._slider_callbacks(),
                }
            ),
        )
        self._show()
        self._show_names()
        self.page.lit("mesh", self.wired)
        self.page.enable("view.all", False)
        # Initial camera from `plot/actions.py`, so it matches the desktop.
        self._look(actions.CAMERA)

    # -- session interface -------------------------------------------------

    def add(self, plot: Plot, again: bool = False) -> Standing:
        """Add a surface to the pane, replacing one with the same identity.

        One that is only read `again`, over other variables, keeps its place in the
        legend and whether it is shown.
        """
        fields = Surface.__dataclass_fields__
        standing = Standing(**{name: getattr(plot, name) for name in fields})
        existing = self.find(plot.worksheet, plot.label)
        at = len(self.plots)
        if existing is not None:
            if again:
                at, standing.hidden = self.plots.index(existing), existing.hidden
            # A replacement keeps the color and wireframe setting, so replotting doesn't
            # reshuffle the picture.
            standing.color, standing.paper = existing.color, existing.paper
            standing.wire = existing.wire
            standing.ranges, standing.spelled = kept_ranges(
                existing, standing, again
            )
            # Where View all found it stays where the box is fitted to, so that plotting
            # it again leaves the box as it is.
            if existing.implicit and standing.implicit:
                standing.reach = existing.reach
            self._take_out(existing)
            at = min(at, len(self.plots))
        else:
            index = self._counter % len(SOLID_PALETTE)
            standing.color, standing.paper = SOLID_PALETTE[index], SOLID_PAPER[index]
            self._counter += 1
            standing.wire = self.wired
        self._serial += 1
        standing.serial = self._serial
        # Typed bounds are read with the grammar and context of the last surface added.
        self._state, self._context = plot.state, plot.context
        self.plots.insert(at, standing)
        self.page.add(standing.serial, self._spec(standing), at)
        self.retitle()
        self._sync_sliders()
        self.page.enable("view.all", True)
        self._start(standing)
        return standing

    def remove(self, plot: Standing) -> None:
        """Remove one surface from the pane, with the sliders no other one has, and
        recompute the box without it."""
        self._take_out(plot)
        self._sync_sliders()

    def _take_out(self, plot: Standing) -> None:
        """Remove a surface, leaving its sliders for one that takes its place."""
        if plot in self.plots:
            self.plots.remove(plot)
            self.page.remove(plot.serial)
        if self._pointed is plot:
            self._pointed = None
        self.retitle()
        self._renamed()
        self._rebox()

    def clear(self) -> None:
        """Remove all surfaces, for the Del key and the tool row's `clear`, and forget
        what the pane's names were."""
        with self.together():
            for plot in list(self.plots):
                self.remove(plot)
        self.sliders.clear()
        self.note(())

    def find(self, worksheet: int, label: str) -> Standing | None:
        """Return the surface with this worksheet and label, if the pane has it."""
        for plot in self.plots:
            if plot.worksheet == worksheet and plot.label == label:
                return plot
        return None

    def present(
        self,
        demonstrating: bool = False,
        camera: protocol.Camera | None = None,
        frame: protocol.Frame | None = None,
    ) -> None:
        """Show the pane and bring it to the front after a plot is added, looked at
        from `camera` if given. A 3D pane has no framing of the plane, so `frame`
        changes nothing.

        A demonstration step's camera is that step's alone: the page keeps the camera
        it replaces, and the next step without one turns back to it, so the steps
        after it arrive as they would have without it. A turn made by hand during the
        step goes with the step. A step or a plot without a camera leaves the camera
        where it is, turned by hand or not.
        """
        if camera is None:
            if demonstrating:
                self.page.unpose()
        elif demonstrating:
            self.page.pose(camera.elevation, camera.azimuth, camera.distance)
        else:
            self._look(camera)
        self.demonstrating = demonstrating
        self.page.present(demonstrating)

    def release(self, finished: bool = False) -> None:
        """End a demonstration, closing its pane if it ran to completion.

        Unlike a desktop window, a pane hides nothing that needs restoring. A finished
        gallery's pane closes so the page returns to the worksheet; a pane left open is
        told, so that a click on its picture is the pane's own gesture again.
        """
        if not self.demonstrating:
            return
        self.demonstrating = False
        if finished:
            self.close()
        else:
            self.page.released()

    def retitle(self, current: bool | None = None) -> None:
        """Title the pane by its plots, marking whether it receives the next plot."""
        if current is not None:
            self.current = current
        self.title = protocol.titled(
            self.kind,
            tuple(plot.text or plot.label for plot in self.plots),
            self.current,
        )
        self.page.retitle(self.title, self.current)

    def describe(self) -> protocol.WindowInfo:
        """Describe this pane for `Describe`, reporting the box's x and y as its
        ranges."""
        return protocol.WindowInfo(
            number=self.number,
            kind=self.kind,
            title=self.title,
            current=self.current,
            plots=tuple(
                protocol.PlotInfo(
                    worksheet=plot.worksheet,
                    label=plot.label,
                    text=plot.text,
                    kind=plot.kind,
                    hidden=plot.hidden,
                )
                for plot in self.plots
            ),
            xrange=(float(self._current()[0][0]), float(self._current()[0][1])),
            yrange=(float(self._current()[1][0]), float(self._current()[1][1])),
        )

    def close(self) -> None:
        """Close this pane and tell the session, as for any other close."""
        self.dismiss()
        self.session.closed(self.number)

    def dismiss(self) -> None:
        """Remove the pane from the page silently, since the session is ending."""
        self.page.dismiss()

    # -- page callbacks ----------------------------------------------------

    def touched(self) -> None:
        """Make this pane the active one after the user clicks in it."""
        self.session.touched(self.number)

    def stepped(self) -> None:
        """Step the demonstration after a click on the picture of its step.

        The page sends this only while a step is showing, and the app drops it once the
        demonstration is over.
        """
        self.session.stepped()

    def dismissed(self) -> None:
        """The user closed this pane."""
        self.session.closed(self.number)

    def framed(self, *typed: Any) -> None:
        """Handle the box typed into the tool row.

        This, the parameter ranges (see `ranged`) and the grid dialog (see `typed`) are
        the only typing in a 3D pane that changes what is computed. The box fields are
        expressions such as `-π` or `2π`, parsed with the last surface's grammar and
        evaluated by the worker; the box changes when the numbers come back. Emptying
        one gives the box back to the plots, as View all does. Unreadable fields are
        reset to their current values.
        """
        texts = [str(one).strip() for one in typed]
        if len(texts) == 6 and not all(texts):
            self._edit += 1
            self.view_all()
            return
        bounds = forms.parsed(texts, self._state) if len(texts) == 6 else None
        if bounds is None:
            self._show()
            self.say(forms.BOX_EXPRESSIONS)
            return
        self._edit += 1
        edit = self._edit
        edited = forms.edited(texts, self._shown())
        request = asking.Numbers(
            pane=self.number, nodes=bounds, context=self._context, spelled=True
        )
        self.session.sample(
            (self.number, BOX),
            lambda _report: request,
            lambda answer: self._boxed(edit, edited, answer),
        )

    def _boxed(self, edit: int, edited: tuple[bool, bool, bool], answer: Any) -> None:
        """Apply the evaluated bounds of the box, or restore the old ones.

        A bound that failed to evaluate comes back as NaN, which `plot/forms.py`
        rejects. A string answer is the worker's own error and is reported as is. Each
        bound comes with its exact value, which its field shows for as long as the box
        keeps it.
        """
        if edit != self._edit:
            return
        if isinstance(answer, str) and answer:
            self._show()
            self.say(answer)
            return
        pairs = _pairs(answer)
        values = tuple(value for value, _ in pairs)
        trouble = forms.bounded(values)
        if trouble:
            self._show()
            self.say(trouble)
            return
        self._spelled = pairs
        x0, x1, y0, y1, z0, z1 = values
        self.reframe((x0, x1), (y0, y1), (z0, z1), edited)

    def stood(
        self,
        serial: Any,
        span: Any,
        drawn: Any,
        parameters: Any = None,
        spelled: Any = None,
    ) -> None:
        """Record a drawn plot's value spans and the box it was built in.

        The page passes these on from the answer it drew, with the parameter ranges a
        parametric surface or space curve was sampled over and the texts of their ends'
        exact values, which the parameter fields then show; that is how typed bounds
        that came to no range revert. The spans are pooled into the pane's box via
        `plot/view.py`, and any mesh built for a different box is rebuilt, unless only
        a slider moved. An implicit surface has no spans: it is sampled over the box,
        and gives it its reach once View all has searched for it.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        plot.spans = _spans(span)
        if plot.slid:
            return
        plot.standing = _box(drawn)
        ranges = _ranges(parameters)
        if plot.spatial and ranges:
            plot.ranges, plot.bounds = ranges, None
            plot.spelled = _spelled([end for span in ranges for end in span], spelled)
            self._parameters()
        self._rebox()

    def ranged(self, serial: Any, *typed: Any) -> None:
        """Resample a parametric surface or space curve over the ranges typed into its
        parameter fields, two bounds per parameter.

        Parsed like the box. Unparsable text is reported and the fields revert to
        the plot's current ranges; bounds that parse but make no range revert when the
        sampling answers.
        """
        plot = self._plot(serial)
        if plot is None or not plot.spatial:
            return
        texts = [str(one) for one in typed][: 2 * len(plot.parameters)]
        bounds = forms.parsed(texts, plot.state)
        if bounds is None or len(bounds) != 2 * len(plot.parameters):
            self._parameters()
            self.say(
                forms.PARAMETER_EXPRESSIONS.format(
                    parameter=forms.named(plot.parameters)
                )
            )
            return
        plot.bounds = bounds
        self._start(plot)

    def rewire(self, wired: Any) -> None:
        """Switch every surface between wireframe and solid (the `mesh` control).

        The setting carries over to the next surface, here or in a new pane. No
        evaluation is needed, since the page already has both drawings.
        """
        self.wired = bool(wired)
        for plot in self.plots:
            plot.wire = self.wired
            self.page.respec(plot.serial, self._spec(plot))
        self.page.lit("mesh", self.wired)
        self.session.adjusted(wire=self.wired)

    def hide(self, serial: Any, hidden: Any) -> None:
        """Hide or show a surface when its legend row is clicked.

        The surface stays in the pane and in `Describe`. The box is recomputed without
        hidden surfaces.
        """
        plot = self._plot(serial)
        if plot is None:
            return
        plot.hidden = bool(hidden)
        self.page.respec(plot.serial, self._spec(plot))
        self._show_sliders()
        self._rebox()

    # -- controls ----------------------------------------------------------

    def commands(self) -> dict[str, Callable[[Any], None]]:
        """Return the dispatch table, keyed by `plot.controls` names.

        Most entries are camera moves the page handles over existing vertices, and none
        start an evaluation. Controls this backend can't do yet are omitted and not
        offered.
        """
        return {
            "camera.home": lambda _value: self._look(actions.CAMERA),
            "camera.xy": lambda _value: self._face("camera.xy"),
            "camera.xz": lambda _value: self._face("camera.xz"),
            "camera.yz": lambda _value: self._face("camera.yz"),
            "camera.spin": lambda _value: self.page.spin(self._rotating()),
            "view.all": lambda _value: self.view_all(),
            "box.double": lambda _value: self.scale_box(2.0),
            "box.halve": lambda _value: self.scale_box(0.5),
            "view.inspect": lambda _value: self._inspect(),
            "grid.set": lambda _value: self._ask_grid(),
            "image.copy": lambda _value: self.page.copy(),
            "image.export": lambda _value: self.page.export(),
            "surface.remove": lambda value: self._remove_at(value),
            "clear": lambda _value: self.clear(),
            "close": lambda _value: self.close(),
            "mesh": lambda _value: self.rewire(not self.wired),
            "box": lambda _value: self.page.box(),
            "axes": lambda _value: self.page.lining(),
            "names": lambda _value: self.page.naming(),
            "legend": lambda _value: self.page.legend(),
            "surface.wire": lambda _value: self._rewire_one(),
            "plot.remove": lambda _value: self._drop(),
            **self._slider_commands(),
        }

    def command(self, name: Any, value: Any = None) -> None:
        """Run the control the page named."""
        run = self.commands().get(str(name))
        if run is not None:
            run(_given(value))

    def menu(self, state: Any) -> Any:
        """Return the pane's context menu as it should currently read."""
        return _entries(
            controls.menu(self._snapshot(state), page=True, offers=self.commands())
        )

    def card(self, state: Any) -> Any:
        """Return the menu for a legend row, which is about one surface."""
        return _entries(
            controls.card(self._snapshot(state), page=True, offers=self.commands())
        )

    def _snapshot(self, state: Any) -> controls.Solid:
        """Snapshot the pane state that the controls description reads.

        Surface names and wireframe state come from here, camera and panel state from
        the page.
        """
        self._pointed = pointed = self._plot(_field(state, "pointed"))
        if pointed is not None and pointed.spatial:
            self._parameters()
        return controls.Solid(
            spinning=bool(_field(state, "spinning")),
            wired=self.wired,
            boxed=bool(_field(state, "boxed")),
            axes=bool(_field(state, "axes")),
            named=bool(_field(state, "names")),
            legend=bool(_field(state, "legend")),
            surfaces=tuple(plot.named for plot in self.plots),
            pointed=None
            if pointed is None
            else controls.Pointed(
                named=pointed.named,
                kind=pointed.kind,
                wire=pointed.wire,
            ),
        )

    def _look(self, camera: protocol.Camera) -> None:
        """Move the camera to the given elevation, azimuth and distance.

        The plane presets use distance zero, meaning keep the current distance.
        """
        self.page.look(camera.elevation, camera.azimuth, camera.distance)

    def _face(self, name: str) -> None:
        """Face the plane named by a camera preset control."""
        one = controls.control(name, controls.SOLID)
        self._look(actions.facing(one.value))

    def _rotating(self) -> str:
        """Return the message shown while spinning, naming the key that stops it."""
        keys = controls.keys(controls.control("camera.spin", controls.SOLID), page=True)
        return actions.ROTATING.format(key=keys[0])

    def _remove_at(self, value: Any) -> None:
        """Remove the surface at this index, from the `Remove` submenu."""
        at = int(value)
        if 0 <= at < len(self.plots):
            self.remove(self.plots[at])

    def _drop(self) -> None:
        """Remove the surface the legend row menu was opened over."""
        if self._pointed is not None:
            self.remove(self._pointed)

    def _rewire_one(self) -> None:
        """Toggle one surface between wireframe and solid, from its legend row.

        This is a per-surface exception: it doesn't change the sticky preference or the
        `mesh` button. No evaluation is needed.
        """
        plot = self._pointed
        if plot is None:
            return
        plot.wire = not plot.wire
        self.page.respec(plot.serial, self._spec(plot))

    # -- the box and the camera ----------------------------------------------

    def _inspect(self) -> None:
        """Open the `camera...` dialog, or close it if it is open. The camera is the
        page's, which fills in the fields itself."""
        self.page.inspect()

    def typed(self, name: Any, values: Any, role: Any = None) -> None:
        """Handle the camera dialog's Apply or the grid dialog's OK.

        The camera's three fields, azimuth, elevation and distance, are expressions
        such as `π/4`: parsed here with the last surface's grammar and evaluated by
        the worker, as the box fields are. Either way the fields are refilled to match
        the result.
        """
        if str(name) == forms.GRID.name and _applying(role):
            self.regrid([str(one) for one in values])
        if str(name) != forms.CAMERA.name or not _applying(role):
            return
        texts = [str(one) for one in values]
        nodes = forms.parsed(texts, self._state) if len(texts) == 3 else None
        if nodes is None:
            self.say(forms.CAMERA_EXPRESSIONS)
            self.page.showing()
            return
        request = asking.Numbers(pane=self.number, nodes=nodes, context=self._context)
        self.session.sample((self.number, CAMERA), lambda _report: request, self._aimed)

    def _aimed(self, answer: Any) -> None:
        """Apply the evaluated camera fields, or report why not.

        A field that failed to evaluate comes back as NaN, which `plot/forms.py`
        rejects. A string answer is the worker's own error and is reported as is.
        """
        values = tuple(answer) if isinstance(answer, (tuple, list)) else ()
        if isinstance(answer, str) and answer:
            trouble = answer
        else:
            trouble = forms.aimed(values)
        if trouble:
            self.say(trouble)
        else:
            azimuth, elevation, distance = (float(value) for value in values)
            self.page.look(elevation, azimuth, max(distance, 0.1))
        self.page.showing()

    def reframe(
        self,
        xrange: tuple[float, float],
        yrange: tuple[float, float],
        zrange: tuple[float, float],
        edited: Sequence[bool] | None = None,
    ) -> None:
        """Apply a box typed into the tool row.

        `edited` says which axes were typed into, as `forms.edited` does; without it,
        an axis is edited if it differs from the box shown, up to the rounding of the
        fields.

        A typed box overrides autoscaling from then on, so later plots don't reframe
        it. An edited x or y is also the typed floor (see `view.floored`) from then
        on. In a pane of surfaces only an edited z fixes the box, since x and y are the
        floor; with a shape in the pane, any edit fixes the whole box as typed.
        Unedited fields change nothing, so the autoscaled box isn't frozen by typing
        elsewhere.

        Surfaces are evaluated anew over a floor that moved, and implicit surfaces over
        a box that moved, as `_rebox` says.
        """
        typed = (xrange, yrange, zrange)
        if edited is None:
            shown = self._current()
            edited = [not forms.alike(one, was) for one, was in zip(typed, shown)]
        if not any(edited):
            self._show()
            return
        if edited[0]:
            self.xdomain = xrange
        if edited[1]:
            self.ydomain = yrange
        if (self._spatial() and any(edited)) or edited[2]:
            self._fixed = typed
        self._rebox()

    def view_all(self) -> None:
        """Fit the box to the plots, undoing a typed one.

        Each implicit surface shown is searched for first (see `surface.reach`), from
        the box the other plots give, and the box is fitted once all are found; an
        implicit surface is not searched for otherwise, so a new one keeps the box.
        """
        self._fixed = None
        self._search += 1
        self._seeking = [plot for plot in self.plots if plot.implicit and plot.visible]
        if not self._seeking:
            self._rebox()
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
        for plot in self._seeking:
            request = asking.Reach(
                pane=self.number, model=_solid(plot), start=start.spans
            )
            self.session.sample(
                (self.number, plot.serial, REACH),
                lambda _report, request=request: request,
                lambda answer, plot=plot: self._reached(search, plot, answer),
            )

    def _reached(self, search: int, plot: Standing, answer: Any) -> None:
        """Take where an implicit surface was found to be, and fit the box once the
        last one searched for is found. One the search failed for has no reach, and
        the pane says why."""
        if search != self._search or plot not in self._seeking:
            return
        self._seeking.remove(plot)
        plot.reach = _reach(answer)
        if isinstance(answer, str) and answer:
            self.say(f"{plot.label}: {answer}")
        if not self._seeking:
            self._rebox()

    def scale_box(self, factor: float) -> None:
        """Double or halve the box on every axis about its center, as if typed into
        the fields, so it holds through later plots and View all undoes it. A box the
        numbers can't hold is refused (see `view.scaled`)."""
        box = view.scaled(self._current(), factor)
        if box is None:
            self.say(actions.unscaled(factor))
            return
        x, y, z = box
        self._spelled = ()
        self._edit += 1
        self.reframe(x, y, z, (True, True, True))

    # -- the grid ----------------------------------------------------------

    def _ask_grid(self) -> None:
        """Open the `Grid...` form, filled with the pane's grid, as the desktop
        dialog is."""
        counts = _js([entered(count) for count in self.grid])
        self.page.ask(_form(forms.GRID, self.number), counts)

    def regrid(self, texts: Sequence[str]) -> None:
        """Apply the two counts typed into the `Grid...` form, clamped as
        `forms.counts` says, or refuse them if they aren't numbers.

        A changed grid carries over to the next pane: the sticky value is one count, so
        a rectangular grid passes on its finer axis. Every plot is evaluated anew on
        it. An unchanged grid changes nothing.
        """
        grid = forms.counts(texts) if len(texts) == 2 else None
        if grid is None:
            self.say(forms.GRID_NUMBERS)
            return
        if grid == self.grid:
            return
        self.session.adjusted(grid=max(grid))
        self.grid = grid
        self.reevaluate()

    # -- evaluation --------------------------------------------------------

    def reevaluate(self) -> None:
        """Re-evaluate every plot, after a grid change."""
        for plot in self.plots:
            self._start(plot)

    def _start(self, plot: Standing, slid: bool = False) -> None:
        """Request this plot's geometry over the grid: a surface's over the floor
        `_floor` gives, an implicit surface's over the box as it stands.

        After a slider moved (`slid`), the box stays as it is, and so does the floor a
        surface was evaluated over, so that what changes in the picture is the surface;
        one that was never drawn still gets its box.

        This is the only thing that starts an evaluation; camera moves never do.
        """
        plot.generation += 1
        plot.slid = slid and plot.standing is not None
        floor = self._floor()
        if not plot.shape:
            if plot.slid and plot.ground is not None:
                floor = plot.ground
            plot.ground = floor
        request = asking.Grid(
            pane=self.number,
            plot=plot.serial,
            generation=plot.generation,
            model=_solid(plot),
            xdomain=floor[0],
            ydomain=floor[1],
            grid=self.grid,
            box=self._current() if plot.slid else self._box(plot),
        )
        generation = plot.generation
        self.sliders.asked(plot)
        plot.asked = request.box
        self.page.starting(plot.serial, plot.generation)
        self.session.sample(
            (self.number, plot.serial),
            lambda _report: request,
            lambda answer: self._answered(plot, generation, answer),
        )

    def _box(self, plot: Standing) -> view.Spans | None:
        """Return the box to place this surface in, or None to use its own.

        A surface alone in the pane determines the box. One added beside others is
        drawn in their box and may change it once evaluated. A typed box overrides
        both. An implicit surface is sampled over the box the others give, or the
        typed floor does.
        """
        if plot.implicit:
            found = self._found(implicit=True)
            assert found is not None
            return found.spans
        if self._fixed is not None:
            if self._spatial():
                return self._fixed
            return (self.xdomain, self.ydomain, self._fixed[2])
        others = [
            one
            for one in self.plots
            if one is not plot and one.visible and one.standing is not None
        ]
        return self._current() if others else None

    def _current(self) -> view.Spans:
        """The pane's box as it stands, which the tool row shows: x and y are the
        typed floor in a pane of surfaces."""
        if self.box is not None and self._spatial():
            return self.box
        return (self.xdomain, self.ydomain, self.zrange)

    def _spatial(self) -> bool:
        """Whether a parametric surface, space curve or implicit surface is in the
        pane, which makes its box one scale on all axes."""
        return any(plot.shape for plot in self.plots)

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
        for plot in self.plots:
            if not plot.visible:
                continue
            if plot.implicit:
                implicit.append(plot.reach)
            elif not plot.spans:
                continue
            elif len(plot.spans) == 3:
                x, y, z = plot.spans
                shapes.append((x, y, z))
            else:
                heights.extend(plot.spans)
        return heights, shapes, implicit

    def _floor(self) -> view.Ranges:
        """The floor surfaces are evaluated over, as `view.floored` gives it for the
        plots as they stand."""
        _, shapes, implicit = self._measured()
        return view.floored(self.xdomain, self.ydomain, shapes, self._fixed, implicit)

    def _found(self, implicit: bool = False) -> view.Boxed | None:
        """The box `view.boxed` gives the plots as they stand, with an implicit
        surface in the pane if `implicit`."""
        heights, shapes, shown = self._measured()
        if implicit and not shown:
            shown = [view.UNREACHED]
        return view.boxed(
            self.xdomain, self.ydomain, heights, shapes, self._fixed, shown
        )

    def _rebox(self) -> None:
        """Recompute the shared box and show it, and rebuild meshes built for a
        different one, evaluating implicit surfaces anew over it and surfaces over a
        floor that moved (see `_floor`). The `view all` button is enabled while the
        pane has a plot.

        The floor doesn't depend on the surfaces' heights, so evaluating them anew
        moves it no further, and the box settles after one round. Spans are pooled with
        `plot/view.py`, as on the desktop.
        """
        self.page.enable("view.all", bool(self.plots))
        heights, shapes, implicit = self._measured()
        found = view.boxed(
            self.xdomain, self.ydomain, heights, shapes, self._fixed, implicit
        )
        floor = self._floor()
        if found is None:
            for plot in self.plots:
                if plot.visible and not plot.shape and plot.ground != floor:
                    self._start(plot)
            self._show()
            return
        box = found.spans
        self.box, self.zrange = box, box[2]
        self._show()
        for plot in self.plots:
            if not plot.visible:
                continue
            if plot.implicit:
                # Sampled over the box, which a sampling on its way may already be.
                if plot.asked != box:
                    self._start(plot)
            elif not plot.shape and plot.ground != floor:
                self._start(plot)
            elif plot.standing not in (None, box) and plot.asked != box:
                self._start(plot)

    def _answered(self, plot: Standing, generation: int, answer: Any) -> None:
        """Handle a finished evaluation, as reported by the page, and evaluate the
        surface again if a slider moved meanwhile.

        The arrays were already drawn by the page; only an error arrives here, and is
        reported to the app.
        """
        message = _trouble(answer)
        plot.trouble = message
        if message:
            self.session.trouble(self.number, plot.label, message)
        if plot.generation == generation and self.sliders.landed(plot):
            self._start(plot, slid=True)

    # -- bookkeeping -------------------------------------------------------

    def _plot(self, serial: Any) -> Standing | None:
        if serial is None:
            return None
        for plot in self.plots:
            if plot.serial == int(serial):
                return plot
        return None

    def _spec(self, plot: Standing) -> Any:
        """Describe how the page should draw one surface: appearance and name.

        A space curve is only lines, so it is always drawn as a wireframe.
        """
        return _js(
            {
                "label": plot.label,
                "name": plot.named,
                "color": plot.color,
                "paper": plot.paper,
                "wire": bool(plot.wire) or plot.kind is PlotKind.SPACE_CURVE,
                "hidden": bool(plot.hidden),
            }
        )

    def _shown(self) -> list[str]:
        """The box as its fields show it: the low and high end of each axis in turn."""
        spans, exact = self._current(), self._spelled
        return [
            text
            for at, span in enumerate(spans)
            for text in ends(*span, exact[2 * at : 2 * at + 2])
        ]

    def _show(self) -> None:
        """Fill the box fields with the pane's current box."""
        self.page.bounds(*self._shown())

    def note(self, names: Sequence[str]) -> None:
        """Say which variables got sliders, also once the plots are drawn, when the page
        clears what was said before."""
        super().note(names)
        self.page.noted(self._noted)

    def _show_names(self) -> None:
        """Write the names on the axes at the box and before its fields, and those of
        the parameters before theirs."""
        names = [", ".join(each) for each in self.names_on_axes()]
        self.page.named(*names, self._axis_tags(names, ":"))
        self._parameters()

    def _parameters(self) -> None:
        """Tell the page which plot the parameter fields describe, if any.

        That's the parametric surface or space curve whose legend row was last
        right-clicked, or else the last one added, as on the desktop. Its parameters'
        names and bounds are sent, bounds formatted here with `ends`.
        """
        plot = self._ranged_plot()
        if plot is None:
            self.page.parametrized(None, _js([]), _js([]))
            return
        self.page.parametrized(
            plot.serial,
            self._parameter_tags(plot, plot.parameters),
            _js(
                [
                    text
                    for at, pair in enumerate(plot.limits)
                    for text in ends(*pair, plot.spelled[2 * at : 2 * at + 2])
                ]
            ),
        )

    def _ranged_plot(self) -> Standing | None:
        """Return the plot the parameter fields describe, or None."""
        pointed = self._pointed
        if pointed is not None and pointed in self.plots and pointed.parameters:
            return pointed
        for plot in reversed(self.plots):
            if plot.parameters:
                return plot
        return None

    def copied(self, text: Any, trouble: Any) -> None:
        """Report the result of copying the picture to the clipboard."""
        _copied(self.page, text, trouble)

    def exported(self, name: Any, wide: Any, tall: Any, trouble: Any) -> None:
        """Report the result of downloading the picture."""
        _exported(self.page, name, wide, tall, trouble)


class WorkerExecutor:
    """An `Executor` that runs the sampler's jobs on the engine worker, one at a time.

    A job is pulled only when no request is in flight. The worker is single-threaded,
    so a second request would just queue inside it, possibly putting a stale drag
    ahead of a Simplify the user just pressed.

    It doesn't receive sampling answers itself: those go to the page, which calls
    `landed` once drawn, releasing the flight and pulling the next job.
    """

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self._sampler: Any = None
        #: Number and completion callback of the single request in flight.
        self._flight: tuple[int, Callable[[Any], None]] | None = None

    def serving(self, sampler: Any) -> None:
        self._sampler = sampler

    def wake(self) -> None:
        self._pull()

    def deliver(self, done: Callable[[Any], None], answer: Any) -> None:
        """Deliver an answer; with one thread, this is a direct call."""
        done(answer)

    def landed(self, number: Any, trouble: Any = "") -> None:
        """Called by the page once it has drawn (or failed to draw) an answer.

        This is what moves the queue; the arrays are already on screen by then.
        """
        self._arrived(number, str(trouble or ""))

    def _arrived(self, number: Any, answer: Any) -> None:
        """Finish the request in flight and pull the next job.

        The answer is an error string for a sampling, or numbers for typed bounds, and
        is passed on as is.
        """
        flight = self._flight
        if flight is None or flight[0] != int(number):
            return
        self._flight = None
        self.deliver(flight[1], answer)
        self._pull()

    def lost(self, reason: str) -> None:
        """Fail the request in flight after the worker died.

        Esc terminates the worker, losing its closures and the sampling in flight. The
        plot list lives here and survives; the cost is rebuilding closures on the next
        view change.
        """
        flight, self._flight = self._flight, None
        if flight is not None:
            self.deliver(flight[1], reason)

    def _pull(self) -> None:
        """Send the next job if none is in flight."""
        if self._flight is not None or self._sampler is None:
            return
        job = self._sampler.take()
        if job is None:
            return
        work, done = job
        request = work()
        if isinstance(request, Exception):
            self.deliver(done, said(request))
            self._pull()
            return
        number = self._engine.numbered()
        self._flight = (number, done)
        asyncio.ensure_future(self._sent(number, request))

    async def _sent(self, number: int, request: Any) -> None:
        """Post one request, reporting failure to post as a `Trouble`.

        The engine handles waiting for a booting worker and replacing a dead one. A
        drawing request's answer goes to the page and comes back via `landed`; a
        `Numbers` answer comes back here directly.
        """
        method = _named(request)
        try:
            if method in asking.DRAWING:
                await self._engine.ask(number, method, (request,))
                return
            answer = await self._engine.value(method, (request,))
        except Exception as error:
            self.landed(number, said(error))
            return
        self._arrived(number, answer)


def _named(request: Any) -> str:
    """Return the worker method name for a request."""
    if isinstance(request, asking.Sample):
        return asking.SAMPLE
    if isinstance(request, asking.Trace):
        return asking.TRACE
    if isinstance(request, asking.Grid):
        return asking.GRID
    if isinstance(request, asking.Numbers):
        return asking.NUMBERS
    if isinstance(request, asking.Reach):
        return asking.REACH
    return asking.FEATURES


def _bare(plot: Shown) -> Plot:
    """Strip a `Shown` down to a plain `Plot` for the worker, without pane bookkeeping
    or the request it was made from."""
    fields = {name: getattr(plot, name) for name in Plot.__dataclass_fields__}
    return Plot(**{**fields, "source": None})


def _solid(plot: Standing) -> Surface:
    """Strip a `Standing` down to a plain `Surface` for the worker.

    Unlike a curve, the color matters to the worker, since it computes the shaded
    per-vertex colors.
    """
    fields = {name: getattr(plot, name) for name in Surface.__dataclass_fields__}
    return Surface(**{**fields, "source": None})


def _look() -> Any:
    """Return the visual settings for both drawing modules, sent once at startup.

    All values come from `plot/appearance.py`, shared with the desktop. The only
    conversions are to the page's formats: `rgba(...)` strings for the canvas and
    integer colors with a separate alpha for three.js.
    """
    return _js(
        {
            "ground": appearance.BACKGROUND,
            "axis": appearance.AXIS_COLOR,
            "grid": _rgba(appearance.AXIS_COLOR, appearance.GRID_ALPHA),
            "paper": appearance.PAPER_AXIS,
            "stroke": appearance.CURVE_WIDTH,
            "slop": appearance.CLICK_SLOP_PX,
            "hit": appearance.HIT_PX,
            "region": appearance.REGION_ALPHA,
            "faded": appearance.LEGEND_FADED,
            "legend": {
                "rows": appearance.LEGEND_ROWS,
                "more": appearance.LEGEND_MORE,
            },
            "marker": {
                "size": appearance.MARKER_PX,
                "width": appearance.MARKER_WIDTH,
                "hairline": appearance.HAIRLINE_ALPHA,
                "chip": appearance.CHIP_OFFSET_PX,
            },
            # Trace marker steps: in pixels when the parameter is the x axis, otherwise
            # as a fraction of the parameter range.
            "nudge": {"slow": appearance.NUDGE_PX, "fast": appearance.NUDGE_FAST_PX},
            "step": {
                "slow": appearance.STEP_SHARE,
                "fast": appearance.STEP_FAST_SHARE,
            },
            "polar": {
                "rings": appearance.POLAR_RINGS,
                "spokes": appearance.POLAR_SPOKES,
                "closest": appearance.POLAR_CLOSEST_PX,
            },
            "box": _ink(appearance.BOX_COLOR),
            "ray": _ink(appearance.RAY_COLOR),
            "tick": _ink(appearance.TICK_COLOR),
            # The 3D export's colors, on white as on the desktop.
            "sheet": {
                "ground": appearance.PAPER_GROUND,
                "box": _ink(appearance.PAPER_BOX),
                "ray": _ink(appearance.PAPER_RAY),
                "tick": _ink(appearance.PAPER_TICK),
                "text": appearance.PAPER_TEXT,
            },
            "wire": {
                "offset": list(appearance.WIRE_OFFSET),
                "width": appearance.CURVE_WIDTH,
            },
            # Offsets of tick marks, labels and axis names from the box, and how nearly
            # an axis may point at the camera before its labels are dropped.
            "out": {
                "tick": appearance.TICK_OUT,
                "label": appearance.LABEL_OUT,
                "name": appearance.NAME_OUT,
            },
            "edge": appearance.EDGE_ON,
            # How much farther left another upright edge must stand before the z
            # axis moves to it (see `surface.upright`).
            "slack": appearance.UPRIGHT_SLACK,
        }
    )


def _rgba(color: str, alpha: float) -> str:
    """Convert `#rrggbb` and an alpha to a canvas `rgba(...)` string."""
    red, green, blue = (int(color[at : at + 2], 16) for at in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _ink(rgba: tuple[int, int, int, int]) -> dict[str, Any]:
    """Convert an RGBA tuple (0-255) to an integer color and a 0-1 alpha for three.js."""
    red, green, blue, alpha = rgba
    return {"color": (red << 16) | (green << 8) | blue, "alpha": alpha / 255}


def _controls(table: tuple[controls.Control, ...], served: dict[str, Any]) -> Any:
    """Describe the pane's controls for the page, sent once when the pane is made.

    Keys, toolbar labels and hints don't change; only the menu varies with state.
    Controls without a handler in `served` are omitted, except the menu control, whose
    button the page answers itself, by asking for the menu.
    """
    return _js(
        [
            {
                "name": one.name,
                "keys": list(controls.keys(one, page=True)),
                "bar": one.bar,
                "hint": one.hint,
                # The drawing a button shows instead of words, and the name a screen
                # reader gives such a button.
                "icon": one.icon,
                "label": one.label,
                "toggle": one.kind is controls.Kind.TOGGLE,
                # Whether the button drops the pane's menu rather than running a
                # command.
                "opens": one.kind is controls.Kind.MENU,
                # A browser event that triggers this control instead of a key, if any.
                # Key handling leaves such keystrokes alone, since cancelling them
                # would cancel the browser's own action.
                "event": one.event,
            }
            for one in table
            if one.name in served or one.kind is controls.Kind.MENU
        ]
    )


def _form(form: forms.Form, number: int) -> Any:
    """Describe a dialog for the page to draw as an overlay.

    Everything comes from `plot/forms.py`: fields, labels, headings and buttons. The
    page lays it out its own way but adds no fields or text, so it matches the
    desktop dialog.
    """
    return _js(
        {
            "name": form.name,
            "heading": form.heading.format(number=number),
            "title": form.title.format(number=number),
            "subtitle": form.subtitle,
            "fields": [
                {"name": one.name, "label": one.label, "width": one.width}
                for one in form.fields
            ],
            "groups": [
                {
                    "title": group.title,
                    "heads": list(group.heads),
                    "rows": [
                        {"label": row.label, "fields": list(row.fields)}
                        for row in group.rows
                    ],
                }
                for group in form.groups
            ],
            "buttons": [
                {"label": one.label, "role": str(one.role), "primary": one.primary}
                for one in form.buttons
            ],
        }
    )


def _strip(strip: forms.Strip) -> Any:
    """Describe a tool row strip: its fields, and its pieces in order (each a word,
    a field or a divider)."""
    return _js(
        {
            "name": strip.name,
            "fields": [
                {"name": one.name, "label": one.label, "width": one.width}
                for one in strip.fields
            ],
            "pieces": [
                {
                    "word": one.word,
                    "entry": one.entry,
                    "divider": one.divider,
                    "name": one.name,
                }
                for one in strip.pieces
            ],
        }
    )


def _tag(names: str, choosing: bool, end: str) -> dict[str, Any]:
    """Names of an axis or a parameter as the page shows them (see `tagged`), and
    whether they drop a menu."""
    return {"text": tagged(names, choosing, end), "opens": choosing}


def _choosing(choices: Sequence[Choice]) -> Any:
    """The menu of an axis or a parameter, for the page to draw as it does any other."""
    return _entries(
        tuple(
            controls.Entry(name=one.name, label=one.label, checked=one.checked)
            for one in choices
        )
    )


def _entries(entries: tuple[controls.Entry, ...]) -> Any:
    """Describe a menu for the page, fully resolved.

    Labels, platform keys, checkmarks, enabled state and separators are all included,
    for the lines of a submenu as for the menu's own, so the page needs nothing else to
    draw it.
    """
    return _js([_entry(entry) for entry in entries])


def _entry(entry: controls.Entry) -> dict[str, Any]:
    """Describe one line of a menu, and the lines of its submenu, for `_entries`."""
    return {
        "name": entry.name,
        "label": entry.label,
        "keys": list(entry.keys),
        "checked": entry.checked,
        "enabled": entry.enabled,
        "separated": entry.separated,
        "value": entry.value,
        "items": [_entry(item) for item in entry.items],
    }


def _field(state: Any, name: str) -> Any:
    """Read a field from the page's menu state snapshot, or None if it's missing.

    A missing field is one this pane doesn't support.
    """
    return _given(getattr(state, name, None))


#: Sentinel returned by `_nothing` outside a browser, equal to no value from the page.
_NEVER = object()


def _given(value: Any) -> Any:
    """Normalize a value from the page, mapping both JS `null` and `undefined` to None.

    Pyodide converts `undefined` to `None` but `null` to a falsy `JsNull`. A menu
    opened over no curve sends `null`, so it must be normalized before comparing with
    `None`.
    """
    return None if value is None or value is _nothing() else value


def _nothing() -> Any:
    """Return Pyodide's `jsnull`, or a sentinel outside a browser.

    Imported lazily, because the tests import this module on the desktop without
    `pyodide`.
    """
    try:
        from pyodide.ffi import jsnull
    except ImportError:
        return _NEVER
    return jsnull


def _grid(count: Any) -> int:
    """Clamp one grid axis count to what a pane will sample and draw."""
    return int(min(max(int(count), view.MIN_GRID), view.MAX_GRID))


def _numbers(values: Any) -> list[float]:
    """The numbers of a list the page sent, or none for nothing at all."""
    if values is None or isinstance(values, (str, bytes)):
        return []
    try:
        return [float(value) for value in values]
    except TypeError:  # JS null or undefined
        return []


def _box(values: Any) -> view.Spans | None:
    """Return a box from the six numbers the page sent, or None if it sent none.

    A surface with no real values sends no box, and the box is then set by the other
    surfaces.
    """
    numbers = _numbers(values)
    if len(numbers) != 6:
        return None
    return (numbers[0], numbers[1]), (numbers[2], numbers[3]), (numbers[4], numbers[5])


def _reach(answer: Any) -> view.Reach:
    """An implicit surface's reach from a `Reach` answer: a span or None for each axis.
    A worker's error, a string, has none."""
    if not isinstance(answer, (tuple, list)) or len(answer) != 3:
        return view.UNREACHED
    x, y, z = (
        None if span is None else view.Span(*(float(span[at]) for at in (0, 1, 0, 1)))
        for span in answer
    )
    return x, y, z


def _spans(values: Any) -> tuple[view.Span, ...] | None:
    """Build a plot's `Span`s from the numbers the page sent, four per span: one for
    a surface's z, three for the x, y and z of a parametric surface's points."""
    numbers = _numbers(values)
    if len(numbers) not in (4, 12):
        return None
    return tuple(view.Span(*numbers[at : at + 4]) for at in range(0, len(numbers), 4))


def _pairs(answer: Any) -> tuple[Spelled, ...]:
    """The numbers of a `Numbers` answer asked for with their exact values, as pairs."""
    if not isinstance(answer, (tuple, list)):
        return ()
    return tuple((float(pair[0]), str(pair[1])) for pair in answer)


def _spelled(values: Sequence[float], texts: Any) -> tuple[Spelled, ...]:
    """Range ends with the texts of their exact values the page passed back, "" for
    an end with none."""
    words: list[str] = []
    if texts is not None and not isinstance(texts, (str, bytes)):
        try:
            words = [str(text) for text in texts]
        except TypeError:  # JS null or undefined
            words = []
    words += [""] * (len(values) - len(words))
    return tuple(zip(values, words[: len(values)], strict=True))


def _ranges(values: Any) -> tuple[tuple[float, float], ...]:
    """The parameter ranges a sampling reports, from their bounds in pairs."""
    numbers = _numbers(values)
    if len(numbers) % 2:
        return ()
    return tuple(zip(numbers[::2], numbers[1::2], strict=True))


def _applying(role: Any) -> bool:
    """Return whether a form's button role means apply.

    A form with no buttons of its own gets the standard pair, whose accept button
    sends no role; that counts as `Apply`.
    """
    return str(role or forms.Role.APPLY) == forms.Role.APPLY


def _copied(page: Any, text: Any, trouble: Any) -> None:
    """Report the result of a clipboard copy, for both kinds of pane.

    Always reports, since the browser may refuse the clipboard (Chromium does if the
    user hasn't clicked in the tab), and a silent failure would look like an unbound
    key.
    """
    if trouble:
        page.said(CLIPBOARD_REFUSED.format(trouble=str(trouble)))
        return
    point = str(text or "")
    page.said(COPIED_POINT.format(text=point) if point else COPIED_IMAGE)


def _exported(page: Any, name: Any, wide: Any, tall: Any, trouble: Any) -> None:
    """Report the result of a download, for both kinds of pane."""
    if trouble:
        page.said(DOWNLOAD_REFUSED.format(trouble=str(trouble)))
        return
    page.said(DOWNLOADED.format(name=str(name), wide=int(wide), tall=int(tall)))


def _trouble(answer: Any) -> str:
    """Extract an error message from a page or queue answer."""
    if isinstance(answer, Exception):
        return said(answer)
    return str(answer or "")


def _js(value: Any) -> Any:
    """Convert a plain Python structure to JS objects and arrays."""
    import js
    from pyodide.ffi import to_js

    return to_js(value, dict_converter=js.Object.fromEntries)
