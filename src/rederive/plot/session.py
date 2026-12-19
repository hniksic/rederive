"""Backend-independent plot session: window bookkeeping, routing, and the sample queue.

The session numbers windows, tracks the active window, routes `Add` requests, answers
`Describe`, and applies sticky preferences to new windows and plots. It knows windows
only through the `Backend` protocol.

Windows report their activation events (click, raise, alt-tab), and the last-activated
window is the *active* one, which receives the next plot, whatever its kind: the window
decides whether the expression is read in the plane or in space. A plot arriving in a
window also counts as activation, since the window is brought to the front. When the
active window closes, the most recently activated remaining window takes over. The
active window is marked in its title. The app doesn't track any of this; it asks.

Preferences travel both ways. The app sends the defaults for the next surface's grid
and data plot style; they are applied when a window is built or a plot is added, so open
windows are unaffected. When a sticky control changes in a window, the new value is
stored and reported to the app, which outlives the session and saves state files.

The `Sampler` is a keyed job queue: a new job replaces a pending one with the same key,
so a drag costs one sampling, not sixty. Jobs are run by an `Executor`: a sampling
thread on the desktop, the engine worker in the browser.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol

from rederive.model import plotting
from rederive.plot import forms, protocol
from rederive.plot.backend import Backend, WindowHandle
from rederive.plot.model import POINT_SIZE, Plot, Surface
from rederive.plot.protocol import PlotKind, WindowKind

__all__ = [
    "Executor",
    "PlotSession",
    "Sampler",
    "cancelled",
    "curves",
    "preferred",
    "said",
]


def said(error: Exception) -> str:
    """A one-line description of an exception, for the message line."""
    text = str(error).strip().splitlines()
    return text[0] if text else type(error).__name__


class Executor(Protocol):
    """Runs the sampler's jobs one at a time and delivers their results.

    On the desktop it is a thread that pulls jobs and passes results back to the Qt
    loop; in the browser it sends jobs to the engine worker.
    """

    def serving(self, sampler: Sampler) -> None:
        """Start running jobs from `sampler`."""

    def wake(self) -> None:
        """Notify that a job is waiting. Called on every `submit`."""

    def deliver(self, done: Callable[[Any], None], answer: Any) -> None:
        """Pass a result to the drawing side, on whatever thread it runs."""


class _Job:
    """Whether one sampling job is still wanted (see `cancelled`)."""

    __slots__ = ("cancelled",)

    def __init__(self) -> None:
        self.cancelled = False


#: The job running on each thread, for `cancelled`.
_running = threading.local()


def cancelled() -> bool:
    """Whether the job running on this thread is no longer wanted: a newer job with its
    key was submitted, or its window closed.

    Most jobs can't stop midway and run to completion, their results discarded. An
    expression evaluated point by point asks between points, and stops.
    """
    job = getattr(_running, "job", None)
    return job is not None and job.cancelled


class Sampler:
    """Keyed queue for all numeric jobs, where the latest job for each key wins.

    A new job replaces a pending one with the same key, so the queue is never longer
    than the number of curves. A job already running is told it is no longer wanted
    (see `cancelled`), and runs to completion unless it asks; the window discards its
    result if the view has changed.

    A job that raises returns the exception as its result, so the window can report it.
    """

    def __init__(self, executor: Executor) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[Any, tuple[Callable[[], Any], Callable[[Any], None]]] = {}
        self._order: list[Any] = []
        #: The jobs running, by key.
        self._busy: dict[Any, _Job] = {}
        self._executor = executor
        executor.serving(self)

    def submit(
        self,
        key: Any,
        work: Callable[..., Any],
        done: Callable[[Any], None],
        report: Callable[..., None] | None = None,
    ) -> None:
        """Queue a job, replacing any pending job with the same key.

        `work` is called with a `report` callback for partial results (such as the
        uniform pass of a sampling, drawn while refinement runs). Both reports and the
        final result are delivered to the drawing side.
        """

        def reporting(*arguments: Any) -> None:
            if report is not None:
                self._executor.deliver(lambda values: report(*values), arguments)

        job = _Job()
        with self._lock:
            running = self._busy.get(key)
            if running is not None:
                running.cancelled = True
            if key not in self._jobs:
                self._order.append(key)
            self._jobs[key] = (lambda: self._run(key, job, work, reporting), done)
        self._executor.wake()

    def drop(self, matches: Callable[[Any], bool]) -> None:
        """Drop pending jobs whose keys match, e.g. those of a closed window, and tell
        running ones they are no longer wanted."""
        with self._lock:
            for key in [key for key in self._order if matches(key)]:
                self._order.remove(key)
                self._jobs.pop(key, None)
            for key, job in self._busy.items():
                if matches(key):
                    job.cancelled = True

    def _run(
        self,
        key: Any,
        job: _Job,
        work: Callable[..., Any],
        reporting: Callable[..., None],
    ) -> Any:
        """Run a job taken from the queue, as the running job of its key and thread."""
        with self._lock:
            self._busy[key] = job
        before = getattr(_running, "job", None)
        _running.job = job
        try:
            return _answered(work, reporting)
        finally:
            _running.job = before
            with self._lock:
                if self._busy.get(key) is job:
                    del self._busy[key]

    def take(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """The next job and its completion callback, or None if the queue is empty.

        Called by the executor. A taken job is considered running, so submitting the
        same key afterwards queues a new job.
        """
        with self._lock:
            if not self._order:
                return None
            return self._jobs.pop(self._order.pop(0))


def _answered(work: Callable[..., Any], reporting: Callable[..., None]) -> Any:
    try:
        return work(reporting)
    except Exception as error:  # the curve's problem, not the session's
        return error


class PlotSession:
    """The window registry, plot routing, and request handlers.

    On the desktop it lives in the plot host process; in the browser, in the app
    itself. It is the same in both cases.
    """

    def __init__(
        self,
        backend: Backend,
        executor: Executor,
        events: Callable[[Any], None] | None = None,
    ) -> None:
        self.backend = backend
        self.sampler = Sampler(executor)
        #: Callback for asynchronous events: a closed window, a curve that failed to
        #: evaluate, a changed preference.
        self.events = events
        #: Preferences for the next window and plot. They start as the defaults; the
        #: app sends its own before its first request.
        self.preferences = protocol.Prefer()
        self.windows: dict[int, WindowHandle] = {}
        #: The windows in order of activation, most recent first. The first is the
        #: active window.
        self._used: list[int] = []
        self._made = 0
        #: The plots of the demonstration step that last cleared each window, by the
        #: window's number, as (worksheet, label): a step drawn over the picture keeps
        #: them and no others.
        self._ground: dict[int, set[tuple[int, str]]] = {}

    # -- requests ----------------------------------------------------------

    def handle(self, request: Any, reply: Callable[[Any], None]) -> None:
        """Handle a request, replying before anything is drawn.

        Shutdown also replies first, since afterwards the channel is closed.
        """
        try:
            if isinstance(request, protocol.Add):
                reply(self.add(request))
            elif isinstance(request, protocol.Open):
                reply(self.open(request.kind))
            elif isinstance(request, protocol.Describe):
                reply(self.describe())
            elif isinstance(request, protocol.Prefer):
                self.prefer(request)
                reply(protocol.Done())
            elif isinstance(request, protocol.Release):
                self.release(request.finished)
                reply(protocol.Done())
            elif isinstance(request, protocol.Shutdown):
                reply(protocol.Done())
                self.shutdown()
            else:
                reply(protocol.Refused(f"unknown request {request!r}"))
        except Exception as error:  # a bug here must not cost the windows
            reply(protocol.Refused(said(error)))

    def add(self, request: protocol.Add) -> Any:
        """Draw an expression and return the window that received it.

        The window decides how the expression is read. One it has no reading for is
        refused, saying what would draw it.
        """
        window = self._target(request)
        if isinstance(window, protocol.Refused):
            return window
        read = request if window is None else self._read(request, window)
        if read is None:
            assert window is not None
            return protocol.Refused(self._unread(request, window))
        if read.kind not in protocol.DRAWN:
            return protocol.Refused(protocol.UNDRAWN.format(kind=read.kind.value))
        if window is None:
            window = self._open(protocol.dimension(read.kind))
        if request.demonstrating:
            # Each step has the window to itself, or with the picture it is drawn over.
            ground = self._ground.get(window.number, set()) if request.over else set()
            for plot in list(window.plots):
                if (plot.worksheet, plot.label) not in ground:
                    window.remove(plot)
        replaced = self._draw(read, window)
        if request.demonstrating and not request.over:
            self._ground[window.number] = {
                (plot.worksheet, plot.label) for plot in window.plots
            }
        window.present(request.demonstrating, request.camera, request.frame)
        self.touched(window.number)
        return protocol.Placed(window.number, replaced)

    def redraw(self, number: int, plot: Plot, typed: str) -> str:
        """Draw the expression of `plot`, in window `number`, over the variables typed
        for it, its others becoming sliders. Returns why not, or "" if it is drawn.

        `typed` is their names, as `forms.named_variables` reads them. A member of a
        vector is drawn with all of it, since it was plotted as one expression.
        """
        request, window = plot.source, self.windows.get(number)
        if request is None or request.subject is None or window is None:
            return ""
        names = request.subject.variables
        over = forms.named_variables(typed, plot.state)
        if over is None:
            return forms.VARIABLE_NAMES
        strange = [name for name in over if name not in names]
        if strange:
            return forms.STRANGE.format(
                label=request.label or request.text, name=strange[0]
            )
        read = self._read(request, window, over)
        if read is None:
            return forms.UNDRAWABLE.format(
                label=request.label or request.text,
                names=forms.named(over) or "no variable",
                kind=window.kind,
            )
        self._draw(read, window)
        return ""

    def _read(
        self,
        request: protocol.Add,
        window: WindowHandle,
        over: Sequence[str] | None = None,
    ) -> protocol.Add | None:
        """`request` as `window` draws it, or None if it doesn't.

        It is drawn over the variables `over`, or else over those of the picture that
        the window has of it, or else over those the window chooses. A demonstration
        step chose its window and has it to itself, so it is drawn as where no window
        is open, until other variables are typed for it.
        """
        stands = protocol.dimension(request.kind) is window.kind
        chosen = request.demonstrating and stands and over is None
        if request.subject is None or chosen:
            return request if stands else None
        readings, polar = plotting.readings(request), window.polar
        found = None
        if over is not None:
            found = readings.reading(window.kind, polar, over)
        else:
            for plot in self._pictures(request, window):
                known = plot.source
                if known is None or known.text != request.text:
                    continue
                # One that had no variables, all of them assigned, chose none.
                if known.drawn_over or known.options.sliders:
                    found = readings.reading(window.kind, polar, known.drawn_over)
                    break
            found = found or readings.reading(window.kind, polar)
        return None if found is None else plotting.drawn(request, found)

    def _pictures(self, request: protocol.Add, window: WindowHandle) -> list[Any]:
        """The plots `window` has of the expression `request` names: one, or those of
        its elements."""
        label = request.label
        return [
            plot
            for plot in window.plots
            if plot.worksheet == request.worksheet
            and (plot.label == label or plot.label.startswith(f"{label}."))
        ]

    def _draw(self, request: protocol.Add, window: WindowHandle) -> bool:
        """Put the plots of `request`, as it is read, in `window`, in the place of those
        of its expression there. Returns whether there were any.

        Those that have no counterpart go last, such as the elements of a family that
        has grown shorter, so that a slider they share with the new ones stays.
        """
        drawing = curves(preferred(request, self.preferences))
        kept = {plot.label for plot in drawing}
        before = self._pictures(request, window)
        for plot in drawing:
            window.add(plot)
        for plot in before:
            if plot.label not in kept:
                window.remove(plot)
        return bool(before)

    def open(self, kind: WindowKind) -> protocol.Placed:
        """Open a new empty window of `kind`, make it active, and bring it to the
        front."""
        window = self._open(kind)
        window.present()
        return protocol.Placed(window.number)

    def describe(self) -> protocol.Windows:
        """The open windows and their contents."""
        return protocol.Windows(
            tuple(self.windows[number].describe() for number in sorted(self.windows))
        )

    def prefer(self, preferences: protocol.Prefer) -> None:
        """Store the preferences for the next window and plot."""
        self.preferences = preferences

    def release(self, finished: bool = False) -> None:
        """End a demonstration, making its windows ordinary again.

        If it `finished`, its windows close instead. Every window is notified and
        decides for itself, since only it knows whether it showed a demonstration step;
        windows the user opened must not be closed.

        Iterates over a copy, since closing windows remove themselves from the registry.
        """
        for window in list(self.windows.values()):
            window.release(finished)

    def shutdown(self) -> None:
        """Close the windows and stop the backend, as the app has gone."""
        self.backend.stop()

    # -- called by windows ---------------------------------------------------

    def sample(
        self,
        key: Any,
        work: Callable[..., Any],
        done: Callable[[Any], None],
        report: Callable[..., None] | None = None,
    ) -> None:
        """Queue a sampling job for the window whose number starts `key`.

        An answer for a window that has closed since, which a job can't always be
        stopped from giving, is dropped here, as there is no window left to take it.
        """

        def answered(answer: Any) -> None:
            if key[0] in self.windows:
                done(answer)

        def reported(*values: Any) -> None:
            if report is not None and key[0] in self.windows:
                report(*values)

        self.sampler.submit(key, work, answered, reported)

    def event(self, message: Any) -> None:
        """Send an asynchronous event to the listener, if any."""
        if self.events is not None:
            self.events(message)

    def trouble(self, window: int, label: str, message: str) -> None:
        self.event(protocol.Trouble(window, label, message))

    def author(self, worksheet: int, text: str) -> None:
        """Send a traced point to be added to a worksheet."""
        self.event(protocol.Traced(worksheet, text))

    def stepped(self) -> None:
        """Forward a key or click that came to a window showing a demonstration step.

        The window doesn't use it, and the demonstration is run by the app, so it is
        simply passed on.
        """
        self.event(protocol.Stepped())

    def adjusted(self, **values: Any) -> None:
        """Record a changed sticky control, given by its `Prefer` field name.

        The value is stored so the next plot follows it, and the full preferences are
        reported to the app, which saves them in the state file.
        """
        self.preferences = replace(self.preferences, **values)
        self.event(protocol.Preferred(self.preferences))

    def touched(self, number: int) -> None:
        """Make an activated window the active one.

        Called on the windows' activation events (click, raise, alt-tab), by `add`,
        since a plot arriving raises its window even if the window manager doesn't give
        it focus, and on opening a window.
        """
        if number not in self.windows:
            return
        if number in self._used:
            self._used.remove(number)
        self._used.insert(0, number)
        self._mark()

    def closed(self, number: int) -> None:
        """Forget a window the user closed.

        If it was the active window, the most recently activated remaining window
        becomes active, so plotting after closing a window doesn't always open a new
        one.
        """
        if self.windows.pop(number, None) is None:
            return
        self._ground.pop(number, None)
        self.backend.close(number)
        self.sampler.drop(lambda key: key[0] == number)
        if number in self._used:
            self._used.remove(number)
        self._mark()
        self.event(protocol.Closed(number))

    # -- the registry ------------------------------------------------------

    def _target(self, request: protocol.Add) -> Any:
        """The target window of an `Add`, or None where a window is to be opened for it.

        A request naming no window goes to the active window. A new window asked for by
        kind is opened at once, even if the expression isn't drawn in it, and becomes
        the active one.
        """
        where = request.window
        if isinstance(where, int):
            window = self.windows.get(where)
            if window is None:
                return protocol.Refused(f"there is no plot window {where}")
            return window
        if where is not None:
            return self._open(where)
        return self.windows[self._used[0]] if self._used else None

    def _open(self, kind: WindowKind) -> WindowHandle:
        """Open a new window of `kind` with the next number, and make it active.

        Numbers are shared by both kinds and never reused, so a number identifies one
        window for the session. Users never see it; windows are titled by contents.

        Sticky preferences are applied here and only here, so changes affect the next
        window but not open ones.
        """
        self._made += 1
        window = self.backend.open(self, kind, self._made, self.preferences)
        self.windows[self._made] = window
        self.touched(window.number)
        return window

    def _unread(self, request: protocol.Add, window: WindowHandle) -> str:
        """Why `request` isn't drawn in `window`, which has no reading of it.

        Refused by the active window, it names the kind of window it needs, and the
        remedy: clicking such a window only where one is open.
        """
        name = request.label or request.text
        if isinstance(request.window, int):
            return MISMATCHED.format(number=window.number, kind=window.kind)
        if request.window is not None:
            return UNREAD.format(name=name, kind=window.kind)
        needed = protocol.dimension(request.kind)
        if any(other.kind is needed for other in self.windows.values()):
            return ELSEWHERE.format(name=name, kind=needed)
        return UNOPENED.format(name=name, kind=needed)

    def _mark(self) -> None:
        """Mark the active window in its title, and only it."""
        active = self._used[0] if self._used else None
        for window in self.windows.values():
            window.retitle(window.number == active)


#: Refusals for an expression the active window doesn't draw, naming the kind of
#: window it needs: where none of that kind is open, and where one is.
UNOPENED = "{name} needs a {kind} window: Plot {kind} opens one"
ELSEWHERE = "{name} needs a {kind} window: click one, or Plot {kind} for a new one"

#: Refusal for an expression a numbered window doesn't draw.
MISMATCHED = "window {number} is a {kind} window"

#: Refusal for an expression not drawn in the new window it was sent to.
UNREAD = "{name} can't be drawn in a {kind} window"



def preferred(request: protocol.Add, preferences: protocol.Prefer) -> protocol.Add:
    """`request` with unset data-plot options filled in from the preferences.

    Data point style belongs to the plot, not the window, so it is applied when the
    plot is added; existing plots keep their style. (The grid preference, by contrast,
    is applied when a window is created.)

    A pure function, so it can be tested without a toolkit.
    """
    options = request.options
    if options.connected is not None and options.point_size is not None:
        return request
    return replace(
        request,
        options=replace(
            options,
            connected=(
                preferences.connected if options.connected is None else options.connected
            ),
            point_size=(
                preferences.point_size
                if options.point_size is None
                else options.point_size
            ),
        ),
    )


def curves(request: protocol.Add) -> list[Plot]:
    """The plots an `Add` produces: one, or one per element of a family.

    A family such as the vector `#3` becomes several curves or surfaces labeled `#3.1`,
    `#3.2`, and so on, each taking the next palette color. Re-plotting `#3` replaces the
    elements one by one, keeping their colors.

    Elements are named with the texts rendered by the app, falling back to the label if
    there are none. Each is drawn as its member in the options says, so a family can
    mix curves, implicit curves and regions.
    """
    if protocol.dimension(request.kind) is WindowKind.THREE_D:
        made: type[Plot] = Surface
        several, single = PlotKind.SURFACES, PlotKind.SURFACE
    else:
        made, several, single = Plot, PlotKind.FAMILY, PlotKind.CURVE

    def one(
        label: str,
        text: str,
        node: Any,
        kind: PlotKind,
        options: protocol.Options = request.options,
    ) -> Plot:
        return made(
            worksheet=request.worksheet,
            label=label,
            text=text,
            kind=kind,
            node=node,
            context=request.context,
            options=options,
            state=request.state,
            # Preferences have already been filled into the request, so the data
            # point style is final here.
            connected=bool(request.options.connected),
            point_size=request.options.point_size or POINT_SIZE,
            pointwise=request.pointwise,
            source=request,
        )

    def element(index: int, node: Any) -> Plot:
        label = f"{request.label}.{index + 1}"
        texts, members = request.options.texts, request.options.members
        text = texts[index] if index < len(texts) else request.label
        if index >= len(members):
            return one(label, text, node, single)
        member = members[index]
        options = replace(
            request.options,
            variables=member.variables,
            vertical=member.vertical or request.options.vertical,
            sliders=member.sliders,
            members=(),
        )
        return one(label, text, node, member.kind, options)

    if request.kind is not several:
        return [one(request.label, request.text, request.node, request.kind)]
    return [
        element(index, node) for index, node in enumerate(request.node.children)
    ]
