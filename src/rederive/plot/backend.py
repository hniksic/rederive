"""The interface between the plot session and a windowing toolkit.

The session tracks windows, which one receives the next plot, what `Describe` reports
and how preferences apply. What a window actually is (Qt widgets, panes in a browser
page) is up to the backend.

There are two protocols. A backend opens windows and can be stopped; a window adds and
removes plots, describes itself and comes to the front when a plot lands in it.
Everything else (framing, gestures, sampling, menus) the window handles itself, reporting
back through the session passed to `open`: that it was touched or closed, that a curve
failed to evaluate, that a sticky control changed.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol

from rederive.plot.model import Plot
from rederive.plot.protocol import Camera, Frame, Prefer, WindowInfo, WindowKind
from rederive.plot.sliders import Sliders

__all__ = ["Backend", "WindowHandle"]


class WindowHandle(Protocol):
    """One open plot window, as the session sees it."""

    #: The window's number for the life of the session, and the kind of picture it
    #: holds. The session routes plots by both.
    number: int
    kind: WindowKind
    #: Whether the coordinates of a 2D window are polar, which the variables a plot is
    #: drawn over depend on.
    polar: bool
    #: The window's plots in the order added. The session uses it to find leftover
    #: members of a family that was replaced by a shorter one.
    plots: list[Any]
    #: The window's sliders, and with them the roles of its names.
    sliders: Sliders

    def add(self, plot: Plot, again: bool = False) -> Any:
        """Put a plot in the window, replacing one with the same identity.

        `again` means that it is the same plot, read again as names changed their roles,
        so it keeps its place in the list and what the user chose for it.
        """

    def remove(self, plot: Any) -> None:
        """Take one plot out of the window."""

    def find(self, worksheet: int, label: str) -> Any | None:
        """The plot a worksheet and a label name, if this window has it."""

    def note(self, names: Sequence[str]) -> None:
        """Say that variables got sliders, or with none, take back what was said."""

    def together(self) -> AbstractContextManager[None]:
        """While it lasts, plots are added and removed as one change, and the names on
        the axes are shown when it ends."""

    def present(
        self,
        demonstrating: bool = False,
        camera: Camera | None = None,
        frame: Frame | None = None,
    ) -> None:
        """Show this window and bring it to the front because a plot landed in it.

        `demonstrating` means the plot is a demonstration step and the program is
        waiting for a key. The window then stays on top until `release`, so the
        terminal waiting for the key doesn't cover it.

        `camera` is where a 3D window is now looked at from (see `Add`); a 2D window
        ignores it. A demonstration step's camera lasts until the next step: one that
        has none turns the window back to where it was looked at from before.

        `frame` is what a 2D window now shows (see `Add`); a 3D window ignores it.
        """

    def release(self) -> None:
        """Undo the stay-on-top of a demonstrating `present`.

        The window keeps its position, plots and title. Environments without window
        stacking can do nothing here.
        """

    def retitle(self, current: bool | None = None) -> None:
        """Title the window by what it holds, saying whether it is the active one."""

    def describe(self) -> WindowInfo:
        """This window as `Describe` reports it."""

    def close(self) -> None:
        """Close this window, which reports itself closed as any other close does."""


class Backend(Protocol):
    """What the session opens windows on."""

    def open(
        self, session: Any, kind: WindowKind, number: int, preferences: Prefer
    ) -> WindowHandle:
        """Open a new window of `kind` with the given number and sticky preferences.

        Preferences are applied only at creation, so a changed preference affects the
        next window but not the open ones.
        """

    def close(self, number: int) -> None:
        """Forget a window that has reported itself closed."""

    def stop(self) -> None:
        """Close every window and shut down the backend as the session ends."""
