"""The page's demonstrations menus.

The catalogue lives in `rederive.model.demos` (names, titles and download sources), in
Python so a desktop menu could share it. This module hands the catalogue to the page to
build its two menus, of the demonstrations that compute and of those that draw, and runs
the files the page downloads.

The page sends back a file name, plus the bytes if it had to download them. A demo
already in storage is requested by name alone (see `kept`), which makes a second viewing
instant. The demo's kind, which determines what a step does with its expression, is
looked up in the catalogue rather than trusted from the page, and unknown names are
rejected.

The file is then stored under its own name, like a picked file, and the app is told to
present it, which runs it in a worksheet of its own as `Transfer Demo` does. A worksheet
is stored as its bytes, a script or gallery as its text, as a picked file is. Afterwards
it's an ordinary file in the page, so `Transfer Demo File Algebra` runs it again.

`Transfer Demo` offers the same demos from the menu band. A tab has no sockets, so
the app is given `brought` as its fetcher, which downloads through the page.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from rederive.model import demos as catalogue
from rederive.model import dfw, worksheet
from rederive.platform.web import WebStorage, received
from rederive.ui.app import RederiveApp

__all__ = ["Demos"]

#: Shown when a demo is chosen before the app is running. The window is brief, since the
#: button appears before the program does, but a silently ignored click would look like
#: a bug.
TOO_SOON = "Rederive is still starting; try the demonstration again in a moment"

#: Shown when the page sends a name not in the catalogue. Users can't trigger this; it
#: guards against running an unlisted file.
UNKNOWN = "{name} is not one of the original's demonstrations"

#: Fallback for a failed download with no error message. Browsers normally give one.
NOT_FETCHED = "the browser refused the download"


class Demos:
    """The page's demonstration menu, bound to one app and one store."""

    def __init__(self, page: Any, app: RederiveApp, storage: WebStorage) -> None:
        self._page = page
        self._app = app
        self._storage = storage
        #: Proxies held by JS; without them, callbacks would be collected while JS still
        #: refers to them.
        self._proxies: list[Any] = []

    def attend(self) -> None:
        """Give the page the catalogue, the installer and image URLs, and the handlers.

        The proxies are kept for the lifetime of the page.
        """
        import js
        from pyodide.ffi import create_proxy, to_js

        table = {"chose": self.chose, "keep": self.keep, "kept": self.kept}
        proxies = {name: create_proxy(call) for name, call in table.items()}
        self._proxies = list(proxies.values())
        given = {
            **proxies,
            "demos": _offered(),
            "installer": catalogue.INSTALLER_WHOLE,
            "image": catalogue.IMAGE,
        }
        self._page.attend(to_js(given, dict_converter=js.Object.fromEntries))

    def kept(self, file: str) -> bool:
        """Return whether this demonstration, and every file it loads, is in the page.

        This lets a repeat viewing skip the download. Storage outlives the tab, so a
        demo downloaded last week is still available.
        """
        demo = catalogue.named(file)
        if demo is None:
            return False
        files = [demo.file, *(companion.file for companion in demo.companions)]
        return all(self._storage.exists(Path(name)) for name in files)

    def keep(self, file: str, data: Any) -> None:
        """Store a demonstration, or a file one loads, without running anything.

        Downloading the installer yields every file the page needs from it at once,
        and the DOS diskette all three galleries, so the page keeps the ones it didn't
        ask for rather than fetching them again later. A file a demonstration loads is
        stored beside it, where its `LOAD` finds it.
        """
        known = catalogue.named(file) or catalogue.companion_named(file)
        if known is None:
            return
        self._storage.keep(Path(known.file), _contents(received(data)))

    def chose(self, file: str, data: Any = None) -> None:
        """Run this demonstration, storing any bytes the page downloaded.

        The file is stored before running so that its name works with the Transfer
        commands, including resuming a demo suspended with Esc. No bytes arrive for
        a file that was already stored.
        """
        demo = catalogue.named(file)
        if demo is None:
            self._page.said(UNKNOWN.format(name=file))
            return
        if not self._app.is_running:
            self._page.said(TOO_SOON)
            return
        # Test truthiness rather than `is None`: an omitted argument arrives as `None`,
        # but an explicit `null` arrives as a JavaScript null, which is falsy but not
        # `None`.
        if data:
            self._storage.keep(Path(demo.file), _contents(received(data)))
        # Schedule on the loop: this runs in a DOM callback, and a demonstration started
        # from here would never be drawn.
        self._app.call_next(self._app.present, demo)

    async def brought(self, demo: catalogue.Demo) -> bytes:
        """Download this demonstration through the page and store it by name.

        This is `Transfer Demo`'s fetcher in a tab, which can only download through the
        page. Unlike on the desktop, the file goes into page storage rather than being
        saved, since saving in a tab means a download to the user's disk. The others
        that came with it, including the files it loads, were already stored by the
        page.
        """
        try:
            raw = received(await self._page.brought(demo.file))
        except Exception as trouble:
            raise OSError(_sentence(trouble)) from None
        self._storage.keep(Path(demo.file), _contents(raw))
        return raw


def _offered() -> list[dict[str, Any]]:
    """Return the catalogue as plain dictionaries for the page's menus.

    Each entry carries its group's heading, and whether its steps are drawn: the page
    lists the demonstrations that draw in a menu of their own. Each also includes where
    it and the files it loads are in the installer, and its DOS name and URLs, since
    Python decides where files come from but only the page can fetch them.
    """
    return [
        {
            "file": demo.file,
            "title": demo.title,
            "group": demo.group.heading,
            "plotting": demo.plotting,
            "note": f"{demo.file}, {demo.group.each}",
            "piece": None if demo.piece is None else asdict(demo.piece),
            "dos": demo.dos,
            "urls": list(demo.urls),
            "companions": [asdict(companion) for companion in demo.companions],
        }
        for demo in catalogue.DEMOS
    ]


def _contents(raw: bytes) -> str | bytes:
    """What to store for a downloaded file: a worksheet's bytes, or a math file's text,
    decoded as on the desktop, as a picked file is stored."""
    return raw if dfw.is_worksheet(raw) else worksheet.decoded(raw)


def _sentence(trouble: Exception) -> str:
    """Reduce a browser rejection to one line for the message line.

    The exception text is the error name, message and possibly a stack. Keep only the
    first line and drop a generic `Error: ` prefix.
    """
    said = str(trouble).strip().splitlines()
    return said[0].removeprefix("Error: ") if said else NOT_FETCHED
