"""File handling in a tab, which can't open or write files directly.

* **Save** is handled by `platform.web.WebStorage` in the command itself: the file is
  downloaded and also kept in page storage under its name.
* **A command that reads a file**, such as Transfer Load, opens the browser's file
  dialog through `choose`. The file picked arrives at `picked`, as bytes, goes into
  storage under its name, and the command goes on as if that name had been typed at its
  prompt. Where the dialog can't open, the command asks for the name as on the desktop.
* **File > Open and File > Save** on the page's menu are Transfer Load Derive and
  Transfer Save Derive, run by the app from whatever state it is in (`open`, `save`).
  Open's dialog opens during the click, since a browser allows one only right after a
  click or a key, and the program may have a computation to abort before it gets to
  the command. That command alone is given the dialog, or the file already picked in
  it, rather than opening one of its own (see `_Pick`).
* **Files added or dropped** on the page arrive at `arrived` and go into storage,
  where a worksheet's `LOAD` finds them: the files a worksheet loads are named inside
  it, and no dialog asks for them. A single worksheet among them is offered for
  opening, through the same command as File > Open: loaded at once if the worksheet is
  empty, otherwise by the action on the notice that reports it, since Load replaces the
  worksheet and a dropped file shouldn't discard the current one unasked. `unfound`
  tells the user which files a `LOAD` missed, and how to supply them.
* **A link** carries the worksheet in the URL fragment, which is never sent to a server.
  `linked` writes it there and `shared` reads it back on the next visit. It carries
  what Save would write, so a worksheet read from a Derive for Windows file goes as a
  math file, without the state that file saved.

Settings are handled here too. A tab has no home directory for a state file, so the
settings are written to storage whenever the tab is hidden and read back before the
screen is built. Because this happens unasked, the page's menu has `reset`, which
restores the defaults now and for later visits, and `welcome` names it in the page's
notice rather than on the program's message line.

All DOM calls go through `web/files.js`; this module decides which file goes where and
what to tell the user.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from typing import Any

from rederive import platform
from rederive.engine.client import ORDER_LIST
from rederive.model import dfw, worksheet
from rederive.model.session import Entry, Session
from rederive.model.settings import DEFAULTS
from rederive.model.undo import History
from rederive.platform.web import WebStorage, received
from rederive.ui.app import STATE_FILE, RederiveApp

__all__ = ["Files", "SHARED", "STATE"]

#: Prefix of the worksheet field in the fragment, which identifies it and leaves any
#: other fragment content (an anchor, say) alone.
FIELD = "w="

#: File name for a worksheet from a link. Once stored, it's an ordinary file.
SHARED = "shared.mth"

#: Where settings are stored between visits: the same file name and format the desktop's
#: Transfer Save State prompt offers.
STATE = STATE_FILE

#: Maximum fragment length for a link. Browsers accept far more, but longer links tend to
#: get cut when pasted into messages, and such a worksheet can be saved instead.
LONGEST = 8000

#: Page notice when restored settings differ from the defaults. A mode switched on
#: months ago could otherwise look like a bug, so it names the menu item that undoes it.
RESTORED = "Settings restored from your last visit; File > Reset settings forgets them"

#: Shown after a settings reset. It mentions the next visit because the stored reset
#: isn't otherwise visible.
RESET = "Every setting is back at its default, and will be on the next visit"

#: How undo names a reset.
RESET_STEP = "Reset settings"

#: Shown when a link is made. It names the address bar, which has the link regardless of
#: whether copying to the clipboard succeeded.
LINKED = "This page's address now carries the worksheet; copy it to share it"

#: Shown when the worksheet is too long for a link.
TOO_LONG = (
    "This worksheet is {size} characters and too long for a link;"
    " Transfer Save writes it to a file instead"
)

#: Shown when files are added or dropped, saying what they are now good for.
ARRIVED = "{names} added. A worksheet that LOADs {them} will find {them} now"

#: The same for files the store has no room for, which only this visit has.
ARRIVED_UNREMEMBERED = (
    "{names} added. A worksheet that LOADs {them} will find {them} until this page is"
    " closed (no room to remember {them} longer)"
)

#: The same when the store has room for only some of them.
ARRIVED_PARTLY = (
    "{names} added. A worksheet that LOADs them will find them now, and {forgotten}"
    " until this page is closed (no room to remember {them} longer)"
)

#: The action on the notice for a single worksheet added to a worksheet in use.
OPEN = "Open"

#: Page notice for the files a `LOAD` could not find, with the remedy: the message line
#: has already said that they could not be found.
UNFOUND = (
    "{names} {verb} not in this page. Drop {pronoun} here or use File > Add supporting"
    " files..., then load again"
)

#: Shown for File > Save with nothing to save, where the command only beeps: a click
#: answered with nothing but a beep looks like a click that went nowhere.
NOTHING_TO_SAVE = "There is nothing to save: the worksheet is empty"

#: Shown when File > Open, File > Save or a notice's action is used before the program
#: has started.
TOO_SOON = "Rederive is still starting; try again in a moment"

#: What a file dialog accepts besides the extensions a command reads, as the page's
#: own picker does: a worksheet is plain text whatever it is called.
ALSO_ACCEPTED = "text/plain"

#: Shown when the worksheet in the address can't be decoded, usually because the link
#: was truncated.
UNREADABLE_LINK = "The worksheet in this page's address could not be read"

#: Opening message for a worksheet loaded from a link, in the same form `__main__` uses
#: for a file given on the command line.
FROM_LINK = "{count} expression{s} from the link in this page's address"

#: Page notice when the browser keeps no site data (e.g. private browsing). Everything
#: works, but nothing outlives the tab, which the user couldn't otherwise tell.
FORGETFUL = "This browser keeps no site data: files and settings go with the tab"


class _Ahead(Enum):
    """Where a dialog stands that was opened before its command asked for a file."""

    #: Open, nothing picked yet.
    WAITING = auto()
    #: Dismissed, which abandons the command once it asks.
    DISMISSED = auto()


class _Pick:
    """The file one command reads: picked in a dialog, or one already here.

    A command that reads a file asks for it through `choose`, which `Files` gives the
    app as its chooser, or which File > Open gives its own load command alone. Either
    way one `_Pick` serves one command, so what was picked for one command can never
    be handed to another.

    File > Open opens its dialog before its command has asked, and the notice's Open
    action has its file before then, so until the command asks, what it will find waits
    here. A command that never runs, because another control took its place while a
    computation was being aborted, is `dropped`, and a file picked for it is kept as an
    added file, as one picked for a command that moved on is.
    """

    def __init__(self, files: Files, ahead: _Ahead | tuple[str, bytes | None]) -> None:
        self._files = files
        #: What the command finds when it asks: the dialog still open or dismissed, or a
        #: file, as its name and its bytes (None for a file already stored under it).
        self._ahead: _Ahead | tuple[str, bytes | None] | None = ahead
        #: The command's callbacks, once it has asked.
        self._command: (
            tuple[Callable[[str], str | None], Callable[[], None]] | None
        ) = None
        self._dropped = False

    def choose(
        self,
        _suffixes: tuple[str, ...],
        chosen: Callable[[str], str | None],
        dismissed: Callable[[], None],
    ) -> bool:
        """Give the command what there is, as its chooser; the dialog is already open,
        or done with."""
        self._command = (chosen, dismissed)
        ahead, self._ahead = self._ahead, None
        if ahead is _Ahead.DISMISSED:
            dismissed()
        elif isinstance(ahead, tuple):
            self._files._delivered(chosen, *ahead)
        return True

    def picked(self, name: str, data: bytes) -> None:
        if self._command is not None:
            self._files._delivered(self._command[0], name, data)
        elif self._dropped:
            self._files._unwanted(name, data)
        else:
            self._ahead = (name, data)

    def dismissed(self) -> None:
        if self._command is not None:
            self._command[1]()
        elif not self._dropped:
            self._ahead = _Ahead.DISMISSED

    def drop(self) -> None:
        """The command will never ask: keep a file picked for it as an added file."""
        self._dropped = True
        ahead, self._ahead = self._ahead, None
        if isinstance(ahead, tuple) and ahead[1] is not None:
            self._files._unwanted(ahead[0], ahead[1])


class Files:
    """The page's file operations, bound to one session and one store.

    Created before the app, because settings and a linked worksheet are loaded into the
    session before the screen exists.
    """

    def __init__(self, page: Any, session: Session, storage: WebStorage) -> None:
        self._page = page
        self._session = session
        self._storage = storage
        #: Proxies held by JS; without them, callbacks would be collected while JS still
        #: refers to them.
        self._proxies: list[Any] = []
        #: Whether `settings` changed anything, for `opening` to report.
        self._restored = False
        #: The history a reset is a step of, for Ctrl-Z to undo; the app's, once there
        #: is one.
        self.history = History()
        #: What the open file dialog answers, or None. The page has one dialog, so a
        #: dialog opened replaces one that never said it was dismissed.
        self._dialog: _Pick | None = None
        #: The app, once there is one; see `attend`.
        self._app: RederiveApp | None = None
        #: The file the notice's Open action loads, or None.
        self._offered: str | None = None

    # -- before the screen -------------------------------------------------

    def settings(self) -> None:
        """Apply the stored settings, if any, before the app exists.

        This is silent: unlike on the desktop, the user didn't ask for it, so skipped
        lines aren't reported, and a missing file just means a first visit. It records
        whether anything changed for `welcome` to mention.
        """
        state = Path(STATE)
        if not self._storage.exists(state):
            return
        before = self._session.state_written()
        try:
            self._session.load_state(state)
        except OSError:
            return
        self._restored = self._session.state_written() != before

    def opening(self) -> str:
        """Return the opening message line, which reports a worksheet from the link.

        It's empty without one. What concerns the page rather than the worksheet goes
        to `welcome`.
        """
        return self.shared()

    def greeting(self) -> str:
        """Return the page's opening notice, or an empty string if there is none.

        It mentions restored non-default settings, or warns that the browser keeps no
        data.
        """
        if self._restored:
            return RESTORED
        return "" if self._storage.remembers else FORGETFUL

    def welcome(self) -> None:
        """Show `greeting` in the page's notice, once the screen is up."""
        greeting = self.greeting()
        if greeting:
            self._page.said(greeting)

    def shared(self) -> str:
        """Load the worksheet from the address and return a message about it.

        The text is stored as a file before being loaded, so it behaves like any other
        worksheet: it has a name, the status line shows it, and Transfer Save writes it
        back without asking, as the session's own.
        """
        fragment = _fragment()
        if fragment is None:
            return ""
        text = _decoded(fragment)
        if text is None:
            return UNREADABLE_LINK
        path = Path(SHARED)
        self._storage.keep(path, text)
        try:
            report = self._session.load(path)
        except OSError:
            return UNREADABLE_LINK
        count = sum(isinstance(entry, Entry) for entry in self._session.entries)
        opening = FROM_LINK.format(count=count, s="" if count == 1 else "s")
        return opening if not report else f"{opening}; {report}"

    # -- while the screen is up --------------------------------------------

    def attend(self, app: RederiveApp) -> None:
        """Connect the page's file controls and tab-closing events to this session and
        to `app`, which runs the commands File > Open and File > Save stand for.

        The proxies are kept for the lifetime of the page.
        """
        import js
        from pyodide.ffi import create_proxy, to_js

        self._app = app
        # The page reads the settings from this file and writes them back unasked, so
        # it is the program's own, which Transfer Save State replaces without asking.
        app.state_files.add(worksheet.absolute(Path(STATE)))
        table = {
            "arrived": self.arrived,
            "picked": self.picked,
            "dismissed": self.dismissed,
            "open": self.open,
            "save": self.save,
            "acted": self.acted,
            "linked": self.linked,
            "reset": self.reset,
        }
        proxies = {name: create_proxy(call) for name, call in table.items()}
        leaving = create_proxy(self.remember)
        self._proxies = [*proxies.values(), leaving]
        self._page.attend(to_js(proxies, dict_converter=js.Object.fromEntries))
        # Both are needed: `pagehide` fires when a tab is closed or navigated away from,
        # but a phone backgrounding the browser may fire only `visibilitychange`.
        js.window.addEventListener("pagehide", leaving)
        js.document.addEventListener("visibilitychange", leaving)

    def arrived(self, given: Any, unread: Any = ()) -> None:
        """Store the files the user added or dropped, and say what they are for.

        `given` holds a name and its bytes for each file the page could read, and
        `unread` a sentence for each it couldn't. A single worksheet is offered for
        opening: loaded at once into an empty worksheet, and otherwise by the notice's
        Open action, since loading replaces the worksheet. Several files, or one that
        isn't a worksheet, are only stored, and reported in one notice.
        """
        files = [(str(pair[0]), received(pair[1])) for pair in given]
        unread = [str(sentence) for sentence in unread]
        if len(files) == 1 and not unread and _is_worksheet(files[0][0]):
            name, data = files[0]
            app = self._app
            if app is not None and app.is_running and not app.session.entries:
                self._open(name, data)
                return
            remembered = self._kept(name, data)
            self._offered = name
            self._page.said(_arrival([name], [remembered]), True, OPEN)
            return
        remembered = [self._kept(name, data) for name, data in files]
        said = [_arrival([name for name, _ in files], remembered)] if files else []
        if said or unread:
            self._page.said(". ".join(said + unread))

    def open(self) -> None:
        """File > Open: Transfer Load Derive, from whatever state the program is in.

        Called during the click, so the dialog opens here: the program may have a
        computation to abort first, and by the time it gets to the command the click
        may no longer allow a dialog. Where none opens, the command asks for the name
        as it does from the keys.
        """
        if not self._running():
            return
        if not self._page.choose(_accepted(worksheet.READABLE)):
            self._app.call_next(self._app.open_worksheet)
            return
        pick = _Pick(self, _Ahead.WAITING)
        self._dialog = pick
        self._app.call_next(self._app.open_worksheet, pick.choose, pick.drop)

    def save(self) -> None:
        """File > Save: Transfer Save Derive, from whatever state the program is in."""
        if not self._running():
            return
        self._app.call_next(self._app.save_worksheet, self._nothing_to_save)

    def acted(self) -> None:
        """Open the file the notice offered, as File > Open opens one picked."""
        name, self._offered = self._offered, None
        if name is not None and self._running():
            self._open(name, None)

    def choose(
        self,
        suffixes: tuple[str, ...],
        chosen: Callable[[str], str | None],
        dismissed: Callable[[], None],
    ) -> bool:
        """Open the file dialog for a command that reads a file, as the app's
        `chooser`, and return whether it opened.

        It doesn't without the user activation a browser requires of a dialog, which
        the key that chose the command normally grants, or in a browser that can't open
        one on request; the command then asks for the name instead.
        """
        if not self._page.choose(_accepted(suffixes)):
            return False
        pick = _Pick(self, _Ahead.WAITING)
        pick.choose(suffixes, chosen, dismissed)
        self._dialog = pick
        return True

    def picked(self, name: str, data: Any) -> None:
        """Give the name of the file picked in the dialog to its command, and store
        the file under the name the command reads it by.

        A file picked in File > Open's dialog before its command has asked for it waits
        for the command. A command that no longer wants it leaves it stored under its
        own name, as an added file.
        """
        raw = received(data)
        pick, self._dialog = self._dialog, None
        if pick is None:
            self._unwanted(name, raw)
        else:
            pick.picked(name, raw)

    def dismissed(self) -> None:
        """Abandon the command whose dialog was dismissed."""
        pick, self._dialog = self._dialog, None
        if pick is not None:
            pick.dismissed()

    def _open(self, name: str, data: bytes | None) -> None:
        """Load a file already here, as File > Open loads one picked in its dialog."""
        assert self._app is not None
        pick = _Pick(self, (name, data))
        self._app.call_next(self._app.open_worksheet, pick.choose, pick.drop)

    def _delivered(
        self, chosen: Callable[[str], str | None], name: str, data: bytes | None
    ) -> None:
        """Give a command the file picked for it, storing it under the name the command
        reads it by; `data` is None for a file already stored under its name."""
        named = chosen(name)
        if data is None:
            return
        if named is None:
            self._unwanted(name, data)
        else:
            self._kept(named, data)

    def _unwanted(self, name: str, data: bytes) -> None:
        """Keep a file picked for a command that no longer wants it, as an added file."""
        self._page.said(_arrival([name], [self._kept(name, data)]))

    def _running(self) -> bool:
        """Whether the app is running, saying it isn't yet if not."""
        if self._app is not None and self._app.is_running:
            return True
        self._page.said(TOO_SOON)
        return False

    def _nothing_to_save(self) -> None:
        self._page.said(NOTHING_TO_SAVE)

    def unfound(self, names: list[str]) -> None:
        """Tell the user how to supply the files a `LOAD` could not find, as the
        app's `unfound`.

        The notice is kept until the user dismisses it or another takes its place: it is
        an instruction, followed while the user goes to find the files.
        """
        several = len(names) > 1
        self._page.said(
            UNFOUND.format(
                names=_listed(names),
                verb="are" if several else "is",
                pronoun=_them(names),
            ),
            True,
        )

    def _kept(self, name: str, data: Any) -> bool:
        """Store a file the page handed over, and say whether it will be remembered.

        The page hands over the file's bytes. A Derive for Windows worksheet is kept as
        them; anything else is text, decoded as on the desktop, so a file in the DOS
        code page reads the same here.
        """
        raw = received(data)
        contents = raw if dfw.is_worksheet(raw) else worksheet.decoded(raw)
        return self._storage.keep(Path(name), contents)

    def linked(self) -> None:
        """Put the worksheet in the address, and copy it to the clipboard if allowed.

        The message names the address bar, since the clipboard copy can be refused.
        """
        import js

        text = self._session.written()
        fragment = FIELD + _encoded(text)
        if len(fragment) > LONGEST:
            self._page.said(TOO_LONG.format(size=len(text)))
            return
        self._page.address(fragment)
        self._page.said(LINKED)
        platform.current().copy(str(js.location.href), self._refused)

    def reset(self) -> None:
        """Reset the settings and `Manage Ordering` variable order to their defaults.

        The store is written immediately rather than by `remember`, so the reset survives
        a forced close. As with any settings change, existing entries keep their
        rendering. Like a command, it can be undone.
        """
        with self.history.aside(self._session, RESET_STEP):
            self._session.settings.apply(DEFAULTS)
            self._session.order = ORDER_LIST
        self._storage.keep(Path(STATE), self._session.state_written())
        self._page.said(RESET)

    def remember(self, _event: Any = None) -> None:
        """Store the settings as the tab is hidden or closed.

        The worksheet isn't saved implicitly: saving is the user's choice, and the next
        visitor shouldn't see someone else's work.
        """
        self._storage.keep(Path(STATE), self._session.state_written())

    def _refused(self, why: str) -> None:
        """Report that the clipboard refused the link."""
        self._page.said(f"{why} - the address bar carries the link either way")


def _arrival(names: list[str], remembered: list[bool]) -> str:
    """Say which files arrived and what finds them, naming any the store has no room
    for, which only this visit has."""
    forgotten = [name for name, kept in zip(names, remembered) if not kept]
    if not forgotten:
        return ARRIVED.format(names=_listed(names), them=_them(names))
    if len(forgotten) == len(names):
        return ARRIVED_UNREMEMBERED.format(names=_listed(names), them=_them(names))
    return ARRIVED_PARTLY.format(
        names=_listed(names), forgotten=_listed(forgotten), them=_them(forgotten)
    )


def _listed(names: list[str]) -> str:
    """`a.mth`, `a.mth and b.mth`, `a.mth, b.mth and c.mth`."""
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _them(names: list[str]) -> str:
    return "them" if len(names) > 1 else "it"


def _is_worksheet(name: str) -> bool:
    """Whether a file is one Transfer Load Derive reads, by its extension."""
    return Path(name).suffix.lower() in worksheet.READABLE


def _accepted(suffixes: tuple[str, ...]) -> str:
    """What a file dialog accepts for a command that reads files ending in
    `suffixes`."""
    return ",".join([*suffixes, ALSO_ACCEPTED])


def _fragment() -> str | None:
    """Return the worksheet field of the page's address, if present."""
    import js

    fragment = str(js.location.hash).lstrip("#")
    if not fragment.startswith(FIELD):
        return None
    return fragment[len(FIELD) :]


def _encoded(text: str) -> str:
    """Encode a worksheet as URL-safe base64.

    Padding is stripped, since `=` separates a fragment field from its value.
    """
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def _decoded(fragment: str) -> str | None:
    """Decode a worksheet from a fragment, or return None if it can't be decoded.

    Any decoding failure returns None; links may have been mangled by chat, mail or
    line-wrapping editors on the way.
    """
    padded = fragment + "=" * (-len(fragment) % 4)
    try:
        return base64.urlsafe_b64decode(padded).decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
