"""Test-wide configuration, a check that every answer stays readable, and a time limit.

Textual's pilot sleeps 20 ms twice per simulated keystroke, using a wall-clock heuristic
to guess whether the app has settled. Instead yield to the callbacks ready to run:
posting a key, forwarding it to the focused widget and bubbling it up to the app
can each take a turn of the event loop.

What pilot.press does guarantee is a drain: every widget's message queue emptied once.
That is not a layout pass. Showing a widget or setting its height writes a style, and
the resulting size is assigned later, when the screen is idle, so a test that reads
`size` or `region` must wait for layout - `laid_out` in `screen.py` does that.
"""

import asyncio
import faulthandler
import os
import signal
import sys
import threading

import pytest
import textual._wait as _wait
import textual.app


async def _between_keys(min_sleep=0, max_sleep=1):
    loop = asyncio.get_running_loop()
    if min_sleep or not hasattr(loop, "_ready"):
        return await _wait.wait_for_idle(min_sleep, max_sleep)
    # A background task can keep the loop busy indefinitely. As with the
    # pilot's own idle heuristic, still deliver the next key in that case.
    for _ in range(50):
        await asyncio.sleep(0)
        if not loop._ready:
            break


# App._press_keys uses this reference. Keep Pilot.pause's own idle wait
# for tests waiting for a worker or a layout, at a shorter interval.
assert textual.app.wait_for_idle is _wait.wait_for_idle
textual.app.wait_for_idle = _between_keys

# Read before assigning, so an upstream rename fails loudly rather than silently creating
# an unused attribute.
assert _wait.SLEEP_GRANULARITY and _wait.SLEEP_IDLE
_wait.SLEEP_GRANULARITY = 0.002
_wait.SLEEP_IDLE = _wait.SLEEP_GRANULARITY / 20.0


def pytest_configure(config):
    """Run the processes that run the tests with string hashing seeded as the engine's
    worker seeds it (see `rederive.engine.remote`), so that the work budgets of
    optional steps cut off what they cut off in the app. A single process (`-n0`) has
    hashed strings since it started and keeps its own seed.

    CUPS is pointed at a server that doesn't exist, so that nothing a test does, in its
    own process or one it starts, can reach a real printer.

    Every seal checks that its kernels go back as they were (see
    `rederive.engine.sealing`), and `kernels_go_back` fails a test where one doesn't."""
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUPS_SERVER"] = "/nonexistent/cups.sock"
    os.environ["REDERIVE_CHECK_SEALS"] = "1"


@pytest.fixture(scope="session")
def offscreen():
    """Configure Qt before either a printer or a plot creates the application."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if sys.platform == "linux":
        # Qt's offscreen plugin uses GLX even in a Wayland session, where PyOpenGL
        # would look for the current context in EGL.
        os.environ["PYOPENGL_PLATFORM"] = "glx"
    QtCore = pytest.importorskip("PySide6.QtCore")
    # As in the plot host, pyqtgraph's cached shaders must work across contexts.
    # Qt 6.12 can recreate the context even on the first show of a single view.
    QtCore.QCoreApplication.setAttribute(
        QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts
    )


#: Module holding the engine's record of answers author notation could not express. Named
#: rather than imported so a test that never loads the engine doesn't pay for sympy (and
#: such a test produced no answers anyway).
_FROM_SYMPY = "rederive.engine.from_sympy"


def _record():
    """The engine's record of unreadable answers, or None if it is not loaded."""
    module = sys.modules.get(_FROM_SYMPY)
    return None if module is None else module.UNREADABLE


@pytest.fixture(autouse=True)
def answers_stay_readable():
    """Fail any test that produces an answer not expressible in author notation.

    A head the notation has no name for is written as inert text. That's the right
    fallback for an unforeseen head, but it must not go unnoticed: `RootSum` and
    `AccumBounds` both slipped through this way, since a dead result looks like a live
    one.

    Checking every test covers what a dedicated corpus would (the shipped library and
    parser cases already run through Simplify in `test_simplify_corpus.py`, and
    Approximate, Factor, Expand and soLve have their own files) at the cost of a list
    length per test.

    A test that expects unreadable answers requests `unreadable_answers` and inspects
    the record itself.
    """
    record = _record()
    if record is None:
        # Nothing can produce answers yet, and a record that appears during the test
        # may hold entries that aren't this test's.
        yield
        return
    seen = len(record)
    yield
    assert record[seen:] == [], "an answer the notation cannot say"


#: Module holding the record of steps whose result changed as the kernels a seal hid
#: from them were put back, named for the reason `_FROM_SYMPY` is.
_SEALING = "rederive.engine.sealing"


@pytest.fixture(autouse=True)
def kernels_go_back():
    """Fail any test in which a step's result changed as the kernels sealed for it were
    put back: sympy evaluated, knowing them, what the step left (see
    `rederive.engine.sealing`). The record names the step and the kind of kernel, which
    the step should read."""
    module = sys.modules.get(_SEALING)
    if module is None:
        yield
        return
    seen = len(module.BROKEN)
    yield
    assert module.BROKEN[seen:] == [], "a kernel that didn't go back as it was"


#: The seconds a test may run. The engine has no time limit of its own: what the user
#: asks for runs until it ends or is interrupted. So a test that would run on fails at
#: this limit instead of hanging the suite. Far above the longest test, also on a busy
#: machine.
TEST_SECONDS = 300

#: The seconds after `TEST_SECONDS` at which a test that hasn't stopped (stuck in code
#: that doesn't see the interruption) ends its whole process, which fails it too.
_GRACE_SECONDS = 60


class TimedOut(BaseException):
    """A test ran past `TEST_SECONDS`. A `BaseException`, so that no handler in the
    engine that turns a failure into an unevaluated call takes it for one."""


def _timed_out(signum, frame):
    # Raised again a little later, in case a handler swallowed it.
    signal.setitimer(signal.ITIMER_REAL, 1)
    raise TimedOut(f"the test ran longer than {TEST_SECONDS} s")


@pytest.fixture(autouse=True)
def limited_time():
    """Fail a test that runs longer than `TEST_SECONDS`, where an alarm can interrupt
    it (the main thread of a POSIX process); past the grace period, end the process."""
    if not hasattr(signal, "setitimer") or (
        threading.current_thread() is not threading.main_thread()
    ):
        yield
        return
    previous = signal.signal(signal.SIGALRM, _timed_out)
    signal.setitimer(signal.ITIMER_REAL, TEST_SECONDS)
    faulthandler.dump_traceback_later(TEST_SECONDS + _GRACE_SECONDS, exit=True)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def unreadable_answers(monkeypatch):
    """A fresh, empty record of unreadable answers, for a test that expects some.

    Not the shared one, since the engine records each text only once per process and an
    earlier test may already have recorded it.
    """
    import rederive.engine.from_sympy as from_sympy

    record = []
    monkeypatch.setattr(from_sympy, "UNREADABLE", record)
    return record
