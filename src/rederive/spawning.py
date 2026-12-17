"""Starting a child process while the screen is up, and keeping its output off it.

The plot host and the print process are spawned while Textual owns the terminal, which
costs the spawn its stderr and would give the child the screen to write on.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator

__all__ = ["off_screen", "real_stderr"]


@contextlib.contextmanager
def real_stderr() -> Iterator[None]:
    """Restore the real `sys.stderr` while spawning.

    Textual replaces `sys.stderr` with an object whose `fileno` returns -1. The
    multiprocessing resource tracker passes that descriptor to its child, so the first
    spawn would fail with `bad value(s) in fds_to_keep`.
    """
    original = sys.stderr
    if sys.__stderr__ is None or original is sys.__stderr__:
        yield
        return
    sys.stderr = sys.__stderr__
    try:
        yield
    finally:
        sys.stderr = original


def off_screen() -> None:
    """Keep a child's output, such as Qt's warnings, off the app's screen.

    The inherited stdout and stderr belong to the full-screen terminal app, where a
    warning would land in the middle of a worksheet. They are redirected to the null
    device only if they are a terminal; under a test runner they are a capture buffer,
    where a traceback helps explain why the child failed.
    """
    try:
        if not sys.stderr or not sys.stderr.isatty():
            return
        null = os.open(os.devnull, os.O_WRONLY)
    except (OSError, ValueError):
        return
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
    finally:
        os.close(null)
