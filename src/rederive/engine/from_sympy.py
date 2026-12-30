"""sympy -> Node: the tree of every result, and its text.

Every result becomes a worksheet entry here. The printer builds its tree (`printer.tree`)
and the writer writes the tree's text, giving the tree spans that index the text, so
navigation, highlighting and the built-up display work as they do on authored input.

Under a decimal notation a result is built twice: as shown, which the worksheet draws
and saves, and with exact ratios, which the next command computes with. The latter is
`Result.value`, None when both are the same.
"""

from __future__ import annotations

import contextvars
import functools
import queue
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, ParamSpec, TypeVar

import sympy as sp

from rederive.engine.boundary import Result
from rederive.engine.context import (
    CLEARED,
    CLEARED_SETTING,
    Context,
    Notation,
    SettingValue,
    relaying,
)
from rederive.engine.native import given
from rederive.engine.printer import TreePrinter, is_written, named
from rederive.engine.to_sympy import Assign, StringLiteral, Vector
from rederive.model.expr import Kind, Node
from rederive.syntax import written

#: Every distinct answer with a head the notation has no name for.
#:
#: Writing such a head as an inert string is right for unforeseen heads, but not
#: silently: `RootSum`, `AccumBounds` and the set heads all reached the worksheet as dead
#: text unnoticed. So each is recorded here and logged, and the test suite checks that
#: the list stays empty.
UNREADABLE: list[str] = []


def _unreadable(text: str) -> None:
    """Record and log an answer the notation can't say.

    The worker's stderr is its log file, so this lands in the log of the process
    that computed the answer. Each distinct text is logged once per process to keep
    the log readable.
    """
    if text in UNREADABLE:
        return
    UNREADABLE.append(text)
    print(f"result not expressible in author notation: {text}", file=sys.stderr)


def from_sympy(
    expression: sp.Basic,
    context: Context | None = None,
    authored: dict[sp.Basic, Node] | None = None,
) -> Result:
    """`expression` as the tree and text of a worksheet entry.

    `authored` is passed to the printer, which puts in each tree it maps for its
    expression. The answer carries what the command performed in `context`.
    """
    with deep_recursion(_ANSWER_DEPTH):
        return _from_sympy(expression, context or Context(), authored)


@contextmanager
def deep_recursion(limit: int) -> Iterator[None]:
    """Raise the Python recursion limit to `limit` while the block runs."""
    previous = sys.getrecursionlimit()
    if previous < limit:
        sys.setrecursionlimit(limit)
    try:
        yield
    finally:
        sys.setrecursionlimit(previous)


P = ParamSpec("P")
R = TypeVar("R")

#: The recursion limit while a command runs. A chain of `OR` nests as deep as it is long,
#: as the solutions of an equation of high degree do when simplified again, and a command
#: walks its input once per level before the evaluator raises the limit for itself.
_COMMAND_DEPTH = 200_000

#: The stack a command runs on. A Python call that goes through C (a comparison, a hash,
#: a sympy constructor) takes from the thread's stack as well, and the interpreter raises
#: `RecursionError` when that runs short, whatever the recursion limit. A main thread has
#: 8 MB on Linux and far less on Windows, where a chain of two thousand `AND`s already
#: overflows it, so a command gets a thread of its own with eight times Linux's, the
#: same on every platform. The stack is address space, which a worker's memory cap
#: counts on Linux: memory is taken only as deep as the recursion goes.
_COMMAND_STACK = 64 << 20

#: Whether a command can have a thread of its own; not in the browser.
_THREADS = sys.platform not in ("emscripten", "wasi")

#: Held while the stack size of new threads is changed, so that no other thread is
#: started with it.
_sizing = threading.Lock()


class _CommandThread(threading.Thread):
    """The thread a command runs in, with `_COMMAND_STACK` of stack."""


def deep(command: Callable[P, R]) -> Callable[P, R]:
    """Decorate an engine command to run with the recursion limit raised, on a stack
    deep enough to reach it.

    The command runs in a thread of its own, in a copy of the caller's context
    variables, and the caller waits for it, passing on what the command shows to the
    listener (see `reporting`) on its own thread. sympy's evaluation flags are per
    thread, so a command starts with their defaults. A command called from another runs
    in the same thread, and one whose thread can't be started runs in the caller's.
    """

    @functools.wraps(command)
    def deeply(*args: P.args, **kwargs: P.kwargs) -> R:
        if _THREADS and not isinstance(threading.current_thread(), _CommandThread):
            ran = _on_deep_stack(functools.partial(command, *args, **kwargs))
            if ran is not None:
                return ran.value()
        with deep_recursion(_COMMAND_DEPTH):
            return command(*args, **kwargs)

    return deeply


class _Call:
    """A call made on one thread for another, which waits for it."""

    def __init__(self, call: Callable[[], Any]) -> None:
        self._call = call
        self._value: Any = None
        self._error: BaseException | None = None
        self.done = threading.Event()

    def run(self) -> None:
        """Make the call, keeping its value or exception."""
        try:
            self._value = self._call()
        except BaseException as error:
            self._error = error
        finally:
            self.done.set()

    def value(self) -> Any:
        """The call's value, or its exception raised."""
        if self._error is not None:
            raise self._error
        return self._value


def _on_deep_stack(call: Callable[[], Any]) -> _Call | None:
    """`call()`, made in a `_CommandThread` under `_COMMAND_DEPTH`, or None if the thread
    can't be started.

    Until the command ends, this thread makes the calls to the listener the command
    asks for, and the command waits for each.
    """
    context = contextvars.copy_context()
    asked: queue.SimpleQueue[_Call | None] = queue.SimpleQueue()

    def deeply() -> Any:
        with deep_recursion(_COMMAND_DEPTH):
            return context.run(call)

    command = _Call(deeply)

    def run() -> None:
        try:
            command.run()
        finally:
            asked.put(None)

    def relay(listen: Callable[[], None]) -> None:
        listening = _Call(listen)
        asked.put(listening)
        listening.done.wait()
        listening.value()

    with relaying(relay):
        with _sizing:
            previous = threading.stack_size(_COMMAND_STACK)
            try:
                thread = _CommandThread(target=run, name="command", daemon=True)
                thread.start()
            except RuntimeError:
                return None
            finally:
                threading.stack_size(previous)
        while (listening := asked.get()) is not None:
            listening.run()
    thread.join()
    return command


#: The recursion limit for building an answer's tree and writing it. A deep recursion of
#: user functions builds an answer as deeply nested, a pending call inside thousands of
#: operations, and the printer and writer recurse once per level.
_ANSWER_DEPTH = 200_000


def _from_sympy(
    expression: sp.Basic,
    context: Context,
    authored: dict[sp.Basic, Node] | None,
) -> Result:
    expression = named(expression)
    text, node = _tree_of(expression, context, authored)
    if node.kind is Kind.STRING and not isinstance(expression, StringLiteral):
        # The printer had no name for a head and quoted it as a string, which is just
        # as dead. Authored strings are not failures.
        _unreadable(text)
    elif not is_written(expression):
        # Likewise for a function head quoted inside a larger answer.
        _unreadable(text)
    exact = None
    if context.notation is not Notation.RATIONAL:
        # A decimal style writes a number only to the digits shown, so reading it back
        # gives a different number. As in Derive, the worksheet saves the shown form
        # and computes with the exact one, so both are kept (see `Entry.exact`).
        exactly = replace(context, notation=Notation.RATIONAL)
        exact_text, exact = _tree_of(expression, exactly, authored)
        if exact_text == text:
            exact = None
    store = context.store
    return Result(
        node,
        text,
        exact,
        effects(context),
        tuple(store.displayed),
        store.written,
        random=store.random,
        digits=context.notation_digits,
    )


def effects(context: Context) -> tuple[Node, ...]:
    """What the command's programs did, as trees for the session to perform (see
    `Store`): an `ASSIGN` of each global assigned or cleared, with its final value
    written exactly, and each definition and declaration, in order.
    """
    store = context.store
    done = [
        (at, kind, name, node) for (kind, name), (at, node) in store.effects.items()
    ]
    done.extend(
        (cell.at, "assign", name, None) for name, cell in store.cells.items() if cell.at
    )
    if not done:
        return ()
    done.sort(key=lambda each: each[0])
    # The evaluator imports this module, so its helper is imported when needed.
    from rederive.engine.evaluate import released

    exact = replace(context, notation=Notation.RATIONAL)
    found: list[Node] = []
    for _, kind, name, node in done:
        if node is not None:
            found.append(node)
            continue
        if kind == "set":
            setting = store.settings[name]
            value = CLEARED if setting == CLEARED_SETTING else setting_value(setting)
        else:
            value = given(store, name)
        if name.startswith('"'):
            target: sp.Basic = StringLiteral(name[1:-1])
        else:
            target = sp.Symbol(name)
        parts = [target, sp.Symbol(":=")]
        if value is not CLEARED:
            parts.append(released(value))
        found.append(_tree_of(named(Assign(*parts)), exact)[1])
    return tuple(found)


def setting_value(value: SettingValue) -> sp.Basic:
    """A setting's value as an expression: a number, its keyword as a name, a truth
    value, or the vector of the variables in order."""
    if isinstance(value, int):
        return sp.Integer(value)
    if isinstance(value, tuple):
        return Vector(*(sp.Symbol(name) for name in value))
    if value in ("true", "false"):
        return sp.true if value == "true" else sp.false
    return sp.Symbol(value)


def written_tree(value: sp.Basic, context: Context) -> Node:
    """`value` as a tree, exact, as an answer is (see `from_sympy`), without the
    answer's other parts."""
    exact = replace(context, notation=Notation.RATIONAL)
    return _tree_of(named(value), exact)[1]


def _tree_of(
    expression: sp.Basic,
    context: Context,
    authored: dict[sp.Basic, Node] | None = None,
) -> tuple[str, Node]:
    """Text and tree of an expression whose dummy variables are already named."""
    return written(TreePrinter(context, authored).doprint(expression))
