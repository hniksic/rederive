"""Check the frozen app with its own resources and spawned workers."""

import filecmp
import os
from pathlib import Path

import psutil

from rederive.engine.remote import RemoteEngine
from rederive.engine.replacing import same_expression
from rederive.model import help, printout
from rederive.model.session import Session
from rederive.plot import protocol
from rederive.syntax import ParseState, parse_expression
from rederive.ui.app import RederiveApp


async def check_engine(session: Session) -> None:
    """Exercise different parts of SymPy, including imports made on first use."""
    for command, expression, expected in (
        (session.expand, "(x + 1)^2", "x^2 + 2*x + 1"),
        (session.simplify, "INT(1/(1 + x^2), x)", "ATAN(x)"),
        (session.simplify, "SOLVE(x^2 - 4, x)", "x = -2 OR x = 2"),
        (session.simplify, "EIGENVALUES([[2, 0], [0, 3]])", "[2, 3]"),
        (session.simplify, "LIM((1 + 1/n)^n, n, inf)", "#e"),
    ):
        result = await command(expression)
        wanted = parse_expression(expected, ParseState()).node
        if not same_expression(result.node, wanted):
            raise RuntimeError(f"{expression} gave {result.text}, expected {expected}")
        print(f"  ok   {expression}", flush=True)


async def check_workers(app: RederiveApp, python: str) -> None:
    """Start an offscreen Linux plot and check both live interpreters."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    curve = app.session.author("SIN(x)")
    await app.plots.add(
        protocol.Add(
            worksheet=id(app.session),
            node=curve.node,
            context=app.session.context,
            kind=protocol.PlotKind.CURVE,
            text=curve.text,
            options=protocol.Options(variables=("x",)),
        )
    )
    children = psutil.Process().children()
    workers = [p for p in children if "--multiprocessing-fork" in p.cmdline()]
    if len(workers) != 2:
        raise RuntimeError(f"expected engine and plot workers, found {len(workers)}")
    for worker in workers:
        if not filecmp.cmp(worker.exe(), python, shallow=False):
            raise RuntimeError(f"{worker.exe()} differs from the build interpreter")
        if any(Path(m.path).name.startswith("libpython") for m in worker.memory_maps()):
            raise RuntimeError(f"{worker.exe()} loaded shared libpython")


async def run(build_python: str | None = None) -> None:
    engine = RemoteEngine()
    engine.start()
    try:
        session = Session(runner=engine)
        help.document()
        printout.pages([])  # Load the PDF font.
        print("  ok   help and font", flush=True)
        await check_engine(session)
        # Mounting the app makes Textual load and parse the bundled stylesheet.
        app = RederiveApp(session)
        async with app.run_test():
            if build_python is not None:
                await check_workers(app, build_python)
        print("  ok   headless startup and shutdown", flush=True)
        if build_python is not None:
            print("  ok   engine and Qt host run the build interpreter", flush=True)
    finally:
        engine.shutdown()
