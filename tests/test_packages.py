"""Import-structure rules: packages import independently, and the app side has no math.

Layers import in one direction (`model.expr` under `syntax` under the engine, display
and session). A package `__init__` that imports back up the stack works or fails
depending on import order, so each package is imported in a fresh interpreter.

Sympy belongs to the worker. Importing it in the app process breaks nothing visibly but
costs a third of a second and some thirty megabytes, so this is checked in a fresh
interpreter by inspecting `sys.modules`.

The toolkit is confined to `rederive.plot.qt` and the print process. The rest of
`plot/` is shared with the browser backend, where Qt doesn't exist, so this is checked
by reading the source.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGES = [
    "rederive.library",
    "rederive.model",
    "rederive.model.session",
    "rederive.model.undo",
    "rederive.syntax",
    "rederive.display",
    "rederive.engine",
]

#: Modules the app process imports, which must not pull in sympy; the worker imports it
#: in `worker.serve`. `rederive.engine` is listed because its `__init__` runs on every
#: import of a submodule. All of `rederive.web` is app side, since the browser runs the
#: UI in the page's Pyodide and the math in a worker's, except `rederive.web.worker`,
#: the worker's entry point. The plot session, backend protocol, model, resampling,
#: view arithmetic and browser backend run on the browser's main thread, so they must
#: not import numpy either; `rederive.plot.web.sampler` is the exception, running in
#: the worker. The plot controls, actions and dialog forms are used by the page's
#: painting thread to show menus, handle keys and open overlays.
CLIENT_SIDE = [
    "rederive.engine",
    "rederive.engine.boundary",
    "rederive.engine.client",
    "rederive.engine.policy",
    "rederive.memory",
    "rederive.model.prose",
    "rederive.model.session",
    "rederive.model.undo",
    "rederive.platform",
    "rederive.platform.web",
    "rederive.plot.actions",
    "rederive.plot.box",
    "rederive.plot.windows",
    "rederive.plot.backend",
    "rederive.plot.controls",
    "rederive.plot.forms",
    "rederive.plot.model",
    "rederive.plot.proxy",
    "rederive.plot.resample",
    "rederive.plot.session",
    "rederive.plot.view",
    "rederive.plot.web",
    "rederive.plot.web.backend",
    "rederive.plot.web.protocol",
    "rederive.ui.app",
    "rederive.ui.wininput",
    "rederive.web",
    "rederive.web.boot",
    "rederive.web.driver",
    "rederive.web.engine",
    "rederive.web.files",
    "rederive.web.plots",
    "rederive.__main__",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_a_package_imports_before_anything_else(package: str) -> None:
    subprocess.run([sys.executable, "-c", f"import {package}"], check=True)


#: Heavy plotting modules the app process must not import. Plot windows run in a child
#: process, so the app side may import only the plot vocabulary and availability check:
#: a Qt toolkit here would cost thirty megabytes even in sessions that never plot.
HEAVY = ("numpy", "scipy", "PySide6", "pyqtgraph", "OpenGL")


@pytest.mark.parametrize("module", CLIENT_SIDE)
def test_the_app_side_imports_no_sympy_and_no_toolkit(module: str) -> None:
    """No client-half module may transitively import sympy or the plot toolkit.

    Such an import, say of a worker-half module for a constant or type, breaks nothing
    visibly, which is why it needs a test. Both checks share one interpreter, since
    starting it is the expensive part.
    """
    program = (
        f"import sys, {module}; "
        f"print([name for name in ('sympy', *{HEAVY!r}) if name in sys.modules])"
    )
    imported = subprocess.run(
        [sys.executable, "-c", program], check=True, capture_output=True, text=True
    )
    assert imported.stdout.strip() == "[]", f"{module} imports {imported.stdout}"


#: Top-level module names of the toolkit. `OpenGL` is PyOpenGL, used by
#: `pyqtgraph.opengl`.
TOOLKIT = ("PySide6", "pyqtgraph", "OpenGL")

#: The only places allowed to import the toolkit: the plot windows and the print
#: process. The rest of `plot/` (session, model, sampling, surface geometry, view
#: arithmetic) is shared with the browser backend, which can't use the toolkit.
TOOLKIT_PLACES = ("rederive/plot/qt/", "rederive/platform/printer.py")


def test_only_the_qt_backend_names_a_toolkit() -> None:
    """The plot layer's central rule, checked by reading the source.

    Importing wouldn't catch imports inside functions: the window classes are
    deliberately imported where a window is made, and another module doing the same
    would pass an import test yet still need the toolkit in the browser.
    """
    root = Path(__file__).resolve().parent.parent / "src"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if any(place in path.as_posix() for place in TOOLKIT_PLACES):
            continue
        # The sources contain display glyphs, which Windows would otherwise decode
        # with its current code page.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                named = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                named = [node.module or ""]
            else:
                continue
            for name in named:
                if name.partition(".")[0] in TOOLKIT:
                    offenders.append(f"{path.relative_to(root)}:{node.lineno} {name}")
    assert offenders == []


def test_the_entry_point_imports_no_screen() -> None:
    """`rederive.__main__` may import only what the command line needs.

    Spawning re-runs the parent's `__main__` in the child, and the `rederive` script
    imports this module at the top, so its imports are loaded again in the worker.
    Textual there would cost thirty-odd megabytes and a tenth of a second for a screen
    the worker doesn't have.
    """
    program = "import sys, rederive.__main__; print('textual' in sys.modules)"
    imported = subprocess.run(
        [sys.executable, "-c", program], check=True, capture_output=True, text=True
    )
    assert imported.stdout.strip() == "False", "rederive.__main__ imports textual"


def test_the_computing_half_offers_everything_the_client_half_does() -> None:
    """`computing` re-exports everything in `client`, so callers need one import.

    Needing both halves to get a `Context` alongside `simplify` would encourage mixing
    imports, the habit the split exists to prevent.
    """
    from rederive.engine import client, computing

    assert set(client.__all__) <= set(computing.__all__)
