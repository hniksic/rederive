#!/usr/bin/env python3
"""Assemble the web build: a directory a static file server can serve as is.

    python3 tools/build_web.py                 # into build/web
    python3 tools/build_web.py --output DIR
    python3 tools/build_web.py --offline       # from what is already cached

Contents and their sources:

* the Pyodide runtime and the sympy, mpmath, numpy and scipy wheels, from the CDN's
  precompiled `pyc` channel;
* xterm.js with its fit, unicode11, WebGL and canvas addons, uPlot, three.js and the
  DejaVu Sans Mono font, from npm, with the WebGL addon taught to draw the pieces of
  tall delimiters;
* this package, built with `uv build`, and the pure-Python wheels it and Textual
  depend on, at the versions in the working environment, so the page runs what the
  test suite ran against;
* `web/`, the page itself.

**Nothing is fetched at run time.** Every URL the page uses is inside the output
directory, so the build works offline, behind a proxy, and on a restricted static host.

The output is about 115 MB, or about 41 MB compressed, almost all of it the scipy and
sympy wheels, numpy and the stdlib (three.js, the largest JavaScript piece, is 0.8 MB).
`python -m http.server` doesn't compress, which is fine for local testing; GitHub Pages
does.

No special headers are needed. Without `SharedArrayBuffer` or `setInterruptBuffer`,
there's no need for COOP or COEP; abort works by terminating the worker.

The `pyc` channel was chosen deliberately: it reaches a usable prompt four times faster
and recovers from Esc four times faster, for 4.7 MB more download. `--channel full` is
for a Pyodide release without a precompiled build.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: Pinned Pyodide version. Releases before 314 ship sympy 1.13.3, below this package's
#: minimum, and untested releases shouldn't reach users.
PYODIDE = "314.0.3"

#: CDN location of a release. The `pyc` channel holds the same packages with bytecode
#: precompiled.
CDN = "https://cdn.jsdelivr.net/pyodide/v{version}/{channel}/"

#: Runtime files, the same on either channel. `pyodide.mjs` is the module entry point;
#: a worker can't load Pyodide via `importScripts`.
RUNTIME = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
)

#: Packages the engine worker loads from the distribution, by lock-file name. Numpy and
#: scipy are for plot sampling and are loaded only by the worker; the main thread loads
#: no math.
DISTRIBUTED = ("sympy", "mpmath", "numpy", "scipy")

#: xterm.js with four addons, plus the plot libraries. unicode11 is insurance (every
#: character the display emits measured as one cell either way), and canvas is the
#: fallback when WebGL is unavailable; both draw box-drawing and block glyphs
#: themselves. uPlot (21 kB) draws the axes, tick labels and grid, while `plot2d.js`
#: draws the curves on its canvas. three.js (190 kB compressed) renders 3D surfaces.
#:
#: xterm.js and the addons released with it are pinned to the 6.1 beta, the first with
#: the kitty keyboard protocol, without which Shift-Enter arrives as Enter. Move them to
#: the 6.1 release once there is one.
#:
#: The terminal's font is served with the page, so the display looks the same on every
#: machine. xterm.js draws box drawing and blocks itself (and, under WebGL, the
#: `DELIMITER_GLYPHS`) but takes every other glyph from the font, and a font that lacks
#: one leaves it to whatever font the browser falls back on, with other metrics, so the
#: pieces of a tall parenthesis needn't join.
#: Fontsource's DejaVu Mono is DejaVu Sans Mono 2.37 whole, despite its `latin`
#: subset name: about 0.5 MB for all four styles.
NPM = (
    "@xterm/xterm@6.1.0-beta.338",
    "@xterm/addon-fit@0.12.0-beta.334",
    "@xterm/addon-unicode11@0.10.0-beta.332",
    "@xterm/addon-webgl@0.20.0-beta.331",
    "@xterm/addon-canvas@^0.7.0",
    "uplot@^1.6.32",
    "three@^0.185.0",
    "@fontsource/dejavu-mono@5.3.1",
)

#: Files the page loads from each package: the UMD and IIFE builds meant for plain
#: `<script>` tags. three.js ships only as modules, so it contributes the minified
#: module, its core, and what the panes use from the examples tree: the camera control,
#: and the wide lines a surface's mesh and a space curve are drawn with, since WebGL
#: draws its own lines one pixel wide whatever width is asked for. The rest of that
#: tree is megabytes of unneeded loaders and effects. The wide lines import each other
#: by relative path, so they are served from one directory.
BUNDLED = {
    "@xterm/xterm": ("lib/xterm.js", "css/xterm.css"),
    "@xterm/addon-fit": ("lib/addon-fit.js",),
    "@xterm/addon-unicode11": ("lib/addon-unicode11.js",),
    "@xterm/addon-webgl": ("lib/addon-webgl.js",),
    "@xterm/addon-canvas": ("lib/addon-canvas.js",),
    "uplot": ("dist/uPlot.iife.min.js", "dist/uPlot.min.css"),
    "three": (
        "build/three.module.min.js",
        "build/three.core.min.js",
        "examples/jsm/controls/OrbitControls.js",
        "examples/jsm/lines/LineSegments2.js",
        "examples/jsm/lines/LineSegmentsGeometry.js",
        "examples/jsm/lines/LineMaterial.js",
    ),
    "@fontsource/dejavu-mono": (
        "files/dejavu-mono-latin-400-normal.woff2",
        "files/dejavu-mono-latin-400-italic.woff2",
        "files/dejavu-mono-latin-700-normal.woff2",
        "files/dejavu-mono-latin-700-italic.woff2",
        "LICENSE",
    ),
}

#: Output directory per package (default `xterm`), so paths show where each file came
#: from.
SERVED = {"uplot": "uplot", "three": "three", "@fontsource/dejavu-mono": "fonts"}

#: The pieces of tall parentheses, brackets and braces, U+239B to U+23AD, as paths the
#: WebGL renderer draws itself, the way it draws box drawing. Taken from the font, the
#: pieces don't join: the renderer makes a glyph's partly covered pixels opaque, so
#: where two pieces overlap at a row boundary, the later row paints its faint edge over
#: the earlier row's stroke and leaves a seam. Drawn to the cell, they meet exactly.
#:
#: The shapes follow DejaVu Sans Mono's, in fractions of the cell from its top left, and
#: are stroked as wide as a light box-drawing line. xterm.js has no way to add glyphs
#: from outside, so they are spliced into the addon's own table; the canvas renderer,
#: the fallback, still takes them from the font.
DELIMITER_GLYPHS = {
    "⎛": "M.707,0 C.5,.17,.306,.45,.306,1",
    "⎜": "M.306,0 L.306,1",
    "⎝": "M.306,0 C.306,.55,.5,.83,.707,1",
    "⎞": "M.293,0 C.5,.17,.694,.45,.694,1",
    "⎟": "M.694,0 L.694,1",
    "⎠": "M.694,0 C.694,.55,.5,.83,.293,1",
    "⎡": "M.772,.041 L.306,.041 L.306,1",
    "⎢": "M.306,0 L.306,1",
    "⎣": "M.306,0 L.306,.959 L.772,.959",
    "⎤": "M.228,.041 L.694,.041 L.694,1",
    "⎥": "M.694,0 L.694,1",
    "⎦": "M.694,0 L.694,.959 L.228,.959",
    "⎧": "M.5,1 L.5,.22 C.5,.1,.6,.037,.76,.037 L.987,.037",
    "⎨": "M.5,0 L.5,.2 C.5,.42,.35,.5,.04,.5 C.35,.5,.5,.58,.5,.8 L.5,1",
    "⎩": "M.5,0 L.5,.78 C.5,.9,.6,.963,.76,.963 L.987,.963",
    "⎪": "M.5,0 L.5,1",
    "⎫": "M.5,1 L.5,.22 C.5,.1,.4,.037,.24,.037 L.013,.037",
    "⎬": "M.5,0 L.5,.2 C.5,.42,.65,.5,.96,.5 C.65,.5,.5,.58,.5,.8 L.5,1",
    "⎭": "M.5,0 L.5,.78 C.5,.9,.4,.963,.24,.963 L.013,.963",
}

#: Where the minified addon's table of glyphs begins, and an entry of it that shows the
#: definition kind numbered 2 is still the one box drawing uses, a stroked path placed
#: on the pixel grid and clipped to the cell.
WEBGL_TABLE = "customGlyphDefinitions={"
WEBGL_LINE = '"│":{type:2,data:"M.5,0 L.5,1",strokeWidth:1}'

#: Pure-Python dependencies of the main-thread app: Textual and its dependencies. Sympy
#: must not be here; the main thread does no math, and the worker gets sympy from the
#: Pyodide distribution.
DEPENDENCIES = (
    "textual",
    "rich",
    "markdown-it-py",
    "mdit-py-plugins",
    "mdurl",
    "linkify-it-py",
    "uc-micro-py",
    "platformdirs",
    "pygments",
    "typing_extensions",
)

def main(arguments: list[str] | None = None) -> int:
    parsed = _command_line(arguments)
    output = Path(parsed.output).resolve()
    cache = Path(parsed.cache).resolve()
    pyodide = _pyodide(cache, parsed.version, parsed.channel, parsed.offline)
    terminal = _terminal(cache, parsed.offline)
    wheels = _wheels(cache, parsed.offline)

    _fresh(output)
    for name in RUNTIME:
        _copy(pyodide / name, output / "pyodide" / name)
    distributed = _distributed(pyodide)
    for name in distributed:
        _copy(pyodide / name, output / "pyodide" / name)
    for package, source in terminal:
        _copy(source, output / SERVED.get(package, "xterm") / source.name)
    _draw_delimiters(output / "xterm" / "addon-webgl.js")
    for source in wheels:
        _copy(source, output / "wheels" / source.name)
    for source in sorted((ROOT / "web").iterdir()):
        if source.is_file():
            _copy(source, output / source.name)

    package = [name for name in wheels if name.name.startswith("rederive-")]
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "pyodide": "pyodide/",
                "channel": parsed.channel,
                "version": parsed.version,
                # This package's version, from the wheel just built, for the loading
                # screen to show before Python is running.
                "rederive": package[0].name.split("-")[1] if package else "",
                # What each Pyodide instance loads: the page gets the app without math
                # packages, and the worker gets the engine and sympy.
                "page": [f"wheels/{name.name}" for name in wheels],
                "worker": [f"wheels/{name.name}" for name in package],
                "packages": list(DISTRIBUTED),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{output}: {_megabytes(output):.1f} MB", file=sys.stderr)
    return 0


def _command_line(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the web directory.")
    parser.add_argument("--output", default=str(ROOT / "build" / "web"))
    parser.add_argument("--cache", default=str(ROOT / "build" / "vendor"))
    parser.add_argument("--version", default=PYODIDE, help="which Pyodide to vendor")
    parser.add_argument("--channel", default="pyc", choices=("pyc", "full"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="build from what is cached already, fetching nothing",
    )
    return parser.parse_args(arguments)


# -- the pieces ---------------------------------------------------------------


def _pyodide(cache: Path, version: str, channel: str, offline: bool) -> Path:
    """Download and cache the runtime and the worker's packages.

    The runtime, including the lock file, is fetched first, since the lock file gives
    the wheel names.
    """
    directory = cache / f"pyodide-{version}-{channel}"
    directory.mkdir(parents=True, exist_ok=True)
    base = CDN.format(version=version, channel=channel)
    for name in RUNTIME:
        _fetch(base + name, directory / name, offline)
    for name in _distributed(directory):
        _fetch(base + name, directory / name, offline)
    return directory


def _distributed(directory: Path) -> list[str]:
    """Return the wheel file names of the packages the worker loads from Pyodide."""
    lock = json.loads((directory / "pyodide-lock.json").read_text())
    packages = lock["packages"]
    return [packages[name]["file_name"] for name in DISTRIBUTED]


def _terminal(cache: Path, offline: bool) -> list[tuple[str, Path]]:
    """Install the page's JavaScript with npm and return the files to bundle."""
    directory = cache / "npm"
    directory.mkdir(parents=True, exist_ok=True)
    if not offline:
        # `--legacy-peer-deps` because addon-canvas 0.7.0 declares a peer dependency on
        # xterm ^5, which npm rejects with xterm 6.0.0. The range is just stale: the
        # addon was tested on xterm 6 in both browsers.
        install = ["npm", "install", "--silent", "--no-package-lock"]
        _run([*install, "--legacy-peer-deps", *NPM], directory)
    found = []
    for package, files in BUNDLED.items():
        for name in files:
            path = directory / "node_modules" / Path(package) / name
            if not path.is_file():
                raise SystemExit(f"{path}: not installed - run without --offline")
            found.append((package, path))
    return found


def _draw_delimiters(path: Path) -> None:
    """Add `DELIMITER_GLYPHS` to the glyphs the WebGL addon at `path` draws itself."""
    bundle = path.read_text(encoding="utf-8")
    if bundle.count(WEBGL_TABLE) != 1 or WEBGL_LINE not in bundle:
        raise SystemExit(f"{path}: no glyph table like 0.20's to add delimiters to")
    entries = "".join(
        f"{json.dumps(piece)}:{{type:2,data:{json.dumps(shape)},strokeWidth:1}},"
        for piece, shape in DELIMITER_GLYPHS.items()
    )
    patched = bundle.replace(WEBGL_TABLE, WEBGL_TABLE + entries)
    path.write_text(patched, encoding="utf-8")


def _wheels(cache: Path, offline: bool) -> list[Path]:
    """Build this package's wheel and download the app's dependency wheels.

    Dependencies are pinned to the versions in this environment, so the browser runs
    the Textual the suite ran against rather than whatever PyPI resolves to today.

    This package is rebuilt every time, even with `--offline`, since it comes from the
    working tree and a stale wheel next to a fresh page would be confusing.
    """
    directory = cache / "wheels"
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("rederive-*.whl"):
        stale.unlink()
    _run(["uv", "build", "--wheel", "--out-dir", str(directory)], ROOT)
    if not offline:
        held = _versions()
        pinned = [f"{name}=={held[_normal(name)]}" for name in DEPENDENCIES]
        _run(
            [
                "uv",
                "run",
                "--with",
                "pip",
                "--",
                "python",
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--only-binary",
                ":all:",
                "--dest",
                str(directory),
                *pinned,
            ],
            ROOT,
        )
    found = sorted(directory.glob("*.whl"))
    if not found:
        raise SystemExit(f"{directory}: no wheels - run without --offline")
    return found


def _versions() -> dict[str, str]:
    """Return the installed package versions in the project's environment.

    Queried via `uv run`, since this script may run under any Python, and the
    project's environment is what the suite runs against.
    """
    program = (
        "import json;from importlib.metadata import distributions;"
        "print(json.dumps({d.metadata['Name']: d.version for d in distributions()}))"
    )

    answer = subprocess.run(
        ["uv", "run", "python", "-c", program],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {_normal(name): held for name, held in json.loads(answer.stdout).items()}


def _normal(name: str) -> str:
    """Normalize a package name, e.g. `Pygments` -> `pygments` and `typing_extensions`
    -> `typing-extensions`."""
    return name.lower().replace("_", "-")


# -- helpers -----------------------------------------------------------------


def _fetch(url: str, path: Path, offline: bool) -> None:
    """Download one file, unless it is already cached."""
    if path.is_file():
        return
    if offline:
        raise SystemExit(f"{path}: not cached - run without --offline")
    print(f"fetching {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as answer, open(path, "wb") as file:
        shutil.copyfileobj(answer, file)


def _run(command: list[str], where: Path) -> None:
    print(" ".join(command), file=sys.stderr)
    subprocess.run(command, cwd=where, check=True)


def _fresh(output: Path) -> None:
    """Empty the output directory so nothing stale is served."""
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _megabytes(directory: Path) -> float:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()) / 1e6


if __name__ == "__main__":
    sys.exit(main())
