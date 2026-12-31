#!/usr/bin/env python3
"""Assemble the web build: a directory a static file server can serve as is.

    uv run python tools/build_web.py                 # into build/web
    uv run python tools/build_web.py --output DIR
    uv run python tools/build_web.py --offline       # from what is already cached

Contents and their sources:

* the Pyodide runtime, numpy and scipy from the CDN's precompiled `pyc` channel;
* SymPy built from the same commit as the desktop and mpmath from uv.lock.
  A cold build needs Linux with Node.js 24, a C compiler, Make, curl and tar;
* xterm.js with its fit, unicode11, WebGL and canvas addons, uPlot, three.js and the
  DejaVu Sans Mono font, from npm, with the WebGL addon taught to draw the pieces of
  tall delimiters;
* this package, built with `uv build`, and the pure-Python wheels it and Textual
  depend on, at the versions in the working environment, so the page runs what the
  test suite ran against;
* `web/`, the page itself.

**Nothing is fetched at run time.** Every URL the page uses is inside the output
directory, so the build works offline, behind a proxy, and on a restricted static host.

The output is about 126 MB, almost all of it the scipy and sympy wheels, numpy
and the stdlib (three.js, the largest JavaScript piece, is 0.8 MB).
`python -m http.server` doesn't compress, which is fine for local testing; GitHub Pages
does.

No special headers are needed. Without `SharedArrayBuffer` or `setInterruptBuffer`,
there's no need for COOP or COEP; abort works by terminating the worker.

The `pyc` channel saves compiling Python sources at startup and after Esc restarts
the worker. `--channel full` is for a Pyodide release without a precompiled build.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from typing import NamedTuple

from rederive.display.glyphs import SHAPES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: Pinned Pyodide version. Releases before 314 ship sympy 1.13.3, below this package's
#: minimum, and untested releases shouldn't reach users.
PYODIDE = "314.0.8"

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

#: The worker gets NumPy and SciPy from the CDN and the algebra packages from
#: the project's lock. All four load together through Pyodide's package loader.
DISTRIBUTED = ("numpy", "scipy")
ALGEBRA = ("sympy", "mpmath")
BUILDER = HERE / "build_web_sympy.py"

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
    "@xterm/xterm@6.1.0-beta.340",
    "@xterm/addon-fit@0.12.0-beta.336",
    "@xterm/addon-unicode11@0.10.0-beta.334",
    "@xterm/addon-webgl@0.20.0-beta.333",
    "@xterm/addon-canvas@^0.7.0",
    "uplot@^1.6.32",
    "three@^0.185.0",
    "@fontsource/dejavu-mono@6.0.1",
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

#: The pieces of tall parentheses, brackets and braces, U+239B to U+23AD, which the
#: WebGL renderer is taught to draw itself, the way it draws box drawing. Taken from the
#: font, the pieces don't join: the renderer makes a glyph's partly covered pixels
#: opaque, so where two pieces overlap at a row boundary, the later row paints its faint
#: edge over the earlier row's stroke and leaves a seam. Drawn to the cell, they meet
#: exactly. xterm.js has no way to add glyphs from outside, so they are spliced into the
#: addon's own table; the canvas renderer, the fallback, still takes them from the font.
DELIMITER_GLYPHS = {
    piece: shape for piece, shape in SHAPES.items() if "\u239b" <= piece <= "\u23ad"
}

#: Where the minified addon's table of glyphs begins, and an entry of it that shows the
#: definition kind numbered 2 is still the one box drawing uses, a stroked path placed
#: on the pixel grid and clipped to the cell.
WEBGL_TABLE = "customGlyphDefinitions={"
WEBGL_LINE = '"│":{type:2,data:"M.5,0 L.5,1",strokeWidth:1}'

#: Pure-Python dependencies of the main-thread app. Only the worker loads SymPy.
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
    algebra = _algebra_sources()
    key = algebra.cache_key(parsed.version, parsed.channel)
    if parsed.sympy_cache_key:
        print(key)
        return 0
    pyodide = _pyodide(cache, parsed.version, parsed.channel, parsed.offline)
    directory = cache / "algebra" / key
    _algebra_wheels(directory, algebra, parsed.channel, parsed.offline)
    terminal = _terminal(cache, parsed.offline)
    wheels = _wheels(cache, parsed.offline)

    _fresh(output)
    for name in RUNTIME:
        _copy(pyodide / name, output / "pyodide" / name)
    for name in _distributed(pyodide):
        _copy(pyodide / name, output / "pyodide" / name)
    _install_algebra(output / "pyodide", directory, algebra)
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
                "packages": list(ALGEBRA + DISTRIBUTED),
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
    parser.add_argument(
        "--sympy-cache-key", action="store_true", help="print the CI cache key and exit"
    )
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


class Algebra(NamedTuple):
    revision: str
    sympy: str
    mpmath: str
    url: str
    checksum: str

    def cache_key(self, version: str, channel: str) -> str:
        # The script pins Python and pyodide-build. The fork pins the SDK and GMP.
        recipe = hashlib.sha256(BUILDER.read_bytes() + self.checksum.encode())
        return f"{version}-{channel}-{self.revision}-{recipe.hexdigest()}"


def _algebra_sources() -> Algebra:
    """Use the Git entry even when the lock also lists stock SymPy."""
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    sympy = next(
        (p for p in packages if p["name"] == "sympy" and "git" in p["source"]), None
    )
    if sympy is None:
        raise SystemExit(
            "Missing SymPy Git revision in uv.lock. Restore the committed lock."
        )
    revision = sympy["source"]["git"].split("#")[1]
    mpmath = next(p for p in packages if p["name"] == "mpmath")
    (wheel,) = mpmath["wheels"]
    return Algebra(
        revision, sympy["version"], mpmath["version"], wheel["url"], wheel["hash"]
    )


def _algebra_wheels(
    directory: Path, source: Algebra, channel: str, offline: bool
) -> None:
    if directory.exists():
        return
    if offline:
        raise SystemExit(f"{directory}: not cached - run without --offline")
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Cache only a complete pair. An interrupted cross-build must not leave
    # a cache hit on the next attempt.
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        command = ["uv", "run", "--script", str(BUILDER)]
        inputs = [source.revision, source.url, source.checksum, channel]
        _run([*command, *inputs, temp], ROOT)
        Path(temp).rename(directory)


def _install_algebra(target: Path, wheels: Path, algebra: Algebra) -> None:
    """Replace the two entries in the site's copy of the Pyodide lock."""
    path = target / "pyodide-lock.json"
    lock = json.loads(path.read_text())
    info = lock["info"]
    python = "cp" + "".join(info["python"].split(".")[:2])
    platform = f"pyemscripten_{info['abi_version']}_{info['arch']}"
    for name, version in zip(ALGEBRA, (algebra.sympy, algebra.mpmath)):
        (source,) = wheels.glob(f"{name}-*.whl")
        if source.name.split("-")[1] != version:
            raise SystemExit(f"{source.name}: expected version {version}")
        if name == "sympy" and not source.name.endswith(
            f"-{python}-{python}-{platform}.whl"
        ):
            raise SystemExit(f"{source.name}: incompatible with {python} on {platform}")
        _copy(source, target / source.name)
        lock["packages"][name].update(
            file_name=source.name,
            version=version,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            unvendored_tests=True,
        )
    path.write_text(json.dumps(lock))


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
        pinned = [
            f"{name}=={importlib.metadata.version(name)}" for name in DEPENDENCIES
        ]
        _run(
            [
                "uv",
                "run",
                "--no-project",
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
