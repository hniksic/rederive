# /// script
# requires-python = "==3.14.*"
# dependencies = ["pyodide-build==0.39.4", "pip"]
# ///
"""Cross-compile the locked SymPy and mpmath for Pyodide.

Run by build_web.py in an isolated Python matching the browser's bytecode.
The forks' build scripts pin the cross compiler, Pyodide SDK and native libraries.
"""

import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def build_wheel(work: Path, name: str, revision: str) -> Path:
    source = f"https://codeload.github.com/hniksic/{name}-cython/tar.gz/{revision}"
    with urllib.request.urlopen(source) as stream, tarfile.open(
        fileobj=stream, mode="r|gz"
    ) as archive:
        archive.extractall(work, filter="data")
    root = work / f"{name}-cython-{revision}"
    subprocess.run(["bash", "bin/build_pyodide.sh"], cwd=root, check=True)
    (wheel,) = (root / "dist").rglob(f"{name}-*_wasm32.whl")
    return wheel


def build(sympy: str, mpmath: str, channel: str, output: Path) -> None:
    with tempfile.TemporaryDirectory() as work:
        for name, revision in (("sympy", sympy), ("mpmath", mpmath)):
            wheel = build_wheel(Path(work), name, revision)
            # Match Pyodide's unvendored tests and uncompressed wheels. The server
            # compresses the response, and the worker can unpack it directly.
            with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(output / wheel.name, "w") as dst:
                for member in src.namelist():
                    if "/tests/" not in member:
                        dst.writestr(member, src.read(member))
        if channel == "pyc":
            subprocess.run(
                ["pyodide", "py-compile", "--compression-level", "0", str(output)],
                cwd=work,
                check=True,
            )


if __name__ == "__main__":
    build(*sys.argv[1:4], Path(sys.argv[4]))
