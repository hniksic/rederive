# /// script
# requires-python = "==3.14.*"
# dependencies = ["pyodide-build==0.39.4", "pip"]
# ///
"""Cross-compile the locked SymPy and prepare the two wheels for Pyodide.

Run by build_web.py in an isolated Python matching the browser's bytecode.
The fork's build script pins the cross compiler, Pyodide SDK and GMP sources.
"""

import hashlib
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def build(revision: str, url: str, digest: str, channel: str, output: Path) -> None:
    with tempfile.TemporaryDirectory() as work:
        source = f"https://codeload.github.com/hniksic/sympy-cython/tar.gz/{revision}"
        with urllib.request.urlopen(source) as stream, tarfile.open(
            fileobj=stream, mode="r|gz"
        ) as archive:
            archive.extractall(work, filter="data")
        root = Path(work) / f"sympy-cython-{revision}"
        subprocess.run(["bash", "bin/build_pyodide.sh"], cwd=root, check=True)
        (sympy,) = (root / "dist").glob("sympy-*_wasm32.whl")

        mpmath = Path(work) / url.rsplit("/", 1)[1]
        with urllib.request.urlopen(url) as stream:
            data = stream.read()
        if "sha256:" + hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{url}: checksum differs from uv.lock")
        mpmath.write_bytes(data)

        # Match Pyodide's unvendored tests and uncompressed wheels. The web
        # server compresses the response, and the worker can unpack it directly.
        for wheel in (sympy, mpmath):
            with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(output / wheel.name, "w") as dst:
                for name in src.namelist():
                    if "/tests/" not in name:
                        dst.writestr(name, src.read(name))
        if channel == "pyc":
            subprocess.run(
                ["pyodide", "py-compile", "--compression-level", "0", str(output)],
                cwd=root,
                check=True,
            )


if __name__ == "__main__":
    build(*sys.argv[1:5], Path(sys.argv[5]))
