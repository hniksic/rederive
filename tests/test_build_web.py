"""Check the browser's choice of algebra packages without a cross compiler."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import build_web

    monkeypatch.setattr(build_web, "ROOT", tmp_path)
    return build_web


@pytest.fixture
def lock(tmp_path):
    path = tmp_path / "uv.lock"
    path.write_text(
        """
[[package]]
name = "sympy"
version = "1.14.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "sympy"
version = "1.14.0+cython.1"
source = { git = "https://github.com/hniksic/sympy-cython.git#SYMPY_REV" }

[[package]]
name = "mpmath"
version = "1.3.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "mpmath"
version = "1.3.0+cython.1"
source = { git = "https://github.com/hniksic/mpmath-cython.git#MPMATH_REV" }
"""
    )
    return path


@pytest.mark.parametrize("revision", ["SYMPY_REV", "MPMATH_REV"])
def test_cache_tracks_each_revision_at_the_same_version(builder, lock, revision):
    first = builder._algebra_sources()
    lock.write_text(lock.read_text().replace(revision, "NEW_REV"))
    second = builder._algebra_sources()
    assert first.cache_key("314", "pyc") != second.cache_key("314", "pyc")


def test_worker_loads_local_wheels_by_name(builder, tmp_path, lock):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    tag = "cp314-cp314-pyemscripten_2026_0_wasm32.whl"
    sympy = f"sympy-1.14.0+cython.1-{tag}"
    mpmath = f"mpmath-1.3.0+cython.1-{tag}"
    (wheels / sympy).write_bytes(b"compiled")
    (wheels / mpmath).write_bytes(b"locked")
    path = tmp_path / "pyodide-lock.json"
    info = {"python": "3.14.2", "abi_version": "2026_0", "arch": "wasm32"}
    packages = {"sympy": {"depends": ["mpmath"]}, "mpmath": {"version": "1.4.1"}}
    path.write_text(json.dumps({"info": info, "packages": packages}))
    pair = builder._algebra_sources()
    builder._install_algebra(tmp_path, wheels, pair)
    installed = json.loads(path.read_text())["packages"]
    assert installed["sympy"]["depends"] == ["mpmath"]
    assert installed["sympy"]["version"] == "1.14.0+cython.1"
    assert installed["mpmath"]["version"] == "1.3.0+cython.1"
    for package, filename in [("sympy", sympy), ("mpmath", mpmath)]:
        assert installed[package]["file_name"] == filename
        digest = hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        assert installed[package]["sha256"] == digest

        wrong_abi = wheels / filename.replace("2026_0", "2027_0")
        (wheels / filename).rename(wrong_abi)
        with pytest.raises(SystemExit, match="incompatible"):
            builder._install_algebra(tmp_path, wheels, pair)
        wrong_abi.rename(wheels / filename)
