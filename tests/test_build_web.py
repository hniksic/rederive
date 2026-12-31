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


def test_browser_tracks_the_git_revision_even_at_the_same_version(builder, tmp_path):
    lock = tmp_path / "uv.lock"
    packages = """
[[package]]
name = "sympy"
version = "1.14.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "sympy"
version = "1.14.0+cython.1"
source = { git = "https://github.com/hniksic/sympy-cython.git#REVISION" }

[[package]]
name = "mpmath"
version = "1.3.0"
wheels = [{ url = "mpmath.whl", hash = "sha256:digest" }]
"""
    lock.write_text(packages.replace("REVISION", "a" * 40))
    first = builder._algebra_sources()
    assert first.sympy == "1.14.0+cython.1"
    lock.write_text(packages.replace("REVISION", "b" * 40))
    second = builder._algebra_sources()
    assert first.cache_key("314", "pyc") != second.cache_key("314", "pyc")


def test_worker_loads_local_wheels_by_name(builder, tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    sympy = "sympy-1.14.0+cython.1-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
    mpmath = "mpmath-1.3.0-cp314-none-any.whl"
    (wheels / sympy).write_bytes(b"compiled")
    (wheels / mpmath).write_bytes(b"locked")
    path = tmp_path / "pyodide-lock.json"
    info = {"python": "3.14.2", "abi_version": "2026_0", "arch": "wasm32"}
    packages = {"sympy": {"depends": ["mpmath"]}, "mpmath": {"version": "1.4.1"}}
    path.write_text(json.dumps({"info": info, "packages": packages}))
    pair = builder.Algebra("rev", "1.14.0+cython.1", "1.3.0", "url", "hash")
    builder._install_algebra(tmp_path, wheels, pair)
    installed = json.loads(path.read_text())["packages"]
    assert installed["sympy"]["depends"] == ["mpmath"]
    assert installed["mpmath"]["version"] == "1.3.0"
    for package, filename in [("sympy", sympy), ("mpmath", mpmath)]:
        assert installed[package]["file_name"] == filename
        digest = hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        assert installed[package]["sha256"] == digest

    info["abi_version"] = "2027_0"
    path.write_text(json.dumps({"info": info, "packages": packages}))
    with pytest.raises(SystemExit, match="incompatible"):
        builder._install_algebra(tmp_path, wheels, pair)
