"""Release retries must preserve working downloads and newer deployments."""

import hashlib
import io
import sys
from pathlib import Path
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def publish(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import publish

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(publish, "subprocess", Mock())
    return publish


def test_resume_windows_upload(publish, monkeypatch):
    # The binary made it, the zip upload failed partway and the installer never ran.
    assets = [
        {"name": "rederive-windows-x86_64.exe", "state": "uploaded"},
        {"name": "rederive-windows-x86_64.zip", "state": "starter"},
    ]
    monkeypatch.setattr(publish, "release", lambda ref: {"assets": assets})
    monkeypatch.setenv("GITHUB_REF_NAME", "v2.6.10")
    monkeypatch.setattr(sys, "argv", ["publish.py", "upload", "windows-x86_64"])
    publish.main()
    command = ["gh", "release", "upload", "v2.6.10"]
    archive = str(Path("dist/rederive-windows-x86_64.zip"))
    setup = str(Path("dist/rederive-setup.exe"))
    assert publish.subprocess.run.call_args_list == [
        call([*command, archive, "--clobber"], check=True),
        call([*command, setup], check=True),
    ]


def uploaded(data: bytes):
    return {"state": "uploaded", "digest": "sha256:" + hashlib.sha256(data).hexdigest()}


@pytest.fixture
def downloads():
    Path("packaging").mkdir()
    Path("packaging/install.sh").write_bytes(b"install.sh")
    names = [
        "rederive-linux-x86_64", "rederive-linux-x86_64.tar.gz",
        "rederive-macos-arm64", "rederive-macos-arm64.tar.gz",
        "rederive-windows-x86_64.exe", "rederive-windows-x86_64.zip", "rederive-setup.exe",
    ]
    return {name: uploaded(name.encode()) for name in names}


def test_complete_downloads_then_retry_after_newer_release(publish, downloads):
    publish.subprocess.check_output.return_value = b'{"tag_name":"v2.6.9"}'
    publish.finish("v2.6.10", downloads)
    sums = Path("SHA256SUMS").read_bytes()
    expected = set(downloads) | {"install.sh"}
    assert set(sums.splitlines()) == {
        hashlib.sha256(name.encode()).hexdigest().encode() + b"  " + name.encode()
        for name in expected
    }
    command = ["gh", "release", "upload", "v2.6.10"]
    assert publish.subprocess.run.call_args_list == [
        call([*command, str(Path("packaging/install.sh"))], check=True),
        call([*command, "SHA256SUMS"], check=True),
        call(["gh", "release", "edit", "v2.6.10", "--latest"], check=True),
    ]

    for name, data in [("install.sh", b"install.sh"), ("SHA256SUMS", sums)]:
        downloads[name] = uploaded(data)
    publish.subprocess.reset_mock()
    publish.subprocess.check_output.return_value = b'{"tag_name":"v2.7.0"}'
    publish.finish("v2.6.10", downloads)
    publish.subprocess.run.assert_not_called()


@pytest.mark.parametrize("asset", [None, {"state": "uploaded", "digest": None}])
def test_incomplete_downloads_cannot_be_latest(publish, downloads, asset):
    downloads["rederive-macos-arm64"] = asset
    with pytest.raises(SystemExit, match="rederive-macos-arm64"):
        publish.finish("v2.6.10", downloads)
    publish.subprocess.run.assert_not_called()


def test_stale_checksums_cannot_be_latest(publish, downloads):
    downloads["SHA256SUMS"] = uploaded(b"stale")
    with pytest.raises(SystemExit, match="SHA256SUMS"):
        publish.finish("v2.6.10", downloads)
    publish.subprocess.check_output.assert_not_called()


@pytest.mark.parametrize(
    "candidate, expected", [("2.6.9", "false"), ("2.6.10", "true"), ("2.6.11", "true")]
)
def test_web_retry_checks_the_live_version(publish, monkeypatch, candidate, expected):
    def manifest(url, timeout):
        return io.BytesIO(b'{"rederive": "2.6.10"}')

    monkeypatch.setattr(publish, "urlopen", manifest)
    monkeypatch.setenv("GITHUB_RUN_ID", "45")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("GITHUB_OUTPUT", "output")
    publish.web("https://example.org", candidate)
    assert Path("output").read_text() == f"publish={expected}\n"
