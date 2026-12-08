"""The platform layer between the program and its environment.

Most platform services are tested where they are used: the memory gauge in
`test_memory.py`, the clipboard in `test_ui.py`, `--version` in `test_command_line.py`.
This file tests the layer itself: that implementations cover the protocols, that the
current environment can be switched, and storage, which no command uses yet and would
otherwise go untested against a real filesystem.
"""

import os
from pathlib import Path

import pytest

from rederive import platform
from rederive.platform.desktop import Desktop, DesktopStorage
from rederive.platform.web import Web, WebStorage


def _asked_of(protocol):
    """The public methods a protocol declares, which an implementation must provide."""
    return {
        name
        for name in vars(protocol)
        if not name.startswith("_") and callable(getattr(protocol, name))
    }


@pytest.mark.parametrize(
    ("protocol", "implementation"),
    [
        (platform.Platform, Desktop),
        (platform.Storage, DesktopStorage),
        (platform.Platform, Web),
        (platform.Storage, WebStorage),
    ],
    ids=lambda given: given.__name__,
)
def test_every_environment_answers_everything_the_protocol_asks(protocol, implementation):
    """Nothing type-checks this suite, so check method names directly.

    The web implementation is checked here rather than in the browser tests because
    this needs no browser: it only asks whether both environments provide the same
    calls.
    """
    assert _asked_of(protocol) <= _asked_of(implementation)


def test_the_environment_is_the_desktop_unless_something_says_otherwise():
    assert isinstance(platform.current(), Desktop)


def test_an_environment_that_says_what_it_is_gets_asked_instead():
    """A port installs its platform at boot, and that is all it takes."""

    class Elsewhere:
        def copy(self, text):
            pass

    somewhere = Elsewhere()
    platform.use(somewhere)
    try:
        assert platform.current() is somewhere
    finally:
        platform.use(None)
    assert isinstance(platform.current(), Desktop)


def test_a_file_reads_back_as_the_bytes_it_was_written_as(tmp_path):
    """Files are written as text but read back as bytes.

    Rederive writes UTF-8, but a file it reads may be in the original's code page 437,
    and only the caller knows enough to try both. Line endings are the system's, which
    on Windows matches what Derive files have always used.
    """
    storage = DesktopStorage()
    path = tmp_path / "sheet.mth"
    storage.write(path, "x^2 - 4\n")
    assert storage.read(path) == b"x^2 - 4" + os.linesep.encode()
    assert storage.exists(path)
    assert not storage.is_directory(path)
    assert storage.is_directory(tmp_path)


def test_a_directory_is_listed_in_order_and_one_that_is_not_there_is_empty(tmp_path):
    """File prompts complete from this, so an unreadable directory offers nothing."""
    storage = DesktopStorage()
    (tmp_path / "second.mth").write_text("")
    (tmp_path / "first.mth").write_text("")
    assert list(storage.names(tmp_path)) == ["first.mth", "second.mth"]
    assert list(storage.names(tmp_path / "nowhere")) == []


def test_a_held_file_reads_where_it_was_kept_without_being_written(tmp_path):
    """A download kept for the run reads as if it were in its directory.

    That is what lets a demonstration's `LOAD` find the utility file fetched with it.
    """
    storage = DesktopStorage()
    path = tmp_path / "Tensor.mth"
    assert storage.keep(path, b"F(x) := x^2\r\n")
    assert storage.read(path) == b"F(x) := x^2\r\n"
    assert storage.exists(path)
    assert list(storage.names(tmp_path)) == ["Tensor.mth"]
    assert list(tmp_path.iterdir()) == []
    # Text is held as UTF-8, as it would be written.
    storage.keep(path, "α\n")
    assert storage.read(path) == "α\n".encode()


def test_a_file_on_disk_comes_before_a_held_one_of_the_same_name(tmp_path):
    """The user's own file is the one meant, as a demo of the same name on disk is."""
    storage = DesktopStorage()
    path = tmp_path / "Tensor.mth"
    storage.keep(path, b"held")
    path.write_bytes(b"mine")
    assert storage.read(path) == b"mine"
    assert list(storage.names(tmp_path)) == ["Tensor.mth"]


def test_a_held_file_is_found_however_its_directory_is_named(tmp_path, monkeypatch):
    """Held under the working directory, it is there by a relative path too."""
    monkeypatch.chdir(tmp_path)
    storage = DesktopStorage()
    storage.keep(Path("Tensor.mth"), b"held")
    assert storage.read(tmp_path / "Tensor.mth") == b"held"
    assert list(storage.names(Path())) == ["Tensor.mth"]
    assert not storage.exists(tmp_path / "elsewhere" / "Tensor.mth")
