"""Download the original's demonstrations on the desktop.

The counterpart of `web/demos.js`. A file of Derive 6's is cut out of Derive 6.1's
installer: only its own bytes are requested, then inflated and checked against its CRC,
and the same for each file it loads. Failing that, and for a gallery of Derive's own,
the DOS copy is fetched: all of its URLs are queried at once and the most preferred
answer taken, falling back to the whole diskette image when the archive's extractor is
down. Unlike the browser, the desktop needs no CORS relay and no handwritten zip reader;
it fetches the range or the image directly and opens the image with `zipfile`.

This only runs when a demonstration is requested and not already on disk.

Requests run at once so a failed source doesn't add its wait to the next one's, and
they run in daemon threads with timeouts so a stalled source can't block quitting
either.
"""

from __future__ import annotations

import queue
import threading
import zipfile
import zlib
from collections.abc import Callable
from io import BytesIO
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rederive.model.demos import DEMOS, IMAGE, INSTALLER, Demo, Piece

__all__ = ["fetched"]

#: Timeout for one request: long enough for a slow server, short enough that a dead one
#: is detected while the user is still waiting.
TIMEOUT = 10.0

#: Size limits for a DOS file, for a file cut out of the installer and for the diskette
#: image. The DOS files are a few kilobytes and the diskette about 300 KB, so anything
#: larger is not what we asked for. A file of the installer is checked against its CRC,
#: so its limit only bounds what a wrong answer can inflate to; the largest is a
#: worksheet of 587 KB.
LARGEST_FILE = 65536
LARGEST_PIECE = 1024 * 1024
LARGEST_IMAGE = 4 * 1024 * 1024

#: How an HTML error page starts. Some hosts serve error pages with status 200, so the
#: status alone can't be trusted.
HTML = b"<"

#: The status of a response holding only the range asked for.
PARTIAL = 206

NOT_A_FILE = "what came back was not a file of the original"

#: Said when the installer is sent whole rather than the part of it asked for. Reading
#: it would mean 7.5 MB for a few thousand bytes.
NOT_A_PART = "the archive would not send part of the installer"


def fetched(demo: Demo, keep: Callable[[str, bytes], None] | None = None) -> bytes:
    """Return the contents of `demo`. Raises OSError if no source works.

    A file of Derive 6's comes out of its installer, with the files it loads, which are
    passed to `keep`. If that fails, or for a gallery of Derive's own, the DOS file is
    extracted server-side by the archive. When that fails too (it fails for all URLs at
    once, being the same service), the whole diskette is downloaded and unpacked here.
    Since the galleries then come for free, they are passed to `keep` so they never need
    to be fetched again. A file only in the installer has no other source.
    """
    refused: OSError | None = None
    if demo.piece is not None:
        try:
            found = _cut(demo.piece)
            companions = [(other.file, _cut(other.piece)) for other in demo.companions]
        except OSError as trouble:
            refused = trouble
        else:
            if keep is not None:
                for file, data in companions:
                    keep(file, data)
            return found
        if not demo.urls:
            raise refused
    try:
        return _preferred(demo.urls)
    except OSError as trouble:
        refused = refused or trouble
    try:
        return _unpacked(demo, keep)
    except OSError:
        # Report the first source's error: it is the one expected to work.
        raise refused from None


def _cut(piece: Piece) -> bytes:
    """Return the file at `piece` in Derive 6.1's installer.

    Only the piece's own bytes are requested, and what comes back is checked against
    its CRC, so a wrong answer is never taken for the file.
    """
    last = piece.start + piece.length - 1
    request = Request(INSTALLER, headers={"Range": f"bytes={piece.start}-{last}"})
    with _opened(request) as answer:
        if answer.status != PARTIAL:
            raise OSError(NOT_A_PART)
        raw: bytes = answer.read(piece.length + 1)
    return _inflated(raw, piece)


def _opened(request: Request | str) -> Any:
    """`urlopen(request)`, with a refusal said in words fit for the message line.

    urllib's own are `HTTP Error 503: Service Unavailable` and `<urlopen error [Errno
    -2] Name or service not known>`; a page says what the server said in the same
    words as these.
    """
    try:
        return urlopen(request, timeout=TIMEOUT)
    except HTTPError as refused:
        raise OSError(f"the server said {refused.code}") from None
    except URLError as unreached:
        raise OSError(f"the server could not be reached ({unreached.reason})") from None


def _inflated(raw: bytes, piece: Piece) -> bytes:
    """Return the file compressed in `raw`, if it is the one `piece` describes."""
    inflater = zlib.decompressobj(-zlib.MAX_WBITS)
    try:
        file = inflater.decompress(raw, LARGEST_PIECE + 1)
    except zlib.error:
        raise OSError(NOT_A_FILE) from None
    whole = inflater.eof and not inflater.unused_data
    if not whole or len(file) > LARGEST_PIECE or zlib.crc32(file) != piece.crc:
        raise OSError(NOT_A_FILE)
    return file


def _preferred(urls: tuple[str, ...]) -> bytes:
    """Return the answer of the first of `urls` that succeeds, or raise the first error.

    The order of `urls` decides which answer is used, not the order the answers arrive
    in. They are all queried in parallel, so by the time one has failed the next has
    usually answered. Threads whose answers aren't needed finish into queues nobody
    reads.
    """
    answers: list[queue.Queue[tuple[bytes | None, OSError | None]]] = []
    for url in urls:
        answer: queue.Queue[tuple[bytes | None, OSError | None]] = queue.Queue()
        thread = threading.Thread(target=_answering, args=(url, answer), daemon=True)
        thread.start()
        answers.append(answer)
    refused: OSError | None = None
    for answer in answers:
        got, trouble = answer.get()
        if got is not None:
            return got
        assert trouble is not None
        refused = refused or trouble
    assert refused is not None
    raise refused


def _answering(url: str, answers: queue.Queue) -> None:
    """Fetch `url` and put the result or the error into `answers`."""
    try:
        answers.put((_got(url, LARGEST_FILE), None))
    except OSError as trouble:
        answers.put((None, trouble))


def _got(url: str, largest: int) -> bytes:
    """Return the contents of `url`, if they look like one of the original's files.

    Reads at most one byte past `largest`, so an oversized response is rejected
    without downloading it in full.
    """
    with _opened(url) as answer:
        raw: bytes = answer.read(largest + 1)
    if not raw or len(raw) > largest or raw.startswith(HTML):
        raise OSError(NOT_A_FILE)
    return raw


def _unpacked(demo: Demo, keep: Callable[[str, bytes], None] | None) -> bytes:
    """Extract `demo` from the whole diskette, passing the galleries to `keep`.

    The other scripts are not kept, since their own source is the installer, which may
    well answer next time.
    """
    raw = _got(IMAGE, LARGEST_IMAGE)
    try:
        image = zipfile.ZipFile(BytesIO(raw))
        found = {name.rpartition("/")[2].upper(): name for name in image.namelist()}
        assert demo.dos is not None
        wanted = found.get(demo.dos.upper())
        if wanted is None:
            raise OSError(f"the diskette has no {demo.dos}")
        if keep is not None:
            for other in DEMOS:
                if other.dos is None or other.piece is not None or other == demo:
                    continue
                inside = found.get(other.dos.upper())
                if inside is not None:
                    keep(other.file, image.read(inside))
        return image.read(wanted)
    except (zipfile.BadZipFile, EOFError, ValueError) as trouble:
        # A broken zip means a failed download, so report it as OSError like the rest.
        raise OSError(f"the diskette could not be opened: {trouble}") from None
