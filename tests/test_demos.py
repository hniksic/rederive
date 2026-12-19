"""The original's demonstrations: the catalog, and the page code that fetches them.

The catalog lists the files, in four groups, and where to download them. It lives in
Python because the keyboard menus and the page's menu need the same files. The tests
check that each kind of file is flagged correctly and that every entry can be had from
where it is said to be.

The page side covers what happens once a file has arrived: it is stored in the page's
storage under its original name, a worksheet as its bytes, and the app is told to run
it, the catalogue saying what a step of it does. The browser parts (menu, download,
fallback relay) are `web/demos.js` and are not tested here. The app is faked only as
deep as this code touches it; running a demonstration is tested with a real app in
`test_transfer` and `test_plot`.

Further sections cover `Transfer Demo` in a page, which has to download through the
page because a tab has no sockets, and the desktop's download paths, with `urlopen`
answered from a table.
"""

import dataclasses
import itertools
import re
import time
import zipfile
import zlib
from functools import partial
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from dfwsheet import Sheet, rtf
from fakepage import FakeTab, browser, jsnull

from rederive import fetch, platform
from rederive.model import demos as catalogue
from rederive.model import dfw, worksheet
from rederive.model.demonstration import Action, Computed, script
from rederive.model.demos import Companion, Piece
from rederive.platform.web import Web
from rederive.web.demos import Demos

SCRIPT = b"; adds two numbers\r\n2 + 3\r\n\x1a"
GALLERY = b'"A spike:"\r\n\r\n2*SIN(LN(ABS(x)))\r\n\x1a'


# -- the catalogue ------------------------------------------------------------


def test_every_demonstration_is_named_by_the_file_it_is():
    """A demonstration is named by its file name, since that is what it is saved as."""
    assert catalogue.named("Algebra.dmo").title == "Algebra"
    assert catalogue.named("algebra.dmo") is None
    # The DOS name says where to download it from, not what it is called.
    assert catalogue.named("ALGEBRA.DMO") is None
    assert catalogue.named("NOTHING.DMO") is None


def test_the_galleries_are_the_files_whose_steps_are_drawn():
    drawn = [demo.file for demo in catalogue.DEMOS if demo.plotting]
    assert drawn == [
        "PLOT2D.MTH",
        "PLOTPARA.MTH",
        "PLOT3D.MTH",
        "2D-plotPatterns.dfw",
        "BodyscanPlots.dfw",
        "UniformPolyhedra.dfw",
        "VennDiagrams.dfw",
    ]
    # The extension agrees with the flag: a gallery's steps are read as worksheet
    # lines, not as a script's.
    for demo in catalogue.DEMOS:
        if demo.group is catalogue.WORKSHEETS or demo.picks:
            expected = worksheet.DFW_SUFFIX
        else:
            expected = worksheet.SUFFIX if demo.plotting else worksheet.DEMO_SUFFIX
        assert demo.file.lower().endswith(expected)


def test_every_dos_demonstration_can_be_had_from_every_dos_source():
    for demo in catalogue.DEMOS:
        if demo.dos is None:
            assert demo.urls == ()
            continue
        assert len(demo.urls) == len(catalogue.SOURCES)
        for url in demo.urls:
            assert url.startswith("https://")
            assert url.endswith(demo.dos)


def test_a_gallery_picked_from_a_worksheet_captions_each_plot_and_opens_with_a_note():
    """The note says what the gallery is about; the worksheet's own text, written for
    Derive's menus, isn't shown."""
    picked = [demo for demo in catalogue.DEMOS if demo.picks]
    assert [demo.file for demo in picked] == [
        "2D-plotPatterns.dfw",
        "BodyscanPlots.dfw",
        "UniformPolyhedra.dfw",
        "VennDiagrams.dfw",
    ]
    for demo in picked:
        assert demo.group is catalogue.PLOTS
        assert demo.plotting
        numbers = [pick.number for pick in demo.picks]
        assert len(set(numbers)) == len(numbers)
        assert all(pick.caption for pick in demo.picks)
        assert demo.picks[0].note


def test_the_klein_bottle_follows_the_mobius_strip_each_seen_from_its_own_side():
    """As the worksheet orders them. Its own camera is what makes the bottle read as one:
    the window's opens looking nearly along its length, at a plain tube, and the
    worksheet tells its reader to turn the plot."""
    bodies = catalogue.named("BodyscanPlots.dfw")
    assert bodies is not None
    numbers = [pick.number for pick in bodies.picks]
    at = numbers.index(53)
    assert numbers[at : at + 3] == [53, 55, 56]
    solid, through = bodies.picks[at + 1 : at + 3]
    assert solid.camera is not None and through.camera is not None
    # A camera stands where a window's can, keeping the window's distance unless it
    # says.
    for demo in catalogue.DEMOS:
        for pick in demo.picks:
            if pick.camera is not None:
                assert -90.0 <= pick.camera.elevation <= 90.0
                assert pick.camera.distance >= 0.0


def test_the_venn_diagrams_shade_each_set_over_the_whole_of_the_circles():
    """A shaded region alone says nothing of which sets it is made of, so each is drawn
    over the three circles, and the circles in a frame that holds them, since the
    default framing cuts them at the top and bottom."""
    venn = catalogue.named("VennDiagrams.dfw")
    assert venn is not None
    numbers = [pick.number for pick in venn.picks]
    at = numbers.index(2)
    circles, regions = venn.picks[: at + 1], venn.picks[at + 1 :]
    assert regions and all(pick.over for pick in regions)
    assert not any(pick.over for pick in circles)
    # Every circle reaches √6 from its center, at (±3/2, -1) and (0, 3/2).
    reach = 6**0.5
    for pick in circles:
        frame = pick.frame
        assert frame is not None
        assert frame.left <= -1.5 - reach and frame.right >= 1.5 + reach
        assert frame.bottom <= -1 - reach and frame.top >= 1.5 + reach


def test_the_scripts_are_derive_6s_and_its_own_galleries_only_on_dos():
    """Derive 6.1's installer holds every script and worksheet, but none of the
    galleries Derive shipped."""
    for demo in catalogue.DEMOS:
        assert (demo.piece is None) == (demo.plotting and not demo.picks)
    # The pieces are distinct streams, one after another in the installer, the files
    # the scripts load among them.
    pieces = {demo.piece for demo in catalogue.DEMOS if demo.piece is not None}
    pieces.update(
        companion.piece for demo in catalogue.DEMOS for companion in demo.companions
    )
    ordered = sorted(pieces, key=lambda piece: piece.start)
    for before, after in itertools.pairwise(ordered):
        # Each stream is followed by its four-byte CRC.
        assert before.start + before.length + 4 <= after.start


def test_the_groups_are_listed_in_the_menus_order():
    """Derive's own scripts, its galleries, then what its users contributed: scripts,
    then worksheets."""
    assert [demo.group.word for demo in catalogue.DEMOS] == (
        ["Derive"] * 6 + ["Plots"] * 7 + ["Contributed"] * 6 + ["Worksheets"] * 4
    )
    assert tuple(dict.fromkeys(demo.group for demo in catalogue.DEMOS)) == (
        catalogue.GROUPS
    )
    for group in catalogue.GROUPS:
        assert catalogue.grouped(group) == tuple(
            demo for demo in catalogue.DEMOS if demo.group is group
        )


def test_a_contributed_script_brings_the_file_it_loads_and_has_no_dos_copy():
    for demo in catalogue.grouped(catalogue.CONTRIBUTED):
        assert demo.dos is None
        assert demo.file.endswith(worksheet.DEMO_SUFFIX)
        assert demo.companions
        for companion in demo.companions:
            assert companion.file.endswith(worksheet.SUFFIX)
            assert catalogue.companion_named(companion.file) == companion
    # Both tensor demonstrations load the same file.
    first, second = (catalogue.named(f"TensorAlgebra{n}.dmo") for n in (1, 2))
    assert first.companions == second.companions
    assert catalogue.companion_named("Tensor.mth") is None


def test_a_worksheet_brings_nothing_with_it_and_has_no_dos_copy():
    """Its definitions are in its state block."""
    for demo in catalogue.grouped(catalogue.WORKSHEETS):
        assert demo.file.endswith(worksheet.DFW_SUFFIX)
        assert demo.dos is None
        assert demo.companions == ()
        assert demo.piece is not None


def test_a_worksheet_that_leaves_computing_to_its_reader_is_approximated():
    """It says to approximate and has no saved answers to recompute."""
    approximated = [demo.file for demo in catalogue.DEMOS if demo.approximate]
    assert approximated == ["SolvePlus.dfw"]


def test_the_message_line_names_a_demonstration_and_where_it_is_from():
    assert catalogue.named("Calculus.dmo").about == (
        "Calculus, one of Derive's own demonstrations"
    )
    assert catalogue.named("2D-plotPatterns.dfw").about == (
        "Tiling patterns, a plot gallery"
    )
    assert catalogue.named("ProbabilityDistributions.dfw").about == (
        "F, t and chi-square distributions, a worksheet from Derive's users"
    )


# -- what the two sides promise each other ------------------------------------


def test_the_page_module_exports_everything_python_calls_on_it():
    """The fake page accepts any call, so the real module's exports must be checked.

    Python calls into the `demos.js` module by name. A missing export would go unnoticed
    by tests using the fake page, and in a browser would raise with the demonstration
    half started.
    """
    source = (Path(__file__).resolve().parents[1] / "web" / "demos.js").read_text()
    pattern = r"^export (?:async\s+)?(?:function\s+(\w+)|\{([^}]*)\})"
    exported = set()
    for name, group in re.findall(pattern, source, re.M):
        exported.update([name] if name else (word.strip() for word in group.split(",")))
    # `wire` is used by the page itself; the other three are called from Python.
    assert {"wire", "attend", "said", "brought"} <= exported


def test_the_page_has_a_menu_for_each_kind_of_demonstration():
    """`demos.js` lists a demonstration on the menu of its kind, so one whose kind has no
    menu in the markup would be listed nowhere."""
    markup = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text()
    assert sorted(re.findall(r'data-demos="(\w+)"', markup)) == ["algebra", "plots"]


# -- the page's menu ----------------------------------------------------------


@pytest.fixture
def page():
    return FakeTab()


class FakeApp:
    """The app as the menu sees it: whether it is running, and a way to hand it a file.

    The menu enters the app through `call_next`, since a click arrives on a DOM callback
    and the screen belongs to the event loop. Here it runs the call immediately, which
    keeps the tests simple; with `deferring` it queues the call instead, for the test
    about the handoff itself.
    """

    def __init__(self, running=True, deferring=False):
        self.is_running = running
        self.deferring = deferring
        self.demonstrated = []
        self.waiting = []

    def call_next(self, call, *arguments):
        waiting = partial(call, *arguments)
        if self.deferring:
            self.waiting.append(waiting)
            return
        waiting()

    def pump(self):
        """Run the queued calls, as the loop would."""
        waiting, self.waiting = self.waiting, []
        for call in waiting:
            call()

    def present(self, demo, contents=None):
        self.demonstrated.append((demo.file, demo.plotting))


def stored(name, action=Action.SIMPLIFY):
    """The moves of the demonstration stored under `name`."""
    return script(worksheet.text_of(Path(name)), action)


@pytest.fixture
def app():
    return FakeApp()


@pytest.fixture(autouse=True)
def environment(page):
    browser()
    platform.use(Web(page))
    yield
    platform.use(None)


@pytest.fixture
def demos(page, app):
    made = Demos(page, app, platform.current().storage())
    made.attend()
    return made


def chose(page, name, data=None):
    """Choose a demonstration in the menu, calling the handler JS calls."""
    page.handlers["chose"](name, data)


def kept(page, name):
    return page.handlers["kept"](name)


def keep(page, name, data):
    page.handlers["keep"](name, data)


def test_the_page_is_handed_the_menu_it_is_to_build(demos, page):
    offered = page.handlers["demos"]
    assert [entry["title"] for entry in offered] == [
        demo.title for demo in catalogue.DEMOS
    ]
    # Each entry carries where it is: Python decides that, but only the page can fetch
    # it.
    first = catalogue.DEMOS[0]
    assert offered[0]["urls"] == list(first.urls)
    assert offered[0]["dos"] == first.dos
    assert offered[0]["piece"] == dataclasses.asdict(first.piece)
    assert offered[0]["companions"] == []
    gallery = catalogue.DEMOS.index(catalogue.named("PLOT2D.MTH"))
    assert offered[gallery]["piece"] is None
    # A contributed one carries the files it loads, and no DOS name.
    tensors = catalogue.DEMOS.index(catalogue.named("TensorAlgebra1.dmo"))
    assert offered[tensors]["dos"] is None
    assert offered[tensors]["companions"] == [
        dataclasses.asdict(companion) for companion in catalogue.DEMOS[tensors].companions
    ]
    # Entries carry their group's heading, in the menu's order.
    assert list(dict.fromkeys(entry["group"] for entry in offered)) == [
        "Demonstrations",
        "Plot galleries",
        "From Derive's users",
        "Worksheets",
    ]
    assert offered[tensors]["note"] == (
        "TensorAlgebra1.dmo, a demonstration from Derive's users"
    )
    # The ones that draw are told apart, for the menu of their own: the plot galleries.
    assert {entry["group"] for entry in offered if entry["plotting"]} == {
        "Plot galleries"
    }
    assert "Plot galleries" not in {
        entry["group"] for entry in offered if not entry["plotting"]
    }


def test_the_app_is_entered_through_its_loop_and_not_from_the_click(page):
    """A click arrives on a DOM callback, but the screen belongs to the event loop.

    Started directly from the callback, a demonstration would run but never be drawn;
    plot pane events cross to the loop for the same reason.
    """
    clicked = FakeApp(deferring=True)
    Demos(page, clicked, platform.current().storage()).attend()
    chose(page, "Algebra.dmo", SCRIPT)
    assert clicked.demonstrated == []
    clicked.pump()
    assert clicked.demonstrated == [("Algebra.dmo", False)]


def test_a_script_lands_in_the_page_and_runs(demos, page, app):
    chose(page, "Algebra.dmo", SCRIPT)
    assert app.demonstrated == [("Algebra.dmo", False)]
    # It is then stored under its own name, which Transfer Demo can use to run it again.
    assert stored("Algebra.dmo") == (Computed("2 + 3", "adds two numbers"),)


def test_a_gallery_runs_as_the_kind_that_is_drawn(demos, page, app):
    """The kind comes from the catalog, never from the page."""
    chose(page, "PLOT2D.MTH", GALLERY)
    assert app.demonstrated == [("PLOT2D.MTH", True)]
    assert stored("PLOT2D.MTH", Action.PLOT) == (
        Computed("2*SIN(LN(ABS(x)))", "A spike:", Action.PLOT),
    )


def test_the_page_is_told_where_the_whole_diskette_is(demos, page):
    """The page gets the diskette image URL, which bypasses the archive's extractor."""
    assert page.handlers["image"] == catalogue.IMAGE


def test_the_page_is_told_where_the_installer_is_readable_whole(demos, page):
    """A page can't read a range of the installer, only all of it, through CORS."""
    assert page.handlers["installer"] == catalogue.INSTALLER_WHOLE


def test_a_worksheet_lands_in_the_page_as_its_bytes(demos, page, app):
    """A worksheet is binary: decoded as text, it would no longer be one."""
    sheet = Sheet()
    sheet.text(rtf("Simplify it."))
    sheet.expression("1 + 1")
    chose(page, "ErrorCorrectingCodes.dfw", sheet.bytes())
    assert app.demonstrated == [("ErrorCorrectingCodes.dfw", False)]
    held = platform.current().storage().read(Path("ErrorCorrectingCodes.dfw"))
    assert held == sheet.bytes()
    assert isinstance(worksheet.read(Path("ErrorCorrectingCodes.dfw")), dfw.Worksheet)


def test_a_demonstration_can_be_kept_without_being_run(demos, page, app):
    """The rest of a downloaded installer or diskette is kept without being run."""
    keep(page, "PLOT2D.MTH", GALLERY)
    assert app.demonstrated == []
    assert kept(page, "PLOT2D.MTH")
    # Choosing it later runs it from storage.
    chose(page, "PLOT2D.MTH")
    assert app.demonstrated == [("PLOT2D.MTH", True)]


def test_a_file_a_demonstration_loads_is_kept_beside_it(demos, page, app):
    """It is stored where the demonstration's `LOAD` looks: in the same place."""
    keep(page, "TensorAlgebra.mth", b"F(x) := x^2\r\n")
    assert platform.current().storage().exists(Path("TensorAlgebra.mth"))
    assert app.demonstrated == []


def test_a_demonstration_whose_file_is_missing_is_not_kept(demos, page):
    """Without the file it loads it would not run, so the page fetches both again."""
    keep(page, "TensorAlgebra1.dmo", SCRIPT)
    assert not kept(page, "TensorAlgebra1.dmo")
    keep(page, "TensorAlgebra.mth", b"F(x) := x^2\r\n")
    assert kept(page, "TensorAlgebra1.dmo")


def test_nothing_is_kept_under_a_name_that_is_on_no_list(demos, page):
    keep(page, "MALICE.DMO", SCRIPT)
    assert not platform.current().storage().exists(Path("MALICE.DMO"))


def test_a_demonstration_the_page_has_is_run_without_a_download(demos, page, app):
    """Storage outlives the tab, so a second viewing needs no download.

    The page then passes JS `null`, which is falsy but is not `None`; a check by identity
    would treat it as bytes and try to read from it.
    """
    assert not kept(page, "Algebra.dmo")
    chose(page, "Algebra.dmo", SCRIPT)
    assert kept(page, "Algebra.dmo")
    chose(page, "Algebra.dmo", jsnull)
    assert app.demonstrated == [("Algebra.dmo", False)] * 2
    assert stored("Algebra.dmo") == (Computed("2 + 3", "adds two numbers"),)


def test_nothing_is_kept_for_a_name_that_is_on_no_list(demos, page):
    assert not kept(page, "MALICE.DMO")


def test_a_name_that_is_on_no_list_runs_nothing(demos, page, app):
    chose(page, "MALICE.DMO", SCRIPT)
    assert app.demonstrated == []
    assert page.notices == ["MALICE.DMO is not one of the original's demonstrations"]
    assert not platform.current().storage().exists(Path("MALICE.DMO"))


def test_a_demonstration_starts_without_a_notice(demos, page):
    """The demonstration itself shows that it started; storing it needs no mention."""
    chose(page, "Algebra.dmo", SCRIPT)
    chose(page, "PLOT2D.MTH", GALLERY)
    assert page.notices == []


def test_a_file_the_original_wrote_is_read_in_its_own_encoding(demos, page):
    """The original's files are in code page 437, including their Greek letters."""
    chose(page, "Arithmetic.dmo", "; the angle α\r\nSIN(x)\r\n\x1a".encode("cp437"))
    assert stored("Arithmetic.dmo") == (Computed("SIN(x)", "the angle α"),)


def test_a_demonstration_asked_for_too_early_is_refused_in_words(page):
    """The button appears on the first frame, before the program is running."""
    starting = FakeApp(running=False)
    Demos(page, starting, platform.current().storage()).attend()
    chose(page, "Algebra.dmo", SCRIPT)
    assert starting.demonstrated == []
    assert page.notices == [
        "Rederive is still starting; try the demonstration again in a moment"
    ]
    # Nothing is kept; the file is downloaded again when the user retries.
    assert not platform.current().storage().exists(Path("Algebra.dmo"))


# -- the command that offers the same files -----------------------------------
#
# `Transfer Demo` is available in a page too, but a tab has no sockets, so the command
# fetches through the page and keeps the file in page storage.


async def test_the_command_downloads_through_the_page(demos, page, arith):
    page.archive["Arithmetic.dmo"] = SCRIPT
    assert await demos.brought(arith) == SCRIPT
    assert page.fetched == ["Arithmetic.dmo"]
    # It is stored under its original name, so it isn't downloaded twice and the
    # Transfer commands can find it.
    assert kept(page, "Arithmetic.dmo")
    assert stored("Arithmetic.dmo") == (Computed("2 + 3", "adds two numbers"),)
    # Nothing is downloaded to the user's disk, as a save in a page would be.
    assert page.downloads == []


async def test_a_download_the_page_refuses_says_so_in_one_sentence(demos, arith):
    """The message line shows a one-sentence error, not the browser's stack trace.

    The fake page offers nothing, as when every route to the archive is down.
    """
    with pytest.raises(OSError, match="^the server said 503$"):
        await demos.brought(arith)
    assert not platform.current().storage().exists(Path("Arithmetic.dmo"))


# -- the desktop's own download -----------------------------------------------
#
# The desktop counterpart of `web/demos.js`: downloading a demonstration that is not on
# disk. `urlopen` is answered from a table, so these tests cover the fallback paths and
# validity checks without opening sockets.


class Answer:
    """The part of a `urlopen` response that `fetch` uses."""

    def __init__(self, raw: bytes, status: int = 200) -> None:
        self.raw = raw
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self.raw if size < 0 else self.raw[:size]

    def __enter__(self) -> "Answer":
        return self

    def __exit__(self, *_: object) -> bool:
        return False


def serving(held, slow=(), asked=None, ranges=True):
    """A fake `urlopen` serving `held` by URL and raising OSError for other URLs.

    URLs in `slow` answer after a short delay, so a test can control who wins a race.
    Each URL requested is appended to `asked`, if given, with the range requested. A
    range is served as asked unless `ranges` is false, in which case the whole file is
    sent, as some servers do.
    """

    def opened(request, timeout=None):
        url, wanted = request, None
        if isinstance(request, Request):
            url, wanted = request.full_url, request.get_header("Range")
        if asked is not None:
            asked.append((url, wanted))
        if url in slow:
            time.sleep(0.05)
        if url not in held:
            raise OSError(f"the server said 503: {url}")
        if wanted is None or not ranges:
            return Answer(held[url])
        first, last = map(int, wanted.removeprefix("bytes=").split("-"))
        return Answer(held[url][first : last + 1], status=206)

    return opened


def diskette(files):
    """A zip laid out like the archive's, with the files inside a directory."""
    raw = BytesIO()
    with zipfile.ZipFile(raw, "w") as image:
        for name, data in files.items():
            image.writestr(f"DERIVE_3.14/{name}", data)
    return raw.getvalue()


def deflated(data):
    """`data` as a raw deflate stream, as the installer stores a file."""
    packer = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return packer.compress(data) + packer.flush()


def installer(demo, data, crc=None, companions=()):
    """An installer holding `data` for `demo`, and `demo` with its piece moved there.

    The file sits after some padding and is followed by its CRC, as in the real one.
    `crc` overrides the CRC the catalog gives, for a piece that is not what it claims.
    `companions` are pairs of a file name and the contents of a file `demo` loads,
    placed after it.
    """
    whole = bytearray(100)

    def placed(contents, claimed=None):
        packed = deflated(contents)
        checked = zlib.crc32(contents)
        piece = Piece(len(whole), len(packed), checked if claimed is None else claimed)
        whole.extend(packed + checked.to_bytes(4, "little") + bytes(100))
        return piece

    piece = placed(data, crc)
    loaded = tuple(Companion(file, placed(contents)) for file, contents in companions)
    moved = dataclasses.replace(demo, piece=piece, companions=loaded or demo.companions)
    return bytes(whole), moved


#: A DOS copy of a script, told apart from the installer's by its wording.
DOS_SCRIPT = b"; adds two numbers, the DOS way\r\n2 + 3\r\n\x1a"


@pytest.fixture
def arith():
    return catalogue.named("Arithmetic.dmo")


@pytest.fixture
def plot2d():
    return catalogue.named("PLOT2D.MTH")


def test_a_refusal_is_said_in_words_for_the_message_line(monkeypatch, arith):
    """Not as urllib says it, `HTTP Error 503: Service Unavailable`."""

    def refusing(request, timeout=None):
        url = request.full_url if isinstance(request, Request) else request
        raise HTTPError(url, 503, "Service Unavailable", None, None)

    monkeypatch.setattr(fetch, "urlopen", refusing)
    with pytest.raises(OSError, match="^the server said 503$"):
        fetch.fetched(arith)


def test_a_script_is_cut_out_of_the_installer(monkeypatch, arith):
    """Only the script's own bytes are asked for, not the 7.5 MB they are part of."""
    whole, arith = installer(arith, SCRIPT)
    asked = []
    held = {catalogue.INSTALLER: whole, **dict.fromkeys(arith.urls, DOS_SCRIPT)}
    monkeypatch.setattr(fetch, "urlopen", serving(held, asked=asked))
    assert fetch.fetched(arith) == SCRIPT
    last = arith.piece.start + arith.piece.length - 1
    assert asked == [(catalogue.INSTALLER, f"bytes={arith.piece.start}-{last}")]


def test_a_script_comes_with_the_file_it_loads(monkeypatch, arith):
    """The file it loads is passed on to be kept beside it, where its `LOAD` looks."""
    whole, loading = installer(
        arith, SCRIPT, companions=[("Squares.mth", b"F(x) := x^2\r\n")]
    )
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.INSTALLER: whole}))
    kept = {}
    got = fetch.fetched(loading, lambda file, data: kept.update({file: data}))
    assert got == SCRIPT
    assert kept == {"Squares.mth": b"F(x) := x^2\r\n"}


def test_a_script_without_the_file_it_loads_comes_from_elsewhere(monkeypatch, arith):
    """Half a demonstration is not taken: the DOS copy stands in for the whole."""
    whole, loading = installer(
        arith, SCRIPT, companions=[("Squares.mth", b"F(x) := x^2\r\n")]
    )
    # The utility file's bytes are spoiled, so it fails its CRC.
    broken = bytearray(whole)
    spoiled = loading.companions[0].piece
    broken[spoiled.start : spoiled.start + spoiled.length] = bytes(spoiled.length)
    held = {catalogue.INSTALLER: bytes(broken), **dict.fromkeys(arith.urls, DOS_SCRIPT)}
    monkeypatch.setattr(fetch, "urlopen", serving(held))
    kept = {}
    got = fetch.fetched(loading, lambda file, data: kept.update({file: data}))
    assert got == DOS_SCRIPT
    assert kept == {}


def test_a_file_only_in_the_installer_has_nowhere_else_to_come_from(monkeypatch, arith):
    """Without a DOS copy, what the installer refused is said, and nothing else asked."""
    whole, only = installer(dataclasses.replace(arith, dos=None), SCRIPT, crc=12345)
    asked = []
    monkeypatch.setattr(
        fetch, "urlopen", serving({catalogue.INSTALLER: whole}, asked=asked)
    )
    with pytest.raises(OSError, match="not a file of the original"):
        fetch.fetched(only)
    assert {url for url, _ in asked} == {catalogue.INSTALLER}


def test_a_file_of_the_installer_may_be_larger_than_a_dos_file(monkeypatch, arith):
    """A worksheet of Derive 6's can be, and its CRC says that it is the one. The page
    has the same limits."""
    large = bytes(fetch.LARGEST_FILE + 1)
    whole, only = installer(dataclasses.replace(arith, dos=None), large)
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.INSTALLER: whole}))
    assert fetch.fetched(only) == large
    whole, only = installer(only, bytes(fetch.LARGEST_PIECE + 1))
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.INSTALLER: whole}))
    with pytest.raises(OSError, match="not a file of the original"):
        fetch.fetched(only)
    source = (Path(__file__).resolve().parents[1] / "web" / "demos.js").read_text()
    assert f"const LARGEST_FILE = {fetch.LARGEST_FILE};" in source
    assert f"const LARGEST_PIECE = {fetch.LARGEST_PIECE // 1024} * 1024;" in source


def test_the_real_pieces_are_asked_of_the_real_installer(monkeypatch, arith):
    """The catalog's own piece is what is requested, and its CRC what is checked."""
    whole = bytearray(arith.piece.start + arith.piece.length)
    asked = []
    held = {catalogue.INSTALLER: bytes(whole), **dict.fromkeys(arith.urls, DOS_SCRIPT)}
    monkeypatch.setattr(fetch, "urlopen", serving(held, asked=asked))
    # Zeros are not the file, so the DOS copy stands in.
    assert fetch.fetched(arith) == DOS_SCRIPT
    assert asked[0] == (
        catalogue.INSTALLER,
        f"bytes={arith.piece.start}-{arith.piece.start + arith.piece.length - 1}",
    )


def test_a_piece_that_is_not_the_file_gives_way_to_the_dos_copy(monkeypatch, arith):
    """A stream that inflates but fails its CRC is not taken for the file."""
    whole, arith = installer(arith, SCRIPT, crc=12345)
    held = {catalogue.INSTALLER: whole, **dict.fromkeys(arith.urls, DOS_SCRIPT)}
    monkeypatch.setattr(fetch, "urlopen", serving(held))
    assert fetch.fetched(arith) == DOS_SCRIPT


def test_an_installer_sent_whole_gives_way_to_the_dos_copy(monkeypatch, arith):
    """A server that ignores the range would send 7.5 MB, which is not read."""
    whole, arith = installer(arith, SCRIPT)
    held = {catalogue.INSTALLER: whole, **dict.fromkeys(arith.urls, DOS_SCRIPT)}
    monkeypatch.setattr(fetch, "urlopen", serving(held, ranges=False))
    assert fetch.fetched(arith) == DOS_SCRIPT


def test_a_gallery_is_not_looked_for_in_the_installer(monkeypatch, plot2d):
    asked = []
    held = dict.fromkeys(plot2d.urls, GALLERY)
    monkeypatch.setattr(fetch, "urlopen", serving(held, asked=asked))
    assert fetch.fetched(plot2d) == GALLERY
    assert catalogue.INSTALLER not in [url for url, _ in asked]


def test_derive_4s_copy_is_preferred_even_when_it_answers_last(monkeypatch, arith):
    """Its scripts are nearly Derive 6's, while 3.14's are older; which one is shown
    must not depend on timing."""
    derive4, derive314 = arith.urls
    assert "derive-for-dos-v-4" in derive4 and "derive314cas" in derive314
    held = {derive4: SCRIPT, derive314: DOS_SCRIPT}
    monkeypatch.setattr(fetch, "urlopen", serving(held, slow=[derive4]))
    assert fetch.fetched(arith) == SCRIPT


def test_a_source_that_refuses_slowly_is_passed_over_for_one_that_does_not(
    monkeypatch, arith
):
    """Both sources are asked at once, so the second answer is in when the first fails."""
    first, second = arith.urls
    monkeypatch.setattr(fetch, "urlopen", serving({second: SCRIPT}, slow=[first]))
    assert fetch.fetched(arith) == SCRIPT


def test_a_source_that_refuses_is_passed_over_for_one_that_does_not(
    monkeypatch, arith
):
    monkeypatch.setattr(fetch, "urlopen", serving({arith.urls[1]: SCRIPT}))
    assert fetch.fetched(arith) == SCRIPT


@pytest.mark.parametrize(
    "answered",
    [b"", b"<html>the archive is sorry</html>", b"x" * (fetch.LARGEST_FILE + 1)],
    ids=["nothing", "an apology", "something far too big"],
)
def test_what_comes_back_has_to_be_a_file_of_the_originals(
    monkeypatch, plot2d, answered
):
    """A relay may serve its own error page with status 200, so the content is checked."""
    held = dict.fromkeys(plot2d.urls, answered)
    monkeypatch.setattr(fetch, "urlopen", serving(held))
    with pytest.raises(OSError, match="not a file of the original"):
        fetch.fetched(plot2d)


def test_the_whole_diskette_is_the_road_left_when_neither_source_opens_one(
    monkeypatch, arith
):
    """Both sources rely on the same extractor, so they tend to fail together."""
    image = diskette({demo.dos: SCRIPT for demo in catalogue.DEMOS if demo.dos})
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.IMAGE: image}))
    assert fetch.fetched(arith) == SCRIPT


def test_the_diskette_hands_over_the_galleries_nobody_asked_for(monkeypatch, arith):
    """The galleries in the image are kept, so they never need downloading again.

    The other scripts are not: their own source is the installer, which may well
    answer next time.
    """
    image = diskette({demo.dos: SCRIPT for demo in catalogue.DEMOS if demo.dos})
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.IMAGE: image}))
    kept = {}
    fetch.fetched(arith, lambda file, data: kept.update({file: data}))
    galleries = [demo.file for demo in catalogue.DEMOS if demo.plotting and demo.dos]
    assert sorted(kept) == sorted(galleries)


def test_a_gallery_from_the_diskette_leaves_the_other_two(monkeypatch, plot2d):
    image = diskette({demo.dos: GALLERY for demo in catalogue.DEMOS if demo.dos})
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.IMAGE: image}))
    kept = {}
    got = fetch.fetched(plot2d, lambda file, data: kept.update({file: data}))
    assert got == GALLERY
    assert sorted(kept) == ["PLOT3D.MTH", "PLOTPARA.MTH"]


def test_the_installers_refusal_is_the_one_reported_when_no_road_is_open(
    monkeypatch, arith
):
    """The error from the first route, the one expected to work, is the one reported."""
    monkeypatch.setattr(fetch, "urlopen", serving({}))
    with pytest.raises(OSError, match=re.escape(catalogue.INSTALLER)):
        fetch.fetched(arith)


def test_a_diskette_that_will_not_open_leaves_the_archives_refusal_standing(
    monkeypatch, plot2d
):
    """Of the two DOS sources, the preferred one's refusal is reported."""
    monkeypatch.setattr(fetch, "urlopen", serving({catalogue.IMAGE: b"not a zip"}))
    with pytest.raises(OSError, match=re.escape(plot2d.urls[0])):
        fetch.fetched(plot2d)
