"""Tests for browser plotting, run without a browser.

Covers what a pane does when a plot lands in it and what it asks the engine worker
for, what the worker answers (it holds the arrays, so that's where each plot kind
succeeds or fails), and that the main thread only routes requests and never sees the
arrays. For 3D plots, it also checks that what crosses to the page is exactly what
`plot/surface.py` builds, since the desktop draws from the same code.

The page and the Pyodide bridge are faked: the page records what it was told to draw,
and the bridge is a pair of identity functions. Everything in between is real.
"""

import asyncio
import dataclasses
import re
import types
from pathlib import Path

import numpy as np
import pytest
from fakepage import (
    FakeEngine,
    FakePage,
    FakePane,
    FakeSolid,
    FakeSolids,
    bridge,
    jsnull,
)

from rederive.engine.context import Angle, Context
from rederive.plot import appearance, controls, forms, view
from rederive.plot import protocol as plots
from rederive.plot.model import Plot, Surface, written
from rederive.plot.protocol import PlotKind
from rederive.plot.proxy import PlotError
from rederive.plot.session import PlotSession
from rederive.plot.web import protocol as asking
from rederive.plot.web import backend, sampler
from rederive.plot.web.backend import WebBackend, WorkerExecutor
from rederive.syntax import ParseState, parse_expression
from rederive.syntax.writer import write_expression

bridge()

VIEW = (-5.0, 5.0)
CANVAS = (800.0, 640.0)


def parsed(text):
    return parse_expression(text, ParseState()).node


def _landing(text, label="#1", kind=PlotKind.CURVE, variables=("x",), **keywords):
    """A plot request as the app sends it to a pane."""
    return plots.Add(
        worksheet=1,
        node=parsed(text),
        context=keywords.pop("context", Context()),
        kind=kind,
        label=label,
        text=text,
        options=plots.Options(variables=variables, **keywords.pop("options", {})),
        **keywords,
    )


def _plot(text, kind=PlotKind.CURVE, variables=("x",), context=None):
    """A plot as sent to the worker."""
    return Plot(
        worksheet=1,
        label="#1",
        text=text,
        kind=kind,
        node=parsed(text),
        context=context or Context(),
        options=plots.Options(variables=variables),
    )


def _sample(text, kind=PlotKind.CURVE, variables=("x",), context=None, **keywords):
    """A sampling request, read in polar coordinates if `polar`."""
    model = _plot(text, kind, variables, context)
    model.reread(keywords.pop("polar", False))
    return asking.Sample(
        pane=1,
        plot=1,
        generation=1,
        model=model,
        xrange=keywords.pop("xrange", VIEW),
        yrange=keywords.pop("yrange", VIEW),
        size=keywords.pop("size", CANVAS),
        **keywords,
    )


def _answered(request, held=None):
    """Run one sampling request as the worker would."""
    table = sampler.methods(lambda _partial: None)
    return table[asking.SAMPLE](request)


@pytest.fixture
def page():
    return FakePage()


@pytest.fixture
def solids():
    return FakeSolids()


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def session(page, solids, engine):
    """A plot session whose requests are recorded rather than sampled."""
    executor = WorkerExecutor(engine)
    backend = WebBackend(page, solids, engine)
    page.attend(backend.handed({"landed": executor.landed}))
    solids.attend(backend.handed({"landed": executor.landed}))
    engine.lost = executor.lost
    return PlotSession(backend, executor)


# -- what a pane does with a plot -------------------------------------------------


async def test_a_plot_opens_a_pane_and_lands_in_it(session, page):
    assert session.add(_landing("SIN(x)")) == plots.Placed(1)
    pane = page.panes[1]
    assert pane.presented == 1
    assert pane.title == "SIN(x) - Rederive plot (current)"
    assert [spec["name"] for spec in pane.plots.values()] == ["#1  SIN(x)"]


async def test_a_pane_names_a_plot_with_what_the_app_wrote(session, page):
    # The page gets the syntax writer's text, cut to legend width by the plot model.
    session.add(_landing("SIN(x)/x + COS(x)", label="#7"))
    spec = next(iter(page.panes[1].plots.values()))
    assert spec["name"] == "#7  SIN(x)/x + COS(x)"
    assert spec["kind"] == "curve"
    assert spec["color"] == "#ffffff"
    # As on the desktop, there's a second color for exported pictures, which have a
    # white background, so a white curve becomes black. Both come from
    # `plot/model.py`, so exports match the desktop's.
    assert spec["paper"] == "#000000"


async def test_replotting_a_label_keeps_its_color_and_replaces_its_curve(session, page):
    session.add(_landing("SIN(x)", "#1"))
    session.add(_landing("COS(x)", "#2"))
    session.add(_landing("TAN(x)", "#2"))
    pane = page.panes[1]
    assert len(pane.plots) == 2
    colors = [spec["color"] for spec in pane.plots.values()]
    assert colors == ["#ffffff", "#ffff55"]


async def test_a_family_becomes_one_curve_per_element(session, page):
    request = _landing(
        "[SIN(x), COS(x)]",
        kind=PlotKind.FAMILY,
        options={"texts": ("SIN(x)", "COS(x)")},
    )
    session.add(request)
    names = [spec["name"] for spec in page.panes[1].plots.values()]
    assert names == ["#1.1  SIN(x)", "#1.2  COS(x)"]


async def test_describe_reads_the_view_off_the_page(session, page):
    session.add(_landing("SIN(x)"))
    page.panes[1].shown = [-2.0, 8.0, -1.0, 3.0, 900.0, 500.0]
    described = session.describe().windows
    assert len(described) == 1
    assert described[0].xrange == (-2.0, 8.0)
    assert described[0].yrange == (-1.0, 3.0)
    assert described[0].plots[0].label == "#1"


async def test_the_default_framing_is_the_one_the_desktop_opens_on(session, page):
    session.add(_landing("SIN(x)"))
    assert list(page.panes[1].say["home"](800, 640)) == [-5.0, 5.0, -4.0, 4.0]


async def test_a_closed_pane_hands_its_kind_on_and_says_so(session, page):
    heard = []
    session.events = heard.append
    session.add(_landing("SIN(x)"))
    page.panes[1].say["closed"]()
    assert heard == [plots.Closed(1)]
    assert session.windows == {}


@pytest.mark.parametrize(
    "landing, where",
    [
        (_landing("SIN(x)", demonstrating=True), "page"),
        (
            _landing(
                "x*y", kind=PlotKind.SURFACE, variables=("x", "y"), demonstrating=True
            ),
            "solids",
        ),
    ],
)
async def test_a_click_on_a_demonstration_steps_it_until_it_is_released(
    session, landing, where, request
):
    # On a phone the pane covers most of the screen, so a click on the picture of a
    # demonstration step continues the demonstration, as a click on the terminal does.
    # The page clicks for the program only while it is told a step is showing.
    heard = []
    session.events = heard.append
    session.add(landing)
    pane = request.getfixturevalue(where).panes[1]
    assert pane.quietly
    pane.say["stepped"]()
    assert heard == [plots.Stepped()]
    session.release(finished=False)
    assert not pane.quietly
    assert pane.dismissed == 0


async def test_a_pane_that_reframes_for_a_new_curve_says_it_in_pythons_words(
    session, page
):
    # The page reports the bounds of a curve with no visible samples;
    # the message is the desktop's, naming the curve as the plot list does.
    session.add(_landing("SIN(x) + 40"))
    page.panes[1].say["fitted"](1, -5, 5, 39, 41)
    assert page.panes[1].message == "#1  SIN(x) + 40: y autoscaled to fit"
    assert page.panes[1].shown[:4] == [-5, 5, 38.8, 41.2]


async def test_a_legend_row_hides_a_curve_without_removing_it(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    pane.say["hide"](1, True)
    assert pane.plots[1]["hidden"] is True
    assert session.describe().windows[0].plots[0].hidden is True


async def test_the_menus_remove_takes_a_plot_out_for_good(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    # The menu is raised over the curve; the command then comes back by name only.
    assert "Remove #1  SIN(x)" in _labels(pane.say["menu"](_flat(pointed=1)))
    pane.say["command"]("plot.remove", None)
    assert pane.plots == {}
    assert session.describe().windows[0].plots == ()


async def test_joining_a_data_plots_points_is_sticky(session, page):
    heard = []
    session.events = heard.append
    session.add(_landing("[[1, 2], [3, 4]]", kind=PlotKind.DATA, variables=()))
    pane = page.panes[1]
    assert _labels(pane.say["card"](_flat(pointed=1))) == [
        "Remove #1  [[1, 2], [3, 4]]",
        "Connect points",
    ]
    pane.say["command"]("points.connect", None)
    assert pane.plots[1]["connected"] is True
    assert heard[-1] == plots.Preferred(plots.Prefer(connected=True))


async def test_the_polar_toggle_rereads_every_plot_in_the_pane(session, page, engine):
    session.add(_landing("SIN(3x)"))
    # `x = 1` is a vertical line in Cartesian coordinates and the unit circle, a polar
    # curve, in polar ones; points stay points, drawn at [r, θ].
    session.add(_landing("x = 1", "#2", PlotKind.IMPLICIT))
    session.add(_landing("[[1, 2], [3, 4]]", "#3", PlotKind.DATA, ()))
    pane = page.panes[1]
    await drain(page, engine)
    engine.sent.clear()
    pane.say["command"]("view.polar", None)
    assert [pane.plots[serial]["kind"] for serial in (1, 2, 3)] == [
        "polar",
        "polar",
        "data",
    ]
    # The page is told too, since its polar rings and r/θ pointer readout depend on
    # the coordinates, and so is the toggle button. Nothing is explained.
    assert (pane.polar, pane.buttons["view.polar"]) == (True, True)
    assert pane.message == ""
    # Every plot is sampled again, the points too, in polar coordinates.
    await drain(page, engine)
    asked = [request for _, method, request in engine.sent if method == asking.SAMPLE]
    assert sorted(request.plot for request in asked) == [1, 2, 3]
    assert all(request.model.polar for request in asked)
    pane.say["command"]("view.polar", None)
    assert [pane.plots[serial]["kind"] for serial in (1, 2, 3)] == [
        "curve",
        "implicit",
        "data",
    ]
    assert pane.message == ""


async def test_a_plot_added_to_a_polar_pane_is_read_polar_from_the_start(session, page):
    session.add(_landing("SIN(3x)"))
    page.panes[1].say["command"]("view.polar", None)
    session.add(_landing("y = 2", "#2", PlotKind.IMPLICIT, ("y",)))
    assert page.panes[1].plots[2]["kind"] == "polar"


# -- what a pane asks the worker for ----------------------------------------------


async def test_adding_a_plot_asks_for_it_over_the_view_the_page_shows(
    session, page, engine
):
    session.add(_landing("SIN(x)"))
    await settle()
    number, method, request = engine.sent[0]
    assert method == asking.SAMPLE
    assert request.xrange == (-5.0, 5.0)
    assert request.yrange == (-4.0, 4.0)
    assert request.size == (800.0, 640.0)
    assert request.model.text == "SIN(x)"
    # The pane is told which generation to expect back.
    assert page.panes[1].started == [(1, 1, True)]


async def test_the_request_carries_no_pane_bookkeeping(session, engine):
    session.add(_landing("SIN(x)"))
    await settle()
    _, _, request = engine.sent[0]
    assert type(request.model) is Plot
    assert not hasattr(request.model, "serial")


async def test_a_view_change_samples_every_plot_again(session, page, engine):
    session.add(_landing("SIN(x)"))
    session.add(_landing("COS(x)", "#2"))
    await drain(page, engine)
    engine.sent.clear()
    page.panes[1].say["changed"]()
    await settle()
    # Only one request is in flight at a time; the second waits.
    assert len(engine.sent) == 1
    assert page.panes[1].started[-2:] == [(1, 2, False), (2, 2, False)]


async def test_a_data_plot_is_not_sampled_again_on_a_view_change(session, page, engine):
    session.add(_landing("[[1, 2], [3, 4]]", kind=PlotKind.DATA, variables=()))
    await drain(page, engine)
    engine.sent.clear()
    page.panes[1].say["changed"]()
    await settle()
    assert engine.sent == []


async def test_the_angle_unit_of_the_worksheet_travels_with_the_request(
    session, engine
):
    session.add(_landing("SIN(x)", context=Context(angle=Angle.DEGREE)))
    await settle()
    assert engine.sent[0][2].degrees is True


async def test_a_reading_is_asked_of_the_side_that_holds_the_closures(
    session, page, engine
):
    session.add(_landing("SIN(x)"))
    await drain(page, engine)
    engine.sent.clear()
    page.panes[1].say["traced"](1, 1.25, 17)
    await settle()
    number, method, request = engine.sent[0]
    assert method == asking.TRACE
    assert request.at == 1.25
    result = sampler.methods(lambda _partial: None)[asking.TRACE](request)
    assert result["revision"] == 17 and result["found"]
    assert request.model.text == "SIN(x)"


async def test_a_feature_scan_names_the_curves_it_is_to_cross(session, page, engine):
    session.add(_landing("SIN(x)"))
    session.add(_landing("COS(x)", "#2"))
    await drain(page, engine)
    engine.sent.clear()
    page.panes[1].say["scanned"](1)
    await settle()
    _, method, request = engine.sent[0]
    assert method == asking.FEATURES
    assert [one.text for one in request.others] == ["COS(x)"]


async def test_a_trace_superseded_during_boot_is_silent(page, solids, monkeypatch):
    import pickle

    from rederive.web import engine
    from rederive.web.plots import WebPlots

    ready = asyncio.Event()
    sent = []
    runner = engine.WebEngine(lambda: None)
    monkeypatch.setattr(runner, "_require", ready.wait)
    monkeypatch.setattr(engine, "_post", lambda _, data: sent.append(pickle.loads(data)))
    windows = WebPlots(page, solids, runner)
    heard = []
    windows.events = heard.append
    ready.set()
    await windows.add(_landing("SIN(x)"))
    await settle()
    page.handlers["landed"](sent.pop()[0])

    ready.clear()
    trace = page.panes[1].say["traced"]
    trace(1, 0.5, 1)
    await settle()
    trace(1, 1.5, 2)
    ready.set()
    await settle()  # Finish the cancelled trace.
    await settle()  # Post its replacement.
    (number, method, (request,)), = sent
    assert method == asking.TRACE and request.revision == 2
    page.handlers["landed"](number, "trace failed")
    assert heard == [plots.Trouble(1, "", "trace failed")]


async def test_a_point_sent_home_is_authored_under_its_own_worksheet(session, page):
    heard = []
    session.events = heard.append
    session.add(_landing("SIN(x)"))
    page.panes[1].say["traced"](1, 1, 1)
    page.panes[1].say["author"](1, "[1.000000, 0.841471]")
    page.panes[1].say["hide"](1, True)
    page.panes[1].say["author"](1, "[1.000000, 0.841471]")
    assert heard == [plots.Traced(1, "[1.000000, 0.841471]")]


async def test_a_sampling_that_would_not_evaluate_reports_itself(session, page):
    heard = []
    session.events = heard.append
    session.add(_landing("SIN(x)"))
    await settle()
    page.handlers["landed"](
        session.backend.engine.sent[-1][0], "the curve would not evaluate"
    )
    assert heard == [plots.Trouble(1, "#1", "the curve would not evaluate")]


async def test_only_one_request_is_with_the_worker_at_a_time(session, page, engine):
    session.add(_landing("SIN(x)"))
    session.add(_landing("COS(x)", "#2"))
    session.add(_landing("TAN(x)", "#3"))
    await settle()
    assert len(engine.sent) == 1
    page.handlers["landed"](engine.sent[-1][0], "")
    await settle()
    assert len(engine.sent) == 2
    page.handlers["landed"](engine.sent[-1][0], "")
    await settle()
    assert len(engine.sent) == 3


async def test_a_terminated_worker_lets_go_of_the_sampling_it_took(
    session, page, engine
):
    heard = []
    session.events = heard.append
    session.add(_landing("SIN(x)"))
    session.add(_landing("COS(x)", "#2"))
    await settle()
    assert len(engine.sent) == 1
    engine.lost("Aborted")
    assert heard == [plots.Trouble(1, "#1", "Aborted")]
    # The queued curve must start without waiting for another view change.
    await settle()
    assert len(engine.sent) == 2
    assert engine.sent[-1][2].model.label == "#2"


async def test_a_dragged_view_costs_one_sampling_per_curve_and_not_one_per_frame(
    session, page, engine
):
    session.add(_landing("SIN(x)"))
    await drain(page, engine)
    engine.sent.clear()
    for _ in range(60):
        page.panes[1].say["changed"]()
        await settle()
    # One went out. Its replacements only need to cancel it once.
    assert len(engine.sent) == 1
    assert engine.cancelled == [engine.sent[0][0]]
    page.handlers["landed"](engine.sent[0][0], "no longer wanted")
    await settle()
    assert len(engine.sent) == 2
    assert not session.windows[1].plots[0].trouble
    session.closed(1)
    assert engine.cancelled == [number for number, _, _ in engine.sent]
    page.handlers["landed"](engine.sent[-1][0], "no longer wanted")
    await settle()
    assert len(engine.sent) == 2


# -- what a pane offers -------------------------------------------------------------
#
# A pane's commands, labels, keys, and menu order come from `plot/controls.py`. The
# table below is spelled out rather than derived, so it can be read at a glance, and is
# checked against both the description the desktop renders and the menu and keys this
# backend hands the page.


#: The 2D window's commands: name, menu label, desktop key, page key, and whether the
#: browser supports it. An empty key means none on that platform (the page uses bare
#: letters since e.g. Ctrl+W closes a tab). Unsupported commands are left off the
#: browser's menu.
FLAT_CONTROLS = (
    ("variables.open", "Variables...", "", "", True),
    ("range.set", "Set range...", "", "", True),
    ("view.all", "View all", "A", "a", True),
    ("view.home", "Home framing", "Home", "Home", True),
    ("view.back", "Back", "Backspace", "Backspace", True),
    ("trace", "Trace", "T", "t", True),
    ("grid", "Grid", "G", "g", True),
    ("legend", "Legend", "L", "l", True),
    ("image.copy", "Copy image", "Ctrl+C", "Ctrl+C", True),
    ("image.export", "Export...", "Ctrl+S", "Ctrl+S", True),
    ("clear", "Clear", "Del", "Delete", True),
    ("close", "Close", "Q", "q", True),
    ("plot.remove", "Remove", "", "", True),
    ("points.connect", "Connect points", "", "", True),
    ("points.size", "Point size", "", "", True),
)

#: The same for the 3D window.
SOLID_CONTROLS = (
    ("variables.open", "Variables...", "", "", True),
    ("camera.home", "Home view", "Home", "Home", True),
    ("camera.xy", "Face the xy plane", "1", "1", True),
    ("camera.xz", "Face the xz plane", "2", "2", True),
    ("camera.yz", "Face the yz plane", "3", "3", True),
    ("camera.spin", "Rotate", "R", "r", True),
    ("view.all", "View all", "A", "a", True),
    ("box.double", "Double the box", "-", "-", True),
    ("box.halve", "Halve the box", "+", "+", True),
    ("view.inspect", "Camera...", "C", "c", True),
    ("grid.set", "Grid...", "G", "g", True),
    ("mesh", "Mesh", "M", "m", True),
    # A submenu is not a command: it is there while the controls it holds are.
    ("show", "Show", "", "", False),
    ("box", "Box", "B", "b", True),
    ("axes", "Axes", "O", "o", True),
    ("names", "Axis names", "X", "x", True),
    ("legend", "Legend", "L", "l", True),
    ("image.copy", "Copy image", "Ctrl+C", "Ctrl+C", True),
    ("image.export", "Export...", "Ctrl+S", "Ctrl+S", True),
    ("surface.remove", "Remove", "", "", True),
    ("clear", "Clear", "Del", "Delete", True),
    ("close", "Close", "Q", "q", True),
)


#: Menu entries present only when the click was over a plot.
_POINTED = ("plot.remove", "points.connect", "points.size")


def _flat(pointed=jsnull, **fields):
    """The snapshot a 2D pane hands over when a menu opens.

    A click over no curve gives JavaScript's `null`, not Python's `None`. Pyodide
    passes the two differently, so using `None` here would test an easier case than
    the real page presents.
    """
    state = {"tracing": False, "grid": True, "legend": True, "equal": True}
    return types.SimpleNamespace(pointed=pointed, **{**state, **fields})


def _deep(pointed=jsnull, **fields):
    """The same for a 3D pane."""
    state = {
        "spinning": False,
        "boxed": True,
        "axes": True,
        "names": True,
        "legend": True,
    }
    return types.SimpleNamespace(pointed=pointed, **{**state, **fields})


def _labels(entries):
    return [entry["label"] for entry in entries]


def _listing(entries):
    """The `Remove` entry of a 3D menu, a submenu listing the pane's surfaces."""
    return next(entry for entry in entries if entry["name"] == "surface.remove")


def _described(table):
    """The `plot/controls.py` table, in the shape of the tables above."""
    return tuple(
        (
            one.name,
            controls.plain(one),
            (controls.keys(one) or ("",))[0],
            (controls.keys(one, page=True) or ("",))[0],
        )
        for one in controls.listed(table)
    )


@pytest.mark.parametrize(
    ("checked", "table"),
    [(FLAT_CONTROLS, controls.FLAT), (SOLID_CONTROLS, controls.SOLID)],
)
def test_neither_backend_may_move_a_word_a_key_or_a_place_by_itself(checked, table):
    # Both backends render this description, so any change to labels, keys, or
    # order shows up here.
    assert _described(table) == tuple(row[:4] for row in checked)


def test_a_page_rewords_one_entry_and_no_others():
    # `paged` is for commands a page does differently, not for rewording menus;
    # make sure it stays a single exception.
    for table in (controls.FLAT, controls.SOLID):
        reworded = {one.name: one.paged for one in table if one.paged}
        assert reworded == {"image.export": "Export"}


async def test_the_browser_serves_what_the_table_says_it_serves(session, page, solids):
    # A pane is handed exactly the commands marked as supported.
    session.add(_landing("SIN(x)"))
    session.add(_plotted("x*y", "#2", window=plots.WindowKind.THREE_D))
    for checked, pane in (
        (FLAT_CONTROLS, page.panes[1]),
        (SOLID_CONTROLS, solids.panes[2]),
    ):
        named = [row[0] for row in checked]
        offered = [one["name"] for one in pane.commands if one["name"] in named]
        assert offered == [row[0] for row in checked if row[4]]


def test_neither_drawing_module_is_left_a_color_or_a_length_of_its_own(
    session, page, solids
):
    # Drawing constants live in `plot/appearance.py`, shared with the desktop, so
    # the backends can't drift apart. Both page modules get the same description
    # before any pane exists.
    assert page.look is solids.look
    assert page.panes == {} and solids.panes == {}
    look = page.look
    assert look["ground"] == appearance.BACKGROUND
    assert look["stroke"] == appearance.CURVE_WIDTH
    assert look["hit"] == appearance.HIT_PX
    assert look["marker"]["size"] == appearance.MARKER_PX
    assert look["nudge"] == {
        "slow": appearance.NUDGE_PX,
        "fast": appearance.NUDGE_FAST_PX,
    }
    assert look["polar"] == {
        "rings": appearance.POLAR_RINGS,
        "spokes": appearance.POLAR_SPOKES,
        "closest": appearance.POLAR_CLOSEST_PX,
    }
    assert look["out"] == {
        "tick": appearance.TICK_OUT,
        "label": appearance.LABEL_OUT,
        "name": appearance.NAME_OUT,
    }


def test_the_page_is_handed_its_colors_in_the_units_a_page_reads(session, page):
    # The only conversions in the seam: the canvas takes `rgba(...)`, and the card
    # takes an integer color with a separate alpha.
    look = page.look
    assert look["grid"] == "rgba(144, 144, 144, 0.18)"
    assert appearance.AXIS_COLOR == "#909090" and appearance.GRID_ALPHA == 0.18
    for key, rgba in (("box", appearance.BOX_COLOR), ("ray", appearance.RAY_COLOR)):
        red, green, blue, alpha = rgba
        assert look[key] == {
            "color": (red << 16) | (green << 8) | blue,
            "alpha": alpha / 255,
        }
    # The export's colors, the desktop's paper ones, in the same units.
    sheet = look["sheet"]
    assert sheet["ground"] == appearance.PAPER_GROUND
    assert sheet["text"] == appearance.PAPER_TEXT
    red, green, blue, alpha = appearance.PAPER_BOX
    assert sheet["box"] == {
        "color": (red << 16) | (green << 8) | blue,
        "alpha": alpha / 255,
    }


async def test_a_pane_renders_the_menu_the_desktop_renders(session, page):
    # Word for word, except that a page exports without a dialog, so its entry is
    # `Export` rather than `Export...`.
    session.add(_landing("SIN(x)"))
    entries = page.panes[1].say["menu"](_flat())
    assert [(entry["name"], entry["label"]) for entry in entries] == [
        ("variables.open", "Variables..."),
        ("range.set", "Set range..."),
        ("view.all", "View all"),
        ("view.home", "Home framing"),
        ("view.back", "Back"),
        ("trace", "Trace"),
        ("grid", "Grid"),
        ("legend", "Legend"),
        ("image.copy", "Copy image"),
        ("image.export", "Export"),
        ("clear", "Clear"),
        ("close", "Close"),
    ]
    formats = next(entry["items"] for entry in entries if entry["name"] == "image.export")
    assert [item["label"] for item in formats] == ["PNG", "SVG"]
    assert formats[0]["keys"] == ["Ctrl+S"]
    # Nothing from the desktop's menu is missing.
    assert [entry["name"] for entry in entries] == [
        row[0] for row in FLAT_CONTROLS if row[4] and row[0] not in _POINTED
    ]
    # Keys use the page's spelling, and separators fall where the description says.
    assert [entry["keys"][0] if entry["keys"] else "" for entry in entries] == [
        "", "", "a", "Home", "Backspace", "t", "g", "l", "Ctrl+C", "", "Delete", "q",
    ]
    assert [entry["name"] for entry in entries if entry["separated"]] == [
        "trace",
        "image.copy",
    ]


async def test_a_menu_is_read_off_the_pane_as_it_opens(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]

    def ticked(state):
        return [entry["label"] for entry in pane.say["menu"](state) if entry["checked"]]

    assert ticked(_flat()) == ["Grid", "Legend"]
    assert ticked(_flat(tracing=True, grid=False)) == ["Trace", "Legend"]


async def test_a_menu_raised_over_nothing_is_a_menu_about_the_view(
    session, page, solids
):
    """The page's `null` means no plot, in either kind of pane.

    Right-clicking empty canvas is the usual way to open a menu, and the snapshot
    then carries `null` for the plot. Treating it as a serial to look up would break
    the menu, so both pane kinds are checked.
    """
    session.add(_landing("SIN(x)"))
    session.add(_plotted("SIN(x y)", window=plots.WindowKind.THREE_D))
    flat, deep = page.panes[1], solids.panes[2]
    assert _labels(flat.say["menu"](_flat()))[:2] == ["Variables...", "Set range..."]
    assert _labels(deep.say["menu"](_deep()))[:2] == ["Variables...", "Home view"]
    # The per-plot entries are absent.
    assert "Remove #1  SIN(x)" not in _labels(flat.say["menu"](_flat()))
    assert _labels(flat.say["card"](_flat())) == []
    assert _labels(deep.say["card"](_deep())) == []


async def test_a_control_the_page_names_reaches_the_thing_it_names(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    for name in ("view.all", "trace", "grid", "legend", "image.copy", "image.export"):
        # The page sends `null`, not an omitted argument, for a valueless command.
        pane.say["command"](name, jsnull)
    assert pane.done == [
        "autoscale", ("reframe", (-2.2, 2.2, -1.1, 1.1), False),
        "trace", "grid", "legend", "copy", "export",
    ]
    # The zooms are keys without menu entries; the factor comes from
    # `plot/actions.py`.
    pane.say["command"]("view.zoom.in", None)
    pane.say["command"]("view.zoom.out", None)
    assert pane.done[-2:] == [("zoom", 0.5), ("zoom", 2.0)]
    # An unknown name (e.g. from a stale menu) is ignored rather than raising into
    # a click handler.
    pane.say["command"]("nothing.at.all", None)
    assert len(pane.done) == 9


async def test_home_is_the_framing_the_desktop_opens_on_with_the_lock_back_on(
    session, page
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    pane.say["command"]("view.home", None)
    # The pane is told the framing (from `plot/view.py`) and that Home relocks the
    # scales (from `plot/actions.py`), rather than working either out.
    assert pane.done[-1] == ("reframe", (-5.0, 5.0, -4.0, 4.0), True)


async def test_view_all_says_which_of_the_two_things_happened(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    pane.say["command"]("view.all", None)
    assert pane.message == "Framed on everything drawn"
    # The page supplies the bounds. Python decides how to fit and what to say.
    pane.framable = False
    pane.say["command"]("view.all", None)
    assert pane.message == "Nothing to frame yet"


async def test_a_solid_pane_offers_every_control_and_what_it_holds(session, solids):
    session.add(_plotted("SIN(x y)"))
    session.add(_plotted("x^2 - y^2", "#2"))
    pane = solids.panes[1]
    entries = pane.say["menu"](_deep())
    assert _labels(entries) == [
        "Variables...",
        "Home view",
        "Face the xy plane",
        "Face the xz plane",
        "Face the yz plane",
        "Rotate",
        "View all",
        "Double the box",
        "Halve the box",
        "Camera...",
        "Grid...",
        "Mesh",
        "Show",
        "Copy image",
        "Export",
        "Remove",
        "Clear",
        "Close",
    ]
    export = next(one for one in entries if one["name"] == "image.export")
    assert not export["items"] and export["keys"] == ["Ctrl+S"]
    # Nothing from the desktop's menu is missing, its submenu included.
    named = []
    for entry in entries:
        named.append(entry["name"])
        if entry["name"] == "show":
            named += [item["name"] for item in entry["items"]]
    assert named == [row[0] for row in SOLID_CONTROLS]
    # The submenu lists the pane's surfaces in order, and an item's value is its
    # position in that list.
    listing = _listing(entries)
    assert _labels(listing["items"]) == ["#1  SIN(x y)", "#2  x^2 - y^2"]
    pane.say["command"]("surface.remove", listing["items"][1]["value"])
    assert _labels(_listing(pane.say["menu"](_deep()))["items"]) == ["#1  SIN(x y)"]


async def test_the_camera_a_preset_looks_from_is_the_desktops(session, solids):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    # A fresh pane opens on the camera from `plot/actions.py`, and Home view
    # returns to it. A preset turns the camera without moving it (distance 0).
    assert pane.camera == (30.0, -60.0, 23.0)
    pane.say["command"]("camera.xz", None)
    assert pane.camera == (0.0, -90.0, 0.0)
    pane.say["command"]("camera.home", None)
    assert pane.camera == (30.0, -60.0, 23.0)
    # The rotation message names the stop key in the page's spelling.
    pane.say["command"]("camera.spin", None)
    assert pane.spinning == "Rotating - r stops it"


async def test_a_steps_camera_is_the_steps_alone_in_a_pane_too(session, solids, page):
    """As in a desktop window: the page keeps the camera a step's own replaced, and the
    next step without one turns back to it. A 2D pane has none, and takes a curve with
    one as any other."""
    session.add(_plotted("SIN(x y)", demonstrating=True))
    pane = solids.panes[1]
    # Turned by hand, which the page does without Python.
    pane.look(20.0, 10.0, 23.0)
    session.add(_plotted("x y", "#2", demonstrating=True))
    assert pane.camera == (20.0, 10.0, 23.0)
    above = plots.Camera(elevation=45.0, azimuth=165.0)
    session.add(_plotted("x^2", "#3", demonstrating=True, camera=above))
    assert pane.camera == (45.0, 165.0, 0.0)
    session.add(
        _plotted("y^2", "#4", demonstrating=True, camera=plots.Camera(45.0, 195.0))
    )
    assert pane.camera == (45.0, 195.0, 0.0)
    session.add(_plotted("x - y", "#5", demonstrating=True))
    assert pane.camera == (20.0, 10.0, 23.0)
    session.add(_landing("SIN(x)", window=plots.WindowKind.TWO_D, camera=above))
    assert [spec["name"] for spec in page.panes[2].plots.values()] == ["#1  SIN(x)"]


async def test_a_steps_frame_is_shown_at_equal_scales_in_a_pane_too(session, page):
    """As in a desktop window: the page frames the rectangle with the scales locked,
    and a later step without a frame leaves the view where it is."""
    framed = plots.Frame(-4.5, 4.5, -4.0, 4.5)
    session.add(_landing("SIN(x)", demonstrating=True, frame=framed))
    pane = page.panes[1]
    assert ("reframe", (-4.5, 4.5, -4.0, 4.5), True) in pane.done
    framings = sum(1 for done in pane.done if done[0] == "reframe")
    session.add(_landing("COS(x)", "#2", demonstrating=True, over=True))
    assert sum(1 for done in pane.done if done[0] == "reframe") == framings
    assert [spec["name"] for spec in pane.plots.values()] == [
        "#1  SIN(x)",
        "#2  COS(x)",
    ]


async def test_a_solids_legend_row_offers_the_menu_about_that_surface(session, solids):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    # Same entries, labels, and order as the desktop's legend menu.
    assert _labels(pane.say["card"](_deep(pointed=1))) == [
        "Draw as wire mesh",
        "Remove #1  SIN(x y)",
    ]
    pane.say["command"]("plot.remove", None)
    assert pane.plots == {}


async def test_one_surfaces_wire_is_its_own_exception_and_not_the_panes(
    session, solids
):
    heard = []
    session.events = heard.append
    session.add(_plotted("SIN(x y)"))
    session.add(_plotted("x^2 - y^2", "#2"))
    pane = solids.panes[1]
    pane.say["command"]("mesh", None)
    assert [spec["wire"] for spec in pane.plots.values()] == [True, True]
    heard.clear()
    # The row menu flips only this surface: the `mesh` button is unchanged and the
    # sticky preferences aren't updated, since a per-surface exception shouldn't
    # apply to the next surface.
    pane.say["card"](_deep(pointed=1))
    assert _labels(pane.say["card"](_deep(pointed=1))) == [
        "Draw solid",
        "Remove #1  SIN(x y)",
    ]
    pane.say["command"]("surface.wire", None)
    assert [spec["wire"] for spec in pane.plots.values()] == [False, True]
    assert pane.buttons["mesh"] is True
    assert heard == []
    # The entry label then reflects the surface's new state.
    assert _labels(pane.say["card"](_deep(pointed=1)))[0] == "Draw as wire mesh"


async def test_del_clears_a_solid_pane_and_takes_the_axis_names_with_it(
    session, solids
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    assert pane.axes == ("x", "y", "z")
    pane.say["command"]("clear", None)
    assert pane.plots == {}
    assert session.describe().windows[0].plots == ()


async def test_the_axes_of_a_solid_are_named_by_the_first_surfaces_expression(
    session, solids
):
    # An empty pane uses x, y, z; a surface renames the horizontal axes after its
    # variables.
    session.add(_landing("u^2 + v^2", kind=PlotKind.SURFACE, variables=("u", "v")))
    assert solids.panes[1].axes == ("u", "v", "z")


async def test_a_solids_box_and_axes_are_toggled_apart_by_their_keys(session, solids):
    # The page has a key and a method for each, as the desktop does.
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    keyed = {one["name"]: one["keys"] for one in pane.commands}
    assert (keyed["box"], keyed["axes"]) == (["b"], ["o"])
    for name in ("box", "axes"):
        pane.say["command"](name, None)
    assert pane.done[-2:] == ["box", "axes"]


async def test_a_solids_picture_leaves_the_pane_and_says_what_happened(
    session, solids
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    for name in ("image.copy", "image.export"):
        pane.say["command"](name, None)
    assert pane.done[-2:] == ["copy", "export"]
    # The messages are the same as a 2D pane's, since they're about the browser.
    pane.say["copied"]("", "")
    assert pane.message == "Copied the plot to the clipboard"
    pane.say["copied"]("", "NotAllowedError: Write permission denied")
    assert pane.message == (
        "The browser did not allow the clipboard:"
        " NotAllowedError: Write permission denied"
    )
    pane.say["exported"]("plot1.png", 1520, 1240, "")
    assert pane.message == "Downloaded plot1.png, 1520 by 1240 pixels"


# -- the two files the page draws with -----------------------------------------------
#
# These tests don't run JavaScript; they read the source of the page's two plotting
# modules. Python calls pane methods by name, and in JavaScript a field with the same
# name shadows the method: `this.named = true` beside `named(across, along, up)` would
# break axis naming. The fake page can't catch this, so the source is checked.

#: The page's files, which live outside the package that the page loads.
PAGE = Path(__file__).resolve().parent.parent / "web"

#: The desktop's window sources, read as text since no toolkit is installed here.
WINDOWS = Path(__file__).resolve().parent.parent / "src" / "rederive" / "plot" / "qt"

#: Page module, class name (shared by the backend and the page), and fake, for each
#: kind of pane.
DRAWN = (("plot2d.js", "Pane", FakePane), ("plot3d.js", "Solid", FakeSolid))


def _drawing(module, named):
    """The source of one class in one of the page's modules."""
    source = (PAGE / module).read_text(encoding="utf-8")
    start = source.index(f"\nclass {named} {{\n")
    return source[start : source.index("\n}\n", start)]


def _methods(body):
    """The methods a class declares (members at one indent level)."""
    return set(re.findall(r"^  (?:async )?([A-Za-z_$][\w$]*)\(", body, re.M))


def _fields(body):
    """The fields a class assigns on `this`, anywhere in its body."""
    return set(re.findall(r"this\.([A-Za-z_$][\w$]*)\s*=[^=]", body))


def _asked(named):
    """Every method a backend pane class calls on its page object, itself or in what it
    shares with the other kind of pane."""
    source = Path(backend.__file__).read_text(encoding="utf-8")
    called = set()
    base = "FlatWindow" if named == "Pane" else "SolidWindow"
    for opening in (f"\nclass {named}({base}, SlidingPane):\n", "\nclass SlidingPane(Sliding):\n"):
        start = source.index(opening)
        body = source[start : source.find("\n\nclass ", start + 1)]
        called |= set(re.findall(r"self\.page\.([A-Za-z_]\w*)\(", body))
    return called


@pytest.mark.parametrize("module, named, fake", DRAWN)
def test_no_field_of_a_pane_carries_the_name_of_one_of_its_methods(module, named, fake):
    """No pane field may share a name with a pane method.

    JavaScript has one namespace for both, so such a field silently replaces the
    method, and the call fails with an obscure "not callable" error through the
    proxy.
    """
    body = _drawing(module, named)
    assert _methods(body) & _fields(body) == set()


@pytest.mark.parametrize("module, named, fake", DRAWN)
def test_every_call_the_backend_makes_on_a_pane_is_one_the_pane_answers(
    module, named, fake
):
    """Every method the backend calls exists on both the real page and the fake."""
    called = _asked(named)
    assert called, "the backend calls into a pane by name, so there is a list"
    assert called <= _methods(_drawing(module, named))
    assert called <= {name for name in dir(fake) if not name.startswith("_")}


# -- the things about a pane that only its own source says -------------------------
#
# More source checks for page behavior invisible from Python, since the fake page has
# no DOM, pointer, focus, or size: focus handling, wheel zoom, initial pane shape,
# trace marker movement, and so on. Each of these has been broken before.


def _handler(source, opening):
    """The source of one event handler, from its listener to its closing brace."""
    body = source[source.index(opening) :]
    return body[: body.index("});")]


def _method(body, named):
    """The source of one method of a page class."""
    start = body.index(f"\n  {named}(")
    return body[start : body.index("\n  }\n", start)]


def test_a_press_on_a_menu_entry_is_cancelled_so_a_command_keeps_the_keyboard():
    """A dialog raised from a menu keeps the focus it set.

    After a press on something unfocusable (a menu entry, the space beside a field),
    the browser moves focus to the document once the handler has run. Unless the
    press is cancelled, a dialog opened from a menu loses focus on its first field,
    and the overlay ignores Enter and Escape.
    """
    controls_js = (PAGE / "controls.js").read_text(encoding="utf-8")
    assert "event.preventDefault();" in _handler(
        controls_js, "row.addEventListener('pointerdown'"
    )
    forms_js = (PAGE / "forms.js").read_text(encoding="utf-8")
    assert "event.preventDefault();" in _handler(
        forms_js, "overlay.addEventListener('pointerdown'"
    )


@pytest.mark.parametrize("module", ("plot2d.js", "plot3d.js"))
def test_a_tool_button_takes_the_keyboard_back_before_its_command_runs(module):
    """A tool button returns focus to the pane before running its command.

    A pressed button keeps focus, so the pane takes it back. Doing so after the
    command runs would steal focus from, e.g., the dialog `camera...` opens.
    """
    source = (PAGE / module).read_text(encoding="utf-8")
    run = _handler(source, "controls.bar(")
    assert run.index("this.element.focus()") < run.index("this.say.command(")


@pytest.mark.parametrize("module", ("plot2d.js", "plot3d.js"))
def test_a_drag_leaves_the_demo_pane_responsible_for_unused_keys(module):
    """After a pan or rotation the pane has focus. Plot commands still take
    precedence, but Space and Enter must reach the waiting demonstration.
    """
    pressed = _method((PAGE / module).read_text(encoding="utf-8"), "_pressed")
    assert "else if (this.stepping" in pressed
    assert pressed.index("this.say.command(") < pressed.index("this.say.stepped()")
    if module == "plot2d.js":
        assert "key === 'Enter' && this.tracing !== null" in pressed


def test_the_wheel_zooms_by_how_far_it_was_turned_rather_than_once_per_event():
    """Wheel zoom scales with scroll distance, not the number of events.

    A fixed factor per event suits a mouse (one event per detent) but compounds
    wildly on a trackpad, which sends many tiny events. So the factor is raised to
    the distance scrolled, in whatever unit the page reports, and one detent zooms
    about as much as on the desktop, where pyqtgraph scales by 1.02 per eighth of a
    degree and a detent is 15 degrees.
    """
    source = (PAGE / "plot2d.js").read_text(encoding="utf-8")
    listener = _handler(source, "over.addEventListener('wheel'")
    assert "wheeled(event)" in listener
    turned = source[source.index("function wheeled(event)") :]
    turned = turned[: turned.index("\n}\n")]
    assert "event.deltaY" in turned and "event.deltaMode" in turned
    factor = float(re.search(r"const WHEEL_FACTOR = ([\d.]+);", source).group(1))
    assert 0.8 < factor / 1.02**15 < 1.25


def test_a_trackpad_pinch_zooms_both_axes_where_ctrl_wheel_zooms_one():
    """A pinch arrives as a wheel event with `ctrlKey` and no Ctrl key down.

    Ctrl+wheel holds the height, so a pinch taken for one would stretch the picture
    sideways. The Ctrl key is followed on the document instead, and a pinch zooms
    both axes by exp(deltaY / 100), the inverse of Chromium's deltaY = -100 ln(scale),
    so that the picture stays under the fingers.
    """
    source = (PAGE / "plot2d.js").read_text(encoding="utf-8")
    listener = _handler(source, "over.addEventListener('wheel'")
    assert "event.ctrlKey && !controlDown" in listener
    assert "pinching ? pinched(event) : wheeled(event)" in listener
    assert "!event.ctrlKey || pinching" in listener
    wired = source[source.index("export function wire(") :]
    wired = wired[: wired.index("\n}\n")]
    assert "controlDown = event.ctrlKey" in wired
    assert "'keydown'" in wired and "'keyup'" in wired and "'blur'" in wired
    pinched = source[source.index("function pinched(event)") :]
    pinched = pinched[: pinched.index("\n}\n")]
    assert "Math.exp(" in pinched and "event.deltaY" in pinched
    assert int(re.search(r"const PINCH_PX = (\d+);", source).group(1)) == 100


def test_a_line_is_cut_to_a_band_around_the_picture_before_the_canvas_sees_it():
    """Curves and the trace hairline never reach the canvas at their raw coordinates.

    Chromium and Firefox draw nothing of a path with a point too far away, so
    `EXP(x^3)*x^8`, which is 1e59 at the edge of a fresh view, would leave the picture
    empty. Every segment is therefore cut to a band around the picture. The band has
    to stay in the page: samples are redrawn under other views as the user zooms.
    """
    body = _drawing("plot2d.js", "Pane")
    for named in ("_stroke", "_marker"):
        drawn = _method(body, named)
        assert "cut(" in drawn and "around(u)" in drawn
        ends = re.findall(r"ctx\.(?:moveTo|lineTo)\((.*)\);", drawn)
        assert ends and all(re.match(r"(from|to|line\[[01]\])\[0\], ", at) for at in ends)


def test_the_middle_button_pans_the_2d_pane_and_clicks_nothing():
    """A middle drag pans as a left one does, as in the desktop's 2D window, where
    pyqtgraph pans on both, and in the 3D views. A middle click does nothing there, so
    only a left press let go in place is a click on the picture here."""
    source = (PAGE / "plot2d.js").read_text(encoding="utf-8")
    pressed = source[source.index("over.addEventListener('pointerdown'") :]
    pressed = pressed[: pressed.index("\n    });\n")]
    panned = pressed.index("if (event.button === 0 || event.button === 1) {")
    assert pressed.index("panning = {", panned) < pressed.index("event.button === 2")
    assert "button: event.button" in pressed
    release = source[source.index("const release = (event) => {") :]
    release = release[: release.index("\n    };\n")]
    assert "panned.button === 0" in release
    assert release.index("panned.button === 0") < release.index("this._clicked(event)")


def test_the_3d_pane_turns_on_the_left_button_and_pans_on_the_other_two():
    """The mouse works as in the desktop's 3D window, where `View` pans in the view
    plane on the right and middle buttons; OrbitControls' own middle drag dollies."""
    source = (PAGE / "plot3d.js").read_text(encoding="utf-8")
    buttons = re.search(r"this\.controls\.mouseButtons = \{([^}]*)\}", source)
    assert buttons is not None
    mapped = dict(re.findall(r"(\w+): THREE\.MOUSE\.(\w+)", buttons.group(1)))
    assert mapped == {"LEFT": "ROTATE", "MIDDLE": "PAN", "RIGHT": "PAN"}


def test_a_fresh_pane_opens_no_flatter_than_a_fresh_window():
    """A fresh pane's aspect ratio is at least as tall as a fresh window's.

    x runs from -5 to 5 and y follows from equal scales, so the initial view depends
    on the picture's shape. A pane spends more space on chrome (its own title bar,
    wider tick-label gutters), so it must be relatively taller than a window. Only a
    browser can measure exactly how much; here we check it's at least as tall.
    """
    source = (PAGE / "plot2d.js").read_text(encoding="utf-8")
    pane = tuple(
        int(re.search(rf"const PANE_{name} = (\d+);", source).group(1))
        for name in ("WIDTH", "HEIGHT")
    )
    # Read by path rather than imported, since no toolkit is installed here.
    window = (WINDOWS / "window2d.py").read_text(encoding="utf-8")
    opens = re.search(r"self\.resize\((\d+), (\d+)\)", window)
    assert opens is not None, "the desktop window opens at a size, and this reads it"
    assert pane[1] / pane[0] >= int(opens[2]) / int(opens[1])


@pytest.mark.parametrize("module", ("plot2d.js", "plot3d.js"))
def test_a_pane_is_put_where_the_one_placement_says_and_not_where_it_likes(module):
    """Both pane kinds are positioned by the shared `place.js`.

    If each module placed its own panes, they would cascade separately and panes of
    different kinds would open on top of each other. The actual position depends on
    the viewport, which only a browser can measure.
    """
    source = (PAGE / module).read_text(encoding="utf-8")
    body = _drawing(module, "Pane" if module == "plot2d.js" else "Solid")
    assert "import * as place from './place.js';" in source
    assert "place.pane(pane, PANE_WIDTH, PANE_HEIGHT);" in _method(body, "_build")


def test_a_marker_on_a_function_follows_the_pointer_and_one_on_a_curve_does_not():
    """Trace on a function follows the pointer's x; on a parametric curve it doesn't.

    A parametric marker's position is a parameter value, which the pointer's x is
    not. `Window2D._moved` does the same on the desktop. Without this, trace mode
    would respond only to the keyboard.

    The pointer readout stays independent of the marker.
    """
    moved = _method(_drawing("plot2d.js", "Pane"), "_pointed")
    assert "if (this.tracing !== null) return;" not in moved
    riding = moved.index("this.tracing !== null")
    assert "PARAMETRIZED.has(plot.kind)" in moved[riding:]
    assert "this.traceAt = at.x" in moved[riding:]
    assert "this._retrace()" in moved[riding:]
    assert "this.readout.textContent" in moved and "this.said(" not in moved


def test_the_legend_card_stands_in_the_corner_a_plot_window_stands_it_in():
    """The legend card is in the top left in both the page and the desktop window.

    Legend position is CSS on one side and a widget move on the other, with no shared
    definition, so the sources are compared. They have drifted apart before.
    """
    card = re.search(
        r"\.plot-legend \{(.*?)\n  \}", (PAGE / "index.html").read_text("utf-8"), re.S
    )
    assert card is not None, "the page styles its legend card in one rule"
    assert re.search(r"^\s*left:", card.group(1), re.M)
    assert re.search(r"^\s*top:", card.group(1), re.M)
    assert "right:" not in card.group(1) and "bottom:" not in card.group(1)
    window = (WINDOWS / "window2d.py").read_text(encoding="utf-8")
    placed = window[window.index("def _place_legend") :]
    assert "topLeft()" in placed[: placed.index("\n    def ")]


@pytest.mark.parametrize("module, named, fake", DRAWN)
def test_the_names_written_into_an_exported_picture_stand_where_the_card_does(
    module, named, fake
):
    """Exported pictures paint the plot names at the left, as the legend card stands.

    The card is a DOM element, not part of the canvas, so the names are painted
    separately when exporting: over a 2D picture's corner, and in a strip above a 3D
    picture.
    """
    body = _method(_drawing(module, named), "_namePlots")
    assert "ctx.textAlign = 'left';" in body
    assert "ctx.fillText(plot.name, LEGEND_MARGIN_PX * ratio, down);" in body


def test_the_trace_chip_stays_inside_the_picture_wherever_the_marker_is():
    """The trace chip is hidden or clamped so it never leaves the plot area.

    The ring and hairline are drawn on the clipped canvas, but the chip is a DOM
    element that nothing clips, so it would otherwise overlap the tool row. It is
    hidden when its point is outside the plot and clamped near edges. The reading
    stays on the status line either way.
    """
    body = _method(_drawing("plot2d.js", "Pane"), "_chip")
    hidden = body.index("chip.style.display = 'none';")
    assert "u.bbox.left" in body[:hidden] and "u.bbox.top" in body[:hidden]
    assert body.count("clamp(") == 2


def test_the_page_calls_the_same_two_kinds_parametrized_that_the_protocol_does():
    """The page's set of parametrized kinds matches `plot/protocol.py`.

    Whether a kind is traced by parameter or by x decides what the pointer, arrow
    keys, and clicks do.
    """
    source = (PAGE / "plot2d.js").read_text(encoding="utf-8")
    named = re.search(r"const PARAMETRIZED = new Set\(\[([^\]]*)\]\);", source)
    assert named is not None, "the page names the parametrized kinds in one place"
    spelled = {
        re.search(rf"const {name.strip()} = '([^']+)';", source).group(1)
        for name in named.group(1).split(",")
    }
    assert spelled == {str(kind) for kind in plots.PARAMETRIZED}


# -- the commands that are more than a menu entry ----------------------------------
#
# 2D commands involving a history, a form, a choice, or an export. In each, the view
# stays on the page, messages and arithmetic stay in Python, and typed input is parsed
# only by the engine. The tests check that each command splits the work this way.


async def test_backspace_steps_back_through_where_the_view_has_been(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    # A drag reports only where the view was before it moved. The history is kept
    # in Python, using `plot/view.py`.
    pane.say["remembered"](-5.0, 5.0, -4.0, 4.0)
    pane.shown = [-1.0, 1.0, -1.0, 1.0, 800.0, 640.0]
    pane.say["command"]("view.back", None)
    assert pane.done[-1] == ("reframe", (-5.0, 5.0, -4.0, 4.0), False)
    pane.say["command"]("view.forward", None)
    assert pane.done[-1] == ("reframe", (-1.0, 1.0, -1.0, 1.0), False)
    # Stepping past the end of the history leaves the view alone.
    standing = len(pane.done)
    pane.say["command"]("view.forward", None)
    assert len(pane.done) == standing


async def test_a_double_click_puts_what_it_landed_on_in_the_middle_of_the_view(
    session, page
):
    """The page's equivalent of the desktop's `center_on`.

    The page detects the double click; `plot/actions.py` does the rest. The view
    keeps its size, and the old framing is pushed so Backspace returns to it.
    """
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    pane.shown = [-5.0, 5.0, -4.0, 4.0, 800.0, 640.0]
    pane.say["centred"](2.0, 1.0)
    # The scale lock stays on since the view wasn't resized; fitting framings
    # release it.
    assert pane.done[-1] == ("reframe", (-3.0, 7.0, -3.0, 5.0), True)
    pane.say["command"]("view.back", None)
    assert pane.done[-1] == ("reframe", (-5.0, 5.0, -4.0, 4.0), False)


async def test_a_typed_range_is_read_by_the_engine_so_minus_pi_is_an_answer(
    session, page, engine
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    await drain(page, engine)
    engine.sent.clear()
    # `Set range...` shows the form from `plot/forms.py`, prefilled from the current
    # view so changing one edge leaves the others right.
    pane.say["command"]("range.set", None)
    assert pane.form["name"] == "range"
    assert [one["label"] for one in pane.form["fields"]] == [
        "Left",
        "Right",
        "Bottom",
        "Top",
    ]
    assert pane.values == ("-5", "5", "-4", "4")
    # Input is parsed here and evaluated by the worker, so the fields accept
    # expressions, as on the desktop.
    engine.answers.append(_worth(["-π", "π", "-1", "1"]))
    pane.say["typed"]("range", ["-π", "π", "-1", "1"])
    await settle()
    _, method, request = engine.sent[-1]
    assert method == asking.NUMBERS
    assert len(request.nodes) == 4
    assert pane.done[-1] == ("reframe", (-np.pi, np.pi, -1.0, 1.0), False)
    assert pane.message.startswith("Showing -3.14159 ≤ x ≤ 3.14159")


async def test_set_range_offers_typed_bounds_as_typed_until_the_view_moves(
    session, page, engine
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    await drain(page, engine)
    texts = ["-π/2", "π + π", "3/10", "1/3"]
    engine.answers.append(_worth(texts))
    pane.say["typed"]("range", texts)
    await settle()
    pane.say["command"]("range.set", None)
    assert pane.values == ("-π/2", "2π", "0.3", "1/3")
    # Applied unchanged, they frame the same view and are offered the same way.
    engine.answers.append(_worth(list(pane.values)))
    pane.say["typed"]("range", list(pane.values))
    await settle()
    pane.say["command"]("range.set", None)
    assert pane.values == ("-π/2", "2π", "0.3", "1/3")
    # A zoom on the page moves every edge, and the form offers numbers again.
    (left, right), (low, high) = (-np.pi / 2, 2 * np.pi), (0.3, 1 / 3)
    pane.shown = [left / 2, right / 2, low / 2, high / 2, *pane.shown[4:]]
    pane.say["command"]("range.set", None)
    assert not any(glyph in text for text in pane.values for glyph in "π/")


async def test_a_parametric_plot_in_degree_mode_opens_on_one_turn_of_degrees(
    session, page, engine
):
    degrees = Context(angle=Angle.DEGREE)
    session.add(
        _landing(
            "[COS(t), SIN(t)]",
            kind=PlotKind.PARAMETRIC,
            variables=("t",),
            context=degrees,
        )
    )
    await drain(page, engine)
    assert page.panes[1].parameters == (1, "Parameter t ▾", "-180", "180")


async def test_a_zoomed_in_view_is_offered_as_bounds_that_read_back(
    session, page, engine
):
    # In e-notation, `2.5e-07` would read as `2.5*e - 7` in Character mode, so tiny
    # bounds are written as the app writes such numbers, and applying them unchanged
    # frames the same view.
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    await drain(page, engine)
    pane.shown = [1e-7, 2.5e-7, -1e-6, 1e-6, *pane.shown[4:]]
    pane.say["command"]("range.set", None)
    assert pane.values == ("10^-7", "2.5*10^-7", "-10^-6", "10^-6")
    engine.answers.append(_worth(pane.values))
    pane.say["typed"]("range", list(pane.values))
    await settle()
    _, edges, _ = pane.done[-1]
    assert edges == pytest.approx((1e-7, 2.5e-7, -1e-6, 1e-6))
    assert pane.message.startswith("Showing 1e-07 ≤ x ≤ 2.5e-07")


async def test_a_narrow_view_far_from_the_origin_keeps_two_bounds(
    session, page, engine
):
    # Six digits would write both ends as `10^6`; the bounds get the digits their span
    # needs, so applying them unchanged frames the same view.
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    await drain(page, engine)
    pane.shown = [1e6, 1e6 + 1e-3, -1.0, 1.0, *pane.shown[4:]]
    pane.say["command"]("range.set", None)
    assert pane.values == ("1000000", "1000000.001", "-1", "1")
    engine.answers.append(_worth(pane.values))
    pane.say["typed"]("range", list(pane.values))
    await settle()
    _, edges, _ = pane.done[-1]
    assert edges == pytest.approx((1e6, 1e6 + 1e-3, -1.0, 1.0), abs=1e-9)


@pytest.mark.parametrize(
    ("texts", "worth", "said"),
    [
        (["(", "5", "-4", "4"], None, "The bounds are expressions, like -π or 2π"),
        (
            ["1/0", "5", "-4", "4"],
            (float("nan"), 5.0, -4.0, 4.0),
            "The bounds have to be worth numbers, like -π or 2π",
        ),
        (
            ["5", "-5", "-4", "4"],
            (5.0, -5.0, -4.0, 4.0),
            "A range runs from a lower bound to a higher one",
        ),
    ],
)
async def test_a_range_that_is_not_one_says_in_what_way(
    session, page, engine, texts, worth, said
):
    # Every invalid range gets a message. Unparsable text never reaches the worker;
    # non-numeric and backwards ranges each have their own message.
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    await drain(page, engine)
    engine.sent.clear()
    if worth is not None:
        engine.answers.append(_paired(worth))
    pane.say["typed"]("range", texts)
    await settle()
    assert pane.message == said
    assert len(engine.sent) == (0 if worth is None else 1)
    assert not any(one[0] == "reframe" for one in pane.done if isinstance(one, tuple))


async def test_del_clears_the_pane_and_takes_the_axis_names_with_it(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    assert pane.axes == ("x", "#1")
    pane.say["command"]("clear", None)
    assert pane.plots == {}
    assert pane.axes == ("", "")
    assert session.describe().windows[0].plots == ()


async def test_the_axes_are_named_after_what_is_plotted_against(session, page):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    assert pane.axes == ("x", "#1")
    # With two curves, the y axis is left unnamed; the legend lists them.
    session.add(_landing("COS(x)", "#2"))
    assert pane.axes == ("x", "")


async def test_the_point_size_menu_offers_the_sizes_and_is_sticky(session, page):
    heard = []
    session.events = heard.append
    session.add(_landing("[[1, 2], [3, 4]]", kind=PlotKind.DATA, variables=()))
    pane = page.panes[1]
    sizes = next(
        entry
        for entry in pane.say["menu"](_flat(pointed=1))
        if entry["name"] == "points.size"
    )
    assert [item["label"] for item in sizes["items"]] == ["3 px", "5 px", "8 px", "12 px"]
    pane.say["command"]("points.size", sizes["items"][2]["value"])
    assert pane.plots[1]["size"] == 8.0
    assert heard[-1] == plots.Preferred(plots.Prefer(point_size=8.0))


async def test_equal_scales_is_a_control_and_the_page_is_the_side_that_holds_it(
    session, page
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    # A tool row button rather than a menu entry, so its state is always visible.
    assert ("1:1", "Equal scales on both axes") == next(
        (one["bar"], one["hint"])
        for one in pane.commands
        if one["name"] == "scales.equal"
    )
    pane.say["command"]("scales.equal", None)
    # The lock is view state (rubber-band zoom releases it), so the page flips it
    # and the menu reads it back from the snapshot.
    assert pane.done[-1] == "equalize"


async def test_variables_is_a_2d_toolbar_button_between_polar_and_clear(
    session, page, solids
):
    session.add(_landing("SIN(x)"))
    session.add(_plotted("x*y", window=plots.WindowKind.THREE_D))
    flat = page.panes[1]
    buttons = [
        one["bar"]
        for one in sorted(flat.commands, key=lambda one: one["order"])
        if one["bar"]
    ]
    assert buttons == ["1:1", "polar", "variables...", "clear"]
    flat.say["command"]("variables.open", None)
    assert flat.editor
    assert next(
        one for one in solids.panes[2].commands if one["name"] == "variables.open"
    )["bar"] == ""


async def test_a_picture_that_left_the_pane_says_so_and_a_refused_one_says_why(
    session, page
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    pane.say["copied"]("", "")
    assert pane.message == "Copied the plot to the clipboard"
    # While tracing, the traced point is copied instead, so it can be pasted into
    # the algebra window.
    pane.say["copied"]("[1.000000, 0.841471]", "")
    assert pane.message == "Copied [1.000000, 0.841471]"
    # Chromium requires permission to copy images, and a silently failed copy would
    # look like an unbound key, so the refusal is reported.
    pane.say["copied"]("", "NotAllowedError: Write permission denied")
    assert pane.message == (
        "The browser did not allow the clipboard:"
        " NotAllowedError: Write permission denied"
    )


async def test_an_export_is_a_download_and_says_what_size_of_picture_it_was(
    session, page
):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    # A PNG rather than the desktop's vector file; the message gives its size.
    pane.say["exported"]("plot1.png", 1440, 1000, "")
    assert pane.message == "Downloaded plot1.png, 1440 by 1000 pixels"
    pane.say["exported"]("plot1.png", 0, 0, "the download was blocked")
    assert pane.message == "The browser refused the download: the download was blocked"


async def test_the_parameter_range_is_a_strip_the_engine_reads(session, page, engine):
    session.add(_landing("SIN(x)"))
    pane = page.panes[1]
    # The strip comes from `plot/forms.py` and is only shown when there's a
    # parametric plot.
    assert pane.strip["name"] == "trange"
    assert pane.parameters == (None, "", "")
    session.add(
        _landing("[COS(t), SIN(t)]", "#2", kind=PlotKind.PARAMETRIC, variables=("t",))
    )
    # One turn, written as the exact values it is.
    assert pane.parameters == (2, "Parameter t ▾", "-π", "π")
    await drain(page, engine)
    engine.sent.clear()
    # Typed bounds are expressions, and the plot is resampled over them.
    pane.say["ranged"](2, "0", "2π")
    await settle()
    assert engine.sent[0][2].model.bounds is not None
    # An unparsable bound is refused with a message naming the parameter, and the
    # fields revert to the actual range.
    pane.say["ranged"](2, "(", "2π")
    assert pane.message == "The t bounds are expressions, like -π or 2π"
    assert pane.parameters == (2, "Parameter t ▾", "-π", "π")
    # The fields show the range the sampling returned, formatted by Python, with the
    # exact values the worker found for its ends.
    pane.say["spanned"](2, 0.0, 2 * np.pi, ["0", "2π"])
    assert pane.parameters == (2, "Parameter t ▾", "0", "2π")
    pane.say["spanned"](2, 0.0, 6.28318)
    assert pane.parameters == (2, "Parameter t ▾", "0", "6.28318")


async def test_copy_image_is_heard_as_an_event_rather_than_as_a_key(session, page):
    # The only control not bound as a key: cancelling the Ctrl+C keydown would
    # cancel the browser's copy event, so the page listens for `copy` instead.
    session.add(_landing("SIN(x)"))
    offered = {one["name"]: one for one in page.panes[1].commands}
    assert offered["image.copy"]["event"] == "copy"
    assert offered["image.copy"]["keys"] == ["Ctrl+C"]
    assert [one["name"] for one in offered.values() if one["event"]] == ["image.copy"]


async def settle():
    """Let whatever the executor queued reach the worker.

    Requests are posted from a coroutine, since a booting worker must be awaited.
    In a browser the event loop runs constantly; here it must be turned by hand.
    """
    await asyncio.sleep(0)


async def drain(page, engine):
    """Answer for everything in flight, so the queue empties."""
    for _ in range(20):
        await settle()
        if not engine.sent:
            return
        number = engine.sent[-1][0]
        before = len(engine.sent)
        page.handlers["landed"](number, "")
        await settle()
        if len(engine.sent) == before:
            return


# -- what the worker makes of a request --------------------------------------------


def test_narrow_samples_keep_their_coordinates_and_are_visible():
    answer = _answered(_sample("1000*(x-1000000)", xrange=(1e6, 1e6 + 0.001)))
    assert np.unique(answer["xs"]).size == answer["xs"].size > 100
    assert not answer["outside"]
    points = _answered(_sample("[[-20,-20],[20,20]]", PlotKind.DATA, ()))
    assert points["outside"] and points["bounds"] == [-20, 20, -20, 20]


def test_a_curve_comes_back_as_two_arrays_of_double_precision():
    answer = _answered(_sample("SIN(x)"))
    assert answer["shape"] == "stroke"
    assert answer["xs"].dtype == np.float64
    assert answer["ys"].dtype == np.float64
    assert answer["xs"].ndim == 1 and answer["xs"].flags["C_CONTIGUOUS"]
    assert answer["xs"].size == answer["ys"].size > 100
    assert np.allclose(answer["ys"], np.sin(answer["xs"].astype(np.float64)), atol=1e-6)


def test_a_curve_is_sampled_over_the_view_it_was_asked_about():
    answer = _answered(_sample("x^2", xrange=(10.0, 20.0)))
    assert float(answer["xs"].min()) == pytest.approx(10.0)
    assert float(answer["xs"].max()) == pytest.approx(20.0)


def test_the_rectangle_a_curve_wants_comes_back_with_it():
    answer = _answered(_sample("x", xrange=(-1.0, 3.0)))
    left, right, low, high = answer["bounds"]
    assert (left, right) == pytest.approx((-1.0, 3.0))
    assert (low, high) == pytest.approx((-1.0, 3.0))


def test_a_curve_with_nothing_real_in_view_says_so_rather_than_drawing_nothing():
    answer = _answered(_sample("SQRT(x)", xrange=(-10.0, -1.0)))
    assert answer["empty"] is True
    assert "no real values" in answer["words"]


def test_a_pole_comes_back_as_a_gap_and_not_as_a_stroke():
    answer = _answered(_sample("1/x"))
    assert np.isnan(answer["ys"]).any()


def test_a_data_plot_is_the_columns_of_its_matrix():
    answer = _answered(
        _sample("[[1, 2], [3, 4]]", kind=PlotKind.DATA, variables=())
    )
    assert list(answer["xs"]) == [1.0, 3.0]
    assert list(answer["ys"]) == [2.0, 4.0]


def test_a_parametric_pair_comes_back_as_a_path_and_its_range():
    answer = _answered(
        _sample("[COS(t), SIN(t)]", kind=PlotKind.PARAMETRIC, variables=("t",))
    )
    assert answer["trange"] == pytest.approx([-np.pi, np.pi])
    # With the texts of its ends' exact values, which the fields show.
    assert answer["spelled"] == ["-π", "π"]
    radius = np.hypot(answer["xs"].astype(np.float64), answer["ys"].astype(np.float64))
    assert np.allclose(radius[np.isfinite(radius)], 1.0, atol=1e-5)
    # Each sample's parameter value is sent along, so a click on a self-crossing
    # curve can snap to the nearest sample and continue from its parameter.
    assert answer["ts"].shape == answer["xs"].shape
    turned = answer["ts"].astype(np.float64)
    assert np.allclose(np.cos(turned), answer["xs"].astype(np.float64), atol=1e-5)
    assert np.all(np.diff(turned) >= 0)


def _radii(answer):
    """The distances from the origin of the points of a stroke."""
    radius = np.hypot(answer["xs"].astype(np.float64), answer["ys"].astype(np.float64))
    return radius[np.isfinite(radius)]


def test_a_polar_curve_is_composed_where_the_numbers_are():
    # r = 2 is a circle of radius 2; the worker converts to x and y itself.
    answer = _answered(_sample("2", variables=("θ",), polar=True))
    assert np.allclose(_radii(answer), 2.0, atol=1e-5)


def test_a_polar_curve_in_degrees_turns_by_degrees():
    answer = _answered(
        _sample(
            "θ",
            variables=("θ",),
            context=Context(angle=Angle.DEGREE),
            degrees=True,
            polar=True,
        )
    )
    # θ runs to 180 degrees, so the radius reaches 180 rather than π.
    assert float(np.nanmax(_radii(answer))) == pytest.approx(180.0, rel=1e-3)


def test_an_equation_solved_for_a_variable_is_a_polar_curve_in_polar_coordinates():
    # `x = 1` is the circle of radius 1, as Derive draws it, and is traced along θ.
    answer = _answered(_sample("x = 1", PlotKind.IMPLICIT, ("x",), polar=True))
    assert answer["trange"] == pytest.approx([-np.pi, np.pi])
    assert np.allclose(_radii(answer), 1.0, atol=1e-5)


def test_the_rest_is_read_in_polar_coordinates_too():
    # A pair is [r, θ], and so is a point.
    spiral = _answered(_sample("[t, t]", PlotKind.PARAMETRIC, ("t",), polar=True))
    assert float(_radii(spiral).max()) == pytest.approx(np.pi, rel=1e-5)
    points = _answered(
        _sample("[[1, 0], [2, π/2]]", PlotKind.DATA, (), polar=True)
    )
    assert list(points["xs"]) == pytest.approx([1.0, 0.0], abs=1e-6)
    assert list(points["ys"]) == pytest.approx([0.0, 2.0], abs=1e-6)
    # `y - SIN(x) = 0` is the circle `r = SIN(θ)` about (0, 1/2), as `y = SIN(x)` is.
    contour = _answered(
        _sample("y - SIN(x) = 0", PlotKind.IMPLICIT, ("x", "y"), polar=True)
    )
    xs, ys = contour["xs"].astype(np.float64), contour["ys"].astype(np.float64)
    real = np.isfinite(xs)
    assert np.allclose(np.hypot(xs[real], ys[real] - 0.5), 0.5, atol=0.02)
    # A region is shaded where r is not negative: `r < 1` is the unit disk.
    disk = _answered(
        _sample("r < 1", PlotKind.REGION, ("r",), polar=True, size=(41.0, 41.0))
    )
    nx, ny = disk["nx"], disk["ny"]
    inside = np.asarray(disk["mask"], dtype=bool).reshape(ny, nx)[::-1].T
    xs = np.linspace(VIEW[0], VIEW[1], nx)
    ys = np.linspace(VIEW[0], VIEW[1], ny)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    assert np.array_equal(inside, np.hypot(grid_x, grid_y) < 1)


def test_a_polar_curve_traced_says_the_coordinate_its_expression_gives():
    table = sampler.methods(lambda _partial: None)
    model = _plot("θ = π/2", PlotKind.IMPLICIT, ("θ",))
    model.reread(True)
    request = asking.Trace(pane=1, plot=1, generation=1, model=model, at=2.0)
    answer = table[asking.TRACE](request)
    assert "r = 2.000000   θ = 1.570796" in answer["words"]
    assert (answer["x"], answer["y"]) == pytest.approx((0.0, 2.0), abs=1e-9)


def test_an_implicit_curve_comes_back_as_a_contour():
    answer = _answered(
        _sample("x^2 + y^2 = 4", kind=PlotKind.IMPLICIT, variables=("x", "y"))
    )
    xs = answer["xs"].astype(np.float64)
    ys = answer["ys"].astype(np.float64)
    real = np.isfinite(xs) & np.isfinite(ys)
    assert real.any()
    assert np.allclose(np.hypot(xs[real], ys[real]), 2.0, atol=0.05)


def test_a_logarithmic_spiral_has_no_stroke_along_the_branch_cut():
    # The imaginary part jumps by a turn on the negative x axis. Only the outer
    # end of the spiral meets it, at x = -exp(π).
    answer = _answered(
        _sample(
            "RE(LN(x + #i*y)) = IM(LN(x + #i*y))",
            PlotKind.IMPLICIT,
            ("x", "y"),
            xrange=(-25.0, 5.0),
            yrange=(-2.0, 9.0),
        )
    )
    xs, ys = answer["xs"], answer["ys"]
    assert np.flatnonzero(np.isnan(xs)).tolist() == [xs.size - 1]
    assert np.nanmin(xs) == pytest.approx(-np.exp(np.pi), abs=0.1)
    assert np.nanmin(ys) < -0.3
    assert not np.any((xs < -1) & (xs > -22) & (np.abs(ys) < 0.1))


def test_an_implicit_curve_with_no_solution_in_view_says_so():
    answer = _answered(
        _sample(
            "x^2 + y^2 = 4",
            kind=PlotKind.IMPLICIT,
            variables=("x", "y"),
            xrange=(10.0, 20.0),
            yrange=(10.0, 20.0),
        )
    )
    assert answer["empty"] is True
    assert "no solutions in view" in answer["words"]


def test_a_region_comes_back_as_one_byte_a_cell_over_its_rectangle():
    answer = _answered(_sample("y > x", kind=PlotKind.REGION, variables=("x", "y")))
    assert answer["shape"] == "region"
    assert answer["mask"].dtype == np.uint8
    assert answer["mask"].size == answer["nx"] * answer["ny"]
    grid = answer["mask"].reshape(answer["ny"], answer["nx"])
    # Rows run top to bottom, like an image: the top-left corner is high y and low
    # x, where y > x holds.
    assert grid[0, 0] == 1
    assert grid[-1, -1] == 0


def test_an_expression_that_will_not_evaluate_answers_with_what_went_wrong():
    answer = _answered(_sample("SIN(x)", variables=("x",), kind=PlotKind.PARAMETRIC))
    assert answer["trouble"]
    assert "two expressions" in answer["trouble"]


def test_a_trace_that_cannot_rebuild_its_curve_still_replies():
    table = sampler.methods(lambda _partial: None)
    model = _plot("SIN(x)", variables=("x",), kind=PlotKind.PARAMETRIC)
    request = asking.Trace(pane=1, plot=1, generation=1, model=model, at=1.0)
    answer = table[asking.TRACE](request)
    assert not answer["found"] and "two expressions" in answer["words"]


def test_a_reading_is_the_functions_own_value_and_its_sentence():
    table = sampler.methods(lambda _partial: None)
    answer = table[asking.TRACE](
        asking.Trace(pane=1, plot=1, generation=1, model=_plot("SIN(x)"), at=1.0)
    )
    assert answer["found"] is True
    assert answer["y"] == pytest.approx(np.sin(1.0))
    assert answer["point"] == "[1.000000, 0.841471]"
    assert answer["words"] == "Tracing #1  SIN(x)   x = 1.000000   y = 0.841471"


def test_a_reading_off_the_end_of_a_curve_is_an_answer_and_not_an_error():
    table = sampler.methods(lambda _partial: None)
    answer = table[asking.TRACE](
        asking.Trace(pane=1, plot=1, generation=1, model=_plot("SQRT(x)"), at=-1.0)
    )
    assert answer["found"] is False
    assert "not real and finite at x = -1.000000" in answer["words"]


def test_a_feature_scan_finds_the_roots_and_names_them():
    table = sampler.methods(lambda _partial: None)
    answer = table[asking.FEATURES](
        asking.Features(
            pane=1,
            plot=1,
            generation=1,
            model=_plot("SIN(x)"),
            others=(),
            xrange=VIEW,
            yrange=VIEW,
            size=CANVAS,
        )
    )
    roots = [one for one in answer["features"] if one["words"].startswith("root")]
    assert [round(one["x"], 6) for one in roots] == [
        pytest.approx(-np.pi, abs=1e-5),
        pytest.approx(0.0, abs=1e-5),
        pytest.approx(np.pi, abs=1e-5),
    ]


def test_a_feature_scan_names_the_curve_a_crossing_is_with():
    table = sampler.methods(lambda _partial: None)
    answer = table[asking.FEATURES](
        asking.Features(
            pane=1,
            plot=1,
            generation=1,
            model=_plot("SIN(x)"),
            others=(_plot("COS(x)"),),
            xrange=VIEW,
            yrange=VIEW,
            size=CANVAS,
        )
    )
    crossings = [one for one in answer["features"] if "intersection" in one["words"]]
    assert crossings
    assert "intersection with #1  COS(x)" in crossings[0]["words"]


# -- the closure cache --------------------------------------------------------------


def test_the_same_expression_is_lambdified_once_however_often_it_is_drawn():
    held = sampler.Closures()
    first = sampler._riding(held, _plot("SIN(x)"))
    assert first.closure is None
    sampler._sampled(held, _sample("SIN(x)"), lambda _partial: None)
    second = sampler._riding(held, _plot("SIN(x)"))
    assert second.closure is not None


def test_the_cache_is_keyed_by_content_and_not_by_who_asked():
    held = sampler.Closures()
    sampler._sampled(held, _sample("SIN(x)"), lambda _partial: None)
    # Another pane, another plot, another generation - the same expression.
    elsewhere = asking.Sample(
        pane=9,
        plot=4,
        generation=17,
        model=_plot("SIN(x)"),
        xrange=VIEW,
        yrange=VIEW,
        size=CANVAS,
    )
    assert sampler._riding(held, elsewhere.model).closure is not None


def test_a_pair_cached_in_one_pane_is_placed_by_the_coordinates_of_another():
    # The cache holds a pair's coordinates, which each pane places in its own
    # coordinates: [t, t] is a spiral in a polar pane and a line in a Cartesian one.
    held = sampler.Closures()

    def placed(polar):
        request = _sample("[t, t]", PlotKind.PARAMETRIC, ("t",), polar=polar)
        return sampler._sampled(held, request, lambda _partial: None)

    spiral, line = placed(True), placed(False)
    assert float(np.nanmax(np.abs(spiral["ys"]))) < 2.0
    real = np.isfinite(line["xs"])
    assert np.allclose(line["xs"][real], line["ys"][real])


def test_two_readings_of_one_tree_are_two_entries():
    # `x^2 + y^2 = 4` is a difference as a contour and a truth value as a region;
    # confusing the two would shade the wrong side of the curve.
    held = sampler.Closures()
    contoured = _plot("x^2 + y^2 = 4", PlotKind.IMPLICIT, ("x", "y"))
    shaded = _plot("x^2 + y^2 = 4", PlotKind.REGION, ("x", "y"))
    assert held.keyed(contoured, ("x", "y"), "difference") != held.keyed(
        shaded, ("x", "y"), "mask"
    )


def test_the_cache_forgets_the_oldest_rather_than_growing_forever():
    held = sampler.Closures(held=2)
    for name in "abc":
        held.put(name.encode(), name)
    assert held.get(b"a") is None
    assert held.get(b"c") == "c"


# -- the whole of it, over an inline executor ----------------------------------------


async def test_the_five_calls_answer_as_the_app_expects_them_to(page, solids, engine):
    from rederive.web.plots import WebPlots

    plots_object = WebPlots(page, solids, engine)
    placed = await plots_object.add(_landing("SIN(x)"))
    assert placed == plots.Placed(1, replaced=False)
    again = await plots_object.add(_landing("COS(x)", "#1"))
    assert again == plots.Placed(1, replaced=True)
    assert len(plots_object.describe()) == 1
    plots_object.shutdown()
    assert page.stopped == 1


async def test_a_solid_opens_a_pane_of_its_own_beside_the_flat_ones(
    page, solids, engine
):
    from rederive.web.plots import WebPlots

    plots_object = WebPlots(page, solids, engine)
    await plots_object.add(_landing("SIN(x)"))
    surface = _landing("x*y", kind=PlotKind.SURFACE, variables=("x", "y"))
    # The active pane is flat, and the surface has no reading in it.
    with pytest.raises(PlotError, match="#1 needs a 3D window: Plot 3D opens one"):
        await plots_object.add(surface)
    assert await plots_object.open(plots.WindowKind.THREE_D) == plots.Placed(2)
    await plots_object.add(surface)
    assert list(page.panes) == [1]
    assert list(solids.panes) == [2]
    assert [one.kind for one in plots_object.describe()] == ["2D", "3D"]


# -- a pane a solid stands in ------------------------------------------------------


def _solid(text, label="#1", variables=("x", "y"), context=None):
    """A surface as sent to the worker."""
    return Surface(
        worksheet=1,
        label=label,
        text=text,
        kind=PlotKind.SURFACE,
        node=parsed(text),
        context=context or Context(),
        options=plots.Options(variables=variables),
    )


def _grid(text, grid=(16, 16), domain=(-5.0, 5.0), zrange=None, **keywords):
    """A grid request; a given `zrange` stands in a box whose floor is the domain."""
    return asking.Grid(
        pane=1,
        plot=1,
        generation=1,
        model=_solid(text, **keywords),
        xdomain=domain,
        ydomain=domain,
        grid=grid,
        box=None if zrange is None else (domain, domain, zrange),
    )


#: The default domain of a pane, as the six numbers of a box begin.
DOMAIN = (-5.0, 5.0, -5.0, 5.0)


def _standing(request):
    """Run one grid evaluation as the worker would."""
    table = sampler.methods(lambda _partial: None)
    return table[asking.GRID](request)


def _plotted(text, label="#1", **keywords):
    return _landing(
        text, label=label, kind=PlotKind.SURFACE, variables=("x", "y"), **keywords
    )


async def test_a_surface_opens_a_pane_of_its_own_and_lands_in_it(session, solids, page):
    assert session.add(_plotted("SIN(x y)")) == plots.Placed(1)
    assert page.panes == {}
    pane = solids.panes[1]
    assert pane.presented == 1
    assert pane.title == "SIN(x y) - Rederive 3D plot (current)"
    assert [spec["name"] for spec in pane.plots.values()] == ["#1  SIN(x y)"]
    # The surface palette is the curve palette shifted by one, skipping white,
    # which would make shapes indistinguishable.
    assert [spec["color"] for spec in pane.plots.values()] == ["#ffff55"]


async def test_a_surface_is_asked_for_over_the_domain_the_pane_opens_on(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    await settle()
    _number, method, request = engine.sent[0]
    assert method == asking.GRID
    assert request.xdomain == (-5.0, 5.0)
    assert request.ydomain == (-5.0, 5.0)
    assert request.grid == (64, 64)
    # A lone surface determines its own box, so it needs only one evaluation.
    assert request.box is None
    assert solids.panes[1].started == [(1, 1)]


async def test_the_grid_a_pane_opens_on_is_the_sticky_one(session, engine):
    session.prefer(plots.Prefer(grid=24))
    session.add(_plotted("SIN(x y)"))
    await settle()
    assert engine.sent[0][2].grid == (24, 24)


async def test_the_grid_dialog_opens_on_the_panes_grid_and_sets_it(
    session, solids, engine
):
    heard = []
    session.events = heard.append
    session.add(_plotted("x^2 + y^2"))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    pane.say["command"]("grid.set", None)
    assert pane.form_asked["name"] == "grid"
    assert pane.form_asked["title"] == "Grid - plot 1"
    assert pane.form_asked["subtitle"] == "points computed each way, 2 to 256"
    assert [one["name"] for one in pane.form_asked["fields"]] == ["nx", "ny"]
    assert pane.form_asked["groups"][0]["heads"] == ["x", "y"]
    # A form naming no buttons gets the standard OK and Cancel, as `Set range...`.
    assert pane.form_asked["buttons"] == []
    assert pane.values == ("64", "64")
    # OK evaluates every plot anew on the grid typed, and hands the finer count to the
    # next pane.
    pane.say["typed"]("grid", ["128", "32"], "apply")
    await settle()
    assert heard[-1] == plots.Preferred(plots.Prefer(grid=128))
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert [one.grid for one in asked] == [(128, 32)]
    pane.say["command"]("grid.set", None)
    assert pane.values == ("128", "32")
    # The same numbers again change nothing, and Cancel sends nothing at all.
    await drain(page_of(solids), engine)
    engine.sent.clear()
    heard.clear()
    pane.say["typed"]("grid", ["128", "32.0"], "apply")
    await settle()
    assert not engine.sent and not heard


async def test_a_grid_is_clamped_and_one_that_is_no_number_is_refused(
    session, solids, engine
):
    session.add(_plotted("x^2 + y^2"))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    pane.say["typed"]("grid", ["x", "64"], "apply")
    await settle()
    assert pane.message == "The grid is a pair of numbers"
    assert not engine.sent
    assert session.backend.panes[1].grid == (64, 64)
    pane.say["typed"]("grid", ["1e999", "64"], "apply")
    assert pane.message == "The grid is a pair of numbers"
    pane.say["typed"]("grid", ["1", "1000"], "apply")
    await settle()
    assert session.backend.panes[1].grid == (2, 256)
    assert [one[2].grid for one in engine.sent if one[1] == asking.GRID] == [(2, 256)]


async def test_a_pane_of_curves_takes_a_grid_for_the_surfaces_to_come(
    session, solids, engine
):
    heard = []
    session.events = heard.append
    session.add(_shaped(HELIX, "#1", PlotKind.SPACE_CURVE, ("s",)))
    pane = solids.panes[1]
    pane.say["command"]("grid.set", None)
    assert pane.values == ("64", "64")
    pane.say["typed"]("grid", ["16", "16"], "apply")
    assert heard[-1] == plots.Preferred(plots.Prefer(grid=16))
    await drain(page_of(solids), engine)
    engine.sent.clear()
    session.add(_shaped(SPHERE, "#2"))
    await settle()
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert asked[-1].grid == (16, 16)


async def test_a_panes_buttons_stand_as_the_desktops_with_the_menu_last(session, solids):
    session.add(_plotted("SIN(x y)"))
    buttons = [one for one in solids.panes[1].commands if one["bar"] or one["icon"]]
    assert [one["name"] for one in buttons] == [
        "view.all", "box.double", "box.halve", "mesh", "clear", "menu"
    ]
    # The menu button runs no command and answers to no key: the page drops the menu
    # under it, the same the canvas raises on a right click.
    assert [one["opens"] for one in buttons] == [False] * 5 + [True]
    assert buttons[5]["keys"] == []
    # It is drawn as three lines, with no words and no tooltip, and named for a screen
    # reader.
    assert [(one["bar"], one["icon"]) for one in buttons][5] == ("", "lines")
    assert buttons[5]["label"] == "Menu"
    assert [one["bar"] for one in buttons][:3] == ["view all", "×2", "÷2"]
    assert [one["hint"] for one in buttons] == [
        "Fit the box to the plots (A)",
        "Double the box on every axis (-)",
        "Halve the box on every axis (+)",
        "Show surfaces as wireframe, without shading (M)",
        "Remove all plots (Del)",
        "",
    ]


async def test_the_show_submenu_ticks_what_the_page_says_and_runs_its_keys_commands(
    session, solids
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]

    def show(**state):
        entries = pane.say["menu"](_deep(**state))
        return next(entry for entry in entries if entry["name"] == "show")

    entry = show(boxed=False, legend=False)
    assert [(item["label"], item["keys"], item["checked"]) for item in entry["items"]] == [
        ("Box", ["b"], False),
        ("Axes", ["o"], True),
        ("Axis names", ["x"], True),
        ("Legend", ["l"], False),
    ]
    # Each item is the command its key runs.
    for item in entry["items"]:
        pane.say["command"](item["name"], item["value"])
    assert pane.done[-4:] == ["box", "axes", "names", "legend"]
    # Mesh is an entry as well, ticked as the button is lit, and the same command.
    mesh = next(entry for entry in pane.say["menu"](_deep()) if entry["name"] == "mesh")
    assert mesh["checked"] is False and pane.buttons["mesh"] is False
    pane.say["command"]("mesh", None)
    mesh = next(entry for entry in pane.say["menu"](_deep()) if entry["name"] == "mesh")
    assert mesh["checked"] is True and pane.buttons["mesh"] is True


async def test_typed_box_fields_show_exact_values_until_the_box_is_fitted_again(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    await _boxed(solids, engine, ["-π", "π", "-5", "5", "-2π", "π + π"])
    assert pane.fields == ("-π", "π", "-5", "5", "-2π", "2π")
    # Fields left as they show their exact values are no edit.
    backend = session.backend.panes[1]
    assert forms.edited(list(pane.fields), backend._shown()) == (False,) * 3
    # View all fits z to the surface again, which drops its exact values; the floor
    # keeps its own.
    pane.say["command"]("view.all", None)
    assert pane.fields[:2] == ("-π", "π")
    assert "π" not in pane.fields[4] + pane.fields[5]


async def test_view_all_is_pressable_while_the_pane_has_a_plot(
    session, solids, engine
):
    def offered():
        entries = pane.say["menu"](_deep())
        entry = next(entry for entry in entries if entry["name"] == "view.all")
        assert entry["enabled"] is pane.enabled["view.all"]
        return pane.enabled["view.all"]

    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    assert offered() is True
    plots_own = pane.fields[4:]
    # A typed z is in force until the button, the key or an emptied field ends it,
    # and the button stays pressable.
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "-4", "4"])
    assert offered() is True and pane.fields[4:] == ("-4", "4")
    pane.say["command"]("view.all", None)
    assert offered() is True and pane.fields[4:] == plots_own
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "-4", "4"])
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "-4", ""])
    assert pane.fields[4:] == plots_own
    # With nothing in the pane, there is nothing to fit the box to.
    pane.say["command"]("clear", None)
    assert offered() is False


async def test_the_box_doubles_and_halves_and_view_all_gives_it_back_in_a_pane(
    session, solids, engine
):
    session.add(_shaped(SPHERE))
    pane = solids.panes[1]
    pane.say["stood"](1, [-2.0, 2.0, -2.0, 2.0] * 3, [-2.0, 2.0] * 3, [0, 1, 0, 1])
    assert pane.fields == ("-2", "2") * 3
    # Doubled about its middle on every axis, as typed, so it holds through a plot.
    pane.say["command"]("box.double", None)
    assert pane.fields == ("-4", "4") * 3
    await drain(page_of(solids), engine)
    session.add(_shaped(HELIX, "#2", PlotKind.SPACE_CURVE, ("s",)))
    pane.say["stood"](2, [-1.0, 1.0, -1.0, 1.0] * 3, [-4.0, 4.0] * 3, [0, 1])
    assert pane.fields == ("-4", "4") * 3
    # Halved, by its button and its keys, which are the page's, as the desktop's are.
    pane.say["command"]("box.halve", None)
    pane.say["command"]("box.halve", None)
    assert pane.fields == ("-1", "1") * 3
    keyed = {one["name"]: one["keys"] for one in pane.commands}
    assert keyed["box.double"] == ["-"] and keyed["box.halve"] == ["+", "="]
    # The worker is asked for the surfaces over the box as it stands.
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert asked[-1].box == ((-1.0, 1.0),) * 3
    # View all fits the box to the shapes again.
    pane.say["command"]("view.all", None)
    assert pane.fields == ("-2", "2") * 3
    # Halved toward a single number, it stops where the numbers can't hold it.
    await _boxed(solids, engine, ["2", "4", "2", "4", "2", "4"])
    for _ in range(60):
        pane.say["command"]("box.halve", None)
    assert pane.message == "The box can't be halved any further"
    low, high = session.backend.panes[1].box[0]
    assert low < 3.0 < high


async def test_view_all_fits_a_cylinder_along_x_across_in_a_pane(
    session, solids, engine
):
    cylinder = _shaped(
        "y^2 + z^2 = 100 + 0*x",
        kind=PlotKind.IMPLICIT_SURFACE,
        variables=("x", "y", "z"),
    )
    session.add(cylinder)
    solid = session.backend.panes[1]
    await drain(page_of(solids), engine)
    found = sampler.methods(lambda _partial: None)[asking.REACH](
        asking.Reach(pane=1, model=backend._solid(solid.plots[0]), start=CUBE)
    )
    assert found[0] is None
    engine.answers.append(found)
    solids.panes[1].say["command"]("view.all", None)
    await settle()
    await settle()
    for low, high in solid.box:
        assert -11.5 < low < -10.0 and 10.0 < high < 11.5


async def test_view_all_searches_for_an_implicit_surface_outside_the_box(
    session, solids, engine
):
    sphere = _shaped(
        "x^2 + y^2 + z^2 = 400", kind=PlotKind.IMPLICIT_SURFACE, variables=("x", "y", "z")
    )
    session.add(sphere)
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    # A new plot keeps the box, and draws nothing in it, silently.
    pane.say["stood"](1, [], [*DOMAIN, -5.0, 5.0])
    assert pane.fields == ("-5", "5") * 3 and pane.message == ""
    # View all asks the worker where the surface is, from the box the others give, and
    # fits the box once it answers.
    solid = session.backend.panes[1]
    start = ((-5.0, 5.0),) * 3
    found = sampler.methods(lambda _partial: None)[asking.REACH](
        asking.Reach(pane=1, model=backend._solid(solid.plots[0]), start=start)
    )
    engine.answers.append(found)
    engine.sent.clear()
    pane.say["command"]("view.all", None)
    await settle()
    await settle()
    (request,) = [one[2] for one in engine.sent if one[1] == asking.REACH]
    assert request.start == start
    for low, high in solid.box:
        assert -23.0 < low < -20.0 and 20.0 < high < 23.0
    assert pane.fields[0] == written(solid.box[0][0])
    # The surface is asked for anew over that box.
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert asked[-1].box == solid.box
    # Plotted again, it keeps what View all found, and the box stays.
    fitted = solid.box
    session.add(sphere)
    assert solid.box == fitted and solid.plots[0].reach != view.UNREACHED
    # An answer that is an error leaves it unfound, the box as the others give it, and
    # says why.
    await drain(page_of(solids), engine)
    engine.answers.append("the worker failed")
    pane.say["command"]("view.all", None)
    await settle()
    await settle()
    assert solid.box == start
    assert pane.message == "#1: the worker failed"


async def test_the_box_and_the_grid_are_typed_apart(session, solids, engine):
    session.add(_plotted("SIN(x y)"))
    await drain(page_of(solids), engine)
    engine.sent.clear()
    engine.answers.append(_paired((-2.0, 2.0, -2.0, 2.0, -1.0, 1.0)))
    solids.panes[1].say["framed"]("-2", "2", "-2", "2", "-1", "1")
    # Twice: the bounds are evaluated first, then the surface's request goes out, on
    # the grid as it was.
    await settle()
    await settle()
    request = engine.sent[-1][2]
    assert request.xdomain == (-2.0, 2.0)
    assert request.grid == (64, 64)
    # `Describe` reports the box's x and y, which frame a 3D window.
    assert session.describe().windows[0].xrange == (-2.0, 2.0)


async def test_a_typed_domain_is_read_by_the_engine_so_minus_pi_is_an_answer(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    # The strip comes from `plot/forms.py`, and its bounds are expressions,
    # evaluated by the worker as in a 2D pane.
    assert pane.strip["name"] == "box"
    assert [one["name"] for one in pane.strip["fields"]] == [
        *("x0", "x1", "y0", "y1", "z0", "z1")
    ]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    engine.answers.append(_worth(["-π", "π", "-5", "5", "-1", "1"]))
    pane.say["framed"]("-π", "π", "-5", "5", "-1", "1")
    await settle()
    await settle()
    assert engine.sent[0][1] == asking.NUMBERS
    assert engine.sent[-1][2].xdomain == pytest.approx((-np.pi, np.pi))
    assert pane.fields[:2] == ("-π", "π")


@pytest.mark.parametrize(
    ("texts", "worth", "said"),
    [
        (
            ("(", "5", "-5", "5", "-1", "1"),
            None,
            "The bounds of the box are expressions, like -π or 2π",
        ),
        (
            ("-5", "5", "-5", "5", "1", "-1"),
            (-5.0, 5.0, -5.0, 5.0, 1.0, -1.0),
            "A range runs from a lower bound to a higher one",
        ),
        (
            ("1/0", "5", "-5", "5", "-1", "1"),
            (float("nan"), 5.0, -5.0, 5.0, -1.0, 1.0),
            "The bounds have to be worth numbers, like -π or 2π",
        ),
    ],
)
async def test_a_box_that_is_not_one_says_in_what_way(
    session, solids, engine, texts, worth, said
):
    # Every invalid box gets a message and the fields revert. Unparsable text never
    # reaches the worker; non-numeric and backwards bounds each have their own message.
    session.add(_plotted("SIN(x y)"))
    await drain(page_of(solids), engine)
    engine.sent.clear()
    pane = solids.panes[1]
    if worth is not None:
        engine.answers.append(_paired(worth))
    pane.say["framed"](*texts)
    await settle()
    assert pane.message == said
    assert pane.fields == ("-5", "5", "-5", "5", "-1", "1")
    assert not any(one[1] == asking.GRID for one in engine.sent)
    assert session.backend.panes[1]._fixed is None


async def test_the_mesh_box_flips_every_surface_and_is_sticky(session, solids):
    heard = []
    session.events = heard.append
    session.add(_plotted("SIN(x y)"))
    session.add(_plotted("x^2 - y^2", "#2"))
    pane = solids.panes[1]
    # Solid is the default look, so the pane opens with the button off.
    assert [spec["wire"] for spec in pane.plots.values()] == [False, False]
    assert pane.buttons["mesh"] is False
    pane.say["command"]("mesh", None)
    assert [spec["wire"] for spec in pane.plots.values()] == [True, True]
    assert pane.buttons["mesh"] is True
    assert heard[-1] == plots.Preferred(plots.Prefer(wire=True))
    pane.say["command"]("mesh", None)
    assert [spec["wire"] for spec in pane.plots.values()] == [False, False]
    assert pane.buttons["mesh"] is False
    assert heard[-1] == plots.Preferred(plots.Prefer(wire=False))


async def test_a_legend_row_hides_a_surface_without_removing_it(session, solids):
    session.add(_plotted("SIN(x y)"))
    solids.panes[1].say["hide"](1, True)
    assert solids.panes[1].plots[1]["hidden"] is True
    assert session.describe().windows[0].plots[0].hidden is True


async def test_one_surface_in_a_pane_is_drawn_in_the_box_it_asked_for(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    await settle()
    engine.sent.clear()
    # After drawing, the page reports the z extent and the box used. For a lone
    # surface they agree, so nothing is re-requested.
    solids.panes[1].say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    await settle()
    assert engine.sent == []


async def test_two_surfaces_are_drawn_in_one_box(session, solids, engine):
    session.add(_plotted("SIN(x y)"))
    session.add(_plotted("x^2 - y^2", "#2"))
    pane = solids.panes[1]
    await settle()
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    await answered(solids, engine)
    at = len(engine.sent)
    # The second surface reaches higher, so the box grows and both meshes are
    # requested again for the new box.
    pane.say["stood"](2, [-25.0, 25.0, -25.0, 25.0], [*DOMAIN, -1.0, 1.0])
    await answered(solids, engine)
    asked = engine.sent[at:]
    assert asked and all(one[2].box[2] == (-25.0, 25.0) for one in asked)
    assert all(one[2].box[:2] == ((-5.0, 5.0), (-5.0, 5.0)) for one in asked)


async def test_a_pooled_box_that_cuts_a_spike_is_the_desktops(session, solids):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    # The full range far exceeds the middle 98%, i.e. a spike. The box uses the
    # middle, as `plot/view.py` pools it for the desktop too, and says nothing.
    pane.say["stood"](1, [-500.0, 500.0, -3.0, 3.0], [*DOMAIN, -500.0, 500.0])
    assert pane.fields[4:] == ("-3", "3") and pane.message == ""
    # Hidden, the surface leaves nothing to box, and shown, the same box.
    pane.say["hide"](1, True)
    pane.say["hide"](1, False)
    assert pane.fields[4:] == ("-3", "3")


def test_a_pooled_box_is_the_box_a_window_holding_the_arrays_would_build():
    from rederive.plot import view as framing
    from rederive.plot.surface import extent, spanned

    # The desktop has the full arrays, the browser only four numbers per surface,
    # but both use the same pooling function. A pane measures in the worker and
    # pools on the main thread.
    gentle = np.linspace(-1.0, 1.0, 400)
    spiked = np.concatenate([np.linspace(-3.0, 3.0, 399), [900.0]])
    assert framing.pooled([spanned(gentle), spanned(spiked)]) == extent(
        [gentle, spiked]
    )
    (low, high), clipped = extent([gentle, spiked])
    assert clipped is True
    assert (low, high) == pytest.approx((-3.0, 3.0), abs=0.1)


async def answered(solids, engine):
    """Acknowledge the evaluation in flight, so the next one is sent."""
    await settle()
    if engine.sent:
        solids.handlers["landed"](engine.sent[-1][0], "")
    await settle()


async def test_the_camera_dialog_is_the_form_the_desktops_dialog_is(session, solids):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    # The same three fields and two buttons as the desktop's dialog; this is the only
    # form with its own buttons.
    assert pane.form["name"] == "camera"
    assert [one["name"] for one in pane.form["fields"]] == [
        "azimuth",
        "elevation",
        "distance",
    ]
    assert [group["heads"] for group in pane.form["groups"]] == [
        ["azimuth", "elevation", "distance"],
    ]
    assert [one["label"] for one in pane.form["buttons"]] == ["Apply", "Close"]
    # The page fills in the camera, which is its own.
    pane.say["command"]("view.inspect", None)
    assert pane.inspected == 1


async def _aimed(solids, engine, texts, worth=None):
    """Apply the three fields of pane 1's camera dialog, with the worker answering
    `worth` for them, once what is in flight has landed.

    `worth` is what the fields evaluate to; by default, what the worker would make of
    them, or nothing if they don't parse.
    """
    await drain(page_of(solids), engine)
    pane = solids.panes[1]
    if worth is None:
        worth = _worth(texts, spelled=False)
    if worth is not None:
        engine.answers.append(worth)
    pane.say["typed"]("camera", texts, "apply")
    # One turn for the worker's answer, and one for the requests it leads to.
    await settle()
    await settle()


async def _boxed(solids, engine, texts, worth=None):
    """Type the six fields of pane 1's box strip, with the worker answering `worth`,
    once what is in flight has landed."""
    await drain(page_of(solids), engine)
    pane = solids.panes[1]
    if worth is None:
        worth = _worth(texts)
    if worth is not None:
        engine.answers.append(_paired(worth))
    pane.say["framed"](*texts)
    await settle()
    await settle()


def _worth(texts, spelled=True):
    """What the worker makes of typed fields, or None if they don't parse: their
    numbers, with their exact values if `spelled`, as range fields ask."""
    nodes = forms.parsed(texts, ParseState())
    if nodes is None:
        return None
    table = sampler.methods(lambda _partial: None)
    request = asking.Numbers(pane=1, nodes=nodes, context=Context(), spelled=spelled)
    return table[asking.NUMBERS](request)


def _paired(worth):
    """Numbers a test makes the worker answer for range fields, with no exact values,
    as the fields ask for them; pairs are left as they are."""
    return tuple(one if isinstance(one, tuple) else (one, "") for one in worth)


async def test_the_camera_dialog_sets_the_camera_and_leaves_the_box(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    # A camera, as expressions the worker evaluates; nothing is evaluated anew and the
    # box is left autoscaled.
    await _aimed(solids, engine, ["45", "20", "SQRT(900)"], (45.0, 20.0, 30.0))
    asked = [one for one in engine.sent if one[1] == asking.NUMBERS]
    assert len(asked) == 1 and len(asked[0][2].nodes) == 3
    assert not [one for one in engine.sent if one[1] != asking.NUMBERS]
    assert pane.camera == (20.0, 45.0, 30.0)
    assert session.backend.panes[1]._fixed is None
    assert pane.refilled == 1
    # A field that doesn't parse is refused without reaching the worker.
    await drain(page_of(solids), engine)
    engine.sent.clear()
    await _aimed(solids, engine, ["("] * 3)
    assert pane.message == "The camera is described in expressions, like -π or 2π"
    assert not engine.sent
    assert pane.refilled == 2
    # So is one that isn't worth a finite number.
    pane.message = ""
    await _aimed(solids, engine, ["45", "20", "1/0"], (45.0, 20.0, float("nan")))
    assert pane.message == "The bounds have to be worth numbers, like -π or 2π"
    assert pane.camera == (20.0, 45.0, 30.0)
    # The camera stays a little way off the center, however near it is typed.
    await _aimed(solids, engine, ["45", "20", "-2"])
    assert pane.camera == (20.0, 45.0, 0.1)


def test_the_camera_dialog_refills_every_field_after_an_answer():
    # As on the desktop, an answer refused or applied leaves no typing behind: the
    # page refills the camera it holds itself.
    body = _method(_drawing("plot3d.js", "Solid"), "showing")
    assert "this._followed(true)" in body


async def test_the_box_fields_set_the_box_and_an_emptied_one_gives_it_back(
    session, solids, engine
):
    session.add(_plotted("x^2 + y^2"))
    pane = solids.panes[1]
    pane.say["stood"](1, [0.0, 50.0, 0.0, 45.0], [*DOMAIN, 0.0, 50.0])
    await drain(page_of(solids), engine)
    assert pane.fields == ("-5", "5", "-5", "5", "0", "50")
    engine.sent.clear()
    # A higher end of y evaluates the surface anew over the floor typed, and z
    # follows the heights it brings.
    await _boxed(solids, engine, ["-5", "5", "-5", "50", "0", "50"])
    surfaces = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert [one.ydomain for one in surfaces] == [(-5.0, 50.0)]
    assert session.backend.panes[1]._fixed is None
    pane.say["stood"](1, [0.0, 2525.0, 0.0, 2400.0], [-5.0, 5.0, -5.0, 50.0, 0.0, 2525.0])
    assert pane.fields[2:6] == ("-5", "50", "0", "2525")
    # A typed z cuts the surface there, and is not autoscaled away by the next plot.
    await drain(page_of(solids), engine)
    engine.sent.clear()
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "0", "10"])
    surfaces = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert surfaces[-1].box == ((-5.0, 5.0), (-5.0, 5.0), (0.0, 10.0))
    pane.say["stood"](1, [0.0, 50.0, 0.0, 45.0], [*DOMAIN, 0.0, 10.0])
    session.add(_plotted("x y", "#2"))
    await settle()
    pane.say["stood"](2, [-25.0, 25.0, -20.0, 20.0], [*DOMAIN, 0.0, 10.0])
    assert pane.fields[4:6] == ("0", "10")
    # An emptied field gives the box back to the plots, and so does View all.
    await drain(page_of(solids), engine)
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "0", ""])
    assert session.backend.panes[1]._fixed is None
    assert pane.fields[4:6] == ("-25", "50")
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "-1", "1"])
    assert pane.fields[4:6] == ("-1", "1")
    pane.say["command"]("view.all", None)
    assert session.backend.panes[1]._fixed is None
    assert pane.fields[4:6] == ("-25", "50")


async def test_a_field_typed_is_an_edit_however_near_what_it_showed(
    session, solids, engine
):
    session.add(_plotted("x^2 + y^2"))
    pane = solids.panes[1]
    pane.say["stood"](1, [0.0126, 50.0, 0.0126, 45.0], [*DOMAIN, 0.0126, 50.0])
    await drain(page_of(solids), engine)
    assert pane.fields[4:6] == ("0.0126", "50")
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "0", "50"])
    assert session.backend.panes[1]._fixed is not None
    assert pane.fields[4:6] == ("0", "50")


async def test_a_tiny_box_reads_back_so_another_field_alone_can_be_typed(
    session, solids, engine
):
    # The box of a surface a few millionths high is written as `2.5*10^-6`, not in
    # e-notation, which the fields would read as a product with #e; so typing only x
    # applies it and leaves z autoscaled.
    session.add(_plotted("x*y/10^7"))
    pane = solids.panes[1]
    pane.say["stood"](1, [-2.5e-6, 2.5e-6, -2.5e-6, 2.5e-6], [*DOMAIN, -2.5e-6, 2.5e-6])
    await drain(page_of(solids), engine)
    assert pane.fields[4:6] == ("-2.5*10^-6", "2.5*10^-6")
    engine.sent.clear()
    await _boxed(solids, engine, ["-5", "4", *pane.fields[2:]])
    assert session.backend.panes[1]._fixed is None
    assert session.backend.panes[1].xdomain == (-5.0, 4.0)


async def test_a_narrow_box_far_from_zero_keeps_two_ends(session, solids, engine):
    # Six digits would write both ends of z as `10^6`, an empty range; each end gets
    # the digits the span needs, so typing only x applies it.
    session.add(_plotted("10^6 + x*y/10^3"))
    pane = solids.panes[1]
    heights = [999999.975, 1000000.025]
    pane.say["stood"](1, [*heights, *heights], [*DOMAIN, *heights])
    await drain(page_of(solids), engine)
    assert pane.fields[4:6] == ("999999.975", "1000000.025")
    await _boxed(solids, engine, ["-5", "4", *pane.fields[2:]])
    assert pane.message != forms.BACKWARDS
    assert session.backend.panes[1]._fixed is None
    assert session.backend.panes[1].xdomain == (-5.0, 4.0)


async def test_a_typed_z_outranks_the_data_until_view_all_gives_it_back(
    session, solids, engine
):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    await drain(page_of(solids), engine)
    engine.sent.clear()
    # A typed z range of -4 to 4 is used for the mesh and not autoscaled away by
    # the next measurement.
    await _boxed(solids, engine, ["-5", "5", "-5", "5", "-4", "4"])
    surfaces = [one for one in engine.sent if one[1] != asking.NUMBERS]
    assert surfaces[0][2].box == ((-5.0, 5.0), (-5.0, 5.0), (-4.0, 4.0))
    assert pane.fields[4:6] == ("-4", "4")
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -4.0, 4.0])
    await drain(page_of(solids), engine)
    engine.sent.clear()
    # `View all` returns control to the data, and the surface is re-requested.
    pane.say["command"]("view.all", None)
    await settle()
    assert engine.sent[0][2].box is None
    assert pane.fields[4:6] == ("-1", "1")


async def test_a_failed_replacement_releases_the_old_surfaces_height(
    session, solids, engine
):
    session.add(_plotted("100*x"))
    pane = solids.panes[1]
    pane.say["stood"](1, [-500, 500] * 2, [*DOMAIN, -500, 500])
    await drain(page_of(solids), engine)
    session.add(_plotted("SIN(x)", "#2"))
    pane.say["stood"](2, [-1, 1] * 2, [*DOMAIN, -500, 500])
    await drain(page_of(solids), engine)
    assert pane.fields[4:] == ("-500", "500")
    session.add(_plotted("x+y"))
    await settle()
    solids.handlers["landed"](engine.sent[-1][0], "sampling failed")
    await settle()
    assert pane.fields[4:] == ("-1", "1")
    request = engine.sent[-1][2]
    # The surviving surface now sets its own box.
    assert request.plot == 2 and request.box is None


async def test_a_surface_that_would_not_evaluate_reports_itself(
    session, solids, engine
):
    heard = []
    session.events = heard.append
    session.add(_plotted("SIN(x y)"))
    await settle()
    solids.handlers["landed"](engine.sent[-1][0], "the surface would not evaluate")
    assert heard == [plots.Trouble(1, "#1", "the surface would not evaluate")]


def page_of(solids):
    """Adapt `solids` for `drain`, which only needs its handlers."""
    return _Landing(solids)


class _Landing:
    """Just enough of a page for `drain`."""

    def __init__(self, solids):
        self.handlers = solids.handlers


# -- what the worker makes of a surface ---------------------------------------------


def _geometry(text, grid=(16, 16), domain=(-5.0, 5.0), zrange=None, color="#ffff55"):
    """Build a surface the way the desktop window does."""
    from rederive.plot import evaluate
    from rederive.plot.surface import Box, brightened, edged, extent, mesh, wire

    node = parsed(text)
    closure = evaluate.closure(node, Context(), ("x", "y"))
    xs, ys, values = evaluate.grid_eval(closure, domain, domain, *grid)
    boundary = evaluate.grid_boundary(closure, xs, ys, values)
    found = extent([values])
    box = Box(domain, domain, zrange or found[0])
    vertexes, faces, shading = mesh(xs, ys, values, box, boundary)
    points, shades = wire(xs, ys, values, box, boundary)
    return {
        "box": box,
        "clipped": found[1],
        "wanted": found[0],
        "vertices": vertexes,
        "faces": faces,
        "colors": brightened(shading, color),
        "wire": points,
        "wirecolors": brightened(shades, color),
        "edgecolors": edged(shades, color),
    }


def test_a_surface_crosses_as_the_geometry_plot_surface_builds():
    answer = _standing(_grid("SIN(x y)"))
    built = _geometry("SIN(x y)")
    assert np.array_equal(answer["vertices"], built["vertices"].ravel())
    assert np.array_equal(answer["faces"], built["faces"].ravel())
    assert np.array_equal(answer["colors"], built["colors"][:, :3].ravel())
    assert np.array_equal(answer["wire"], built["wire"].ravel())
    assert answer["vertices"].dtype == np.float32
    assert answer["faces"].dtype == np.uint32
    assert answer["vertices"].ndim == 1 and answer["vertices"].flags["C_CONTIGUOUS"]

def test_a_surface_crosses_with_its_shading_in_paper_colors_too():
    # The page exports on white, as the desktop does, so each answer carries the same
    # shading in the surface's paper color beside its screen color.
    request = _grid("SIN(x y)")
    answer = _standing(request)
    paper = request.model.paper
    built = _geometry("SIN(x y)", color=paper)
    assert paper != request.model.color
    assert np.array_equal(answer["papercolors"], built["colors"][:, :3].ravel())
    assert np.array_equal(answer["paperwirecolors"], built["wirecolors"][:, :3].ravel())
    assert np.array_equal(answer["paperedgecolors"], built["edgecolors"][:, :3].ravel())


def test_a_surface_crosses_with_the_dark_lines_of_its_solid_look():
    from rederive.plot.surface import EDGE

    # A solid surface is drawn with its mesh lines on it, in its own color darkened to
    # one brightness all along them, so the page gets a color for every point of the
    # same lines a wire surface uses.
    request = _grid("SIN(x y)")
    answer = _standing(request)
    built = _geometry("SIN(x y)", color=request.model.color)
    edges = answer["edgecolors"]
    assert np.array_equal(edges, built["edgecolors"][:, :3].ravel())
    assert edges.size == answer["wire"].size == answer["wirecolors"].size
    assert edges.dtype == np.float32
    rgb = edges.reshape(-1, 3)
    assert np.allclose(rgb, rgb[0])
    assert rgb[0].max() == pytest.approx(EDGE * max(_channels(request.model.color)))
    assert answer["paperedgecolors"].size == edges.size


def _channels(color):
    return [int(color[at : at + 2], 16) / 255 for at in (1, 3, 5)]


def test_a_surfaces_box_is_the_one_the_desktops_inspector_reads():
    answer = _standing(_grid("SIN(x y)"))
    box = _geometry("SIN(x y)")["box"]
    assert answer["center"] == pytest.approx(list(box.center))
    assert answer["lengths"] == pytest.approx(list(box.lengths))
    assert answer["world"] == 10.0
    # The numbers arrive already formatted with `written`, as on the desktop.
    assert answer["reading"]["lengths"] == [written(one) for one in box.lengths]
    assert answer["reading"]["lengths"][:2] == ["10", "10"]


def test_a_surfaces_box_carries_the_desktops_axis_rays():
    from rederive.plot.surface import rays

    answer = _standing(_grid("SIN(x y)"))
    box = _geometry("SIN(x y)")["box"]
    assert answer["rays"] == pytest.approx(rays(box).ravel().tolist())


def test_the_writing_on_the_box_is_chosen_and_spelled_where_the_numbers_are():
    from rederive.plot.surface import ticks

    answer = _standing(_grid("SIN(x y)"))
    box = _geometry("SIN(x y)")["box"]
    # Each tick is a world-unit coordinate and a label, chosen by `plot/surface.py`
    # and formatted by `written`; the page only projects them.
    across = answer["ticks"]["x"]
    assert [one["text"] for one in across] == [
        written(value) for value in ticks(*box.x)
    ]
    assert [one["at"] for one in across] == pytest.approx(
        [float(box.across(value)) for value in ticks(*box.x)]
    )
    assert [one["text"] for one in answer["ticks"]["z"]] == [
        written(value) for value in ticks(*box.z)
    ]


def test_a_grid_of_n_by_n_is_n_squared_vertices_and_twice_the_faces():
    answer = _standing(_grid("x + y", grid=(8, 8)))
    assert answer["vertices"].size == 3 * 8 * 8
    assert answer["faces"].size == 3 * 2 * 7 * 7


def test_a_dome_stops_where_it_stops_rather_than_a_grid_step_short():
    # `SQRT(1-x^2-y^2)` is a dome over the unit disc, so the mesh has fewer faces
    # than a full grid; the refined boundary keeps it from stopping a step short.
    answer = _standing(_grid("SQRT(1 - x^2 - y^2)", grid=(16, 16), domain=(-2.0, 2.0)))
    assert 0 < answer["faces"].size < 3 * 2 * 15 * 15
    assert answer["trouble"] == ""


def test_a_spike_clips_the_box_to_the_percentiles_without_a_word():
    answer = _standing(_grid("1/(x^2 + y^2)", grid=(32, 32)))
    assert answer["clipped"] is True
    assert answer["words"] == ""


def test_a_surface_placed_in_a_box_it_was_given_asks_for_nothing():
    # With a given box (as for a pane with two surfaces), the mesh uses it, and the
    # values' own extent is only reported.
    answer = _standing(_grid("SIN(x y)", zrange=(-4.0, 4.0)))
    assert answer["zrange"] == pytest.approx([-4.0, 4.0])
    assert answer["wanted"] == pytest.approx([-5.0, 5.0, -5.0, 5.0, -1.0, 1.0], abs=1e-4)
    assert answer["clipped"] is False


def test_a_surface_with_nothing_real_over_the_domain_draws_nothing_silently():
    answer = _standing(_grid("SQRT(-1 - x^2 - y^2)"))
    assert answer["empty"] is True
    assert answer["words"] == ""
    assert answer["vertices"].size == 0


def test_a_surface_that_will_not_evaluate_answers_with_what_went_wrong():
    answer = _standing(_grid("1/0 + x y"))
    assert answer["trouble"]
    assert "vertices" not in answer


def test_a_surfaces_closure_is_cached_by_content_like_a_curves():
    held = sampler.Closures()
    first = sampler._standing(held, _solid("SIN(x y)"))
    assert first.closure is None
    sampler._gridded(held, _grid("SIN(x y)"))
    assert sampler._standing(held, _solid("SIN(x y)")).closure is not None


def test_an_expression_evaluated_point_by_point_is_sampled_in_the_worker():
    # The browser samples in the engine worker, where the points run as they do on the
    # desktop's sampling thread.
    from rederive.model.session import Session

    session = Session()
    session.author("stp(x) := PROG(IF(x < 0, RETURN 0), IF(x < 1, RETURN x), 1)")
    model = dataclasses.replace(
        _plot("stp(x)", context=session.context),
        node=parse_expression("stp(x)", session.state).node,
        pointwise=True,
    )
    request = asking.Sample(1, 1, 1, model, (-2.0, 2.0), (-2.0, 2.0), CANVAS)
    answer = _answered(request)
    assert answer["trouble"] == ""
    xs = np.asarray(answer["xs"], dtype=np.float64)
    ys = np.asarray(answer["ys"], dtype=np.float64)
    kept = np.isfinite(ys)
    assert kept.all()
    expected = np.where(xs < 0, 0.0, np.where(xs < 1, xs, 1.0))
    assert np.allclose(ys, expected, atol=1e-6)


# -- parametric surfaces and space curves in a pane ----------------------------------

SPHERE = "[2*COS(s)*SIN(t), 2*SIN(s)*SIN(t), 2*COS(t)]"
HELIX = "[2*COS(s), 2*SIN(s), s/2]"
TURN = ("-π", "π")


def _shaped(text, label="#1", kind=PlotKind.PARAMETRIC_SURFACE, variables=("s", "t")):
    return _landing(text, label=label, kind=kind, variables=variables)


async def test_a_shapes_parameter_fields_show_its_names_and_one_turn(session, solids):
    session.add(_plotted("SIN(x y)"))
    pane = solids.panes[1]
    assert pane.parametric is None
    session.add(_shaped(SPHERE, "#2"))
    assert pane.parametric == (2, ("s ▾", "t ▾"), TURN + TURN)
    assert pane.axes == ("x", "y", "z")
    session.add(_shaped(HELIX, "#3", PlotKind.SPACE_CURVE, ("s",)))
    assert pane.parametric == (3, ("s ▾",), TURN)
    # A space curve is lines, whatever the pane's mesh setting.
    assert pane.plots[3]["wire"] is True
    session.add(_plotted("x^2 - y^2", "#1"))
    assert pane.axes == ("x", "y", "z")


async def test_a_surface_beside_a_shape_lines_up_with_its_axes(session, solids, engine):
    # As on the desktop: y goes on the y axis the sphere is drawn in, not first.
    session.add(_shaped(SPHERE))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    session.add(_landing("t + 2*y", "#2", PlotKind.SURFACE, ("t", "y")))
    assert pane.axes == ("t", "y", "z")
    await settle()
    assert engine.sent[-1][2].model.axes == ("t", "y")


async def test_typed_parameter_bounds_go_to_the_worker_as_trees(session, solids, engine):
    session.add(_shaped(SPHERE))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    engine.sent.clear()
    pane.say["ranged"](1, "-π", "π", "-1.3", "13/10")
    await settle()
    model = engine.sent[-1][2].model
    assert [write_expression(node) for node in model.bounds] == [
        "-pi",
        "pi",
        "-1.3",
        "13/10",
    ]
    # The page reports the ranges the worker used and their exact values, which the
    # fields then show; a decimal that is its exact value as it is.
    pane.say["stood"](
        1,
        [-2.0, 2.0, -2.0, 2.0] * 3,
        [-2.0, 2.0] * 3,
        [-np.pi, np.pi, -1.3, 1.3],
        ["-π", "π", "-13/10", "13/10"],
    )
    assert pane.parametric == (1, ("s ▾", "t ▾"), TURN + ("-1.3", "1.3"))
    # Text that doesn't parse is refused and the fields are filled again.
    pane.say["ranged"](1, "*", "π", "0", "1")
    assert pane.message == "The s and t bounds are expressions, like -π or 2π"
    assert pane.parametric == (1, ("s ▾", "t ▾"), TURN + ("-1.3", "1.3"))


async def test_a_shape_in_a_pane_makes_its_box_one_scale(session, solids, engine):
    session.add(_plotted("SIN(x y)"))
    session.add(_shaped(SPHERE, "#2"))
    pane = solids.panes[1]
    await settle()
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0], [*DOMAIN, -1.0, 1.0])
    await answered(solids, engine)
    at = len(engine.sent)
    pane.say["stood"](2, [-2.0, 2.0, -2.0, 2.0] * 3, [-2.0, 2.0] * 3, [0, 1, 0, 1])
    await answered(solids, engine)
    asked = engine.sent[at:]
    # Both are asked for again in the box that holds the domain, the surface and the
    # sphere at one scale.
    assert asked and all(
        one[2].box == ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)) for one in asked
    )


async def test_a_surface_beside_a_shape_is_cut_at_its_box_silently(
    session, solids, engine
):
    # A sphere of radius 5 and a paraboloid reaching 72.
    session.add(_shaped("[5*COS(s)*SIN(t), 5*SIN(s)*SIN(t), 5*COS(t)]"))
    session.add(_plotted("x^2 + 2*y^2 - 3", "#2"))
    pane = solids.panes[1]
    await settle()
    pane.say["stood"](1, [-5.0, 5.0, -5.0, 5.0] * 3, [-5.0, 5.0] * 3, [0, 1, 0, 1])
    await answered(solids, engine)
    pane.say["stood"](2, [-3.0, 72.0, -3.0, 70.0], [*DOMAIN, -3.0, 72.0])
    await answered(solids, engine)
    # The box holds the sphere and the domain, not the paraboloid's heights, so it
    # doesn't move, and the paraboloid is cut at it, without a word.
    assert session.backend.panes[1].box == ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
    assert pane.message == ""
    # Hidden and shown again, the box is the same, and a message of something else
    # is left alone.
    pane.message = "Copied the plot to the clipboard"
    pane.say["hide"](2, True)
    pane.say["hide"](2, False)
    assert session.backend.panes[1].box == ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
    assert pane.message == "Copied the plot to the clipboard"


async def test_a_box_wider_than_the_floor_moves_it_only_where_edited(
    session, solids, engine
):
    # A sphere of radius 7 makes the box wider than the typed floor, and the
    # paraboloid is evaluated over the box's. Typing only z keeps the typed floor and
    # fixes the box as shown; typing x moves the floor there, and evaluates anew.
    session.add(_shaped("[7*COS(s)*SIN(t), 7*SIN(s)*SIN(t), 7*COS(t)]"))
    session.add(_plotted("x^2 + 2*y^2 - 3", "#2"))
    pane = solids.panes[1]
    solid = session.backend.panes[1]
    await settle()
    pane.say["stood"](1, [-7.0, 7.0, -7.0, 7.0] * 3, [-7.0, 7.0] * 3, [0, 1, 0, 1])
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent if one[2].plot == 2]
    assert (asked[-1].xdomain, asked[-1].ydomain) == ((-7.0, 7.0), (-7.0, 7.0))
    pane.say["stood"](2, [-3.0, 144.0, -3.0, 140.0], [-7.0, 7.0] * 3)
    await drain(page_of(solids), engine)
    assert pane.fields[:6] == ("-7", "7", "-7", "7", "-7", "7")
    engine.sent.clear()
    await _boxed(solids, engine, ["-7", "7", "-7", "7", "-7", "20"])
    assert (solid.xdomain, solid.ydomain) == ((-5.0, 5.0), (-5.0, 5.0))
    assert pane.fields[:6] == ("-7", "7", "-7", "7", "-7", "20")
    assert not [one for one in engine.sent if one[1] == asking.GRID and one[2].plot == 2]
    await _boxed(solids, engine, ["-6", "7", "-7", "7", "-7", "20"])
    assert solid.xdomain == (-6.0, 7.0)
    assert pane.fields[:6] == ("-6", "7", "-7", "7", "-7", "20")
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID and one[2].plot == 2]
    assert asked[-1].xdomain == (-6.0, 7.0)


async def test_a_surface_beside_a_wider_shape_covers_the_whole_floor(
    session, solids, engine
):
    # A sphere of radius 10 beside a paraboloid: the paraboloid is evaluated anew over
    # the floor of the box the sphere widens, once, and cut at the box.
    session.add(_plotted("x^2 + y^2"))
    session.add(_shaped("[10*COS(s)*SIN(t), 10*SIN(s)*SIN(t), 10*COS(t)]", "#2"))
    pane = solids.panes[1]
    await settle()
    pane.say["stood"](1, [0.0, 50.0, 0.0, 45.0], [*DOMAIN, 0.0, 50.0])
    await drain(page_of(solids), engine)
    at = len(engine.sent)
    pane.say["stood"](2, [-10.0, 10.0, -10.0, 10.0] * 3, [-10.0, 10.0] * 3, [0, 1, 0, 1])
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent[at:] if one[2].plot == 1]
    assert [(one.xdomain, one.ydomain) for one in asked] == [((-10.0, 10.0),) * 2]
    assert asked[0].box == ((-10.0, 10.0),) * 3
    at = len(engine.sent)
    pane.say["stood"](1, [0.0, 200.0, 0.0, 180.0], [-10.0, 10.0] * 3)
    await drain(page_of(solids), engine)
    assert engine.sent[at:] == []
    assert pane.fields[:6] == ("-10", "10", "-10", "10", "-10", "10")


async def test_a_sliver_of_a_surface_widens_the_box_and_evaluates_nothing_more(
    session, solids, engine
):
    # A small sphere with a paraboloid that would leave nothing but a sliver of itself
    # in the box of the sphere and the floor: the box fits the paraboloid's heights
    # too, and is then wider than the floor it was evaluated over, which is left so.
    session.add(_shaped("[COS(s)*SIN(t), SIN(s)*SIN(t), COS(t)]"))
    session.add(_plotted("x^2 + y^2 + 100", "#2"))
    pane = solids.panes[1]
    solid = session.backend.panes[1]
    await settle()
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0] * 3, [-1.0, 1.0] * 3, [0, 1, 0, 1])
    await drain(page_of(solids), engine)
    pane.say["stood"](2, [100.0, 150.0, 100.0, 145.0], [*DOMAIN, -5.0, 5.0])
    await drain(page_of(solids), engine)
    box = solid.box
    assert box[0][1] - box[0][0] > 100
    asked = [one[2] for one in engine.sent if one[2].plot == 2]
    assert {(one.xdomain, one.ydomain) for one in asked} == {(VIEW, VIEW)}
    # Drawn in that box, both are asked for nothing more.
    at = len(engine.sent)
    drawn = [end for span in box for end in span]
    pane.say["stood"](1, [-1.0, 1.0, -1.0, 1.0] * 3, drawn, [0, 1, 0, 1])
    pane.say["stood"](2, [100.0, 150.0, 100.0, 145.0], drawn)
    await drain(page_of(solids), engine)
    assert engine.sent[at:] == []
    assert solid.box == box


async def test_a_shape_alone_is_framed_by_the_box_fields(session, solids, engine):
    session.add(_shaped("[5*COS(s)*SIN(t), 5*SIN(s)*SIN(t), 5*COS(t)]"))
    pane = solids.panes[1]
    await settle()
    pane.say["stood"](1, [-5.0, 5.0, -5.0, 5.0] * 3, [-5.0, 5.0] * 3, [0, 1, 0, 1])
    await drain(page_of(solids), engine)
    assert pane.fields[:6] == ("-5", "5") * 3
    await _boxed(solids, engine, ["-6", "6", "-6", "6", "-6", "6"])
    assert session.backend.panes[1].box == ((-6.0, 6.0),) * 3
    assert pane.fields[:6] == ("-6", "6") * 3


def _shape_grid(text, kind=PlotKind.PARAMETRIC_SURFACE, variables=("s", "t"), **more):
    model = Surface(
        worksheet=1,
        label="#1",
        text=text,
        kind=kind,
        node=parsed(text),
        context=Context(),
        options=plots.Options(variables=variables),
        **more,
    )
    return asking.Grid(
        pane=1,
        plot=1,
        generation=1,
        model=model,
        xdomain=(-5.0, 5.0),
        ydomain=(-5.0, 5.0),
        grid=(16, 16),
    )


def test_worker_reuses_geometry_closure_after_promoting_a_slider():
    grid = sampler.methods(lambda _partial: None)[asking.GRID]
    surface = _shape_grid("[a*COS(t), a*SIN(t), t]", variables=("a", "t"))
    curve = dataclasses.replace(
        surface,
        model=dataclasses.replace(
            surface.model,
            kind=PlotKind.SPACE_CURVE,
            options=plots.Options(variables=("a",), sliders=("t",)),
            slider_values=(1.0,),
        ),
    )
    assert grid(curve)["wire"].size > 0
    answer = grid(surface)
    assert not answer["trouble"]
    assert answer["faces"].size > 0


def test_a_parametric_surface_crosses_as_plot_surface_builds_it():
    from rederive.plot import evaluate
    from rederive.plot import view as framing
    from rederive.plot.surface import Box, drawing, extents

    answer = _standing(_shape_grid(SPHERE))
    assert answer["trouble"] == ""
    f = evaluate.spatial(parsed(SPHERE), Context(), ("s", "t"))
    us, vs, points = evaluate.grid_eval(f, (-np.pi, np.pi), (-np.pi, np.pi), 16, 16)
    boundary = evaluate.grid_boundary(f, us, vs, points)
    box = framing.boxed((-5.0, 5.0), (-5.0, 5.0), [], [extents(points)]).spans
    built = drawing(PlotKind.PARAMETRIC_SURFACE, us, vs, points, Box(*box), boundary)
    assert np.array_equal(answer["vertices"], built.vertexes.ravel())
    assert np.array_equal(answer["faces"], built.faces.ravel())
    assert np.array_equal(answer["wire"], built.points.ravel())
    # Twelve numbers of span, a box of one length each way, and the ranges used.
    assert len(answer["span"]) == 12
    lengths = answer["lengths"]
    assert lengths[0] == pytest.approx(lengths[1]) == pytest.approx(lengths[2])
    assert answer["ranges"] == pytest.approx([value for span in box for value in span])
    assert answer["parameters"] == pytest.approx([-np.pi, np.pi, -np.pi, np.pi])
    assert answer["spelled"] == ["-π", "π", "-π", "π"]


def test_a_space_curve_crosses_as_lines_alone():
    answer = _standing(_shape_grid(HELIX, PlotKind.SPACE_CURVE, ("s",)))
    assert answer["trouble"] == ""
    assert answer["faces"].size == 0
    assert answer["wire"].size and answer["wire"].size % 6 == 0
    assert answer["wirecolors"].size == answer["wire"].size
    assert answer["parameters"] == pytest.approx([-np.pi, np.pi])


#: A panel beside a line: two parts, so two colors, and lines on a face and off it.
NUMERIC = "[[[[0,0,0],[4,0,0]],[[0,4,0],[4,4,1]]], [[0,0,0],[0,0,4]]]"


def test_a_numeric_shape_crosses_as_plot_surface_builds_it_color_by_color():
    from rederive.plot import evaluate
    from rederive.plot import view as framing
    from rederive.plot.surface import Box, brightened, edged, extents, paneled

    request = _shape_grid(NUMERIC, PlotKind.POINTS, ())
    answer = _standing(request)
    assert answer["trouble"] == "" and answer["words"] == ""
    figure = evaluate.figure(parsed(NUMERIC), Context())
    spans = extents(figure.points, whole=True)
    box = framing.boxed(VIEW, VIEW, [], [spans]).spans
    built = paneled(*figure, Box(*box))
    assert np.array_equal(answer["vertices"], built.vertexes.ravel())
    assert np.array_equal(answer["faces"], built.faces.ravel())
    assert np.array_equal(answer["wire"], built.points.ravel())
    shape = request.model
    for colors, paper in ((shape.colors, ""), (shape.papers, "paper")):
        for name, tints in [
            ("colors", brightened(built.shading, colors, built.parts)),
            ("wirecolors", brightened(built.shades, colors, built.strands)),
            ("edgecolors", edged(built.shades, colors, built.strands, built.lone)),
        ]:
            assert np.array_equal(answer[paper + name], tints[:, :3].ravel()), name
    assert len(answer["span"]) == 12 and answer["parameters"] == []


def test_the_worker_keeps_the_points_of_a_numeric_shape():
    # Drawn again in another box, it isn't evaluated again.
    held = sampler.Closures()
    request = _shape_grid(NUMERIC, PlotKind.POINTS, ())
    sampler._gridded(held, request)
    figure = sampler._standing(held, request.model).closure
    assert figure is not None
    answer = sampler._gridded(held, dataclasses.replace(request, box=((-9.0, 9.0),) * 3))
    assert sampler._standing(held, request.model).closure is figure
    assert answer["ranges"] == [-9.0, 9.0] * 3


def test_a_numeric_shape_with_no_real_points_draws_nothing_silently():
    answer = _standing(_shape_grid("[[SQRT(-1), 0, 0]]", PlotKind.POINTS, ()))
    assert (answer["empty"], answer["words"]) == (True, "")


async def test_a_numeric_shape_has_no_fields_in_a_pane(session, solids):
    session.add(_shaped(NUMERIC, "#1", PlotKind.POINTS, ()))
    pane = solids.panes[1]
    assert pane.parametric is None
    session.add(_shaped(SPHERE, "#2"))
    session.add(_shaped(NUMERIC, "#3", PlotKind.POINTS, ()))
    assert pane.parametric[0] == 2


def test_the_page_cuts_a_long_legend_as_the_desktop_does():
    """The legend card and the names over an export list as many plots as the desktop's
    legend, and say how many they leave out in Python's words."""
    source = (PAGE / "plot3d.js").read_text(encoding="utf-8")
    assert "look.legend.more.replace('{count}', left)" in source
    names = _method(_drawing("plot3d.js", "Solid"), "_named")
    assert "slice(0, look.legend.rows)" in names and "rest(drawn.length)" in names
    # Its last row turns to the next plots by the rule of `actions.turned`.
    card = _method(_drawing("plot3d.js", "Solid"), "_relabel")
    assert "const rows = look.legend.rows;" in card and "rest(" in card
    assert "Math.max(0, Math.min(first, this.order.length - rows))" in card
    assert "this.order.slice(this.first, this.first + rows)" in card
    assert "onward >= this.order.length ? 0 : listed(onward)" in card
    look = backend._look()
    legend = look["legend"] if isinstance(look, dict) else look.legend
    assert legend == {"rows": appearance.LEGEND_ROWS, "more": appearance.LEGEND_MORE}


def test_the_worker_evaluates_typed_parameter_bounds():
    bounds = tuple(parsed(text) for text in ("-π", "π", "-1.3", "1.3"))
    answer = _standing(
        _shape_grid("[SIN(s)/COS(t), COS(s)/COS(t), SIN(t)]", bounds=bounds)
    )
    assert answer["parameters"] == pytest.approx([-np.pi, np.pi, -1.3, 1.3])


def test_a_shape_with_no_real_points_draws_nothing_silently():
    answer = _standing(_shape_grid("[s, t, SQRT(-1 - s^2)]"))
    assert answer["empty"] is True
    assert answer["words"] == ""


# -- implicit surfaces in a pane --------------------------------------------------

BALL = "x^2 + y^2 + z^2 = 16"
CUBE = (VIEW, VIEW, VIEW)


def _carved(text=BALL, box=CUBE):
    request = _shape_grid(text, PlotKind.IMPLICIT_SURFACE, ("x", "y", "z"))
    return dataclasses.replace(request, box=box)


def test_an_implicit_surface_crosses_as_plot_surface_builds_it():
    from rederive.plot import evaluate
    from rederive.plot.surface import Box, carved

    box = ((-5.0, 5.0), (-4.0, 6.0), (-5.0, 5.0))
    answer = _standing(_carved(box=box))
    assert answer["trouble"] == ""
    f = evaluate.difference(parsed(BALL), Context(), ("x", "y", "z"))
    xs, ys, zs, values = evaluate.volume_eval(f, *box, 16)
    built = carved(xs, ys, zs, values, Box(*box))
    assert np.array_equal(answer["vertices"], built.vertexes.ravel())
    assert np.array_equal(answer["faces"], built.faces.ravel())
    assert np.array_equal(answer["wire"], built.points.ravel())
    assert answer["colors"].size == answer["vertices"].size
    # It has no spans to pool and wants the box it was given, which it was drawn in.
    assert answer["span"] == []
    assert answer["wanted"] == answer["ranges"] == [v for span in box for v in span]
    assert (answer["empty"], answer["words"]) == (False, "")


def test_an_implicit_surface_with_nothing_in_the_box_draws_nothing_silently():
    answer = _standing(_carved("x^2 + y^2 + z^2 = 400"))
    assert (answer["empty"], answer["words"]) == (True, "")
    assert answer["vertices"].size == 0
    # Nor do sides that only touch.
    touching = dataclasses.replace(_carved("(x + y + z)^2 = 0"), grid=(17, 17))
    answer = _standing(touching)
    assert answer["empty"] is True and answer["faces"].size == 0
    assert answer["words"] == ""


def test_an_implicit_surface_of_too_many_triangles_is_sampled_coarsely_silently():
    answer = _standing(dataclasses.replace(_carved("SIN(x*y*z) = 0"), grid=(128, 128)))
    assert answer["empty"] is False and answer["words"] == ""


def test_the_worker_finds_where_an_implicit_surface_is():
    table = sampler.methods(lambda _partial: None)
    request = _carved("x^2 + y^2 + z^2 = 100")
    found = table[asking.REACH](
        asking.Reach(pane=1, model=request.model, start=CUBE)
    )
    assert len(found) == 3
    for low, high in found:
        assert -11.5 < low < -10.0 and 10.0 < high < 11.5
    # A cylinder along z is found across it only, and a plane nowhere.
    request = _carved("x^2 + y^2 = 100")
    found = table[asking.REACH](asking.Reach(pane=1, model=request.model, start=CUBE))
    assert found[2] is None and found[0] == found[1]
    request = _carved("x + y + z = 0")
    found = table[asking.REACH](asking.Reach(pane=1, model=request.model, start=CUBE))
    assert found == (None, None, None)
    # An error is its words.
    request = _carved("1/0 + x = y + z")
    found = table[asking.REACH](asking.Reach(pane=1, model=request.model, start=CUBE))
    assert isinstance(found, str) and found


def _implicit(text=BALL, label="#1", variables=("x", "y", "z")):
    return _landing(text, label, PlotKind.IMPLICIT_SURFACE, variables)


async def test_an_implicit_surface_is_asked_for_over_the_box_wherever_it_goes(
    session, solids, engine
):
    session.add(_implicit())
    pane = solids.panes[1]
    assert pane.axes == ("x", "y", "z")
    await settle()
    assert engine.sent[-1][2].box == CUBE
    pane.say["stood"](1, [], [*DOMAIN, -5.0, 5.0], [])
    await answered(solids, engine)
    # Drawn in the box it asked for, it is asked for nothing more.
    at = len(engine.sent)
    pane.say["stood"](1, [], [*DOMAIN, -5.0, 5.0], [])
    await answered(solids, engine)
    assert engine.sent[at:] == []
    # A parametric sphere of radius 7 widens the box, and the implicit surface is asked
    # for again over the new one, once.
    session.add(_shaped("[7*COS(s)*SIN(t), 7*SIN(s)*SIN(t), 7*COS(t)]", "#2"))
    await answered(solids, engine)
    at = len(engine.sent)
    pane.say["stood"](2, [-7.0, 7.0, -7.0, 7.0] * 3, [-7.0, 7.0] * 3, [0, 1, 0, 1])
    pane.say["stood"](2, [-7.0, 7.0, -7.0, 7.0] * 3, [-7.0, 7.0] * 3, [0, 1, 0, 1])
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent[at:] if one[2].plot == 1]
    assert [one.box for one in asked] == [((-7.0, 7.0),) * 3]
    assert session.backend.panes[1].box == ((-7.0, 7.0),) * 3


async def test_a_plane_through_an_implicit_sphere_stands_on_the_box_typed(
    session, solids, engine
):
    session.add(_implicit("x^2 + y^2 + z^2 = 25"))
    session.add(_plotted("y + 1", "#2"))
    pane = solids.panes[1]
    await drain(page_of(solids), engine)
    asked = [one[2] for one in engine.sent if one[1] == asking.GRID]
    assert asked[0].box == CUBE
    assert (asked[-1].xdomain, asked[-1].ydomain) == (VIEW, VIEW)
    engine.sent.clear()
    await _boxed(solids, engine, ["-3", "3", "-3", "3", "-3", "3"])
    await drain(page_of(solids), engine)
    asked = {one[2].plot: one[2] for one in engine.sent if one[1] == asking.GRID}
    assert asked[1].box == ((-3.0, 3.0),) * 3
    assert (asked[2].xdomain, asked[2].ydomain) == ((-3.0, 3.0),) * 2
    assert pane.fields[:6] == ("-3", "3") * 3


async def test_a_legend_row_picks_the_shape_its_fields_are_about(session, solids):
    session.add(_shaped(SPHERE))
    session.add(_shaped(HELIX, "#2", PlotKind.SPACE_CURVE, ("s",)))
    pane = solids.panes[1]
    assert pane.parametric[0] == 2
    # A space curve's legend menu has no wire to toggle: it is only lines.
    assert _labels(pane.say["card"](_deep(pointed=2))) == [f"Remove #2  {HELIX}"]
    pane.say["card"](_deep(pointed=1))
    assert pane.parametric == (1, ("s ▾", "t ▾"), TURN + TURN)


def test_the_page_puts_the_z_axis_on_the_edge_python_would():
    """The page chooses the z axis's edge itself, since it turns the camera without
    asking Python; its `_upright` is `surface.upright` written again, and must keep the
    same corners in the same order and the same slack."""
    from rederive.plot import surface

    source = (PAGE / "plot3d.js").read_text(encoding="utf-8")
    corners = re.search(r"const CORNERS = (\[.*?\]);\n", source).group(1)
    assert corners == str([list(map(int, one)) for one in surface.CORNERS])
    body = _method(_drawing("plot3d.js", "Solid"), "_upright")
    assert "look.slack" in body
    assert "side / ahead" in body and "side / half" in body
    anchor = _method(_drawing("plot3d.js", "Solid"), "_anchor")
    assert "at.z < -half" in anchor


def test_the_page_writes_its_export_names_above_the_picture():
    body = _method(_drawing("plot3d.js", "Solid"), "_photograph")
    assert "shot.height = source.height + strip;" in body
    assert "ctx.drawImage(source, 0, strip);" in body
    assert "ctx.translate(0, strip);" in body


def test_the_page_draws_a_surfaces_lines_over_it_in_either_look():
    """A solid surface keeps its mesh lines, dark, as on the desktop: the lines are
    shown whatever the look, the lit triangles are pushed back under them as the
    occluder is, and the look picks which of the colors Python sent the lines take."""
    body = _drawing("plot3d.js", "Standing")
    constructor = _method(body, "constructor")
    for material in ("this.solid", "this.occluder"):
        made = constructor[constructor.index(f"{material} = new") :]
        made = made[: made.index("});")]
        assert "polygonOffset: true" in made
        assert "look.wire.offset[0]" in made and "look.wire.offset[1]" in made
    assert "this.lines.visible = !this.hidden && Boolean(this.matches) && this.strandPoints > 0;" in body
    tints = _method(body, "_strandTints")
    assert "this.wire ? this.wireTints : this.edgeTints" in tints
    strands = _method(body, "_strands")
    assert "message.edgecolors" in strands and "message.paperedgecolors" in strands


def test_the_page_draws_its_lines_as_wide_as_the_desktop_does():
    """A surface's mesh and a space curve are `CURVE_WIDTH` CSS pixels wide, as the
    desktop draws them in logical pixels. WebGL draws its own lines a pixel wide
    whatever width is asked for, so they are three.js's wide lines, which measure their
    width against the size of the card: it is handed to them before every frame, so a
    resized pane and a picture of it keep the width."""
    import importlib.util

    source = (PAGE / "plot3d.js").read_text(encoding="utf-8")
    vendored = ("LineSegments2", "LineSegmentsGeometry", "LineMaterial")
    for name in vendored:
        assert f"import {{ {name} }} from './three/{name}.js';" in source
    spec = importlib.util.spec_from_file_location(
        "build_web", PAGE.parent / "tools" / "build_web.py"
    )
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    assert {f"examples/jsm/lines/{name}.js" for name in vendored} <= set(
        build.BUNDLED["three"]
    )
    body = _drawing("plot3d.js", "Standing")
    constructor = _method(body, "constructor")
    assert "this.strands = new LineSegmentsGeometry();" in constructor
    assert "new LineMaterial({ vertexColors: true, linewidth: look.wire.width })" in (
        constructor
    )
    assert "this.lines.material.resolution.copy(size);" in _method(body, "measure")
    # three.js draws a wide-line geometry with the number of segments it was first
    # drawn with until it is disposed, so a longer list of them disposes it first.
    strands = _method(body, "_strands")
    assert strands.index("this.strands.dispose();") < strands.index(
        "this.strands.setPositions("
    )
    paint = _method(_drawing("plot3d.js", "Solid"), "_paint")
    assert paint.index("plot.measure(size)") < paint.index("this.renderer.render(")


async def test_the_page_is_handed_the_lines_width_of_the_desktop(session, page):
    assert page.look["wire"]["width"] == appearance.CURVE_WIDTH


async def test_the_page_is_handed_the_slack_of_the_z_axis_edge(session, page):
    assert page.look["slack"] == appearance.UPRIGHT_SLACK
