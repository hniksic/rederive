"""Tests for the sliders of plot windows: which variables get them, how they move, and
that the picture follows them.

In a window each name is a variable, on an axis or a parameter, or a number, with a
slider, for every plot there. The tables of which are which go through the app's own path,
from a typed line to the window that received it, on a fake backend. The windows
themselves are driven offscreen, and the browser's panes on a fake page.
"""

import asyncio
import math
import types
from dataclasses import replace

import numpy as np
import pytest
from fakepage import FakeEngine, FakePage, FakeSolids, bridge
from fakeplot import FakeBackend, InlineExecutor
from test_plot import InlineSession, QueuedSession, qt  # noqa: F401

from rederive.engine.boundary import Allowed
from rederive.engine.context import Context
from rederive.model import plotting
from rederive.model.session import Session
from rederive.plot import evaluate, forms, resample
from rederive.plot import protocol as plots
from rederive.plot.model import Plot
from rederive.plot.protocol import PlotKind, WindowKind
from rederive.plot.session import PlotSession, curves
from rederive.plot.sliders import FIELDS, Slider, Sliders
from rederive.plot.web import protocol as asking
from rederive.plot.web import sampler
from rederive.plot.web.backend import WebBackend, WorkerExecutor
from rederive.syntax import ParseState, parse_expression

bridge()

FLAT, SOLID = WindowKind.TWO_D, WindowKind.THREE_D


def parsed(text):
    return parse_expression(text, ParseState()).node


async def classified(text, *lines, session=None):
    """The request the Plot command sends for `text`, after authoring `lines`."""
    from rederive.ui.app import RederiveApp

    session = session or Session()
    for line in lines:
        session.author(line)
    entry = session.author(text)
    app = types.SimpleNamespace(session=session)
    return await RederiveApp._classified(app, f"#{entry.number}")


@pytest.fixture
def registry():
    """A plot session over windows that draw nothing."""
    return PlotSession(FakeBackend(), InlineExecutor())


async def shown(registry, *texts, kind=None, lines=(), session=None):
    """The window where `texts` were plotted one after another: a new one of `kind`, or
    the one the first of them opens."""
    if kind is not None:
        registry.open(kind)
    session = session or Session()
    for at, text in enumerate(texts):
        registry.add(await classified(text, *(lines if at == 0 else ()), session=session))
    (window,) = registry.windows.values()
    return window


def offered(choices):
    """The lines of an axis's or a parameter's menu, the checked ones with a star."""
    return ["*" * one.checked + one.label for one in choices]


def read(window):
    """How a window reads its plots: the kind, variables and sliders of each."""
    return [
        (plot.kind, "".join(plot.options.variables), "".join(plot.options.sliders))
        for plot in window.plots
    ]


# -- which variables are drawn over ----------------------------------------------


@pytest.mark.parametrize(
    ("window", "text", "kind", "over", "sliders"),
    [
        (FLAT, "SIN(m*x)", PlotKind.CURVE, "x", "m"),
        (FLAT, "a*(x - b)^2 + c", PlotKind.CURVE, "x", "abc"),
        (FLAT, "x^2/a^2 + y^2/b^2 = 1", PlotKind.IMPLICIT, "xy", "ab"),
        (FLAT, "[a*COS(t), b*SIN(t)]", PlotKind.PARAMETRIC, "t", "ab"),
        (FLAT, "x*y", PlotKind.CURVE, "x", "y"),
        (FLAT, "x + y + z < 5", PlotKind.REGION, "xy", "z"),
        # Points take no variables, so all that their coordinates hold are sliders.
        (FLAT, "[[0, 0], [a, b]]", PlotKind.DATA, "", "ab"),
        (SOLID, "SIN(m*x)", PlotKind.SURFACE, "xy", "m"),
        (SOLID, "a*x^2 + b*y^2", PlotKind.SURFACE, "xy", "ab"),
        (SOLID, "x^2 + y^2 + z^2 = r^2", PlotKind.IMPLICIT_SURFACE, "xyz", "r"),
        (SOLID, "[a*COS(t), a*SIN(t), b*t]", PlotKind.PARAMETRIC_SURFACE, "bt", "a"),
        (SOLID, "z = a*x^2", PlotKind.SURFACE, "xy", "a"),
        (SOLID, "z = a*y", PlotKind.SURFACE, "xy", "a"),
        (SOLID, "z = s*t", PlotKind.SURFACE, "st", ""),
        (FLAT, "y = a", PlotKind.IMPLICIT, "y", "a"),
        (FLAT, "a*x = 1", PlotKind.IMPLICIT, "x", "a"),
        (FLAT, "z = x^2", PlotKind.CURVE, "x", ""),
        (FLAT, "y = t^2", PlotKind.CURVE, "t", ""),
        (FLAT, "s = v*t", PlotKind.CURVE, "v", "t"),
        (FLAT, "v = a*x", PlotKind.CURVE, "x", "a"),
    ],
)
async def test_the_names_new_to_an_open_window_start_by_the_order_list(
    registry, window, text, kind, over, sliders
):
    number = registry.open(window).window
    registry.add(await classified(text))
    assert read(registry.windows[number]) == [(kind, over, sliders)]


@pytest.mark.parametrize(
    ("text", "window", "kind", "over", "sliders"),
    [
        ("a*x + b", FLAT, PlotKind.CURVE, "x", "ab"),
        ("SIN(m*x)", FLAT, PlotKind.CURVE, "x", "m"),
        ("a*x^2 + b*y^2", SOLID, PlotKind.SURFACE, "xy", "ab"),
        ("y = a*x^2", FLAT, PlotKind.CURVE, "x", "a"),
        ("z = a*x^2", SOLID, PlotKind.SURFACE, "xy", "a"),
        ("[a*COS(t), b*SIN(t)]", FLAT, PlotKind.PARAMETRIC, "t", "ab"),
        ("SIN(s)*COS(t)", FLAT, PlotKind.CURVE, "t", "s"),
        ("x*y", SOLID, PlotKind.SURFACE, "xy", ""),
        ("w = v + 1", FLAT, PlotKind.CURVE, "v", ""),
        # Solved for the only one on the list, it is a function of the others, not the
        # level line or plane it would be with sliders for all of them.
        ("y = t^2", FLAT, PlotKind.CURVE, "t", ""),
        ("z = t^2", FLAT, PlotKind.CURVE, "t", ""),
        ("x = 1/t", FLAT, PlotKind.CURVE, "t", ""),
        ("y = s*t", FLAT, PlotKind.CURVE, "t", "s"),
        # A letter alone on the left is the height, whatever it is called.
        ("v = x^2", FLAT, PlotKind.CURVE, "x", ""),
        ("v = x*y", SOLID, PlotKind.SURFACE, "xy", ""),
        ("z = s*t", SOLID, PlotKind.SURFACE, "st", ""),
        ("z = a*s*t", SOLID, PlotKind.SURFACE, "st", "a"),
        # A name alone is a level to be moved.
        ("y = a", FLAT, PlotKind.IMPLICIT, "y", "a"),
        ("x = a", FLAT, PlotKind.IMPLICIT, "x", "a"),
        ("z = a", SOLID, PlotKind.SURFACE, "xy", "a"),
        # Three expressions are a shape in space whatever their names.
        ("[COS(s)*SIN(t), SIN(s)*SIN(t), COS(t)]", SOLID, "parametric surface", "st", ""),
        ("[x, COS(t), SIN(t)]", SOLID, "parametric surface", "xt", ""),
    ],
)
async def test_with_no_window_open_the_order_list_names_the_axes(
    registry, text, window, kind, over, sliders
):
    registry.add(await classified(text))
    (opened,) = registry.windows.values()
    assert opened.kind is window
    assert read(opened) == [(PlotKind(kind), over, sliders)]


async def test_a_vector_of_functions_is_drawn_over_their_variables(registry):
    registry.add(await classified("[z = s*t, z = s + t]"))
    assert read(registry.windows[1]) == [(PlotKind.SURFACE, "st", "")] * 2


async def test_the_order_list_is_the_worksheets(registry):
    registry.add(await classified("SIN(m*x)", "VariableOrder := [m]"))
    assert read(registry.windows[1]) == [(PlotKind.CURVE, "m", "x")]


async def test_a_polar_window_draws_over_the_distance_and_the_angle(registry):
    number = registry.open(FLAT).window
    registry.windows[number].polar = True
    registry.add(await classified("r = a*COS(n*θ)"))
    assert read(registry.windows[number]) == [(PlotKind.CURVE, "θ", "an")]
    registry.add(await classified("1 + a*COS(n*θ + x)"))
    assert read(registry.windows[number])[1:] == [(PlotKind.CURVE, "θ", "xan")]


async def test_each_member_of_a_vector_has_the_sliders_it_holds(registry):
    registry.add(await classified("[a*x, x^2, b*x, a + b]"))
    assert [sliders for _, _, sliders in read(registry.windows[1])] == ["a", "", "b", "ab"]


async def test_an_assigned_variable_has_no_slider(registry):
    registry.add(await classified("a*x + b", "a := 3"))
    assert read(registry.windows[1]) == [(PlotKind.CURVE, "x", "b")]


async def test_a_demonstration_step_is_read_as_where_no_window_is_open(registry):
    number = registry.open(SOLID).window
    request = await classified("z = a*x^2")
    step = replace(request, window=number, demonstrating=True)
    registry.add(step)
    assert read(registry.windows[number]) == [(PlotKind.SURFACE, "xy", "a")]


# -- swapping names ----------------------------------------------------------------


async def test_a_name_is_a_variable_or_a_number_for_every_plot(registry):
    window = await shown(
        registry, "a*x^2 + b*y^2 + c*z^2 = 25", "z = a*y", kind=SOLID
    )
    ellipsoid = (PlotKind.IMPLICIT_SURFACE, "xyz", "abc")
    assert read(window) == [ellipsoid, (PlotKind.SURFACE, "xy", "a")]
    # Put on the first axis, a is there in both, and x has a slider.
    window.put("a", 0)
    assert read(window) == [
        (PlotKind.IMPLICIT_SURFACE, "ayz", "xbc"),
        (PlotKind.SURFACE, "ay", ""),
    ]
    assert window.names_on_axes() == (("a",), ("y",), ("z",))


async def test_a_number_draws_as_it_would_assigned(registry):
    window = await shown(
        registry, "SIN(x)", "b*x", "t*x", "COS(t)", "[b, b^2]", kind=FLAT
    )
    assert read(window)[3:] == [(PlotKind.CURVE, "", "t"), (PlotKind.DATA, "", "b")]
    window = await shown(PlotSession(FakeBackend(), InlineExecutor()), "a*x", kind=FLAT)
    window.swap_slider("a")
    window.session.add(await classified("x^2 + a^2 = 4"))
    assert read(window)[-1] == (PlotKind.IMPLICIT, "a", "x")


async def test_the_menu_of_an_axis_swaps_names(registry):
    window = await shown(registry, "s = v*t + a*t^2/2", kind=FLAT)
    assert [(one.label, one.detail) for one in window.axis_choices(0)] == [
        ("v", ""), ("s", "Swap axes"),
        ("a", "Use a slider for v"), ("t", "Use a slider for v"),
    ]
    window.put("t", 0)
    assert read(window) == [(PlotKind.CURVE, "t", "av")]
    assert offered(window.axis_choices(0)) == ["*t", "s", "a", "v"]
    # On the vertical axis, v gives s a slider.
    window.put("v", 1)
    assert window.names_on_axes() == (("t",), ("v",))
    assert set(read(window)[0][2]) == {"s", "a"}


async def test_an_axis_exchanges_its_name_with_the_other_axis(registry):
    window = await shown(registry, "x^2 + 4*y^2 = 4", kind=FLAT)
    window.put("y", 0)
    assert window.names_on_axes() == (("y",), ("x",))
    assert read(window) == [(PlotKind.IMPLICIT, "yx", "")]


async def test_a_name_takes_the_place_of_those_it_shares_an_expression_with(registry):
    window = await shown(registry, "a*t^2", "x^2", kind=FLAT)
    assert window.names_on_axes()[0] == ("t", "x")
    window.put("a", 0)
    assert window.names_on_axes()[0] == ("a", "x")
    assert read(window) == [(PlotKind.CURVE, "a", "t"), (PlotKind.CURVE, "x", "")]


async def test_the_axis_menu_names_every_displaced_variable(registry):
    window = await shown(registry, "a*t^2", "a*x^2", kind=FLAT)
    menu = window.axis_menu(0)
    assert offered(menu) == ["Horizontal axis", "*t", "*x", "a", "Variables..."]
    assert [choice.enabled for choice in menu] == [False, False, False, True, True]
    assert menu[-2].detail == "Use sliders for t and x"
    assert [one.label for one in menu if one.separated] == ["t", "a", "Variables..."]


@pytest.mark.parametrize(
    ("kind", "expression", "parametric", "name", "displaced"),
    [
        (FLAT, "a*x", "[a*COS(t), a*SIN(t)]", "a", "t"),
        (SOLID, "SIN(m*x)", "[m*COS(t), m*SIN(t), t*s]", "m", "s"),
    ],
)
async def test_axis_choice_names_a_parameter_displaced_in_another_plot(
    registry, kind, expression, parametric, name, displaced
):
    window = await shown(registry, expression, parametric, kind=kind)
    menu = window.axis_menu(0)
    editor = window.variables_sections()[0][1][0].choices
    for choices in (menu, editor):
        choice = next(one for one in choices if one.name == name)
        assert choice.detail == f"Use sliders for {displaced} and x"
    window.put(name, 0)
    assert {slider.name for slider in window.sliders} == {displaced, "x"}


async def test_a_clash_gives_the_earlier_name_a_slider_and_says_so(registry):
    window = await shown(registry, "SIN(t)", "SIN(x - t)", kind=FLAT)
    assert read(window) == [(PlotKind.CURVE, "", "t"), (PlotKind.CURVE, "x", "t")]
    assert window.noted == ("t",)
    window.put("t", 0)
    assert read(window) == [(PlotKind.CURVE, "t", ""), (PlotKind.CURVE, "t", "x")]


async def test_v_goes_through_the_names_that_can_be_on_the_axis(registry):
    window = await shown(registry, "s = v*t + a*t^2/2", kind=FLAT)
    seen = [window.names_on_axes()[0]]
    for _ in range(3):
        window.swap_slider()
        seen.append(window.names_on_axes()[0])
    assert {name for (name,) in seen[1:]} == {"a", "t", "v"}
    assert seen[3] == seen[0]


async def test_a_slider_is_as_it_was_when_its_name_leaves_the_axis(registry):
    window = await shown(registry, "a*x", kind=FLAT)
    window.sliders["a"].typed("high", 20.0)
    window.sliders["a"].typed("value", 12.0)
    window.swap_slider("a")
    assert "a" not in window.sliders
    window.swap_slider("x")
    assert (window.sliders["a"].value, window.sliders["a"].high) == (12.0, 20.0)


async def test_a_plot_removed_and_plotted_again_looks_as_it_did(registry):
    session = Session()
    window = await shown(registry, "a*x", session=session)
    window.swap_slider("a")
    window.sliders.move("x", 3.0)
    before = read(window)
    window.remove(window.plots[0])
    assert len(window.sliders) == 0
    registry.add(await classified("a*x", session=session))
    assert read(window) == before == [(PlotKind.CURVE, "a", "x")]
    assert window.sliders["x"].value == 3.0


async def test_a_swap_leaves_the_plots_without_the_names_alone(registry):
    window = await shown(registry, "a*x", "t^2", kind=FLAT)
    other = window.plots[1]
    window.swap_slider("a")
    assert window.plots[1] is other


async def test_a_surface_gets_other_axes_from_its_menus(registry):
    window = await shown(registry, "SIN(m*x)", kind=SOLID)
    assert window.names_on_axes() == (("x",), ("y",), ("z",))
    window.put("m", 1)
    assert read(window) == [(PlotKind.SURFACE, "xm", "")]
    # The axis's own name turns m back into a number.
    assert offered(window.axis_choices(1)) == ["*m", "x", "Reset axis"]
    window.put("y", 1)
    assert read(window) == [(PlotKind.SURFACE, "xy", "m")]


@pytest.mark.parametrize("points_first", [True, False])
async def test_a_name_that_points_hold_stays_a_number(registry, points_first):
    texts = ["[[0, 0], [a, b]]", "a*x"][:: 1 if points_first else -1]
    window = await shown(registry, *texts, kind=FLAT)
    before = read(window)
    # Points are drawn over nothing, so a stays a number for the curve too.
    assert window.axis_choices(0) == ()
    window.swap_slider("a")
    label = "#1" if points_first else "#2"
    assert window.message == f"{label} can't be drawn over a"
    assert read(window) == before
    assert window.names_on_axes()[0] == ("x",)
    window.remove(window.plots[0 if points_first else 1])
    window.swap_slider("a")
    assert read(window) == [(PlotKind.CURVE, "a", "x")]


async def test_a_swap_is_refused_by_an_expression_without_a_label(registry):
    window = await shown(registry, "a*x", kind=FLAT)
    registry.add(replace(await classified("[[0, 0], [a, b]]"), label=""))
    before = read(window)
    window.swap_slider("a")
    assert window.message == "[[0, 0], [a, b]] can't be drawn over a"
    assert read(window) == before and "x" in window.sliders.roles.variables


async def test_the_menu_of_a_parameter_chooses_among_the_names_of_the_shape(registry):
    window = await shown(registry, "[a*COS(t), a*SIN(t), b*t]", kind=SOLID)
    assert read(window) == [(PlotKind.PARAMETRIC_SURFACE, "bt", "a")]
    (plot,) = window.plots
    assert offered(window.parameter_choices(plot, 0)) == [
        "*b", "a", "Draw a curve with a slider for b",
    ]
    window.choose_parameter(plot, 0, "")
    assert read(window) == [(PlotKind.SPACE_CURVE, "t", "ab")]


async def test_axis_menu_distinguishes_adding_from_replacing_a_name(registry):
    window = await shown(registry, "a*x", "a", "t^2", kind=FLAT)
    window.remove(window.plots[0])
    assert window.names_on_axes()[0] == ("t",)
    assert offered(window.axis_choices(0)) == ["*t", "a"]
    assert window.axis_choices(0)[-1].detail == "Add to this axis"
    window.put("a", 0)
    assert window.names_on_axes()[0] == ("a", "t")


@pytest.mark.parametrize("assigned", [False, True])
async def test_a_surface_is_constant_along_an_axis_whose_name_has_a_value(
    registry, assigned
):
    lines = ("y := 1",) if assigned else ()
    texts = ("z = x*y", "x^2 + y^2 + z^2 = 9")
    window = await shown(registry, *texts, kind=SOLID, lines=lines)
    if not assigned:
        window.session.settle(window.number, lambda roles: roles._number({"y"}) or {"y"})
    assert [kind for kind, _, _ in read(window)] == [
        PlotKind.SURFACE,
        PlotKind.IMPLICIT_SURFACE,
    ]
    for plot in window.plots:
        assert "y" not in plot.options.variables
        assert plot.options.sliders == (() if assigned else ("y",))


async def test_polar_coordinates_change_no_name(registry):
    window = await shown(registry, "r = a*COS(n*θ)", kind=FLAT)
    before = (read(window), window.names_on_axes())
    for polar in (True, False):
        window.polar = polar
        for plot in window.plots:
            plot.reread(polar)
    assert (read(window), window.names_on_axes()) == before


async def test_a_demonstration_step_forgets_the_roles_of_the_last(registry):
    number = registry.open(FLAT).window
    window = registry.windows[number]
    registry.add(replace(await classified("a*x"), window=number, demonstrating=True))
    window.swap_slider("a")
    assert read(window) == [(PlotKind.CURVE, "a", "x")]
    registry.add(replace(await classified("a*x + 1"), window=number, demonstrating=True))
    assert read(window) == [(PlotKind.CURVE, "x", "a")]


# -- a slider ---------------------------------------------------------------------


def test_a_slider_starts_at_one_in_a_range_about_zero():
    slider = Slider.of(Allowed("a"))
    assert (slider.low, slider.high, slider.value) == (-5, 5, 1)
    assert slider.at(50) == 0.0 and slider.at(61) == 1.1


@pytest.mark.parametrize(
    ("allowed", "low", "high", "value"),
    [
        (Allowed("a", low=2, high=3, closed_low=True, closed_high=True), 2, 3, 2),
        (Allowed("a", low=0), 0, 10, 1),
        (Allowed("a", high=-3, closed_high=True), -13, -3, -13),
        (Allowed("n", integer=True), -5, 5, 1),
        (Allowed("n", True, low=0.5, high=3.5), 1, 3, 1),
        # An open end is no value of the variable, so it starts a step in.
        (Allowed("a", low=2, high=3), 2, 3, 2.01),
        (Allowed("n", True, low=2), 3, 12, 3),
    ],
)
def test_a_slider_has_the_range_its_variable_is_declared_on(allowed, low, high, value):
    slider = Slider.of(allowed)
    assert (slider.low, slider.high) == (low, high)
    assert slider.value == pytest.approx(value)
    assert all(allowed.holds(slider.at(step)) for step in range(slider.steps + 1))


def test_an_integer_moves_in_whole_numbers():
    slider = Slider.of(Allowed("n", integer=True))
    assert slider.steps == 10
    assert slider.nudged(1) == 2 and slider.nudged(10) == 5
    assert "2.5" in slider.typed("value", 2.5)
    assert slider.value == 1


def test_an_integer_on_a_wide_range_still_moves_in_whole_numbers():
    slider = Slider.of(Allowed("n", True, low=0, high=1e12, closed_low=True))
    assert slider.steps < 2**31
    assert slider.nudged(1) == 2 and slider.nudged(-10) == 0
    assert all(slider.allowed.holds(slider.at(step)) for step in (0, 1, 333_333))
    slider.value = slider.at(slider.steps)
    assert slider.value == slider.high and slider.position == slider.steps


def test_a_typed_value_need_not_be_on_a_step():
    slider = Slider.of(Allowed("a"))
    assert slider.typed("value", math.pi / 2) == ""
    assert slider.value == math.pi / 2
    assert slider.nudged(1) == pytest.approx(math.pi / 2 + 0.1)
    # One outside the range widens it.
    assert slider.typed("value", 7.0) == ""
    assert (slider.value, slider.high) == (7.0, 7.0)


def test_typed_ends_move_the_value_along_and_stay_in_the_domain():
    slider = Slider.of(Allowed("a", low=0))
    assert slider.typed("low", 3.0) == ""
    assert slider.value == 3.0
    assert slider.typed("low", -4.0) == ""
    assert slider.low == 0.0
    assert slider.typed("high", -1.0) == forms.BACKWARDS
    assert slider.typed("high", float("nan")) == forms.NOT_NUMBERS
    assert "not declared" in slider.typed("value", -1.0)


async def test_a_declaration_reaches_the_slider_as_numbers(registry):
    registry.add(await classified("a*x", "a :epsilon Real [0, 2*pi)"))
    (plot,) = registry.windows[1].plots
    sliders = Sliders()
    sliders.sync([plot])
    assert sliders["a"].high == pytest.approx(2 * math.pi)
    assert sliders["a"].at(100) < sliders["a"].high


def _plot(text, kind, over, sliders="", label="#1", **keywords):
    """A plot with sliders, as a window receives it."""
    request = plots.Add(
        worksheet=1,
        node=parsed(text),
        context=Context(),
        kind=kind,
        label=label,
        text=text,
        options=plots.Options(variables=tuple(over), sliders=tuple(sliders)),
        subject=plots.Subject(parsed(text), tuple(over + sliders)),
        **keywords,
    )
    (plot,) = curves(request)
    return plot


def test_a_window_has_one_slider_a_name_as_long_as_a_plot_has_it():
    one = _plot("a*x", PlotKind.CURVE, "x", "a")
    two = _plot("a + b*x", PlotKind.CURVE, "x", "ab", "#2")
    three = _plot("x^2 = a", PlotKind.IMPLICIT, "xa", "", "#3")
    sliders = Sliders()
    sliders.sync([one, two, three])
    assert [slider.name for slider in sliders] == ["a", "b"]
    assert sliders.selected == "a"
    sliders.move("b", 3.0)
    sliders.sync([one, two])
    assert (one.slider_values, two.slider_values) == ((1.0,), (1.0, 3.0))
    sliders.sync([one])
    assert [slider.name for slider in sliders] == ["a"] and sliders.selected == "a"
    # One that went comes back as it was, until the window is cleared.
    sliders.sync([one, two])
    assert sliders["b"].value == 3.0
    sliders.clear()
    sliders.sync([one, two])
    assert sliders["b"].value == 1.0


def test_a_picture_says_the_values_of_the_sliders_it_shows():
    one = _plot("a*x", PlotKind.CURVE, "x", "a")
    two = _plot("a + b*x", PlotKind.CURVE, "x", "ab", "#2")
    sliders = Sliders()
    sliders.sync([one, two])
    sliders.move("a", 2.0)
    assert sliders.lines([one, two]) == ("a := 2, b := 1",)
    assert sliders.lines([one]) == ("a := 2",)


# -- the values in the samples ------------------------------------------------------


def _sampled(plot, *values):
    """The answer of a plot's sampling at slider `values`, over x and y in [-5, 5]."""
    plot.slider_values = values
    if not hasattr(plot, "closure"):
        plot.closure = plot.pair = None
    view = (-5.0, 5.0)
    if plots.dimension(plot.kind) is SOLID:
        return resample.grid_job(plot, view, view, (9, 9))(None)
    return resample.job(plot, view, view, (400.0, 400.0))(lambda *_: None)


def test_a_curve_is_sampled_at_its_sliders_by_one_closure(monkeypatch):
    plot = _plot("a*x + b", PlotKind.CURVE, "x", "ab")
    plot.closure, xs, ys = _sampled(plot, 2.0, -1.0)
    assert np.allclose(ys, 2 * xs - 1)
    # A slider that moved costs a sampling and no conversion.
    monkeypatch.setattr(evaluate, "_converted", lambda *_: pytest.fail("converted"))
    again, xs, ys = _sampled(plot, 0.5, 3.0)
    assert np.allclose(ys, xs / 2 + 3)
    # The closure of the curve as it was drawn still gives that curve.
    assert plot.closure(np.array([1.0]))[0] == 1.0


def test_every_kind_is_drawn_at_its_sliders():
    _, _, sampled, *_ = _sampled(
        _plot("[a*COS(t), b*SIN(t)]", PlotKind.PARAMETRIC, "t", "ab"), 3.0, 2.0
    )
    assert np.allclose((sampled.xs / 3) ** 2 + (sampled.ys / 2) ** 2, 1)
    _, ((xs, ys, values),) = _sampled(
        _plot("x^2 + y^2 = r^2", PlotKind.IMPLICIT, "xy", "r"), 2.0
    )
    assert values[0, 0] == pytest.approx(46)
    _, ((xs, ys, inside),) = _sampled(_plot("x < a", PlotKind.REGION, "x", "a"), 2.0)
    assert (inside == (xs[:, None] < 2)).all()
    _, xs, ys = _sampled(_plot("[[0, 0], [a, 2*a]]", PlotKind.DATA, "", "a"), 1.5)
    assert ys.tolist() == [0, 3]
    _, xs, ys, heights, *_ = _sampled(
        _plot("a*x + y", PlotKind.SURFACE, "xy", "a"), 3.0
    )
    assert np.allclose(heights, 3 * xs[:, None] + ys)
    _, _, _, points, *_ = _sampled(
        _plot("[a*COS(t), a*SIN(t), t]", PlotKind.SPACE_CURVE, "t", "a"), 2.0
    )
    assert np.allclose(np.hypot(points[:, 0], points[:, 1]), 2)
    _, xs, ys, zs, values, _ = _sampled(
        _plot("x + y + z = a", PlotKind.IMPLICIT_SURFACE, "xyz", "a"), 4.0
    )
    assert values[0, 0, 0] == pytest.approx(-19)
    _, _, _, points, *_ = _sampled(_plot("[a, 1, 2*a]", PlotKind.POINTS, "", "a"), 2.0)
    assert points.tolist() == [[2, 1, 4]]


def test_a_polar_curve_is_drawn_at_its_sliders():
    plot = _plot("r = a*θ", PlotKind.IMPLICIT, "rθ", "a")
    plot.reread(True)
    _, closure, sampled, *_ = _sampled(plot, 2.0)
    assert np.allclose(np.hypot(sampled.xs, sampled.ys), np.abs(2 * sampled.ts))
    assert closure(np.array([1.0]))[0] == 2.0


def test_a_name_the_expression_lacks_is_never_one_of_its_sliders():
    """A coordinate the expression doesn't hold needs a name, which is a placeholder."""
    for text, kind, over, sliders in (
        ("x^2", PlotKind.CURVE, "", "x"),
        ("x^2*y = 4", PlotKind.IMPLICIT, "x", "y"),
        ("[x, x^2]", PlotKind.PARAMETRIC, "", "tx"),
    ):
        plot = _plot(text, kind, over, sliders)
        for polar in (False, True):
            plot.reread(polar)
            assert len(set(plot.arguments)) == len(plot.arguments), (text, polar)


async def test_a_program_gets_the_slider_values_at_each_point(registry):
    definition = "stp(u, v) := PROG(IF(u < v, RETURN 0), 1)"
    request = await classified("stp(x, a)", "InputMode := Word", definition)
    assert request.pointwise and request.options.sliders == ("a",)
    (plot,) = curves(request)
    _, xs, ys = _sampled(plot, 2.0)
    assert np.nanmax(ys[xs < 1.9]) == 0 and np.nanmin(ys[xs > 2.1]) == 1


@pytest.mark.parametrize(
    ("text", "limit"),
    [
        (text, limit)
        for text in ("SUM(1/(k^2 + 1), k, 1, n)", "PRODUCT(k + 1/3, k, 1, n)")
        for limit in ("5", "1", "0", "-3", "5/2", "-5/2")
    ],
)
async def test_the_limit_of_a_sum_can_have_a_slider(text, limit):
    """It is the sum that Simplify finds, with fractional and backward limits too, and
    over all of x at once."""
    session = Session()
    session.author(text.replace("n)", f"{limit})"))
    exact = float(parsed_number(await session.approx("#1")))
    closure = evaluate.closure(parsed(f"x*{text}"), Context(), ("x", "n"))
    values = closure(np.array([1.0, 2.0]), eval(limit))
    assert values.tolist() == pytest.approx([exact, 2 * exact], rel=1e-8)


def parsed_number(entry):
    """The number an answer is."""
    return evaluate.number(entry.node, Context(), float("nan"))


def test_the_terms_of_a_long_sum_are_not_held_together():
    import tracemalloc

    closure = evaluate.closure(parsed("SUM(SIN(k*x)/k, k, 1, n)"), Context(), ("x", "n"))
    xs = np.linspace(0.5, 1.5, 1000)
    closure(xs, 2.0)
    tracemalloc.start()
    values = closure(xs, 3000.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # All the terms would take 48 MB.
    assert peak < 2e6
    assert values == pytest.approx((np.pi - xs) / 2, abs=1e-2)
    assert np.isnan(closure(xs, 1e9)).all()


def test_a_sum_whose_limit_varies_over_a_surface_is_right_at_each_point():
    closure = evaluate.closure(parsed("SUM(x^k/k!, k, 0, n)"), Context(), ("x", "n"))
    values = closure(np.array([1.0, 1.0, 2.0]), np.array([1.0, 2.0, 2.0]))
    assert values.tolist() == pytest.approx([2, 2.5, 5])


# -- the desktop's windows -----------------------------------------------------------


@pytest.fixture
def flat(qt):  # noqa: F811
    from rederive.plot.qt.window2d import Window2D

    window = Window2D(1, InlineSession())
    yield window
    window.close()


@pytest.fixture
def deep(qt):  # noqa: F811
    window3d = pytest.importorskip("rederive.plot.qt.window3d")
    window = window3d.Window3D(1, InlineSession(), grid=16)
    yield window
    window.close()


def _key(window, text, shift=False):
    from pyqtgraph.Qt import QtCore, QtGui

    key = QtGui.QKeySequence(text)[0].key()
    modifiers = QtCore.Qt.KeyboardModifier
    window.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            key,
            modifiers.ShiftModifier if shift else modifiers.NoModifier,
        )
    )


def test_dragging_a_slider_redraws_the_curve_and_leaves_the_view(flat):
    plot = flat.add(_plot("a*x", PlotKind.CURVE, "x", "a"))
    view = flat.canvas.viewRange()
    flat.panel.rows["a"].track.setValue(100)
    assert np.allclose(plot.ys, 5 * plot.xs)
    flat.slide("a", 90)
    assert np.allclose(plot.ys, 4 * plot.xs)
    assert flat.canvas.viewRange() == view
    assert flat.panel.rows["a"].fields["value"].text() == "4"


def test_the_keys_move_the_selected_slider(flat):
    flat.add(_plot("a*x + b", PlotKind.CURVE, "x", "ab"))
    sliders = flat.sliders
    _key(flat, ".")
    assert sliders["a"].value == 1.1
    # With Shift, a period and a comma are other characters.
    _key(flat, ">", shift=True)
    _key(flat, ";", shift=True)
    _key(flat, ";", shift=True)
    assert sliders["a"].value == pytest.approx(0.1)
    _key(flat, "S")
    _key(flat, ",")
    assert (sliders.selected, sliders["b"].value) == ("b", 0.9)


def test_a_typed_slider_takes_expressions(flat):
    flat.add(_plot("a*x", PlotKind.CURVE, "x", "a"))
    fields = flat.panel.rows["a"].fields
    for field, typed in (("value", "π/2"), ("high", "2π")):
        fields[field].setText(typed)
        fields[field].editingFinished.emit()
    slider = flat.sliders["a"]
    assert (slider.value, slider.high) == pytest.approx((math.pi / 2, 2 * math.pi))
    assert fields["high"].text() == "6.28319"
    fields["value"].setText(")")
    fields["value"].editingFinished.emit()
    assert fields["value"].text() == "1.5708"
    assert "a slider" in flat.status.text()
    # A field left as it was changes nothing, not even by what it doesn't show.
    fields["value"].editingFinished.emit()
    assert slider.value == math.pi / 2


def _shown(window, qt, plot):  # noqa: F811
    """Add a plot and show the window, as its fields have focus only there."""
    window.add(plot)
    window.show()
    window.activateWindow()
    qt.processEvents()


def _press(window, *keys):
    """Press keys where the focus is. A longer name is a key, other text is typed."""
    from pyqtgraph.Qt import QtCore, QtTest

    for key in keys:
        named = getattr(QtCore.Qt.Key, f"Key_{key}") if len(key) > 1 else key
        QtTest.QTest.keyClick(window.focusWidget(), named)


def _surface_fields(deep):
    rows = deep.panel.rows
    return [
        *(deep.fields[name] for name in deep.BOUNDS),
        *(rows[name].fields[field] for name in "ab" for field in FIELDS),
    ]


def test_tab_goes_through_the_fields_and_around(deep, qt):  # noqa: F811
    _shown(deep, qt, _plot("a*x^2 + b*y^2", PlotKind.SURFACE, "xy", "ab"))
    fields = _surface_fields(deep)
    # The keys are the window's until a field is clicked.
    assert not any(field.hasFocus() for field in fields)
    fields[0].setFocus()
    for field in (*fields[1:], fields[0]):
        _press(deep, "Tab")
        assert field.hasFocus() and field.selectedText() == field.text()
    for field in reversed(fields):
        _press(deep, "Backtab")
        assert field.hasFocus()


def test_tab_applies_the_field_it_leaves(deep, qt):  # noqa: F811
    _shown(deep, qt, _plot("a*x^2 + b*y^2", PlotKind.SURFACE, "xy", "ab"))
    deep.fields["x0"].setFocus()
    deep.fields["x0"].selectAll()
    _press(deep, "-", "2", "Tab")
    assert deep.xdomain == (-2, 5)
    _press(deep, "3", "Tab")
    assert deep.xdomain == (-2, 3)
    # A value that widens the range does so in the field Tab goes to, which, left
    # alone, doesn't take it back.
    fields = deep.panel.rows["a"].fields
    fields["value"].setFocus()
    fields["value"].selectAll()
    _press(deep, "-", "9", "Tab")
    assert fields["low"].selectedText() == "-9"
    _press(deep, "Tab")
    assert (deep.sliders["a"].value, deep.sliders["a"].low) == (-9, -9)


def test_tab_leaves_the_fields_it_passes_as_they_are(deep, qt):  # noqa: F811
    _shown(deep, qt, _plot("a*x", PlotKind.SURFACE, "xy", "a"))
    deep.fields["x0"].setText("-2π")
    deep._edited()
    domain = deep.xdomain
    assert domain[0] == -2 * math.pi
    deep.fields["x0"].setFocus()
    _press(deep, "Tab", "Tab")
    assert deep.xdomain == domain


def test_an_answer_leaves_what_is_typed_meanwhile(qt):  # noqa: F811
    window3d = pytest.importorskip("rederive.plot.qt.window3d")
    window = window3d.Window3D(1, QueuedSession(), grid=16)
    _shown(window, qt, _plot("x*y", PlotKind.SURFACE, "xy"))
    window.session.run()
    window.fields["x0"].setFocus()
    window.fields["x0"].selectAll()
    _press(window, "-", "2", "Tab", "1")
    window.session.run()
    assert window.xdomain == (-2, 5)
    assert window.fields["x1"].text() == "1"
    _press(window, "2", "Return")
    window.session.run()
    assert window.xdomain == (-2, 12)
    window.close()


def test_tab_goes_between_the_range_and_the_sliders(flat, qt):  # noqa: F811
    _shown(flat, qt, _plot("[a*COS(t), SIN(t)]", PlotKind.PARAMETRIC, "t", "a"))
    fields = flat.panel.rows["a"].fields
    flat.range_low.setFocus()
    flat.range_low.selectAll()
    _press(flat, "0", "Tab")
    assert flat.plots[0].trange == pytest.approx((0, math.pi), abs=1e-4)
    _press(flat, "Tab")
    assert fields["value"].hasFocus()
    _press(flat, "Backtab")
    assert flat.range_high.hasFocus()


def test_tab_scrolls_to_the_slider_it_goes_to(flat, qt):  # noqa: F811
    names = "abcdfghk"
    _shown(flat, qt, _plot(" + ".join(names) + " + x", PlotKind.CURVE, "x", names))
    rows = flat.panel.rows
    rows["a"].fields["value"].setFocus()
    _press(flat, "Backtab")
    assert rows["k"].fields["high"].hasFocus()
    assert not rows["k"].fields["high"].visibleRegion().isEmpty()


def test_an_integer_slider_takes_a_wide_range(flat):
    allowed = (Allowed("n", integer=True),)
    plot = _plot("x + n", PlotKind.CURVE, "x", "n")
    subject = replace(plot.source.subject, allowed=allowed)
    plot.source = replace(plot.source, subject=subject)
    flat.add(plot)
    flat._typed_slider("n", "high", 1e12)
    flat.nudge_slider(1)
    assert (flat.sliders["n"].high, flat.sliders["n"].value) == (1e12, 2)


def test_a_drag_samples_one_at_a_time_and_ends_at_the_last_value(qt):  # noqa: F811
    from rederive.plot.qt.window2d import Window2D

    window = Window2D(1, QueuedSession())
    plot = window.add(_plot("a*x", PlotKind.CURVE, "x", "a"))
    window.session.run()
    for step in (70, 80, 90):
        window.slide("a", step)
    # The first is being sampled, and is drawn; then the last is.
    assert len(window.session.jobs) == 1
    window.session.run()
    assert np.allclose(plot.ys, 2 * plot.xs)
    window.session.run()
    assert np.allclose(plot.ys, 4 * plot.xs)
    assert window.session.jobs == []
    window.close()


def test_tracing_and_its_points_follow_the_slider(flat):
    flat.add(_plot("x^2 - a", PlotKind.CURVE, "x", "a"))
    flat.trace()
    flat._trace_to(0.5)
    flat.snap(backwards=False)
    assert flat._trace_x == pytest.approx(1.0)
    flat.slide("a", 90)
    flat.snap(backwards=False)
    assert flat._trace_x == pytest.approx(2.0)
    assert flat.traced_text == "[2.000000, 0.000000]"


def test_an_intersection_follows_the_slider_of_the_other_curve(flat):
    flat.add(_plot("x", PlotKind.CURVE, "x"))
    flat.add(_plot("a + 0*x", PlotKind.CURVE, "x", "a", "#2"))
    flat.trace()
    for step, at in ((60, 1.0), (80, 3.0)):
        flat.slide("a", step)
        flat._trace_to(0.5)
        flat.snap(backwards=False)
        assert flat._trace_x == pytest.approx(at)


def test_replotting_keeps_the_slider_where_it_was(flat):
    flat.add(_plot("a*x", PlotKind.CURVE, "x", "a"))
    flat.slide("a", 80)
    flat.add(_plot("a*x", PlotKind.CURVE, "x", "a"))
    assert flat.sliders["a"].value == 3.0
    flat.clear()
    assert len(flat.sliders) == 0 and not flat.panel.isVisibleTo(flat)


def test_the_window_makes_the_room_for_its_sliders(flat, qt):  # noqa: F811
    flat.add(_plot("x^2", PlotKind.CURVE, "x"))
    flat.present()
    qt.processEvents()
    height, picture = flat.height(), flat.plot.height()
    flat.add(_plot("a*x + b", PlotKind.CURVE, "x", "ab", "#2"))
    qt.processEvents()
    assert flat.height() > height and flat.plot.height() == picture
    flat.remove(flat.plots[1])
    qt.processEvents()
    assert (flat.height(), flat.plot.height()) == (height, picture)


def test_sliding_leaves_the_box_and_view_all_fits_it(deep):
    surface = deep.add(_plot("a*x", PlotKind.SURFACE, "xy", "a"))
    assert deep.zrange == (-5, 5)
    deep.slide("a", 80)
    assert surface.values.max() == pytest.approx(15)
    assert deep.zrange == (-5, 5)
    # View all is there to be pressed, though nothing was typed.
    assert deep.all_action.isEnabled()
    deep.all_action.trigger()
    assert deep.zrange == (-15, 15)


def test_an_implicit_surface_slides_in_the_box_it_stands_in(deep):
    ball = deep.add(_plot("x^2 + y^2 + z^2 = r^2", PlotKind.IMPLICIT_SURFACE, "xyz", "r"))
    box = deep.box_now
    deep.slide("r", 90)
    assert ball.item.visible() and ball.volume == box.spans == deep.box_now.spans


def test_a_sphere_a_slider_grows_out_of_the_box_is_fitted_by_view_all(deep):
    # With r at 4 the sphere has a radius of 16, beyond the box, which stays.
    text = "x^2 + y^2 + z^2 = 16*r^2"
    ball = deep.add(_plot(text, PlotKind.IMPLICIT_SURFACE, "xyz", "r"))
    box = deep.box_now
    deep.slide("r", 90)
    assert deep.box_now == box and not ball.item.visible()
    assert deep.status.text() == ""
    # View all finds it, and draws it whole in a box that holds it.
    assert deep.all_action.isEnabled()
    deep.all_action.trigger()
    for low, high in deep.box_now.spans:
        assert -18.0 < low < -16.0 and 16.0 < high < 18.0
    assert ball.item.visible() and ball.volume == deep.box_now.spans
    # Slid smaller, it stays in that box until View all fits it again.
    deep.slide("r", 70)
    fitted = deep.box_now
    assert ball.volume == fitted.spans
    deep.view_all()
    for low, high in deep.box_now.spans:
        assert -9.0 < low < -8.0 and 8.0 < high < 9.0


def test_a_plot_with_nothing_to_draw_says_so_until_a_slider_gives_it_something(flat):
    flat.add(_plot("SQRT(a) + x", PlotKind.CURVE, "x", "a"))
    flat.add(_plot("b*x", PlotKind.CURVE, "x", "b", "#2"))
    flat.slide("a", 20)
    said = flat.status.text()
    assert said.startswith("#1: no real values")
    flat.slide("b", 70)
    assert flat.status.text() == said
    flat.slide("a", 80)
    assert flat.status.text() == ""


async def fill(window, *texts, session=None):
    """Plot `texts` into a real window through a session that has only that window."""
    registry = PlotSession(FakeBackend(), InlineExecutor())
    window.session.settle = registry.settle
    window.session.extra_sliders = registry.extra_sliders
    registry.windows[window.number] = window
    registry._active = [window.number]
    session = session or Session()
    for text in texts:
        request = await classified(text, session=session)
        registry.add(replace(request, window=window.number))
    return registry


async def test_the_axis_menu_and_variables_editor_in_qt(flat):
    await fill(flat, "a*x + b")
    across = flat.item.getAxis("bottom")
    assert across.labelText == "x ▾"
    assert 'color: #82aaca' in across.labelString()
    assert not flat.item.getAxis("left").label.acceptHoverEvents()
    choices, picked = flat._axis_menu(0)
    assert offered(choices()) == ["Horizontal axis", "*x", "a", "b", "Variables..."]
    assert [one.label for one in choices() if one.separated] == ["x", "Variables..."]
    picked("variables.open")
    dialog = flat._variables_dialog
    assert dialog is not None and not dialog.isHidden()
    assert not dialog.isModal()
    flat.edit_variable_choice("axis", 0, 0, "a")
    assert list(flat.panel.rows) == ["b", "x"]
    flat._show_names(paper=True)
    assert across.labelText == "a"
    assert 'color: #82aaca' not in across.labelString()
    assert not across.label.acceptHoverEvents()
    dialog.close()
    assert flat._variables_dialog is None


async def test_flat_variables_button_is_after_polar_and_opens_the_editor(flat):
    await fill(flat, "a*x")
    assert [button.text() for button in flat.buttons.values()] == [
        "1:1", "polar", "variables...", "clear",
    ]
    open_editor = flat.buttons["variables.open"]
    toolbar = open_editor.parentWidget().layout()
    assert toolbar.indexOf(open_editor) + 2 == toolbar.indexOf(flat.buttons["clear"])
    open_editor.click()
    assert flat._variables_dialog is not None
    flat._variables_dialog.close()


async def test_the_axis_label_keeps_its_menu_with_many_choices(flat):
    await fill(flat, "a*x + b*x^2 + c*x^3")
    assert flat.item.getAxis("bottom").labelText == "x ▾"
    choices, picked = flat._axis_menu(0)
    assert offered(choices()) == ["Horizontal axis", "*x", "a", "b", "c", "Variables..."]
    picked("a")
    assert flat.item.getAxis("bottom").labelText == "a ▾"


@pytest.mark.parametrize("window", [FLAT, SOLID])
async def test_a_long_vector_is_read_no_more_often_than_a_short_one(
    page, monkeypatch, window
):
    readings = []
    reading = plotting.Readings.reading
    monkeypatch.setattr(
        plotting.Readings,
        "reading",
        lambda *given, **named: readings.append(given) or reading(*given, **named),
    )
    counts = []
    for number, length in enumerate((3, 12), 1):
        page.session.open(window)
        members = ", ".join(f"a*x^2 + b*x + {at}" for at in range(length))
        request = await classified(f"[{members}, c]")
        for act in (
            lambda: page.session.add(request),
            lambda: page.session.windows[number].swap_slider("a"),
            lambda: page.session.windows[number].clear(),
        ):
            readings.clear()
            act()
            counts.append(len(readings))
    assert counts[:3] == counts[3:]


async def test_a_swap_keeps_another_curve_traced(flat):
    await fill(flat, "a*x", "SIN(t)")
    flat.trace()
    flat._tracing = flat.plots[1]
    flat.swap_slider("a")
    assert flat._active is flat.plots[1]
    flat.remove(flat.plots[0])
    assert flat._active is flat.plots[0]


async def test_the_names_before_the_box_and_the_parameters_drop_menus(deep):
    await fill(deep, "SIN(m*x)")
    assert [button.text() for button in deep.axis_buttons][:2] == ["X ▾", "Y ▾"]
    assert deep.panel.rows["m"].name.text() == "m :="
    _key(deep, "V")
    assert deep.axis_names[0] == "m"
    assert deep.axis_buttons[0].text() == "X: m ▾"
    await fill(deep, "[a*COS(t), a*SIN(t), t]")
    assert [button.text() for button in deep._parameter_names] == ["a ▾", "t ▾"]


async def test_v_offers_its_choices_below_the_parameter_name(deep, monkeypatch):
    from pyqtgraph.Qt import QtCore, QtWidgets

    await fill(deep, "[a*COS(t), a*SIN(t), t]")
    deep.choose_parameter(deep.plots[0], 0, "")
    shown = []
    monkeypatch.setattr(QtWidgets.QMenu, "popup", lambda menu, at: shown.append(at))
    _key(deep, "V")
    anchor = deep._parameter_names[0]
    assert shown == [anchor.mapToGlobal(QtCore.QPoint(0, anchor.height()))]


# -- the browser's panes --------------------------------------------------------------


@pytest.fixture
def page():
    page, solids, engine = FakePage(), FakeSolids(), FakeEngine()
    backend = WebBackend(page, solids, engine)
    session = PlotSession(backend, WorkerExecutor(engine))
    return types.SimpleNamespace(
        flat=page, solid=solids, engine=engine, session=session, executor=None
    )


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def land(page):
    """Have the page report the request in flight as drawn."""
    page.session.sampler._executor.landed(page.engine.sent[-1][0])
    await settle()


async def test_a_pane_slides_its_plots_one_request_at_a_time(page):
    page.session.add(await classified("a*x + b"))
    pane = page.flat.panes[1]
    assert [(row["name"], row["value"], row["position"]) for row in pane.rows] == [
        ("a", "1", 60),
        ("b", "1", 60),
    ]
    assert pane.lines == ["a := 1, b := 1"]
    await settle()
    await land(page)
    for step in (70, 80, 90):
        pane.say["slid"]("a", step)
    await settle()
    first = page.engine.sent[-1][2]
    assert first.slid and first.model.slider_values == (2.0, 1.0)
    # What was asked for is drawn before the plot is asked for again.
    await land(page)
    assert page.engine.sent[-1][2].model.slider_values == (4.0, 1.0)
    sent = len(page.engine.sent)
    await land(page)
    assert len(page.engine.sent) == sent
    # The request a plot was made from stays behind.
    assert page.engine.sent[-1][2].model.source is None


async def test_a_pane_takes_typed_values_and_parameters(page):
    page.session.open(SOLID)
    page.session.add(await classified("[a*COS(t), a*SIN(t), b*t]"))
    pane = page.solid.panes[1]
    await settle()
    await land(page)
    page.engine.answers.append((2.5,))
    pane.say["slider"]("a", "value", "5/2")
    await settle()
    assert pane.rows[0]["value"] == "2.5"
    # The names of the parameters drop menus of the others, which take their place.
    assert pane.parametric[1] == ("b ▾", "t ▾")
    menu = pane.say["parameter"](0)
    assert [(one["label"], one.get("detail", "")) for one in menu] == [
        ("First parameter", ""), ("b", ""), ("a", "Use a slider for b"),
        ("Draw a curve with a slider for b", ""), ("Variables...", ""),
    ]
    pane.say["parametrize"](0, "a")
    (plot,) = page.session.windows[1].plots
    assert plot.kind is PlotKind.PARAMETRIC_SURFACE
    assert plot.options.variables == ("a", "t")
    assert [row["name"] for row in pane.rows] == ["b"]


async def test_the_axis_menus_of_a_pane_swap_names(page):
    page.session.add(await classified("s = v*t + a*t^2/2"))
    pane = page.flat.panes[1]
    assert (pane.axes, pane.tags) == (("v", "s"), ("v ▾", "s ▾"))
    assert [row["name"] for row in pane.rows] == ["a", "t"]
    menu = pane.say["axis"](0)
    assert [one["label"] for one in menu if one["separated"]] == [
        "v", "a", "Variables...",
    ]
    offering = [(one["label"], one.get("detail")) for one in menu if one["enabled"]]
    assert offering == [
        ("s", "Swap axes"), ("a", "Use a slider for v"),
        ("t", "Use a slider for v"), ("Variables...", None),
    ]
    pane.say["put"](0, "t")
    assert pane.axes == ("t", "s")
    assert [row["name"] for row in pane.rows] == ["a", "v"]
    pane.say["put"](0, "a")
    assert pane.axes == ("a", "s")
    # V goes on from there, through the names that have sliders.
    seen = []
    for _ in range(3):
        pane.say["command"]("slider.swap", None)
        seen.append(pane.axes[0])
    assert sorted(seen) == ["a", "t", "v"]


async def test_pane_variables_editor_and_point_promotion(page):
    session = Session()
    for text in ("a*x + b", "[a, a^2]"):
        page.session.add(await classified(text, session=session))
    pane = page.flat.panes[1]
    window = page.session.windows[1]
    assert pane.tags[0] == "x ▾"
    assert all("swap" not in row for row in pane.rows)
    pane.say["put"](0, "variables.open")
    assert [title for title, _ in pane.editor[0]] == ["Axes", "Sliders", "#2  [a, a^2]"]
    pane.say["variableChoice"]("axis", 0, 0, "b")
    assert pane.tags[0] == "b ▾"
    window.remove(window.plots[0])
    assert pane.add_parameter["opens"]
    choices = pane.say["addParameterChoices"]()
    assert [one["name"] for one in choices if one.get("detail")] == ["a"]
    pane.say["variableChoice"]("add", 0, 0, "a")
    (curve,) = window.plots
    assert curve.kind is PlotKind.PARAMETRIC and curve.parameters == ("a",)


async def test_variables_editor_changes_only_the_chosen_plots_ranges(page):
    session = Session()
    for text in ("[a*COS(t), a*SIN(t)]", "[b*COS(s), b*SIN(s)]"):
        page.session.add(await classified(text, session=session))
    pane = page.flat.panes[1]
    window = page.session.windows[1]
    pane.say["command"]("variables.open", None)
    sections, scope, _ = pane.editor
    assert "share a variable" in scope
    assert [rows[-1]["fields"] for _, rows in sections[2:]] == [
        ("t from", "t to"), ("s from", "s to"),
    ]
    pane.say["variableRanges"](0, ["0", "2*π"])
    first, other = window.plots
    assert first.bounds == (parsed("0"), parsed("2*π")) and other.bounds is None
    pane.say["variableChoice"]("parameter", 1, 0, "b")
    assert [plot.parameters for plot in window.plots] == [("t",), ("b",)]
    pane.say["variablesClosed"]()
    assert not window._variables_open


async def test_parameter_add_and_demote_keeps_the_other_parameter_and_slider(page):
    page.session.open(SOLID)
    page.session.add(await classified("[a*COS(t), a*SIN(t), t]"))
    window = page.session.windows[1]
    (surface,) = window.plots
    window.choose_parameter(surface, surface.parameters.index("a"), "")
    (curve,) = window.plots
    assert curve.parameters == ("t",)
    curve.ranges = ((-2.0, 3.0),)
    window.sliders["a"].typed("high", 9.0)
    window.sliders["a"].typed("value", 8.0)

    assert [(one.label, one.detail) for one in window.add_parameter_choices(curve)] == [
        ("a", "Draw a surface"),
    ]
    window.add_parameter(curve, "a")
    (surface,) = window.plots
    assert surface.kind is PlotKind.PARAMETRIC_SURFACE
    assert set(surface.parameters) == {"a", "t"}
    assert surface.limits[surface.parameters.index("t")] == (-2.0, 3.0)
    assert window.add_parameter_choices(surface) == ()

    window.choose_parameter(surface, surface.parameters.index("a"), "")
    (curve,) = window.plots
    assert curve.kind is PlotKind.SPACE_CURVE and curve.parameters == ("t",)
    assert curve.limits == ((-2.0, 3.0),)
    assert (window.sliders["a"].value, window.sliders["a"].high) == (8.0, 9.0)

    window.add_parameter(curve, "a")
    (surface,) = window.plots
    window.choose_parameter(surface, surface.parameters.index("t"), "")
    (curve,) = window.plots
    assert curve.kind is PlotKind.SPACE_CURVE and curve.parameters == ("a",)
    assert [slider.name for slider in window.sliders] == ["t"]


async def test_add_parameter_names_the_axis_variable_that_gets_a_slider(registry):
    window = await shown(registry, "a*x", "[a, a^2]", kind=FLAT)
    point = window.plots[1]
    (choice,) = window.add_parameter_choices(point)
    assert choice.detail == "Draw a curve and use a slider for x"
    assert window.add_parameter_menu(None)[1].detail == choice.detail
    assert window.variables_sections()[-1][1][-1].choices == (choice,)
    assert window.names_on_axes()[0] == ("x",)
    window.add_parameter(point, choice.name)
    assert window.names_on_axes()[0] == ("a",)
    assert window.plots[1].parameters == ("a",)
    assert [slider.name for slider in window.sliders] == ["x"]


async def test_add_parameter_does_not_replace_a_flat_parameter(page):
    session = Session()
    for text in ("[a*COS(t), a*SIN(t)]", "[a, a^2]"):
        page.session.add(await classified(text, session=session))
    pane = page.flat.panes[1]
    window = page.session.windows[1]
    assert window.plots[0].parameters == ("t",)
    assert pane.say["addParameterChoices"]() == []
    pane.say["command"]("slider.swap", None)
    assert window.plots[0].parameters == ("a",)


async def test_pane_v_offers_replace_or_add_for_a_space_curve(page):
    page.session.open(SOLID)
    page.session.add(await classified("[a*COS(t), a*SIN(t), t]"))
    pane = page.solid.panes[1]
    window = page.session.windows[1]
    (surface,) = window.plots
    pane.say["parametrize"](surface.parameters.index("a"), "")
    (curve,) = window.plots
    assert curve.parameters == ("t",)
    assert pane.add_parameter["opens"]
    assert pane.say["parameter"](0)[0]["label"] == "Parameter"
    assert window.variables_sections()[-1][1][0].label == "Parameter"
    pane.say["command"]("slider.swap", None)
    name, menu = pane.vary_parameter
    assert name == "a"
    assert [one["label"] for one in menu] == ["Replace parameter t", "Add parameter"]
    pane.say["varyParameter"]("a", "t")
    (curve,) = window.plots
    assert curve.kind is PlotKind.SPACE_CURVE and curve.parameters == ("a",)
    pane.say["addParameter"]("t")
    (surface,) = window.plots
    assert surface.kind is PlotKind.PARAMETRIC_SURFACE
    assert pane.add_parameter is None
    pane.say["parametrize"](surface.parameters.index("a"), "")
    (curve,) = window.plots
    assert curve.kind is PlotKind.SPACE_CURVE and curve.parameters == ("t",)


async def test_a_pane_names_the_polar_coordinates_beside_the_button(page):
    page.session.open(FLAT)
    pane = page.flat.panes[1]
    assert pane.polar_names == ()
    pane.say["command"]("view.polar", None)
    page.session.add(await classified("r = a*COS(n*θ)"))
    assert pane.axes == ("", "") and pane.tags == ()
    assert pane.polar_names == ("angle: θ ▾", "distance: r ▾")
    pane.say["put"](0, "n")
    assert pane.polar_names[0] == "angle: n ▾"
    pane.say["command"]("view.polar", None)
    assert pane.polar_names == ()


async def test_a_pane_says_which_variables_got_sliders(page):
    session = Session()
    page.session.open(FLAT)
    page.session.add(await classified("SIN(t)", session=session))
    page.session.add(await classified("SIN(x - t)", session=session))
    pane = page.flat.panes[1]
    assert pane.message == forms.slid(("t",))
    assert [pane.plots[serial]["name"] for serial in pane.order] == [
        "#1  SIN(t)",
        "#2  SIN(x - t)",
    ]
    page.session.open(SOLID)
    page.session.add(await classified("s*t", session=session))
    page.session.add(await classified("x*y*s", session=session))
    solid = page.solid.panes[2]
    assert solid.message == solid.note == forms.slid(("s",))


async def test_a_plot_read_again_in_a_pane_keeps_its_place(page):
    session = Session()
    for text in ("a*x", "x^2"):
        page.session.add(await classified(text, session=session))
    pane = page.flat.panes[1]
    pane.say["command"]("slider.swap", None)
    assert [pane.plots[serial]["name"] for serial in pane.order] == [
        "#1  a*x",
        "#2  x^2",
    ]


async def test_a_slide_in_a_3d_pane_keeps_its_box(page):
    page.session.open(SOLID)
    page.session.add(await classified("a*x*y"))
    solid, pane = page.session.windows[1], page.solid.panes[1]
    await settle()
    box = [-5.0, 5.0, -5.0, 5.0, -25.0, 25.0]
    pane.say["stood"](1, [-25.0, 25.0, -25.0, 25.0], box)
    await land(page)
    pane.say["slid"]("a", 80)
    await settle()
    request = page.engine.sent[-1][2]
    assert request.box == ((-5, 5), (-5, 5), (-25, 25))
    pane.say["stood"](1, [-75.0, 75.0, -75.0, 75.0], box)
    assert solid.zrange == (-25, 25)
    # View all is there to be pressed, though nothing was typed.
    assert pane.enabled["view.all"] is True
    pane.say["command"]("view.all", None)
    assert solid.zrange == (-75, 75)


def test_the_worker_binds_a_cached_closure_to_each_request():
    post = []
    table = sampler.methods(post.append)

    def request(value, **keywords):
        model = Plot(
            worksheet=1,
            label="#1",
            text="a*x",
            kind=PlotKind.CURVE,
            node=parsed("a*x"),
            context=Context(),
            options=plots.Options(variables=("x",), sliders=("a",)),
            slider_values=(value,),
        )
        return dict(pane=1, plot=1, generation=1, model=model, **keywords)

    view = dict(xrange=(-5.0, 5.0), yrange=(-5.0, 5.0), size=(400.0, 400.0))
    for value in (2.0, 3.0):
        answer = table[asking.SAMPLE](asking.Sample(**request(value, **view), slid=True))
        assert np.allclose(answer["ys"], value * answer["xs"])
        told = table[asking.TRACE](asking.Trace(**request(value, at=2.0)))
        assert told["y"] == 2 * value
    # A slide sends no outline ahead of the curve.
    assert post == []
