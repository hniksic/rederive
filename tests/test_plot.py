"""Plotting: classification, evaluation, and the plot host.

Classification is pure. The interesting cases are ambiguous shapes, such as a 2-vector
that is a point, a parametric pair or a pair of surfaces depending on how many variables
it holds.

The evaluator tests cover the classic plotter bugs: a stroke bridging a pole, the
negative half of a square root drawn as zero, a spike between two samples.

The host is exercised over a real pipe with Qt running offscreen. It is skipped where Qt
is unavailable, and every wait has a deadline so a hang can't stall the suite.

The plot session tests (window placement, the active window, preferences, refusals) run
against a backend that draws nothing, and surface geometry is tested on arrays alone,
which also shows that the backend seam is real.
"""

import asyncio
import dataclasses
import re
import threading
import time
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from dfwsheet import Sheet, rtf
from fakeplot import FakeBackend, InlineExecutor, offered, ticked
from screen import band, content, highlighted, message, prompt

from rederive.engine.context import Context
from rederive.model import plotting
from rederive.model.demonstration import Pick
from rederive.model.expr import Kind
from rederive.model.plotting import Unplottable, classify
from rederive.model.session import Note, Session
from rederive.plot import actions, controls, evaluate, resample, view
from rederive.plot import protocol as plots
from rederive.plot.model import TURN_SPELLED, Plot, Surface, ends, entered
from rederive.plot.protocol import PlotKind
from rederive.plot.proxy import PlotError
from rederive.syntax import ParseState, parse_expression, write_expression

#: Canvas size for tests that don't care. The sampler needs one because its tolerance is
#: in pixels.
CANVAS = (800.0, 600.0)

#: The default framing, used by most tests.
VIEW = (-5.0, 5.0)


def parsed(text):
    return parse_expression(text, ParseState()).node


def closure(text, variables=("x",)):
    return evaluate.closure(parsed(text), Context(), variables)


def sampled(text, xrange=VIEW, yrange=VIEW, size=CANVAS):
    return evaluate.sample_adaptive(closure(text), xrange, yrange, size)


# -- classification -----------------------------------------------------------


def kind_of(text, variables=()):
    """Classify `text`, given the variables the engine would find in it, as it is
    read where no window is open."""
    return classify(parsed(text), variables, text).chosen


@pytest.mark.parametrize(
    ("text", "variables", "kind"),
    [
        ("SIN(x)", ("x",), PlotKind.CURVE),
        ("3", (), PlotKind.CURVE),
        ("x*y", ("x", "y"), PlotKind.SURFACE),
        ("z = x^2 + y^2", ("x", "y", "z"), PlotKind.SURFACE),
        ("x^2 + y^2 = 4", ("x", "y"), PlotKind.IMPLICIT),
        ("y = SIN(x)", ("x", "y"), PlotKind.CURVE),
        ("x = SIN(y)", ("x", "y"), PlotKind.IMPLICIT),
        ("x < 3", ("x",), PlotKind.REGION),
        ("x^2 + y^2 <= 4", ("x", "y"), PlotKind.REGION),
        ("x > 0 AND y > 0", ("x", "y"), PlotKind.REGION),
        ("NOT (x < 3)", ("x",), PlotKind.REGION),
        ("[1, 2]", (), PlotKind.DATA),
        ("[[1, 2], [3, 4], [5, 6]]", (), PlotKind.DATA),
        ("[SIN(t), COS(t)]", ("t",), PlotKind.PARAMETRIC),
        ("[x + y, x - y]", ("x", "y"), PlotKind.SURFACES),
        ("[x, x^2, x^3]", ("x",), PlotKind.SPACE_CURVE),
        ("[1, 2, 3]", (), PlotKind.FAMILY),
        ("[x*y, x + y, x - y]", ("x", "y"), PlotKind.PARAMETRIC_SURFACE),
        ("[x, x^2, x^3, x^4]", ("x",), PlotKind.FAMILY),
        ("[y = x, y = x^2, y = x^3]", ("x", "y"), PlotKind.FAMILY),
        ("[z = x*y, z = x + y, z = x - y]", ("x", "y", "z"), PlotKind.SURFACES),
        ("[2, s, t]", ("s", "t"), PlotKind.PARAMETRIC_SURFACE),
        ("[s, t, s^2 - t^2]", ("s", "t"), PlotKind.PARAMETRIC_SURFACE),
        ("[2*COS(s), 2*SIN(s), s/2]", ("s",), PlotKind.SPACE_CURVE),
        ("x^2 + y^2 + z^2 = 25", ("x", "y", "z"), PlotKind.IMPLICIT_SURFACE),
    ],
)
def test_the_classification_table_reads_the_shape_off_the_tree(text, variables, kind):
    assert kind_of(text, variables).kind is kind


def test_an_equation_solved_for_a_lone_variable_names_the_vertical_axis():
    plotted = kind_of("z = x^2 + y^2", ("x", "y", "z"))
    assert plotted.kind is PlotKind.SURFACE
    assert plotted.vertical == "z"
    assert plotted.variables == ("x", "y")


def test_a_surface_solved_for_its_vertical_axis_is_its_other_side():
    # The surface is the height `100/(x^2 + y^2 + 9)`, not the truth value of the
    # equation, which is a flat sheet.
    plotted = kind_of("z = 100/(x^2 + y^2 + 9)", ("x", "y", "z"))
    height = evaluate.closure(plotted.node, Context(), plotted.variables)
    assert float(height(np.array([0.0]), np.array([0.0]))[0]) == pytest.approx(100 / 9)


@pytest.mark.parametrize(
    ("text", "variables"),
    [
        ("z = y + 1", ("y", "z")),
        ("z = x^2", ("x", "z")),
        ("x^2 = z", ("x", "z")),
        ("z = 5", ("z",)),
        ("5 = z", ("z",)),
    ],
)
def test_z_solved_in_x_or_y_alone_is_a_surface_over_both(text, variables):
    # The names decide: `z = y + 1` is a plane, and `z = 5` a level one.
    plotted = kind_of(text, variables)
    assert (plotted.kind, plotted.variables, plotted.vertical) == (
        PlotKind.SURFACE,
        ("x", "y"),
        "z",
    )


def test_a_surface_solved_in_one_floor_variable_is_constant_along_the_other():
    plotted = kind_of("z = y + 1", ("y", "z"))
    height = evaluate.closure(plotted.node, Context(), plotted.variables)
    xs, ys = np.meshgrid([-2.0, 0.0, 3.0], [-1.0, 4.0])
    assert np.array_equal(height(xs, ys), ys + 1)


@pytest.mark.parametrize(
    ("text", "variables", "kind"),
    [
        ("w = v + 1", ("v", "w"), PlotKind.CURVE),
        ("y = z + 1", ("y", "z"), PlotKind.CURVE),
        ("x = z^2", ("x", "z"), PlotKind.IMPLICIT),
        ("z = t^2", ("t", "z"), PlotKind.CURVE),
    ],
)
def test_other_equations_in_two_variables_stay_in_the_plane(text, variables, kind):
    assert kind_of(text, variables).kind is kind


@pytest.mark.parametrize(
    ("text", "variables", "assigned", "axis"),
    [
        ("z = 3*y", ("y", "z"), "x", 0),
        ("z = x + 1", ("x", "z"), "y", 1),
        ("z = 5", ("z",), "x", 0),
    ],
)
def test_z_solved_is_constant_along_an_axis_whose_name_has_a_value(
    text, variables, assigned, axis
):
    # With `x := 3`, `z = x*y` is the plane `z = 3*y`, along an axis that x, a number,
    # doesn't name.
    plotted = classify(
        parsed(text), variables, text, None, lambda name: name == assigned
    ).chosen
    assert plotted.kind is PlotKind.SURFACE
    assert plotted.variables[axis] not in (*variables, assigned)


@pytest.mark.parametrize(
    ("text", "variables"),
    [
        ("[z = x^2, x = 1]", ("x", "z")),
        ("[z = y + 1, y = 2]", ("y", "z")),
        ("[z = x^2, x^2 + z^2 = 4]", ("x", "z")),
        ("[z = x^2, z < x]", ("x", "z")),
    ],
)
def test_a_vector_whose_members_cannot_all_be_surfaces_is_read_in_the_plane(
    text, variables
):
    plotted = kind_of(text, variables)
    assert plotted.kind is PlotKind.FAMILY
    assert plotted.members[0].kind is PlotKind.CURVE


def test_a_vector_of_z_solved_in_one_floor_variable_is_surfaces_over_both():
    plotted = kind_of("[z = y + 1, z = y^2]", ("y", "z"))
    assert (plotted.kind, plotted.variables, plotted.vertical) == (
        PlotKind.SURFACES,
        ("x", "y"),
        "z",
    )
    assert [member.kind for member in plotted.members] == [PlotKind.SURFACE] * 2


def test_a_curve_solved_for_its_vertical_axis_gaps_its_pole_like_the_function():
    # `y = 1/x` is the curve `1/x`, so it breaks at the pole where the zero contour of
    # `y - 1/x` would draw a vertical line.
    plotted = kind_of("y = 1/x", ("x", "y"))
    assert (plotted.kind, plotted.variables) == (PlotKind.CURVE, ("x",))
    f = evaluate.closure(plotted.node, Context(), plotted.variables)
    xs, ys = evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    assert _spans(xs, ys, 0.0) == []


def test_each_member_of_a_vector_is_plotted_as_what_it_is():
    from rederive.plot.session import curves

    text = "[x = 4, x - 6, x^2]"
    plotted = kind_of(text, ("x",))
    request = plots.Add(
        worksheet=0,
        node=parsed(text),
        context=Context(),
        kind=plotted.kind,
        label="#1",
        options=plotted.options,
    )
    assert [plot.kind for plot in curves(request)] == [
        PlotKind.IMPLICIT,
        PlotKind.CURVE,
        PlotKind.CURVE,
    ]


def test_a_variable_on_both_sides_is_not_solved_for_anything():
    # No reading of `z = x + y + z` names an axis, so it is not the surface over x and
    # y, but the equation in three variables, drawn where its sides are equal.
    plotted = kind_of("z = x + y + z", ("x", "y", "z"))
    assert (plotted.kind, plotted.variables) == (
        PlotKind.IMPLICIT_SURFACE,
        ("x", "y", "z"),
    )


def test_an_equation_in_three_variables_is_an_implicit_surface_and_nothing_else_is():
    plotted = kind_of("x*y*z = 1", ("x", "y", "z"))
    assert (plotted.kind, plotted.variables, plotted.node) == (
        PlotKind.IMPLICIT_SURFACE,
        ("x", "y", "z"),
        None,
    )
    # An expression or an inequality in three variables is drawn over two of them, and
    # an equation in four over three.
    for text, kind in (
        ("x*y*z", PlotKind.SURFACE),
        ("x^2 + y^2 + z^2 < 25", PlotKind.REGION),
    ):
        plotted = kind_of(text, ("x", "y", "z"))
        assert (plotted.kind, plotted.variables, plotted.sliders) == (
            kind,
            ("x", "y"),
            ("z",),
        )
    plotted = kind_of("w*x*y*z = 1", ("x", "y", "z", "w"))
    assert (plotted.kind, plotted.sliders) == (PlotKind.IMPLICIT_SURFACE, ("w",))
    # In space, a vector is read member by member: a sphere and a saddle.
    plotted = kind_of("[x^2 + y^2 + z^2 = 25, z = x*y]", ("x", "y", "z"))
    assert plotted.kind is PlotKind.SURFACES
    assert [member.kind for member in plotted.members] == [
        PlotKind.IMPLICIT_SURFACE,
        PlotKind.SURFACE,
    ]


def test_the_abscissa_of_a_curve_is_the_variable_it_holds():
    assert kind_of("SIN(t)", ("t",)).variables == ("t",)


def test_a_constant_two_vector_is_one_point_and_a_variable_one_is_a_path():
    assert kind_of("[1, 2]", ()).kind is PlotKind.DATA
    assert kind_of("[t, t^2]", ("t",)).kind is PlotKind.PARAMETRIC
    assert kind_of("[t, t^2]", ("t",)).variables == ("t",)


def test_a_shape_that_is_not_a_plot_says_so_without_naming_variables():
    with pytest.raises(Unplottable) as refusal:
        kind_of("[[1, 2, 3, 4], [5, 6, 7, 8]]", ())
    assert "not an expression this can plot" in str(refusal.value)


async def test_a_function_applied_to_an_equation_is_plotted_as_the_equation():
    # `IM(u = v)` is a call that evaluates to an equation, and the equation is drawn as
    # an implicit curve, not as a surface of the equality's truth value.
    session = Session()
    session.author("IM(2^(x + #i*y) = (x + #i*y)^6)")
    target = session.target("#1")
    assert await session.relation("#1") == "="
    plotted = classify(target, await session.variables("#1"), "#1", "=").chosen
    assert plotted.kind is PlotKind.IMPLICIT
    assert plotted.variables == ("x", "y")


async def test_an_expression_that_evaluates_to_no_relation_reports_none():
    session = Session()
    session.author("SIN(x)")
    assert await session.relation("#1") is None


def test_a_tree_written_as_a_relation_keeps_its_own_operator():
    assert kind_of("x < 3", ("x",)).kind is PlotKind.REGION
    plotted = classify(parsed("x = 1"), ("x",), "x = 1", None).chosen
    assert plotted.kind is PlotKind.IMPLICIT


def read_polar(text, variables=()):
    """The plots `text` makes in a 2D window, read in polar coordinates."""
    from rederive.plot.session import curves

    readings = classify(parsed(text), variables, text)
    plotted = readings.reading(plots.WindowKind.TWO_D, polar=True)
    request = plots.Add(
        worksheet=0,
        node=parsed(text) if plotted.node is None else plotted.node,
        context=Context(),
        kind=plotted.kind,
        label="#1",
        options=plotted.options,
    )
    drawn = curves(request)
    for plot in drawn:
        plot.reread(True)
    return drawn


def _curve_of(text, variables):
    """The polar curve `text` is alone: its expression as written, its variables and
    whether it gives the angle."""
    (plot,) = read_polar(text, variables)
    assert plot.kind is PlotKind.POLAR
    curve = plot.curve
    return write_expression(curve.expression), curve.variables, curve.angle


@pytest.mark.parametrize(
    ("text", "variables", "curve"),
    [
        # An expression is r as a function of its variable, the angle, and so is the
        # other side of an equation solved for one variable, whichever it is.
        ("SIN(x)", ("x",), ("SIN(x)", ("x",), False)),
        ("y = SIN(x)", ("x", "y"), ("SIN(x)", ("x",), False)),
        ("SIN(x) = y", ("x", "y"), ("SIN(x)", ("x",), False)),
        ("x = SIN(y)", ("x", "y"), ("SIN(y)", ("y",), False)),
        ("r = SIN(t)", ("r", "t"), ("SIN(t)", ("t",), False)),
        ("r = SIN(θ)", ("r", "θ"), ("SIN(theta)", ("θ",), False)),
        ("1", (), ("1", (), False)),
        ("x = 1", ("x",), ("1", (), False)),
        ("y = 1", ("y",), ("1", (), False)),
        # r is the radius and a Greek letter the angle wherever they stand.
        ("SIN(r)", ("r",), ("SIN(r)", ("r",), True)),
        ("t = SIN(r)", ("r", "t"), ("SIN(r)", ("r",), True)),
        ("θ = SIN(r)", ("r", "θ"), ("SIN(r)", ("r",), True)),
        ("θ = SIN(x)", ("x", "θ"), ("SIN(x)", ("x",), True)),
    ],
)
def test_every_spelling_of_a_function_is_a_curve_in_polar_coordinates(
    text, variables, curve
):
    assert _curve_of(text, variables) == curve


@pytest.mark.parametrize(
    ("text", "variables", "kind", "axes"),
    [
        # The alphabetically first variable is the angle, so these are `r = SIN(θ)`
        # and `r = SIN(2θ)/2`, as `y = SIN(x)` and `y = SIN(2x)/2` are.
        ("y - SIN(x) = 0", ("x", "y"), PlotKind.IMPLICIT, ("y", "x")),
        ("2*y = SIN(2*x)", ("x", "y"), PlotKind.IMPLICIT, ("y", "x")),
        ("y > SIN(x)", ("x", "y"), PlotKind.REGION, ("y", "x")),
        # r and a Greek letter are what they always are.
        ("r*x = 1", ("r", "x"), PlotKind.IMPLICIT, ("r", "x")),
        # Other names get sliders beside them.
        ("t*θ = 1", ("t", "θ"), PlotKind.IMPLICIT, ("r", "θ")),
        ("r < 1", ("r",), PlotKind.REGION, ("r", "θ")),
        ("θ < 1", ("θ",), PlotKind.REGION, ("r", "θ")),
        # A lone variable is the radius, so this is the circle `x = 2` is.
        ("x^2 = 4", ("x",), PlotKind.IMPLICIT, ("x", "θ")),
    ],
)
def test_other_relations_in_polar_coordinates_have_a_radius_and_an_angle(
    text, variables, kind, axes
):
    (plot,) = read_polar(text, variables)
    assert (plot.kind, plot.axes) == (kind, axes)


def test_a_member_of_a_vector_is_read_in_polar_coordinates_as_it_is_alone():
    # `y = 1` is the unit circle alone and in a vector, and so is `x = 1`.
    for text in ("[y = SIN(x), y = 1]", "[x = 1, y = 1]"):
        drawn = read_polar(text, ("x", "y"))
        assert [plot.kind for plot in drawn] == [PlotKind.POLAR] * 2
        assert write_expression(drawn[1].curve.expression) == "1"
        assert not drawn[1].curve.angle


def test_a_plot_read_in_polar_coordinates_is_read_back_as_it_was():
    for text, variables in (
        ("SIN(x)", ("x",)),
        ("x = SIN(y)", ("x", "y")),
        ("x^2 + y^2 < 4", ("x", "y")),
        ("[t, t]", ("t",)),
        ("[[1, 2], [3, 4]]", ()),
    ):
        (plot,) = read_polar(text, variables)
        assert plot.polar
        plot.reread(False)
        assert not plot.polar
        assert plot.kind is kind_of(text, variables).kind


async def test_classification_reads_what_a_label_means_and_not_what_it_says():
    # The command resolves `#1` before classifying, so the expression is classified,
    # not the label.
    session = Session()
    session.author("SIN(x)")
    target = session.target("#1")
    plotted = classify(target, await session.variables("#1"), "#1").chosen
    assert plotted.kind is PlotKind.CURVE


# -- evaluation ---------------------------------------------------------------


def test_a_closure_masks_the_complex_half_of_a_square_root():
    values = closure("SQRT(x)")(np.array([-4.0, -1.0, 0.0, 1.0, 4.0]))
    assert np.isnan(values[0]) and np.isnan(values[1])
    assert list(values[2:]) == [0.0, 1.0, 2.0]


def test_a_closure_evaluates_a_function_that_has_only_a_real_reading():
    # `arctan2` refuses complex dtypes, which would make every point of `ATAN(-y, x)`
    # NaN.
    values = closure("ATAN(-y, x + 1/10)", ("x", "y"))(
        np.array([1.0, -1.0]), np.array([1.0, 1.0])
    )
    assert np.allclose(values, [np.arctan2(-1.0, 1.1), np.arctan2(-1.0, -0.9)])


def test_a_closure_evaluates_the_other_functions_of_the_reals_alone():
    # The same complex-dtype refusal, elsewhere in numpy.
    for text, answers in [
        ("FLOOR(x)", [-2.0, 1.0]),
        ("MOD(x, 2)", [0.5, 1.5]),
    ]:
        assert list(closure(text)(np.array([-1.5, 1.5]))) == answers


@pytest.mark.parametrize(
    ("text", "answers"),
    [
        ("5*MOD(x, 2)", [2.5, 2.5, 2.5, 8.5]),
        ("MOD(x, 2)^2", [0.25, 0.25, 0.25, 2.89]),
        ("-MOD(x, 2)", [-0.5, -0.5, -0.5, -1.7]),
        ("MOD(x, 2)/2", [0.25, 0.25, 0.25, 0.85]),
        ("2^MOD(x, 2)", [2**0.5, 2**0.5, 2**0.5, 2**1.7]),
        ("5*MODS(x, 2)", [2.5, 2.5, 2.5, -1.5]),
        ("MODS(x, 2)^2", [0.25, 0.25, 0.25, 0.09]),
        ("-MODS(x, 2)", [-0.5, -0.5, -0.5, 0.3]),
        ("MODS(x, 2)/2", [0.25, 0.25, 0.25, -0.15]),
    ],
)
def test_a_closure_evaluates_a_residue_inside_an_operation(text, answers):
    # The residue's code is its definition, a sum, so it must keep to itself under a
    # product, power or minus. Both the vectorized code and the mpmath code each point
    # falls back to are printed from it.
    places = [-1.5, 0.5, 2.5, 3.7]
    f = closure(text)
    assert np.allclose(f(np.array(places)), answers)
    exact = evaluate._exact(f._expression, f._symbols)
    assert np.allclose([complex(exact[0](place)) for place in places], answers)


def test_a_closure_answers_nan_where_the_value_is_not_finite():
    values = closure("1/x")(np.array([-1.0, 0.0, 1.0]))
    assert list(values[[0, 2]]) == [-1.0, 1.0]
    assert np.isnan(values[1])


def test_a_closure_evaluates_special_functions_over_the_whole_array():
    # Numpy has no special functions; scipy's are ufuncs, so these never go point by
    # point.
    for text, place, expected in [
        ("x!", 2.5, 3.32335097),
        ("GAMMA(x)", -0.5, -3.54490770),
        ("ZETA(x)", 0.5, -1.46035450),
        ("SI(x)", 2.0, 1.60541298),
        ("EI(x)", 1.0, 1.89511782),
        ("ERF(x)", 0.5, 0.52049988),
    ]:
        f = closure(text)
        value = f(np.array([place]))[0]
        assert abs(value - expected) < 1e-6, f"{text} at {place} is {value}"
        assert f._candidates is None, f"{text} went point by point"


def test_special_functions_stay_vectorized_on_real_grids(monkeypatch):
    import mpmath as mp

    def slow(*args):
        pytest.fail("supported grid evaluated point by point")

    monkeypatch.setattr(evaluate._Numeric, "_pointwise", slow)
    xs = np.array([[-1.0], [-1e-20], [0.0], [1e-20], [0.01], [1.0]])
    ys = np.array([0.25, 1.0])
    for text, reference in [
        ("POLYLOG(2, x*y)", lambda x, y: mp.polylog(2, x * y)),
        ("SINH_INT(x*y)", lambda x, y: mp.shi(x * y)),
        ("ZETA(3+x, y)", lambda x, y: mp.zeta(3 + x, y)),
    ]:
        actual = closure(text, ("x", "y"))(xs, ys)
        expected = [[float(reference(x, y)) for y in ys] for x in xs[:, 0]]
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)


def test_dilogarithm_keeps_the_branch_cut_and_other_orders_fall_back():
    points = np.array([0.5, 1.0, 2.0])
    values = closure("POLYLOG(2, x)")(points)
    assert values[:2] == pytest.approx([0.5822405265, np.pi**2 / 6])
    assert np.isnan(values[2])
    assert closure("IM(POLYLOG(2, x))")(points)[2] == pytest.approx(-np.pi * np.log(2))
    assert closure("POLYLOG(3, x)")(points)[0] == pytest.approx(0.5372131936)


def test_hyperbolic_sine_integral_keeps_complex_and_large_arguments():
    # shichi overflows before the result does.
    assert closure("SINH_INT(x)")(np.array([711.0]))[0] == pytest.approx(4.27650666e305)
    values = closure("SINH_INT(#i*x)")(np.array([0.0, 1.0]))
    assert values[0] == 0 and np.isnan(values[1])


def test_a_factorial_of_a_negative_fraction_is_a_gamma_value():
    # Sympy translates `factorial` to `scipy.special.factorial`, which is 0 for every
    # negative number and refuses fractions.
    values = closure("x!")(np.array([-0.5, -1.5, -2.0]))
    assert abs(values[0] - 1.77245385) < 1e-6
    assert abs(values[1] + 3.54490770) < 1e-6
    assert np.isnan(values[2])


def test_a_log_gamma_is_not_real_where_the_gamma_function_is_negative():
    # Sympy translates `loggamma` to `scipy.special.gammaln`, which is LN(ABS(GAMMA(x))),
    # real everywhere. No syntax makes sympy's `loggamma`, but a result can contain it.
    import sympy as sp

    f = evaluate._lambdified(sp.loggamma(sp.Symbol("x", real=True)), ["x"])
    values = f(np.array([-2.5, 0.5]))
    assert np.isnan(values[0])
    assert abs(values[1] - 0.57236494) < 1e-6


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10^25*x*LN(1 + 10^(-25))", 3.0),
        ("10^25*LN(1 + x*10^(-25))", 3.0),
        ("10^13*x*ACOSH(1 + 10^(-25))", 3 * 4.472135955),
        ("IF(LN(1 + 10^(-25)) > 0, x, -x)", 3.0),
    ],
)
def test_a_logarithm_no_double_tells_from_zero_plots(text, expected):
    assert abs(closure(text)(np.array([3.0]))[0] - expected) < 1e-8


def test_a_fresnel_integral_is_right_at_four():
    # Scipy's complex Fresnel integrals are wrong at modulus 4, and plotted variables
    # are complex.
    assert abs(closure("FRESNEL_SIN(x)")(np.array([4.0]))[0] - 0.42051575) < 1e-6
    assert abs(closure("FRESNEL_COS(x)")(np.array([4.0]))[0] - 0.49842603) < 1e-6


def test_bessel_and_hypergeometric_functions_plot():
    for text, places, expected in [
        ("BESSEL_J(0, x)", [-1, 0, 1], [0.76519769, 1, 0.76519769]),
        ("BESSEL_Y(0, x)", [1, 2], [0.08825696, 0.51037567]),
        ("KUMMER(1/3, 3/2, x)", [-30, 1], [0.30685549, 1.29753278]),
        ("GAUSS(1/3, 3/2, 11/5, x)", [-30, 1/2], [0.37905003, 1.15852636]),
        # Next to 0, where a closed form with a power of `x` below the line cancels.
        ("KUMMER(1, 3, x)", [1e-4], [1.00003333]),
        ("KUMMER(1, 6, x)", [1e-4], [1.00001667]),
        ("GAUSS(2, 3, 6, x)", [1e-4], [1.00010001]),
    ]:
        values = closure(text)(np.array(places, dtype=float))
        assert values == pytest.approx(expected, abs=1e-7), text


def test_a_hypergeometric_function_is_below_its_branch_cut_in_a_plot():
    # Scipy takes the value from above the cut, with the other sign.
    values = closure("IM(GAUSS(1/3, 1/2, 3/2, x))")(np.array([0.5, 2.0]))
    assert values == pytest.approx([0, -0.39479502], abs=1e-7)
    assert np.isnan(closure("GAUSS(1/3, 1/2, 3/2, x)")(np.array([2.0]))[0])


def test_a_hurwitz_zeta_below_order_one_plots():
    # `scipy.special.zeta(s, a)` is NaN below order 1 rather than refusing.
    values = closure("ZETA(x, 2)")(np.array([-1.5, 1.0, 2.0]))
    assert values[0] == pytest.approx(-1.02548520)
    assert np.isnan(values[1])
    assert values[2] == pytest.approx(np.pi**2 / 6 - 1)


def test_a_difference_from_one_keeps_its_digits_near_zero():
    # Each would lose most of its digits to subtracting 1, or all of them.
    for text, place, expected in [
        ("#e^x - 1", 1e-10, 1.00000000005e-10),
        ("LN(1 + x)", 1e-10, 9.9999999995e-11),
        ("COS(x) - 1", 1e-10, -5e-21),
        ("x^2 - 1", 1 + 2**-40, 2**-39 + 2**-80),
    ]:
        value = closure(text)(np.array([place]))[0]
        assert value == pytest.approx(expected, rel=1e-12), f"{text} at {place}"


def test_a_difference_from_one_is_not_real_where_its_function_is_not():
    values = closure("LN(1 + x)")(np.array([-2.0, -0.5]))
    assert np.isnan(values[0]) and values[1] == pytest.approx(np.log(0.5))
    assert np.isnan(closure("SQRT(x) - 1")(np.array([-1.0]))[0])
    assert closure("x^3 - 1")(np.array([-2.0]))[0] == -9.0


def test_a_closure_integrates_numerically_what_numpy_cannot():
    value = closure("INT(SIN(t)/t, t, 0, x)")(np.array([2.0]))[0]
    assert abs(value - 1.60541298) < 1e-6


def test_a_non_real_integral_is_not_drawn_as_its_real_part():
    # At x = 2 the integrand is imaginary. Sympy translates an integral to scipy's
    # `quad`, which would drop the imaginary part and answer 0.
    values = closure("INT(SQRT(t - x)*COS(COS(t)), t, 0, 1)")(np.array([2.0, -1.0]))
    assert np.isnan(values[0])
    assert abs(values[1] - 0.81573189) < 1e-6


def test_a_closure_over_a_slow_head_still_gaps_its_poles():
    # The probe must tell an evaluator that can't answer from one that answers "no
    # value here", which look alike at a single point. The first samples of the
    # Hurwitz zeta function are its poles at negative integers, so probing only the
    # first sample would give up on the curve beyond them.
    values = closure("ZETA(2, x)")(np.array([-3.0, -2.0, -1.0, 0.5, 2.5]))
    assert np.isnan(values[:3]).all()
    assert abs(values[3] - 4.93480220) < 1e-6
    assert abs(values[4] - 0.49035776) < 1e-6


def test_a_surface_over_a_slow_head_probes_beyond_its_first_row():
    # Evenly spaced flat indices of a 64 by 64 grid all have y at its lower bound, a
    # pole here, so probing them would leave the whole surface blank.
    xs, ys, values = evaluate.grid_eval(
        closure("ZETA(2, y) + x", ("x", "y")), (-5.0, 5.0), (-5.0, 5.0), 64, 64
    )
    assert np.isnan(values[:, 0]).all()
    assert np.isfinite(values[:, 1:]).all()


def test_a_surface_of_factorials_has_values_beside_its_poles():
    xs, ys, values = evaluate.grid_eval(
        closure("x!/y!", ("x", "y")), (-5.0, 5.0), (-5.0, 5.0), 64, 64
    )
    assert np.isfinite(values).sum() == 63 * 63
    assert abs(values[63, 63] - 1.0) < 1e-9


def test_a_closure_numpy_can_evaluate_never_builds_the_slow_rung():
    # The slow fallback must cost nothing for expressions numpy handles, so ordinary
    # curves stay fast to zoom.
    f = closure("SIN(x)")
    evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    assert f._candidates is None


def test_a_constant_closure_answers_one_value_per_point():
    values = closure("3")(np.linspace(-1.0, 1.0, 7))
    assert list(values) == [3.0] * 7


def test_a_closure_over_two_variables_takes_a_grid():
    xs, ys, values = evaluate.grid_eval(
        closure("x + y", ("x", "y")), (0.0, 1.0), (0.0, 1.0), 3, 5
    )
    assert values.shape == (3, 5)
    assert values[0][0] == 0.0
    assert values[2][4] == 2.0


def test_the_sampler_leaves_a_gap_at_a_pole_instead_of_a_stroke():
    # No drawn segment may cross the pole, so there must be a NaN between the samples
    # on either side.
    xs, ys = sampled("TAN(x)")
    assert np.isnan(ys).any()
    crossing = _spans(xs, ys, np.pi / 2)
    assert crossing == [], f"TAN(x) bridges its pole: {crossing}"


def test_the_sampler_leaves_a_gap_at_a_step():
    xs, ys = sampled("SIGN(x)")
    assert _spans(xs, ys, 0.0) == []


def test_the_sampler_gaps_the_pole_of_a_reciprocal():
    xs, ys = sampled("1/x")
    assert _spans(xs, ys, 0.0) == []


def test_the_sampler_draws_only_the_real_half_of_a_square_root():
    xs, ys = sampled("SQRT(x)")
    assert not np.isfinite(ys[xs < -0.01]).any()
    assert np.isfinite(ys[xs > 0.01]).all()


def test_the_sampler_says_nothing_is_real_where_nothing_is():
    xs, ys = sampled("SQRT(-1 - x^2)")
    assert evaluate.finite_fraction(ys) == 0.0


def test_a_spike_narrower_than_a_pixel_resolves_when_it_is_zoomed_to():
    # This is why we re-sample on every view change: at the default framing the spike
    # falls between two samples, and zooming in reveals it.
    text = "1/(1 + 10000*(x - 1)^2)"
    _, wide = sampled(text)
    _, close = sampled(text, xrange=(0.99, 1.01), yrange=(-0.1, 1.1))
    assert np.nanmax(wide) < 0.5
    assert np.nanmax(close) > 0.99


def test_a_curve_with_a_pole_in_it_still_terminates():
    # A pole at the range midpoint makes naive bisection recurse forever.
    xs, ys = sampled("1/x", xrange=(-1.0, 1.0))
    assert len(xs) < evaluate.MAX_POINTS
    assert np.isfinite(ys).any()


def test_the_uniform_pass_is_reported_before_the_refinement():
    seen = []
    evaluate.sample_adaptive(
        closure("SIN(x)"), VIEW, VIEW, CANVAS, report=lambda xs, ys: seen.append(xs)
    )
    assert len(seen) == 1
    assert len(seen[0]) == evaluate.INITIAL_POINTS


def test_a_tree_that_will_not_lambdify_is_refused_in_words():
    # Classification refuses an assignment long before this; what's tested here is
    # that the failure is a message, not a traceback.
    with pytest.raises(evaluate.Unplottable):
        evaluate.closure(parsed("x := 3"), Context(), ("x",))


def test_a_function_with_no_numeric_reading_is_all_gaps_rather_than_a_crash():
    # `FOO` is undefined, so every point is unevaluable: a curve with no real values.
    values = closure("FOO(x)")(np.array([1.0, 2.0]))
    assert evaluate.finite_fraction(values) == 0.0


def test_a_parametric_pair_through_a_pole_terminates_with_a_gap():
    # The two branches never come close on screen however finely t is cut, so
    # refinement must stop at the depth cap rather than chase the pole forever. The
    # pole is at 1, not 0, so it falls between uniform samples and must be found
    # rather than handed over as the NaN of `1/0`.
    fx, fy = evaluate.pair(parsed("[t, 1/(t - 1)]"), Context(), ("t",))
    drawn = evaluate.sample_curve(fx, fy, VIEW, VIEW, VIEW, CANVAS)
    assert len(drawn.ts) < evaluate.MAX_POINTS
    assert drawn.gave_up is not None and abs(drawn.gave_up - 1.0) < 0.01
    # The gap is at the pole, not along the branches.
    gapped = drawn.ts[np.isnan(drawn.xs)]
    assert gapped.size and np.abs(gapped - 1.0).max() < 0.05


def test_a_curve_faster_than_the_pixels_is_drawn_rather_than_gapped():
    # Zoomed out, the flanks of `x·SIN(x)` are steeper than the screen and refinement
    # bottoms out on them. Treating that as a jump would cut the curve into a comb. A
    # slope halves its height with each bisection, which distinguishes it from a
    # discontinuity.
    for span in (400.0, 2000.0):
        view = (-span / 2, span / 2)
        xs, ys = sampled("x*SIN(x)", xrange=view, yrange=view, size=(900.0, 600.0))
        assert not np.isnan(ys).any(), f"x·SIN(x) over {view} is cut into pieces"
    # The same curve as a parametric pair, which uses the other sampler.
    fx, fy = evaluate.pair(parsed("[t, t*SIN(t)]"), Context(), ("t",))
    wide = (-1000.0, 1000.0)
    drawn = evaluate.sample_curve(fx, fy, wide, wide, wide, (900.0, 600.0))
    assert not np.isnan(drawn.xs).any()
    assert drawn.gave_up is None


def test_a_jump_is_still_a_jump_where_the_curve_around_it_is_steep():
    # A pole keeps its full height in whichever half it lands in, however deep the
    # bisection, so `TAN(x)` is gapped at every pole even though its steep branches
    # are drawn.
    xs, ys = sampled("TAN(x)")
    for pole in (-3 * np.pi / 2, -np.pi / 2, np.pi / 2, 3 * np.pi / 2):
        assert _spans(xs, ys, pole) == [], f"TAN(x) bridges the pole at {pole}"


def test_a_polar_curve_turns_its_angle_in_the_unit_it_was_written_in():
    # `r = 1` at 90 is the top of the unit circle in degrees but not in radians, so the
    # angle unit must be a parameter.
    one = closure("1")
    for degrees, expected in ((True, 90.0), (False, np.pi / 2)):
        pair = evaluate.polar_curve(one)
        horizontal, vertical = evaluate.placed(pair, True, degrees)
        assert abs(float(horizontal(np.array([expected]))[0])) < 1e-9
        assert abs(float(vertical(np.array([expected]))[0]) - 1.0) < 1e-9


def test_a_polar_curve_gives_the_angle_or_the_radius():
    # `θ = f(r)` runs over r, so at r = 2 the point of `θ = π/2` is 2 up; `r = f(θ)`
    # at θ = π/2 is the same point.
    t = np.array([2.0])
    for f, angle in ((closure("π/2"), True), (closure("2"), False)):
        if not angle:
            t = np.array([np.pi / 2])
        horizontal, vertical = evaluate.placed(evaluate.polar_curve(f, angle), True)
        assert float(horizontal(t)[0]) == pytest.approx(0.0, abs=1e-9)
        assert float(vertical(t)[0]) == pytest.approx(2.0)


def test_a_negative_radius_lies_opposite_its_angle():
    pair = (closure("-1", ("t",)), closure("t", ("t",)))
    horizontal, vertical = evaluate.placed(pair, True)
    assert float(horizontal(np.array([0.0]))[0]) == pytest.approx(-1.0)
    assert float(vertical(np.array([0.0]))[0]) == pytest.approx(0.0, abs=1e-9)
    # A pair is placed as it is in Cartesian coordinates.
    assert evaluate.placed(pair, False) is pair


def test_data_points_in_polar_coordinates_are_a_radius_and_an_angle():
    xs, ys = evaluate.polar_points(np.array([2.0, 1.0]), np.array([90.0, 180.0]), True)
    assert xs == pytest.approx([0.0, -1.0], abs=1e-9)
    assert ys == pytest.approx([2.0, 0.0], abs=1e-9)


def _polar_contour(text, names, view=(-2.0, 2.0), n=201, degrees=False):
    """The zero contour of an equation over a view in polar coordinates, as points."""
    f = evaluate.difference(parsed(text), Context(), names)
    xs, ys = evaluate.implicit(f, view, view, n, n, polar=True, degrees=degrees)
    real = np.isfinite(xs) & np.isfinite(ys)
    return xs[real], ys[real]


def _off_curve(xs, ys, radius):
    """How far the farthest of the points is from the curve `r = radius(θ)` over one
    turn of θ."""
    angles = np.linspace(-np.pi, np.pi, 20001)
    curve = radius(angles) * np.array([np.cos(angles), np.sin(angles)])
    apart = np.hypot(xs[:, None] - curve[0], ys[:, None] - curve[1])
    return float(apart.min(axis=1).max())


def test_a_polar_contour_finds_the_petals_at_negative_radius_too():
    # `r = SIN(2θ)` is four petals, one in each quadrant; those in the second and
    # fourth quadrants have r < 0 over one turn of θ.
    xs, ys = _polar_contour("r = SIN(2θ)", ("r", "θ"))
    assert _off_curve(xs, ys, lambda angle: np.sin(2 * angle)) < 0.03
    away = np.hypot(xs, ys) > 0.5
    quadrants = {
        (bool(x > 0), bool(y > 0)) for x, y in zip(xs[away], ys[away], strict=True)
    }
    assert len(quadrants) == 4


def test_a_polar_contour_draws_nothing_where_the_angle_turns_over():
    # `r = θ` over one turn is a spiral above the x axis, from (π, 0) at θ = -π to
    # (-π, 0) at θ = π. Where the angle jumps from π to -π on the negative x axis,
    # `r - θ` changes sign without being zero, which a contour must not take for a
    # crossing; nor where the opposite angle jumps, on the positive one.
    xs, ys = _polar_contour("r - θ = 0", ("r", "θ"), view=(-4.0, 4.0))
    assert _off_curve(xs, ys, lambda angle: angle) < 0.05
    assert float(ys.min()) > -0.05


def test_a_polar_region_holds_only_where_the_radius_is_not_negative():
    # `r > -1` holds everywhere at r >= 0, and `r < 1` is the unit disk rather than the
    # whole plane, which every point would be at some negative r.
    for text, inside in (("r < 1", lambda r: r < 1), ("r > -1", lambda r: r >= 0)):
        f = evaluate.mask(parsed(text), Context(), ("r", "θ"))
        xs, ys, values = evaluate.grid_eval(
            evaluate.polar_field(f), (-2.0, 2.0), (-2.0, 2.0), 41, 41
        )
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        assert np.array_equal(values, inside(np.hypot(grid_x, grid_y)))


def test_a_polar_field_takes_its_angle_in_the_worksheets_unit():
    # `θ = 90` is the vertical line through the origin in degrees.
    xs, ys = _polar_contour("θ = 90", ("r", "θ"), degrees=True)
    assert xs.size and np.allclose(xs, 0.0, atol=0.03)


def test_an_implicit_curve_distinguishes_a_steep_zero_from_a_pole():
    # Both sign changes lie between grid columns. The transition at the zero is
    # narrow enough to look like a step for the first few bisections.
    def field(x, y):
        return np.tanh(1000 * (x - 0.123)) / (x + 0.125)

    xs, ys = evaluate.implicit(field, (-1.0, 1.0), (-1.0, 1.0), 10, 10)
    assert np.allclose(xs[np.isfinite(xs)], 0.123, atol=0.001)
    assert (np.nanmin(ys), np.nanmax(ys)) == (-1.0, 1.0)


def test_a_contour_is_joined_into_as_few_paths_as_it_has_pieces():
    from rederive.plot.contour import contour, crossed

    xs, ys = np.linspace(-3.0, 3.0, 40), np.linspace(-2.0, 2.0, 30)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    # A circle is one closed path, with the gap that keeps it from the next piece.
    drawn_x, drawn_y = contour(xs, ys, np.hypot(grid_x, grid_y) - 1.5)
    assert np.flatnonzero(np.isnan(drawn_x)).tolist() == [drawn_x.size - 1]
    assert (drawn_x[0], drawn_y[0]) == (drawn_x[-2], drawn_y[-2])
    # A curve that leaves the grid is an open one, from edge to edge.
    drawn_x, drawn_y = contour(xs, ys, grid_y - grid_x / 2)
    assert np.isnan(drawn_x).sum() == 1
    assert sorted((drawn_x[0], drawn_x[-2])) == pytest.approx([-3.0, 3.0])
    # Noise has every pattern of signs, both saddles too, and holes; each segment is
    # drawn once, across the one cell it was found in.
    random = np.random.default_rng(1)
    noise = random.normal(size=(40, 30))
    noise[random.random(noise.shape) < 0.05] = np.nan
    drawn_x, drawn_y = contour(xs, ys, noise)
    middle_x = (drawn_x[:-1] + drawn_x[1:]) / 2
    middle_y = (drawn_y[:-1] + drawn_y[1:]) / 2
    real = np.isfinite(middle_x)
    cells = zip(
        np.floor((middle_x[real] - xs[0]) / (xs[1] - xs[0])).astype(int).tolist(),
        np.floor((middle_y[real] - ys[0]) / (ys[1] - ys[0])).astype(int).tolist(),
        strict=True,
    )
    i, j, _first, _second = crossed(noise)
    assert sorted(cells) == sorted(zip(i.tolist(), j.tolist(), strict=True))


def test_a_vector_of_matrices_is_a_line_per_matrix():
    # `ISOMETRICS` and direction fields give lines of points nested three deep; each
    # innermost matrix is drawn as its own line, with a gap before the next.
    text = "[[[0, 0], [1, 1]], [[2, 0], [3, 1], [4, 0]]]"
    assert kind_of(text).kind is PlotKind.DATA
    xs, ys = evaluate.points(parsed(text), Context())
    assert list(xs[:2]) == [0.0, 1.0] and list(xs[3:]) == [2.0, 3.0, 4.0]
    assert np.isnan(xs[2]) and np.isnan(ys[2])


def test_a_constant_matrix_becomes_the_two_columns_of_a_data_plot():
    xs, ys = evaluate.points(parsed("[[1, 2], [3, 4], [5, 6]]"), Context())
    assert list(xs) == [1.0, 3.0, 5.0]
    assert list(ys) == [2.0, 4.0, 6.0]
    # A single point reads the same way, as a one-row matrix.
    xs, ys = evaluate.points(parsed("[1, 2]"), Context())
    assert (list(xs), list(ys)) == ([1.0], [2.0])


def test_an_equation_is_evaluated_as_the_difference_of_its_sides():
    # An implicit curve is the zero contour of `u - v`, so the equation must become a
    # single expression before marching squares sees it.
    g = evaluate.difference(parsed("x^2 + y^2 = 4"), Context(), ("x", "y"))
    assert float(g(np.array([2.0]), np.array([0.0]))[0]) == 0.0
    assert float(g(np.array([0.0]), np.array([0.0]))[0]) == -4.0


def test_an_inequality_is_a_truth_value_at_every_point():
    inside = evaluate.mask(parsed("x^2 + y^2 <= 4"), Context(), ("x", "y"))
    answer = inside(np.array([0.0, 3.0]), np.array([0.0, 0.0]))
    assert answer.dtype == bool
    assert list(answer) == [True, False]


def test_a_bound_written_as_an_expression_is_worth_a_number():
    # Toolbar fields accept expressions like `-π`, evaluated by the engine.
    assert evaluate.number(parsed("-π"), Context(), 0.0) == pytest.approx(-np.pi)
    assert evaluate.number(None, Context(), 1.5) == 1.5
    # A non-numeric answer falls back to the default rather than being refused.
    assert evaluate.number(parsed("1/0"), Context(), 2.5) == 2.5


@pytest.mark.parametrize(
    ("typed", "shown"),
    [
        ("2π", "2π"),
        ("π + π", "2π"),
        ("4π/2", "2π"),
        ("-π/2", "-π/2"),
        ("0.5π", "π/2"),
        ("1/3", "1/3"),
        ("2#e", "2ê"),
        ("SQRT(8)", "2√2"),
        # A decimal that is the exact value is shown as it is.
        ("0.3", "0.3"),
        ("3/10", "0.3"),
        ("0.1 + 0.2", "0.3"),
        ("0.3 - 0.3", "0"),
        ("7", "7"),
        # An exact value too long for a field shows as a decimal, and so does one that
        # isn't worked out, which the bound's value is not simplified for.
        ("π/7 + 1/3", "0.782132"),
        ("1/1234567", "8.10001*10^-7"),
        ("INT(1/(1 + x^2), x, 0, inf)", "1.5708"),
    ],
)
def test_a_bound_shows_its_exact_value_where_that_is_short(typed, shown):
    value, exact = evaluate.bound(parsed(typed), Context(), (0.0, ""))
    assert entered(value, 10.0, exact) == shown
    # What is shown reads back as the value it shows.
    if shown == exact:
        assert evaluate.bound(parsed(shown), Context(), (0.0, "")) == (value, exact)


def test_a_bound_that_is_no_number_has_no_exact_value():
    assert evaluate.bound(parsed("1/0"), Context(), (2.5, "5/2")) == (2.5, "5/2")
    assert evaluate.bound(parsed("x"), Context(), (1.0, "")) == (1.0, "")
    assert evaluate.bound(None, Context(), (1.0, "1")) == (1.0, "1")


def test_an_end_shows_its_exact_value_only_while_it_holds_its_number():
    exact = ((0.0, "0"), (2 * np.pi, "2π"))
    assert ends(0.0, 2 * np.pi, exact) == ("0", "2π")
    assert ends(0.0, 6.0, exact) == ("0", "6")
    assert ends(-np.pi, np.pi) == ("-3.14159", "3.14159")
    assert ends(-np.pi, np.pi, TURN_SPELLED) == ("-π", "π")


def test_features_finds_the_roots_and_extrema_of_a_sine():
    f = closure("SIN(x)")
    xs, ys = evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    found = evaluate.features(xs, ys, f)
    roots = [item.x for item in found if item.kind == evaluate.ROOT]
    assert roots == pytest.approx([-np.pi, 0.0, np.pi], abs=1e-9)
    peaks = [item.x for item in found if item.kind == evaluate.MAXIMUM]
    dips = [item.x for item in found if item.kind == evaluate.MINIMUM]
    assert peaks == pytest.approx([-3 * np.pi / 2, np.pi / 2], abs=1e-6)
    assert dips == pytest.approx([-np.pi / 2, 3 * np.pi / 2], abs=1e-6)


def test_features_finds_where_two_curves_cross():
    f, g = closure("SIN(x)"), closure("COS(x)")
    xs, ys = evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    crossings = [
        item
        for item in evaluate.features(xs, ys, f, [g])
        if item.kind == evaluate.CROSSING
    ]
    assert [item.x for item in crossings] == pytest.approx(
        [-3 * np.pi / 4, np.pi / 4, 5 * np.pi / 4], abs=1e-9
    )
    # A crossing carries its height and the index of the other curve.
    assert [item.other for item in crossings] == [0, 0, 0]
    assert crossings[1].y == pytest.approx(np.sqrt(0.5))


def test_the_pole_of_a_tangent_is_not_called_a_root():
    # `TAN(x)` changes sign across every pole, so a sign-only scan would report four
    # false roots. The NaN the sampler puts at each pole keeps them out.
    f = closure("TAN(x)")
    xs, ys = evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    found = evaluate.features(xs, ys, f)
    roots = [item.x for item in found if item.kind == evaluate.ROOT]
    assert roots == pytest.approx([-np.pi, 0.0, np.pi], abs=1e-9)
    assert not any(abs(abs(root) - np.pi / 2) < 0.1 for root in roots)


def test_a_feature_scan_over_nothing_finds_nothing():
    assert evaluate.features(np.empty(0), np.empty(0), closure("SIN(x)")) == ()


def _spans(xs, ys, place):
    """Return the drawn segments crossing `place`, i.e. strokes bridging a discontinuity.

    A segment is drawn between adjacent samples when both are finite.
    """
    left, right = xs[:-1], xs[1:]
    straddles = (left < place) & (right > place)
    finite = np.isfinite(ys[:-1]) & np.isfinite(ys[1:])
    return [
        (float(left[index]), float(right[index]))
        for index in np.nonzero(straddles & finite)[0]
    ]


# -- plotting what needs the evaluator -----------------------------------------
#
# A plot starts from the expression simplified, as in Derive; an answer that is no
# closed form is evaluated point by point, programs running. Each case is checked
# against what Simplify gives at the point under Approximate precision.

#: Functions defined by programs, as worksheets define them.
PROGRAMS = [
    "f1(x) := PROG(y_ := x^2, y_ + 1)",
    "f2(x) := IF(x < 0, PROG(a_ := -x, a_), x^2)",
    "fact(n) := IF(n <= 1, 1, n*fact(n - 1))",
    "escape(x) := ITERATE(IF(ABS(t) > 2, t, t^2 + x), t, 0, 10)",
    "fib(n, a_, b_, k_, t_) := PROG(a_ := 0, b_ := 1, k_ := 0, LOOP(IF(k_ >= n, "
    "RETURN a_), t_ := a_ + b_, a_ := b_, b_ := t_, k_ :+ 1))",
    "stp(x) := PROG(IF(x < 0, RETURN 0), IF(x < 1, RETURN x), 1)",
    "ring(x, y) := PROG(IF(x^2 + y^2 < 1, RETURN 1), x*y)",
]

#: Points sampled where every case has a value, and that are exact binary fractions,
#: so a point is the same number to the sampler and to Simplify.
POINTS = [-1.5, 0.25, 2.5, 4.0, 6.0, 7.0, 10.5]


def session_parsed(session, text):
    return parse_expression(text, session.state).node


def programmed_session(*lines):
    session = Session()
    for line in (*PROGRAMS, *lines):
        session.author(line)
    return session


async def at_points(session, text, points=POINTS):
    """`text` as Simplify gives it under Approximate at each point, as floats (NaN
    where it is no number). The number is written in place of `x`, since substituting
    into the simplified expression is not what is plotted."""
    found = []
    for point in points:
        entry = await session.approx(re.sub(r"\bx\b", f"({point})", text))
        try:
            found.append(float(entry.text.replace("*10^", "e")))
        except ValueError:
            found.append(float("nan"))
    return found


async def plotted_values(session, text, variables=("x",), points=POINTS):
    """The values the plot of `text` draws at `points`, through the form the Plot
    command finds and the closure the host builds from it."""
    entry = session.author(text)
    form = await session.plot_form(f"#{entry.number}")
    f = evaluate.closure(form.exact, session.context, variables, form.pointwise)
    return form, list(f(np.array(points)))


@pytest.mark.parametrize(
    "text",
    [
        "f1(x)",
        "f2(x)",
        "stp(x)",
        "fact(FLOOR(x))",
        "escape(x)",
        "fib(FLOOR(x))",
        "PRIMEPI(x)",
        "EULER_PHI(FLOOR(x))",
        "IF(PRIME?(FLOOR(x)), 1, 0)",
    ],
)
async def test_a_plot_draws_at_each_point_what_simplify_gives_there(text):
    session = programmed_session()
    _, values = await plotted_values(session, text)
    expected = await at_points(session, text)
    assert np.allclose(values, expected, equal_nan=True), (values, expected)


async def test_a_program_that_closes_over_its_variable_plots_its_answer():
    # Derive simplifies before it plots, with the program's assignments made: the
    # answer `x^2 + 1` is drawn like any closed form, and `y_` is assigned.
    session = programmed_session()
    form, values = await plotted_values(session, "f1(x)", points=[3.0])
    assert not form.pointwise
    assert form.text == "x^2 + 1"
    assert values == [10.0]
    assert "y_" in session.assignments


async def test_what_no_simplification_closes_is_evaluated_at_each_point():
    session = programmed_session()
    for text in [
        "f2(x)",
        "stp(x)",
        "fact(FLOOR(x))",
        "escape(x)",
        "PRIMEPI(x)",
        "EULER_PHI(FLOOR(x))",
        "x + RANDOM(1)",
    ]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert form.pointwise, text
        # It is drawn as written, not as a simplification that answers wrongly:
        # `stp(x)` with `x` unknown would run past both tests and answer 1.
        assert form.exact == entry.node, text
        assert form.variables == ("x",), text


async def test_a_function_with_early_returns_plots_each_of_its_pieces():
    session = programmed_session()
    _, values = await plotted_values(session, "stp(x)", points=[-2.0, 0.5, 3.0])
    assert values == [0.0, 0.5, 1.0]


async def test_the_locals_of_a_program_are_not_variables_of_its_plot():
    # `a_` is assigned by the program standing in the conditional, not plotted over:
    # this is a curve, not a surface.
    session = programmed_session()
    entry = session.author("f2(x)")
    assert await session.variables(f"#{entry.number}") == ("x",)
    form = await session.plot_form(f"#{entry.number}")
    assert classify(form.exact, form.variables, "f2(x)").chosen.kind is PlotKind.CURVE


async def test_a_program_that_clears_a_global_plots_over_its_argument():
    # The clearing `x :=` stands in the program unrun, and neither its operator nor the
    # global it clears is a variable of the plot; the `x` the call is written with is.
    session = programmed_session(
        "h(u) := PROG([x :=], IF(u > 0, 1, 2))",
        "k(t) := PROG(x :=, IF(t < 0, RETURN 1), 2)",
    )
    for text, variables, values in [
        ("h(x)", ("x",), [2.0, 1.0]),
        ("k(t)", ("t",), [1.0, 2.0]),
    ]:
        form, found = await plotted_values(session, text, variables, [-1.0, 2.0])
        assert form.pointwise, text
        assert form.variables == variables, text
        plotted = classify(form.exact, form.variables, text).chosen
        assert plotted.kind is PlotKind.CURVE, text
        assert found == values, text


async def test_a_binding_function_of_one_argument_binds_nothing():
    # `SUM(v)` adds the elements of `v`; the `VECTOR` inside it binds `k`.
    session = Session()
    entry = session.author("SUM(VECTOR(x^k, k, 1, n))")
    assert await session.variables(f"#{entry.number}") == ("x", "n")
    form = await session.plot_form(f"#{entry.number}")
    assert form.pointwise
    assert form.variables == ("x", "n")


async def test_an_iteration_over_a_conditional_is_listed_and_plotted_at_once():
    # Written out, the conditional of each pass nests the last one's, doubling with
    # every pass; listing the variables and finding the plot's form take no time.
    session = programmed_session()
    entry = session.author("escape(x)")
    started = time.monotonic()
    assert await session.variables(f"#{entry.number}") == ("x",)
    assert (await session.plot_form(f"#{entry.number}")).pointwise
    assert time.monotonic() - started < 2.0


async def test_a_random_draw_is_drawn_anew_at_every_point():
    session = programmed_session()
    form, values = await plotted_values(session, "x + RANDOM(1)", points=[0.0] * 6)
    assert form.pointwise
    assert all(0.0 <= value < 1.0 for value in values)
    assert len(set(values)) > 1


async def test_random_points_are_drawn_once_as_the_matrix_they_make():
    # A vector of numbers is a whole, not something to evaluate at each point: the
    # shape is the one the simplification drew, whatever call it is written as.
    session = Session()
    text = "VECTOR([[RANDOM(9), RANDOM(9), k]], k, 1, 5)"
    entry = session.author(text)
    form = await session.plot_form(f"#{entry.number}")
    assert not form.pointwise and form.variables == ()
    assert classify(form.exact, form.variables, text).chosen.kind is PlotKind.POINTS
    drawn = evaluate.figure(form.exact, session.context)
    assert drawn.points[:, 2].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    # The next plot draws others.
    again = await session.plot_form(f"#{entry.number}")
    assert again.exact != form.exact


async def test_a_flat_vector_of_random_numbers_draws_each_curve_at_every_point():
    # As `RANDOM(9)` alone does: three numbers are three curves, not a shape.
    session = Session()
    text = "[RANDOM(9), RANDOM(9), RANDOM(9)]"
    entry = session.author(text)
    form = await session.plot_form(f"#{entry.number}")
    assert form.pointwise and form.exact == entry.node
    assert classify(form.exact, form.variables, text).chosen.kind is PlotKind.FAMILY


async def test_the_globals_a_plotted_program_assigns_stay_assigned():
    # Worksheets rely on Derive making a plotted program's assignments, once, as
    # Simplify makes them; the points evaluated for the picture assign nothing.
    session = programmed_session(
        "count := 0",
        "tick(x) := PROG(count := count + 1, x^2)",
        "tock(x) := PROG(count := count + 10, IF(x < 0, RETURN 0), x)",
    )
    form, _ = await plotted_values(session, "tick(x)")
    assert not form.pointwise
    assert (await session.simplify("count")).text == "1"
    # A program that the simplification can't settle is given up whole, so it
    # assigns nothing; nor does any point.
    form, values = await plotted_values(session, "tock(x)", points=[-1.0, 2.0])
    assert form.pointwise
    assert values == [0.0, 2.0]
    assert (await session.simplify("count")).text == "1"


async def test_a_data_plot_of_program_calls_is_a_matrix_of_numbers():
    session = programmed_session()
    for text, rows in [
        ("VECTOR([k, fib(k)], k, 0, 10)", 11),
        ("TABLE(fib(x), x, 0, 5, 1)", 6),
    ]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert not form.pointwise
        plotted = classify(form.exact, form.variables, text, form.relation).chosen
        assert plotted.kind is PlotKind.DATA, text
        xs, ys = evaluate.points(form.exact, session.context)
        assert list(xs) == list(range(rows))
        assert list(ys[:7]) == [0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 8.0][:rows]


async def test_data_is_approximated_before_it_is_drawn():
    # With no variable to sample over, what is drawn is numbers, which approximating
    # gives at once where a solid of points could take minutes to simplify exactly. The
    # variables of `VECTOR` and the other binding calls are bound, and a function or a
    # name with a value is worked out.
    session = programmed_session(
        "third(u) := u/3",
        "rows(n) := VECTOR([k, k/3], k, 1, n)",
        "a := 1/3",
    )
    for text, drawn in [
        ("[1/3, 2/3]", "[0.3333333333, 0.6666666666]"),
        ("VECTOR([k, third(k)], k, 1, 2)", "[[1, 0.3333333333], [2, 0.6666666666]]"),
        ("rows(2)", "[[1, 0.3333333333], [2, 0.6666666666]]"),
        ("[[a, 1], [2, 3]]", "[[0.3333333333, 1], [2, 3]]"),
        ("SQRT(2)", "1.414213562"),
    ]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert form.text == drawn, text
        assert form.variables == () and not form.pointwise, text


async def test_a_formula_with_variables_is_simplified_exactly():
    # Only data is approximated, so that no plot of a formula changes: one with a
    # variable is drawn from its exact answer, whether the variable is written, the
    # value of a name, a global in a function's body, or the bound of a sum.
    session = programmed_session("b := x/3", "g(u) := u/3 + y")
    for text, drawn, variables in [
        ("x/3 + 1/3", "x/3 + 1/3", ("x",)),
        ("b", "x/3", ("x",)),
        ("g(1)", "y + 1/3", ("y",)),
        ("SUM(k/3, k, 1, n)", "n*(n + 1)/6", ("n",)),
        ("[SQRT(2)*t, t/3]", "[SQRT(2)*t, t/3]", ("t",)),
    ]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert (form.text, form.variables) == (drawn, variables), text


async def test_data_made_by_a_program_assigning_names_is_simplified_exactly():
    # What a plotted program assigns is done for the session, as by Simplify, so its
    # approximation is not drawn: the names would hold decimals.
    session = programmed_session("h(u) := PROG(k_ := u/3, [[k_, 1], [2, 3]])")
    entry = session.author("h(1)")
    form = await session.plot_form(f"#{entry.number}")
    assert form.text == "[[1/3, 1], [2, 3]]"
    assert (await session.simplify("k_")).text == "1/3"


async def test_an_approximation_that_has_a_variable_is_dropped():
    # Every expression is approximated first, and an approximation that holds a variable
    # is dropped with everything its programs did: the plot is made from the exact
    # answer.
    session = programmed_session("p(u) := PROG(c_ := u/3, [c_, x])")
    for text, drawn in [("x/3", "x/3"), ("p(1)", "[1/3, x]")]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert (form.text, form.variables) == (drawn, ("x",)), text
    assert (await session.simplify("c_")).text == "1/3"


async def test_under_approximate_precision_every_plot_is_approximated():
    session = programmed_session("Precision := Approximate")
    for text, drawn in [
        ("x/3", "0.3333333333*x"),
        ("[1/3, 2/3]", "[0.3333333333, 0.6666666666]"),
    ]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert form.text == drawn, text


async def test_an_ordinary_expression_never_builds_a_point_evaluator():
    session = programmed_session()
    for text in ["SIN(x)", "x^3 - 2*x + 1", "IF(x < 0, -x, x^2)", "MOD(x, 3)", "x!"]:
        entry = session.author(text)
        form = await session.plot_form(f"#{entry.number}")
        assert not form.pointwise, text
        f = evaluate.closure(form.exact, session.context, ("x",), form.pointwise)
        assert not isinstance(f, evaluate._Pointwise), text


async def test_every_kind_of_plot_can_be_evaluated_point_by_point():
    session = programmed_session()
    context = session.context
    # An implicit curve: the sides of the equation, each evaluated at the point.
    difference = evaluate.difference(
        session_parsed(session, "ring(x, y) = 1"), context, ("x", "y"), pointwise=True
    )
    assert list(difference(np.array([0.0, 2.0]), np.array([0.0, 3.0]))) == [0.0, 5.0]
    # A region: the truth of the inequality at the point.
    node = session_parsed(session, "ring(x, y) > 2")
    mask = evaluate.mask(node, context, ("x", "y"), pointwise=True)
    assert list(mask(np.array([0.0, 2.0]), np.array([0.0, 3.0]))) == [False, True]
    # A parametric pair: both coordinates from one evaluation per point.
    node = session_parsed(session, "[stp(t), t]")
    fx, fy = evaluate.pair(node, context, ("t",), pointwise=True)
    ts = np.array([-1.0, 0.5, 2.0])
    assert (list(fx(ts)), list(fy(ts))) == ([0.0, 0.5, 1.0], [-1.0, 0.5, 2.0])
    # A surface over a grid.
    xs, ys, values = evaluate.grid_eval(
        evaluate.closure(
            session_parsed(session, "ring(x, y)"), context, ("x", "y"), True
        ),
        (0.0, 2.0),
        (0.0, 2.0),
        3,
        3,
    )
    assert values.tolist() == [[1.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 4.0]]


def test_a_surface_evaluated_point_by_point_is_sampled_on_a_coarser_grid():
    session = programmed_session()
    surface = Surface(
        worksheet=1,
        label="#1",
        text="ring(x, y)",
        kind=PlotKind.SURFACE,
        node=session_parsed(session, "ring(x, y)"),
        context=session.context,
        options=plots.Options(variables=("x", "y")),
        pointwise=True,
    )
    surface.closure = None
    _, xs, ys, values, *_ = resample.grid_job(surface, VIEW, VIEW, (64, 64))(None)
    assert values.shape == (32, 32)
    assert np.isfinite(values).all()


def test_a_point_past_its_step_limit_is_left_out_rather_than_waited_for(monkeypatch):
    from rederive.engine import plot_form

    monkeypatch.setattr(plot_form, "POINT_STEPS", 500)
    session = programmed_session("spin(x, k_) := PROG(k_ := 0, LOOP(k_ :+ 1))")
    node = session_parsed(session, "spin(x)")
    f = evaluate.closure(node, session.context, ("x",), pointwise=True)
    started = time.monotonic()
    assert np.isnan(f(np.array([1.0, 2.0, 3.0]))).all()
    # A program that ends at no point is said to, after a few points.
    with pytest.raises(evaluate.Unplottable, match="past 500 steps at every point"):
        evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    assert time.monotonic() - started < 5.0


async def test_a_simplification_past_the_step_limit_is_given_up_for_the_points():
    # A loop that ends, but after more steps than the session allows a command. With no
    # limit, as where the user can abort, it runs to its end and the answer is drawn.
    session = programmed_session(
        "slow(x, k_) := PROG(k_ := 0, LOOP(IF(k_ > 5000, RETURN x^2), k_ :+ 1))"
    )
    entry = session.author("slow(x)")
    session.step_limit = 1000
    form = await session.plot_form(f"#{entry.number}")
    assert (form.text, form.variables, form.pointwise) == ("slow(x)", ("x",), True)
    session.step_limit = None
    form = await session.plot_form(f"#{entry.number}")
    assert (form.text, form.variables, form.pointwise) == ("x^2", ("x",), False)


def test_a_sampling_that_takes_too_long_says_so(monkeypatch):
    monkeypatch.setattr(evaluate, "POINTWISE_SECONDS", 0.0)
    session = programmed_session()
    node = session_parsed(session, "stp(x)")
    f = evaluate.closure(node, session.context, ("x",), pointwise=True)
    with pytest.raises(evaluate.Unplottable, match="point by point"):
        evaluate.sample_adaptive(f, VIEW, VIEW, CANVAS)
    # One point, as a trace reads, is never stopped.
    assert list(f(np.array([0.5]))) == [0.5]


@pytest.mark.parametrize("close", [False, True])
def test_a_scalar_fallback_stops_only_the_obsolete_sampling(close):
    from rederive.plot.session import Sampler

    class Queued(InlineExecutor):
        def wake(self):
            pass

    executor = Queued()
    sampler = Sampler(executor)
    seen, answers = [], []
    points = np.arange(6.0)

    def scalar(x):
        if isinstance(x, np.ndarray):
            raise TypeError
        seen.append(x)
        if len(seen) == 1:
            if close:
                sampler.drop(lambda key: key == "old")
            else:
                sampler.submit("old", lambda _: f(points + 10), answers.append)
        return x * x

    f = evaluate._Numeric(scalar, None, (), real=True)
    sampler.submit("old", lambda _: f(points), answers.append)
    sampler.submit("other", lambda _: f(points + 20), answers.append)
    InlineExecutor.wake(executor)
    assert isinstance(answers[0], evaluate.Cancelled)
    assert [x for x in seen if x < 10] == [0]
    np.testing.assert_array_equal(answers[1], f(points + 20))
    if not close:
        np.testing.assert_array_equal(answers[2], f(points + 10))


def test_a_sampling_no_longer_wanted_stops_between_points():
    # A newer sampling of the same plot, as a zoom sends, ends the one running: it
    # stops at its next point rather than finishing a curve nobody will see.
    from rederive.plot.session import Sampler

    class Threaded:
        def serving(self, sampler):
            self.sampler = sampler

        def wake(self):
            job = self.sampler.take()
            if job is not None:
                work, done = job
                threading.Thread(target=lambda: done(work()), daemon=True).start()

        def deliver(self, done, answer):
            done(answer)

    session = programmed_session(
        "slow(x, k_) := PROG(k_ := 0, LOOP(IF(k_ > 400, RETURN x), k_ :+ 1))"
    )
    node = session_parsed(session, "slow(x)")
    f = evaluate.closure(node, session.context, ("x",), pointwise=True)
    started = threading.Event()
    answers = []

    def work(_report):
        started.set()
        return f(np.linspace(0.0, 1.0, 2000))

    sampler = Sampler(Threaded())
    sampler.submit("curve", work, answers.append)
    assert started.wait(10.0)
    sampler.submit("curve", lambda _report: "newer", answers.append)
    deadline = time.monotonic() + 10.0
    while len(answers) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "newer" in answers
    assert any(isinstance(answer, evaluate.Cancelled) for answer in answers)


# -- the solid: the mesh, the box, the ticks -----------------------------------
#
# Pure functions, so the 3D window's logic is tested without a graphics card: which faces
# survive a hole in the domain, where the box stands, and its tick labels. GL rendering
# itself is exercised only by the offscreen host below.


@pytest.fixture(scope="module")
def solid():
    """The surface geometry module, which needs no toolkit."""
    from rederive.plot import surface

    return surface


@pytest.fixture(scope="module")
def space(qt):
    """The 3D window module, skipping if OpenGL is unavailable."""
    try:
        from rederive.plot.qt import window3d
    except ImportError as missing:  # no PyOpenGL, or no libGL to load it with
        pytest.skip(f"pyqtgraph.opengl will not import: {missing}")
    return window3d


def _grid(f, span=(-2.0, 2.0), n=33):
    """Evaluate `f` on a grid over a square domain, as the window does."""
    xs = np.linspace(span[0], span[1], n)
    ys = np.linspace(span[0], span[1], n)
    across, along = np.meshgrid(xs, ys, indexing="ij")
    with np.errstate(all="ignore"):
        values = f(across, along)
    return xs, ys, np.where(np.isfinite(values), values, np.nan)


def test_a_whole_grid_becomes_two_triangles_a_cell(solid):
    xs, ys, values = _grid(lambda x, y: x + y, n=8)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-4.0, 4.0))
    vertexes, faces, shading = solid.mesh(xs, ys, values, box)
    assert vertexes.shape == (64, 3)
    assert faces.shape == (2 * 7 * 7, 3)
    assert shading.shape == (64,)


def test_the_axis_rays_start_at_zero_or_at_the_wall_nearest_it(solid):
    # Zero inside the x and y ranges puts the rays there; z's range is all positive,
    # so they start on the floor. Each runs along its axis to the far wall.
    box = solid.Box((-2.0, 2.0), (-1.0, 3.0), (10.0, 50.0))
    points = solid.rays(box)
    origin = [0.0, -2.5, -solid.HALF]
    assert points.shape == (6, 3)
    assert np.allclose(points[0::2], [origin] * 3)
    assert np.allclose(points[1], [solid.HALF, -2.5, -solid.HALF])
    assert np.allclose(points[3], [0.0, solid.HALF, -solid.HALF])
    assert np.allclose(points[5], [0.0, -2.5, solid.HALF])


def test_the_faces_of_a_dome_stop_at_the_edge_of_its_domain(solid):
    # `SQRT(1-x^2-y^2)` over [-2, 2] is a dome over the unit disc and undefined outside
    # it. Every face must lie inside the circle, and enough must remain to form a dome.
    xs, ys, values = _grid(lambda x, y: np.sqrt(1 - x**2 - y**2))
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.0))
    vertexes, faces, _ = solid.mesh(xs, ys, values, box)
    assert faces.size
    corners = vertexes[faces.reshape(-1)]
    # Convert to data coordinates. The world is a square of side WORLD representing
    # the domain.
    scale = (2.0 - -2.0) / solid.WORLD
    radius = np.hypot(corners[:, 0] * scale, corners[:, 1] * scale)
    assert radius.max() <= 1.0
    # The disc covers about a quarter of the square, so about a quarter of the faces
    # survive; fewer than a tenth would not be a dome.
    assert len(faces) > 0.1 * 2 * 32 * 32


def test_a_surface_with_no_real_values_has_no_faces_at_all(solid):
    xs, ys, values = _grid(lambda x, y: np.sqrt(-1 - x**2 - y**2))
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.0))
    _, faces, _ = solid.mesh(xs, ys, values, box)
    assert not faces.size
    assert solid.extent([values]) is None


def test_a_vertex_beyond_the_clip_drops_its_faces_like_a_hole(solid):
    xs, ys, values = _grid(lambda x, y: x + y, span=(-2.0, 2.0), n=9)
    whole = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-4.0, 4.0))
    clipped = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-1.0, 1.0))
    assert len(solid.mesh(xs, ys, values, clipped)[1]) < len(
        solid.mesh(xs, ys, values, whole)[1]
    )
    heights = solid.mesh(xs, ys, values, clipped)[0][:, 2]
    assert heights.max() <= solid.HALF + 1e-6


def test_the_extent_is_the_data_until_a_spike_would_crush_it(solid):
    values = np.linspace(-2.0, 2.0, 400)
    (low, high), clipped = solid.extent([values])
    assert (low, high) == (-2.0, 2.0)
    assert clipped is False
    # With one pole among 400 ordinary values, the box uses percentiles and reports
    # that it clipped.
    spiked = values.copy()
    spiked[0] = 1e6
    (low, high), clipped = solid.extent([spiked])
    assert clipped is True
    assert high < 10.0


def test_a_flat_surface_still_gets_a_box_to_stand_in(solid):
    (low, high), clipped = solid.extent([np.full(100, 3.0)])
    assert low < 3.0 < high
    assert clipped is False


def test_every_range_is_stretched_onto_the_same_cube(solid):
    # Each range is stretched onto the same cube, so a surface with a tiny range
    # doesn't look flat and one with a huge range doesn't look like a wall.
    for span in ((0.0, 0.001), (0.0, 1.0), (-1e6, 1e6)):
        box = solid.Box((-5.0, 5.0), (-5.0, 5.0), span)
        assert box.up(span[0]) == pytest.approx(-solid.HALF)
        assert box.up(span[1]) == pytest.approx(solid.HALF)
    # A surface and its scaled copy look the same; only the z-axis labels show the
    # magnitude.
    xs, ys, values = _grid(lambda x, y: 1.0 / (9.0 + x**2 + y**2))
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), solid.extent([values])[0])
    scaled = 100.0 * values
    lifted = solid.Box((-2.0, 2.0), (-2.0, 2.0), solid.extent([scaled])[0])
    assert solid.mesh(xs, ys, values, box)[0] == pytest.approx(
        solid.mesh(xs, ys, scaled, lifted)[0]
    )


def test_the_box_reports_its_center_and_its_lengths(solid):
    box = solid.Box((-2.0, 6.0), (-5.0, 5.0), (0.0, 1.0))
    assert box.center == (2.0, 0.0, 0.5)
    assert box.lengths == (8.0, 10.0, 1.0)


def test_the_tick_marks_of_an_axis_are_round_numbers(solid):
    assert solid.ticks(-5.0, 5.0) == [-4.0, -2.0, 0.0, 2.0, 4.0]
    assert solid.ticks(0.0, 1.0) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert solid.ticks(3.0, 3.0) == []
    # Zero comes out as exactly zero, not a rounding error.
    assert 0.0 in solid.ticks(-0.3, 0.3)
    assert all(abs(value) > 1e-9 or value == 0.0 for value in solid.ticks(-0.3, 0.3))


def test_a_vertex_is_darkest_at_the_floor_of_the_box(solid):
    colors = solid.brightened(np.array([0.0, 1.0]), "#ffffff")
    assert colors.shape == (2, 4)
    assert colors[0][0] < colors[1][0]
    assert colors[1][0] == pytest.approx(1.0)
    assert list(colors[:, 3]) == [1.0, 1.0]


def test_the_shading_of_a_surface_runs_from_dim_to_full(solid):
    xs, ys, values = _grid(lambda x, y: x + y, n=16)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-4.0, 4.0))
    shading = solid.mesh(xs, ys, values, box)[2]
    assert 0.0 < shading.min() < shading.max() <= 1.0


# -- the refined boundary: a mesh that stops where the surface does ------------
#
# Section 9's geometry, still without a graphics card: the sampler bisects the domain's
# edge, the mesh fills partial cells from the crossings, and the clip trims by
# interpolation.


def _dome(x, y):
    with np.errstate(all="ignore"):
        return np.sqrt(1 - x**2 - y**2)


def test_the_domes_rim_is_refined_onto_the_unit_circle(solid):
    # At the default 64 x 64 grid, the rim of `SQRT(1-x^2-y^2)` over [-2, 2] lies on
    # the unit circle to within a fraction of a cell, on the defined side, without the
    # jagged z values of a grid-aligned boundary.
    xs, ys, values = _grid(_dome, n=64)
    boundary = evaluate.grid_boundary(_dome, xs, ys, values)
    cell = xs[1] - xs[0]
    crossed = np.isfinite(boundary.across)
    assert crossed.any()
    radius = np.hypot(
        boundary.across[crossed], np.broadcast_to(ys, boundary.across.shape)[crossed]
    )
    assert radius.max() <= 1.0 + 1e-9
    assert radius.min() >= 1.0 - cell / 8
    assert boundary.across_z[crossed].max() <= 0.1
    # The mesh built from the crossings reaches the circle but never goes past it.
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.0))
    vertexes, faces, shading = solid.mesh(xs, ys, values, box, boundary)
    assert len(faces) > len(solid.mesh(xs, ys, values, box)[1])
    used = vertexes[np.unique(faces.reshape(-1))]
    scale = (2.0 - -2.0) / solid.WORLD
    reach = np.hypot(used[:, 0] * scale, used[:, 1] * scale)
    assert reach.max() <= 1.0 + 1e-6
    assert reach.max() >= 1.0 - cell / 8
    assert np.isfinite(shading).all()


def test_a_grid_aligned_boundary_stays_straight(solid):
    # `SQRT(x)` ends exactly on the grid line x = 0, and refinement must not make it
    # wobble.
    def half(x, y):
        with np.errstate(all="ignore"):
            return np.sqrt(x) + 0.0 * y

    xs, ys, values = _grid(half)
    boundary = evaluate.grid_boundary(half, xs, ys, values)
    crossed = np.isfinite(boundary.across)
    assert crossed.any()
    assert (boundary.across[crossed] == 0.0).all()
    assert not np.isfinite(boundary.along).any()
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.5))
    vertexes, faces, _ = solid.mesh(xs, ys, values, box, boundary)
    used = vertexes[np.unique(faces.reshape(-1))]
    assert used[:, 0].min() >= -1e-9  # x = 0 is the world's own origin here


def test_the_ambiguous_cell_is_resolved_one_fixed_way(solid):
    # A cell with two diagonally opposite defined corners is filled as two separate
    # triangles, each with one defined corner, whichever diagonal it is.
    def diagonal(x, y):
        return np.where(np.abs(x - y) < 0.3, 0.5, np.nan)

    def other(x, y):
        return np.where(np.abs(x + y - 1.0) < 0.3, 0.5, np.nan)

    xs = np.array([0.0, 1.0])
    ys = np.array([0.0, 1.0])
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    box = solid.Box((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
    corners = {
        (-solid.HALF, -solid.HALF),
        (solid.HALF, -solid.HALF),
        (solid.HALF, solid.HALF),
        (-solid.HALF, solid.HALF),
    }
    for f in (diagonal, other):
        values = f(grid_x, grid_y)
        boundary = evaluate.grid_boundary(f, xs, ys, values)
        vertexes, faces, _ = solid.mesh(xs, ys, values, box, boundary)
        assert len(faces) == 2
        for face in faces:
            touched = [
                tuple(np.round(vertexes[k][:2], 6).tolist()) in corners for k in face
            ]
            assert sum(touched) == 1


def test_an_unbounded_boundary_value_is_trimmed_by_the_clip(solid):
    # `LOG(x)` goes to minus infinity at its boundary, so the refined boundary vertex
    # is huge. The clip trims it, and the mesh ends exactly on the clip plane rather
    # than outside the box or a cell short.
    def logged(x, y):
        with np.errstate(all="ignore"):
            return np.log(x) + 0.0 * y

    xs, ys, values = _grid(logged)
    boundary = evaluate.grid_boundary(logged, xs, ys, values)
    crossed = np.isfinite(boundary.across)
    assert boundary.across_z[crossed].min() < -4.0
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-2.0, 1.0))
    vertexes, faces, shading = solid.mesh(xs, ys, values, box, boundary)
    used = vertexes[np.unique(faces.reshape(-1))]
    top = solid.HALF
    assert used[:, 2].min() >= -top - 1e-5
    assert used[:, 2].max() <= top + 1e-5
    assert used[:, 2].min() == pytest.approx(-top, abs=1e-5)
    assert np.isfinite(shading).all()


# -- the wire: the grid of the samples, on request -------------------------------
#
# Section 10's geometry, also pure: row and column polylines from the same arrays,
# thinned when drawn but not when sampled, ending on the refined boundary and trimmed by
# the same clip.


def test_the_wire_is_thinned_rows_of_dense_polylines(solid):
    # At 64 x 64 the full grid would be gray fuzz, so only every k-th row and column
    # is drawn (16 to 24 each way), but each drawn line keeps full sample spacing.
    xs, ys, values = _grid(lambda x, y: x + y, n=64)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-4.0, 4.0))
    points, shades = solid.wire(xs, ys, values, box)
    assert len(points) % 2 == 0
    assert len(shades) == len(points)
    segments = points.reshape(-1, 2, 3)
    step = solid.WORLD / 63
    for axis in (0, 1):
        lines = segments[np.isclose(segments[:, 0, axis], segments[:, 1, axis])]
        drawn = np.unique(np.round(lines[:, 0, axis], 5))
        assert 16 <= len(drawn) <= 24
        # The first and last rows are always drawn.
        assert np.isclose(drawn.min(), -solid.HALF)
        assert np.isclose(drawn.max(), solid.HALF)
        # Dense polylines: every segment spans exactly one grid step.
        along = lines[:, 1, 1 - axis] - lines[:, 0, 1 - axis]
        assert np.abs(along) == pytest.approx(np.full(len(along), step), rel=1e-4)
    assert 0.0 < shades.min() <= shades.max() <= 1.0


def test_the_wires_rim_ends_on_the_refined_boundary(solid):
    # The wire dome has a clean circular rim: it ends on the unit circle, not a grid
    # step short, and no segment goes past it. Holes in the wire match the solid.
    xs, ys, values = _grid(_dome, n=64)
    boundary = evaluate.grid_boundary(_dome, xs, ys, values)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (0.0, 1.0))
    points, shades = solid.wire(xs, ys, values, box, boundary)
    cell = xs[1] - xs[0]
    scale = (2.0 - -2.0) / solid.WORLD
    radius = np.hypot(points[:, 0] * scale, points[:, 1] * scale)
    assert radius.max() <= 1.0 + 1e-6
    assert radius.max() >= 1.0 - cell / 8
    assert np.isfinite(shades).all()
    # Without the refinement the wire stops at the last defined sample.
    bare = solid.wire(xs, ys, values, box)[0]
    short = np.hypot(bare[:, 0] * scale, bare[:, 1] * scale)
    assert short.max() < radius.max()


def test_a_wire_segment_beyond_the_clip_is_trimmed_to_it(solid):
    # The clip trims the wire by interpolation as it does the faces, including
    # unbounded boundary ends, so the wire ends exactly on the clip plane.
    def logged(x, y):
        with np.errstate(all="ignore"):
            return np.log(x) + 0.0 * y

    xs, ys, values = _grid(logged, n=64)
    boundary = evaluate.grid_boundary(logged, xs, ys, values)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-2.0, 1.0))
    points, _ = solid.wire(xs, ys, values, box, boundary)
    top = solid.HALF
    assert points[:, 2].min() >= -top - 1e-5
    assert points[:, 2].max() <= top + 1e-5
    assert points[:, 2].min() == pytest.approx(-top, abs=1e-5)


# -- parametric surfaces and space curves -----------------------------------------
#
# A three-vector is a point in space: in two parameters a parametric surface, in one a
# space curve, as Derive reads it. The examples are Derive's own: the help's
# hyperboloid, the newsletters' sphere, torus, helix and knots.

SPHERE = "[2*COS(s)*SIN(t), 2*SIN(s)*SIN(t), 2*COS(t)]"
TRIMMED = "[s*COS(t), s*SIN(t), SQRT(s^2 - 1)]"
HELIX = "[2*COS(s), 2*SIN(s), s/2]"


def test_a_triple_in_two_variables_together_is_one_surface_however_spread():
    # A component may hold one of the two variables, or none.
    for text in ("[2, s, t]", "[s, t, s^2 - t^2]", "[s, t, 0]"):
        plotted = kind_of(text, ("s", "t"))
        assert (plotted.kind, plotted.variables) == (
            PlotKind.PARAMETRIC_SURFACE,
            ("s", "t"),
        )
        assert plotted.members == ()


def test_a_triple_is_read_as_one_plot_whatever_its_parameters_are_called():
    plotted = kind_of("[u*v, u + v, u - v]", ("u", "v"))
    assert (plotted.kind, plotted.variables) == (PlotKind.PARAMETRIC_SURFACE, ("u", "v"))
    assert kind_of("[SIN(3*t), SIN(4*t), COS(5*t)]", ("t",)).kind is PlotKind.SPACE_CURVE


def _solid_reading(text, variables=()):
    return classify(parsed(text), variables, text).solid


def test_a_constant_triple_is_a_point_in_space_and_three_curves_in_the_plane():
    readings = classify(parsed("[1, 2, 3]"), (), "[1, 2, 3]")
    assert readings.chosen.kind is PlotKind.FAMILY
    assert readings.solid.kind is PlotKind.POINTS


@pytest.mark.parametrize(
    "text",
    [
        "[[1, 2, 3]]",
        "[[1, 2, 3], [4, 5, 6]]",
        "[[1, 2, 3], [4, 5, 6], [7, 8, SQRT(2)]]",
        "[[[0, 0, 0]], [[2, 0, 0]]]",
        "[[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]]]",
        "[[1, 2, 3], [[4, 5, 6], [7, 8, 9]], [[[[1, 1, 1]]]]]",
    ],
)
def test_numeric_triples_nested_to_any_depth_are_one_plot_in_space(text):
    readings = classify(parsed(text), (), text)
    assert readings.flat is None
    assert readings.chosen.kind is PlotKind.POINTS
    assert readings.chosen.members == ()


def test_a_numeric_pair_among_the_triples_is_no_shape_in_space():
    for text in ["[[1, 2], [3, 4]]", "[[[1, 2], [3, 4]], [[1, 1], [2, 2]]]"]:
        assert classify(parsed(text), (), text).solid is None
    for text in ["[[1, 2, 3], [4, 5]]", "[[1, 2, 3, 4], [5, 6, 7, 8]]"]:
        with pytest.raises(Unplottable):
            classify(parsed(text), (), text)


def test_numeric_shapes_beside_others_are_one_plot_after_them():
    # The vectors inside are taken apart, so the members are flat, and each is drawn
    # and named as what it is there.
    text = (
        "[[[0, 0, 0], [1, 1, 1]], [[s, t, s*t], [[COS(s), SIN(s), s], [2, 2, 2]]],"
        " z = x, [x + y, x - y, x*y, 1]]"
    )
    plotted = _solid_reading(text, ("x", "y", "z", "s", "t"))
    assert plotted.kind is PlotKind.SURFACES
    assert [(member.kind, member.variables) for member in plotted.members] == [
        (PlotKind.PARAMETRIC_SURFACE, ("s", "t")),
        (PlotKind.SPACE_CURVE, ("s",)),
        (PlotKind.SURFACE, ("x", "y")),
        (PlotKind.SURFACE, ("x", "y")),
        (PlotKind.SURFACE, ("x", "y")),
        (PlotKind.SURFACE, ("x", "y")),
        (PlotKind.SURFACE, ("x", "y")),
        (PlotKind.POINTS, ()),
    ]
    written = [write_expression(one) for one in plotted.written.children]
    drawn = [write_expression(one) for one in plotted.node.children]
    assert written[2] == "z = x" and drawn[2] == "x"
    assert written[-1] == "[[[0, 0, 0], [1, 1, 1]], [2, 2, 2]]"
    # Each in a vector of its own, where it is drawn as the shape it is by itself.
    assert drawn[-1] == "[[[[0, 0, 0], [1, 1, 1]]], [[2, 2, 2]]]"


def test_numeric_shapes_drawn_together_stay_the_shapes_they_are():
    # Straight in one vector the points would be a line, and the lines a panel.
    line = "[[0, 0, 0], [1, 1, 1]]"
    for text, grids in [
        ("[[s, t, s], [1, 2, 3], [4, 5, 6]]", [(1, 1), (1, 1)]),
        (f"[[s, t, s], {line}, {line}]", [(1, 2), (1, 2)]),
        (f"[[s, t, s], [{line}, {line}], [1, 2, 3]]", [(2, 2), (1, 1)]),
        # In an inner vector too, alone there or joined by more outside it.
        ("[[[s, t, s], [1, 2, 3], [4, 5, 6]]]", [(1, 1), (1, 1)]),
        (f"[[[s, t, s], {line}, {line}]]", [(1, 2), (1, 2)]),
        (
            f"[[[[s, t, s], {line}, {line}], [1, 2, 3]], [4, 5, 6]]",
            [(1, 2), (1, 2), (1, 1), (1, 1)],
        ),
    ]:
        drawn = _solid_reading(text, ("s", "t")).node.children[-1]
        found = evaluate.figure(drawn, Context()).grids
        assert [tuple(grid[:2]) for grid in found.tolist()] == grids, text


async def test_the_plot_command_names_each_shape_of_a_nested_vector(registry):
    import types

    from rederive.ui.app import RederiveApp

    session = Session()
    entry = session.author("[[[1, 2, 3], [4, 5, 6]], [[s, s^2, 0], [0, 0, 1]]]")
    app = types.SimpleNamespace(session=session)
    request = await RederiveApp._classified(app, f"#{entry.number}")
    registry.add(request)
    (window,) = registry.windows.values()
    assert [(plot.label, plot.kind, plot.text) for plot in window.plots] == [
        ("#1.1", PlotKind.SPACE_CURVE, "[s, s^2, 0]"),
        ("#1.2", PlotKind.POINTS, "[[[1, 2, 3], [4, 5, 6]], [0, 0, 1]]"),
    ]


def test_a_triple_with_a_relation_in_it_is_plotted_member_by_member():
    plotted = kind_of("[y = x, x^2, x^3]", ("x", "y"))
    assert plotted.kind is PlotKind.FAMILY
    assert [member.kind for member in plotted.members] == [PlotKind.CURVE] * 3


def test_a_vector_of_triples_is_one_shape_per_row_each_in_its_own_parameters():
    from rederive.plot.session import curves

    text = "[[s*COS(t), s*SIN(t), s], [COS(u), SIN(u), u]]"
    plotted = kind_of(text, ("s", "t", "u"))
    assert plotted.kind is PlotKind.SURFACES
    assert [(member.kind, member.variables) for member in plotted.members] == [
        (PlotKind.PARAMETRIC_SURFACE, ("s", "t")),
        (PlotKind.SPACE_CURVE, ("u",)),
    ]
    request = plots.Add(
        worksheet=0,
        node=parsed(text),
        context=Context(),
        kind=plotted.kind,
        label="#1",
        options=plotted.options,
    )
    made = curves(request)
    assert [plot.label for plot in made] == ["#1.1", "#1.2"]
    assert [plot.kind for plot in made] == [
        PlotKind.PARAMETRIC_SURFACE,
        PlotKind.SPACE_CURVE,
    ]
    assert [plot.parameters for plot in made] == [("s", "t"), ("u",)]


def test_a_vector_with_a_row_that_is_no_triple_is_refused():
    with pytest.raises(Unplottable):
        kind_of("[[s, t, s*t], [s, t]]", ("s", "t"))
    with pytest.raises(Unplottable):
        kind_of("[[s, t, s*t], [1, 2]]", ("s", "t"))


def _located(text, variables=("s", "t"), context=None):
    return evaluate.spatial(parsed(text), context or Context(), variables)


def test_a_point_with_any_coordinate_not_real_is_no_point_at_all():
    f = _located("[s, t, SQRT(s)]")
    points = f(np.array([-1.0, 4.0]), np.array([2.0, 3.0]))
    assert points.shape == (2, 3)
    assert np.isnan(points[0]).all()
    assert points[1].tolist() == [4.0, 3.0, 2.0]


def test_a_constant_coordinate_is_spread_over_the_grid():
    f = _located("[2, s, t]")
    us, vs, points = evaluate.grid_eval(f, (0.0, 1.0), (0.0, 1.0), 3, 4)
    assert points.shape == (3, 4, 3)
    assert (points[..., 0] == 2.0).all()


def test_the_helix_is_sampled_onto_its_cylinder_from_end_to_end():
    ts, points = evaluate.sample_space(_located(HELIX, ("s",)), (-np.pi, np.pi))
    assert len(ts) == len(points) and points.shape[1] == 3
    assert np.allclose(np.hypot(points[:, 0], points[:, 1]), 2.0)
    assert points[0, 2] == pytest.approx(-np.pi / 2)
    assert points[-1, 2] == pytest.approx(np.pi / 2)
    assert np.isfinite(points).all()


def test_a_knot_that_winds_many_times_is_sampled_finely_enough_to_be_smooth():
    knot = "[(8 + 3*COS(27*t))*COS(16*t), (8 + 3*COS(27*t))*SIN(16*t), 5*SIN(27*t)]"
    f = _located(knot, ("t",))
    ts, points = evaluate.sample_space(f, (-np.pi, np.pi))
    assert len(points) > evaluate.SPACE_POINTS
    # Each segment is within a fraction of a "pixel" (the knot's size of 22 over
    # `SPACE_PIXELS`) of the curve halfway along it, so it is drawn as a curve.
    halfway = f((ts[:-1] + ts[1:]) / 2.0)
    chords = (points[:-1] + points[1:]) / 2.0
    off = np.linalg.norm(halfway - chords, axis=1)
    assert off.max() < 22.0 / evaluate.SPACE_PIXELS


def test_a_space_curve_through_a_pole_has_a_gap_there():
    _, points = evaluate.sample_space(_located("[t, 1/t, 0]", ("t",)), (-1.0, 1.0))
    gaps = np.nonzero(np.isnan(points[:, 0]))[0]
    assert gaps.size
    finite = points[np.isfinite(points[:, 0])]
    assert (np.abs(finite[:, 1]) >= 1.0 - 1e-9).all()


def test_a_space_curve_with_no_real_points_is_all_gap():
    f = _located("[t, SQRT(-1 - t^2), t]", ("t",))
    ts, points = evaluate.sample_space(f, (-1, 1))
    assert len(ts) and np.isnan(points).all()


def test_a_space_curve_evaluated_point_by_point_runs_its_program_at_each_point():
    session = programmed_session()
    node = session_parsed(session, "[COS(t), SIN(t), stp(t)]")
    f = evaluate.spatial(node, session.context, ("t",), pointwise=True)
    ts = np.array([-1.0, 0.5, 2.0])
    points = f(ts)
    assert points[:, 2].tolist() == [0.0, 0.5, 1.0]
    assert np.allclose(points[:, 0], np.cos(ts))


def _shape(text, kind=PlotKind.PARAMETRIC_SURFACE, variables=("s", "t"), **keywords):
    return Surface(
        worksheet=1,
        label=keywords.pop("label", "#1"),
        text=text,
        kind=kind,
        node=parsed(text),
        context=keywords.pop("context", Context()),
        options=plots.Options(variables=variables),
        state=ParseState(),
        **keywords,
    )


def test_a_parametric_surface_is_sampled_over_one_turn_of_each_parameter():
    f, us, vs, points, boundary, ranges, spelled = resample.grid_job(
        _shape(SPHERE), VIEW, VIEW, (16, 12)
    )(None)
    assert ranges == ((-np.pi, np.pi), (-np.pi, np.pi))
    assert spelled == TURN_SPELLED * 2
    assert (us[0], us[-1], len(us), len(vs)) == (-np.pi, np.pi, 16, 12)
    assert points.shape == (16, 12, 3)
    assert np.allclose(np.linalg.norm(points, axis=-1), 2.0)
    assert isinstance(boundary, evaluate.Boundary)


def test_in_degree_mode_one_turn_is_three_hundred_and_sixty_degrees():
    from rederive.engine.context import Angle

    degrees = Context(angle=Angle.DEGREE)
    shape = _shape(SPHERE, context=degrees)
    assert shape.limits == ((-180.0, 180.0), (-180.0, 180.0))
    curve = _shape(HELIX, PlotKind.SPACE_CURVE, ("s",), context=degrees)
    *_, ranges, _ = resample.grid_job(curve, VIEW, VIEW, (8, 8))(None)
    assert ranges == ((-180.0, 180.0),)


def test_typed_parameter_bounds_are_expressions_and_a_backwards_pair_is_ignored():
    shape = _shape(
        "[SIN(s)/COS(t), COS(s)/COS(t), SIN(t)]",
        bounds=tuple(parsed(text) for text in ("-π", "π", "-1.3", "1.3")),
    )
    *_, ranges, spelled = resample.grid_job(shape, VIEW, VIEW, (8, 8))(None)
    assert np.allclose(ranges, ((-np.pi, np.pi), (-1.3, 1.3)))
    assert [text for _, text in spelled] == ["-π", "π", "-13/10", "13/10"]
    shape.ranges, shape.spelled = ranges, spelled
    shape.bounds = tuple(parsed(text) for text in ("0", "1", "2", "1"))
    *_, ranges, spelled = resample.grid_job(shape, VIEW, VIEW, (8, 8))(None)
    assert np.allclose(ranges, ((0.0, 1.0), (-1.3, 1.3)))
    # The pair that is no range keeps its exact values with its numbers.
    assert [text for _, text in spelled] == ["0", "1", "-13/10", "13/10"]


def test_a_space_curve_is_sampled_over_its_parameter_and_not_the_domain():
    curve = _shape(HELIX, PlotKind.SPACE_CURVE, ("s",))
    f, ts, nothing, points, boundary, ranges, _ = resample.grid_job(
        curve, (100.0, 200.0), VIEW, (8, 8)
    )(None)
    assert nothing is None and boundary is None
    assert ranges == ((-np.pi, np.pi),)
    assert (ts[0], ts[-1]) == (-np.pi, np.pi)
    assert points.shape == (len(ts), 3)


def test_a_parametric_surface_evaluated_point_by_point_uses_the_coarser_grid():
    session = programmed_session()
    shape = Surface(
        worksheet=1,
        label="#1",
        text="[s, t, ring(s, t)]",
        kind=PlotKind.PARAMETRIC_SURFACE,
        node=session_parsed(session, "[s, t, ring(s, t)]"),
        context=session.context,
        options=plots.Options(variables=("s", "t")),
        pointwise=True,
    )
    _, us, vs, points, *_ = resample.grid_job(shape, VIEW, VIEW, (64, 64))(None)
    assert points.shape == (32, 32, 3)
    assert np.isfinite(points).all()


def _sheet(text, urange=(-np.pi, np.pi), vrange=(-np.pi, np.pi), n=33):
    f = _located(text)
    us, vs, points = evaluate.grid_eval(f, urange, vrange, n, n)
    return us, vs, points, evaluate.grid_boundary(f, us, vs, points)


def _fitted(solid, *shapes):
    from rederive.plot import view as framing

    spans = [solid.extents(points) for points in shapes]
    found = framing.boxed((-5.0, 5.0), (-5.0, 5.0), [], spans)
    return solid.Box(*found.spans)


def _data(solid, box, world):
    """World coordinates back in data coordinates."""
    return np.stack(
        [
            low + (np.asarray(world)[:, axis] / solid.WORLD + 0.5) * (high - low)
            for axis, (low, high) in enumerate(box.spans)
        ],
        axis=1,
    )


def test_a_box_with_a_shape_in_it_has_one_scale_on_all_three_axes(solid):
    from rederive.plot import view as framing

    _, _, torus, _ = _sheet("[(3 + COS(t))*COS(s), (3 + COS(t))*SIN(s), SIN(t)]")
    box = _fitted(solid, torus)
    assert len({round(length, 9) for length in box.lengths}) == 1
    assert box.lengths[0] == pytest.approx(8.0, abs=0.05)
    # So the torus is drawn flat: four times as wide as it is tall.
    vertexes, faces, _ = solid.patch(*_sheet(
        "[(3 + COS(t))*COS(s), (3 + COS(t))*SIN(s), SIN(t)]"
    )[:3], box)
    used = vertexes[faces.reshape(-1)]
    extent = used.max(axis=0) - used.min(axis=0)
    assert extent[0] / extent[2] == pytest.approx(4.0, rel=0.02)
    # Surfaces alone stand in the box they always had: the domain, and their own z.
    spans = [solid.spanned(np.linspace(0.0, 50.0, 100))]
    assert framing.boxed((-5.0, 5.0), (-2.0, 2.0), spans, []) == framing.Boxed(
        ((-5.0, 5.0), (-2.0, 2.0), (0.0, 50.0))
    )


def test_a_surface_beside_a_shape_is_drawn_at_the_shapes_scale_and_cut(solid):
    from rederive.plot import view as framing

    _, _, sphere, _ = _sheet(SPHERE)
    heights = [solid.spanned(np.linspace(-25.0, 25.0, 100))]
    found = framing.boxed((-5.0, 5.0), (-5.0, 5.0), heights, [solid.extents(sphere)])
    # The box holds the surface's domain and the sphere at one scale, and the surface
    # is cut at it.
    assert np.allclose(found.spans, VIEW, atol=0.01)
    assert not found.clipped


def test_a_sphere_beside_a_paraboloid_keeps_the_box_of_the_sphere(solid):
    from rederive.plot import view as framing

    # A sphere of radius 5 and z = x^2 + 2*y^2 - 3 over the default domain, whose
    # heights reach 72.
    _, _, sphere, _ = _sheet(
        "[5*COS(s)*SIN(t), 5*SIN(s)*SIN(t), 5*COS(t)]", (-np.pi, np.pi), (0, np.pi)
    )
    xs = np.linspace(-5.0, 5.0, 64)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    heights = [solid.spanned(x**2 + 2 * y**2 - 3)]
    found = framing.boxed(VIEW, VIEW, heights, [solid.extents(sphere)])
    assert np.allclose(found.spans, VIEW)
    # The paraboloid is drawn up to the lid and no further.
    box = solid.Box(*found.spans)
    vertexes, faces, _ = solid.mesh(xs, xs, x**2 + 2 * y**2 - 3, box)
    used = vertexes[np.unique(faces.reshape(-1))]
    assert used[:, 2].max() == pytest.approx(solid.WORLD / 2)


def test_a_surface_wholly_outside_a_shapes_box_makes_the_box_hold_it(solid):
    from rederive.plot import view as framing

    _, _, sphere, _ = _sheet(SPHERE)
    shapes = [solid.extents(sphere)]
    # z = 20 + x has nothing in the sphere's box, so the box is the one that holds
    # both, and nothing is cut.
    heights = [solid.Span(15.0, 25.0, 15.1, 24.9)]
    found = framing.boxed(VIEW, VIEW, heights, shapes)
    wide = ((-13.5, 13.5), (-13.5, 13.5), (-2.0, 25.0))
    assert np.allclose(found.spans, wide, atol=0.01)
    assert not found.clipped
    # A surface that touches the box is inside it, and isn't cut.
    found = framing.boxed(VIEW, VIEW, [solid.Span(5.0, 5.0, 5.0, 5.0)], shapes)
    assert np.allclose(found.spans, VIEW, atol=0.01)
    # So is one whose middle range is outside, with only a sliver or a spike inside:
    # z = x^2 + y^2 + 4.99 reaches into the box only at its lowest point, and
    # z = 100 - 1/(x^2 + y^2) only through its pole.
    xs = np.linspace(-5.0, 5.0, 65)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    for values in (x**2 + y**2 + 4.99, 100 - 1 / (x**2 + y**2 + 1e-4)):
        found = framing.boxed(VIEW, VIEW, [solid.spanned(values)], shapes)
        assert found.spans[2][1] > 5.5
    # With two surfaces, one wholly outside is enough to fit the box to both.
    heights.append(solid.Span(-1.0, 1.0, -1.0, 1.0))
    found = framing.boxed(VIEW, VIEW, heights, shapes)
    assert found.spans[2] == pytest.approx((-2.0, 25.0))


def test_a_typed_box_is_the_box_with_a_shape_and_only_its_z_without_one(solid):
    from rederive.plot import view as framing

    _, _, sphere, _ = _sheet(SPHERE)
    typed = ((0.0, 1.0), (0.0, 2.0), (0.0, 3.0))
    shapes = [solid.extents(sphere)]
    assert framing.boxed(VIEW, VIEW, [], shapes, typed) == framing.Boxed(typed)
    heights = [solid.spanned(np.linspace(0.0, 1.0, 10))]
    assert framing.boxed(VIEW, VIEW, heights, [], typed) == framing.Boxed(
        (VIEW, VIEW, (0.0, 3.0))
    )


def test_a_sphere_is_meshed_on_its_sphere_and_lit_by_its_true_normals(solid):
    us, vs, points, boundary = _sheet(SPHERE)
    box = _fitted(solid, points)
    vertexes, faces, shading = solid.patch(us, vs, points, box, boundary)
    assert faces.size and np.isfinite(shading).all()
    used = _data(solid, box, vertexes[np.unique(faces.reshape(-1))])
    assert np.allclose(np.linalg.norm(used, axis=1), 2.0, atol=1e-6)
    # A sphere's normal is along its radius, so the light a point gets is the cosine
    # of its radius with the light, whichever side the normal points to. Height adds
    # its own share, as for a height field.
    _, _, fine, _ = _sheet(SPHERE, n=129)
    lit = solid._sheet_lit(solid._placed(fine, box))
    light = np.asarray(solid.LIGHT) / np.linalg.norm(solid.LIGHT)
    facing = np.abs(fine.reshape(-1, 3) @ light) / 2.0
    expected = solid.AMBIENT + (1.0 - solid.AMBIENT) * facing
    assert lit.reshape(-1) == pytest.approx(expected, abs=0.02)


def test_a_surface_is_lit_alike_whichever_way_it_is_parametrized(solid):
    # Swapping the parameters turns every normal around, which must not change the
    # picture: a sheet has no up side, and a closed surface covers itself both ways.
    us, vs, points, _ = _sheet("[s, t, s^2 - t^2]", (-1.0, 1.0), (-1.0, 1.0))
    box = _fitted(solid, points)
    swapped = np.swapaxes(points, 0, 1)
    flipped = solid.patch(vs, us, swapped, box)[2].reshape(33, 33)
    assert flipped == pytest.approx(solid.patch(us, vs, points, box)[2].reshape(33, 33).T)


def test_a_sphere_has_light_at_its_poles_where_two_corners_meet(solid):
    us, vs, points, _ = _sheet(SPHERE)
    box = _fitted(solid, points)
    lit = solid._sheet_lit(solid._placed(points, box))
    # t = 0 is a pole, a whole row of the grid at one point.
    pole = np.argmin(np.abs(vs))
    assert np.isfinite(lit[:, pole]).all()
    assert lit[:, pole] == pytest.approx(lit[0, pole])


def test_a_trimmed_surface_has_a_hole_that_ends_on_its_rim(solid):
    # `SQRT(s^2 - 1)` is real only for |s| >= 1, so the surface of revolution has a
    # hole where it would have its waist, and its edge is the circle of radius 1.
    us, vs, points, boundary = _sheet(TRIMMED)
    box = _fitted(solid, points)
    vertexes, faces, _ = solid.patch(us, vs, points, box, boundary)
    used = _data(solid, box, vertexes[np.unique(faces.reshape(-1))])
    radius = np.hypot(used[:, 0], used[:, 1])
    step = us[1] - us[0]
    assert radius.min() >= 1.0 - 1e-6
    assert radius.min() <= 1.0 + step / 8
    # Without the refined edge, the hole is a whole cell wider.
    coarse, coarse_faces, _ = solid.patch(us, vs, points, box)
    reach = _data(solid, box, coarse[np.unique(coarse_faces.reshape(-1))])
    assert np.hypot(reach[:, 0], reach[:, 1]).min() > 1.0 + step / 8


def test_a_shape_larger_than_its_box_is_clipped_on_every_wall(solid):
    us, vs, points, boundary = _sheet(SPHERE)
    whole = _fitted(solid, points)
    small = solid.Box((-1.5, 1.5), (-3.0, 3.0), (-3.0, 3.0))
    vertexes, faces, _ = solid.patch(us, vs, points, small, boundary)
    used = vertexes[np.unique(faces.reshape(-1))]
    assert faces.size
    assert np.abs(used).max() <= solid.HALF + 1e-4
    # The cut ends on the walls rather than a cell short of them.
    assert used[:, 0].max() == pytest.approx(solid.HALF, abs=1e-4)
    assert len(faces) != len(solid.patch(us, vs, points, whole, boundary)[1])
    lines, shades = solid.patch_wire(us, vs, points, small, boundary)
    assert len(lines) == len(shades) and len(lines) % 2 == 0
    assert np.abs(lines).max() <= solid.HALF + 1e-4


def test_a_parametric_wire_follows_both_parameters_and_stops_at_the_hole(solid):
    us, vs, points, boundary = _sheet(TRIMMED)
    box = _fitted(solid, points)
    lines, shades = solid.patch_wire(us, vs, points, box, boundary)
    assert len(lines) and len(lines) == len(shades)
    placed = _data(solid, box, lines)
    assert np.hypot(placed[:, 0], placed[:, 1]).min() >= 1.0 - 1e-6
    # About `WIRE_LINES` lines each way, each along a whole parameter line.
    segments = placed.reshape(-1, 2, 3)
    assert len(segments) > solid.WIRE_LINES * 32


def test_a_space_curve_is_segments_with_gaps_clipped_to_the_box(solid):
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan] * 3, [2.0, 0.0, 0.0], [4.0, 0.0, 1.0]]
    )
    box = solid.Box((-1.0, 3.0), (-2.0, 2.0), (-2.0, 2.0))
    lines, shades = solid.path(points, box)
    data = _data(solid, box, lines).reshape(-1, 2, 3)
    # Two segments: the one across the gap is not drawn, and the last is cut at x = 3.
    assert len(data) == 2
    assert np.allclose(data[0], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-5)
    assert np.allclose(data[1], [[2.0, 0.0, 0.0], [3.0, 0.0, 0.5]], atol=1e-5)
    assert ((shades > 0.0) & (shades <= 1.0)).all()


def test_the_drawing_of_any_kind_is_the_one_its_own_builder_makes(solid):
    xs, ys, values = _grid(lambda x, y: x * y, n=9)
    box = solid.Box((-2.0, 2.0), (-2.0, 2.0), (-4.0, 4.0))
    drawn = solid.drawing(PlotKind.SURFACE, xs, ys, values, box)
    assert np.array_equal(drawn.faces, solid.mesh(xs, ys, values, box)[1])
    assert np.array_equal(drawn.points, solid.wire(xs, ys, values, box)[0])
    us, vs, points, boundary = _sheet(SPHERE, n=9)
    drawn = solid.drawing(PlotKind.PARAMETRIC_SURFACE, us, vs, points, box, boundary)
    assert np.array_equal(drawn.faces, solid.patch(us, vs, points, box, boundary)[1])
    curve = solid.drawing(PlotKind.SPACE_CURVE, None, None, points[0], box)
    assert not curve.faces.size and curve.points.size
    xs, ys, zs, field = _volume(lambda x, y, z: x**2 + y**2 + z**2 - 4.0, n=9)
    drawn = solid.drawing(PlotKind.IMPLICIT_SURFACE, xs, ys, field, box, zs=zs)
    assert np.array_equal(drawn.faces, solid.carved(xs, ys, zs, field, box).faces)


# -- shapes given as numeric points -------------------------------------------------

#: The open box of Derive's help on 3D data points.
OPEN_BOX = (
    "[[[3, 3, 3], [3, 3, -3]], [[3, -3, 3], [3, -3, -3]], [[-3, -3, 3], [-3, -3, -3]],"
    " [[-3, 3, 3], [-3, 3, -3]], [[3, 3, 3], [3, 3, -3]]]"
)

#: Six faces, three to each of two vectors, and eight octahedron faces as two rows each.
CUBE_FACES = (
    "[[[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]]], [[[0,0,1],[1,0,1]],[[0,1,1],[1,1,1]]],"
    " [[[0,0,0],[1,0,0]],[[0,0,1],[1,0,1]]]]"
)


def _figure(text):
    return evaluate.figure(parsed(text), Context())


def _paneled(solid, text, box=None):
    figure = _figure(text)
    return solid.paneled(*figure, box or _fitted(solid, figure.points))


def test_the_arrangement_of_numeric_points_says_what_they_are():
    """As Derive's help lists them: an isolated point, isolated points, connected
    segments, and the panels of a grid."""
    for text, grids in [
        ("[1, 2, 3]", [(1, 1)]),
        ("[[1, 2, 3]]", [(1, 1)]),
        ("[[[0, 0, 0]], [[2, 0, 0]], [[0, 2, 0]]]", [(1, 1)] * 3),
        ("[[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 0]]", [(1, 4)]),
        ("[[[0, 0, 0], [2, 0, 0], [0, 2, 0]]]", [(1, 3)]),
        (OPEN_BOX, [(5, 2)]),
        # Rows of different lengths are lines, and a deeper vector is all it holds.
        ("[[[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 1], [2, 2, 2]]]", [(1, 2), (1, 3)]),
        (
            f"[{OPEN_BOX}, [[9, 9, 9], [[[1, 1, 1], [2, 2, 2]]]]]",
            [(5, 2), (1, 1), (1, 2)],
        ),
    ]:
        found = _figure(text)
        assert [tuple(grid[:2]) for grid in found.grids.tolist()] == grids, text
        assert len(found.points) == sum(rows * columns for rows, columns in grids)
    assert _figure(OPEN_BOX).points[:3].tolist() == [[3, 3, 3], [3, 3, -3], [3, -3, 3]]


def test_a_point_that_is_not_real_is_left_out_of_a_numeric_shape(solid):
    figure = _figure("[[0, 0, 0], [1, SQRT(-1), 0], [2, 0, 0], [3, 1/0, 0], [4, 0, 1]]")
    left_out = np.isnan(figure.points).all(axis=1)
    assert left_out.tolist() == [False, True, False, True, False]
    drawn = solid.paneled(*figure, _fitted(solid, figure.points))
    assert not drawn.points.size


def test_the_parts_of_a_numeric_shape_are_its_faces_or_else_its_members():
    def parts(text):
        return _figure(text).grids[:, 2].tolist()

    quad = "[[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]]]"
    line = "[[0,0,0],[1,1,1]]"
    assert parts(CUBE_FACES) == [0, 1, 2]
    assert parts(f"[{CUBE_FACES}, {CUBE_FACES}]") == [0, 1, 2, 3, 4, 5]
    # More faces than there are colors are told apart by the member they are in.
    assert parts(f"[{CUBE_FACES}, {CUBE_FACES}, {CUBE_FACES}]") == [0] * 3 + [1] * 3 + [
        2
    ] * 3
    many = ", ".join([quad] * 10)
    assert parts(f"[[[{many}], {line}]]") == [0] * 10 + [1]
    # Lines are parts too, but the many lines of a wire frame are one, and so are points.
    three = "[[0,0,0],[1,1,1],[2,0,0]]"
    assert parts(f"[{line}, {three}]") == [0, 1]
    frame = ", ".join([f"[{line}]"] * 9)
    assert parts(f"[{frame}]") == [0] * 9
    assert parts(f"[{quad}, [{frame}]]") == [0] + [1] * 9
    assert parts("[[[0,0,0]],[[2,0,0]],[[0,2,0]]]") == [0, 0, 0]


def test_the_colors_of_the_parts_start_at_the_plots_own():
    from rederive.plot.model import SOLID_PALETTE, SOLID_PAPER

    shape = _shape("[1, 2, 3]", PlotKind.POINTS, ())
    shape.color, shape.paper = SOLID_PALETTE[6], SOLID_PAPER[6]
    assert shape.colors == SOLID_PALETTE[6:] + SOLID_PALETTE[:6]
    assert shape.papers == SOLID_PAPER[6:] + SOLID_PAPER[:6]


def test_every_panel_is_flat_lit_and_in_the_color_of_its_part(solid):
    drawn = _paneled(solid, CUBE_FACES)
    # No vertex is shared, so neither light nor color runs from one panel to the next.
    assert len(drawn.vertexes) == 12 and len(drawn.faces) == 6
    assert drawn.parts.tolist() == [0] * 4 + [1] * 4 + [2] * 4
    level = drawn.shading[:4]
    assert np.allclose(level, level[0])
    colors = solid.brightened(drawn.shading, ("#ff0000", "#00ff00"), drawn.parts)
    assert (colors[:4, 0] > 0).all() and (colors[:4, 1:3] == 0).all()
    assert (colors[4:8, 1] > 0).all() and (colors[4:8, 0] == 0).all()
    # A third part goes around to the first color.
    assert (colors[8:, 0] > 0).all()


def test_a_panel_with_two_corners_in_one_place_is_a_triangle(solid):
    text = "[[[0, 0, 1], [0, 0, 1]], [[1, 0, 0], [0, 1, 0]]]"
    drawn = _paneled(solid, text)
    assert np.isfinite(drawn.shading).all() and len(np.unique(drawn.faces)) == 4
    # Three sides, and nothing for the row that is one point.
    assert len(drawn.points) == 6
    # A panel without area is none, but its lines are drawn.
    drawn = _paneled(solid, "[[[0, 0, 0], [1, 0, 0]], [[2, 0, 0], [3, 0, 0]]]")
    assert not drawn.faces.size and len(drawn.points) == 8


def test_the_edges_along_the_walls_of_its_own_box_are_all_drawn(solid):
    # The box's ends are computed and rounded, so the walls are a hair off the points.
    text = CUBE_FACES.replace("1", "(1/3 + 1/10^7)")
    drawn = _paneled(solid, text)
    assert len(drawn.faces) == 6 and len(drawn.vertexes) == 12
    assert len(drawn.points) == 2 * 4 * 3


def test_lines_by_themselves_keep_their_light_beside_solid_faces(solid):
    drawn = _paneled(solid, f"[{CUBE_FACES}, [[0, 0, 0], [2, 2, 2]], [2, 0, 0]]")
    lone = drawn.lone
    # The line, and the three strokes that mark the point.
    assert np.count_nonzero(lone) == 2 + 6
    assert drawn.strands[lone].tolist() == [3] * 2 + [4] * 6
    colors = solid.edged(drawn.shades, ("#ffffff",), drawn.strands, lone)
    assert np.allclose(colors[~lone, :3], solid.EDGE)
    assert (colors[lone, 0] > 0.6).all()
    # As a wire, every line has its own light.
    wire = solid.brightened(drawn.shades, ("#ffffff",), drawn.strands)
    assert (wire[:, 0] > solid.EDGE).all()


def test_a_numeric_shape_is_clipped_to_a_typed_box(solid):
    box = solid.Box((-1.0, 1.0), (-4.0, 4.0), (-4.0, 4.0))
    drawn = _paneled(solid, f"[{OPEN_BOX}, [2, 0, 0], [0, 0, 0]]", box)
    corners = _data(solid, box, drawn.vertexes[drawn.faces.ravel()])
    assert np.abs(corners[:, 0]).max() == pytest.approx(1.0)
    assert (drawn.shading >= 0.0).all() and len(drawn.parts) == len(drawn.vertexes)
    # Of the two points only the one inside is marked.
    marks = drawn.points[drawn.lone]
    assert len(marks) == 6 and np.abs(marks).max() == pytest.approx(solid.MARK)


def test_a_point_far_from_the_others_is_not_taken_for_a_spike(solid):
    from rederive.plot import view as framing

    points = np.concatenate([np.random.default_rng(1).random((400, 3)), [[50, 0, 0]]])
    (x, _, _) = solid.extents(points, whole=True)
    assert (x.low, x.high) == (x.inner_low, x.inner_high)
    whole = framing.boxed(VIEW, VIEW, [], [solid.extents(points, whole=True)])
    assert not whole.clipped and whole.spans[0][1] == pytest.approx(50.0)
    assert framing.boxed(VIEW, VIEW, [], [solid.extents(points)]).clipped


def test_the_points_of_a_numeric_shape_are_evaluated_once():
    shape = _shape(OPEN_BOX, PlotKind.POINTS, ())
    made, grids, nothing, points, boundary, ranges, spelled = resample.grid_job(
        shape, VIEW, VIEW, (8, 8)
    )(None)
    assert nothing is None and boundary is None and ranges == spelled == ()
    assert grids.tolist() == [[5, 2, 0]] and points.shape == (10, 3)
    shape.closure = made
    assert resample.grid_job(shape, VIEW, VIEW, (64, 64))(None)[3] is points


# -- implicit surfaces ------------------------------------------------------------


def _volume(f, span=(-5.0, 5.0), n=33):
    """Evaluate `f` over a cube, as the window does for an implicit surface."""
    axis = np.linspace(span[0], span[1], n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    with np.errstate(all="ignore"):
        values = f(x, y, z)
    return axis, axis, axis, np.where(np.isfinite(values), values, np.nan)


def _edges(faces):
    """How many triangles use each edge of a mesh, by the edge's two vertices."""
    from collections import Counter

    sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return Counter(map(tuple, np.sort(sides.astype(np.int64), axis=1).tolist()))


def test_a_sphere_is_carved_out_of_its_grid_closed_and_on_its_sphere(solid):
    box = solid.Box(VIEW, VIEW, VIEW)
    drawn = solid.carved(*_volume(lambda x, y, z: x**2 + y**2 + z**2 - 16.0), box)
    # Every edge has a triangle on each side, so the surface has no crack or hole, and
    # it is a sphere: vertices, less edges, plus faces is two.
    used = _edges(drawn.faces)
    assert set(used.values()) == {2}
    assert len(drawn.vertexes) - len(used) + len(drawn.faces) == 2
    # Radius 4 in a box 10 wide is 4 world units from the middle.
    radii = np.linalg.norm(drawn.vertexes, axis=1)
    assert radii == pytest.approx(4.0, abs=0.01)
    assert len(drawn.shading) == len(drawn.vertexes)
    assert 0.0 < drawn.shading.min() < drawn.shading.max() <= 1.0


def test_no_cube_of_an_implicit_surface_leaves_a_crack_beside_another(solid):
    # Signs at random take every one of a cube's 256 patterns, the ambiguous faces too.
    # Neighbors cut a shared face alike, so an edge with one triangle is on a wall.
    rng = np.random.default_rng(1)
    axis = np.arange(12.0)
    field = rng.normal(size=(12, 12, 12))
    box = solid.Box((0.0, 11.0), (0.0, 11.0), (0.0, 11.0))
    drawn = solid.carved(axis, axis, axis, field, box)
    for (one, other), count in _edges(drawn.faces).items():
        if count == 1:
            ends = drawn.vertexes[[one, other]]
            wall = np.isclose(np.abs(ends), solid.HALF).all(axis=0)
            assert wall.any()
        else:
            assert count % 2 == 0


def test_an_implicit_surface_is_lit_alike_whichever_side_is_the_greater(solid):
    box = solid.Box(VIEW, VIEW, VIEW)
    volume = _volume(lambda x, y, z: x**2 + y**2 + z**2 - 16.0, n=17)
    outward = solid.carved(*volume, box)
    inward = solid.carved(*volume[:3], -volume[3], box)
    assert np.allclose(outward.vertexes, inward.vertexes)
    assert np.allclose(outward.shading, inward.shading)


def test_an_implicit_surface_ends_ragged_where_it_is_not_real(solid):
    # The plane z = 0 where x is negative, and nothing where SQRT(x) is not real.
    box = solid.Box(VIEW, VIEW, VIEW)
    drawn = solid.carved(*_volume(lambda x, y, z: z + 0 * np.sqrt(x), n=11), box)
    assert drawn.faces.size
    assert drawn.vertexes[:, 2] == pytest.approx(0.0, abs=1e-6)
    assert drawn.vertexes[:, 0].min() >= -1e-6
    # A grid with no real cube, or one that never changes sign, has nothing to draw.
    for values in (np.full((4, 4, 4), np.nan), np.ones((4, 4, 4))):
        assert solid.triangles(values) == 0
        empty = solid.carved(*_volume(lambda x, y, z: x, n=4)[:3], values, box)
        assert not empty.faces.size and not empty.points.size
    assert solid.triangles(_volume(lambda x, y, z: x, n=4)[3]) == 18


def test_where_the_sides_touch_without_crossing_no_specks_are_drawn(solid):
    box = solid.Box(VIEW, VIEW, VIEW)
    # On an odd grid the plane and the point fall on samples that are exactly zero,
    # where marching cubes makes triangles with their corners at one point.
    for touching in (
        lambda x, y, z: (x + y + z) ** 2,
        lambda x, y, z: x**2 + y**2 + z**2,
    ):
        values = _volume(touching)[3]
        assert (values == 0.0).any() and solid.triangles(values)
        drawn = solid.carved(*_volume(touching), box)
        assert not drawn.faces.size and not drawn.points.size
    # A cone keeps its sides and loses only the specks at its tip.
    cone = _volume(lambda x, y, z: x**2 + y**2 - z**2)
    drawn = solid.carved(*cone, box)
    corners = drawn.vertexes[drawn.faces.astype(np.int64)].astype(np.float64)
    sides = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert np.linalg.norm(sides, axis=1).min() > 0.0
    assert 0 < len(drawn.faces) < solid.triangles(cone[3])
    used = {tuple(point) for point in drawn.vertexes[drawn.faces.ravel()].tolist()}
    assert all(tuple(point) in used for point in drawn.points.tolist())


def test_an_implicit_surfaces_mesh_lines_are_its_sections_by_the_grid_planes(solid):
    box = solid.Box(VIEW, VIEW, VIEW)
    xs, ys, zs, field = _volume(lambda x, y, z: x**2 + y**2 + z**2 - 16.0, n=41)
    drawn = solid.carved(xs, ys, zs, field, box)
    # Segments in pairs, each on the sphere and each lying in a plane of the grid on
    # some axis: the planes every second sample, about twenty of them.
    ends = drawn.points.reshape(-1, 2, 3)
    assert np.linalg.norm(drawn.points, axis=1) == pytest.approx(4.0, abs=0.01)
    planes = solid.place(xs[::2], VIEW, solid.WORLD)
    level = np.isclose(ends[:, 0, :], ends[:, 1, :], atol=1e-5)
    for segment, flat in zip(ends, level, strict=True):
        assert any(
            np.isclose(segment[0, axis], planes, atol=1e-5).any()
            for axis in np.nonzero(flat)[0]
        )
    # The lines end on the triangles' own vertices.
    used = {tuple(point) for point in drawn.vertexes[drawn.faces.ravel()].tolist()}
    assert all(tuple(point) in used for point in drawn.points.tolist())
    assert len(drawn.shades) == len(drawn.points)


def test_a_volume_is_evaluated_a_slab_at_a_time_to_the_same_values(monkeypatch):
    f = evaluate.difference(parsed("x^2 + y*z = 1"), Context(), ("x", "y", "z"))
    xs, ys, zs, values = evaluate.volume_eval(f, (-1.0, 1.0), (0.0, 2.0), (2.0, 4.0), 9)
    assert values.shape == (9, 9, 9)
    assert (xs[0], xs[-1], ys[-1], zs[0]) == (-1.0, 1.0, 2.0, 2.0)
    x, y, z = np.meshgrid(xs, ys, zs, indexing="ij")
    assert np.allclose(values, x**2 + y * z - 1)
    whole = evaluate.volume_eval(f, VIEW, VIEW, VIEW, 9)[3]
    monkeypatch.setattr(evaluate, "SLAB_POINTS", 100)
    assert np.array_equal(evaluate.volume_eval(f, VIEW, VIEW, VIEW, 9)[3], whole)


def test_an_implicit_surface_is_sampled_over_the_box_at_most_so_finely():
    surface = _shape(
        "x^2 + y^2 + z^2 = 25", PlotKind.IMPLICIT_SURFACE, ("x", "y", "z")
    )
    box = ((-1.0, 1.0), (0.0, 2.0), (-3.0, 3.0))
    f, xs, ys, zs, values, sampled = resample.grid_job(
        surface, VIEW, VIEW, (8, 12), box
    )(None)
    assert sampled == box
    assert values.shape == (12, 12, 12)
    assert (xs[0], ys[-1], zs[0]) == (-1.0, 2.0, -3.0)
    # Without a box, the box of a window holding it alone, a cube on the domain.
    *_, values, sampled = resample.grid_job(surface, VIEW, (0.0, 4.0), (8, 8))(None)
    assert sampled == ((-5.0, 5.0), (-3.0, 7.0), (-5.0, 5.0))
    # A grid may be 256, far too many in three dimensions.
    *_, values, _ = resample.grid_job(surface, VIEW, VIEW, (256, 256), box)(None)
    assert values.shape == (resample.VOLUME_GRID,) * 3


def test_an_implicit_surface_of_too_many_triangles_is_sampled_more_coarsely(
    monkeypatch,
):
    from rederive.plot import surface as geometry

    # SIN(x*y*z) = 0 folds so often that 128 to a side would make 1.9 million
    # triangles; it is sampled again, more coarsely, until its mesh fits.
    folded = _shape("SIN(x*y*z) = 0", PlotKind.IMPLICIT_SURFACE, ("x", "y", "z"))
    _, xs, _, _, values, _ = resample.grid_job(folded, VIEW, VIEW, (128, 128))(None)
    assert 40 < len(xs) < 128
    assert values.shape == (len(xs),) * 3
    assert 0.6 * geometry.MOST_TRIANGLES < geometry.triangles(values)
    assert geometry.triangles(values) <= geometry.MOST_TRIANGLES
    # Never below a floor of its own.
    monkeypatch.setattr(geometry, "MOST_TRIANGLES", 10)
    _, xs, *_ = resample.grid_job(folded, VIEW, VIEW, (64, 64))(None)
    assert len(xs) == resample.COARSEST_VOLUME


def test_an_implicit_surface_not_searched_for_stands_in_a_cube_on_the_domain(solid):
    from rederive.plot import view as framing

    unreached = [framing.UNREACHED]
    # Alone, a cube on the domain, from -5 to 5 on every axis to start with.
    found = framing.boxed(VIEW, VIEW, [], [], implicit=unreached)
    assert found == framing.Boxed((VIEW, VIEW, VIEW))
    # Beside z = x^2 + 2*y^2 - 3, whose heights reach 72, it keeps that box, and the
    # paraboloid is cut at it, as beside a parametric sphere.
    xs = np.linspace(-5.0, 5.0, 64)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    heights = [solid.spanned(x**2 + 2 * y**2 - 3)]
    found = framing.boxed(VIEW, VIEW, heights, [], implicit=unreached)
    assert found.spans == (VIEW, VIEW, VIEW)
    # A surface wholly above that box makes the box hold it.
    high = [solid.spanned(np.linspace(95.0, 105.0, 100))]
    assert framing.boxed(VIEW, VIEW, high, [], implicit=unreached).spans == (
        VIEW,
        VIEW,
        (95.0, 105.0),
    )
    # A shape wider than the domain widens it, and a typed box is the box as typed.
    wide = (framing.Span(-7.0, 7.0, -7.0, 7.0),) * 3
    found = framing.boxed(VIEW, VIEW, [], [wide], implicit=unreached)
    assert found.spans == ((-7.0, 7.0),) * 3
    typed = ((-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0))
    assert framing.boxed(VIEW, VIEW, [], [], typed, implicit=unreached).spans == typed


def test_an_implicit_surface_found_counts_on_each_axis_it_has_a_span_on():
    from rederive.plot import view as framing

    ten = framing.Span(-10.0, 10.0, -10.0, 10.0)
    one = framing.Span(-1.0, 1.0, -1.0, 1.0)
    # A sphere found fills the box, larger or smaller than the domain, as a
    # parametric one does.
    for span in (ten, one):
        found = framing.boxed(VIEW, VIEW, [], [], implicit=[(span,) * 3])
        assert found.spans == ((span.low, span.high),) * 3
    # A cylinder is fitted across, whichever axis it lies along, and the axis along
    # it has the same length, about the middle of the domain or zero.
    for reach in ((ten, ten, None), (None, ten, ten), (ten, None, ten)):
        found = framing.boxed(VIEW, VIEW, [], [], implicit=[reach])
        assert found.spans == ((-10.0, 10.0),) * 3
    for reach in ((one, one, None), (None, one, one), (one, None, one)):
        found = framing.boxed(VIEW, VIEW, [], [], implicit=[reach])
        assert found.spans == ((-1.0, 1.0),) * 3
    found = framing.boxed((10.0, 20.0), VIEW, [], [], implicit=[(None, one, one)])
    assert found.spans == ((14.0, 16.0), (-1.0, 1.0), (-1.0, 1.0))
    # Beside a shape, the cylinder and the shape set the box between them.
    sphere = (framing.Span(-3.0, 3.0, -3.0, 3.0),) * 3
    found = framing.boxed(VIEW, VIEW, [], [sphere], implicit=[(None, one, one)])
    assert found.spans == ((-3.0, 3.0),) * 3
    found = framing.boxed(VIEW, VIEW, [], [sphere], implicit=[(None, ten, ten)])
    assert found.spans == ((-10.0, 10.0),) * 3
    # A plane z = 3, found on z alone, has no size: the domain is the box, about its
    # height.
    flat = framing.Span(2.9, 3.1, 2.9, 3.1)
    found = framing.boxed(VIEW, VIEW, [], [], implicit=[(None, None, flat)])
    assert found.spans == (VIEW, VIEW, (-2.0, 8.0))
    found = framing.boxed(VIEW, VIEW, [], [], implicit=[(flat, None, None)])
    assert found.spans == ((-2.0, 8.0), VIEW, VIEW)
    # Surfaces stand on the domain, which then holds the sphere too.
    heights = [framing.Span(-1.0, 1.0, -1.0, 1.0)]
    found = framing.boxed(VIEW, VIEW, heights, [], implicit=[(one,) * 3])
    assert found.spans == (VIEW, VIEW, VIEW)
    assert framing.floored(VIEW, VIEW, [], None, [(ten,) * 3]) == ((-10, 10),) * 2
    # The reach of another implicit surface pools with it, and a typed box wins.
    found = framing.boxed(
        VIEW, VIEW, [], [], implicit=[(one,) * 3, (ten, ten, None)]
    )
    assert found.spans == ((-10.0, 10.0),) * 3
    typed = ((-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0))
    assert framing.boxed(VIEW, VIEW, [], [], typed, [(ten,) * 3]).spans == typed


def _reached(solid, f, start=(VIEW, VIEW, VIEW), count=32):
    """The spans `surface.reach` finds, as pairs, None where there is none."""
    return [
        None if span is None else (span.low, span.high)
        for span in solid.reach(f, start, count)
    ]


def test_view_all_finds_a_sphere_wherever_it_is_and_however_large(solid):
    # x^2 + y^2 + z^2 = 100 reaches the walls at 5 and at 10, and is clear of them
    # at 20: it is found whole, to a cube of the grid.
    reach = _reached(solid, lambda x, y, z: x**2 + y**2 + z**2 - 100)
    for low, high in reach:
        assert -11.5 < low < -10.0 and 10.0 < high < 11.5
    # A small sphere in a big box is found as tightly.
    reach = _reached(
        solid, lambda x, y, z: x**2 + y**2 + z**2 - 16, ((-50.0, 50.0),) * 3
    )
    for low, high in reach:
        assert -8.0 < low < -4.0 and 4.0 < high < 8.0
    # Off center, it is found where it is.
    reach = _reached(solid, lambda x, y, z: (x - 30) ** 2 + y**2 + z**2 - 4)
    assert 26.0 < reach[0][0] < 28.0 and 32.0 < reach[0][1] < 34.0
    # Sampled point by point, on a coarser grid, it is found too.
    reach = _reached(solid, lambda x, y, z: x**2 + y**2 + z**2 - 100, count=16)
    assert all(-13.0 < low < -10.0 and 10.0 < high < 13.0 for low, high in reach)


def test_view_all_fits_a_cylinder_across_and_leaves_it_along(solid):
    # x^2 + y^2 = 100 is found on x and y, and runs on along z at every size.
    reach = _reached(solid, lambda x, y, z: x**2 + y**2 - 100 + 0 * z)
    assert reach[2] is None
    for low, high in reach[:2]:
        assert -11.5 < low < -10.0 and 10.0 < high < 11.5
    # Along x, it is found on y and z.
    reach = _reached(solid, lambda x, y, z: y**2 + z**2 - 4 + 0 * x)
    assert reach[0] is None and reach[1] == reach[2]
    assert -2.5 < reach[1][0] < -2.0 and 2.0 < reach[1][1] < 2.5
    # Along any axis, View all fits the box across it, as it does a sphere.
    from rederive.plot import view as framing

    for f in (
        lambda x, y, z: x**2 + y**2 - 100 + 0 * z,
        lambda x, y, z: y**2 + z**2 - 100 + 0 * x,
        lambda x, y, z: x**2 + z**2 - 100 + 0 * y,
    ):
        reach = solid.reach(f, (VIEW,) * 3, 32)
        found = framing.boxed(VIEW, VIEW, [], [], implicit=[reach])
        for low, high in found.spans:
            assert -11.5 < low < -10.0 and 10.0 < high < 11.5


def test_view_all_finds_no_span_on_an_axis_a_surface_runs_on_along(solid):
    surfaces = {
        "plane": lambda x, y, z: x + y + z,
        "cone": lambda x, y, z: x**2 + y**2 - z**2,
        "paraboloid": lambda x, y, z: x**2 + y**2 - z,
        "hyperboloid": lambda x, y, z: x**2 + y**2 - z**2 / 100 - 1,
        "periodic": lambda x, y, z: np.sin(x) + np.sin(y) + np.sin(z),
    }
    for name, f in surfaces.items():
        assert _reached(solid, f) == [None, None, None], name
    # A level plane has a span only across itself, about its height.
    reach = _reached(solid, lambda x, y, z: z - 3 + 0 * x)
    assert reach[:2] == [None, None] and reach[2][0] < 3.0 < reach[2][1]


def test_view_all_finds_nothing_where_the_sides_never_cross(solid):
    for f in (
        lambda x, y, z: x**2 + y**2 + z**2 + 1,
        lambda x, y, z: (x + y + z) ** 2,
        lambda x, y, z: x**2 + y**2 + z**2,
        lambda x, y, z: np.full(np.broadcast(x, y, z).shape, np.nan),
    ):
        assert _reached(solid, f) == [None, None, None]


def test_the_search_for_a_surface_samples_a_coarse_grid_a_bounded_number_of_times(
    solid, monkeypatch
):
    from rederive.plot import evaluate
    from rederive.plot import view as framing

    asked = []
    sample = evaluate.volume_eval

    def counted(f, xrange, yrange, zrange, count):
        asked.append(count)
        return sample(f, xrange, yrange, zrange, count)

    monkeypatch.setattr(evaluate, "volume_eval", counted)
    budgets = []
    monkeypatch.setattr(evaluate, "budgeted", lambda f: budgets.append(len(asked)) or f)
    _reached(solid, lambda x, y, z: x + y + z)
    assert asked == [32] * (solid.REACH_DOUBLINGS + 1)
    # Each grid has the time limit of a sampling, started anew before it.
    assert budgets == list(range(solid.REACH_DOUBLINGS + 1))
    # The job's grid is coarser for an expression evaluated point by point.
    monkeypatch.setattr(
        evaluate, "difference", lambda *_arguments: lambda x, y, z: x + y + z
    )
    grids = ((False, resample.REACH_GRID), (True, resample.POINTWISE_REACH))
    for pointwise, count in grids:
        plane = _shape(
            "x + y + z = 0",
            PlotKind.IMPLICIT_SURFACE,
            ("x", "y", "z"),
            pointwise=pointwise,
        )
        asked.clear()
        _, reach = resample.reach_job(plane, (VIEW, VIEW, VIEW))(None)
        assert reach == framing.UNREACHED and set(asked) == {count}


# -- window titles ---------------------------------------------------------------
#
# A window is titled by its contents, not its protocol number. These are pure functions,
# so no toolkit is needed.


def test_a_window_is_titled_by_its_contents():
    titled = plots.titled(plots.WindowKind.TWO_D, ("SIN(x)", "COS(x)"))
    assert titled == "SIN(x), COS(x) - Rederive plot"
    titled = plots.titled(plots.WindowKind.THREE_D, ("x^2 - y^2",), current=True)
    assert titled == "x^2 - y^2 - Rederive 3D plot (current)"


def test_an_empty_window_is_titled_by_its_kind_alone():
    assert plots.titled(plots.WindowKind.TWO_D) == "Rederive plot"
    assert plots.titled(plots.WindowKind.THREE_D) == "Rederive 3D plot"


def test_a_title_that_outgrows_a_taskbar_is_cut_with_an_ellipsis():
    titled = plots.titled(plots.WindowKind.TWO_D, ("SIN(x)",) * 12)
    assert titled.endswith("... - Rederive plot")
    assert len(titled) <= plots.TITLE_WIDTH + len(" - Rederive plot")


# -- the host over a real pipe -------------------------------------------------


def _toolkit():
    """Whether the host's toolkit is installed, checked without importing it."""
    from importlib.util import find_spec

    return find_spec("pyqtgraph") is not None and find_spec("PySide6") is not None


@pytest.fixture
def host(monkeypatch):
    """A plot host in a child process, rendering offscreen.

    Offscreen means no windows flash up, and the test runs without a display. Every
    wait has a deadline and the host is always shut down, so a host that won't start
    fails the test instead of hanging.
    """
    if not _toolkit():
        pytest.skip("pyqtgraph and PySide6 are not installed")
    from rederive.plot import proxy as proxy_module

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(proxy_module, "READY_TIMEOUT", 60.0)
    monkeypatch.setattr(proxy_module, "REPLY_TIMEOUT", 20.0)
    events = []
    proxy = proxy_module.PlotProxy(events.append)
    proxy.events_seen = events
    try:
        yield proxy
    finally:
        proxy.shutdown()


async def _add(session, host, text, **keywords):
    """Plot an expression as the Plot command does, returning its window number."""
    entry = session.author(text)
    label = f"#{entry.number}"
    variables = await session.variables(label)
    plotted = classify(entry.node, variables, text).chosen
    request = plots.Add(
        worksheet=id(session),
        node=entry.node,
        context=session.context,
        kind=plotted.kind,
        subject=plots.Subject(entry.node, variables),
        label=label,
        text=text,
    )
    request = replace(plotting.drawn(request, plotted), **keywords)
    placed = await host.add(request)
    return placed.window


async def test_a_host_takes_a_plot_and_describes_what_it_holds(host):
    session = Session()
    assert await _add(session, host, "SIN(x)") == 1
    assert await _add(session, host, "x^2 - 3") == 1
    described = host.describe()
    assert len(described) == 1
    window = described[0]
    assert window.number == 1
    assert window.kind is plots.WindowKind.TWO_D
    assert window.title == "SIN(x), x^2 - 3 - Rederive plot (current)"
    assert window.current is True
    assert [plot.label for plot in window.plots] == ["#1", "#2"]
    assert [plot.text for plot in window.plots] == ["SIN(x)", "x^2 - 3"]


async def test_re_plotting_a_label_replaces_its_curve_and_says_so(host):
    session = Session()
    await _add(session, host, "SIN(x)")
    entry = session.entries[0]
    placed = host.plot(
        plots.Add(
            worksheet=id(session),
            node=entry.node,
            context=session.context,
            kind=PlotKind.CURVE,
            label="#1",
            text="SIN(x)",
            options=plots.Options(variables=("x",)),
        )
    )
    # The reply says the curve was replaced, which the acknowledgement message uses.
    assert placed == plots.Placed(1, replaced=True)
    assert len(host.describe()[0].plots) == 1


async def test_a_new_window_takes_the_next_number_and_becomes_current(host):
    session = Session()
    assert await _add(session, host, "SIN(x)") == 1
    assert await _add(session, host, "COS(x)", window=plots.WindowKind.TWO_D) == 2
    described = host.describe()
    assert [window.number for window in described] == [1, 2]
    assert [window.current for window in described] == [False, True]
    assert described[0].title == "SIN(x) - Rederive plot"
    assert described[1].title == "COS(x) - Rederive plot (current)"
    # The next plot lands in the active window, which is the newest one.
    assert await _add(session, host, "TAN(x)") == 2


def test_a_family_becomes_one_curve_per_element(host):
    session = Session()
    entry = session.author("[x, x^2, x^3]")
    host.plot(
        plots.Add(
            worksheet=id(session),
            node=entry.node,
            context=session.context,
            kind=PlotKind.FAMILY,
            label="#1",
            text="[x, x^2, x^3]",
            options=plots.Options(variables=("x",), texts=("x", "x^2", "x^3")),
        )
    )
    window = host.describe()[0]
    assert [plot.label for plot in window.plots] == ["#1.1", "#1.2", "#1.3"]
    assert [plot.text for plot in window.plots] == ["x", "x^2", "x^3"]


async def test_one_window_takes_every_two_dimensional_kind(host):
    # A parametric pair, a rose, points, a contour and a shaded region all share one
    # window and legend. One test, because each test costs a process start.
    session = Session()
    await _add(session, host, "[SIN(t), COS(t)]", options=plots.Options(variables=("t",)))
    await _add(session, host, "[[1, 2], [3, 4]]")
    await _add(session, host, "x^2 + y^2 = 4")
    await _add(session, host, "y < x^2")
    # Polar coordinates are a window's, so a request of polar kind lands in a
    # Cartesian window as a curve.
    await _add(
        session,
        host,
        "2*COS(3*t)",
        kind=PlotKind.POLAR,
        options=plots.Options(variables=("t",)),
    )
    window = host.describe()[0]
    assert [plot.kind for plot in window.plots] == [
        PlotKind.PARAMETRIC,
        PlotKind.DATA,
        PlotKind.IMPLICIT,
        PlotKind.REGION,
        PlotKind.CURVE,
    ]
    assert not [plot.label for plot in window.plots if plot.hidden]


async def test_plot_3d_opens_a_solid_window_and_the_active_window_decides(host):
    # Curves and surfaces never share a window. The active window takes the next plot
    # of either kind, read as it reads it. One test, because each test costs a process
    # start.
    session = Session()
    assert await _add(session, host, "SIN(x)") == 1
    assert await host.open(plots.WindowKind.THREE_D) == plots.Placed(2)
    assert await _add(session, host, "x^2 - y^2") == 2
    flat, solid = host.describe()
    assert (flat.kind, solid.kind) == (
        plots.WindowKind.TWO_D,
        plots.WindowKind.THREE_D,
    )
    assert solid.title == "x^2 - y^2 - Rederive 3D plot (current)"
    assert flat.title == "SIN(x) - Rederive plot"
    assert [plot.kind for plot in solid.plots] == [PlotKind.SURFACE]
    # The window reports its domain, here the default.
    assert solid.xrange == (-5.0, 5.0)
    assert solid.yrange == (-5.0, 5.0)
    assert await _add(session, host, "SIN(x*y)") == 2
    # In the 3D window, `COS(x)` is the surface `z = COS(x)`.
    assert await _add(session, host, "COS(x)") == 2
    assert [plot.kind for plot in host.describe()[1].plots] == [PlotKind.SURFACE] * 3


def test_a_vector_of_surfaces_becomes_one_surface_per_element(host):
    session = Session()
    entry = session.author("[x + y, x - y]")
    host.plot(
        plots.Add(
            worksheet=id(session),
            node=entry.node,
            context=session.context,
            kind=PlotKind.SURFACES,
            label="#1",
            text="[x + y, x - y]",
            options=plots.Options(variables=("x", "y"), texts=("x + y", "x - y")),
        )
    )
    window = host.describe()[0]
    assert [plot.label for plot in window.plots] == ["#1.1", "#1.2"]
    assert [plot.text for plot in window.plots] == ["x + y", "x - y"]
    assert [plot.kind for plot in window.plots] == [PlotKind.SURFACE] * 2


async def test_a_curve_that_will_not_evaluate_reports_itself(host):
    session = Session()
    # A window with nothing to draw in reports over the pipe instead; the event is
    # the only sign.
    await _add(session, host, "SIN(x)")
    assert host.describe()[0].plots[0].label == "#1"


async def test_the_host_is_started_once_and_stopped_when_it_is_asked_to(host):
    session = Session()
    await _add(session, host, "SIN(x)")
    await _add(session, host, "COS(x)")
    assert host.starts == 1
    assert host.running
    host.shutdown()
    assert not host.running


def test_describing_with_no_host_answers_nothing_without_starting_one():
    from rederive.plot import proxy as proxy_module

    proxy = proxy_module.PlotProxy()
    assert proxy.describe() == ()
    assert proxy.starts == 0


async def test_letting_a_demonstration_go_is_waited_for_off_the_loop(monkeypatch):
    """Waits for the host must not block the app's loop.

    A key pressed in the plot window can end a demonstration. The key arrives on the
    proxy's reader thread, which hands it to the loop and waits for it to be taken, so
    blocking the loop on the host's reply deadlocks until the reply timeout, after which
    a live host is declared dead.
    """
    from rederive.plot import proxy as proxy_module

    proxy = proxy_module.PlotProxy()
    holding = threading.Event()
    monkeypatch.setattr(type(proxy), "running", property(lambda self: True))
    monkeypatch.setattr(proxy, "_ask", lambda request: holding.wait(5.0))
    letting_go = asyncio.create_task(proxy.release())
    # The loop must keep turning while the host is awaited.
    await asyncio.sleep(0)
    assert not letting_go.done()
    holding.set()
    await letting_go


async def test_letting_go_with_no_host_says_nothing_and_starts_none():
    from rederive.plot import proxy as proxy_module

    proxy = proxy_module.PlotProxy()
    await proxy.release()
    assert proxy.starts == 0


def test_a_host_that_will_not_start_reports_its_own_words(monkeypatch):
    # A toolkit that can't load on this machine or a display Qt can't open are the usual
    # start failures, and their messages must be shown, not reported as a process
    # death. Nothing is spawned; this tests how the proxy handles the handshake reply.
    from rederive.plot import proxy as proxy_module

    proxy = proxy_module.PlotProxy()

    def refusing():
        proxy._replies[plots.READY] = plots.Refused("no libGL.so.1 to load")

    monkeypatch.setattr(proxy, "_spawn", refusing)
    with pytest.raises(PlotError) as refused:
        proxy.plot(
            plots.Add(
                worksheet=0,
                node=parsed("SIN(x)"),
                context=Context(),
                kind=PlotKind.CURVE,
            )
        )
    assert str(refused.value) == "no libGL.so.1 to load"


async def test_a_host_takes_the_preferences_before_the_plot_that_follows(host):
    """A preference request over a real pipe, followed by a plot that still lands.

    `Describe` reports a window's contents, not how they were drawn, so this only
    tests the round trip: the host accepts the request and the next plot still lands
    where expected.
    """
    session = Session()
    host.prefer(plots.Prefer(grid=16, connected=True, point_size=9))
    assert await _add(session, host, "SIN(x)") == 1
    assert [plot.label for plot in host.describe()[0].plots] == ["#1"]


# -- the windows' own fields ----------------------------------------------------
#
# The 2D range fields and 3D domain fields are tested in-process and offscreen, with
# sampling run on the calling thread. This tests the wiring from typed expression to
# re-sampled plot; the host tests above already cover the pipe.


class InlineSession:
    """A plot session that runs each sampling job before `sample` returns."""

    def __init__(self):
        #: Points windows have sent to the worksheet, as (worksheet, text) pairs.
        self.authored = []
        #: Sticky preference values windows have sent back, merged.
        self.adjustments = {}
        #: One entry per key a window sent back while a demonstration waited in it. The
        #: key itself doesn't matter.
        self.steps = []

    def sample(self, key, work, done, report=None):
        try:
            answer = work(lambda *arguments: None)
        except Exception as error:
            answer = error
        done(answer)

    def trouble(self, window, label, message):
        pass

    def touched(self, number):
        pass

    def extra_sliders(self, number, change, first):
        return frozenset()

    def closed(self, number):
        pass

    def author(self, worksheet, text):
        self.authored.append((worksheet, text))

    def stepped(self):
        self.steps.append(None)

    def adjusted(self, **values):
        self.adjustments.update(values)


class QueuedSession(InlineSession):
    """A session that queues each job until the test runs it, as a thread would.

    This shows that a window submitted an evaluation rather than doing it inline,
    which `InlineSession` can't distinguish.
    """

    def __init__(self):
        super().__init__()
        #: Submitted jobs not yet run, as (key, work, done) triples.
        self.jobs = []

    def sample(self, key, work, done, report=None):
        self.jobs.append((key, work, done))

    def run(self):
        """Run the jobs queued so far, leaving anything they queue for later."""
        queued, self.jobs = self.jobs, []
        for _key, work, done in queued:
            try:
                answer = work(lambda *arguments: None)
            except Exception as error:
                answer = error
            done(answer)


@pytest.fixture(scope="module")
def qt(offscreen):
    """An offscreen Qt application in this process, skipping if Qt is unavailable."""
    if not _toolkit():
        pytest.skip("pyqtgraph and PySide6 are not installed")
    import pyqtgraph as pg

    return pg.mkQApp()


@pytest.fixture
def flat(qt):
    from rederive.plot.qt.window2d import Window2D

    window = Window2D(1, InlineSession())
    yield window
    window.close()


def _plot(text, kind, variables, label="#1"):
    return Plot(
        worksheet=1,
        label=label,
        text=text,
        kind=kind,
        node=parsed(text),
        context=Context(),
        options=plots.Options(variables=variables),
        state=ParseState(),
    )


def test_a_demonstrations_picture_stands_over_the_program_until_it_is_let_go(flat, qt):
    """A demonstration's window stays on top of the program, which fills the screen."""
    from pyqtgraph.Qt import QtCore

    on_top = QtCore.Qt.WindowType.WindowStaysOnTopHint
    flat.present(demonstrating=True)
    assert flat.windowFlags() & on_top
    # A second step reuses the same window.
    flat.present(demonstrating=True)
    assert flat.windowFlags() & on_top
    flat.release()
    assert not flat.windowFlags() & on_top and flat.isVisible()
    # A window nothing is waiting on is left as it is.
    flat.release(finished=True)
    assert flat.isVisible()


def test_a_gallery_that_ran_out_closes_the_window_it_was_shown_in(flat, qt):
    """The window belonged to the demonstration, not to a user's plot."""
    flat.present(demonstrating=True)
    flat.release(finished=True)
    assert not flat.isVisible()


def _typed(key):
    from pyqtgraph.Qt import QtCore, QtGui

    return QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier
    )


def test_a_key_this_window_has_no_use_for_goes_back_to_the_program(flat, qt):
    """Keys the window doesn't use are forwarded to the program.

    The desktop focuses the new window regardless, so the user often presses the
    message line's key there. Unused keys like Space and Enter are sent back rather
    than dropped.
    """
    from pyqtgraph.Qt import QtCore

    flat.present(demonstrating=True)
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Space))
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Return))
    assert flat.session.steps == [None, None]
    # Without a waiting demonstration there's nothing to forward to.
    flat.release()
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Space))
    assert flat.session.steps == [None, None]


@pytest.mark.parametrize("kind", ["flat", "deep"])
def test_a_modifier_pressed_alone_does_not_step_a_demonstration(kind, request, qt):
    """Shift or Alt on the way to another key isn't the "any key" that continues."""
    from pyqtgraph.Qt import QtCore

    window = request.getfixturevalue(kind)
    window.present(demonstrating=True)
    keys = QtCore.Qt.Key
    for key in (
        keys.Key_Shift,
        keys.Key_Control,
        keys.Key_Alt,
        keys.Key_AltGr,
        keys.Key_Meta,
        keys.Key_Super_L,
        keys.Key_CapsLock,
        keys.Key_NumLock,
    ):
        window.keyPressEvent(_typed(key))
        assert window.session.steps == [], key
    window.keyPressEvent(_typed(keys.Key_Space))
    assert window.session.steps == [None]


def test_the_windows_own_keys_stay_the_windows_during_a_demonstration(flat, qt):
    """A gallery can be traced and panned while it runs."""
    from pyqtgraph.Qt import QtCore

    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.present(demonstrating=True)
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_T))
    assert flat._tracing is not None
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Left))
    assert flat.session.steps == []


def test_escape_in_a_plot_window_closes_the_picture(flat, qt):
    """Esc closes the window but not the demonstration, which the program's Esc stops.

    While tracing, the first Esc removes the marker and the second closes the window.
    """
    from pyqtgraph.Qt import QtCore

    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.present(demonstrating=True)
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_T))
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Escape))
    assert flat._tracing is None and flat.isVisible()
    flat.keyPressEvent(_typed(QtCore.Qt.Key.Key_Escape))
    assert not flat.isVisible()
    assert flat.session.steps == []


def test_a_plot_of_ones_own_stays_among_the_other_windows(flat, qt):
    flat.present()
    from pyqtgraph.Qt import QtCore

    assert not flat.windowFlags() & QtCore.Qt.WindowType.WindowStaysOnTopHint


def test_a_parametric_plot_draws_at_once_over_one_turn(flat):
    plot = _plot("[SIN(t), COS(t)]", PlotKind.PARAMETRIC, ("t",))
    plot = flat.add(plot)
    # It draws without any prompt.
    assert plot.trange == pytest.approx((-np.pi, np.pi))
    assert np.isfinite(plot.ys).any()
    # The toolbar shows the range, labeled with the parameter.
    assert not any(widget.isHidden() for widget in flat._range_widgets)
    assert flat.range_name.text().strip() == "Parameter t ▾"
    assert (flat.range_low.text(), flat.range_high.text()) == ("-π", "π")


def test_the_range_fields_read_expressions_and_resample_the_plot(flat):
    plot = _plot("[SIN(t), COS(t)]", PlotKind.PARAMETRIC, ("t",))
    plot = flat.add(plot)
    flat.range_low.setText("0")
    flat.range_high.setText("2π")
    flat._range_edited()
    assert plot.trange == pytest.approx((0.0, 2 * np.pi))
    assert plot.bounds is None
    assert float(plot.ts[0]) == pytest.approx(0.0)
    # Text that doesn't parse reverts to the displayed range.
    flat.range_high.setText("2*")
    flat._range_edited()
    assert flat.range_high.text() == "2π"
    assert plot.trange == pytest.approx((0.0, 2 * np.pi))
    # So does a bound that parses but isn't a number.
    flat.range_low.setText("1/0")
    flat._range_edited()
    assert plot.trange == pytest.approx((0.0, 2 * np.pi))


def test_a_parametric_plot_in_degree_mode_draws_over_one_turn_of_degrees(flat):
    from dataclasses import replace

    from rederive.engine.context import Angle

    plot = _plot("[SIN(t), COS(t)]", PlotKind.PARAMETRIC, ("t",))
    plot = flat.add(replace(plot, context=Context(angle=Angle.DEGREE)))
    assert plot.trange == (-180.0, 180.0)
    assert (flat.range_low.text(), flat.range_high.text()) == ("-180", "180")


def test_a_window_of_functions_offers_no_range_fields(flat):
    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    assert all(widget.isHidden() for widget in flat._range_widgets)


def test_the_polar_toggle_rereads_curves_and_restores_them(flat):
    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    flat.polar_toggle.trigger()
    # The curve is now r = f(θ) over one full turn (the x-range is not a θ range),
    # with the range fields labeled θ and the readout in polar coordinates.
    assert plot.kind is PlotKind.POLAR
    assert plot.trange == pytest.approx((-np.pi, np.pi))
    assert np.isfinite(plot.ys).any()
    assert float(np.nanmax(np.abs(plot.xs))) < 1.5
    assert flat.range_name.text().strip() == "θ:"
    assert "r:" in flat._readout(1.0, 0.0)
    # Toggling back restores the cartesian curve, sampled over the view.
    flat.polar_toggle.trigger()
    assert plot.kind is PlotKind.CURVE
    assert float(plot.xs.min()) < -4 and float(plot.xs.max()) > 4
    assert all(widget.isHidden() for widget in flat._range_widgets)
    assert "r:" not in flat._readout(1.0, 0.0)


def _radii(plot):
    """The distances from the origin of a plot's drawn points."""
    real = np.isfinite(plot.xs) & np.isfinite(plot.ys)
    return np.hypot(plot.xs[real], plot.ys[real])


def test_the_toggle_reads_every_kind_in_polar_coordinates_and_back(flat):
    # Each kind is drawn in the window's coordinates, however it is written: the
    # pair [t, t] is a spiral, the points are [r, θ], and `x = 1`, a vertical line in
    # Cartesian coordinates, is the unit circle.
    line = flat.add(_plot("x = 1", PlotKind.IMPLICIT, ("x",)))
    pair = flat.add(_plot("[t, t]", PlotKind.PARAMETRIC, ("t",), label="#2"))
    points = flat.add(_plot("[[1, 0], [2, π/2]]", PlotKind.DATA, (), label="#3"))
    contour = flat.add(_plot("y - SIN(x) = 0", PlotKind.IMPLICIT, ("x", "y"), "#4"))
    flat.polar_toggle.trigger()
    assert line.kind is PlotKind.POLAR
    assert np.allclose(_radii(line), 1.0)
    assert pair.kind is PlotKind.PARAMETRIC
    assert float(_radii(pair).max()) == pytest.approx(np.pi)
    assert points.xs == pytest.approx([1.0, 0.0], abs=1e-9)
    assert points.ys == pytest.approx([0.0, 2.0], abs=1e-9)
    # `y - SIN(x) = 0` is the circle `r = SIN(θ)`, of radius 1/2 about (0, 1/2).
    assert contour.kind is PlotKind.IMPLICIT
    real = np.isfinite(contour.xs)
    above = np.hypot(contour.xs[real], contour.ys[real] - 0.5)
    assert above.size and np.allclose(above, 0.5, atol=0.05)
    # And back again.
    flat.polar_toggle.trigger()
    assert line.kind is PlotKind.IMPLICIT
    assert np.allclose(line.xs[np.isfinite(line.xs)], 1.0, atol=0.05)
    assert points.xs == pytest.approx([1.0, 2.0])
    assert float(np.nanmax(pair.xs)) == pytest.approx(np.pi)
    assert np.allclose(pair.xs[np.isfinite(pair.xs)], pair.ys[np.isfinite(pair.ys)])


def test_an_implicit_curve_is_drawn_where_its_solutions_are(flat):
    # Marching squares interpolates linearly, so a line is exact, whatever the grid.
    line = flat.add(_plot("y = x/2 + 1", PlotKind.IMPLICIT, ("x", "y")))
    real = np.isfinite(line.xs)
    assert real.any()
    assert np.allclose(line.ys[real], line.xs[real] / 2 + 1, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("text", "square", "root"),
    [
        ("SQRT(x) = y", lambda x, y: x, lambda x, y: y),
        ("SQRT(-x) = y", lambda x, y: -x, lambda x, y: y),
        ("SQRT(y) = x", lambda x, y: y, lambda x, y: x),
        ("SQRT(-y) = x", lambda x, y: -y, lambda x, y: x),
    ],
)
def test_an_implicit_curve_has_no_wall_along_the_edge_of_its_domain(
    flat, text, square, root
):
    # The difference of the sides is real on one side of an axis only, and the curve
    # ends at the origin. The axis is not part of it.
    plot = flat.add(_plot(text, PlotKind.IMPLICIT, ("x", "y")))
    real = np.isfinite(plot.xs)
    squares = square(plot.xs[real], plot.ys[real])
    roots = root(plot.xs[real], plot.ys[real])
    assert real.any()
    assert float(roots.min()) >= 0.0
    assert np.allclose(roots**2, squares, rtol=0, atol=0.02)


def test_an_angle_is_read_in_polar_coordinates_as_a_function_of_r(flat):
    flat.polar_toggle.trigger()
    plot = flat.add(_plot("θ = π/2", PlotKind.IMPLICIT, ("θ",)))
    # The vertical line through the origin, traced along r.
    assert plot.kind is PlotKind.POLAR
    assert flat.range_name.text().strip() == "r:"
    assert np.allclose(plot.xs[np.isfinite(plot.xs)], 0.0, atol=1e-9)
    flat.trace()
    assert "r = 0.000000   θ = 1.570796" in flat.status.text()


def test_a_traced_circle_read_back_as_a_line_is_traced_no_more(flat):
    # In polar coordinates `x = 1` is a curve to trace; in Cartesian ones it is an
    # implicit curve, which can't be.
    flat.polar_toggle.trigger()
    flat.add(_plot("x = 1", PlotKind.IMPLICIT, ("x",)))
    flat.trace()
    assert flat._tracing is not None
    flat.polar_toggle.trigger()
    assert flat._tracing is None


def test_a_region_in_polar_coordinates_is_shaded_where_r_is_not_negative(flat):
    flat.polar_toggle.trigger()
    plot = flat.add(_plot("r < 2", PlotKind.REGION, ("r",)))
    xs, ys, inside = plot.grid
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    assert np.array_equal(inside, np.hypot(grid_x, grid_y) < 2)


def test_a_curve_added_to_a_polar_window_is_read_polar_from_the_start(flat):
    flat.polar_toggle.trigger()
    plot = _plot("2*COS(3*t)", PlotKind.CURVE, ("t",))
    plot = flat.add(plot)
    assert plot.kind is PlotKind.POLAR
    assert plot.trange == pytest.approx((-np.pi, np.pi))
    assert flat.range_name.text().strip() == "θ:"
    # So is a line, which is the circle of its radius.
    line = flat.add(_plot("y = 3", PlotKind.IMPLICIT, ("y",), label="#2"))
    assert line.kind is PlotKind.POLAR
    assert np.allclose(_radii(line), 3.0)


def test_the_polar_toggle_explains_nothing(flat):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    before = flat.status.text()
    flat.polar_toggle.trigger()
    flat.polar_toggle.trigger()
    assert flat.status.text() == before


def test_the_range_fields_adjust_a_reread_curve_like_a_born_polar_one(flat):
    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    flat.polar_toggle.trigger()
    flat.range_low.setText("0")
    flat.range_high.setText("2π")
    flat._range_edited()
    assert plot.trange == pytest.approx((0.0, 2 * np.pi))
    # The adjusted range belonged to that polar reading; toggling again returns to one
    # full turn.
    flat.polar_toggle.trigger()
    flat.polar_toggle.trigger()
    assert plot.trange == pytest.approx((-np.pi, np.pi))


def test_a_polar_window_is_ruled_by_rings_instead_of_lines(flat):
    # Polar shows rings instead of grid lines, and the Grid toggle controls whichever
    # applies, as in the page's pane.
    assert flat.item.ctrl.xGridCheck.isChecked()
    assert not flat.rings.isVisible()
    flat.polar_toggle.trigger()
    assert not flat.item.ctrl.xGridCheck.isChecked()
    assert flat.rings.isVisible()
    flat.toggle_grid()
    assert not flat.rings.isVisible()
    # A gridless window stays gridless after leaving polar: the toggle belongs to the
    # window, not the mode.
    flat.polar_toggle.trigger()
    assert not flat.item.ctrl.xGridCheck.isChecked()
    flat.toggle_grid()
    assert flat.item.ctrl.xGridCheck.isChecked()
    assert not flat.rings.isVisible()


def test_the_rings_stand_at_numbers_a_reader_can_add_up(qt):
    from rederive.plot.qt.window2d import _ruled

    # About five rings to the view's edge, spaced at 1, 2 or 5 times a power of ten. A
    # view of zero extent gets no rings.
    assert [_ruled(reach) for reach in (5.0, 10.0, 47.0, 0.5)] == [1.0, 2.0, 10.0, 0.1]
    assert _ruled(0.0) == 0.0


def test_the_clear_button_empties_its_own_window(flat):
    # The toolbar's Clear acts on its own window, and the range fields disappear with
    # the parametric plot that owned them.
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.add(_plot("[SIN(t), COS(t)]", PlotKind.PARAMETRIC, ("t",), label="#2"))
    assert not any(widget.isHidden() for widget in flat._range_widgets)
    flat.clear_action.trigger()
    assert flat.plots == []
    assert all(widget.isHidden() for widget in flat._range_widgets)
    assert flat.item.getAxis("bottom").labelText == ""


def test_the_delete_key_clears_the_window_it_is_pressed_in(flat):
    from pyqtgraph.Qt import QtCore, QtGui

    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Delete,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )
    assert flat.plots == []


def _pressed_return(window):
    from pyqtgraph.Qt import QtCore, QtGui

    window.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Return,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )


@pytest.mark.parametrize("remove", [False, True])
def test_a_trace_cannot_move_to_the_next_row_by_accident(flat, remove):
    from pyqtgraph.Qt import QtCore

    first = flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.add(_plot("COS(x)", PlotKind.CURVE, ("x",), "#2"))
    flat.trace()
    assert flat.traced == (0, 0)
    if remove:
        flat.remove(first)
    else:
        flat._legend_clicked(0, QtCore.Qt.MouseButton.LeftButton)
    _pressed_return(flat)
    assert flat.session.authored == []
    assert flat.traced is flat._active is None
    assert not flat.marker.isVisible()


def test_a_hidden_curve_is_omitted_from_the_export(flat, tmp_path):
    from pyqtgraph.Qt import QtCore

    flat.show()
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.add(_plot("COS(x)", PlotKind.CURVE, ("x",), "#2"))
    flat._legend_clicked(1, QtCore.Qt.MouseButton.LeftButton)
    flat.trace()
    name = tmp_path / "curves.svg"
    flat._draw_svg(str(name))
    svg = name.read_text()
    assert "SIN(x)" in svg and "COS(x)" not in svg
    assert flat.chip.isVisible()


def test_the_polar_key_operates_the_visible_toggle(flat):
    from pyqtgraph.Qt import QtCore

    for polar in (True, False):
        _pressed(flat, QtCore.Qt.Key.Key_P)
        assert flat.polar is polar and flat.polar_toggle.isChecked() is polar


def test_a_rectangle_releases_the_lock_and_has_no_padding(flat, qt):
    from pyqtgraph.Qt import QtCore

    flat.show()
    qt.processEvents()
    canvas = flat.canvas
    button = QtCore.Qt.MouseButton.RightButton
    a = canvas.mapViewToScene(QtCore.QPointF(-3, 1))
    b = canvas.mapViewToScene(QtCore.QPointF(3, -1))

    class Drag:
        def button(self):
            return button

        def buttonDownPos(self, which):
            return canvas.mapFromScene(a)

        def pos(self):
            return canvas.mapFromScene(b)

        def isFinish(self):
            return True

        def accept(self):
            pass

    canvas.mouseDragEvent(Drag())
    assert not flat.equal.isChecked()
    assert np.allclose(flat._where(), [(-3, 3), (-1, 1)])


def test_fitting_empty_samples_leaves_the_view_alone():
    framing = actions.Framing()
    here = view.home_range(100, 100)
    assert framing.everything(here, None).ranges is None
    assert framing.default and framing.equal
    fitted = framing.everything(here, ((10, 10), (2, 2)))
    assert fitted.ranges == ((9.5, 10.5), (1.5, 2.5))


def test_ctrl_wheel_preserves_height_after_recentering(flat, qt):
    from pyqtgraph.Qt import QtCore

    flat.show()
    qt.processEvents()
    canvas = flat.canvas
    before = np.ptp(flat._where(), axis=1)

    class Wheel:
        def modifiers(self):
            return QtCore.Qt.KeyboardModifier.ControlModifier

        def delta(self):
            return 120

        def pos(self):
            return QtCore.QPointF(canvas.width() / 2, canvas.height() / 2)

        def accept(self):
            pass

    canvas.wheelEvent(Wheel())
    flat.center_on(QtCore.QPointF(1, 2))
    after = np.ptp(flat._where(), axis=1)
    assert not flat.equal.isChecked()
    assert after[0] < before[0] and after[1] == pytest.approx(before[1])


def test_enter_while_tracing_sends_the_refined_point_home(flat):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    # Without a trace marker, Enter sends nothing.
    _pressed_return(flat)
    assert flat.session.authored == []
    flat.trace()
    # Tab snaps to the next feature right of center (the maximum at π/2), refined on
    # the closure, and Enter sends it to the worksheet.
    flat.snap(False)
    _pressed_return(flat)
    assert flat.session.authored == [(1, "[1.570796, 1.000000]")]
    # The status line confirms it.
    assert flat.status.text() == "Sent [1.570796, 1.000000] to the worksheet"


def test_the_feature_scan_is_asked_for_rather_than_done_on_the_qt_thread(qt):
    from rederive.plot.qt.window2d import Window2D

    # The scan evaluates the closure, so like all evaluation it goes to the sampler,
    # and Tab on a dense curve can't freeze the window.
    session = QueuedSession()
    window = Window2D(1, session)
    try:
        window.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
        session.run()  # the sampling the curve arrived asking for
        window.trace()
        window.snap(False)
        # Nothing is scanned yet: the job is queued under its own key, and the marker
        # hasn't moved.
        keys = [key for key, _work, _done in session.jobs]
        assert [key[:2] for key in keys] == [(1, "features")]
        assert window.plots[0].features is None
        assert "x = 0.000000" in window.status.text()
        # Once the job runs, the marker moves to the maximum at π/2, refined on the
        # closure rather than read off a sample.
        session.run()
        assert window.plots[0].features
        assert window.status.text().endswith("maximum at x = 1.570796")
    finally:
        window.close()


def test_a_scan_follows_the_marker_and_rechecks_other_curves(flat):
    sine = flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    cosine = flat.add(_plot("COS(x)", PlotKind.CURVE, ("x",), "#2"))
    flat.session = session = QueuedSession()
    flat.trace()
    # The other sampling arrives while Tab is waiting, changing the crossings.
    flat._start(cosine)
    flat.snap(False)
    flat._trace_to(0.9)
    session.run()
    assert sine.features is None
    assert len(session.jobs) == 1
    # Moving past the maximum while the new scan runs should land on the root.
    flat._trace_to(2.0)
    session.run()
    assert sine.features
    assert flat.traced[0] == pytest.approx(np.pi)


def test_a_scan_cannot_follow_a_switch_away_and_back(flat):
    sine = flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.add(_plot("COS(x)", PlotKind.CURVE, ("x",), "#2"))
    flat.session = session = QueuedSession()
    flat.trace()
    flat.snap(False)
    flat._trace_curve(1)
    flat._trace_curve(-1)
    session.run()
    assert sine.features is None
    assert flat.traced == (0, 0)


def test_a_feature_scan_answering_after_a_re_sample_is_dropped(qt):
    from rederive.plot.qt.window2d import Window2D

    # The answer refers to the samples it was computed over, so a view that has since
    # changed discards it.
    session = QueuedSession()
    window = Window2D(1, session)
    try:
        window.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
        session.run()
        window.trace()
        window.snap(False)
        # Re-sample while the scan is queued, as a drag would.
        window.resample()
        session.run()
        assert window.plots[0].features is None
        assert "maximum" not in window.status.text()
    finally:
        window.close()


def test_the_point_sent_home_is_the_text_ctrl_c_copies(flat, qt):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.trace()
    flat.snap(False)
    flat.copy_image()
    copied = qt.clipboard().text()
    flat.send_home()
    assert copied.startswith("[")
    assert flat.session.authored == [(1, copied)]


def test_the_title_tracks_the_plot_list(flat):
    # The title follows every change to the plot list: add, replace, remove, clear.
    assert flat.windowTitle() == "Rederive plot"
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    assert flat.windowTitle() == "SIN(x) - Rederive plot"
    flat.add(_plot("COS(x)", PlotKind.CURVE, ("x",), label="#2"))
    assert flat.windowTitle() == "SIN(x), COS(x) - Rederive plot"
    # Re-plotting a label replaces its curve, and the title shows the new text.
    flat.add(_plot("x^2 - 3", PlotKind.CURVE, ("x",)))
    assert flat.windowTitle() == "COS(x), x^2 - 3 - Rederive plot"
    flat.remove(flat.plots[0])
    assert flat.windowTitle() == "x^2 - 3 - Rederive plot"
    flat.clear_action.trigger()
    assert flat.windowTitle() == "Rederive plot"


def test_a_data_plots_toggles_hand_the_sticky_values_back(flat):
    # Per section 7, the right-click controls write back, so the next data plot
    # arrives with these settings.
    plot = _plot("[[1, 2], [3, 4]]", PlotKind.DATA, ())
    plot = flat.add(plot)
    flat._pointed = plot
    flat._toggle_connected()
    assert flat.session.adjustments == {"connected": True}
    flat._set_point_size(8.0)
    assert flat.session.adjustments == {"connected": True, "point_size": 8.0}
    flat._toggle_connected()
    assert flat.session.adjustments["connected"] is False


def test_the_framing_lock_hands_nothing_back(flat):
    # Equal scales is deliberately not sticky: a one-off framing choice must not become
    # the default for the next plot.
    flat.equal.trigger()
    assert not flat.equal.isChecked()
    assert flat.session.adjustments == {}


def test_the_axis_label_follows_the_polar_mode(flat):
    # In polar mode the horizontal axis is not θ, so it must not be labeled with the
    # parameter.
    plot = _plot("SIN(t)", PlotKind.CURVE, ("t",))
    plot = flat.add(plot)
    axis = flat.item.getAxis("bottom")
    assert axis.labelText == "t"
    flat.polar_toggle.trigger()
    assert axis.labelText == ""
    flat.polar_toggle.trigger()
    assert axis.labelText == "t"


# -- the stroke weight: curves out-weigh the furniture ---------------------------


def test_a_curve_out_weighs_the_axes_and_the_grid(flat):
    from rederive.plot.qt.window2d import CURVE_WIDTH

    plot = _plot("2*x + 3", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    pen = plot.item.opts["pen"]
    # Two logical pixels, scaled by screen density, and cosmetic so zooming doesn't
    # change the stroke width.
    assert pen.widthF() == CURVE_WIDTH * flat.devicePixelRatioF()
    assert pen.isCosmetic()
    # The axes stay hairlines, thinner than the curve.
    for line in flat.axes:
        assert line.pen.widthF() == 1.0
    # The legend swatch matches the curve's weight and color.
    assert flat.legend.entries == ((plot.named, plot.color, False),)


def test_a_data_plots_line_takes_the_weight_and_its_points_do_not(flat):
    from rederive.plot.qt.window2d import CURVE_WIDTH

    plot = _plot("[[1, 2], [3, 4]]", PlotKind.DATA, ())
    plot = flat.add(plot)
    flat._pointed = plot
    flat._toggle_connected()
    pen = plot.item.opts["pen"]
    assert pen.widthF() == CURVE_WIDTH * flat.devicePixelRatioF()
    assert pen.isCosmetic()
    # Point size is a separate setting: the symbol outline stays at 1, so a thicker
    # line doesn't thicken the points.
    assert plot.item.opts["symbolPen"].widthF() == 1.0


def test_the_export_pens_carry_the_same_weight(flat):
    from rederive.plot.qt.window2d import CURVE_WIDTH, _on_paper

    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    with _on_paper(flat):
        # Exporters render without high-DPI scaling, so export pens use the plain
        # constant, matching a 1x screen.
        pen = plot.item.opts["pen"]
        assert pen.widthF() == CURVE_WIDTH
        assert pen.isCosmetic()
    assert plot.item.opts["pen"].widthF() == CURVE_WIDTH * flat.devicePixelRatioF()


# -- one spelling of a control --------------------------------------------------
#
# Each window's controls (labels, order, keys) are one table in `plot.controls`, and a
# menu's current state is that table evaluated against a window snapshot. Neither needs
# a display, so menus can be tested without a toolkit, and backends take all their
# wording from the table.


def test_a_menu_is_described_off_a_snapshot_and_needs_no_window():
    # The full 2D menu for a click over nothing, so it has no item-specific tail.
    assert offered(controls.Flat()) == [
        ("Variables...", ""),
        ("Set range...", ""),
        ("View all", "A"),
        ("Home framing", "Home"),
        ("Back", "Backspace"),
        ("Trace", "T"),
        ("Grid", "G"),
        ("Legend", "L"),
        ("Copy image", "Ctrl+C"),
        ("Export...", "Ctrl+S"),
        ("Clear", "Del"),
        ("Close", "Q"),
    ]
    # The 3D menu lists every control with an entry, the toolbar's included, so it is
    # where all of them can be found. What is shown around the surfaces is a submenu.
    assert offered(controls.Solid()) == [
        ("Variables...", ""),
        ("Home view", "Home"),
        ("Face the xy plane", "1"),
        ("Face the xz plane", "2"),
        ("Face the yz plane", "3"),
        ("Rotate", "R"),
        ("View all", "A"),
        ("Double the box", "-"),
        ("Halve the box", "+"),
        ("Camera...", "C"),
        ("Grid...", "G"),
        ("Mesh", "M"),
        ("Show", ""),
        ("Copy image", "Ctrl+C"),
        ("Export...", "Ctrl+S"),
        ("Remove", ""),
        ("Clear", "Del"),
        ("Close", "Q"),
    ]


def test_the_tail_of_a_menu_is_about_whatever_the_click_was_over():
    curve = controls.Pointed(named="#1: SIN(x)", kind=PlotKind.CURVE)
    points = controls.Pointed(named="#2", kind=PlotKind.DATA)
    # A curve only offers Remove; the two point options appear only for a data plot.
    tail = [label for label, _ in offered(controls.Flat(pointed=curve))[12:]]
    assert tail == ["Remove #1: SIN(x)"]
    tail = [label for label, _ in offered(controls.Flat(pointed=points))[12:]]
    assert tail == ["Remove #2", "Connect points", "Point size"]
    # The connect entry offers the opposite of the current state.
    connected = dataclasses.replace(points, connected=True)
    assert "Disconnect points" in [
        label for label, _ in offered(controls.Flat(pointed=connected))
    ]
    # The offered sizes are a fixed list.
    sizes = next(
        entry
        for entry in controls.menu(controls.Flat(pointed=points))
        if entry.name == "points.size"
    )
    assert [item.label for item in sizes.items] == ["3 px", "5 px", "8 px", "12 px"]


def test_the_ticks_of_a_menu_are_the_windows_and_not_the_menus():
    # Tracing and the grid can be changed outside the menu, so every check mark is
    # read off the snapshot.
    assert ticked(controls.Flat()) == ["Grid", "Legend"]
    assert ticked(controls.Flat(tracing=True, grid=False)) == ["Trace", "Legend"]
    assert ticked(controls.Solid()) == []
    assert ticked(controls.Solid(spinning=True, wired=True)) == ["Rotate", "Mesh"]


def test_the_show_submenu_holds_the_toggles_of_what_is_around_the_surfaces():
    def show(state, offers=None):
        entries = controls.menu(state, offers=offers)
        return next((entry for entry in entries if entry.name == "show"), None)

    # The four toggles, with their keys, ticked as the window stands.
    entry = show(controls.Solid(axes=False, legend=False))
    assert [(item.label, item.keys[0], item.checked) for item in entry.items] == [
        ("Box", "B", True),
        ("Axes", "O", False),
        ("Axis names", "X", True),
        ("Legend", "L", False),
    ]
    # A backend that offers only some of them gets those, and one that offers none of
    # them gets no submenu, since it is not a command itself.
    some = show(controls.Solid(), offers={"box", "legend"})
    assert [item.name for item in some.items] == ["box", "legend"]
    assert show(controls.Solid(), offers={"camera.home"}) is None


def test_the_remove_submenu_lists_what_a_3d_window_holds():
    entry = next(
        one
        for one in controls.menu(controls.Solid(surfaces=("#1: x*y", "#2: x+y")))
        if one.name == "surface.remove"
    )
    assert [item.label for item in entry.items] == ["#1: x*y", "#2: x+y"]
    # Each item's value is the surface's index in the window's list, which the backend
    # removes it by.
    assert [item.value for item in entry.items] == [0, 1]
    # In an empty window the submenu is disabled rather than omitted.
    empty = next(
        one for one in controls.menu(controls.Solid()) if one.name == "surface.remove"
    )
    assert empty.items == () and not empty.enabled


def test_a_legend_rows_menu_is_the_canvas_menus_own_words():
    # A separate menu, since half the canvas menu is about the view and a legend row
    # is about one plot, but with the canvas menu's wording so both read as the same
    # target.
    points = controls.Pointed(named="#2", kind=PlotKind.DATA, connected=True)
    card = controls.card(controls.Flat(pointed=points))
    assert [entry.label for entry in card] == ["Remove #2", "Disconnect points"]
    # A 3D row offers a per-surface override of the toolbar's wire toggle, labeled
    # with the opposite of the current state.
    solid = controls.Pointed(named="#1", kind=PlotKind.SURFACE, wire=True)
    card = controls.card(controls.Solid(pointed=solid))
    assert [entry.label for entry in card] == ["Draw solid", "Remove #1"]
    assert [entry.label for entry in controls.card(controls.Solid())] == []


def test_a_page_has_its_own_spelling_of_a_key_and_says_where_it_has_none():
    # Each binding has a desktop and a web spelling. Keys the browser reserves, like
    # Ctrl+W (close tab), are omitted from the web one.
    close = controls.control("close", controls.FLAT)
    assert (close.keys, close.web) == (("Q", "Ctrl+W"), ("q",))
    trace = controls.control("trace", controls.FLAT)
    assert (trace.keys, controls.keys(trace, page=True)) == (("T", "F3"), ("t", "F3"))
    assert [entry.keys for entry in controls.menu(controls.Flat(), page=True)][:5] == [
        (),
        (),
        ("a",),
        ("Home", "0", "h"),
        ("Backspace",),
    ]


# -- the windows' own menus -----------------------------------------------------
#
# Both windows show a right-click menu rendered from that table instead of pyqtgraph's,
# with each entry's key shown. These test that the menu is entirely ours, matches the
# description, that a key fires exactly once, and that keys typed into a toolbar field
# are text.


def _entries(menu):
    """A menu's entries as (text, shortcut) pairs, without separators."""
    return [
        (action.text(), action.shortcut().toString())
        for action in menu.actions()
        if not action.isSeparator()
    ]


def _entry(menu, text):
    """The menu entry with this text."""
    return next(action for action in menu.actions() if action.text() == text)


def _pressed(window, key, target=None):
    """Deliver a key press as the window would receive it."""
    from pyqtgraph.Qt import QtCore, QtTest

    QtTest.QTest.keyClick(target if target is not None else window, key)
    QtCore.QCoreApplication.processEvents()


def test_the_canvas_menu_is_the_windows_own_and_not_pyqtgraphs(flat):
    # Every entry is ours, in the agreed order, with its key. The item-specific tail
    # comes last.
    assert _entries(flat.menu) == [
        ("Variables...", ""),
        ("Set range...", ""),
        ("View all", "A"),
        ("Home framing", "Home"),
        ("Back", "Backspace"),
        ("Trace", "T"),
        ("Grid", "G"),
        ("Legend", "L"),
        ("Copy image", "Ctrl+C"),
        ("Export...", "Ctrl+S"),
        ("Clear", "Del"),
        ("Close", "Q"),
        ("Remove", ""),
        ("Connect points", ""),
        ("Point size", ""),
    ]
    # Nothing from pyqtgraph leaks in: the view box has no menu, and the plot item's
    # is disabled, which stops the scene from appending `Plot Options` and its own
    # `Export...`.
    assert flat.canvas.menu is None
    assert not flat.item.menuEnabled()
    words = {text for text, _ in _entries(flat.menu)}
    assert not words & {"Mouse Mode", "Plot Options", "X axis", "Y axis", "View All"}


def _shown(menu):
    """An opened menu's visible entries, as (text, checked) pairs."""
    return [
        (action.text(), action.isChecked())
        for action in menu.actions()
        if not action.isSeparator() and action.isVisible()
    ]


def test_the_menu_a_window_opens_is_the_description_rendered(flat):
    # The window provides a snapshot, `plot.controls` says what the menu should show,
    # and the menu shows exactly that.
    plot = flat.add(_plot("[[1, 2], [3, 4]]", PlotKind.DATA, ()))
    flat.toggle_grid()
    flat._pointed = plot
    flat.menu.aboutToShow.emit()
    described = [
        (entry.label, entry.checked) for entry in controls.menu(flat.snapshot())
    ]
    assert _shown(flat.menu) == described
    assert (f"Remove {plot.named}", False) in described
    # A click over nothing offers the same menu without the tail.
    flat._pointed = None
    flat.menu.aboutToShow.emit()
    assert _shown(flat.menu) == [
        (entry.label, entry.checked) for entry in controls.menu(flat.snapshot())
    ]


class _Click:
    """A fake right-click event, as the view box passes it to the menu."""

    def __init__(self, point):
        self._point = point

    def pos(self):
        return self._point

    def screenPos(self):
        return self._point


def test_a_right_click_raises_our_menu_whole(flat):
    from pyqtgraph.Qt import QtCore

    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    built = len(flat.menu.actions())
    flat.canvas.raiseContextMenu(_Click(QtCore.QPointF(0.0, 0.0)))
    try:
        assert flat.menu.isVisible()
        # Stock `raiseContextMenu` lets the scene append `Plot Options` and its own
        # `Export...`. Here the menu stays exactly as built.
        assert len(flat.menu.actions()) == built
        assert "Plot Options" not in {action.text() for action in flat.menu.actions()}
    finally:
        flat.menu.close()


def test_the_menus_keys_and_the_windows_keys_are_one_table(flat):
    from pyqtgraph.Qt import QtCore

    # Keys dispatch through the menu's own table, so entries and their keys can't
    # drift apart. Secondary keys count too: Home framing also answers to 0, and Trace
    # to F3.
    assert set(flat._keyed.values()) <= {
        *flat.menu.actions(), *flat._sliding, flat.polar_toggle,
    }
    assert flat._keyed[(0, int(QtCore.Qt.Key.Key_P))] is flat.polar_toggle
    keys = QtCore.Qt.Key
    for key, text in (
        (keys.Key_A, "View all"),
        (keys.Key_0, "Home framing"),
        (keys.Key_F3, "Trace"),
    ):
        assert flat._keyed[(0, int(key))].text() == text


def test_view_all_is_this_windows_autoscale_and_is_remembered(flat):
    # `View all` is our framing, not pyqtgraph's auto-range: it pushes the old range
    # onto the history, releases equal scales, and frames the drawn samples.
    flat.add(_plot("SIN(x)/3", PlotKind.CURVE, ("x",)))
    flat.canvas.setRange(xRange=(-1.0, 1.0), yRange=(-1.0, 1.0), padding=0)
    framed = tuple(tuple(span) for span in flat.canvas.viewRange())
    _entry(flat.menu, "View all").trigger()
    assert flat._framing.history.last == framed
    assert not flat.equal.isChecked()
    (left, right), (low, high) = flat.canvas.viewRange()
    # The framing fits the curve (a third of a unit tall over the sampled x range),
    # not the previous square.
    assert right - left > 9.0
    assert 0.3 < high < 0.4 and -0.4 < low < -0.3


def test_the_switched_entries_are_read_off_the_window_as_the_menu_opens(flat):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    trace, grid, legend = (
        _entry(flat.menu, name) for name in ("Trace", "Grid", "Legend")
    )
    flat.menu.aboutToShow.emit()
    assert (trace.isChecked(), grid.isChecked(), legend.isChecked()) == (
        False,
        True,
        True,
    )
    # These can change outside the menu, so the check marks are read from the window
    # each time the menu opens.
    flat.trace()
    flat.toggle_grid()
    flat.menu.aboutToShow.emit()
    assert (trace.isChecked(), grid.isChecked(), legend.isChecked()) == (
        True,
        False,
        True,
    )


def test_the_set_range_dialog_frames_the_view_on_what_is_typed(flat):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.set_range()
    dialog = flat._bounds
    # It opens with the current view, so changing one edge leaves the other three.
    assert dialog.typed[:2] == ("-5", "5")
    framed = tuple(tuple(span) for span in flat.canvas.viewRange())
    for name, text in (("left", "-1"), ("right", "2π"), ("bottom", "-3"), ("top", "4")):
        dialog.fields[name].setText(text)
    dialog.accept()
    (left, right), (bottom, top) = flat.canvas.viewRange()
    # The bounds are expressions, like the toolbar's range fields, and the view is
    # framed to exactly their values, with no padding and no equal-scales widening.
    assert (left, bottom, top) == pytest.approx((-1.0, -3.0, 4.0))
    assert right == pytest.approx(2 * np.pi)
    assert not flat.equal.isChecked()
    # The previous framing is one Backspace away, and the status shows the new one.
    assert flat._framing.history.last == framed
    assert flat.status.text().startswith("Showing -1 ≤ x ≤ 6.28319")


def test_the_set_range_dialog_offers_typed_bounds_as_typed_until_the_view_moves(flat):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.set_range()
    texts = ("-π/2", "π + π", "3/10", "1/3")
    for name, text in zip(flat._bounds.ORDER, texts):
        flat._bounds.fields[name].setText(text)
    flat._bounds.accept()
    flat.set_range()
    assert flat._bounds.typed == ("-π/2", "2π", "0.3", "1/3")
    # Applied unchanged, they frame the same view and are offered the same way.
    flat._bounds.accept()
    flat.set_range()
    assert flat._bounds.typed == ("-π/2", "2π", "0.3", "1/3")
    flat._bounds.accept()
    # A zoom moves every edge, and the dialog offers numbers again.
    flat.zoom(0.5)
    flat.set_range()
    assert not any(glyph in text for text in flat._bounds.typed for glyph in "π/")


def test_a_zoomed_in_view_is_offered_as_bounds_that_read_back(flat):
    # In e-notation, `2.5e-07` would read as `2.5*e - 7` in Character mode, so tiny
    # bounds are written as the app writes such numbers, and applying them unchanged
    # frames the same view.
    flat.set_range()
    texts = ("10^-7", "2.5*10^-7", "-10^-6", "10^-6")
    for name, text in zip(flat._bounds.ORDER, texts):
        flat._bounds.fields[name].setText(text)
    flat._bounds.accept()
    flat.set_range()
    assert flat._bounds.typed == texts
    flat._bounds.accept()
    assert flat.status.text().startswith("Showing 1e-07 ≤ x ≤ 2.5e-07")
    (left, right), (bottom, top) = flat.canvas.viewRange()
    assert (left, right, bottom, top) == pytest.approx((1e-7, 2.5e-7, -1e-6, 1e-6))


def test_a_narrow_view_far_from_the_origin_keeps_two_bounds(flat):
    # Six digits would write both ends as `10^6`; the bounds get the digits their span
    # needs, so applying them unchanged frames the same view.
    flat.set_range()
    texts = ("10^6", "10^6 + 10^-3", "-1", "1")
    for name, text in zip(flat._bounds.ORDER, texts):
        flat._bounds.fields[name].setText(text)
    flat._bounds.accept()
    flat.set_range()
    assert flat._bounds.typed == ("1000000", "1000000.001", "-1", "1")
    flat._bounds.accept()
    assert flat.status.text().startswith("Showing")
    (left, right), _ = flat.canvas.viewRange()
    assert (left, right) == pytest.approx((1e6, 1e6 + 1e-3), abs=1e-9)


def test_bounds_that_are_not_a_range_are_refused_in_words(flat):
    flat.set_range()
    dialog = flat._bounds
    dialog.fields["left"].setText("3")
    dialog.fields["right"].setText("1")
    dialog.accept()
    assert flat.status.text() == "A range runs from a lower bound to a higher one"
    assert flat.canvas.viewRange()[0] == pytest.approx([-5.0, 5.0])
    # Unparseable text gets a generic message, not one naming the field, and so does
    # text that parses but isn't a number.
    flat.set_range()
    flat._bounds.fields["left"].setText("2*")
    flat._bounds.accept()
    assert flat.status.text() == "The bounds are expressions, like -π or 2π"
    flat.set_range()
    flat._bounds.fields["left"].setText("1/0")
    flat._bounds.accept()
    assert flat.status.text() == "The bounds have to be worth numbers, like -π or 2π"
    assert flat.canvas.viewRange()[0] == pytest.approx([-5.0, 5.0])


def _answers_the_save_dialog(monkeypatch, name, chosen="PNG image (*.png)"):
    """Make the save dialog return this name and filter."""
    from pyqtgraph.Qt import QtWidgets

    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(name), chosen),
    )


def test_export_writes_the_png_ctrl_c_copies_and_leaves_the_window_dark(
    flat, tmp_path, monkeypatch
):
    from rederive.plot.qt.window2d import BACKGROUND

    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    target = tmp_path / "curve.png"
    _answers_the_save_dialog(monkeypatch, target)
    flat.export()
    # Check the PNG signature.
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert flat.status.text() == f"Saved {target}"
    # The light export colors are used only for the file; the window stays dark.
    assert flat.plot.backgroundBrush().color().name() == BACKGROUND
    assert plot.item.opts["pen"].color().name() == plot.color


def test_export_writes_an_svg_when_the_name_asks_for_one(flat, tmp_path, monkeypatch):
    plot = _plot("SIN(x)", PlotKind.CURVE, ("x",))
    plot = flat.add(plot)
    target = tmp_path / "curve.SVG"
    # The typed extension decides the format, regardless of the filter or case.
    _answers_the_save_dialog(monkeypatch, target)
    flat.export()
    written = target.read_text()
    assert "<svg" in written
    # The legend is an overlay, not part of the scene, so the names are written into
    # the file separately, here as SVG text.
    assert plot.named in written
    assert flat.status.text() == f"Saved {target}"


def test_a_name_with_no_extension_takes_the_chosen_filters(flat, tmp_path, monkeypatch):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    _answers_the_save_dialog(monkeypatch, tmp_path / "curve", "SVG image (*.svg)")
    flat.export()
    written = tmp_path / "curve.svg"
    assert "<svg" in written.read_text()
    assert flat.status.text() == f"Saved {written}"


def test_a_cancelled_export_writes_nothing_and_says_nothing(flat, tmp_path, monkeypatch):
    flat.add(_plot("SIN(x)", PlotKind.CURVE, ("x",)))
    flat.say("Ready")
    _answers_the_save_dialog(monkeypatch, "")
    flat.export()
    assert list(tmp_path.iterdir()) == []
    assert flat.status.text() == "Ready"


def test_q_closes_the_window_as_the_menu_advertises(flat):
    from pyqtgraph.Qt import QtCore, QtGui

    # `Q` is Derive's key for leaving a plot window, and `Close` shows it (along with
    # Ctrl+W) so the menu teaches it.
    flat.show()
    flat.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Q,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )
    assert flat.isHidden()


def test_a_key_the_menu_names_does_its_thing_exactly_once(flat):
    from pyqtgraph.Qt import QtCore

    # The menu only displays the key; the key handler fires it. A Qt shortcut would
    # fire as well and reframe the window twice.
    flat.show()
    fired = []
    _entry(flat.menu, "View all").triggered.connect(lambda: fired.append("A"))
    _pressed(flat, QtCore.Qt.Key.Key_A)
    assert fired == ["A"]


@pytest.fixture
def deep(space):
    window = space.Window3D(1, InlineSession())
    yield window
    window.close()


def test_a_solid_demonstration_stands_over_the_program_too(deep, qt):
    """A 3D demonstration window behaves like a 2D one."""
    from pyqtgraph.Qt import QtCore

    on_top = QtCore.Qt.WindowType.WindowStaysOnTopHint
    deep.present(demonstrating=True)
    qt.processEvents()
    assert deep.windowFlags() & on_top
    # Send keys through Qt's focus routing. If Space opens the toolbar menu,
    # dismiss it so the test fails instead of waiting for a selection.
    deep.menu.aboutToShow.connect(lambda: QtCore.QTimer.singleShot(0, deep.menu.close))
    _pressed(deep.windowHandle(), QtCore.Qt.Key.Key_Space)
    assert deep.session.steps == [None]
    _pressed(deep.windowHandle(), QtCore.Qt.Key.Key_Return)
    assert deep.session.steps == [None, None]
    _pressed(deep.windowHandle(), QtCore.Qt.Key.Key_Left)
    assert deep.session.steps == [None, None]
    deep.release()
    assert not deep.windowFlags() & on_top


def test_a_steps_camera_is_the_steps_alone(deep):
    """A turn by hand stays from one step to the next, but a step's own camera, and a
    turn made while it shows, go with that step."""

    def where():
        camera = deep.view.cameraParams()
        return tuple(round(camera[name], 6) for name in ("elevation", "azimuth"))

    deep.view.orbit(20.0, 0.0)
    turned = where()
    distance = deep.view.cameraParams()["distance"]
    assert turned == (30.0, -40.0)
    deep.present(demonstrating=True)
    assert where() == turned
    deep.present(True, plots.Camera(elevation=45.0, azimuth=165.0))
    assert where() == (45.0, 165.0)
    assert deep.view.cameraParams()["distance"] == distance
    deep.view.orbit(10.0, 5.0)
    deep.present(True, plots.Camera(elevation=45.0, azimuth=195.0))
    assert where() == (45.0, 195.0)
    deep.present(demonstrating=True)
    assert where() == turned
    deep.present(demonstrating=True)
    assert where() == turned


def test_a_flat_window_has_no_camera_to_turn(flat, qt):
    flat.present(demonstrating=True)
    shown = tuple(tuple(span) for span in flat.canvas.viewRange())
    flat.present(True, plots.Camera(elevation=90.0, azimuth=-90.0))
    assert tuple(tuple(span) for span in flat.canvas.viewRange()) == shown


def test_a_steps_frame_is_shown_whole_at_equal_scales(flat, qt):
    """One range is widened to the window's shape, and the view counts as moved, so a
    resize doesn't put the default framing back; a later step without a frame leaves
    it as it is."""
    flat.present(True, frame=plots.Frame(-4.5, 4.5, -4.0, 4.5))
    (left, right), (low, high) = flat.canvas.viewRange()
    assert left <= -4.5 and right >= 4.5 and low <= -4.0 and high >= 4.5
    assert flat.equal.isChecked() and not flat._framing.default
    shown = flat.canvas.viewRange()
    flat.present(demonstrating=True)
    assert flat.canvas.viewRange() == shown


def test_a_solid_window_has_no_plane_to_frame(deep, qt):
    flat_frame = plots.Frame(-4.5, 4.5, -4.0, 4.5)
    deep.present()
    camera = deep.view.cameraParams()
    deep.present(True, frame=flat_frame)
    assert deep.view.cameraParams() == camera


def test_an_invalid_height_does_not_fix_the_box(deep):
    before = deep._shown()
    deep.fields["z1"].setText("q")
    deep._edited()
    assert deep._fixed is None
    assert deep._shown() == before and deep.fields["z1"].text() == before[-1]
    assert "numbers" in deep._message


def test_the_box_fields_read_expressions(deep):
    from rederive.plot import forms

    surface = Surface(
        worksheet=1,
        label="#1",
        text="x*y",
        kind=PlotKind.SURFACE,
        node=parsed("x*y"),
        context=Context(),
        options=plots.Options(variables=("x", "y")),
        state=ParseState(),
    )
    surface = deep.add(surface)
    deep.fields["x0"].setText("-π")
    deep.fields["x1"].setText("π")
    deep._edited()
    assert deep.xdomain == pytest.approx((-np.pi, np.pi))
    assert deep.fields["x0"].text() == "-π"
    # Fields left as they show their exact values are no edit, so applying them again
    # leaves the box the surface's.
    texts = [deep.fields[name].text() for name in deep.BOUNDS]
    assert forms.edited(texts, deep._shown()) == (False, False, False)
    deep._edited()
    assert deep._fixed is None
    # A typed z fixes the box, and shows as typed until View all fits it again.
    deep.fields["z0"].setText("-2π")
    deep.fields["z1"].setText("π + π")
    deep._edited()
    assert [deep.fields[name].text() for name in ("z0", "z1")] == ["-2π", "2π"]
    assert deep.fields["x1"].text() == "π"
    deep.view_all()
    assert "π" not in deep.fields["z1"].text()
    assert deep.fields["x1"].text() == "π"
    # A field that doesn't parse reverts, leaving the box unchanged.
    deep.fields["y0"].setText("*")
    deep._edited()
    assert deep.status.text() == forms.BOX_EXPRESSIONS
    assert deep.ydomain == (-5.0, 5.0)
    assert deep.fields["y0"].text() == "-5"
    # An inverted range is refused and reverted too.
    deep.fields["z0"].setText("10")
    deep.fields["z1"].setText("1")
    deep._edited()
    assert deep.status.text() == forms.BACKWARDS
    assert deep._fixed is None
    assert deep.fields["z0"].text() == "-15.708"


def test_the_grid_dialog_opens_on_the_windows_grid_and_sets_it(deep, qt):
    surface = deep.add(_surface("x^2 + y^2"))
    assert "nx" not in deep.fields and "ny" not in deep.fields
    deep._offered["grid.set"].trigger()
    sheet = deep._gridder
    assert sheet.isVisible() and sheet.isModal()
    assert sheet.windowTitle() == "Grid of plot 1"
    assert sheet.typed == ("64", "64")
    assert sheet.focusWidget() is sheet.fields["nx"]
    assert sheet.fields["nx"].selectedText() == "64"
    # OK samples the surface anew on the grid typed, and hands the finer count back as
    # the sticky one; the box fields are framing and send nothing.
    sheet.fields["nx"].setText("128")
    sheet.fields["ny"].setText("32")
    sheet.accept()
    assert deep.grid == (128, 32)
    assert surface.values.shape == (128, 32)
    assert deep.session.adjustments == {"grid": 128}
    deep.fields["x0"].setText("-2")
    deep._edited()
    assert deep.session.adjustments == {"grid": 128}
    # Opened again, it shows the grid, the first count ready to be typed over.
    sheet.fields["ny"].setFocus()
    deep.set_grid()
    assert sheet.typed == ("128", "32")
    assert sheet.focusWidget() is sheet.fields["nx"]
    assert sheet.fields["nx"].selectedText() == "128"
    # The same numbers again, or Cancel, sample nothing.
    generation = surface.generation
    sheet.fields["ny"].setText("32.0")
    sheet.accept()
    deep.set_grid()
    sheet.fields["nx"].setText("16")
    sheet.reject()
    assert surface.generation == generation
    assert deep.grid == (128, 32)


def test_a_grid_is_clamped_and_one_that_is_no_number_is_refused(deep):
    from rederive.plot import forms

    surface = deep.add(_surface("x*y"))
    generation = surface.generation
    for texts in (("x", "64"), ("1e999", "64"), ("", "")):
        deep.regrid(texts)
        assert deep.status.text() == forms.GRID_NUMBERS
    assert deep.grid == (64, 64) and surface.generation == generation
    deep.regrid(("1", "1000"))
    assert deep.grid == (2, 256)
    assert surface.values.shape == (2, 256)


def test_the_grid_set_in_a_window_of_curves_is_the_next_surfaces(deep):
    deep.add(_shape(HELIX, PlotKind.SPACE_CURVE, ("s",)))
    deep.set_grid()
    assert deep._gridder.typed == ("64", "64")
    deep._gridder.fields["nx"].setText("16")
    deep._gridder.fields["ny"].setText("24")
    deep._gridder.accept()
    sphere = deep.add(_shape(SPHERE, label="#2"))
    assert sphere.values.shape[:2] == (16, 24)


def test_the_camera_and_grid_dialogs_are_used_one_after_the_other(deep):
    from rederive.plot import forms

    deep.add(_surface("x*y"))
    deep.inspector()
    deep._inspector.fields["azimuth"].setText("30")
    deep._inspector.answered(forms.Role.APPLY)
    assert deep.view.cameraParams()["azimuth"] == pytest.approx(30.0)
    deep.set_grid()
    deep._gridder.fields["nx"].setText("20")
    deep._gridder.accept()
    assert deep.grid == (20, 64)
    assert deep.view.cameraParams()["azimuth"] == pytest.approx(30.0)
    deep.inspector()
    assert deep._inspector.fields["azimuth"].text() == "30"


def test_a_shape_stands_in_a_box_of_one_scale_with_axes_named_x_y_z(deep):
    torus = deep.add(
        _shape(
            "[(3 + COS(v))*COS(u), (3 + COS(v))*SIN(u), SIN(v)]",
            variables=("u", "v"),
        )
    )
    assert deep.axis_names == ("x", "y", "z")
    lengths = deep.box_now.lengths
    assert lengths[0] == pytest.approx(lengths[1]) == pytest.approx(lengths[2])
    assert torus.values.shape == (64, 64, 3)
    assert torus.wires.visible() and torus.item.visible()
    # The window's domain is the surfaces', and stays as it was.
    assert (deep.xdomain, deep.ydomain) == ((-5.0, 5.0), (-5.0, 5.0))


def test_the_parameter_fields_show_the_last_shape_and_one_group_for_a_curve(deep):
    def shown():
        first, second = deep._parameter_groups
        return (
            not any(widget.isHidden() for widget in first),
            not any(widget.isHidden() for widget in second),
        )

    assert shown() == (False, False)
    deep.add(_surface("x*y"))
    assert shown() == (False, False)
    sphere = deep.add(_shape(SPHERE))
    assert shown() == (True, True)
    assert [button.text() for button in deep._parameter_names] == ["s ▾", "t ▾"]
    assert [deep.parameter_fields[name].text() for name in ("u0", "u1", "v0", "v1")] == [
        "-π",
        "π",
        "-π",
        "π",
    ]
    curve = _shape("[2*COS(w), 2*SIN(w), w/2]", PlotKind.SPACE_CURVE, ("w",), label="#2")
    deep.add(curve)
    assert shown() == (True, False)
    assert deep._parameter_names[0].text() == "w ▾"
    # The plot whose legend row was right-clicked is the one the fields are about.
    deep._selected = sphere
    deep._show_parameters()
    assert shown() == (True, True)
    deep.remove(sphere)
    assert shown() == (True, False)


def test_typed_parameter_bounds_resample_the_shape_and_bad_ones_revert(deep):
    shape = deep.add(_shape("[SIN(s)/COS(t), COS(s)/COS(t), SIN(t)]"))
    deep.parameter_fields["v0"].setText("-1.3")
    deep.parameter_fields["v1"].setText("13/10")
    deep._parameters_edited()
    assert np.allclose(shape.ranges, ((-np.pi, np.pi), (-1.3, 1.3)))
    assert shape.bounds is None
    assert deep.parameter_fields["v1"].text() == "1.3"
    assert shape.ys[0] == pytest.approx(-1.3)
    # Text that doesn't parse reverts, and says what the fields want.
    deep.parameter_fields["u0"].setText("*")
    deep._parameters_edited()
    assert deep.parameter_fields["u0"].text() == "-π"
    assert deep.status.text() == "The s and t bounds are expressions, like -π or 2π"
    # A range that runs backwards is no range, and the old one comes back.
    deep.parameter_fields["u0"].setText("2")
    deep.parameter_fields["u1"].setText("1")
    deep._parameters_edited()
    assert shape.ranges[0] == pytest.approx((-np.pi, np.pi))
    assert deep.parameter_fields["u0"].text() == "-π"


def test_a_failed_replacement_releases_the_old_surfaces_height(deep):
    deep.add(_surface("100*x"))
    deep.add(_surface("SIN(x)", "#2"))
    assert deep.zrange[1] > 100
    deep.session = session = QueuedSession()
    deep.add(_surface("x+y"))
    ((_, _, done),) = session.jobs
    done(ValueError("sampling failed"))
    assert deep.zrange[1] == pytest.approx(1, abs=0.01)
    assert "sampling failed" in deep.status.text()


def test_a_replotted_shape_keeps_the_ranges_typed_for_it(deep):
    shape = deep.add(_shape(SPHERE))
    deep.parameter_fields["v0"].setText("0")
    deep._parameters_edited()
    again = deep.add(_shape(SPHERE))
    assert again is not shape
    assert again.ranges[1] == pytest.approx((0.0, np.pi))


def test_a_space_curve_is_lines_in_solid_mode_too_and_has_no_wire_toggle(deep):
    assert not deep.wired
    curve = deep.add(_shape(HELIX, PlotKind.SPACE_CURVE, ("s",)))
    assert curve.wires.visible()
    assert not curve.item.visible()
    deep._pointed = curve
    assert [entry.name for entry in controls_card(deep)] == ["plot.remove"]
    sphere = deep.add(_shape(SPHERE, label="#2"))
    deep._pointed = sphere
    assert [entry.name for entry in controls_card(deep)] == [
        "surface.wire",
        "plot.remove",
    ]


def controls_card(window):
    from rederive.plot import controls

    return controls.card(window.snapshot())


def _numeric(text, label="#1"):
    return _shape(text, PlotKind.POINTS, (), label=label)


def test_a_numeric_shape_is_one_plot_in_several_colors(deep, solid):
    shape = deep.add(_numeric(CUBE_FACES))
    assert shape.item.visible() and shape.wires.visible()
    assert deep.legend.shown == 1
    assert deep.axis_names == ("x", "y", "z")
    lengths = deep.box_now.lengths
    assert lengths[0] == pytest.approx(lengths[1]) == pytest.approx(lengths[2])
    drawn = solid.paneled(shape.xs, shape.values, deep.box_now)
    tints = shape.item.opts["meshdata"].vertexColors()
    assert np.allclose(tints, solid.brightened(drawn.shading, shape.colors, drawn.parts))
    hues = tints[:, :3] / tints[:, :3].max(axis=1, keepdims=True)
    assert len(np.unique(np.round(hues, 3), axis=0)) == 3
    # It has no parameters to type.
    assert all(one.isHidden() for one in deep.parameter_fields.values())
    # As a wire, its faces are the occluder and its lines have the colors.
    deep.toggle_wire(shape)
    assert not shape.item.opts["meshdata"].hasVertexColor()
    assert np.allclose(
        shape.wires.color, solid.brightened(drawn.shades, shape.colors, drawn.strands)
    )


def test_the_parameter_fields_stay_with_the_shape_that_has_parameters(deep):
    sphere = deep.add(_shape(SPHERE))
    deep.add(_numeric(OPEN_BOX, "#2"))
    assert deep._ranged() is sphere


def test_a_numeric_shape_with_no_real_points_draws_nothing_and_says_nothing(deep):
    shape = deep.add(_numeric("[[SQRT(-1), 0, 0], [0, 0, 1/0]]"))
    assert not shape.item.visible() and deep.status.text() == ""


def test_a_long_legend_names_its_plots_twelve_at_a_time(deep):
    from pyqtgraph.Qt import QtCore

    from rederive.plot.appearance import LEGEND_ROWS

    left = QtCore.Qt.MouseButton.LeftButton

    for index in range(LEGEND_ROWS):
        deep.add(_numeric(f"[{index}, 0, 0]", f"#{index + 1}"))
    rows = deep.legend._rows
    assert deep.legend.shown == LEGEND_ROWS == len(rows)
    deep.add(_numeric("[0, 1, 0]", "#98"))
    deep.add(_numeric("[0, 2, 0]", "#99"))
    assert rows[LEGEND_ROWS].name == "… and 2 more"
    # That row is no plot: it has no color sample, and a click turns to the others.
    assert deep.legend.shown == LEGEND_ROWS
    assert [row.more for row in rows] == [False] * LEGEND_ROWS + [True]
    spot = rows[LEGEND_ROWS].geometry().center()
    assert deep.legend._at(spot) == LEGEND_ROWS
    deep._legend_picked(LEGEND_ROWS, left)
    assert rows[LEGEND_ROWS - 1].name.startswith("#99")
    assert rows[LEGEND_ROWS].name == "… and 2 more"
    deep._legend_picked(LEGEND_ROWS - 1, left)
    assert [plot.label for plot in deep.plots if plot.hidden] == ["#99"]
    # From the end it starts over.
    deep._legend_picked(LEGEND_ROWS, left)
    assert rows[0].name.startswith("#1 ")
    deep._legend_picked(LEGEND_ROWS, left)
    deep.remove(deep.plots[0])
    deep.remove(deep.plots[0])
    assert rows[LEGEND_ROWS].isHidden() and rows[0].name.startswith("#3 ")
    deep._legend_picked(0, left)
    assert deep.plots[0].hidden


def test_every_plot_of_a_long_legend_has_its_turn():
    rows = 12
    for count, starts in [(13, [0, 1]), (24, [0, 12]), (30, [0, 12, 18])]:
        first, seen = 0, []
        for _ in starts:
            seen.append(first)
            first = actions.turned(first, count)
        assert seen == starts and first == 0
        named = {at for start in seen for at in range(start, start + rows)}
        assert named == set(range(count))
    assert actions.turned(0, 5) == 0 and actions.listed(18, 20) == 8


def test_a_sampled_shape_redraws_the_others_only_if_it_moves_the_box(deep, monkeypatch):
    deep.add(_numeric(OPEN_BOX))
    drawn = []
    draw = deep._draw
    monkeypatch.setattr(deep, "_draw", lambda one: (drawn.append(one.label), draw(one)))
    deep.add(_numeric("[1, 1, 1]", "#2"))
    assert drawn == ["#2"]
    drawn.clear()
    deep.add(_numeric("[9, 9, 9]", "#3"))
    assert drawn == ["#1", "#2", "#3"]


def test_a_surface_beside_a_shape_names_the_axes_and_shares_its_scale(deep):
    surface = Surface(
        worksheet=1,
        label="#1",
        text="p*q",
        kind=PlotKind.SURFACE,
        node=parsed("p*q"),
        context=Context(),
        options=plots.Options(variables=("p", "q")),
        state=ParseState(),
    )
    deep.add(_shape(SPHERE, label="#2"))
    assert deep.axis_names == ("x", "y", "z")
    deep.add(surface)
    assert deep.axis_names == ("p", "q", "z")
    box = deep.box_now
    # The surface's heights run from -25 to 25 over the domain, beyond the box the
    # sphere and the domain set, so it is cut at the box.
    assert box.x == box.y == pytest.approx((-5.0, 5.0))
    assert box.z == pytest.approx((-5.0, 5.0), abs=0.01)
    assert deep.status.text() == ""
    from pyqtgraph.Qt import QtCore

    # Hidden and shown again, the box is the same.
    deep._legend_picked(1, QtCore.Qt.MouseButton.LeftButton)
    deep._legend_picked(1, QtCore.Qt.MouseButton.LeftButton)
    assert deep.box_now == box
    deep.remove(deep.plots[0])
    # Alone again, the surface stands over its domain as it always did.
    assert deep.box_now.spans == ((-5.0, 5.0), (-5.0, 5.0), (-25.0, 25.0))


@pytest.mark.parametrize(
    ("text", "variables", "axes"),
    [
        ("y*t", ("t", "y"), ("t", "y")),
        ("t*x", ("t", "x"), ("x", "t")),
        ("x*y", ("x", "y"), ("x", "y")),
        ("s*t", ("s", "t"), ("s", "t")),
        ("x + y + t = 4", ("t", "x", "y"), ("x", "y", "t")),
    ],
)
def test_a_surface_puts_its_variables_on_the_axes_of_their_names(text, variables, axes):
    from rederive.plot.sliders import Roles

    roles = Roles()
    roles.variables = set(variables)
    readings = classify(parsed(text), variables, text)
    plotted = readings.reading(plots.WindowKind.THREE_D, roles)
    assert plotted.variables == axes


def test_a_surface_beside_a_shape_lines_up_with_its_axes(deep):
    deep.add(_shape(SPHERE))
    surface = deep.add(_shape("t + 2*y", PlotKind.SURFACE, ("t", "y"), label="#2"))
    assert deep.axis_names == ("t", "y", "z")
    assert np.allclose(surface.values, surface.xs[:, None] + 2 * surface.ys[None, :])


def test_a_box_typed_with_a_shape_in_the_window_is_kept_as_typed(deep):
    deep.add(_shape(SPHERE))
    deep.reframe((-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0))
    assert deep.box_now.spans == ((-1.0, 1.0), (-2.0, 2.0), (-3.0, 3.0))
    deep.view_all()
    lengths = deep.box_now.lengths
    assert lengths[0] == pytest.approx(lengths[2]) == pytest.approx(4.0, abs=0.01)


def _implicit(text="x^2 + y^2 + z^2 = 16", label="#1", variables=("x", "y", "z")):
    return _shape(text, PlotKind.IMPLICIT_SURFACE, variables, label=label)


def test_an_implicit_surface_is_sampled_over_the_box_wherever_it_goes(deep):
    sphere = deep.add(_implicit())
    assert deep.axis_names == ("x", "y", "z")
    assert deep.box_now.spans == sphere.volume == (VIEW, VIEW, VIEW)
    assert sphere.values.shape == (64, 64, 64)
    assert sphere.item.visible() and sphere.wires.visible()
    assert deep.status.text() == ""
    # A parametric sphere of radius 7 widens the box, and the implicit sphere is
    # sampled anew over it.
    deep.add(_shape("[7*COS(s)*SIN(t), 7*SIN(s)*SIN(t), 7*COS(t)]", label="#2"))
    assert deep.box_now.x == pytest.approx((-7.0, 7.0), abs=0.05)
    assert sphere.volume == deep.box_now.spans
    # So it is in a typed box, and again when View all gives the box back.
    deep.reframe((-2.0, 2.0), (-2.0, 2.0), (-1.0, 3.0))
    assert sphere.volume == deep.box_now.spans == ((-2.0, 2.0),) * 2 + ((-1.0, 3.0),)
    deep.view_all()
    assert sphere.volume == deep.box_now.spans
    assert sphere.item.visible()


def test_view_all_fits_a_cylinder_across_whichever_axis_it_lies_along(deep):
    along = ("x^2 + y^2 = 100 + 0*z", "y^2 + z^2 = 100 + 0*x", "x^2 + z^2 = 100 + 0*y")
    for text in along:
        deep.clear()
        cylinder = deep.add(_implicit(text))
        assert deep.box_now.spans == (VIEW, VIEW, VIEW)
        deep.view_all()
        for low, high in deep.box_now.spans:
            assert -11.5 < low < -10.0 and 10.0 < high < 11.5
        assert cylinder.volume == deep.box_now.spans and cylinder.item.visible()
    # A level plane keeps the box's size, about its height, and a tilted one, a cone
    # and a paraboloid keep the box.
    deep.clear()
    deep.add(_implicit("z = 3 + 0*x*y"))
    deep.view_all()
    assert deep.box_now.spans[:2] == (VIEW, VIEW)
    assert deep.box_now.z == pytest.approx((-2.0, 8.0), abs=0.2)
    for text in ("x + 2*y = z", "x^2 + y^2 = z^2", "x^2 + y^2 = z"):
        deep.clear()
        deep.add(_implicit(text))
        deep.view_all()
        assert deep.box_now.spans == (VIEW, VIEW, VIEW), text


def test_an_implicit_surface_outside_the_box_is_found_by_view_all(deep):
    # A new plot keeps the box, and a sphere outside it draws nothing, silently.
    far = deep.add(_implicit("x^2 + y^2 + z^2 = 400"))
    assert deep.box_now.spans == (VIEW, VIEW, VIEW)
    assert deep.status.text() == ""
    assert not far.item.visible() and not far.wires.visible()
    # View all searches for it, and fits the box to it.
    assert deep.all_action.isEnabled()
    deep.all_action.trigger()
    for low, high in deep.box_now.spans:
        assert -23.0 < low < -20.0 and 20.0 < high < 23.0
    assert far.volume == deep.box_now.spans and far.item.visible()
    assert deep._fixed is None and deep.status.text() == ""
    # Plotted again, it keeps what View all found, and the box stays.
    fitted = deep.box_now.spans
    again = deep.add(_implicit("x^2 + y^2 + z^2 = 400"))
    assert again is not far and deep.box_now.spans == fitted
    assert again.volume == fitted and again.item.visible()
    far = again
    # Typing a box it is not in leaves it out again, and View all finds it again.
    deep.reframe((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    assert not far.item.visible()
    deep.view_all()
    assert 20.0 < deep.box_now.x[1] < 23.0 and far.item.visible()
    # A small sphere in that box is found as tightly, from the box the others give.
    deep.clear()
    small = deep.add(_implicit())
    deep.reframe((-40.0, 40.0), (-40.0, 40.0), (-40.0, 40.0))
    deep.view_all()
    for low, high in deep.box_now.spans:
        assert -7.0 < low < -4.0 and 4.0 < high < 7.0
    assert small.item.visible()
    # On an odd grid the plane (x + y + z)^2 = 0 falls on samples that are solutions,
    # but the sides never cross, so there is nothing to draw, and nothing to find.
    deep.clear()
    deep.regrid(("33", "33"))
    touching = deep.add(_implicit("(x + y + z)^2 = 0"))
    assert not touching.item.visible() and deep.status.text() == ""
    box = deep.box_now.spans
    deep.view_all()
    assert deep.box_now.spans == box
    # Its axes are its variables, the third upright.
    deep.clear()
    deep.add(_implicit("a*b = c", variables=("c", "a", "b")))
    assert deep.axis_names == ("c", "a", "b")


def test_a_search_that_fails_says_why(deep):
    broken = deep.add(_implicit("1/0 + x = y + z"))
    assert broken.trouble
    deep.say("")
    deep.view_all()
    assert deep.status.text() == f"#1: {broken.trouble}"
    assert deep.box_now.spans == (VIEW, VIEW, VIEW)


def test_a_surfaces_boundary_arrives_beside_its_arrays(deep):
    # The boundary is refined on the sampling thread along with `grid_eval` and cached
    # on the surface for the mesh and the wire.
    surface = Surface(
        worksheet=1,
        label="#1",
        text="SQRT(1-x^2-y^2)",
        kind=PlotKind.SURFACE,
        node=parsed("SQRT(1-x^2-y^2)"),
        context=Context(),
        options=plots.Options(variables=("x", "y")),
        state=ParseState(),
    )
    surface = deep.add(surface)
    assert isinstance(surface.boundary, evaluate.Boundary)
    assert np.isfinite(surface.boundary.across).any()
    assert np.isfinite(surface.boundary.along).any()


def test_an_all_nan_surface_draws_nothing_and_says_nothing(deep):
    surface = Surface(
        worksheet=1,
        label="#5",
        text="SQRT(-1-x^2-y^2)",
        kind=PlotKind.SURFACE,
        node=parsed("SQRT(-1-x^2-y^2)"),
        context=Context(),
        options=plots.Options(variables=("x", "y")),
        state=ParseState(),
    )
    surface = deep.add(surface)
    assert not surface.item.visible() and deep.status.text() == ""


def test_the_3d_clear_button_empties_its_own_window(deep):
    surface = Surface(
        worksheet=1,
        label="#1",
        text="x*y",
        kind=PlotKind.SURFACE,
        node=parsed("x*y"),
        context=Context(),
        options=plots.Options(variables=("x", "y")),
        state=ParseState(),
    )
    surface = deep.add(surface)
    assert deep.windowTitle() == "x*y - Rederive 3D plot"
    deep.clear_action.trigger()
    assert deep.plots == []
    # A cleared window's title falls back to the empty-window one.
    assert deep.windowTitle() == "Rederive 3D plot"


def _surface(text, label="#1"):
    return Surface(
        worksheet=1,
        label=label,
        text=text,
        kind=PlotKind.SURFACE,
        node=parsed(text),
        context=Context(),
        options=plots.Options(variables=("x", "y")),
        state=ParseState(),
    )


def _pressed_m(window):
    from pyqtgraph.Qt import QtCore, QtGui

    window.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_M,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )


def test_the_mesh_box_and_the_m_key_flip_every_surface(deep):
    # The toolbar box (key M) toggles every surface between wire and solid, and the
    # result is sent back as the sticky value. Solid is the default, with the box
    # unchecked.
    one = _surface("x*y")
    two = _surface("x+y", label="#2")
    one = deep.add(one)
    two = deep.add(two)
    assert not deep.mesh_action.isChecked()
    assert not one.wire and not two.wire
    # A solid surface has its mesh lines too.
    assert one.item.visible() and one.wires.visible()
    deep.mesh_action.trigger()
    assert one.wire and two.wire
    assert deep.session.adjustments == {"wire": True}
    # The solid stays visible under the wire, for hidden-line removal.
    assert one.item.visible() and one.wires.visible()
    _pressed_m(deep)
    assert not one.wire and not two.wire
    assert deep.session.adjustments == {"wire": False}
    assert one.item.visible() and one.wires.visible()


def test_the_box_and_the_axes_are_hidden_apart(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    def press(key):
        deep.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier
            )
        )

    # B takes the box and its tick marks away and leaves the axes, so they can be shown
    # alone; O takes the axes alone.
    deep.add(_surface("x*y"))
    keys = QtCore.Qt.Key
    press(keys.Key_B)
    assert not deep.box.visible() and not deep.marks.visible()
    assert deep.rays.visible()
    assert not deep.snapshot().boxed and deep.snapshot().axes
    press(keys.Key_O)
    assert not deep.rays.visible() and not deep.snapshot().axes
    press(keys.Key_B)
    assert deep.box.visible() and deep.marks.visible()
    assert not deep.rays.visible()
    press(keys.Key_O)
    assert deep.rays.visible() and deep.snapshot().axes


def test_the_wire_draws_at_the_curves_weight(deep):
    from rederive.plot.qt.window2d import CURVE_WIDTH

    # The wire uses the same stroke width as 2D curves, scaled by screen density since
    # GL measures it in device pixels.
    surface = _surface("x*y")
    surface = deep.add(surface)
    assert surface.wires.width == CURVE_WIDTH * deep.view.devicePixelRatioF()


def test_the_legend_override_moves_one_surface_and_nothing_sticky(deep):
    # As with data plot points, the per-surface right-click is a one-off override:
    # one surface goes wire, the other stays solid, and nothing sticky is sent back.
    one = _surface("x*y")
    two = _surface("x+y", label="#2")
    one = deep.add(one)
    two = deep.add(two)
    deep.toggle_wire(one)
    assert one.wire and not two.wire
    assert not deep.mesh_action.isChecked()
    assert one.wires.visible() and two.item.visible() and two.wires.visible()
    assert not one.item.opts["meshdata"].hasVertexColor()
    assert two.item.opts["meshdata"].hasVertexColor()
    assert deep.session.adjustments == {}
    deep.toggle_wire(one)
    assert not one.wire
    assert deep.session.adjustments == {}


def test_a_surface_arrives_in_the_look_the_window_was_left_in(space):
    # Sticky per section 7: a window created wire (solid is the default) opens with
    # the box checked and draws new surfaces wire, while a replacement keeps the
    # look of the surface it replaces.
    window = space.Window3D(1, InlineSession(), wire=True)
    try:
        assert window.mesh_action.isChecked()
        one = _surface("x*y")
        one = window.add(one)
        assert one.wire
        window.toggle_wire(one)
        replaced = _surface("x^2-y^2")
        replaced = window.add(replaced)
        assert not replaced.wire
    finally:
        window.close()


def test_a_window_opens_solid_unless_told_otherwise(space):
    # Solid is the default look, of the window and of the preference it is opened
    # with, so a window opened with none draws its surfaces shaded.
    window = space.Window3D(1, InlineSession())
    try:
        assert not window.wired and not window.mesh_action.isChecked()
        assert not plots.Prefer().wire
        assert not window.add(_surface("x*y")).wire
    finally:
        window.close()


def test_the_wire_darkens_for_export_like_every_other_color(deep, solid, space):
    surface = _surface("x*y")
    surface = deep.add(surface)
    deep.toggle_wire(surface)
    points, shades = solid.wire(
        surface.xs, surface.ys, surface.values, deep.box_now, surface.boundary
    )
    deep._papered = True
    deep._draw(surface)
    assert np.allclose(surface.wires.color, solid.brightened(shades, surface.paper))
    deep._papered = False
    deep._draw(surface)
    assert np.allclose(surface.wires.color, solid.brightened(shades, surface.color))


def test_a_solid_has_the_wires_lines_drawn_dark_on_it(deep, solid, space):
    # A solid surface is its shaded faces with the same mesh lines a wire has, in its
    # own color darkened to one brightness, on screen and in an export.
    surface = deep.add(_surface("SQRT(4-x^2-y^2)"))
    assert not surface.wire
    points, shades = solid.wire(
        surface.xs, surface.ys, surface.values, deep.box_now, surface.boundary
    )
    assert np.array_equal(surface.wires.pos, points)
    assert surface.wires.visible() and surface.item.visible()
    assert np.allclose(surface.wires.color, solid.edged(shades, surface.color))
    assert np.allclose(surface.wires.color[:, :3], solid.EDGE * _rgb(surface.color))
    with space._on_paper(deep):
        assert np.allclose(surface.wires.color, solid.edged(shades, surface.paper))
    assert np.allclose(surface.wires.color, solid.edged(shades, surface.color))
    # The lines darken whatever lies under them: brighter than nothing, and darker
    # than the dimmest face.
    assert 0.0 < solid.EDGE < solid.HEIGHT_SHARE * solid.DIM + (
        1.0 - solid.HEIGHT_SHARE
    ) * solid.AMBIENT


def _rgb(color):
    return np.array([int(color[at : at + 2], 16) / 255 for at in (1, 3, 5)])


def _gl_state(item):
    """The GL state an item draws under, from a pyqtgraph private attribute.

    There is no public accessor, and the polygon offset hidden-line removal relies on
    isn't available anywhere else.
    """
    return item._GLGraphicsItem__glOpts


def test_an_export_names_only_the_surfaces_in_the_picture(deep, space, monkeypatch):
    # A surface switched off in the legend isn't drawn, so the exported image doesn't
    # list it.
    from pyqtgraph.Qt import QtCore, QtGui

    one = deep.add(_surface("x + y", label="#1"))
    deep.add(_surface("x - y", label="#2"))
    deep._legend_picked(1, QtCore.Qt.MouseButton.LeftButton)
    written = []

    class Painter:
        RenderHint = QtGui.QPainter.RenderHint

        def __init__(self, _image):
            pass

        def drawText(self, _x, _y, text):
            written.append(text)

        def __getattr__(self, _name):
            return lambda *_arguments: None

    monkeypatch.setattr(space.QtGui, "QPainter", Painter)
    deep._name_surfaces(QtGui.QImage(10, 10, QtGui.QImage.Format.Format_RGB32))
    assert written == [one.named]


def test_an_export_writes_the_names_in_a_strip_above_the_picture(deep, space):
    from pyqtgraph.Qt import QtGui

    deep.add(_surface("x + y", label="#1"))
    picture = QtGui.QImage(200, 100, QtGui.QImage.Format.Format_RGB32)
    picture.fill(QtGui.QColor("#123456"))
    named = deep._name_surfaces(picture)
    # The picture stands whole under a strip as tall as the names need, so nothing
    # written there can fall on the box or what it holds.
    scale = picture.height() / max(deep.view.height(), 1)
    strip = round((space.NAME_TOP + space.NAME_LINE) * scale)
    assert named.height() == picture.height() + strip
    assert named.pixelColor(0, strip).name() == "#123456"
    assert named.pixelColor(0, named.height() - 1).name() == "#123456"
    assert named.pixelColor(0, 0).name() == "#ffffff"
    # Without names there is no strip.
    deep._toggle_legend()
    assert deep._name_surfaces(picture).height() == picture.height()


def _camera(elevation, azimuth, distance=23.0):
    up, around = np.radians(elevation), np.radians(azimuth)
    return (
        distance * np.cos(up) * np.cos(around),
        distance * np.cos(up) * np.sin(around),
        distance * np.sin(up),
    )


@pytest.mark.parametrize(
    ("elevation", "azimuth", "corner"),
    [
        # The starting view, from in front and to the right: the left edge is at -x,
        # -y, nearer the camera than the far corner the numbers used to stand on.
        (30.0, -60.0, (-1.0, -1.0)),
        (30.0, 30.0, (1.0, -1.0)),
        (30.0, 150.0, (1.0, 1.0)),
        (30.0, -150.0, (-1.0, 1.0)),
        # From below the left edge is the same as from above.
        (-35.0, -60.0, (-1.0, -1.0)),
        # Facing the xz and yz planes, the front edge on the left: the one behind it
        # stands inside the outline.
        (0.0, -90.0, (-1.0, -1.0)),
        (0.0, 0.0, (1.0, -1.0)),
    ],
)
def test_the_z_axis_stands_on_the_left_edge_of_the_outline(
    solid, elevation, azimuth, corner
):
    assert solid.upright(_camera(elevation, azimuth), (0.0, 0.0, 0.0)) == corner


def test_the_z_axis_edge_holds_until_another_is_clearly_further_left(solid):
    # Turning through the line where two edges change places, the numbers stay on
    # the edge they were on until the other is left of it by more than the slack.
    target = (0.0, 0.0, 0.0)
    before = solid.upright(_camera(30.0, -15.0), target)
    after = solid.upright(_camera(30.0, -14.0), target)
    assert before != after
    assert solid.upright(_camera(30.0, -14.0), target, before) == before
    assert solid.upright(_camera(30.0, -10.0), target, before) == after
    # Turning back, the same holds the other way.
    assert solid.upright(_camera(30.0, -15.0), target, after) == after
    # Looking straight down, the edge kept is the one held.
    assert solid.upright((0.0, 0.0, 23.0), target, (1.0, 1.0)) == (1.0, 1.0)


def test_the_floor_numbers_stand_on_the_edges_at_the_bottom_of_the_picture(solid):
    # From above, the floor edges nearest the camera; from below, those farthest.
    assert solid.floored(_camera(30.0, -60.0)) == (-1.0, 1.0)
    assert solid.floored(_camera(-35.0, -60.0)) == (1.0, -1.0)


def test_every_number_and_name_stands_outside_the_box(deep, space):
    deep.add(_shape(SPHERE))
    for elevation, azimuth in ((30.0, -60.0), (30.0, 150.0), (-35.0, 40.0)):
        deep.view.setCameraPosition(elevation=elevation, azimuth=azimuth)
        written = [
            item.pos
            for item in deep.labels + deep.names
            if item.text
        ]
        assert written
        for where in written:
            assert max(abs(where[0]), abs(where[1])) > space.HALF + 0.3
        # The z axis is on the edge `upright` picks.
        assert deep._upright == space.upright(
            tuple(
                getattr(deep.view.cameraPosition(), axis)() for axis in ("x", "y", "z")
            ),
            (0.0, 0.0, 0.0),
            deep._upright,
        )


def test_a_wire_hides_behind_a_solid_painted_in_the_canvas(deep, solid, space):
    import pyqtgraph as pg

    # Hidden-line removal: both items draw, with the solid in the background color and
    # pushed back by a polygon offset, so it hides lines behind it but not lines on it.
    surface = _surface("x^2+y^2")
    surface = deep.add(surface)
    deep.toggle_wire(surface)
    assert surface.item.visible() and surface.wires.visible()
    assert surface.item.opts["color"] == pg.mkColor(space.BACKGROUND)
    # The flat color is used only when a mesh has no vertex colors, so the occluder
    # has none.
    assert not surface.item.opts["meshdata"].hasVertexColor()
    state = _gl_state(surface.item)
    assert state["glPolygonOffset"] == space.WIRE_OFFSET
    assert state[space.GL.GL_POLYGON_OFFSET_FILL] is True
    # The occluder uses the solid's own triangles, so the silhouette matches.
    faces = solid.mesh(
        surface.xs, surface.ys, surface.values, deep.box_now, surface.boundary
    )[1]
    assert len(surface.item.opts["meshdata"].faces()) == len(faces)


def test_the_occluder_goes_white_with_the_canvas_for_an_export(deep, solid, space):
    import pyqtgraph as pg

    # Exports have a white background, so a dark occluder would show as a black
    # surface.
    surface = _surface("x^2+y^2")
    surface = deep.add(surface)
    deep.toggle_wire(surface)
    with space._on_paper(deep):
        assert surface.item.opts["color"] == pg.mkColor("w")
    assert surface.item.opts["color"] == pg.mkColor(space.BACKGROUND)


def test_a_surface_drawn_solid_again_is_shaded_under_its_lines(deep, solid, space):
    # A solid surface's faces are shaded, and pushed back by the polygon offset as the
    # wire's occluder is, so the lines on them win the depth test. Back from wire, the
    # faces get their shaded colors again, however often the look is toggled.
    surface = _surface("x^2+y^2")
    surface = deep.add(surface)
    shading = solid.mesh(
        surface.xs, surface.ys, surface.values, deep.box_now, surface.boundary
    )[2]
    for _ in range(2):
        assert not surface.wire
        assert _gl_state(surface.item) == space.WIRE_OCCLUDER
        assert surface.item.visible() and surface.wires.visible()
        assert np.allclose(
            surface.item.opts["meshdata"].vertexColors(),
            solid.brightened(shading, surface.color),
        )
        deep.toggle_wire(surface)
        assert _gl_state(surface.item) == space.WIRE_OCCLUDER
        assert not surface.item.opts["meshdata"].hasVertexColor()
        deep.toggle_wire(surface)


def test_the_wire_loses_the_pixels_behind_the_surface(qt, deep):
    # Rendered check, where OpenGL is available: a wire bowl has fewer lit pixels with
    # the occluder than without, because its far side is hidden.
    surface = _surface("x^2+y^2")
    surface = deep.add(surface)
    deep.toggle_wire(surface)
    deep.resize(400, 300)
    deep.show()
    qt.processEvents()
    # The GL context is created on first paint, so only now do we know whether there is
    # one; offscreen there usually isn't.
    if deep.view.broken:
        pytest.skip(f"no OpenGL to render with: {deep.view.broken}")
    hidden = _lit_pixels(deep)
    surface.item.setVisible(False)
    through = _lit_pixels(deep)
    assert 0 < hidden < through


def _lit_pixels(window):
    """Count the view's pixels that have color (as opposed to gray).

    The wire is the surface's hue at varying brightness, and everything else (canvas,
    box, labels) is gray, so saturation tells them apart.

    A frame buffer that reads back empty means OpenGL without a graphics card rendered
    nowhere, so the test is skipped.
    """
    from pyqtgraph.Qt import QtGui

    image = window.view.readQImage().convertToFormat(QtGui.QImage.Format.Format_RGB32)
    pixels = image.constBits()
    if pixels is None:
        pytest.skip("the OpenGL frame buffer read back empty")
    pixels = np.frombuffer(pixels, dtype=np.uint8)
    pixels = pixels.reshape(image.height(), image.width(), 4)[:, :, 2::-1]
    spread = pixels.astype(np.int16).max(axis=2) - pixels.astype(np.int16).min(axis=2)
    return int(np.count_nonzero(spread > 25))


def _right_click(view, start, end):
    """Send the view a right-button press at `start` and release at `end`."""
    from pyqtgraph.Qt import QtCore, QtGui

    for kind, at in (
        (QtCore.QEvent.Type.MouseButtonPress, start),
        (QtCore.QEvent.Type.MouseButtonRelease, end),
    ):
        ev = QtGui.QMouseEvent(
            kind,
            QtCore.QPointF(*at),
            QtCore.QPointF(*at),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        if kind == QtCore.QEvent.Type.MouseButtonPress:
            view.mousePressEvent(ev)
        else:
            view.mouseReleaseEvent(ev)


def test_the_3d_menu_lists_every_control_with_its_keys(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    # The 3D menu lists the toolbar's controls too, and the toggles of what is shown
    # around the surfaces in a submenu, so every control can be found there.
    assert _entries(deep.menu) == [
        ("Variables...", ""),
        ("Home view", "Home"),
        ("Face the xy plane", "1"),
        ("Face the xz plane", "2"),
        ("Face the yz plane", "3"),
        ("Rotate", "R"),
        ("View all", "A"),
        ("Double the box", "-"),
        ("Halve the box", "+"),
        ("Camera...", "C"),
        ("Grid...", "G"),
        ("Mesh", "M"),
        ("Show", ""),
        ("Copy image", "Ctrl+C"),
        ("Export...", "Ctrl+S"),
        ("Remove", ""),
        ("Clear", "Del"),
        ("Close", "Q"),
    ]
    assert _entries(_entry(deep.menu, "Show").menu()) == [
        ("Box", "B"),
        ("Axes", "O"),
        ("Axis names", "X"),
        ("Legend", "L"),
    ]
    # Keys dispatch through the same table, so a key does what its entry says.
    deep.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_1,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )
    assert deep.view.cameraParams()["elevation"] == actions.PLANES["xy"].elevation


def test_the_3d_menu_a_window_opens_is_the_description_rendered(deep):
    # As in 2D, the menu shows exactly what `plot.controls` says for the snapshot.
    deep.add(_surface("x*y"))
    deep.spin()
    deep.menu.aboutToShow.emit()
    assert _shown(deep.menu) == [
        (entry.label, entry.checked) for entry in controls.menu(deep.snapshot())
    ]
    assert ("Rotate", True) in _shown(deep.menu)


def test_the_3d_menu_lists_every_surface_under_remove(deep):
    entry = _entry(deep.menu, "Remove")
    deep.menu.aboutToShow.emit()
    # With no surfaces the submenu is disabled rather than omitted.
    assert not entry.isEnabled()
    one, two = _surface("x*y"), _surface("x+y", label="#2")
    one = deep.add(one)
    two = deep.add(two)
    deep.menu.aboutToShow.emit()
    listed = deep._remove_menu.actions()
    assert [action.text() for action in listed] == [one.named, two.named]
    assert entry.isEnabled()
    listed[0].trigger()
    assert deep.plots == [two]


def test_the_rotate_entry_is_read_off_the_timer_that_turns_the_picture(deep):
    rotate = _entry(deep.menu, "Rotate")
    deep.spin()
    deep.menu.aboutToShow.emit()
    assert rotate.isChecked()
    # The entry stops it, like `R`, since both are the same command.
    rotate.trigger()
    deep.menu.aboutToShow.emit()
    assert not rotate.isChecked()
    assert not deep._spin.isActive()


def test_the_menu_button_drops_the_menu_a_right_click_raises(deep):
    from pyqtgraph.Qt import QtWidgets

    # One menu, under the button or at the click, and the button runs no command.
    assert deep.menu_button.menu() is deep.menu
    instantly = QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
    assert deep.menu_button.popupMode() == instantly
    assert "Menu" not in {text for text, _ in _entries(deep.menu)}


def test_the_menu_button_is_drawn_as_three_lines_and_has_no_tooltip(qt, deep):
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    from rederive.plot.qt import theme

    deep.show()
    qt.processEvents()
    button = deep.menu_button
    assert button.text() == "" and button.accessibleName() == "Menu"
    # As tall as the buttons of words beside it, and as wide.
    clear = deep.buttons["clear"]
    assert button.height() == clear.height() == button.width()
    # The lines are painted in the color of the other buttons' words.
    picture = button.grab().toImage()
    colors = {
        QtGui.QColor(picture.pixel(x, y)).name()
        for x in range(picture.width())
        for y in range(picture.height())
    }
    assert theme.TEXT in colors
    # A tooltip event shows nothing, the window's or the toolbar's included.
    QtWidgets.QToolTip.hideText()
    middle = button.rect().center()
    QtWidgets.QApplication.sendEvent(
        button,
        QtGui.QHelpEvent(QtCore.QEvent.Type.ToolTip, middle, button.mapToGlobal(middle)),
    )
    qt.processEvents()
    assert not QtWidgets.QToolTip.isVisible() and QtWidgets.QToolTip.text() == ""


def test_the_toolbar_buttons_tooltips_name_their_keys(deep):
    names = ("view.all", "box.double", "box.halve", "mesh", "clear")
    assert [deep.buttons[name].toolTip() for name in names] == [
        "Fit the box to the plots (A)",
        "Double the box on every axis (-)",
        "Halve the box on every axis (+)",
        "Show surfaces as wireframe, without shading (M)",
        "Remove all plots (Del)",
    ]
    assert [deep.buttons[name].text() for name in names[1:3]] == ["×2", "÷2"]
    assert controls.control("clear", controls.FLAT).hint == "Remove all plots (Del)"


def test_the_show_entries_and_their_keys_are_one_toggle_each(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    def press(key):
        deep.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier
            )
        )

    def ticks():
        deep.menu.aboutToShow.emit()
        return [action.isChecked() for action in _entry(deep.menu, "Show").menu().actions()]

    deep.add(_surface("x*y"))
    show = _entry(deep.menu, "Show").menu()
    keys = QtCore.Qt.Key
    assert ticks() == [True, True, True, True]
    # Each entry does what its key does, and its tick follows however it changed.
    _entry(show, "Box").trigger()
    assert not deep.box.visible() and not deep.snapshot().boxed
    assert ticks() == [False, True, True, True]
    press(keys.Key_B)
    assert deep.box.visible() and ticks() == [True, True, True, True]
    _entry(show, "Axes").trigger()
    assert not deep.rays.visible() and ticks() == [True, False, True, True]
    press(keys.Key_O)
    assert deep.rays.visible() and ticks() == [True, True, True, True]
    press(keys.Key_X)
    assert not deep.snapshot().named and ticks() == [True, True, False, True]
    _entry(show, "Axis names").trigger()
    assert deep.snapshot().named and ticks() == [True, True, True, True]
    _entry(show, "Legend").trigger()
    assert not deep.legend.isVisibleTo(deep) and ticks() == [True, True, True, False]
    press(keys.Key_L)
    assert deep.legend.isVisibleTo(deep) and ticks() == [True, True, True, True]


def test_the_mesh_entry_the_mesh_button_and_m_are_one_toggle(deep):
    surface = deep.add(_surface("x*y"))
    mesh = _entry(deep.menu, "Mesh")

    def ticked():
        deep.menu.aboutToShow.emit()
        return mesh.isChecked()

    assert not ticked() and not deep.mesh_action.isChecked()
    mesh.trigger()
    assert surface.wire and deep.mesh_action.isChecked() and ticked()
    deep.mesh_action.trigger()
    assert not surface.wire and not deep.mesh_action.isChecked() and not ticked()
    _pressed_m(deep)
    assert surface.wire and deep.mesh_action.isChecked() and ticked()
    mesh.trigger()
    assert not surface.wire and not deep.mesh_action.isChecked() and not ticked()
    assert deep.session.adjustments == {"wire": False}


def test_view_all_is_pressable_while_the_window_has_a_plot(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    def press_a():
        deep.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_A,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )

    def enabled():
        deep.menu.aboutToShow.emit()
        entry = _entry(deep.menu, "View all")
        assert entry.isEnabled() == deep.all_action.isEnabled()
        return deep.all_action.isEnabled()

    # The button, the menu entry and the key agree: nothing to fit in an empty window.
    assert not enabled()
    surface = deep.add(_surface("x^2 + y^2"))
    assert enabled()
    plots_own = deep.box_now.z
    # A typed z is in force until the button, the key or an emptied field ends it.
    _typed_box(deep, z0="0", z1="10")
    deep.all_action.trigger()
    assert deep._fixed is None and deep.box_now.z == plots_own and enabled()
    _typed_box(deep, z0="0", z1="10")
    press_a()
    assert deep._fixed is None and deep.box_now.z == plots_own
    _typed_box(deep, z0="0", z1="10")
    _typed_box(deep, z1="")
    assert deep._fixed is None
    # With a shape in the window, any typed range fixes the box as typed.
    deep.add(_shape(SPHERE, label="#2"))
    _typed_box(deep, x0="-6")
    assert deep._fixed is not None and enabled()
    deep.all_action.trigger()
    assert deep._fixed is None
    deep.remove(surface)
    deep.clear()
    assert not enabled()


def test_the_box_doubles_and_halves_and_view_all_gives_it_back(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    def press(key, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
        deep.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers))

    keys = QtCore.Qt.Key
    sphere = deep.add(_shape(SPHERE))
    fitted = deep.box_now.spans
    # Doubled about its middle on every axis, as typed, so it holds through a plot.
    deep.buttons["box.double"].click()
    assert deep.box_now.spans == view.scaled(fitted, 2.0) == deep._fixed
    deep.add(_shape("[COS(s), SIN(s), t/10]", label="#2"))
    assert deep.box_now.spans == view.scaled(fitted, 2.0)
    # Halved by its button, and by `+`, typed with Shift or not, and doubled by `-`.
    deep.buttons["box.halve"].click()
    assert np.allclose(deep.box_now.spans, fitted)
    press(keys.Key_Plus, QtCore.Qt.KeyboardModifier.ShiftModifier)
    assert np.allclose(deep.box_now.spans, view.scaled(fitted, 0.5))
    press(keys.Key_Equal)
    assert np.allclose(deep.box_now.spans, view.scaled(fitted, 0.25))
    press(keys.Key_Minus)
    assert np.allclose(deep.box_now.spans, view.scaled(fitted, 0.5))
    # View all fits the box to the shapes again.
    deep.view_all()
    assert deep._fixed is None and deep.box_now.spans == fitted
    assert sphere.item.visible()
    # In a window of surfaces, x and y are the floor the surfaces are computed over,
    # which stays doubled, as typed.
    deep.clear()
    deep.reframe(VIEW, VIEW, VIEW)
    surface = deep.add(_surface("x*y"))
    deep.buttons["box.double"].click()
    assert (deep.xdomain, deep.ydomain) == ((-10.0, 10.0), (-10.0, 10.0))
    assert surface.xs[0] == -10.0 and surface.xs[-1] == 10.0
    deep.view_all()
    assert deep.box_now.x == (-10.0, 10.0) and deep.box_now.z == (-100.0, 100.0)
    # The menu has them with their keys.
    assert ("Double the box", "-") in _entries(deep.menu)
    # Halved toward a single number, the box stops where the numbers can't hold it,
    # and says so; it can be doubled back from there.
    deep.reframe((2.0, 4.0), (2.0, 4.0), (2.0, 4.0))
    for _ in range(60):
        deep.scale_box(0.5)
    narrowest = deep.box_now.x
    assert narrowest[0] < 3.0 < narrowest[1]
    assert deep.status.text() == "The box can't be halved any further"
    deep.scale_box(2.0)
    assert deep.box_now.x[1] - deep.box_now.x[0] == pytest.approx(
        2 * (narrowest[1] - narrowest[0])
    )


def test_a_box_is_doubled_and_halved_only_as_far_as_floats_hold_it():
    box = ((2.0, 4.0), (-5.0, 5.0), (-1.0, 1.0))
    assert view.scaled(box, 2.0) == ((1.0, 5.0), (-10.0, 10.0), (-2.0, 2.0))
    assert view.scaled(box, 0.5) == ((2.5, 3.5), (-2.5, 2.5), (-0.5, 0.5))
    halvings = 0
    while (smaller := view.scaled(box, 0.5)) is not None:
        box, halvings = smaller, halvings + 1
    # Stopped well before both ends of x are one number, which it could never leave.
    assert halvings < 40 and box[0][0] < 3.0 < box[0][1]
    assert view.scaled(((-1e308, 1e308),) * 3, 2.0) is None
    # A box typed that narrow, or fitted to points clustered far from zero, is not
    # halved further, but it is doubled.
    for narrow in (
        ((3.0, 3.000000001),) * 3,
        ((1e6, 1e6 + 1e-4), (-1.0, 1.0), (-1.0, 1.0)),
    ):
        assert view.scaled(narrow, 0.5) is None
        wider = view.scaled(narrow, 2.0)
        assert wider is not None
        assert wider[0][1] - wider[0][0] == pytest.approx(
            2 * (narrow[0][1] - narrow[0][0]), rel=1e-6
        )


def _typed_box(window, **texts):
    """Type into some of a 3D window's box fields and finish the edit."""
    for name, text in texts.items():
        window.fields[name].setText(text)
    window._edited()


def _shown_box(window):
    """The box as the toolbar shows it, as numbers."""
    return [float(window.fields[name].text()) for name in window.BOUNDS]


def test_the_camera_dialog_is_the_three_numbers_of_the_camera(deep):
    from rederive.plot import forms

    # A form of named fields for the camera position. It opens with the current
    # values, so changing one leaves the others.
    deep.add(_surface("x*y"))
    deep.inspector()
    sheet = deep._inspector
    assert set(sheet.fields) == {"azimuth", "elevation", "distance"}
    assert [button.role for button in forms.CAMERA.buttons] == [
        forms.Role.APPLY,
        forms.Role.CLOSE,
    ]
    assert sheet.fields["azimuth"].text() == str(int(actions.CAMERA.azimuth))
    box = deep.box_now.spans
    # Applying moves the camera, and the fields are expressions, as the box's are. The
    # box is left as it was, and autoscaled.
    sheet.fields["distance"].setText("SQRT(900)")
    sheet.answered(forms.Role.APPLY)
    assert deep.view.cameraParams()["distance"] == pytest.approx(30.0)
    assert deep.box_now.spans == box
    assert deep._fixed is None
    # A field that doesn't parse is refused with a message and the form reverts.
    sheet.fields["azimuth"].setText("(")
    sheet.answered(forms.Role.APPLY)
    assert deep.status.text() == forms.CAMERA_EXPRESSIONS
    assert sheet.fields["azimuth"].text() == str(int(actions.CAMERA.azimuth))
    # So is one that isn't worth a finite number.
    sheet.fields["distance"].setText("1/0")
    sheet.answered(forms.Role.APPLY)
    assert deep.status.text() == forms.NOT_NUMBERS
    assert deep.view.cameraParams()["distance"] == pytest.approx(30.0)
    # The camera stays a little way off the center, however near it is typed.
    sheet.fields["distance"].setText("-2")
    sheet.answered(forms.Role.APPLY)
    assert deep.view.cameraParams()["distance"] == pytest.approx(0.1)


def test_the_box_fields_set_the_box_and_an_emptied_one_gives_it_back(deep):
    from rederive.plot import forms

    # The fields show the box: the floor x^2 + y^2 is sampled over and its height.
    paraboloid = deep.add(_surface("x^2 + y^2"))
    assert _shown_box(deep) == pytest.approx([-5, 5, -5, 5, 0, 50], abs=0.02)
    # A higher end of y samples it anew over the floor typed, and z follows.
    _typed_box(deep, y1="50")
    assert deep.ydomain == (-5.0, 50.0)
    assert paraboloid.ys[-1] == pytest.approx(50.0)
    assert _shown_box(deep)[3:] == pytest.approx([50, 0, 2525], abs=0.1)
    assert deep._fixed is None
    # A typed z range cuts the surface there, and stays through the next plot.
    _typed_box(deep, y1="5", z0="0", z1="10")
    assert deep.box_now.z == (0.0, 10.0)
    assert _top(deep, paraboloid) == pytest.approx(10.0)
    deep.add(_surface("x*y", label="#2"))
    assert deep.box_now.z == (0.0, 10.0)
    assert deep.fields["z1"].text() == "10"
    # An emptied field gives the box back to the plots.
    _typed_box(deep, z1="")
    assert deep._fixed is None
    assert deep.box_now.z == pytest.approx((-25.0, 50.0), abs=0.01)
    assert deep.fields["z1"].text() == "50"
    # So does View all, from the menu or its key.
    _typed_box(deep, z0="-1", z1="1")
    assert deep.box_now.z == (-1.0, 1.0)
    deep._offered["view.all"].trigger()
    assert deep.box_now.z == pytest.approx((-25.0, 50.0), abs=0.01)
    assert deep.fields["z0"].text() == "-25"
    assert deep.status.text() != forms.NOT_NUMBERS


def test_a_field_typed_is_an_edit_however_near_what_it_showed(deep):
    # The paraboloid's lowest sample is a few hundredths above zero, a sliver of its
    # height, but typing zero there still fixes z.
    deep.add(_surface("x^2 + y^2"))
    assert deep.fields["z0"].text() != "0"
    _typed_box(deep, z0="0")
    assert deep.box_now.z == (0.0, 50.0)
    assert deep._fixed is not None


def test_a_tiny_box_reads_back_so_another_field_alone_can_be_typed(deep):
    # The box of a surface a few millionths high is written as `2.5*10^-6`, not in
    # e-notation, which the fields would read as a product with #e; so typing only x
    # applies it and leaves z alone.
    deep.add(_surface("x*y/10^7"))
    assert "*10^-6" in deep.fields["z1"].text()
    _typed_box(deep, x1="4")
    assert deep.xdomain == (-5.0, 4.0)
    assert deep.box_now.x == (-5.0, 4.0)
    assert deep._fixed is None


def test_a_narrow_box_far_from_zero_keeps_two_ends(deep):
    from rederive.plot import forms

    # Six digits would write both ends of z as `10^6`, an empty range; each end gets
    # the digits the span needs, so typing only x applies it.
    deep.add(_surface("10^6 + x*y/10^3"))
    assert (deep.fields["z0"].text(), deep.fields["z1"].text()) == (
        "999999.975",
        "1000000.025",
    )
    _typed_box(deep, x1="4")
    assert deep.status.text() != forms.BACKWARDS
    assert deep.xdomain == (-5.0, 4.0)
    assert deep._fixed is None


def _top(window, surface):
    """The highest z of a surface as drawn, in data units."""
    from rederive.plot.surface import WORLD

    up = surface.item.opts["meshdata"].vertexes()[:, 2].max()
    low, high = window.box_now.z
    return low + (up / WORLD + 0.5) * (high - low)


def test_a_box_typed_larger_shows_more_of_a_surface_cut_at_it(deep):
    # Beside a sphere, a paraboloid is cut at the box the sphere and the floor set;
    # typing a taller one shows more of it, and an emptied field gives the box back to
    # the plots.
    deep.add(_shape(SPHERE))
    paraboloid = deep.add(_surface("x^2 + 2*y^2 - 3", label="#2"))
    assert _top(deep, paraboloid) == pytest.approx(5.0, abs=0.01)
    assert _shown_box(deep) == pytest.approx([-5, 5] * 3, abs=0.01)
    _typed_box(deep, z0="-5", z1="20")
    assert deep.box_now.spans == ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 20.0))
    assert (deep.fields["z0"].text(), deep.fields["z1"].text()) == ("-5", "20")
    assert _top(deep, paraboloid) == pytest.approx(20.0)
    _typed_box(deep, x0="")
    assert [end for span in deep.box_now.spans for end in span] == pytest.approx(
        [-5.0, 5.0] * 3, abs=0.01
    )
    assert _top(deep, paraboloid) == pytest.approx(5.0, abs=0.01)


def test_a_surface_beside_a_wider_shape_covers_the_whole_floor(deep):
    # A sphere of radius 10 makes the box wider than the typed floor, and the
    # paraboloid beside it is sampled over the box's floor and cut at the box.
    paraboloid = deep.add(_surface("x^2 + y^2"))
    deep.add(_shape("[10*COS(s)*SIN(t), 10*SIN(s)*SIN(t), 10*COS(t)]", label="#2"))
    box = deep.box_now
    for span in box.spans:
        assert span == pytest.approx((-10.0, 10.0), abs=0.05)
    assert paraboloid.ground == (box.x, box.y)
    assert (paraboloid.xs[0], paraboloid.xs[-1]) == pytest.approx(box.x)
    assert (paraboloid.ys[0], paraboloid.ys[-1]) == pytest.approx(box.y)
    # The typed floor stays what it was, and the box falls back to it without the
    # sphere.
    assert (deep.xdomain, deep.ydomain) == ((-5.0, 5.0), (-5.0, 5.0))
    deep.remove(deep.plots[1])
    assert paraboloid.ground == ((-5.0, 5.0), (-5.0, 5.0))
    assert deep.box_now.spans[:2] == ((-5.0, 5.0), (-5.0, 5.0))
    assert deep.box_now.z == pytest.approx((0.0, 50.0), abs=0.02)


def test_a_plane_beside_a_wide_curve_spans_the_whole_floor(deep):
    deep.add(_shape("[8*COS(s), 8*SIN(s), s/4]", PlotKind.SPACE_CURVE, ("s",)))
    plane = deep.add(_surface("5 - y", label="#2"))
    box = deep.box_now
    assert box.x[1] - box.x[0] > 15
    assert (plane.xs[0], plane.xs[-1]) == pytest.approx(box.x)
    assert (plane.ys[0], plane.ys[-1]) == pytest.approx(box.y)


def test_a_sliver_of_a_surface_widens_the_box_without_sampling_without_end(
    deep, monkeypatch
):
    # A small sphere with a paraboloid that would leave nothing but a sliver of itself
    # in the box of the sphere and the floor: the box fits the paraboloid's heights
    # too, and is then wider than the floor the paraboloid was sampled over, which is
    # left so. Sampled over the wider floor, it would rise higher and widen the box
    # again.
    started = []
    start = deep._start
    monkeypatch.setattr(
        deep,
        "_start",
        lambda one, slid=False: (started.append(one.label), start(one, slid)),
    )
    deep.add(_shape("[COS(s)*SIN(t), SIN(s)*SIN(t), COS(t)]"))
    paraboloid = deep.add(_surface("x^2 + y^2 + 100", label="#2"))
    assert started == ["#1", "#2"]
    box = deep.box_now
    assert box.x[1] - box.x[0] > 40
    assert paraboloid.ground == ((-5.0, 5.0), (-5.0, 5.0))
    # Framing again changes nothing and samples nothing.
    deep._frame()
    assert started == ["#1", "#2"]
    assert deep.box_now == box


def test_a_box_wider_than_the_floor_moves_it_only_where_edited(deep):
    # A sphere of radius 7 makes the box wider than the typed floor, and the
    # paraboloid stands on the box's. Typing only z keeps the typed floor, and fixes
    # the box as shown; typing x moves the floor there, and samples it anew.
    deep.add(_shape("[7*COS(s)*SIN(t), 7*SIN(s)*SIN(t), 7*COS(t)]"))
    paraboloid = deep.add(_surface("x^2 + 2*y^2 - 3", label="#2"))
    shown = _shown_box(deep)
    assert shown[:4] == pytest.approx([-7, 7, -7, 7], abs=0.01)
    assert paraboloid.xs[0] == pytest.approx(shown[0])
    _typed_box(deep, z1="20")
    assert (deep.xdomain, deep.ydomain) == ((-5.0, 5.0), (-5.0, 5.0))
    assert deep.box_now.z[1] == 20.0
    assert paraboloid.xs[0] == pytest.approx(shown[0])
    _typed_box(deep, x0="-6")
    assert deep.xdomain == (-6.0, shown[1])
    assert deep.ydomain == (-5.0, 5.0)
    assert deep.box_now.x == (-6.0, shown[1])
    assert paraboloid.xs[0] == -6.0


def test_a_plane_through_an_implicit_sphere_stands_on_the_box_typed(deep):
    sphere = deep.add(_implicit("x^2 + y^2 + z^2 = 25"))
    plane = deep.add(_surface("y + 1", label="#2"))
    assert deep.box_now.spans == sphere.volume == (VIEW, VIEW, VIEW)
    assert plane.ground == (VIEW, VIEW)
    _typed_box(deep, x0="-3", x1="3", y0="-3", y1="3", z0="-3", z1="3")
    assert deep.box_now.spans == sphere.volume == ((-3.0, 3.0),) * 3
    assert plane.ground == ((-3.0, 3.0),) * 2
    assert (plane.ys[0], plane.ys[-1]) == (-3.0, 3.0)
    assert sphere.item.visible() and plane.item.visible()


def test_a_shape_alone_is_framed_by_the_box_fields(deep):
    deep.add(_shape("[5*COS(s)*SIN(t), 5*SIN(s)*SIN(t), 5*COS(t)]"))
    assert _shown_box(deep) == pytest.approx([-5, 5] * 3, abs=0.01)
    _typed_box(deep, x0="-6", x1="6", y0="-6", y1="6", z0="-6", z1="6")
    assert deep.box_now.spans == ((-6.0, 6.0),) * 3
    assert _shown_box(deep) == [-6, 6] * 3


def test_the_camera_dialog_follows_the_camera_while_it_is_open(deep):
    deep.inspector()
    sheet = deep._inspector
    was = sheet.fields["azimuth"].text()
    deep.face("xy")
    # The form also acts as a live readout.
    assert sheet.fields["azimuth"].text() != was
    assert sheet.fields["elevation"].text() == "90"


def test_a_right_click_that_stays_put_is_what_asks_for_the_3d_menu(deep):
    asked = []
    deep.view.asked.connect(lambda point: asked.append(point))
    _right_click(deep.view, (10.0, 10.0), (11.0, 10.0))
    assert len(asked) == 1
    # A right drag is not a click: it pans.
    _right_click(deep.view, (10.0, 10.0), (60.0, 40.0))
    assert len(asked) == 1


def _drag(view, button, modifiers=None, start=(100.0, 100.0), end=(130.0, 160.0)):
    """Drag in the view with `button` held, and return how far the center moved."""
    from pyqtgraph.Qt import QtCore, QtGui

    held = QtCore.Qt.KeyboardModifier.NoModifier if modifiers is None else modifiers
    was = QtGui.QVector3D(view.opts["center"])
    for kind, at, pressed in (
        (QtCore.QEvent.Type.MouseButtonPress, start, button),
        (QtCore.QEvent.Type.MouseMove, end, button),
        (QtCore.QEvent.Type.MouseButtonRelease, end, QtCore.Qt.MouseButton.NoButton),
    ):
        ev = QtGui.QMouseEvent(
            kind, QtCore.QPointF(*at), QtCore.QPointF(*at), button, pressed, held
        )
        handler = {
            QtCore.QEvent.Type.MouseButtonPress: view.mousePressEvent,
            QtCore.QEvent.Type.MouseMove: view.mouseMoveEvent,
            QtCore.QEvent.Type.MouseButtonRelease: view.mouseReleaseEvent,
        }[kind]
        handler(ev)
    moved = view.opts["center"] - was
    return (moved.x(), moved.y(), moved.z())


def test_every_button_but_the_left_alone_pans_the_3d_view_in_the_screen_plane(deep):
    from pyqtgraph.Qt import QtCore

    button = QtCore.Qt.MouseButton
    modifier = QtCore.Qt.KeyboardModifier
    deep.view.resize(400, 300)
    deep.view.setCameraPosition(azimuth=30, elevation=20)
    angles = (deep.view.opts["azimuth"], deep.view.opts["elevation"])
    shifted = _drag(deep.view, button.LeftButton, modifier.ShiftModifier)
    # Panning in the screen plane, a drag down the screen moves the center along z
    # too, where a pan across the floor would leave its height alone.
    assert shifted[2] != pytest.approx(0)
    for pressed, held in (
        (button.LeftButton, modifier.ControlModifier),
        (button.RightButton, None),
        (button.MiddleButton, None),
        (button.MiddleButton, modifier.ControlModifier),
    ):
        assert _drag(deep.view, pressed, held) == pytest.approx(shifted)
    # None of them turned the camera; the left button alone does.
    assert (deep.view.opts["azimuth"], deep.view.opts["elevation"]) == angles
    assert _drag(deep.view, button.LeftButton) == pytest.approx((0, 0, 0))
    assert (deep.view.opts["azimuth"], deep.view.opts["elevation"]) != angles


def _wheel(view, x, y, modifiers=None):
    """Turn the wheel over the view by the angle (`x`, `y`), in eighths of a degree."""
    from pyqtgraph.Qt import QtCore, QtGui

    at = QtCore.QPointF(50.0, 50.0)
    view.wheelEvent(
        QtGui.QWheelEvent(
            at,
            at,
            QtCore.QPoint(0, 0),
            QtCore.QPoint(x, y),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier if modifiers is None else modifiers,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
    )


def test_the_3d_wheel_moves_the_camera_on_its_vertical_turn_even_with_ctrl(deep):
    from pyqtgraph.Qt import QtCore

    moved = []
    deep.view.moved.connect(lambda: moved.append(True))
    distance, fov = deep.view.opts["distance"], deep.view.opts["fov"]
    # A two-finger scroll a little off vertical zooms by its vertical part alone.
    _wheel(deep.view, 10, 120)
    assert deep.view.opts["distance"] == pytest.approx(distance * 0.999**120)
    # Ctrl, which a pinch may arrive with, zooms the same and leaves the lens alone.
    _wheel(deep.view, 0, -120, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert deep.view.opts["distance"] == pytest.approx(distance)
    assert deep.view.opts["fov"] == fov
    assert len(moved) == 2


def test_a_trackpad_pinch_moves_the_3d_camera_nearer_and_further(deep):
    from pyqtgraph.Qt import QtCore, QtGui

    def pinch(value):
        at = QtCore.QPointF(50.0, 50.0)
        deep.view.event(
            QtGui.QNativeGestureEvent(
                QtCore.Qt.NativeGestureType.ZoomNativeGesture,
                QtGui.QPointingDevice.primaryPointingDevice(),
                2,
                at,
                at,
                at,
                value,
                QtCore.QPointF(0.0, 0.0),
            )
        )

    distance = deep.view.opts["distance"]
    pinch(0.1)
    assert deep.view.opts["distance"] < distance
    pinch(-0.1)
    assert deep.view.opts["distance"] == pytest.approx(distance)


# -- the active window ----------------------------------------------------------
#
# The active window is the one the user last touched, learned from the windows'
# activation events, and it decides how an expression is read. None of this draws, so it runs on a fake backend, which also
# confirms the session uses only what `plot.backend` defines.


@pytest.fixture
def registry():
    """A plot session over a fake backend with no toolkit.

    Tests which window an `Add` lands in and how the active window follows the user, so
    replies are return values and events are collected in a list.
    """
    from rederive.plot.session import PlotSession

    session = PlotSession(FakeBackend(), InlineExecutor())
    #: Every event the session has reported to the app.
    session.reported = []
    session.events = session.reported.append
    return session


@pytest.fixture
def windowed(qt):
    """The same session over the Qt backend, offscreen.

    Activation and the framing lock are handled by the window, not the session, so
    they need a real window.
    """
    from rederive.plot.qt.backend import QtBackend, ThreadExecutor
    from rederive.plot.session import PlotSession

    session = PlotSession(QtBackend(), ThreadExecutor())
    session.reported = []
    session.events = session.reported.append
    yield session
    for window in list(session.windows.values()):
        window.close()


def _landing(text, label, **keywords):
    """A curve `Add` request, as the app would send it."""
    return plots.Add(
        worksheet=1,
        node=parsed(text),
        context=Context(),
        kind=PlotKind.CURVE,
        label=label,
        text=text,
        options=plots.Options(variables=("x",)),
        **keywords,
    )


def test_a_closed_window_is_deleted_and_not_only_hidden(windowed, space, qt):
    # Qt would keep it, and with a 3D view its OpenGL context, until the driver ran out
    # of those and crashed the host.
    import shiboken6
    from pyqtgraph.Qt import QtCore

    for kind in (plots.WindowKind.THREE_D, plots.WindowKind.TWO_D):
        window = windowed.windows[windowed.open(kind).window]
        window.close()
        assert windowed.windows == {} and windowed.backend.windows == {}
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete.value
        )
        assert not shiboken6.isValid(window)


def test_an_answer_for_a_window_that_has_closed_is_dropped():
    from rederive.plot.session import PlotSession

    class Late(InlineExecutor):
        """An executor whose jobs are run when the test says so."""

        def wake(self):
            pass

        def run(self):
            super().wake()

    executor = Late()
    session = PlotSession(FakeBackend(), executor)
    number = session.open(plots.WindowKind.THREE_D).window
    heard = []

    def living(report):
        report(1)
        return 2

    session.sample((number, "shape"), living, heard.append, heard.append)
    executor.run()
    assert heard == [1, 2]

    def closing(report):
        session.windows[number].close()
        report(3)
        return 4

    session.sample((number, "shape"), closing, heard.append, heard.append)
    executor.run()
    assert session.windows == {}
    assert heard == [1, 2]


def test_a_plots_arrival_counts_as_a_touch(registry):
    placed = registry.add(_landing("SIN(x)", "#1"))
    assert placed == plots.Placed(1)
    window = registry.windows[1]
    assert window.current and window.presented == 1
    assert window.title == "SIN(x) - Rederive plot (current)"


def test_a_demonstrations_step_empties_the_window_first(registry):
    """In a gallery, each new picture replaces the previous one."""
    registry.add(_landing("SIN(x)", "#1"))
    registry.add(_landing("COS(x)", "#2"))
    landed = registry.add(_landing("TAN(x)", "#3", demonstrating=True))
    window = registry.windows[landed.window]
    assert [plot.label for plot in window.plots] == ["#3"]


def test_a_demonstrations_step_is_shown_without_taking_the_keyboard(registry):
    """A demonstration window doesn't take focus, since the program awaits a key.

    An ordinary plot window is brought to the front to be worked in and does take
    focus.
    """
    commanded = registry.windows[registry.add(_landing("SIN(x)", "#1")).window]
    assert commanded.presented == 1 and not commanded.quietly
    landed = registry.add(_landing("COS(x)", "#2", demonstrating=True))
    shown = registry.windows[landed.window]
    assert shown.presented == 2 and shown.quietly


def test_a_steps_camera_is_handed_to_the_window_it_lands_in(registry):
    """Each window decides what the camera means, a 2D one nothing, so a curve with one
    lands as any other does."""
    above = plots.Camera(elevation=90.0, azimuth=-90.0)
    landed = registry.add(_landing("SIN(x)", "#1", demonstrating=True, camera=above))
    window = registry.windows[landed.window]
    assert window.camera == above
    assert [plot.label for plot in window.plots] == ["#1"]
    registry.add(_landing("COS(x)", "#2", demonstrating=True))
    assert window.camera is None


def test_a_step_drawn_over_the_picture_keeps_the_step_that_replaced_it(registry):
    """A step drawn over the picture keeps the plots of the last step that cleared the
    window and loses the rest, so a run of them shows each over the same picture. A
    step not drawn over clears the window as usual."""

    def shown():
        return [plot.label for plot in window.plots]

    landed = registry.add(_landing("SIN(x)", "#1", demonstrating=True))
    window = registry.windows[landed.window]
    registry.add(_landing("COS(x)", "#2", demonstrating=True, over=True))
    assert shown() == ["#1", "#2"]
    registry.add(_landing("TAN(x)", "#3", demonstrating=True, over=True))
    assert shown() == ["#1", "#3"]
    registry.add(_landing("x", "#4", demonstrating=True))
    assert shown() == ["#4"]
    registry.add(_landing("x^2", "#5", demonstrating=True, over=True))
    assert shown() == ["#4", "#5"]


def test_a_step_drawn_over_a_window_no_step_cleared_is_drawn_alone(registry):
    """A user's plot is no picture of the demonstration's."""
    landed = registry.add(_landing("SIN(x)", "#1"))
    window = registry.windows[landed.window]
    registry.add(_landing("COS(x)", "#2", demonstrating=True, over=True))
    assert [plot.label for plot in window.plots] == ["#2"]


def test_a_steps_frame_is_handed_to_the_window_it_lands_in(registry):
    framed = plots.Frame(-4.5, 4.5, -4.0, 4.5)
    landed = registry.add(_landing("SIN(x)", "#1", demonstrating=True, frame=framed))
    window = registry.windows[landed.window]
    assert window.frame == framed
    registry.add(_landing("COS(x)", "#2", demonstrating=True))
    assert window.frame is None


def test_a_demonstration_that_is_over_lets_every_window_go(registry):
    """Releasing a demonstration releases all its windows, e.g. both 2D and 3D."""
    registry.add(_landing("SIN(x)", "#1", demonstrating=True))
    registry.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D, demonstrating=True))
    assert all(window.demonstrating for window in registry.windows.values())
    registry.handle(plots.Release(), lambda reply: None)
    assert not any(window.demonstrating for window in registry.windows.values())
    assert all(window.released == 1 for window in registry.windows.values())


def test_a_demonstration_that_ran_out_closes_the_windows_it_drew_in(registry):
    """Only demonstration windows close; a window opened for a user's plot stays."""
    theirs = registry.add(_landing("SIN(x)", "#1")).window
    shown = registry.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D)).window
    registry.add(_landing("TAN(x)", "#3", window=shown, demonstrating=True))
    registry.handle(plots.Release(finished=True), lambda reply: None)
    assert sorted(registry.windows) == [theirs]


def test_touching_a_window_makes_it_the_active_one(registry):
    one = registry.add(_landing("SIN(x)", "#1")).window
    two = registry.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D)).window
    assert registry.windows[two].current and not registry.windows[one].current
    registry.touched(one)
    assert registry.windows[one].current and not registry.windows[two].current
    assert registry.windows[one].title.endswith("(current)")
    # The next plot follows the touch.
    assert registry.add(_landing("TAN(x)", "#3")).window == one


def test_the_activation_event_is_what_makes_a_window_active(windowed, qt):
    # Activating a window (by click, raise or alt-tab) reaches the registry directly.
    one = windowed.add(_landing("SIN(x)", "#1")).window
    windowed.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D))
    windowed.windows[one].activateWindow()
    qt.processEvents()
    assert windowed.windows[one].current
    assert windowed.add(_landing("TAN(x)", "#3")).window == one


def test_closing_the_active_window_hands_it_to_the_last_activated_survivor(registry):
    one = registry.add(_landing("SIN(x)", "#1")).window
    two = registry.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D)).window
    three = registry.add(_landing("TAN(x)", "#3", window=plots.WindowKind.TWO_D)).window
    registry.touched(one)
    registry.touched(three)
    registry.windows[three].close()
    # Activity passes to the last-activated survivor, not the newest window.
    assert registry.windows[one].current and not registry.windows[two].current
    assert registry.add(_landing("x^2", "#4")).window == one


def _either(text, label, **keywords):
    """A request for an expression in x, which is a curve in the plane and the surface
    `z = f(x)` in space."""
    return _landing(
        text, label, subject=plots.Subject(parsed(text), ("x",)), **keywords
    )


def test_the_active_window_decides_how_an_expression_is_read(registry):
    flat = registry.add(_either("SIN(x)", "#1")).window
    solid = registry.add(_surfaced("x*y", "#2", window=plots.WindowKind.THREE_D)).window
    assert registry.add(_either("COS(x)", "#3")).window == solid
    assert [plot.kind for plot in registry.windows[solid].plots] == [PlotKind.SURFACE] * 2
    registry.touched(flat)
    assert registry.add(_either("TAN(x)", "#4")).window == flat
    assert [plot.kind for plot in registry.windows[flat].plots] == [PlotKind.CURVE] * 2


def test_only_the_active_window_is_marked(registry):
    flat = registry.add(_landing("SIN(x)", "#1")).window
    solid = registry.add(_surfaced("x*y", "#2", window=plots.WindowKind.THREE_D)).window
    assert registry.windows[solid].current and not registry.windows[flat].current
    registry.touched(flat)
    assert registry.windows[flat].current and not registry.windows[solid].current
    registry.windows[flat].close()
    assert registry.windows[solid].current


def test_an_expression_the_active_window_cannot_read_is_refused_with_the_remedy(
    registry,
):
    flat = registry.add(_landing("SIN(x)", "#1")).window
    refused = registry.add(_surfaced("x*y", "#2"))
    assert refused == plots.Refused("#2 needs a 3D window: Plot 3D opens one")
    assert [plot.label for plot in registry.windows[flat].plots] == ["#1"]
    assert sorted(registry.windows) == [flat]
    # With a 3D window open but not active, clicking it is the other remedy.
    registry.open(plots.WindowKind.THREE_D)
    registry.touched(flat)
    refused = registry.add(_surfaced("x*y", "#2"))
    assert refused == plots.Refused(
        "#2 needs a 3D window: click one, or Plot 3D for a new one"
    )


def test_an_opened_window_is_empty_and_takes_the_next_plot(registry):
    flat = registry.add(_either("SIN(x)", "#1")).window
    placed = registry.open(plots.WindowKind.THREE_D)
    solid = placed.window
    assert registry.windows[solid].kind is plots.WindowKind.THREE_D
    assert registry.windows[solid].plots == []
    assert registry.windows[solid].presented == 1
    assert registry.windows[solid].current and not registry.windows[flat].current
    assert registry.add(_either("COS(x)", "#2")).window == solid


def test_a_new_window_asked_for_by_kind_is_active_even_where_it_cannot_draw(registry):
    flat = registry.add(_landing("SIN(t)", "#1")).window
    refused = registry.add(_landing("SIN(t)", "#1", window=plots.WindowKind.THREE_D))
    assert refused == plots.Refused("#1 can't be drawn in a 3D window")
    solid = max(registry.windows)
    assert registry.windows[solid].kind is plots.WindowKind.THREE_D
    assert registry.windows[solid].plots == []
    assert registry.windows[solid].current and not registry.windows[flat].current


def test_replotting_replaces_only_in_the_window_drawn_in(registry):
    flat = registry.add(_either("SIN(x)", "#1")).window
    solid = registry.add(_either("SIN(x)", "#1", window=plots.WindowKind.THREE_D))
    assert solid == plots.Placed(2, replaced=False)
    again = registry.add(_either("COS(x)", "#1"))
    assert again == plots.Placed(2, replaced=True)
    assert [plot.text for plot in registry.windows[flat].plots] == ["SIN(x)"]
    assert [plot.kind for plot in registry.windows[flat].plots] == [PlotKind.CURVE]


def test_a_plot_for_a_window_that_is_not_there_is_refused_by_number(registry):
    registry.add(_landing("SIN(x)", "#1"))
    assert registry.add(_landing("COS(x)", "#2", window=7)) == plots.Refused(
        "there is no plot window 7"
    )


def test_a_curve_sent_to_a_surface_window_is_refused_in_words(registry):
    solid = registry.add(_surfaced("x*y", "#1")).window
    refused = registry.add(_landing("SIN(x)", "#2", window=solid))
    assert isinstance(refused, plots.Refused)
    assert refused.message == f"window {solid} is a 3D window"


def test_a_kind_no_window_draws_is_refused_before_a_window_is_opened(
    registry, monkeypatch
):
    # Every kind is drawn today, so this removes one from the drawn set. No window
    # must be opened for the refused plot.
    monkeypatch.setattr(plots, "DRAWN", frozenset({PlotKind.CURVE}))
    refused = registry.add(_surfaced("x*y", "#1"))
    assert refused == plots.Refused("surface plots are not implemented yet")
    assert registry.windows == {}


# -- the sticky preferences in the registry --------------------------------------
#
# The write-back half of section 7: a control changed in a window updates the
# preferences for the next plot, and the change is reported so the app can persist it.


def _surfaced(text, label, **keywords):
    """A surface `Add` request, as the app would send it."""
    return plots.Add(
        worksheet=1,
        node=parsed(text),
        context=Context(),
        kind=PlotKind.SURFACE,
        label=label,
        text=text,
        options=plots.Options(variables=("x", "y")),
        **keywords,
    )


def _points(text, label, **keywords):
    """A data plot `Add` request with no options of its own."""
    return plots.Add(
        worksheet=1,
        node=parsed(text),
        context=Context(),
        kind=PlotKind.DATA,
        label=label,
        text=text,
        **keywords,
    )


def test_a_toggle_left_in_one_window_shapes_the_next_data_plot(registry):
    first = registry.windows[registry.add(_points("[[1, 2], [3, 4]]", "#1")).window]
    assert first.plots[0].connected is False
    # A window reports a changed control...
    registry.adjusted(connected=True)
    registry.adjusted(point_size=8.0)
    # ...the session keeps the values for the next plot...
    assert registry.preferences == plots.Prefer(connected=True, point_size=8.0)
    # ...and tells the app, so the values persist.
    assert registry.reported[0] == plots.Preferred(plots.Prefer(connected=True))
    # A data plot without its own options uses them, even in a new window.
    fresh = registry.add(_points("[[5, 6], [7, 8]]", "#2", window=plots.WindowKind.TWO_D))
    arrived = registry.windows[fresh.window].plots[0]
    assert arrived.connected is True
    assert arrived.point_size == 8.0


def test_a_released_framing_lock_is_this_windows_alone(windowed):
    one = windowed.add(_landing("SIN(x)", "#1")).window
    windowed.windows[one].equal.trigger()
    assert not windowed.windows[one].equal.isChecked()
    # Nothing was kept or reported, and the next window opens with equal scales.
    assert windowed.preferences == plots.Prefer()
    assert windowed.reported == []
    two = windowed.add(_landing("COS(x)", "#2", window=plots.WindowKind.TWO_D)).window
    assert windowed.windows[two].equal.isChecked()


def test_what_was_handed_back_is_what_the_next_window_is_opened_with(registry):
    # Section 10's stickiness round trip: the session keeps an adjusted value, tells
    # the app, and builds the next window from the current preferences, which is the
    # only way preferences reach a window.
    registry.adjusted(grid=32)
    registry.adjusted(wire=True)
    assert registry.reported == [
        plots.Preferred(plots.Prefer(grid=32)),
        plots.Preferred(plots.Prefer(grid=32, wire=True)),
    ]
    registry.add(_surfaced("x*y", "#1", window=plots.WindowKind.THREE_D))
    opened = registry.backend.opened[-1]
    assert opened.preferences == plots.Prefer(grid=32, wire=True)


def test_the_grid_handed_back_is_the_next_surface_windows_grid(windowed, space):
    windowed.adjusted(grid=32)
    window = windowed._open(plots.WindowKind.THREE_D)
    assert window.grid == (32, 32)


def test_the_wire_handed_back_is_the_next_surface_windows_look(windowed, space):
    # The Qt side of the round trip: the window opens with the mesh box checked.
    windowed.adjusted(wire=True)
    window = windowed._open(plots.WindowKind.THREE_D)
    assert window.wired
    assert window.mesh_action.isChecked()


# -- the preferences -----------------------------------------------------------
#
# Sticky plot values live in the settings store. They must translate into the host's
# request, reach a host that may not be running yet, and serve as defaults for plots
# without their own options. None of this needs a window.


def test_the_preferences_translate_the_words_the_settings_hold():
    from rederive.model.plotting import preferences
    from rederive.model.settings import Settings

    settings = Settings()
    # The settings defaults match the request defaults, so an untouched session
    # behaves like one where a control was changed and changed back.
    assert preferences(settings) == plots.Prefer()
    settings.apply(
        {
            "PlotGrid": 128,
            "PlotPoints": "Connected",
            "PlotPointSize": 8,
            "PlotMesh": "Wire",
        }
    )
    assert preferences(settings) == plots.Prefer(
        grid=128, connected=True, point_size=8.0, wire=True
    )


def test_what_a_host_reports_round_trips_through_the_settings():
    from rederive.model.plotting import learned, preferences
    from rederive.model.settings import Settings

    reported = plots.Prefer(grid=32, connected=True, point_size=8.0, wire=True)
    settings = Settings()
    settings.apply(learned(reported))
    # The two translations are inverses, so the next host gets exactly what was set.
    assert preferences(settings) == reported


def test_the_preferences_travel_in_a_state_file():
    from rederive.model import state
    from rederive.model.plotting import preferences
    from rederive.model.settings import Settings

    written = Settings()
    written.apply({"PlotGrid": 32, "PlotPoints": "Connected", "PlotMesh": "Wire"})
    read = Settings()
    assert state.read(state.write(written), read) == (0, "")
    assert preferences(read) == plots.Prefer(grid=32, connected=True, wire=True)


def test_equal_scales_is_nobodys_setting_and_nothing_persists_it():
    # A new window always opens with equal scales and the 1:1 toggle is a one-off, so
    # there is no setting for it and nothing in the state file.
    from rederive.model import state
    from rederive.model.settings import DEFAULTS, Settings

    assert "PlotScales" not in DEFAULTS
    assert "PlotScales" not in state.write(Settings())


def test_a_plot_with_no_opinion_is_drawn_the_way_the_preferences_say():
    from rederive.plot.session import preferred

    request = plots.Add(
        worksheet=0,
        node=parsed("[[1, 2], [3, 4]]"),
        context=Context(),
        kind=PlotKind.DATA,
    )
    filled = preferred(request, plots.Prefer(connected=True, point_size=12.0))
    assert (filled.options.connected, filled.options.point_size) == (True, 12.0)


def test_a_plot_that_has_an_opinion_keeps_it():
    """Options set on a plot override preferences, so a chosen point size survives."""
    from rederive.plot.session import preferred

    request = plots.Add(
        worksheet=0,
        node=parsed("[[1, 2], [3, 4]]"),
        context=Context(),
        kind=PlotKind.DATA,
        options=plots.Options(connected=False, point_size=3.0),
    )
    assert preferred(request, plots.Prefer(connected=True, point_size=12.0)) is request


def test_the_preferences_go_in_front_of_the_next_request_and_only_once(monkeypatch):
    """A changed preference is sent with the next plot, not immediately.

    This lets the settings watcher call `prefer` from the event loop, and a session
    that never plots again starts no process.
    """
    from rederive.plot import proxy as proxy_module

    sent = []

    def delivering(self, request):
        sent.append(request)
        return plots.Placed(1)

    monkeypatch.setattr(proxy_module.PlotProxy, "_require", lambda self: None)
    monkeypatch.setattr(proxy_module.PlotProxy, "_deliver", delivering)
    proxy = proxy_module.PlotProxy()
    request = plots.Add(
        worksheet=0, node=parsed("SIN(x)"), context=Context(), kind=PlotKind.CURVE
    )
    proxy.prefer(plots.Prefer(grid=16))
    assert sent == []
    proxy.plot(request)
    assert sent == [plots.Prefer(grid=16), request]
    # A second plot doesn't resend it.
    proxy.plot(request)
    assert sent[2:] == [request]
    # Nor does setting the same preferences again.
    proxy.prefer(plots.Prefer(grid=16))
    proxy.plot(request)
    assert sent[3:] == [request]


def test_a_restarted_host_hears_the_preferences_again(monkeypatch):
    """A restarted host knows only the defaults, so preferences are resent with its
    first plot."""
    from rederive.plot import proxy as proxy_module

    sent = []

    class Alive:
        def is_alive(self):
            return True

    def spawning(self):
        self._replies[plots.READY] = plots.Done()
        self._process = Alive()
        self.starts += 1

    def delivering(self, request):
        sent.append(request)
        return plots.Placed(1)

    monkeypatch.setattr(proxy_module.PlotProxy, "_spawn", spawning)
    monkeypatch.setattr(proxy_module.PlotProxy, "_deliver", delivering)
    proxy = proxy_module.PlotProxy()
    request = plots.Add(
        worksheet=0, node=parsed("SIN(x)"), context=Context(), kind=PlotKind.CURVE
    )
    proxy.prefer(plots.Prefer(connected=True))
    proxy.plot(request)
    assert sent == [plots.Prefer(connected=True), request]
    # The host dies; the next plot starts a new one and resends the preferences.
    proxy._process = None
    proxy.plot(request)
    assert proxy.starts == 2
    assert sent[2:] == [plots.Prefer(connected=True), request]


# -- the Plot command in the algebra window ------------------------------------
#
# The app is driven with a fake proxy instead of a host, since this tests the wiring:
# which request a keystroke sends and what the message line says about the answer. The
# host is tested above, and starting one per test would require Qt for all of these.


class Answering:
    """A plot proxy that records what it was asked and answers plausibly."""

    def __init__(self, windows=(), refuse=None):
        self.sent = []
        self.windows = windows
        self.refuse = refuse
        self.events = None
        #: The reply to `add`; tests override it to report a replaced curve.
        self.placed = plots.Placed(1)
        #: How many times the app asked for window contents, which a plain plot must
        #: never do.
        self.described = 0
        #: Preferences received, newest last. The real proxy sends them with the next
        #: request; the app only has to hand them over.
        self.preferences = []
        #: How many times the app ended a demonstration (so its window no longer
        #: stays on top), and whether the last one ran to completion and closed it.
        self.released = 0
        self.finished = None

    def _answer(self, request):
        self.sent.append(request)
        if self.refuse is not None:
            raise PlotError(self.refuse)

    async def add(self, request):
        self._answer(request)
        return self.placed

    async def open(self, kind):
        self._answer(plots.Open(kind))
        return self.placed

    def describe(self):
        self.described += 1
        return self.windows

    def prefer(self, preferences):
        self.preferences.append(preferences)

    async def release(self, finished=False):
        self.released += 1
        self.finished = finished

    def shutdown(self):
        pass


@pytest.fixture
def app(monkeypatch):
    """The app, with a fake host that answers every request without drawing.

    `DISPLAY` is set explicitly, since without a display (e.g. on a build runner) the
    Plot command refuses outright. That refusal has its own test below.
    """
    from rederive.ui.app import RederiveApp

    monkeypatch.setenv("DISPLAY", ":0")
    made = RederiveApp()
    made.plots = Answering()
    return made


async def authored(pilot, app, text):
    app.session.author(text)
    await pilot.pause()


async def test_the_plot_menu_offers_three_words_with_plot_first(app):
    async with app.run_test() as pilot:
        await pilot.press("p")
        assert band(app) == [" PLOT: Plot 2D 3D"]
        assert highlighted(app) == "Plot"
        assert message(app) == "Enter option"


async def test_p_p_plots_the_highlighted_expression_with_no_question(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "SIN(x)")
        await pilot.press("p", "p")
        assert message(app) == "Plotting #1"
        request = app.plots.sent[0]
        assert request.label == "#1"
        assert request.text == "SIN(x)"
        assert request.kind is PlotKind.CURVE
        # No window given: the plot goes to the active window, which decides whether
        # it is the curve or the surface `z = SIN(x)`.
        assert request.window is None
        assert request.options.variables == ("x",)
        assert request.subject == plots.Subject(request.node, ("x",))
        # The submenu is done and the command menu is back.
        assert band(app)[0].startswith(" COMMAND:")


async def test_plot_2d_and_3d_open_a_window_and_draw_nothing(app):
    # Whether or not an expression is highlighted, the window is only opened, for the
    # plots that follow.
    async with app.run_test() as pilot:
        await pilot.press("p", "2")
        assert message(app) == "New 2D plot window"
        await authored(pilot, app, "SIN(x)")
        await pilot.press("p", "3")
        assert message(app) == "New 3D plot window"
        assert app.plots.sent == [
            plots.Open(plots.WindowKind.TWO_D),
            plots.Open(plots.WindowKind.THREE_D),
        ]


async def test_plotting_with_nothing_highlighted_is_refused(app):
    async with app.run_test() as pilot:
        await pilot.press("p", "p")
        assert message(app) == "Plot: no expression to plot"
        assert app.plots.sent == []


async def test_a_surface_is_sent_with_no_question_asked(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "x^2 - y^2")
        await pilot.press("p", "p")
        assert message(app) == "Plotting #1"
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SURFACE
        assert request.options.variables == ("x", "y")
        # No prompt: the window owns the surface's domain.
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_vector_of_surfaces_carries_the_text_of_every_element(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "[x + y, x - y]")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SURFACES
        assert request.options.texts == ("x + y", "x - y")


async def test_a_kind_no_window_draws_yet_is_refused_before_it_is_sent(app, monkeypatch):
    # Every kind is drawn today, so this removes one from the drawn set. The refusal
    # covers any future kind that classification knows before a window can draw it.
    monkeypatch.setattr(plots, "DRAWN", frozenset({PlotKind.CURVE}))
    async with app.run_test() as pilot:
        await authored(pilot, app, "x*y")
        await pilot.press("p", "p")
        assert message(app) == "Plot: surface plots are not implemented yet"
        assert app.plots.sent == []


async def test_an_expression_of_three_variables_is_sent_with_a_slider(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "a :epsilon Real (0, 2*pi]")
        await authored(pilot, app, "a*x*y")
        await pilot.press("p", "p")
        (request,) = app.plots.sent
        assert request.options.variables == ("x", "y")
        assert request.options.sliders == ("a",)
        (allowed,) = request.subject.allowed
        assert (allowed.name, allowed.low, allowed.closed_high) == ("a", 0.0, True)
        assert allowed.high == pytest.approx(2 * np.pi)


async def test_a_parametric_pair_is_sent_with_no_question_asked(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "[SIN(t), COS(t)]")
        await pilot.press("p", "p")
        # No prompt: it draws over one turn, and the range is adjusted in the plot
        # window's toolbar.
        assert message(app) == "Plotting #1"
        request = app.plots.sent[0]
        assert request.kind is PlotKind.PARAMETRIC
        assert request.options.variables == ("t",)
        # The parse state travels with the plot, so the window's range fields parse
        # bounds with the worksheet's grammar.
        assert request.state is app.session.state
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_plot_is_sent_without_asking_any_window_its_mode(app):
    async with app.run_test() as pilot:
        # Polar coordinates are a window's, so a univariate expression is always sent
        # as a curve, without a `Describe` round trip.
        await authored(pilot, app, "SIN(x)")
        await pilot.press("p", "p")
        assert app.plots.sent[0].kind is PlotKind.CURVE
        assert app.plots.described == 0


async def test_a_family_carries_the_text_of_every_element(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "[x, x^2, x^3, x^4]")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.FAMILY
        assert request.options.texts == ("x", "x^2", "x^3", "x^4")


async def test_three_expressions_in_one_variable_are_sent_as_one_space_curve(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "[x, x^2, x^3]")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SPACE_CURVE
        assert request.options.variables == ("x",)
        assert request.options.texts == ()


async def test_three_equations_are_still_a_family_of_three_curves(app):
    # Written as equations, the members of a three-vector are plotted one by one, which
    # is how to get three curves rather than a space curve.
    async with app.run_test() as pilot:
        await authored(pilot, app, "[y = x, y = x^2, y = x^3]")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.FAMILY
        assert request.options.texts == ("y = x", "y = x^2", "y = x^3")
        assert [member.kind for member in request.options.members] == [
            PlotKind.CURVE
        ] * 3


async def test_three_solved_equations_are_still_three_surfaces(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "[z = x*y, z = x + y, z = x - y]")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SURFACES
        assert request.options.texts == ("z = x*y", "z = x + y", "z = x - y")
        assert [member.kind for member in request.options.members] == [
            PlotKind.SURFACE
        ] * 3


async def test_a_matrix_of_triples_carries_the_text_of_every_row(app):
    async with app.run_test() as pilot:
        await authored(
            pilot,
            app,
            "[[s*COS(t), s*SIN(t), SQRT(s^2 - 1)], [s*COS(t), s*SIN(t), -SQRT(s^2 - 1)]]",
        )
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SURFACES
        assert len(request.options.texts) == 2
        assert [member.kind for member in request.options.members] == [
            PlotKind.PARAMETRIC_SURFACE
        ] * 2
        assert {member.variables for member in request.options.members} == {
            ("s", "t")
        }


@pytest.mark.parametrize(
    "text", ["SPHERE(2, s, t)", "TORUS(3, 1, s, t)", "CYLINDER(1, s, t)"]
)
async def test_a_shape_from_the_graphics_functions_is_one_parametric_surface(
    app, text
):
    # The utility file's shapes return three-vectors in their two angles, which plot
    # as the shape itself, in a box of one scale.
    async with app.run_test() as pilot:
        await authored(pilot, app, text)
        await pilot.press("p", "p")
        assert message(app) == "Plotting #1"
        request = app.plots.sent[0]
        assert request.kind is PlotKind.PARAMETRIC_SURFACE
        assert request.options.variables == ("s", "t")
        assert request.node.kind is Kind.VECTOR
        assert not request.pointwise


async def test_a_highlighted_subexpression_is_what_gets_plotted(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "SIN(x) + 3")
        # Right selects the first term.
        app.session.move_right()
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.label == "#1'"
        assert request.text == "SIN(x)"


async def test_a_program_the_simplification_cannot_settle_is_sent_as_written(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "f2(x) := IF(x < 0, PROG(a_ := -x, a_), x^2)")
        await authored(pilot, app, "f2(x)")
        await pilot.press("p", "p")
        assert message(app) == "Plotting #2"
        request = app.plots.sent[0]
        # A curve in x, evaluated point by point: `a_` is the program's own.
        assert request.kind is PlotKind.CURVE
        assert request.options.variables == ("x",)
        assert request.pointwise
        assert request.node == app.session.entries[1].node


@pytest.mark.parametrize("text", ["z = x*y", "z = g(y)"])
async def test_an_assigned_x_is_no_axis_of_z_solved_in_y(app, text):
    # Closed form, `z = x*y` is `z = 3*y`; point by point, `z = g(y)` returns the
    # assigned x below 15. Each is a surface constant along the first axis, which x
    # doesn't name.
    async with app.run_test() as pilot:
        await authored(pilot, app, "x := 3")
        await authored(pilot, app, "g(t) := PROG(IF(t < 15, RETURN x), t)")
        await authored(pilot, app, text)
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        assert request.kind is PlotKind.SURFACE
        first, second = request.options.variables
        assert (second, request.options.vertical) == ("y", "z")
        assert first not in ("x", "y", "z")


async def test_what_simplifies_to_a_closed_form_is_sent_simplified(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "g(n) := PROG(k_ := n^2, k_ + 1)")
        await authored(pilot, app, "VECTOR([k, g(k)], k, 1, 3)")
        await pilot.press("p", "p")
        request = app.plots.sent[0]
        # A data plot of the program's values, which as written is a call.
        assert request.kind is PlotKind.DATA
        assert not request.pointwise
        assert request.text == "VECTOR([k, g(k)], k, 1, 3)"


async def test_a_plot_that_replaces_a_curve_says_replotting(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "SIN(x)")
        # The host reports a replaced curve, and the message says so.
        app.plots.placed = plots.Placed(1, replaced=True)
        await pilot.press("p", "p")
        assert message(app) == "Replotting #1"


# -- the plot galleries -------------------------------------------------------
#
# The original shipped three files of captioned expressions to look at. They work like
# demonstrations, except each step's expression is plotted rather than simplified. The
# page's demo menu runs them.


@pytest.fixture
def gallery(tmp_path):
    path = tmp_path / "plot2d.mth"
    path.write_text('"A spike:"\n\n2*SIN(x)\n\n"A saddle:"\n\ny^2-x^2\n')
    return path


async def test_a_gallery_draws_one_step_at_a_time(app, gallery):
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        # The caption replaces the menu band and waits there.
        assert band(app) == [" A spike:"]
        # The message line is a demonstration's, not the Plot command's.
        assert message(app) == (
            "Press any key to continue, END to run to the end, ESC to stop"
        )
        request = app.plots.sent[0]
        assert request.label == "#1"
        assert request.kind is PlotKind.CURVE
        # A gallery draws in a window of its own, never in the user's.
        assert request.window is plots.WindowKind.TWO_D
        await pilot.press("space")
        assert band(app) == [" A saddle:"]
        # The second step is a surface, and opens a 3D window.
        assert app.plots.sent[1].kind is PlotKind.SURFACE
        assert app.plots.sent[1].window is plots.WindowKind.THREE_D
        # After the last step, the command menu returns.
        await pilot.press("space")
        assert band(app)[0].startswith(" COMMAND:")
        assert message(app) == "Enter option"


async def test_a_gallerys_later_steps_go_to_the_window_it_opened(app, tmp_path):
    path = tmp_path / "plot2d.mth"
    path.write_text('"One:"\n\nSIN(x)\n\n"Two:"\n\nCOS(x)\n\n"Three:"\n\nTAN(x)\n')
    app.plots.placed = plots.Placed(7)
    async with app.run_test() as pilot:
        app.demonstrate(str(path), plotting=True)
        await pilot.pause()
        await pilot.press("space")
        # Once the user closes it, the next step opens a window again.
        app._plot_event(plots.Closed(7))
        await pilot.press("space")
        assert [request.window for request in app.plots.sent] == [
            plots.WindowKind.TWO_D,
            7,
            plots.WindowKind.TWO_D,
        ]


async def test_a_gallery_that_ran_out_takes_its_window_with_it(app, gallery):
    """A finished gallery closes its window."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        assert app.plots.released == 0
        await pilot.press("space", "space")
        await pilot.pause()
        assert (app.plots.released, app.plots.finished) == (1, True)


async def test_a_gallery_somebody_stopped_leaves_its_picture_standing(app, gallery):
    """Esc stops the gallery but keeps the current picture open."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert (app.plots.released, app.plots.finished) == (1, False)


async def test_a_gallery_left_for_another_demonstration_lets_its_window_go(
    app, gallery, tmp_path
):
    """The page's demo menu, chosen over a paused gallery, ends it as Esc does."""
    path = tmp_path / "show.dmo"
    path.write_text("; adds two numbers\n2 + 3\n")
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        app.demonstrate(str(path))
        await pilot.pause()
        assert (app.plots.released, app.plots.finished) == (1, False)
        assert band(app) == [" adds two numbers"]


@pytest.fixture
def abortable(app):
    """The app with the engine in a worker process, as shipped, where Esc stops it."""
    from rederive.engine.remote import RemoteEngine
    from rederive.ui.app import RederiveApp

    engine = RemoteEngine()
    # Before the app runs, as the program starts it: the first worker can't be spawned
    # once Textual has replaced the standard streams.
    engine.start()
    made = RederiveApp(Session(runner=engine))
    made.plots = app.plots
    made.session.author("spin(x, k_) := PROG(k_ := 0, LOOP(k_ :+ 1))")
    yield made
    engine.shutdown()


async def until(pilot, condition, patience=60.0):
    """Wait for the worker process's part in `condition`."""
    for _ in range(int(patience / 0.05)):
        if condition():
            return
        await pilot.pause(0.05)
    raise AssertionError(f"still saying {message(pilot.app)!r}")


async def test_esc_stops_a_plot_that_never_gets_past_simplifying(abortable):
    app = abortable
    async with app.run_test() as pilot:
        # The same entry is plotted, then plotted again once its function never ends.
        app.session.author("f(x) := x^2")
        await authored(pilot, app, "f(x)")
        await pilot.press("p", "p")
        await until(pilot, lambda: message(app) == "Plotting #3")
        app.session.author("f(x) := spin(x)")
        app.session.selected = 2
        await pilot.press("p", "p")
        # The clock says that the app is computing.
        await until(pilot, lambda: message(app).startswith("Plotting: "))
        await pilot.press("escape")
        await until(pilot, lambda: message(app) == "Plot: Aborted")
        assert band(app)[0].startswith(" COMMAND:")
        assert len(app.plots.sent) == 1
        await authored(pilot, app, "x^3")
        await pilot.press("p", "p")
        await until(pilot, lambda: len(app.plots.sent) == 2)


async def test_esc_stops_a_gallery_at_a_step_that_never_gets_past_simplifying(
    abortable, tmp_path
):
    app = abortable
    path = tmp_path / "plot2d.mth"
    path.write_text('"Endless:"\n\nspin(x)\n\n"A parabola:"\n\nx^2\n')
    async with app.run_test() as pilot:
        app.demonstrate(str(path), plotting=True)
        await until(pilot, lambda: message(app).startswith("Plotting: "))
        await pilot.press("escape")
        await until(pilot, lambda: message(app).startswith("Aborted after"))
        assert band(app)[0].startswith(" COMMAND:")
        assert app.plots.sent == []
        # Named again, the gallery goes on from the next step.
        app.demonstrate(str(path), plotting=True)
        await until(pilot, lambda: len(app.plots.sent) == 1)
        assert band(app) == [" A parabola:"]


async def test_a_worksheets_picks_are_drawn_as_a_gallery(app):
    """Each is plotted under its caption, without the text of the worksheet. The
    definition it names comes in the same step."""
    sheet = Sheet(state=["wave(x):=SIN(x)"])
    sheet.text(rtf("A long introduction."))
    sheet.expression("x^3")
    sheet.expression("wave(x)")
    picks = (Pick(2, "A wave", ("wave",)), Pick(1, "A cubic"))
    async with app.run_test() as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        await until(pilot, lambda: len(app.plots.sent) == 1)
        await pilot.pause()
        assert band(app) == [" A wave"]
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 2)
        await pilot.pause()
        assert band(app) == [" A cubic"]
        assert [request.label for request in app.plots.sent] == ["#2", "#3"]
        assert [entry.text for entry in app.session.entries] == [
            "wave(x) := SIN(x)",
            "wave(x)",
            "x^3",
        ]
        await pilot.press("space")
        await pilot.pause()
        assert (app.plots.released, app.plots.finished) == (1, True)


async def test_a_picks_note_is_shown_with_its_plot_at_one_key(app):
    """A note that fits comes on the key that plots, with the definitions after it, and
    End runs on past the notes still to come."""
    sheet = Sheet(state=["wave(x):=SIN(x)"])
    sheet.expression("x^3")
    sheet.expression("wave(x)")
    sheet.expression("x^2")
    picks = (
        Pick(2, "A wave", ("wave",), note="wave is a sine.\nIt repeats."),
        Pick(1, "A cubic", note="A cubic."),
        Pick(3, "A parabola", note="A parabola."),
    )
    async with app.run_test() as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        await until(pilot, lambda: len(app.plots.sent) == 1)
        await until(pilot, lambda: message(app).startswith("Press any key"))
        assert band(app) == [" A wave"]
        texts = [
            entry.prose.text if isinstance(entry, Note) else entry.text
            for entry in app.session.entries
        ]
        assert texts == ["wave is a sine.\nIt repeats.", "wave(x) := SIN(x)", "wave(x)"]
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 2)
        assert app.session.entries[-2].prose.text == "A cubic."
        await until(pilot, lambda: message(app).startswith("Press any key"))
        await pilot.press("end")
        await until(pilot, lambda: len(app.plots.sent) == 3)
        assert app.session.entries[-2].prose.text == "A parabola."
        assert [request.label for request in app.plots.sent] == ["#2", "#3", "#4"]


async def test_a_caption_that_wraps_the_band_does_not_stop_the_gallery(app):
    """A caption longer than the band is wide grows the band and shortens the pane
    after the step was placed in it, leaving the pane a row short of the bottom: a key
    shows the rest, and the next goes on to the next step."""
    sheet = Sheet()
    for power in range(1, 31):
        sheet.expression(f"x^{power}")
    long = "RPOLY makes a square and STR stretches it: diamonds on a spiral cone"
    picks = tuple(Pick(power, "Short") for power in range(1, 29)) + (
        Pick(29, long),
        Pick(30, "Last"),
    )
    async with app.run_test(size=(38, 42)) as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        for step in range(1, 30):
            await until(pilot, lambda: len(app.plots.sent) == step)
            await until(pilot, lambda: message(app).startswith("Press any key"))
            await pilot.pause()
            await pilot.press("space")
        for _ in range(3):
            if len(app.plots.sent) == 30:
                break
            await pilot.pause()
            await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 30, patience=5.0)
        assert band(app) == [" Last"]


async def test_a_picks_frame_and_over_come_with_its_steps_plot(app):
    sheet = Sheet()
    sheet.expression("SIN(x)")
    sheet.expression("COS(x)")
    framed = plots.Frame(-4.5, 4.5, -4.0, 4.5)
    picks = (Pick(1, "A wave", frame=framed), Pick(2, "Another", over=True))
    async with app.run_test() as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        await until(pilot, lambda: len(app.plots.sent) == 1)
        first = app.plots.sent[0]
        assert (first.frame, first.over) == (framed, False)
        await until(pilot, lambda: message(app).startswith("Press any key"))
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 2)
        second = app.plots.sent[1]
        assert (second.frame, second.over, second.window) == (None, True, 1)


async def test_a_step_drawn_over_a_closed_picture_draws_the_picture_again(app):
    """Esc in the window closes the picture a step is drawn over, which the step means
    nothing without: the next step drawn over it draws it again in a new window, with
    its frame, and then itself in that window."""
    sheet = Sheet()
    sheet.expression("SIN(x)")
    sheet.expression("COS(x)")
    sheet.expression("TAN(x)")
    framed = plots.Frame(-4.5, 4.5, -4.0, 4.5)
    picks = (
        Pick(1, "A wave", frame=framed),
        Pick(2, "Over it", over=True),
        Pick(3, "Over it too", over=True),
    )
    async with app.run_test() as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        await until(pilot, lambda: message(app).startswith("Press any key"))
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 2)
        await until(pilot, lambda: message(app).startswith("Press any key"))
        app._plot_event(plots.Closed(1))
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 4)
        ground, over = app.plots.sent[2:]
        assert (ground.label, ground.window, ground.over) == (
            "#1",
            plots.WindowKind.TWO_D,
            False,
        )
        assert ground.frame == framed and ground.demonstrating
        assert (over.label, over.window, over.over) == ("#3", 1, True)


async def test_a_picks_camera_comes_with_its_steps_plot(app):
    sheet = Sheet()
    sheet.expression("x*y")
    sheet.expression("x^2-y^2")
    above = plots.Camera(elevation=90.0, azimuth=-90.0)
    picks = (Pick(1, "A saddle", camera=above), Pick(2, "Another"))
    async with app.run_test() as pilot:
        app.demonstrate(
            "patterns.dfw", plotting=True, contents=sheet.bytes(), picks=picks
        )
        await until(pilot, lambda: len(app.plots.sent) == 1)
        assert app.plots.sent[0].camera == above
        await until(pilot, lambda: message(app).startswith("Press any key"))
        await pilot.press("space")
        await until(pilot, lambda: len(app.plots.sent) == 2)
        assert app.plots.sent[1].camera is None


async def test_a_worksheet_paused_as_a_whole_is_not_the_gallery_picked_from_it(app):
    """Each way of running the file starts from its first step over the other, and
    resumes where it was itself paused."""
    sheet = Sheet()
    sheet.expression("1+1")
    sheet.expression("x^2")
    sheet.expression("x^3")
    contents = sheet.bytes()
    picks = (Pick(2, "A parabola"), Pick(3, "A cubic"))
    whole = partial(app.demonstrate, "patterns.dfw", contents=contents)
    picked = partial(whole, plotting=True, picks=picks)
    async with app.run_test() as pilot:
        whole()
        await until(pilot, lambda: len(app.session.entries) == 2)
        await until(pilot, lambda: message(app).startswith("Press any key"))
        await pilot.press("escape")
        picked()
        await until(pilot, lambda: len(app.plots.sent) == 1)
        await until(pilot, lambda: band(app) == [" A parabola"])
        await pilot.press("escape")
        picked()
        await until(pilot, lambda: len(app.plots.sent) == 2)
        await until(pilot, lambda: band(app) == [" A cubic"])
        await pilot.press("escape")
        picked()
        await until(pilot, lambda: len(app.plots.sent) == 3)
        await until(pilot, lambda: band(app) == [" A parabola"])
        await pilot.press("escape")
        before = len(app.session.entries)
        whole()
        await until(pilot, lambda: len(app.session.entries) == before + 2)
        assert [entry.text for entry in app.session.entries[before:]] == ["1 + 1", "2"]
        assert len(app.plots.sent) == 3


async def test_a_script_has_no_window_to_let_go_of(app, tmp_path):
    """A non-plot script sends no release, which would needlessly start a host."""
    path = tmp_path / "show.dmo"
    path.write_text("; adds two numbers\n2 + 3\n")
    async with app.run_test() as pilot:
        app.demonstrate(str(path))
        await pilot.pause()
        await pilot.press("space")
        assert app.plots.released == 0


async def test_a_key_pressed_in_the_picture_steps_the_gallery(app, gallery):
    """A key pressed in the plot window advances the gallery, as one in the app does."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        app._plot_event(plots.Stepped())
        await pilot.pause()
        assert band(app) == [" A saddle:"]


async def test_a_key_from_a_window_with_nothing_waiting_is_dropped(app, gallery):
    """A key that arrives over the pipe after the demonstration ended is ignored."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        await pilot.press("escape")
        app._plot_event(plots.Stepped())
        assert band(app)[0].startswith(" COMMAND:")


async def test_a_window_closed_under_a_step_does_not_step_it(app, gallery):
    """Closing a plot window must not advance the demonstration.

    Most desktops pass the closing click through to the program underneath, where a
    demonstration would take it as a step. The window's close report lets the app
    ignore that click.
    """
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        app._plot_event(plots.Closed(1))
        await pilot.click(content(app), offset=(2, 0))
        assert band(app) == [" A spike:"]
        assert len(app.plots.sent) == 1
        # The next click advances as usual.
        await pilot.click(content(app), offset=(2, 0))
        assert band(app) == [" A saddle:"]


async def test_a_window_closed_with_no_demonstration_waiting_is_nothing(app, gallery):
    """Without a waiting demonstration, a close report doesn't swallow a later click."""
    async with app.run_test() as pilot:
        app._plot_event(plots.Closed(1))
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        await pilot.click(content(app), offset=(2, 0))
        assert band(app) == [" A saddle:"]


async def test_a_gallery_step_is_the_only_picture_the_window_keeps(app, gallery):
    """Each gallery step replaces the previous picture, since they are unrelated."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        await pilot.press("space")
        assert [request.demonstrating for request in app.plots.sent] == [True, True]


async def test_a_gallery_line_that_will_not_draw_is_walked_past(app, gallery):
    """An unplottable line is skipped, like an unparseable one."""
    gallery.write_text('"Not a picture:"\n\n[[1, 2, 3, 4]]\n\n"A spike:"\n\n2*SIN(x)\n')
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        assert band(app) == [" A spike:"]
        assert [request.text for request in app.plots.sent] == ["2*SIN(x)"]


async def test_a_gallery_leaves_its_expressions_on_the_worksheet(app, gallery):
    """Every step is authored into the worksheet, so it can be replotted."""
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        await pilot.press("space", "space")
        assert [entry.text for entry in app.session.entries] == ["2*SIN(x)", "y^2 - x^2"]


async def test_a_gallery_without_a_display_is_refused_as_a_plot_is(
    app, gallery, monkeypatch
):
    import rederive.ui.app as app_module

    monkeypatch.setattr(app_module, "available", lambda: False)
    async with app.run_test() as pilot:
        app.demonstrate(str(gallery), plotting=True)
        await pilot.pause()
        assert message(app) == "Plot: needs a graphical display"
        assert app.plots.sent == []
        assert app.session.entries == []


async def test_plotting_without_a_display_is_refused_but_still_offered(
    app, monkeypatch
):
    import rederive.ui.app as app_module

    monkeypatch.setattr(app_module, "available", lambda: False)
    async with app.run_test() as pilot:
        await authored(pilot, app, "SIN(x)")
        await pilot.press("p", "p")
        assert message(app) == "Plot: needs a graphical display"
        assert app.plots.sent == []


async def test_the_options_plot_screen_is_gone(app):
    async with app.run_test() as pilot:
        # There is no Options Plot screen: sticky values are set by the plot windows'
        # controls, so the menu doesn't offer it and `l` does nothing.
        await pilot.press("o")
        assert band(app) == [
            " OPTIONS: Color Defaults Input Mute Notation Output Precision Radix"
        ]
        await pilot.press("l")
        assert band(app) == [
            " OPTIONS: Color Defaults Input Mute Notation Output Precision Radix"
        ]


async def test_a_control_the_host_reports_becomes_the_sticky_default(app):
    async with app.run_test() as pilot:
        app._plot_event(
            plots.Preferred(
                plots.Prefer(grid=32, connected=True, point_size=8.0, wire=True)
            )
        )
        await pilot.pause()
        # The values go to the settings store, which outlives the host and is saved in
        # state files...
        assert app.settings["PlotGrid"] == 32
        assert app.settings["PlotPoints"] == "Connected"
        assert app.settings["PlotPointSize"] == 8
        assert app.settings["PlotMesh"] == "Wire"
        # ...and are handed back to the proxy for any future host.
        assert app.plots.preferences[-1] == plots.Prefer(
            grid=32, connected=True, point_size=8.0, wire=True
        )
        # Nothing is authored or announced; the user is looking at the control.
        assert app.session.entries == []


async def test_what_a_host_reported_is_what_a_state_file_carries(app, tmp_path):
    async with app.run_test() as pilot:
        app._plot_event(
            plots.Preferred(plots.Prefer(connected=True, point_size=8.0, wire=True))
        )
        await pilot.pause()
        path = tmp_path / "kept.ini"
        app.session.save_state(path)
        lines = path.read_text().splitlines()
        assert "PlotPoints := Connected" in lines
        assert "PlotPointSize := 8" in lines
        assert "PlotMesh := Wire" in lines


async def test_a_state_file_that_moves_a_preference_reaches_the_plots(app, tmp_path):
    async with app.run_test() as pilot:
        app.settings.apply({"PlotPoints": "Connected", "PlotPointSize": 9})
        path = tmp_path / "kept.ini"
        app.session.save_state(path)
        app.settings.apply({"PlotPoints": "Discrete", "PlotPointSize": 5})
        assert app.session.load_state(path) == 0
        await pilot.pause()
        assert app.plots.preferences[-1] == plots.Prefer(connected=True, point_size=9.0)


async def test_a_curve_the_host_could_not_draw_reaches_the_message_line(app):
    async with app.run_test() as pilot:
        app._plot_event(plots.Trouble(1, "#3", "no numeric reading of FOO"))
        await pilot.pause()
        assert message(app) == "Plot: #3: no numeric reading of FOO"


async def test_a_point_sent_home_is_authored_into_its_worksheet(app):
    async with app.run_test() as pilot:
        app._plot_event(plots.Traced(id(app.session), "[1.570796, 1.000000]"))
        await pilot.pause()
        [entry] = app.session.entries
        # This enters exactly what pasting the Ctrl-C text on the author line would.
        assert entry.text == Session().author("[1.570796, 1.000000]").text
        assert message(app) == "Entered [1.570796, 1.000000] as #1"


async def test_a_point_lands_in_its_own_worksheet_not_the_active_one(app):
    async with app.run_test() as pilot:
        # An overlay makes a second worksheet active; the point still goes to the
        # worksheet its plot came from.
        first = app.session
        app.windows.open(app.windows.kind, first.copy())
        assert app.session is not first
        app._plot_event(plots.Traced(id(first), "[1.000000, 2.000000]"))
        await pilot.pause()
        assert len(first.entries) == 1
        assert app.session.entries == []
        assert message(app) == "Entered [1.000000, 2.000000] as #1"


async def test_a_point_from_a_closed_worksheet_finds_the_active_one(app):
    async with app.run_test() as pilot:
        # The plot's worksheet (an overlay) has since closed, so the point lands in the
        # active worksheet rather than being dropped.
        app._plot_event(plots.Traced(-1, "[1.000000, 2.000000]"))
        await pilot.pause()
        assert len(app.session.entries) == 1
        assert message(app) == "Entered [1.000000, 2.000000] as #1"


async def test_a_point_arriving_mid_edit_leaves_the_line_standing(app):
    async with app.run_test() as pilot:
        # With a half-typed Author line, the entry is added and the prompt is left
        # untouched; F3 can bring the point into the line.
        await pilot.press("a", "s", "i", "n")
        app._plot_event(plots.Traced(id(app.session), "[1.000000, 2.000000]"))
        await pilot.pause()
        assert len(app.session.entries) == 1
        assert message(app) == "Entered [1.000000, 2.000000] as #1"
        assert prompt(app) == ("AUTHOR expression:", "sin")


async def test_a_point_arriving_mid_command_waits_its_turn(app):
    from rederive.ui.app import MODE_COMPUTE, MODE_MENU

    async with app.run_test() as pilot:
        # While a command computes, its thread owns the worksheets, so the point waits.
        app.mode = MODE_COMPUTE
        app._plot_event(plots.Traced(id(app.session), "[1.000000, 2.000000]"))
        await pilot.pause()
        assert app.session.entries == []
        app.mode = MODE_MENU
        for _ in range(100):
            await asyncio.sleep(0.05)
            await pilot.pause()
            if app.session.entries:
                break
        assert len(app.session.entries) == 1
        assert message(app) == "Entered [1.000000, 2.000000] as #1"


async def test_a_point_sent_home_is_a_step_of_its_own(app):
    async with app.run_test() as pilot:
        # Sent while an Author line is half typed, the point is undone apart from the
        # line, which is entered after it.
        await pilot.press("a", "s", "i", "n")
        app._plot_event(plots.Traced(id(app.session), "[1.000000, 2.000000]"))
        await pilot.pause()
        await pilot.press("enter", "ctrl+z")
        assert message(app) == "Undid Author"
        assert len(app.session.entries) == 1
        await pilot.press("ctrl+z")
        assert message(app) == "Undid Trace point"
        assert app.session.entries == []


async def test_undo_leaves_the_plot_windows_as_they_are(app):
    async with app.run_test() as pilot:
        await pilot.press("a", *"SIN(x)", "enter")
        await pilot.press("p", "p")
        await pilot.press("ctrl+z")
        assert app.session.entries == []
        await pilot.press("ctrl+y")
        assert len(app.plots.sent) == 1
        assert app.plots.described == 0


async def test_a_key_in_a_plot_window_undoes_nothing(app):
    async with app.run_test() as pilot:
        await authored(pilot, app, "SIN(x)")
        # A plot window passes on only the keys it doesn't use, and only a demo takes
        # them.
        app._plot_event(plots.Stepped())
        await pilot.pause()
        assert len(app.session.entries) == 1


async def test_a_preference_a_plot_window_reports_is_not_undone(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "x", "enter")
        app._plot_event(plots.Preferred(plots.Prefer(connected=True)))
        await pilot.pause()
        await pilot.press("ctrl+z")
        assert message(app) == "Undid Author"
        assert app.settings["PlotPoints"] == "Connected"


async def test_the_whole_loop_lands_a_parametric_plot_in_a_real_window(monkeypatch):
    """`P` `P` puts a curve in a real window, with no prompts.

    The only test combining the app and a real host; others stub one side. The seam
    can break silently (the app's screen is not a file descriptor, and a spawn that
    inherits one is refused), so it's worth the process start.
    """
    if not _toolkit():
        pytest.skip("pyqtgraph and PySide6 are not installed")
    from rederive.plot import proxy as proxy_module
    from rederive.ui.app import RederiveApp

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    # `DISPLAY` satisfies the command's check, while the host draws offscreen.
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(proxy_module, "READY_TIMEOUT", 60.0)
    monkeypatch.setattr(proxy_module, "REPLY_TIMEOUT", 20.0)
    app = RederiveApp()
    try:
        async with app.run_test() as pilot:
            app.session.author("[3*SIN(3*t), 3*COS(2*t)]")
            await pilot.pause()
            await pilot.press("p", "p")
            for _ in range(100):
                await pilot.pause()
                if message(app).startswith(("Plotting #", "Plot:")):
                    break
                await asyncio.sleep(0.05)
            assert message(app) == "Plotting #1"
            window = app.plots.describe()[0]
            # The window title is the plot text as the app wrote it.
            assert window.title == f"{window.plots[0].text} - Rederive plot (current)"
            assert window.plots[0].kind is PlotKind.PARAMETRIC
    finally:
        app.plots.shutdown()


def test_availability_needs_a_display_on_linux(monkeypatch):
    import sys

    from rederive import plot

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert plot.available() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert plot.available() is True
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DISPLAY", raising=False)
    assert plot.available() is True
