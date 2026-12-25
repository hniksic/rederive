# Plotting

Plot draws the highlighted expression in a plot window.

## What an expression plots as

| Command | What it does |
|---|---|
| Plot Plot | draw in the active plot window, opening one if none is open |
| Plot 2D | open a new empty 2D window, which later plots go to |
| Plot 3D | open a new empty 3D window, which later plots go to |

The active window is the one last opened, clicked in or drawn in, and only it is marked
"(current)" in its title. It decides what kind of picture the expression makes: in a 2D
window it is drawn in the plane, in a 3D window in space, so `SIN(x)` is a curve in one
and the surface z = SIN(x) in the other. Where the active window can't draw the
expression, as a 3D window can't draw `x^2 + y^2 < 9`, Plot says so: use Plot 2D for a
new 2D window, or click in a 2D window to make it active.

In a window each name is a variable or a number, for every plot there. A variable is on an
axis, or is a parameter, and the expressions with it are drawn over it. A number has a
[slider](help:plotting/sliders), and is as if it were assigned: with b a number,
`[b, b^2]` is a point that moves along a parabola. Names a window has seen stay what they
are. New ones start so:

- x, y and z are variables, or whichever names Manage Ordering put on the order list; in a
  2D window only the first two of them that the expression has, so z is one where x or y
  is missing. In polar coordinates it is r and a Greek letter that come first.
- A letter alone on the left of = is the height: v in `v = a*x`.
- If that leaves nothing to draw over, the other names are used, from the end of the
  alphabet backward, Greek letters last: `y = t^2` is a parabola.
- All others are numbers: `SIN(m*x)` is a wave over x with a slider for m, and `y = a` a
  level line with a slider for a.

To change what a name is, [put another in its place](help:plotting/sliders). Where an
expression needs a choice between two variables of the window, as `SIN(x - t)` does after
`SIN(t)` in a 2D window, one of them becomes a number, for the earlier plots too, and the
window says which.

The letters of a vector of three expressions are its parameters, not axes, whatever they
are called. As many of those that are no numbers as the shape takes, up to two, are drawn
over: `[x, COS(t), SIN(t)]` is a cylinder.

Only when no window is open does the expression choose the kind of window. It opens a 3D
window where it is drawn over two variables, or is an equation in three, for an equation
solved for z, such as `z = x^2` or `z = 5`, and for a vector of three expressions, and
otherwise a 2D window. An equation that gives z by one variable that is no axis, such as
`z = t^2`, is a curve in a 2D window.

| In 2D | Drawn as |
|---|---|
| one variable, or none | a curve: `SIN(x)/x`, `x^2 - 1`, `3` |
| y = f(x) | the curve of f(x): `y = 1/x`; also `s = t^2`, with s on the vertical axis |
| u = v | the curve where the two sides are equal |
| an inequality | the area where it holds: `x^2 + y^2 < 9` |
| [u, v] | a parametric curve: `[3SIN(3t), 3SIN(4t)]` |
| [a, b] of numbers | a point; a vector of pairs draws them all |
| vectors of those | a line of points for each, as ISOMETRICS gives |
| other vectors | each member as it is: `[x = 4, x - 6, x^2]` |

| In 3D | Drawn as |
|---|---|
| two variables | a surface: `1/(9 + x^2 + y^2)` |
| x alone, y alone, or neither | the surface z = f, constant along the other: `SIN(x)`, `3` |
| z = f(x, y) | a surface, z on the vertical axis; f may hold only x, only y or neither, as in the planes `z = y + 1` and `z = 5` |
| u = v in at most two of x, y and z | the surface where the two sides are equal, along the missing axis: `y = x` is a plane and `x^2 + y^2 = 4` a cylinder |
| u = v in three variables | the surface where the two sides are equal: `x^2 + y^2 + z^2 = 25` |
| [u, v, w] in two variables | a parametric surface, the points [x, y, z]: `[2COS(s)SIN(t), 2SIN(s)SIN(t), 2COS(t)]` |
| [u, v, w] in one variable | a space curve: `[2COS(s), 2SIN(s), s/2]` |
| [a, b, c] of numbers | a point; as the one row of a matrix too |
| a matrix of such rows | a line from point to point: `[[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 0]]` is a triangle |
| a vector of equally long matrices of them | a mesh: each matrix is a row of it, joined to the next by flat panels: `[[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 1]]]` |
| a vector of any of those | all of them in one picture, nested to any depth: `[[s*COS(t), s*SIN(t), s], [[0, 0, 0], [0, 0, 3]]]` |
| other vectors | each member as it is, in one picture: `[x + y, x - y]`, `[x^2 + y^2 = 4, z = x]` |

The three expressions of a parametric surface together depend on the two variables, so
some may depend on one or none, as in `[2, s, t]`. Written as equations, three
expressions are plotted each as it is: `[y = x, y = x^2, y = x^3]` is three curves in a
2D window and `[z = x*y, z = x + y, z = x - y]` three surfaces. Shapes such as SPHERE and
TORUS from the graphics utility functions plot as parametric surfaces.

The numeric points of an expression are one plot with one name in the legend, however many
shapes they make. Up to eight faces or lines each have a color of their own, starting with
the color of the name; where there are more, each member of the outermost vector does. Three
numbers by themselves are a point only in a 3D window: in a 2D window, and where none is
open, `[1, 2, 3]` is three horizontal lines.

To draw two curves together, Plot each expression in turn. Plotting an expression again
replaces its old picture in the window it is drawn in rather than adding one; other
windows keep theirs. The axes take their names from the variables on them, several where
the expressions have different ones, as in `t, x`. A parametric surface or space curve has
parameters, which name no axis, so by itself its axes are x, y and z.

The expression is simplified first, so a program it calls runs before anything is drawn.
One with no variable, such as a matrix of points, is approximated instead, since what it
draws is numbers: simplified exactly, a matrix holding sines of fractions of π can take
minutes. Where simplifying leaves no formula, as with a program whose tests depend on the
variable, the program runs again at each point, which is slower.

## The 2D window

| Mouse | Action |
|---|---|
| wheel | zoom about the pointer; Ctrl only x, Shift only y |
| drag | move the view |
| right drag | mark a rectangle to zoom into |
| double click | center the view there |
| click on a curve | [trace](help:plotting/tracing) it |
| click a legend entry | hide that plot, or show it again |
| right click | the window's menu |

The menu also acts on the plot the click was over: remove it, or join a data plot's points
and change their size. The names on the axes have a menu of their own, which puts
[another name](help:plotting/sliders) there.

| Key | Action |
|---|---|
| Home, 0 or H | back to the starting view |
| A | fit everything drawn into the view |
| + and - | zoom in and out |
| arrows | move the view |
| Backspace | the previous view; Shift-Backspace forward again |
| P | switch between polar and Cartesian coordinates |
| T or F3 | trace on and off |
| G and L | show or hide the grid and the legend |
| Del | remove every plot |
| Ctrl-C | copy the picture; while tracing, the marked point |
| Ctrl-S | save the picture. In a browser this downloads a PNG. Choose Export for SVG |
| Q or Esc | close the window; while tracing, Esc stops tracing instead |

Set range... on the menu lets you type the four bounds of the view, as expressions: -π is
a valid bound. A fresh window shows -5 to 5 with the same scale on both axes, so a circle
is round. After A fits everything in, the two scales may differ; the 1:1 button or Home
makes them equal again. A plot drawn entirely outside the current view is fitted into it
automatically.

The polar button switches the window to polar coordinates, the distance r from the
origin and the angle θ, and back. Everything in the window is drawn in its coordinates,
including what was plotted before the switch. The names keep being variables or numbers.
In polar coordinates a variable named r is the distance, and a Greek letter, such as θ
(typed `theta` or Alt-H), the angle, until the menus of the two, beside the button, put
other names there.

| In polar coordinates | Drawn as |
|---|---|
| one variable, or none | r as a function of the angle: `2COS(3t)`, `1`; but `SIN(r)` is the angle as a function of r |
| s = f(t) | s as a function of the angle t: `y = SIN(x)`, `x = SIN(y)` and `r = SIN(θ)` are one circle, and `x = 1` and `y = 1` the unit circle; but the angle as a function of r where s is Greek or t is r, as in `θ = r/2` |
| u = v | the curve where the two sides are equal, the alphabetically first variable as the angle and the other as r, as in `y - SIN(x) = 0`, which is the circle r = SIN(θ); a lone variable is r |
| an inequality | the area where it holds, in the same coordinates, where r is not negative: `r < 1` is the unit disk |
| [u, v] | a parametric curve [r, θ]: `[t, t]` is a spiral |
| [a, b] of numbers | the point at distance a and angle b |

A negative r is drawn on the opposite side of the origin. Angles are in the worksheet's
angle unit, and an equation or inequality is drawn for angles from -π to π. A parametric
or polar curve is first drawn for parameter values from -π to π; type other bounds into
the fields at the top of the window to change that.

Copies and saved files use dark lines on a white background, and include the legend.

## Sliders

A name that is a number in the window has a slider under the picture, and moving the
slider redraws the plots with that name. The view, or the box of a 3D window, stays as it
is while a slider moves.

To see how a graph changes as a slider variable varies, choose its name for an axis or
parameter. The previous variable in that position gets a slider.

- Axis labels marked ▾ open menus that show what each choice changes. For `a*x + b`,
  open **x ▾** and choose a to vary a and give x a slider. With several names on an
  axis, the chosen one replaces those that share an expression with it. A name from
  another axis exchanges places. In polar coordinates use the angle and distance menus
  beside the polar toggle. In 3D use the axis menus beside the box fields.
- A parameter's name beside its range fields opens a menu of the sliders that can
  replace it. In 3D, **+ Add parameter** promotes another slider to draw a surface
  instead of a space curve. To return to a curve, open the menu of either parameter
  and choose the action that gives it a slider. **+ Add parameter** can also turn a
  single point with slider coordinates into a curve when its coordinates can vary.

Choose **variables...** on the 2D toolbar, or **Variables...** from the plot menu or a
variable menu, to see the axes, sliders, and each plot's parameters together.
Use the editor to change which names vary, edit slider values and limits, and set a
plot's parameter ranges. Changes apply immediately to this plot window, including
any plots that share the same variable. You can drag the editor by its title and
pan or zoom the graph while you edit.

A name that comes back to a slider finds the value and range it had. A window remembers
those, and which names are variables, also for plots that are removed, until it is
cleared. Another window can show the same expression over other variables.

| Key | Action |
|---|---|
| comma and period | move the selected slider a step down or up; ten steps with Shift |
| S | select the next slider |
| V | use the selected slider as an axis variable or parameter |

Press V repeatedly to cycle through eligible names on a horizontal axis. If the selected
slider can take more than one place among the displayed parameters, V opens a menu of
those choices. The slider last moved or clicked is the selected one, its name in color.
The fields of a slider hold its value and the two ends of its range. They take expressions
such as π/2. A value outside the range widens it. A slider runs from -5 to 5 and starts
at 1. Where the variable is declared on an interval, the slider runs over that, or over
ten units from the end it has, and never leaves it. There are a hundred steps from end
to end, but an Integer variable moves in whole numbers. An assigned variable has no
slider, since it has a value.

Tracing, and the points Tab finds, are those of the curve as it is drawn. Copies and saved
files list the values of the sliders after the legend.

## Tracing

Trace follows a curve with a marker and shows the coordinates under it. On an ordinary
curve the marker follows the pointer; the keys move it too.

| Key | Action |
|---|---|
| Left, Right | along the curve; faster with Shift |
| Up, Down | onto another curve |
| Tab | to the next root, maximum, minimum or intersection with another curve; Shift-Tab to the previous one |
| Enter | add the marked point to the worksheet as a new expression |
| Ctrl-C | copy the marked point |
| Esc | stop tracing |

The points Tab finds are exact enough to calculate with. Where the curve has no value,
like `SIN(x)/x` at x = 0, tracing shows that too.

## The 3D window

The mouse and keys move only the camera.

| Key | Action |
|---|---|
| drag | turn the picture; Shift-drag or right drag slides it |
| wheel or pinch | nearer and further |
| arrows | turn a step at a time |
| Home, 0 or H | back to the starting view |
| 1, 2, 3 | look straight at the xy, xz or yz plane |
| C and G | open the camera and grid settings |
| R | spin slowly; R again stops |
| A | fit the box to the plots, as View all |
| minus, plus | double or halve the box on every axis |
| M | draw the surfaces as wire mesh alone, or shaded with the mesh on them |
| B | show or hide the box around the surfaces |
| O | show or hide the axis lines |
| X | show or hide the numbers and names along the box edges |
| L | show or hide the legend |
| Del | remove every surface |
| Ctrl-C, Ctrl-S, Q, Esc | as in a 2D window; the picture is saved as PNG |
| right click | the window's menu, also under the three-line button on its toolbar |

The fields at the top show the box the plots stand in, as its low and high end on x, y and
z. Typing into them, expressions like -π as anywhere, changes the box: surfaces are
computed over its x and y, and a z typed cuts them there and stays through later plots.
The view all button, enabled while the window has a plot, or emptying one of the fields,
drops a box you typed and fits the box to the plots. The ×2 and ÷2 buttons double or halve
the box on every axis about its middle, as typing it would. Grid... on the menu sets how
many points a surface is computed on along x and along y, from 2 to 256; changing it
computes every surface again. Camera... on the menu shows where the camera stands, as
azimuth, elevation and distance you can edit. A surface running off to infinity has its
spike cut short, so that the rest of the shape stays visible.

A parametric surface or space curve is computed over its own parameters rather than the
box: each runs from -π to π (in degrees, -180 to 180) until you type other bounds, as
expressions, into the fields for them at the top. They show the plot last added, or the
one whose legend entry was last right-clicked. The legend names twelve plots at a time;
click its last row for the next ones. A parametric surface uses the grid's fineness. With
one in the window, the box has the same scale on all three axes, so a sphere is round, and
fits the parametric surfaces and space curves, and the x and y typed last (from -5 to 5 to
start with) if surfaces stand in it. So it does with a shape given as numeric points,
which has no range to type and is always whole. Other surfaces are computed over the box's
x and y, and cut where they leave it, unless no more than the highest or lowest hundredth
of the values of one of them would be inside: then the box fits the surfaces too, and is
wider than what they were computed over. To see more of a surface that is cut, type a
larger box at the top. Where a parametric surface has no real value it has a hole, and a
space curve a gap.

An equation in three variables is computed over the box itself, with as many points along
each axis as the larger of the two grid numbers, at most 128. A surface that would take
too many triangles that finely, such as `SIN(x*y*z) = 0`, is computed more coarsely. Like
a parametric surface, it gives the box the same scale on all three axes. Plotted, it
doesn't change the box: alone in the window, the box stands on the x and y typed last,
from -5 to 5 on every axis to start with; a parametric surface or space curve beside it
widens the box to hold them, and a box typed at the top is computed over in turn. View all
searches for where the surface is, coarsely, starting from that box and doubling it along
each axis whose walls the surface reaches, up to six times, and fits the box to what it
finds: so a sphere of any size fills the box. Where the surface runs on at every size, as
a plane, a cone or a paraboloid does, the box is left as it is on those axes. So a
cylinder is fitted across but not along, whichever axis it lies along, while a level
plane such as `z = 3` keeps the size of the box, about its height. Plotting the equation
again keeps what View all found. Where the sides meet without crossing, as in
`(x + y + z)^2 = 0`, there is no surface between the points to draw. Where the sides have
no real value there is no surface, and it ends up to a step of the grid short of that.

The grid and the wire or shaded drawing chosen here, and the joining and size of points
chosen in a 2D window, become the defaults for new plots.
