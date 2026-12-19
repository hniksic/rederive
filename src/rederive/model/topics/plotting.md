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
expression, as a 2D window can't draw `x*y`, Plot says so: use Plot 3D for a new 3D
window, or click in a 3D window to make it active.

Only when no window is open does the expression choose the kind of window. It opens a
2D window where a 2D window can draw it, and otherwise a 3D window. An equation solved
for z in x, y or neither, such as `z = x^2` or `z = 5`, a vector of such equations, and
a vector of three expressions in one variable, a space curve, open a 3D window too.

| In 2D | Drawn as |
|---|---|
| one variable, or none | a curve: `SIN(x)/x`, `x^2 - 1`, `3` |
| y = f(x) | the curve of f(x): `y = 1/x`; also `z = x^2`, with z on the vertical axis |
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
windows keep theirs. Other than an equation in three, an expression in three or more
variables cannot be plotted. The axes take their names from the expression's own
variables, except that a parametric surface or space curve has its parameters as
variables, which name no axis, so its axes are x, y and z. In a 3D window, a surface's
variable with the name of one of the window's horizontal axes goes on that axis, so
`z = y*t` drawn beside a sphere has t on the first axis and y on the second, where the
sphere has its y; so does a variable of an equation in three with the name of any of the
window's axes.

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
and change their size.

| Key | Action |
|---|---|
| Home or 0 | back to the starting view |
| A | fit everything drawn into the view |
| + and - | zoom in and out |
| arrows | move the view |
| Backspace | the previous view; Shift-Backspace forward again |
| T or F3 | trace on and off |
| G and L | show or hide the grid and the legend |
| Del | remove every plot |
| Ctrl-C | copy the picture; while tracing, the marked point |
| Ctrl-S | save the picture as PNG, or as SVG, which scales in print |
| Q or Esc | close the window; while tracing, Esc stops tracing instead |

Set range... on the menu lets you type the four bounds of the view, as expressions: -π is
a valid bound. A fresh window shows -5 to 5 with the same scale on both axes, so a circle
is round. After A fits everything in, the two scales may differ; the 1:1 button or Home
makes them equal again. A plot drawn entirely outside the current view is fitted into it
automatically.

The polar button switches the window to polar coordinates, the distance r from the
origin and the angle θ, and back. Everything in the window is drawn in its coordinates,
including what was plotted before the switch. In polar coordinates a variable named r is
always the distance, and a Greek letter, such as θ (typed `theta` or Alt-H), always the
angle.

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
| drag | turn the picture; Shift-drag slides it |
| wheel | nearer and further |
| arrows | turn a step at a time |
| Home or 0 | back to the starting view |
| 1, 2, 3 | look straight at the xy, xz or yz plane |
| R | spin slowly; R again stops |
| M | draw the surfaces as wire mesh alone, or shaded with the mesh on them |
| B | show or hide the box around the surfaces |
| O | show or hide the axis lines |
| X | show or hide the numbers and names along the box edges |
| L | show or hide the legend |
| Del | remove every surface |
| Ctrl-C, Ctrl-S, Q, Esc | as in a 2D window; the picture is saved as PNG |

The surfaces are computed over the domain given in the fields at the top, on a grid of the
given fineness; changing either recomputes them. The view... button shows the box, as its
low and high end on each axis, and the camera as numbers you can edit, typing expressions
like -π as in the fields at the top; View all there gives the box back to the plots. A
surface running off to infinity has its spike cut short, so that the rest of the shape
stays visible.

A parametric surface or space curve is computed over its own parameters rather than the
domain: each runs from -π to π (in degrees, -180 to 180) until you type other bounds, as
expressions, into the fields for them at the top. They show the plot last added, or the
one whose legend entry was last right-clicked. The legend names twelve plots at a time;
click its last row for the next ones. A parametric surface uses the grid's
fineness. With one in the window, the box has the same scale on all three axes, so a
sphere is round, and fits the parametric surfaces, space curves and domain. So it does
with a shape given as numeric points, which has no range to type and is always whole. Other
surfaces are cut where they leave it, unless no more than the highest or lowest
hundredth of the values of one of them would be inside: then the box fits the surfaces
too. To see more of a surface that is cut, type a larger box into the view... dialog.
Where a parametric surface has no real value it has a hole, and a space curve a gap.

An equation in three variables is computed over the box itself, with as many points
along each axis as the larger of the two grid numbers, at most 128, and it never changes
the box. A surface that would take too many triangles that finely, such as
`SIN(x*y*z) = 0`, is computed more coarsely, and the window says how. Like a parametric
surface, it gives the box the same scale on all three axes. Alone in the window, the box
stands on the domain, from -5 to 5 on every axis to start with; a parametric surface or
space curve beside it widens the box to hold them, and a box typed into the view... dialog
is computed over in turn. Where the points computed show the two sides neither equal nor
crossing anywhere in the box, the window says it found no solution; where they are equal
at some points but never cross, as in `(x + y + z)^2 = 0`, it says that instead, since
there is then no surface between the points to draw. Where the sides have no real value
there is no surface, and it ends up to a step of the grid short of that.

The grid and the wire or shaded drawing chosen here, and the joining and size of points
chosen in a 2D window, become the defaults for new plots.
