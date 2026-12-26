# Plotting

Highlight an expression and press **P** twice. If no plot window is open,
Rederive chooses one to suit the expression.

| Plot | Expression |
|---|---|
| curve | `SIN(x)/x` |
| circle | `x^2 + y^2 = 9` |
| filled disk | `x^2 + y^2 < 9` |
| surface | `x^2 - y^2` |
| parametric circle | `[COS(t), SIN(t)]` |

## Plot windows

| Command | What it does |
|---|---|
| Plot Plot | draw in the current window or open one if necessary |
| Plot 2D | open an empty 2D window |
| Plot 3D | open an empty 3D window |

To compare two curves, plot one expression and then the other. Plotting
the same worksheet entry again updates its graph in that window.

Click in a window to make it current. Look for **(current)** in the title.
The same expression can give different plots in different windows. For
example, `SIN(x)` gives a curve in 2D and the surface `z = SIN(x)` in 3D.

To draw an inequality when a 3D window is current, choose Plot 2D or click
in an existing 2D window, then press **P** twice.

## Curves and surfaces

| In 2D | Example |
|---|---|
| Curve | `x^2 - 1` or `y = x^2 - 1` |
| Implicit curve | `x^2 + y^2 = 9` |
| Shaded region | `y > x^2` |
| Parametric curve | `[3SIN(3t), 3SIN(4t)]` |

A pair of expressions like `[t, t^2]` gives the x and y coordinates of a
moving point. To draw two separate curves, write each as an equation,
e.g. `[y = x, y = x^2]`.

| In 3D | Example |
|---|---|
| Surface | `x^2 - y^2` or `z = x^2 - y^2` |
| Plane | `z = 5` or `y = x` |
| Cylinder | `x^2 + y^2 = 4` |
| Sphere | `x^2 + y^2 + z^2 = 25` |
| Space curve | `[2COS(t), 2SIN(t), t/2]` |
| Parametric surface | `[s, COS(t), SIN(t)]` |

A triple gives the x, y and z coordinates. One parameter traces a curve.
Two parameters sweep out a surface. You can also use library functions
such as `SPHERE` and `TORUS`.

## Plotting points

In 2D, plot `[2, 3]` for a single point or `[[0, 0], [1, 1], [2, 4]]` for
a set of points. Right-click a point to change the size or join the points.

To plot the point `[1, 2, 3]`, open a 3D window first. In 2D, or with
no window open, the same three numbers give three horizontal lines.

In 3D a matrix with three columns draws a line through successive points.
Try this triangle.

```examples
[0,0,0; 2,0,0; 0,2,0; 0,0,0]
```

A vector of such matrices with the same number of rows draws a mesh.
Each matrix gives one strip of points, joined to the next by flat panels.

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

Right-click a plot to remove it. Click an axis label marked ▾ to
[change the variable](help:plotting/sliders).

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

Choose **Set range...** to enter bounds such as `-π` and `π`. New windows
use the same scale on both axes so a circle looks round. After fitting
a plot with A, use **1:1** to restore equal scales.

Copies and saved files include the legend and use a white background.

## Polar coordinates

Press **P** in a 2D window to switch between Cartesian and polar coordinates.
This redraws every plot in the window. In polar coordinates, r is the
distance from the origin and θ is the angle. Type `theta` or press Alt-H for θ.

| Plot | Expression |
|---|---|
| three petals, with t as the angle | `2COS(3t)` |
| a circle | `r = SIN(theta)` |
| the unit disk | `r < 1` |
| a spiral, with radius and angle both equal to t | `[t, t]` |
| a point at radius 2 and angle π/4 | `[2, pi/4]` |

Use the menus beside the polar button to choose the angle and radius
variables. A negative radius puts the point on the opposite side of the origin.

The examples assume radians. Polar and parametric curves start with a
range of −π to π, or −180 to 180 in degree mode. Change the bounds at
the top of the window to draw more or less of the curve.

## Sliders

Plot `a*x + b`. Rederive puts x on the horizontal axis and gives a and b
sliders. Move a to change the slope or b to move the line up and down.
All plots in the window that use the same name change together.

Click **x ▾** and choose a to plot the expression against a instead.
Now x has a slider. Click a parameter name beside its range to make
the same exchange on a parametric plot.

In 3D, **+ Add parameter** lets a second parameter vary, turning a space
curve into a surface. To go back, open a parameter's menu and give it a slider.

Choose **Variables...** on the plot menu to see the axes, parameters
and sliders together. You can edit values and ranges while watching the plot.

| Key | Action |
|---|---|
| comma and period | move the selected slider a step down or up; ten steps with Shift |
| S | select the next slider |
| V | use the selected slider as an axis variable or parameter |

Click a slider to select it. Its name appears in color. If V offers
several choices, select one from the menu or press V again to cycle
through the horizontal axis variables.

Sliders normally start at 1 and run from −5 to 5. Type a value or a bound
directly into its field, even an expression like `π/2`. Integer variables
move in whole steps. A variable with an assigned value has no slider.

The window remembers your choices until you clear it. Another window can
use different variables for the same expression.

## Tracing

Click a curve or press **T** in a 2D window. A marker shows the coordinates
of a point on the curve. Move the pointer or use the arrow keys.

| Key | Action |
|---|---|
| Left, Right | along the curve; faster with Shift |
| Up, Down | onto another curve |
| Tab | to the next root, maximum, minimum or intersection with another curve; Shift-Tab to the previous one |
| Enter | add the marked point to the worksheet as a new expression |
| Ctrl-C | copy the marked point |
| Esc | stop tracing |

The coordinates are numerical approximations. Enter and Ctrl-C give you
`[x, y]` with six decimal places. For an exact root, try [soLve](help:commands/solving-equations)
on the original expression.

## The 3D window

Drag to rotate the view. Use the fields at the top to change the part of
the surface you see.

| Key | Action |
|---|---|
| drag | turn the picture; Shift-drag or right drag slides it |
| wheel or pinch | zoom in or out |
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
| Del | remove all plots |
| Ctrl-C, Ctrl-S, Q, Esc | copy, save as PNG, or close with Q or Esc |
| right click | open the plot menu |

## 3D ranges and detail

For a surface such as `z = x^2 + y^2`, the x and y bounds determine
where Rederive computes the surface. Set the z bounds to cut off peaks.
To fit the plots again, press **A** or click **View all**.

For a space curve or parametric surface, change the parameter bounds
to draw more of the shape. They default to −π through π, or −180 through
180 in degree mode. Right-click a legend entry to show its parameter fields.

If a surface looks too coarse, increase the number of points under **Grid...**.
A finer grid takes longer to draw. Gaps can also mean that the expression
has no real value there.

For an equation in three variables, Rederive looks for places where the
two sides cross. It can miss a surface if they only touch. For example,
plot `x + y + z = 0` to see the plane given by `(x + y + z)^2 = 0`.
