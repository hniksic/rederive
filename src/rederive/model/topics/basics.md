# Basics

Press **/** to search for a command or function. Click an example marked ⧉ to copy
it, or select it with Tab and press Enter. If you opened help with F1 while entering
an expression, F3 inserts the selected example directly.

## First steps

Enter an expression with Author. It is displayed as typed and stays unevaluated until a
command works on it, most often Simplify.

1. Press **A**, type `1/2 + 2/3` and press Enter. This is expression #1.
2. Press **S** and Enter. Simplify adds the answer `7/6` as expression #2,
   centered in the space after its number.
3. Press **A**, type `x^3 - x` and press Enter.
4. Press **F**, then Enter at each prompt. The result is `x (x + 1) (x - 1)`.

For a quick calculation, press Ctrl-Enter to enter and simplify in one step.
To see the answer on the same line, type `2^3=` and press Enter. You'll see `2^3 = 8`.

Simplify also evaluates derivatives, integrals and sums. For example, enter
`#e^(-x^2)`, then press **C** for Calculus and **I** for Integrate. Press Enter
twice to accept the expression and the variable x. Enter `0` and `inf` as the limits.
This puts the integral on the worksheet. Press **S** and Enter to get `SQRT(pi)/2`.

To [plot a graph](help:plotting), enter `SIN(x)` and press **P** twice.

## Menus and the highlight

| Key | Menu |
|---|---|
| Space, Tab | move the highlight to the next option |
| Backspace, Shift-Tab | move it back |
| Enter | run the highlighted option |
| a letter | use the capital letter in the command name, e.g. L for soLve |
| Esc | leave a submenu, or abandon a command |
| F2 | edit the highlighted expression, subexpression or text in place |
| Del | delete the highlighted expressions and renumber the rest |
| Ctrl-C | copy the highlighted expressions |
| Ctrl-X | cut the highlighted expressions |
| Ctrl-V | paste before the highlighted expressions |
| Shift-Up, Shift-Down | extend the selection up or down. Shift also works with PgUp, PgDn, Home and End |
| Ctrl-A | highlight every expression |
| Ctrl-Z | undo the last command that changed a worksheet or the settings, in any window |
| Ctrl-Y | redo what Ctrl-Z undid |

Use Up and Down to move between expressions or Jump to go to one by number.
Commands act on the highlighted expression. To use a different one, type its
number with a `#` at the prompt.

| Mouse | Action |
|---|---|
| Click | run a menu command or highlight an expression |
| Click again | highlight a [subexpression](help:entering/highlighting-subexpressions) |
| Ctrl-click | add or remove an expression from the selection |
| Shift-click | select a range, if your terminal supports it |
| Right-click | open the editing menu |
| Drag | select text to copy with Ctrl-C |
| Wheel | scroll vertically, or sideways with Shift |

## Exact and approximate

By default, Simplify gives exact answers. `0.1 + 0.2` becomes `3/10` and
`SQRT(2)` stays as it is. Use approX for a decimal approximation such as
`1.414213562` for `SQRT(2)`.
[Options Precision](help:settings/numbers-input-and-display) controls how Simplify
computes its answers and how many digits it uses.

## Variables and their domains

Simplify assumes x is real, so `SQRT(x^2)` simplifies to `ABS(x)`.
Use [Declare Variable](help:commands/declaring) to tell Rederive that x is
positive and the same expression simplifies to `x`.

When solving equations you can get complex roots even for a real variable.
Use `SOLVE(x^2 + 1 = 0, x, Real)` to ask for real solutions only.
