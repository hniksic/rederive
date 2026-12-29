# Commands

Commands use the highlighted expression unless you specify another one.

## Computing

| Command | What it does |
|---|---|
| Author | enter an expression or press Ctrl-L to add [text](help:entering/writing-text) |
| Simplify | evaluate an expression using the current precision |
| approX | compute a decimal approximation |
| Expand | write an expression as a sum or in [partial fractions](help:commands/factoring-and-expanding) |
| Factor | write an expression as a product. Choose a [factoring amount](help:commands/factoring-and-expanding) |
| soLve | find the solutions of an [equation or system](help:commands/solving-equations) |
| Build | combine worksheet entries. Pick an expression, an operator and a second expression if needed. Choose Done to finish |
| Manage Substitute | put a value in place of a variable, or of a subexpression |
| Plot | draw the highlighted expression in a [plot window](help:plotting) |
| Calculus | set up a calculation. Use Simplify to evaluate it |
| Calculus Differentiate | derivative of any order; a negative order integrates |
| Calculus Integrate | definite or indefinite integral |
| Calculus Limit | limit at a point, from the left, right or both sides |
| Calculus Product | product over a range of an index |
| Calculus Sum | sum over a range of an index |
| Calculus Taylor | Taylor polynomial about a point, to a given degree |
| Calculus Vector | vector of values over a range of an index |
| Calculus tAble | table of an index and the values over its range |

## Factoring and expanding

When Factor or Expand asks for an amount, choose how far to factor. Each choice includes
the previous ones.

| Amount | Effect |
|---|---|
| Trivial | pull out common factors such as `2x` in `2x^2 + 4x` |
| Squarefree | separate repeated factors, e.g. `x^2 + 2x + 1` becomes `(x + 1)^2` |
| Rational | factor over the rational numbers. This is the default |
| raDical | allow radicals, so `x^2 - 2` splits into `(x + SQRT(2))(x - SQRT(2))` |
| Complex | allow complex numbers, so even `x^2 + 1` splits |

Two more choices, tUring and scHmidt, factor a
[matrix](help:functions/vectors-and-matrices).

Expand multiplies out products and powers. For a fraction such as
`1/(x^2 - 1)`, it can also split the result into partial fractions. The
amount determines how far to factor the denominator. Choose Complex to
split `1/(x^2 + 1)` into fractions with denominators involving `#i`.

## Solving equations

Enter `x^2 - 4`, press **L** for soLve and press Enter. You'll get two
answers, `x = -2` and `x = 2`. Without an equals sign, soLve sets the
expression equal to zero.

If there's a choice of unknowns, press Enter to accept the suggested
variable or type another name. To solve a system, enter the equations
together in a vector, e.g. `[x + y = 3, x - y = 1]`.

In Approximate mode, soLve asks for the interval to search.
See also [SOLVE and SOLUTIONS](name:SOLVE).

## Declaring

| Command | What it does |
|---|---|
| Declare | define functions and variables or enter data |
| Declare Function | define a function or edit its definition |
| Declare Variable | assign a value or restrict the domain used by Simplify |
| Declare Matrix | enter a matrix element by element |
| Declare vectoR | enter a vector element by element |

The domains are Integer, Real, Complex, vecTor, Set and Logical. An Integer or Real
variable can be limited to Positive, Negative, nonpoSitive, nonneGative or an Interval.
For example, `x :epsilon Real (0, inf)` declares x positive.

## Worksheet and windows

| Command | What it does |
|---|---|
| Jump | move the highlight to a numbered expression |
| Remove | take a block of expressions out of the worksheet, or the highlighted text |
| Unremove | restore the last block you removed at a position you choose |
| moVe | move the highlighted text or a block of expressions |
| Manage Renumber | number the expressions again from one |
| Manage Annotate | attach a note to an expression, shown on the status line |
| Help | this help |
| Window | arrange windows and switch between them |
| Window Split Horizontal | divide this window in two, one above the other |
| Window Split Vertical | divide it in two, one beside the other |
| Window Open | open another worksheet over this one |
| Window Flip | show the next worksheet in this window |
| Window Close | close a window |
| Window Next | make the next window active |
| Window Previous | make the previous window active |
| Window Goto | make a numbered window the active one |

| Key | Action |
|---|---|
| F1, Shift-F1 | next or previous window. While typing, F1 opens help |
| F2 | edit the highlighted expression, subexpression or text in place |
| Del | delete the highlighted expressions and renumber the rest. Unremove restores them |
| Ctrl-F2, Ctrl-Shift-F2 | cycle forward or backward through worksheets in this window |
| Esc | abandon the question being asked; stop a running computation |

## Files

| Command | What it does |
|---|---|
| Transfer | read, save, print or clear a worksheet |
| Transfer Load | open a worksheet or read settings, data or definitions |
| Transfer Load daTa | append matrices and vectors from a text file (`.dat`) |
| Transfer Merge | append a worksheet to the current one |
| Transfer Save | save the worksheet, export it or save settings |
| Transfer Clear | clear expressions, definitions or both |
| Transfer Print | preview, print or save as PDF |
| Quit | leave Rederive after confirmation |

Choose **Transfer Save Derive** to save a worksheet you can reopen (`.mth`).
For a document with LaTeX formulas choose Markdown. To export source code,
choose C, Python or Julia. Save State saves your settings.

**Transfer Load Derive** replaces the expressions on the worksheet but keeps
existing definitions. Use **Transfer Load Utility** to read definitions
without adding expressions to the worksheet. Derive's own
[utility library](help:functions/utility-library) is already available.

Load and Merge also read Derive for Windows worksheets (`.dfw`) without
their plots.

**Transfer Load daTa** reads one row per line. Separate numbers with spaces,
tabs, commas or semicolons and matrices with blank lines. A single row gives
a vector. This file adds `[[1, 2], [3, 4]]` and `[5, 6]` to the worksheet.

```
1 2
3 4

5 6
```

## Demos

| Command | What it does |
|---|---|
| Transfer Demo | run a demonstration, a plot gallery or a file of your own |

Press Space to advance, End to run the rest of the demo or Esc to stop.
Rederive downloads the built-in demos from the Internet Archive on first use
unless a local copy is available.

If your worksheet already has entries, the demo opens a new worksheet with
default settings.
Press Ctrl-F2 to return to yours.

**Transfer Demo File** runs a script or steps through a `.dfw` worksheet
in your current worksheet with your current settings.
