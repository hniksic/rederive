# Entering expressions

## Writing expressions

```
3x, x y, 2(x + 1)     products
[1, 2, 3]             a vector
[1, 2; 3, 4]          a 2 by 2 matrix
{1, 2, 3}             a set
[0, 2, ..., 6]        [0, 2, 4, 6]
"text"                a string
|x|                   ABS(x)
#3                    expression 3
```

You can refer to an earlier expression by number. If #3 is `x + 1`,
entering `#3^2` gives `(x + 1)^2`.

By default, function names are case-insensitive. For example, SIN, Sin and
sin are equivalent. Use uppercase for CHI, GAMMA and ZETA, since `chi` and
`Chi` denote the Greek letters χ and Χ.

Each letter is a separate variable, so `ax` means a times x. Rederive
recognizes built-in names and names you've defined as whole words. To
read all names this way, set
[Options Input](help:settings/numbers-input-and-display) Mode to Word.

`e` and `i` are variables like any other. The constants are written `#e` and `#i`.

Decimal input is exact. Rederive reads `0.1` as 1/10.

## Operators and constants

| Operator | Also | Meaning |
|---|---|---|
| `+`, `-`, `/`, `^` | | sum, difference or negation, quotient, power |
| `*` | `·` | product; `x y` and `3x` multiply too |
| `!` | | `n!` is the factorial of n |
| `%` | | `u%` is u/100 |
| `±` | `"+-"`, Alt-minus | `x ± 1` is both x + 1 and x - 1 |
| `.` | `∙` | dot product of vectors, product of matrices |
| `` ` `` | | after a matrix, its transpose; after a set, its complement |
| `SUB` | `↓`, Alt-V | `v SUB i` is element i of the vector v, and `x SUB 1` a subscripted name; `m SUB SUB j` is column j of a matrix |
| `=`, `/=`, `<`, `<=`, `>`, `>=` | `≠`, `≤`, `≥` | relations |
| `NOT`, `AND`, `OR`, `XOR` | `¬`, `∧`, `∨`, `⊻` | not, and, or, exclusive or |
| `IMP`, `IFF` | `→`, `↔` | implication, equivalence |
| `:=` | `≔` | assignment and definition; see [Programming](help:programming/defining-functions-and-variables) |
| `:epsilon` | `:∈` | `x :epsilon Real` declares what x ranges over |
| `'` | | `'u` is u kept as written: `'(2 + 3)` stays `2 + 3` |

Vector equality compares elements in order. String equality is case-sensitive.
Ordering comparisons such as `<` and `>` are unavailable for both.
See also the operators for [matrices](help:functions/vectors-and-matrices)
and [sets](help:functions/sets).

| Constant | Also | Meaning |
|---|---|---|
| `pi` | `π`, Alt-P | the circumference of a circle over its diameter |
| `#e` | `ê`, Alt-E | the base of natural logarithms |
| `#i` | `î`, Alt-I | the square root of -1 |
| `inf` | `∞`, Alt-0 | infinity; `-inf` is negative infinity |
| `deg`, `DEG` | `°` | one degree, pi/180: `SIN(30 deg)` |
| `euler_gamma` | | Euler's constant |
| `true` | | the truth value of a comparison such as `1 < 2` |
| `false` | | the truth value of a comparison such as `1 > 2` |
| `unit_circle` | | an unspecified point on the complex unit circle |
| `?` | | an undefined result, as in `0/0` |
| `@1`, `@2`, ... | | an arbitrary constant. `x = @1` means any value of x is a solution |
| `@n1`, `@n2`, ... | | an arbitrary integer. `x = pi @n1` represents all solutions of `SIN(x) = 0` |

Type Greek letters by name, e.g. `alpha` or `Omega`, or hold Alt and press
one of the keys below.

```
A  α    B  β    D  δ    N  ε
H  θ    M  μ    P  π    S  σ
T  τ    F  φ    O  ω    G  Γ
```

Alt-Q inserts the square root sign.

## Line editing

When a prompt offers a default such as `#3`, press Enter to accept it or type to
replace it. Ctrl-C and Ctrl-X ignore this initial selection.

In Author or while editing an expression with F2, press Tab to complete a function,
variable or constant. For example, type `sqr` and press Tab to get `SQRT(`. If the
opening parenthesis is already there, the cursor moves past it.

If several names match, Tab fills in what they share and lists the choices. Where
space permits, the list describes functions, library variables and constants.
For a function it also shows an example call. Only the name and opening
parenthesis go on the line.

Keep typing to narrow the list, or use Tab and Shift-Tab or the Up and Down arrows
to preview a name. Enter takes the preview or the first match and leaves you on the
line. Esc returns to what you typed.

| Key | Action |
|---|---|
| F1 | display this help |
| F6 | switch between editing the line and [selecting subexpressions](help:entering/highlighting-subexpressions) |
| Enter | accept the line |
| Ctrl-Enter | accept the line and simplify the resulting expression |
| Shift-Enter, Alt-Enter | start a new row in Author |
| Ctrl-L | in Author, switch between expressions and [text](help:entering/writing-text) |
| Esc | abandon the command; on an open list of names, close the list |
| Tab | complete a name in Author or indent where there is no name. On a file prompt, complete a file name or browse a directory |
| Shift-Tab | remove one level of indentation in Author or step back in a list of names |
| Ins | switch between inserting characters and typing over them |
| Ctrl-C | copy the selection, or the highlighted expressions |
| Ctrl-X | cut the selection |
| Ctrl-V | paste the clipboard onto the line |

| Key | Selection |
|---|---|
| Shift-Left, Shift-Right | extend or shrink the selection by one character |
| Shift-Home, Shift-End | select to the start or end of the line |

| Key | Deletion |
|---|---|
| Ctrl-W | delete the word before the cursor |
| Ctrl-U, Ctrl-K | delete to the start or end of the line, respectively |
| Ctrl-Y | restore the last deletion |
| Alt-Y | after Ctrl-Y, cycle through earlier deletions |

The status line shows Ovr while typing overwrites the character at the cursor, and Lin
while Left and Right move along the line.

## Highlighting subexpressions

You can work on just part of an expression. Try expanding a square while
leaving the other factors alone.

1. Enter `2x(x - 3)^2`.
2. At the menu, press Right and then End to highlight `(x - 3)^2`.
3. Press **E** and Enter. Expand gives `2x(x^2 - 6x + 9)`.

You can also click the expression, then click again on the part you want.
Each click goes one level deeper. Click just outside the highlighted part to
go back up.

| Key | Part highlighted |
|---|---|
| Right | first part of the expression, then the next part |
| Left | previous part |
| Down | first part inside the current one |
| Up | enclosing expression |
| Home, End | first or last part at this level |

While typing an expression, press F6 to use these keys. Press it again to
resume editing. To start each input line in this mode, set Options Input
Use to Subexpression.

## Moving around the worksheet

| Key | Action |
|---|---|
| Up, Down | highlight the previous or next expression |
| PgUp, PgDn | move by a screenful |
| Ctrl-Home, Ctrl-End | first or last expression. Ctrl-PgUp and Ctrl-PgDn also work |
| Ctrl-Left, Ctrl-Right | scroll sideways across a wide expression. At the menu you can also use < and > |
| Ctrl-Up, Ctrl-Down | at the menu, scroll through a tall expression. While typing, move between expressions even on a multirow input line. Use Alt on a Mac |

At the menu, hold Shift while moving to select a range. Del, Ctrl-X and Ctrl-C
act on the whole selection. Ctrl-V inserts before it. Transfer Print prints
the selection if you set Range to Selected. Other commands use the last
expression you highlighted.

## Writing text

To add a heading or note, press **A**, then Ctrl-L. Type your text and
press Enter twice. Text wraps automatically and has no expression number.

| Key | Action |
|---|---|
| Ctrl-L | switch between text and expression input, keeping what you typed |
| Enter | start a paragraph, or finish on an empty last row |
| Ctrl-Enter | finish anywhere in the text |
| Shift-Enter, Alt-Enter | start a new row even on an empty last row |
| F2 | edit highlighted text |

Use HTML-style tags for emphasis, as in `<b>Example</b>`.

| Tag | Style |
|---|---|
| `<b>` | bold |
| `<i>` | italic |
| `<u>` | underlined |
| `<sup>`, `<sub>` | raised, lowered |
| `<font color=#c00000>` | in a color: red, green and blue, two hexadecimal digits each |
| `<font size=+1>` | larger |
| `<br>` | a new line within the paragraph |

Put layout tags at the start of a paragraph.

| Tag | Layout |
|---|---|
| `<p align=center>` | center the paragraph; `align=right` puts it at the right |
| `<p indent=2>` | indent it two tab stops |
| `<p indent=2 hang=1>` | indent two stops, with the first line one stop further left |
| `<li>` | begin a bullet item. Put any `<p ...>` tag first |

You can type `x < 3` or `a & b` directly. To display a tag literally, write
`&lt;b>` for `<b>`. You can also use `&amp;` for `&`, `&gt;` for `>`,
`&quot;` for `"` and `&Tab;` for a tab.
