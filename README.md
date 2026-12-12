# Rederive - a friendly mathematical assistant

Rederive is a from-scratch reimplementation of Derive, the classic DOS computer algebra
system. Written on top of [SymPy](https://www.sympy.org/en/index.html), it simplifies,
solves, expands and plots a wide range of mathematical expressions and equations, both
symbolically and numerically, through an interactive menu-driven interface. What sets it
apart from SymPy in a Jupyter notebook is how it treats the user: Rederive reads `ax+b` or
`sin^2x` the way a mathematician would, and displays every result nicely typeset right in
the terminal. The UI, inspired by Derive, is tiny and opinionated, but discoverable and
user-friendly.

<h3 align="center"><a href="https://hniksic.github.io/rederive/">Try it live in your browser</a></h3>
<p align="center"><sub>(Takes a moment to load on the first visit.)</sub></p>

<br>

<p align="center"><img src="demo.webp" alt="An animated Rederive session" width="700"></p>

## Motivation

Derive was created in 1988 by a small Hawaii-based company and was the first computer
algebra system that ran on machines mere mortals could afford. It fit on a floppy and you
could learn to use it in minutes, which made it a classroom favorite across the US and
Europe. (I was introduced to it in a Croatian school computer lab around 1992.) Its
friendly and responsive UI made experimenting with math fun in a way not quite matched by
later and more advanced programs that ended up displacing it. Derive was discontinued in
2007 after having been acquired by Texas Instruments.

Rederive aims to bring the joy of Derive to today's computer users, on modern foundations.
Python offers built-in infinite-precision arithmetic, a rich scientific ecosystem, and
[SymPy](https://www.sympy.org/en/index.html) for symbolic math. Rederive uses these to
implement a user-friendly CAS heavily inspired by Derive.

Much like the DOS Derive, Rederive runs in a text-mode terminal. It follows the look&feel
of the original, but adopts many 21st century idioms. For example, the display assumes a
modern Unicode terminal, mouse buttons and scroll wheel work, plots use OpenGL, and
editing supports the system clipboard and undo/redo.

## Installing

Rederive ships as a single self-contained binary for Linux, macOS and Windows. On Linux
and macOS, one line installs it:

```
curl -LsSf https://github.com/hniksic/rederive/releases/latest/download/install.sh | sh
```

See [INSTALL.md](INSTALL.md) for Windows, for running a binary without installing it, and
for running from source.

## Usage

Move between menu items with <kbd>Tab</kbd> and <kbd>Shift-Tab</kbd> (or <kbd>Space</kbd>
and <kbd>Backspace</kbd>). Press <kbd>Enter</kbd> over "Author" to input an expression,
and then <kbd>s</kbd> to Simplify it, <kbd>l</kbd> to soLve it, etc. For example, typing
in the expression:

```
1/2 + 2/3
```

displays it as:

```
 1     2
─── + ───
 2     3
```

An expression stays unevaluated until you simplify it. Pressing <kbd>s</kbd> simplifies
the above to:

```
 7
───
 6
```

A more complex expression, such as:

```
((ax+b)^2 - (ax-b)^2) / ((cx+d)^2 - (cx-d)^2)
```

simplifies to:

```
 a·b
─────
 c·d
```

Simplify will work out what needs to be done with an expression, which includes doing the
arithmetic, canceling terms, evaluating integrals, and so on.

Calculus goes through a small menu. Author `#e^(-x^2)`, press <kbd>c</kbd> for Calculus
and <kbd>i</kbd> for Integrate, and enter the limits `0` and `inf`:

```
 ∞
╭      2
│   - x
╯  ê     dx
 0
```

Pressing <kbd>s</kbd> answers:

```
 √π
────
  2
```

## Plotting

<p align="center"><img src="plot.webp" alt="An animated Rederive plotting session" width="700"></p>

Highlight an expression, press <kbd>p</kbd> for Plot and <kbd>p</kbd> again, and it is
drawn in a plot window.

Rederive works out what an expression is a plot of and draws it accordingly. `SIN(x)/x`
is a curve, but `x^2 + y^2 = 9` is a circle, `x^2 + y^2 < 9` is the disc inside it, and
`x^2 - y^2` is a shaded surface. A vector such as `[3SIN(3t), 3SIN(4t)]` is drawn as a
parametric curve.

## For the math nerds

Mathematically, Rederive covers exact rational arithmetic, as well as algebra over
polynomials, rational functions, and elementary transcendental expressions. Equations can
be solved algebraically or numerically. The calculus menu offers limits, derivatives,
symbolic integration, Taylor polynomials, and closed forms for sums and products (`Σ
1/k^2` from 1 to ∞ is `π²/6`). Vectors and matrices are supported too, including symbolic
linear algebra, eigenvalues, and vector calculus. In the original Derive, loadable utility
files extended the core with ordinary differential equations, recurrence equations,
special functions (Bessel, elliptic, hypergeometric, zeta, and others), number theory, and
unit conversion. These utilities, [still found](https://archive.org/details/derive314cas)
in Internet archives, work in Rederive, which also bundles some definitions that were
autoloaded by the original. A small functional programming language based on conditionals,
iteration, and recursion lets users define their own functions.

Its chief strength is the care behind its simplifier. The goal is a "sufficiently simple"
result, one with no superfluous variables, roots, or reducible degrees, while transforming
the input as little as necessary: `x^2 - (x + (y+1)^50)·(x - (y+1)^50)` simplifies to
`(y + 1)^100`, not to a degree-100 polynomial, because expressions are not needlessly
expanded or forced over common denominators. It also never guesses: an identity is applied
only where it holds for every value the variables are declared to take. Variables are real
by default, so `√(x^2)` is `|x|`, but `ln(x^2 - x) - ln(x)` is only rewritten to `ln(x -
1)` after you declare x positive. Users control behavior through declarations of variable
domains, branch selection for multivalued functions, and switchable exact, approximate,
and mixed precision modes.

Rederive is exact all the way down - it doesn't use floating point to calculate or
represent numbers. Numeric literals are rational, and irrationals are symbolic, meaning
that 0.1 is exactly 1/10, √2 and π stay as they are, and √2·√2 becomes 2. Approximating an
irrational expression to n digits works out its value with sufficient precision and then
replaces it by the simplest rational that matches those digits (π to six digits becomes
355/113, displayed as 3.14159). The only inexactness is the one you request.

Compared with large systems such as Mathematica or Maple, Rederive's coverage is narrower.
Exact polynomial solving works only for equations reducible to quartics. The programming
language is minimal, with few data structures beyond vectors and matrices, so libraries
that extend it with substantial new mathematics are impractical. If you need that, you
should probably turn to SymPy (or Mathematica) directly. Within its chosen scope, however,
Rederive strives to be small and dependable. That trade-off defined the original: a system
simple but powerful enough to be useful, especially in the classroom.

## Departure from Derive

Wherever possible, Rederive tries to be compatible with Derive 6. In a few places it
deliberately differs.

**Approximation.** Derive approximates in fixed precision: every intermediate value is
rounded to the digits asked for, and the rounding errors add up, most visibly where nearly
equal values cancel. Rederive computes with enough extra digits that the result is the
exact value truncated to the requested precision. At six digits:

```
SQRT(10001) - 100              0.00499987          Derive: 0.00499722
SQRT(10^200 + 1) - 10^100      5.00000*10^-101     Derive: 0
```

**Arbitrary integer.** Rederive extends Derive's arbitrary values `@1`, `@2`, ... with
arbitrary integers `@n1`, `@n2`, ..., as on the TI-Nspire CAS. They are used to give all
solutions of a periodic equation: `SOLVE(SIN(x) = 0, x)` simplifies to `x = π·@n1`, where
Derive gives only `x = -π ∨ x = π ∨ x = 0`.

**Integrals through a pole.** A definite integral across a pole inside the interval is
`inf` or `?`, not the difference of the antiderivative's values at the ends:
`INT(1/x^2, x, -1, 1)` is `inf`, where Derive gives `-2`.

## How Rederive was built

Rederive is mostly AI-coded. I directed the implementation, following the UI and
mathematics of the original, and diverging where it made sense to do so. A from-scratch
reimplementation of a commercial CAS is not a weekend project, and AI assistance is what
finally made it feasible for one person, decades after I first wished for it.

Note, however, that the *mathematics* is not AI-written. Most symbolic computation is
entrusted to [SymPy](https://www.sympy.org/en/index.html), a library developed by humans
for two decades. Rederive provides the user interface and the layer deciding which SymPy
machinery to invoke and how to present the results. That layer is verified by an extensive
test suite checking behavior against the responses from the original Derive recorded in
preserved manuals and other sources.

If AI provenance bothers you, that is a reasonable position. But this is not a demo
one-shotted in an afternoon: it is used and maintained by its human author, who welcomes
bug reports and ideas for improvement. The people who have contributed to it are listed in
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

Rederive is distributed under the terms of the MIT license.  See [LICENSE](LICENSE) for
details.  Contributing changes is assumed to signal agreement with these licensing terms.
