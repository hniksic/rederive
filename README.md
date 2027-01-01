# Rederive - a mathematical assistant

Rederive is a TUI computer algebra system, a reboot of the classic [Derive for the IBM
PC](https://en.wikipedia.org/wiki/Derive_(computer_algebra_system)). It solves and plots
symbolic expressions, using [SymPy](https://www.sympy.org/en/index.html) as the underlying
math engine. It's designed for ease of use and accepts the usual mathematical notation,
such as `ax+b` or `sin^2x`.

<h3 align="center"><a href="https://hniksic.github.io/rederive/">Try it live in your browser</a></h3>
<p align="center"><sub>(Takes a moment to load on the first visit.)</sub></p>

<br>

<p align="center"><img src="docs/images/demo.webp" alt="An animated Rederive session" width="700"></p>

The people who have contributed to Rederive are listed in
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## Motivation

I was introduced to Derive in a school computer lab in Croatia in the early 1990s. It was
almost like magic, breezing through symbolic math, which I didn't even know computers
could do. And it was easy to use, easy to learn, fast, and tiny to boot. I've used
considerably more powerful math software since, but I've never had quite as much fun
playing with it.

Derive was the work of a small Hawaii company. When it came out in 1988, it was the first
computer algebra system to run on affordable microcomputers, and it became popular in
schools across the US and Europe. Texas Instruments eventually bought the company and
discontinued Derive in 2007.

Rederive is my attempt to bring back what I liked about Derive, taking advantage of some
of the nice things we have today, such as Python and
[SymPy](https://www.sympy.org/en/index.html).

Rederive's UI is modeled on the DOS versions of Derive, down to the text menus, so it will
be familiar to its old-time users. It runs in a text-mode terminal, but it makes use of
Unicode, the mouse works, plots use OpenGL, and the editor supports tab completion,
undo/redo, and access to the system clipboard. The language and built-in functions are
compatible with Derive 6 wherever possible. Rederive can also load original Derive
utility files and worksheets. Compatibility has been tested on over 800 worksheets from
the [Derive User Group newsletter archive](https://www.austromath.at/dug/dnl53.php).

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

<p align="center"><img src="docs/images/plot.webp" alt="An animated Rederive plotting session" width="700"></p>

Highlight an expression, press <kbd>p</kbd> for Plot and <kbd>p</kbd> again, and it is
drawn in a plot window.

Rederive works out what an expression is a plot of and draws it accordingly. `SIN(x)/x`
is a curve, but `x^2 + y^2 = 9` is a circle, `x^2 + y^2 < 9` is the disc inside it, and
`x^2 - y^2` is a shaded surface. A vector such as `[3SIN(3t), 3SIN(4t)]` is drawn as a
parametric curve.

## For the math nerds

Rederive does symbolic algebra and calculus over the real and complex numbers. It solves
equations and inequalities, individually or in systems, and finds roots numerically. Its
repertoire includes polynomial factorization, partial fraction decomposition, and Gröbner
bases. It does symbolic integration, finds closed forms for sums and products, and
supports symbolic linear algebra and vector calculus. Rederive comes with over 400
functions from Derive's utility library, covering subjects ranging from number theory to
ordinary differential equations. Most are written in the same small programming language
you can use to define your own functions.

Its chief strength is the care behind its simplifier. Like Derive, it aims for a
"sufficiently simple" result, eliminating superfluous variables, roots, and reducible
degrees while otherwise changing the input as little as possible. For example,
`x^2 - (x + (y+1)^50)·(x - (y+1)^50)` simplifies to `(y + 1)^100` without expanding it
into a polynomial of degree 100. It can untangle nested radicals, simplifying
`√(5 + 2√6)` to `√3 + √2`. It leaves `sin(3x)` alone, but spots the cancellation in
`sin(3x) + 4sin(x)^3` and returns `3sin(x)`. To accomplish the latter, Rederive can
enlist SymPy's polynomial arithmetic by representing trigonometric expressions as
Laurent polynomials in complex exponentials.

Rederive is exact all the way down - it doesn't use floating point to calculate or
represent numbers. Numeric literals are rational, and irrationals are symbolic, meaning
that 0.1 is exactly 1/10, √2 and π stay as they are, and √2·√2 becomes 2. Even
approximations are represented by rational numbers (π to six digits becomes 355/113,
displayed as 3.14159).

Compared with large systems such as Mathematica or Maple, Rederive's coverage is narrower.
The programming language is minimal, with few data structures beyond vectors and
matrices, so libraries that extend it with substantial new mathematics are impractical.
If you need that, you should probably turn to SymPy (or Mathematica) directly. Within
its chosen scope, however, Rederive strives to be small and dependable. That trade-off
defined the original: a system simple but powerful enough to be useful, especially in
the classroom.

## Departures from Derive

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

Rederive also goes further than Derive in several areas.

**Lambert W.** Rederive uses SymPy's Lambert W function to solve equations such as
`3^x = x^2`, which Derive leaves unsolved. The real solution is
`x = -2·LAMBERTW(LN(3)/2)/LN(3)`. Over the complex numbers, Rederive gives two infinite
families of solutions indexed by the branch of W.

**Other closed forms.** Rederive finds closed forms for integrals, sums, and products
that Derive leaves unevaluated.

```
INT(SIN(x)/x, x)               SI(x)
SUM(COMB(n,k)·x^k, k, 0, n)    (x + 1)^n
PRODUCT(1 + 1/k^2, k, 1, inf)  SINH(π)/π
```

Rederive also computes matrix exponentials, fractional powers of matrices, and inverse
Laplace transforms.

## How Rederive was built

Rederive is mostly AI-coded. I designed the program and directed its implementation over
the course of thousands of exchanges with AI coding assistants, covering everything from
the behavior of individual keystrokes to the internal architecture of the simplifier. I
went to considerable lengths to establish how the original worked, reproduce its behavior
where desirable, and ensure the quality of the implementation. A from-scratch
reimplementation of a commercial CAS is not a weekend project, and AI assistance is what
finally made it feasible for one person, decades after I first wished for it.

The mathematical foundation of Rederive is [SymPy](https://www.sympy.org/en/index.html),
a symbolic mathematics library developed by humans for two decades. Rederive builds on
that foundation with some mathematical machinery of its own. Throughout development I
insisted on extensive automated testing, both to check the correctness of the results and
to guard against regressions. Particularly valuable in this respect were examples of
Derive's actual output preserved in manuals, books, course materials and decades' worth
of worksheets contributed by its users.

If AI provenance bothers you, that is a reasonable position. But this is not a demo
one-shotted in an afternoon: it is used and maintained by its human author, who welcomes
bug reports and ideas for improvement.

## License

Rederive is distributed under the terms of the MIT license.  See [LICENSE](LICENSE) for
details.  Contributing changes is assumed to signal agreement with these licensing terms.
