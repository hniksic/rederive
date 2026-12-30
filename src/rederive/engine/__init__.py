"""The math engine: expression trees in, expression trees out.

See docs/ARCHITECTURE.md for the history of the
simplifier, the worker protocol and the contracts between layers.

This file is documentation only and exports no names. The package has two halves, and
nothing outside it may import from inside except through one of them (nothing inside may
import from the UI):

* `client` imports no sympy and is all the app process holds: the vocabulary that
  crosses to the worker, the exceptions a dead worker raises, and the questions answered
  by reading a tree. `remote` is an implementation over it that runs a child process;
  `policy` handles recovery when a worker dies.
* `computing` is the mathematics and imports sympy. The worker uses it, as does anything
  that computes in-process (tests, direct callers). It re-exports everything in `client`,
  so such callers need one import.

The import line thus states what a module is allowed to do. `tests/test_packages.py`
enforces that the app side stays on its half.

A `Node` tree and a `Context` go in; a `Result` with the answer's tree and its text
comes back. All commands share two converters:

* `to_sympy` translates a tree into sympy faithfully, simplifying nothing beyond sympy's
  automatic evaluation. It reads the precision mode, angle mode, input base and variable
  domains from the context.
* `from_sympy` builds an expression's tree in author notation and writes its text.

Both directions are total. Anything the engine has no mathematics for, including
constructs sympy rejects (a call with unusable arguments, a product of incompatible
shapes), becomes an inert head that keeps its operands and prints back as written.

`simplify(node, context)` evaluates a command and constructs its answer.
The evaluator resolves names and executes commands, recording effects in
the request's store for the session to apply. Scalar arithmetic runs on
the resulting values.

A connected region of sums, products and integer powers shares a table
of operand identities. A logarithm of a positive product can contribute
several additive coordinates. A sine and an exponential can be different
expressions in one frequency. This lets ordinary polynomial arithmetic
cancel them before choosing a worksheet form. A call outside the active
algebra is opaque. Its arguments have regions of their own.

The normal form writes a sum as a rational function of its most main variable, as given
by the order list. So `(x + 1)^9 + y` becomes a ninth-degree polynomial in `x`, `(y +
1)^9 + x` is left alone, and `Manage Ordering` changes both. Only sums are normalized: a
product or power that isn't a sum is never distributed, so `2*x*(x - 3)^2` and `(x +
1)*(y + 1)` come back untouched.

Every command makes two promises:

* It never raises on parser output. A rewrite that fails is skipped and the previous
  form stands.
* It never guesses. A transformation that needs a variable to be real, positive or an
  integer fires only where a declaration says so. Undeclared variables are real, as in
  Derive.

`approx` is the same pipeline with precision set to Approximate.

`factor(node, context, amount, variables)` is Derive's Factor: Simplify followed by
factoring into a product. `amount` is Trivial, Squarefree, Rational, raDical or Complex,
each including the previous, or tUring or scHmidt, which write a matrix as a product of
matrices; `variables` names the factorization variables, empty meaning all.

`expand(node, context, amount, variables)` is Derive's Expand: Simplify followed by
expanding into a sum. Everything free of `variables` (empty meaning all) is left alone,
which is how `(x + 2*y + 1)^3` expands about `x` in powers of `2*y + 1`. A ratio whose
denominator holds an expansion variable becomes partial fractions. The first five
amounts of Factor control how far to factor the denominator or expand a `ROOT_SUM`.
Complex also separates the real and imaginary parts of complex logarithms.

`solve(node, context, variables, bounds)` is Derive's soLve. It uses
`pipeline.for_solving` to retain the original divisors when preparing the equations.
It returns a *tuple* of results, one per solution, each a relation with the variable
alone on the left. `x^2 - 5*x + 6 = 0` gives two, a system gives one per solution, the
conjunction `x = 2 AND y = 1`, and an inequality gives a chained relation such as `-2 < x
< 2`. Three special answers are deliberately distinct: the empty tuple means no solutions
were found, an identity answers `x = @1` (an arbitrary value from
`Context.arbitrary_index`), and an unsolvable equation answers itself, rearranged, e.g.
`x^5 + x = -3`. None raises.

`variables` defaults to the single variable of a scalar or the most main of a system;
`bounds` (asked in Approximate mode) confine the solutions of one equation or inequality
to an interval: an equation is searched numerically in it, and an identity or a range is
cut to it, so `x^2 > 4` between 0 and 5 is `2 < x <= 5`.
Solve always works on a whole entry, since a solved subexpression can't be spliced back.

Factoring, expanding and solving live below the pipeline, because `FACTOR(u, amount, x,
...)`, `EXPAND(u, amount, x, ...)` and `SOLVE(u, x)` can be written in an expression and
Simplify evaluates them. `SOLVE` evaluates to a Boolean expression, as in Derive 6: `x =
-1 OR x = 1`; `SOLUTIONS` to the vector of the values (see `solution_forms`).

`replace(node, replacements, state)` is Derive's Manage Substitute. It computes nothing:
it replaces every match of each subtree at once and returns the result unsimplified. This
differs from the evaluation other commands start with, which substitutes assigned values.

`expression_variables(node, context)` lists an expression's variables, most main first.
`relation_of(node, context)` gives the relation operator an expression evaluates to, if
any, so Plot can draw `IM(u = v)` as an equation.

The session can pass a selected subtree to commands that return a replacement expression.

None of this bounds cost. `1000000!` simplifies eventually, `10^10^10` never does, and
sympy offers no cooperative cancellation. `remote.RemoteEngine` therefore runs the
heavy calls, with the same signatures, in a killable child process, which makes Esc
abort and a memory cap enforceable. A session without one computes in-process, which is
what tests and direct callers want.
"""
