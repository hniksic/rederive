# Rederive system architecture

## Abstract

Rederive is an interactive computer algebra system with a worksheet,
a symbolic computation engine and an interactive plotting subsystem.
Each requires a different representation of a mathematical expression.
The worksheet preserves the structure of an authored expression for
editing and selection. The engine converts that structure into symbolic
values and chooses an algebra appropriate to each operation. The plotter
evaluates expressions numerically at a resolution determined by the view.

The principal architectural constraint is that computation may be
expensive, interrupted or repeated. The application retains the
authoritative worksheet state. A replaceable worker executes algebraic
commands, and a separate plot session maintains the state of interactive
views. Desktop and browser implementations share the language, command
semantics, numerical algorithms and geometry.

Source paths are relative to [`src/rederive/`](../src/rederive/). Unqualified
module names in the sections on symbolic semantics and simplification
refer to `engine/`.

## 1. System decomposition

The distinction between an expression and its value is fundamental to
the worksheet. Authoring `1/2 + 2/3` creates two independently selectable
fractions. Simplification produces a new entry containing `7/6`. A SymPy
sum of the two rational operands evaluates to `7/6` during construction,
at which point the two original denominators are no longer recoverable.
The worksheet therefore has its own expression model, parser and writer.

| Component | Responsibility | Principal interface |
|---|---|---|
| Application (`ui/`, `platform/`) | Interaction and platform resources | Textual events, session operations and platform services |
| Worksheet (`model/`) | Entries, selection, bindings, declarations, settings and history | `Session` and immutable expression trees |
| Language and display (`syntax/`, `display/`) | Grammar, canonical notation and layout rules | `ParseState`, `Node`, text spans and selectable regions |
| Computation (`engine/`) | Evaluation environment and intermediate values for one command | `Runner`, `Context` and command results |
| Plotting (`plot/`) | Window membership, variable roles, parameters and views | `PlotSession`, backend protocols and sampling jobs |

SymPy supplies symbolic objects and algorithms for operations such as
polynomial division, factorization and integration. Rederive determines
the meaning of worksheet operations, the assumptions under which an
algorithm applies and the representation of the result. The conversion
between the two models occurs on the computation side of the process
boundary.

The application imports `engine.client` and the data types in
`engine.boundary`. The worker imports `engine.computing`, which loads
SymPy and the computational modules. This import boundary permits
authoring, navigation, rendering and persistence independently of worker
availability. It also avoids loading the mathematical libraries twice at
application startup. Package initializers and types used by the transport
are subject to the same restriction.

### 1.1 Deployment

| Facility | Desktop | Browser |
|---|---|---|
| Application | `__main__.py`, Textual in the application process | `web/boot.py`, Textual under Pyodide with xterm.js |
| Algebraic commands | `engine/remote.py` and a child process running `engine/worker.py`, connected by a pipe | `web/engine.py` and a Web Worker running `web/worker.py`, connected by `postMessage` |
| Plot computation | Sampling thread in a dedicated plot host | Numerical code in the algebra worker |
| Plot presentation | Qt windows in the plot host | Page panes and JavaScript renderers |
| Files, clipboard and printing | `platform/desktop.py` | `platform/web.py` |

The deployment units reflect different requirements for cancellation
and state retention. Terminating a symbolic computation must preserve
the worksheet and existing plot windows. In the browser, termination
also discards cached numerical functions. The page retains the plot
descriptions needed to reconstruct them.

## 2. Worksheet and language model

### 2.1 Expression identity and notation

An immutable `model.expr.Node` records the syntactic kind, operands,
source span and, where applicable, the spelling of a leaf or operator.
A uniform tree interface allows selection, substitution and typesetting
to traverse the same structure. The Build operation constructs these
trees directly from selected operands.

Parsing depends on the active vocabulary. In Character mode, `xyz`
ordinarily denotes a product of three variables. A declaration can
establish `xyz` as a single name. Consequently the interpretation of
an expression depends on both its text and its `ParseState`.

`syntax/source.py` prepares files and author lines for parsing. Spans
index the prepared line. The lexer resolves names using the symbol table,
the vocabulary in `syntax/names.py` and syntactic lookahead.
`syntax/parser.py` implements recursive descent with precedence climbing.
Separate productions govern implicit multiplication, postfix operators,
subscripts and function application without parentheses. In particular,
`SIN x^2` parses as `SIN(x)^2`.

`syntax/writer.py` produces canonical author notation. The round-trip
contract is preservation of the expression under the corresponding
parse state, subject to the language's normalizations. Whitespace and
juxtaposition may change. The spans in a stored entry index its
canonical text, so replacing a selected subtree requires regenerating
the affected text and spans.

### 2.2 Session state and persistence

`model/session.py` implements worksheet operations independently of
Textual. The UI translates input events into those operations. A session
maintains numbered entries and their provenance, selection, definitions,
declarations and parser state. Authoring can establish a binding or
declaration while preserving unevaluated arithmetic in the entry.

`model/windows.py` represents the window layout as a binary tree of
splits. Each leaf holds a stack of overlays, each with a session. A split
copies the worksheet, after which the two histories of entries can
diverge. Settings are shared across windows. A single chronological
undo history in `model/undo.py` preserves the order of changes to those
settings. Each step restores a snapshot of the affected session and
settings. Immutable entries can be shared across snapshots.

`model/worksheet.py` stores expressions, annotations and prose in a
plain-text format based on canonical author notation. `model/state.py`
serializes control settings as assignments together with the variable
order. `model/dfw.py` imports binary Derive for Windows worksheets.

### 2.3 Layout and selection

Layout and painting use separate coordinate systems from the source
text. `display/layout.py` derives a hierarchy of boxes with dimensions
and relative positions. `display/boxes.py` paints the boxes into a cell
grid and constructs a corresponding hierarchy of selectable rectangles.
Each selectable subexpression occupies one rectangle, including its
padding.

Special forms in `display/forms.py` specify operand placement and
navigation order independently. In a definite integral the bounds
appear above and below the integral sign, while navigation visits the
integrand and variable before the bounds. The common expression tree
connects this spatial selection to the text range used for editing.

## 3. Command execution and recovery

### 3.1 Request protocol

The asynchronous `Runner` interface separates session operations from
the transport. For an algebraic command the session resolves the target
entry or selected subtree and supplies its tree, the relevant parse
state and an `engine.context.Context`. The context includes bindings,
domain declarations, arithmetic settings and the state required by
program evaluation. An in-process implementation supports computation
and testing through the same interface.

The desktop client waits for pipe traffic on a thread. The browser
client completes a future when a worker message arrives. Both use the
command table in `engine/worker.py` and the recovery policy in
`engine/policy.py`. The event loop remains available for interaction
during computation.

A SymPy operation can run for an extended period without returning
control to the caller. Cancellation therefore terminates the worker.
The pending request fails, and the client normally starts a replacement.
Repeated failure before the startup handshake suppresses further
automatic restarts. A replacement needs no reconstruction of worksheet
state because each request supplies its dependencies. Caches retained
between requests must be dispensable.

### 3.2 Evaluation and command effects

`engine/to_sympy.py` translates the worksheet vocabulary into SymPy
objects. The converter applies the declared assumptions, angle mode,
constant conventions and special values. SymPy constructors perform
their ordinary arithmetic evaluation. Rederive supplies additional
symbolic types for operations with distinct semantics or deferred
evaluation.

`engine/evaluate.py` extends conversion with an environment. It resolves
bindings, evaluates user functions and executes explicit commands and
calculus operations. Conditional evaluation is selective. An undecided
`IF` retains both branches in suspended form, preventing premature
effects or evaluation outside a branch's domain. `engine/native.py`
supports program execution over native integers, fractions and vectors.
The predefined library in `library/` includes functions written in the
worksheet language.

The command-local `Store` makes assignments, definitions and declarations
visible to subsequent operations within the command. Its version records
changes that can invalidate computations based on earlier bindings.
The worker returns the resulting effects to the session through
`Result.performed`, together with output and any updated random state.

A `LOAD` for an unresolved file returns a request in `Result.needs`.
The session handles file access and repeats the command with the outcome
recorded in the context. A failed or interrupted command produces no
answer entry. Output already emitted through `DISPLAY` can remain in
the worksheet.

### 3.3 Result representation

`engine.pipeline.simplified` returns a symbolic value for computations
that continue in the engine. The worksheet-facing `simplify` operation
has an additional obligation. Further commands consume a worksheet
expression and can consequently see different operands from those in
the engine. The reader and writer participate in establishing the
result of exact simplification (§5.5). `engine/printer.py` constructs
a tree in the worksheet vocabulary. `engine/from_sympy.py` uses the
syntax writer to produce its text and source spans.

Precision governs computation. Notation governs presentation. A
`Result` can consequently contain two trees. `node` is the displayed
and saved expression. `value`, when present, retains the computed value
at greater precision. `Result.exact` selects the latter when available.
For example, a decimal display of one third can retain the ratio `1/3`
for further arithmetic. An explicit approximation can itself have a
rational representation of the approximation (`engine/approximation.py`).

A command on a selected subexpression produces a new enclosing entry.
The session normally splices the answer into the canonical text and
parses the result. If the original reading cannot be recovered, it
replaces the corresponding subtree and writes the complete expression.

## 4. Symbolic semantics

### 4.1 Domain and scope

Undeclared variables are real. A symbolic identity requires evidence
that it holds under the applicable assumptions. For example,
`SQRT(x^2)` simplifies to `ABS(x)` for an undeclared variable. The
engine uses exact sign, interval and enclosure calculations in
`positivity.py`, `intervals.py` and `enclosure.py`. An inconclusive
calculation leaves the property undecided. Numerical evidence can
reject a candidate or guide a search. Acceptance of a symbolic claim
requires an exact argument.

`engine/scopes.py` implements capture-avoiding substitution. The
integration variable of a definite integral binds occurrences in the
integrand, with the bounds evaluated in the enclosing scope. Substituting
`a = t` into `INT(F(a*t), t, 0, 1)` therefore requires renaming the
bound variable, yielding `INT(F(t*t_), t_, 0, 1)`.

### 4.2 Powers and analytic branches

Ordinary SymPy powers denote principal powers. The worksheet's Real
branch can select a different value. For example, the real cube root
of `-1` is `-1`, while its principal cube root is `exp(iπ/3)`. Both
satisfy the same cubic equation. Polynomial identities alone cannot
recover the branch after conversion.

`engine/branches.py` represents the distinction with `RealPower` for
odd roots and exponents that may specialize to them. The type preserves
the choice through substitution and ordinary SymPy operations such as
matrix multiplication. For real arguments, numerical root finding and
series calculations can use a representation in terms of sign and
absolute value. Integration preserves the power constructor when
incrementing the exponent. The printer can express a principal power
through an exponential and logarithm if worksheet exponentiation would
select a different branch on re-entry.

Local calculus additionally requires stability of the branch in a
neighborhood. In Real mode, `(-1)^x` equals `-1` along
`x = 1/(2n+1)` and `1` along `x = 2/(2n+1)`. Both sequences approach
zero. Direct substitution at zero would therefore give an invalid
limit. The `fixed_sheets` predicate checks local branch stability for
operations that require it, including extension of generic matrix
formulas to exceptional parameter values.

### 4.3 Solving and integration

Cancellation can remove a divisor from an equation and thereby admit
an excluded solution. `pipeline.for_solving` evaluates the original
divisors separately and retains them for validation. `inversion.py`
implements real preimages shared with simplification. `solving.py`
computes solutions. The menu command in `solve.py` can produce several
worksheet entries, while `solution_forms.py` constructs the Boolean
expressions or collections returned by language functions.

Both interfaces use `pipeline.solution_form` for exact point solutions.
The solver determines the order, restrictions and branches. The
ordinary scalar constructor supplies the arithmetic layout of each
value, including each arm of a conditional answer. In particular,
the coefficient of a principal root may occupy several rational
rows. A reality test that needs its phase extracts the common root
from those rows independently of the placement of a fraction bar.

The `engine/integration/` package separates the search for an integral
from validation and presentation. `engine/integration/proof.py` provides
checks that a candidate differentiates to the integrand and that an
antiderivative is continuous over an interval where endpoint subtraction
is proposed. `engine/integration/form.py` selects a representation of
an accepted antiderivative.
A derivative identity alone cannot justify endpoint subtraction across
a discontinuity.

## 5. Simplification

### 5.1 Design rationale

The separation of evaluation, normal form and function identities in
commit `34819f6` retained an ordered sequence of whole-expression
rewrites. An identity could become applicable after its position in
the sequence had passed. Conversely, an early expansion could remove
the information required by a later operation. Representing `SINH(x)`
as exponentials, for example, obscures its sign relation to `x`.

SymPy also evaluates when it constructs an expression. A polynomial
routine can expand an argument inside a function call, and restoring a
subexpression can invoke its constructor again. Replacing every call
with an opaque symbol prevents this interference but also hides
relations such as `COS(t) + i SIN(t) = exp(i t)`.

An early redesign separated the construction of operands from the
collection of coefficients. Its remaining weakness was the use of
the same freely evaluating expression for input, a working polynomial
and a completed answer. A product assembled after collection could
require a further division. A trigonometric identity could expose
a new logarithm coefficient. Even writing a conjunction as a chain
of comparisons could change the order of its predicates.

A subsequent implementation interpreted the emitted answer again
and compared the requested operations. This established stability
under its determinism assumptions, at the cost of repeating many
successful calculations, including the choice of frequency basis.
It also made a missing mathematical invariant indistinguishable from
an ordinary change of representation. The present design removes
that test from production. Each calculation must return data whose
interpretation survives the next boundary.

### 5.2 Arithmetic regions and local names

Three representations have distinct lifetimes.

* **Worksheet syntax** records an authored tree or an exact result.
  `value_syntax.ValueReader` uses the non-running evaluator for names,
  calls and branch semantics. It folds connected arithmetic directly,
  before constructing an evaluated SymPy product can distribute a
  multiplier or cancel a divisor. Noncommutative operations, extended
  numbers and independent signs retain their language semantics.
* **Factored arithmetic** in `factored.py` represents a term by a
  rational scale and a finite map from factors to signed integer
  multiplicities. A factor is an indivisible operand or a sum. A sum
  maps monomials to nonzero rational coefficients. The representation
  can preserve a product of large brackets without expanding it.
* **Computational expressions** expose particular relations to SymPy.
  Polynomial arithmetic, exact division, factorization, numerical
  fields and the calculus algorithms use their own appropriate domains.
  A result is imported by decomposing its arithmetic and resolving
  named operands. The layout export constructs inert sums, products
  and powers, preserving the grouping already selected.

The distinction between arithmetic and a computational expression
is observable even without a function call. In `2*(x+1)/y`, the scale
belongs to the product. If the denominator cancels and the bracket
is the only factor, the scale acts on its two rows. A former printer
rule tried to recover the scale from coefficients after the fact.
Raw conversion through SymPy can give `(2*x+2)/y` because its product
constructor distributes the 2. That spelling is stable under raw
conversion. Both readings give the same factored worksheet answer
under Simplify.

`pipeline._Builder` constructs a region of sums, products and integer
powers. Calls have subordinate argument regions. Structural recursion
descends into operands. Definitions have a different termination
condition. Generated operations must use a lower vocabulary, as when
`SEC(t)` introduces the reciprocal of `COS(t)`. A property that depends
on a removed head must be consumed first. For example, the parity of
`SINH` permits `SIGN(x)*SINH(x)` to use the argument `ABS(x)` before
the function is expressed by exponentials. The builder shares common
operands within a calculation. Only the evaluator can execute commands.

Temporary names serve distinct purposes within a region.

| Mechanism | Information retained | Scope |
|---|---|---|
| Sealing (`sealing.py`) | A protected expression and relevant properties, including variable dependence | An operation that must preserve a completed operand, held command or requested result |
| Call identities (`coordinates.Calls`) | A common key for equivalent operands, including bounded polynomial comparisons | One arithmetic calculation |
| Logarithm coordinates (`logarithms.LogView`) | Additive contributions of factors and the mapping back to their arguments | Collection through the final choice of basis |
| Formal generators (`generators.py`, `coordinates.py`) | Independent indeterminates and explicitly admitted algebraic relations | A particular polynomial or rational calculation |

Sealing is selective. A transformation can expose the calls relevant to
its identities while preserving other calls as individual operands.
This also protects the result of an explicit `FACTOR` command from
distribution and a held integral from reevaluation during collection.
The formal polynomial ring normally has rational coefficients. An
operation can explicitly extend it, for example by adjoining the
imaginary unit with the relation `i² = −1`. When the denominator is
real, cancellation preserves that property. A real factor must divide
both parts of the numerator, so two gcds over the rationals suffice.

These scopes separate algebraic independence from dependence on a
worksheet variable. A polynomial calculation may treat `SIN(x)` as an
indeterminate while differentiation still requires its dependence on
`x`. Similarly, a factored and an expanded argument can share a comparison
key without acquiring the same printed form.

### 5.3 Collection and logarithm coordinates

`engine.scalars.scalar_form` controls the lifetime of the shared
coordinates. The sequence for a fully constructed scalar is as follows.

1. `LogView.lower` expresses logarithms in additive coordinates where
   signs and branch conditions permit decomposition.
2. Visible phases with real angles enter the same arithmetic as their
   explicit sines and cosines. A quotient with related harmonics can
   cancel in Laurent coordinates before the writer in `normal.py` clears
   a complex denominator. For repeated poles with an exponential
   amplitude, conjugation reverses the unit frequencies while leaving
   the amplitude fixed. This lets the quotient keep a power of one
   norm and combine frequencies before opening any angle sums.
   The writer retains compact products and
   recursively collects like powers in worksheet variable order.
3. `trigonometry.region` selects a basis from the collected expression.
   Expand reduces circle relations before expanding angle sums, while
   their norms are still small. New arithmetic over the surviving names
   goes to the same writer. It can introduce a constant coefficient
   absent from the input.
4. `LogView.write` reconstructs logarithms from the final coefficients.
   Newly introduced arguments undergo construction in their own regions.
5. The builder imports the resulting rows into factored arithmetic.
   The surviving kind of each value determines the applicable product,
   sign or sum constructor. Grouping an exponential column can create
   a compound coefficient shared by the remaining terms.

The solver can use arithmetic collection without choosing a worksheet
frequency basis. It preserves divisors and branch information for
validation of candidate solutions.

Collection uses the first worksheet variable on which the region
depends. All generators involving that variable index the rows.
Selecting a particular call in the absence of an explicit variable
would make the order depend on the input spelling. For example,
reducing `ABS(x−1)²` introduces a polynomial in `x` alongside
`SIN(x)`. Both generators must already belong to the same axis.
A monomial whose dependence vanishes on reconstruction contributes
to the constant coefficient before collection proceeds to the next
variable. One example is `exp(t) exp(−t)`.

A product extracts the rational content of a bracket **before**
indexing it as a factor. For `s = c·p` and signed multiplicity
`n`, the scale acquires `cⁿ` and the multiplicity of `p` increases
by `n`. The rows of a primitive bracket have relatively prime integer
coefficients. In particular `(2*x+2)*(3*x+3)` has one occurrence of
the key `x+1` with multiplicity two. Extracting content from a set
of already indexed factors could silently discard a multiplicity.
Powers whose numerical content exceeds arithmetic reach remain intact.

In a sum, rational denominators belong to the individual coefficients.
In a product, primitive content can instead produce a large common
denominator. For example, `z*(x/101 + y/103 + 1)` has scale `1/10403`
and primitive bracket `103*x + 101*y + 10403`. Layout may distribute
the denominator into a single first-power bracket when there is no
symbolic divisor, each denominator decreases and the coefficients
take less space. This choice never changes the product key.

A real sign and the imaginary unit both admit a two-dimensional
coefficient representation A + B·t. The multiplication law is

    (A + B·t)(C + D·t) = (AC + d·BD) + (AD + BC)·t,    t² = d.

For the imaginary unit, d = −1. Collecting these coefficients requires
only the quadratic relation. Inversion by the conjugate additionally
requires real coefficients. For instance, at x = −1 the conjugate
candidate for `SQRT(x) + i` vanishes even though the divisor is 2i.

For a real sign s = SIGN(u), d = 1 and ABS(u) = u·s. The two possible
values at the jump also satisfy this relation. A direct sign factor
indexes a row before variable collection or rectangular separation.
The two occurrences of x in `x + (x + i y) SIGN(a)` belong to different
coefficients. Collecting first on x could duplicate the sign. At
a = 0, each written occurrence would introduce an independent choice
of ±1. The coefficient of s can itself contain a different sign or
a rectangular quotient. Its construction precedes multiplication by s.
When that product loses the sign, it joins the constant row.

There are zero divisors in this second algebra. Evaluation at s = +1
and s = −1 gives the two homomorphisms A + B·s ↦ A ± B. A product
vanishes if a factor vanishes in each image, even if the factors
are different. For example, `(ABS(x)−x)^m (ABS(x)+x)^n` vanishes
for all positive integers m and n. This test precedes cancellation.
It needs neither expansion of the powers nor division by a possible
zero divisor.

Signed multiplicities also permit translations of exponent support.
For instance `a/x + 1/x²` in a single exponential column has lowest
power −2 and polynomial part `a*x + 1`. Rational functions over one
positive exponential use a temporary Laurent variable for its step.
Cancellation and removal of the lowest denominator exponent leave
a polynomial denominator with a nonzero constant term.

A product delegates its closed numerical coefficient to the writer
for standalone numbers. This includes complex arithmetic. The choice
between a factored constant and its expansion is local to that
coefficient, independent of the other factors in the product.

For example, in
`(x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5)`, the positive factors of six
give `LN(6)` the same two coordinates as `LN(2)+LN(3)`. The coefficient
of `x` vanishes during collection. Reconstructing the constant term
then gives `LN(30)`. A frequency identity can also move a contribution
into the constant term, which explains the lifetime of the logarithm
coordinates across the basis choice.

Bounded rational factorization identifies the same factors in
`1 + 1/x²` and `(x²+1)/x²`. A monomial denominator can subsequently
be represented by negative exponents. Joining logarithm arguments may
expose additional rational content. For example,
`(TAN(t)-1)/(1+TAN(t)^2)` equals `(SIN(2*t)-COS(2*t)-1)/2` where
defined. The new arguments are constructed before the common rational
scale is assigned to the logarithm terms.

Sign information is local to the factor being extracted. A nonnegative
factor of a nonzero product is strictly positive wherever the logarithm
is defined. This deduction does not strengthen the declaration of a
variable in any other position. In particular, a nonnegative base
alone does not justify `LN(x^z) = z·LN(x)` for a variable real exponent.
At `x = z = 0` the left side is zero under worksheet conventions and
the right side is indeterminate.

Within the factorization bounds, a positive polynomial contributes
the same factors regardless of their multiplicities. For example,
`x⁴+x²+1` supplies the two positive quadratics `x²+x+1` and `x²−x+1`.
Keeping the quartic intact until a repeated factor appeared would
prevent cancellation with a quadratic supplied by another logarithm.
A product split into distinct logarithm columns of unit weight retains
its polynomial identity in `Calls`. Other weights expose powers and
quotients for the writer to display. For real `x` and `a`, the quadratic
factor of `x³+a³` is `(x−a/2)²+3a²/4`. Its logarithm can cancel separately,
leaving `LN(x+a)`. If the columns recombine to the original polynomial,
the writer can recover `LN(x³+a³)`. Factorization for comparison
therefore imposes no requirement to print the factors.

Among compatible positive bases, admissible absolute coefficient ratios
determine group membership. The sign of the common multiplier determines
which factors appear in the numerator. Reversing this orientation
preserves membership, so the writer need only partition the row once.

For explicit real coordinates, Simplify writes `LN(x+#i*y)` as the
logarithm of the modulus plus `#i*ATAN(y,x)`. The two-argument angle
retains the quadrant and the value on the negative real axis. A
complex declaration alone does not introduce coordinates.

A logarithm row separates unknown phases, positive factors, rational
valuations and the remaining constant. Equal weights on conjugate
arguments contribute the logarithm of their squared modulus when the
arguments cannot lie on the negative real axis. On that axis both
principal phases are π. The rational part uses a fixed table of small
primes. On this support the rational gcd of the weights
determines a common scale and relatively prime integer exponents.
Multiplication into a reduced fraction is reversible by trial division
over the same table. The remaining large factors have no such inverse
and retain independent coordinates. Multiplying two unknown residuals
would require factoring their product on a later read. Limits on powers
and bit lengths also apply before forming the fraction.

### 5.4 Trigonometric representations

The division of responsibility follows an algebraic criterion. An
identity that remains valid with each distinct trigonometric call
replaced by an independent indeterminate belongs to ordinary arithmetic.
Thus the arithmetic writer determines the factorization of
`s³ + 2s² + 4s` and the choice of denominator in `a/s + b/c`.
Trigonometry supplies additional relations among the indeterminates.

The earlier comparison of operation counts could reward a factored
coefficient or a common denominator that the arithmetic writer would
subsequently change. Applying the writer to every candidate would
still allow distinct representations of the same polynomial because
the writer deliberately preserves supplied products.

`engine/trigonometry.py` uses two related algebras.

* **Unit circle.** For `s = sin(t)` and `c = cos(t)`, reduction modulo
  `s² + c² − 1` yields a remainder linear in either chosen generator.
  A common power of `c` in the denominator can permit homogenization
  of the numerator in `s/c`. The polynomial computation detects this
  power in both `2c³−c` and `c(2c²−1)`. The residual factor `2c²−1`
  remains in the denominator. The common power guarantees that a
  tangent introduces no new pole. The dual construction applies to `c/s`.
* **Frequency lattice.** Each independent frequency step `t` gives a
  Laurent variable `z = exp(i t)`. Cosine and sine have images
  `(z + z⁻¹)/2` and `(z − z⁻¹)/(2i)`. The exponential `exp(2i t)` has
  image `z²`, so `(COS(t)+#i*SIN(t))^2-#e^(2*#i*t)` reduces to zero
  in the same calculation. A real amplitude remains in the coefficients.

Cancellation uses a polynomial ring with the coefficient variables
ordered before the frequency variables to limit intermediate growth.
The reduced denominator determines the available representations.
A monomial denominator shifts the exponents. Pairing opposite
frequencies recovers sines and cosines. On a single remaining axis
the Chebyshev identities `cos(nt) = Tₙ(c)` and
`sin(nt) = s Uₙ₋₁(c)` provide a polynomial representation. Unit-circle
reduction supplies the complementary basis. Both the original waves
and the computed series admit this projection. Cancellation can expose
a new harmonic, while converting part of the expression to a tangent
can obscure the original common frequency.

A binomial denominator determines a single frequency from the difference
of its exponent vectors. This frequency can span several axes. In the
tangent addition formula, cancellation leaves the frequency `2(x+y)`.
If the ratio of the two coefficients is an exact rotation and the
numerator lies on the same lattice, the quotient has the form
`P(v)/(v+1)` with `v = exp(i t)` and Laurent polynomial `P`. The identity

```
P(v)/(v+1) = (P(v) − P(−1))/(v+1) + P(−1) (1 − i tan(t/2))/2
```

separates a finite series, obtained by exact division, from the simple
pole. Only the pole requires a half step. For example,
`SIN(x)/(1+COS(x)) + COS(2*x)` becomes `TAN(x/2) + COS(2*x)` even if
the input is supplied over a common denominator. Centering the entire
quotient at a half step would introduce fractional frequencies into
the finite series.

For a rational function on one axis over the Gaussian rationals,
`wave_values.WaveRatio` records coprime polynomials P and Q, with Q
monic, and the step of their joint support. Replacing the step by
a finer step substitutes zⁿ for z. The polynomial Bézout identity
preserves coprimality under substitution. Every exponent acquires
the same multiplier n. Dividing by the gcd of the occupied exponents
and multiplying the step by that gcd therefore recovers the same
data. A constant retains no step. This argument applies to readings
within the arithmetic bounds.

For example, with `u = COS(2*x)`, division of `(u^4−1)/(u−1)` gives
`(u+1)(u²+1)`. The reduced data expose the presentation
`COS(x)^2*(3+COS(4*x))` during that calculation. No subsequent
simplification of the expanded polynomial is needed to discover it.

Independent multiplicative groups are the connected components of
the incidence graph of factors and frequencies. A coefficient on a
disjoint axis cannot obstruct the reduction above. Each component
has strictly fewer active waves than the original product. For
interacting axes and symbolic coefficients the implementation also
considers local changes of basis and joint Fourier series. Only the
collected expression participates, so two inputs that collect to the
same arithmetic supply the same candidates.

`coordinates.support` computes the occupied monomials after cancellation
with the calls treated as independent generators. For example,
`a/s + b/c` and `(ac+bs)/(sc)` occupy the same two Laurent monomials.
Support omits coefficient values and therefore cannot establish equality
of expressions. The identities used to construct the alternatives
establish their equivalence. The support is used solely for comparison.
Reconstructing a result from it would discard the original coefficients
and factorization.

The comparison retains one representative of each support. Its
ranking considers variable count, complex quantities, wave poles,
number of wave factors and occupied columns. A common scalar carries
no weight. A linear series can omit the last criterion. An existing
one-letter polynomial or a monomial may remain on a tie. Explicit
Collect and Expand select frequency collection and angle expansion
respectively.

For a complex angle with explicit real coordinates, Simplify separates
the real and imaginary parts of the circular and hyperbolic functions.
The arithmetic uses exponentials for hyperbolic functions. The writer
can recover `COSH` and `SINH` beside a sine or cosine in a product.

Integer powers of a unit phase multiply its angle in either spelling.
An exponential amplitude has its own Laurent coordinate. With
`t = EXP(x)` and `z = EXP(#i*y)`, the square of `EXP(x+#i*y)` has
coordinates `t^2*z^2`, so a common factor of `t*z-1` is visible to
polynomial division.

Numeric angles and real exponents use a common step for each family
of rational multiples. For example, `SIN(1)` and `SIN(1/2)` are the
second and first harmonics of the same angle. The offset in `SIN(x+1/2)`
uses that same first harmonic when Expand opens the sum. The corresponding
exponential coordinates are powers of a positive unit. These relations
survive substitution of a number into a symbolic result.

### 5.5 Idempotence at representation boundaries

For fixed settings, declarations, bindings and expression role,
let D construct a value from exact worksheet syntax and E emit that
syntax. A sufficient condition for idempotence is

    D(E(v)) = v                     for every admissible value v
    S(S(t)) = E(D(E(D(t)))) = E(D(t)) = S(t).

Two different values may denote the same mathematical expression.
The condition requires recoverability of each chosen value. A
reduction must preserve meaning as a separate obligation. For
example, checking an algebraically zero divisor precedes formal
cancellation. `d/d` and `0/d` are both indeterminate when d vanishes
identically. The reader can inspect the Laurent numerator for this
purpose without choosing a trigonometric presentation for d.

**Arithmetic.** For independent, recoverable generators the inverse
law follows by structural induction. A product emits each nonzero
multiplicity on its indicated side of the fraction bar and its sole
rational scale. Reading adds those signed counts. Primitive brackets
contribute unit content. When layout distributes a denominator q
into a bracket, the content calculation on those rows must recover
exactly 1/q and the same primitive bracket within arithmetic reach.
A lone sum with scale has already become
scaled rows. A sum emits each nonzero monomial once. Reading restores
the same keys by the product argument. Empty and singleton supports
have already become zero or their unique term. Ordering contributes
no information. Cotangent denotes a negative multiplicity of tangent.
Its angle must be settled before a reciprocal can enter the product.
The choice of a Laurent origin precedes export. Packing an integral
offset into a positive integer base is reversed when the generator
is read.

**Other constructors.** A call requires the same meaning and completed
arguments on input. A vector or set requires completed elements. A
top-level equation preserves its role even where a predicate with
the same sides would be decidable. The Boolean constructor identifies
comparisons by their oriented endpoints before forming chains. Constant
equations and unit clauses propagate along dependencies. Each newly
fixed variable or eliminated literal reduces the remaining problem.
For bounded truth tables, elimination of inessential variables precedes
the choice between minimized conjunctive and disjunctive forms.

**Extent of the argument.** A local inverse for factored arithmetic
does not establish that a computational view will choose those same
factors again. The reduced one-axis wave ratio and the recoverable
rational logarithm coordinates provide stronger invariants in their
respective domains. The general writer still makes bounded choices
among presentations, in particular on interacting frequency axes,
nested algebraic extensions and mixed symbolic coefficients. A
universal proof would also have to establish that these choices,
their applicability bounds and the construction of every generated
operand are invariant on the emitted language. The implementation
does not supply such a proof. Tests of fresh evaluation measure these
remaining obligations. Production evaluation never asks Simplify to
verify its own answer.

The [scalar representation proposal](simplifier-redesign.md) describes
the changes to the computational core that a stronger guarantee would
require.

The contract concerns exact mathematical values. It excludes rounded
transcription, a suspended computation and changes to session state.
Requested forms have their own semantics. For example, `FACTOR(12)`
returns the requested decomposition `2^2*3`. Reading its text as an
ordinary product gives `12`. Retaining a distinction between the two
would require a corresponding construct in worksheet syntax.

### 5.6 Computational bounds and reproducibility

`engine/reach.py` estimates growth before constructing large powers or
expanding polynomials. Sparse inputs may require dense intermediate
storage during factorization or cancellation. The polynomial routines
therefore bound the product of the per-variable degree ranges as well
as the anticipated term count. Frequency rank, multiples and the number
of joint basis choices are also bounded.

Optional searches use input sizes and explicit step counts. For example,
the solver limits the number of root combinations it matches, and the
integrator limits the number of terms in product-to-sum expansions.
A search that declines a calculation leaves its input intact. No partial
arithmetic is published, and programs are never rerun for readback.

`engine/fresh.py` seeds SymPy's random generators and clears command-local
state such as binder substitutions and proof scratch space. SymPy's
bounded caches and the integrator's bounded result caches survive across
commands. Their hits have no effect on the limits. The command memo
records only operations actually computed. Computing P to Q supplies
no cache entry for Q. An operation that encountered a pending dependency
cannot populate the shared memo.

## 6. Interactive plotting

Plotting combines language evaluation, numerical approximation and
geometric reconstruction. These operations have different dependencies.
A change in a function definition can change the expression to be
evaluated. A change in the visible interval can change the samples
needed to represent that expression. A camera rotation changes only
the projection of existing geometry. The architecture separates these
dependencies to keep interaction responsive and to preserve the
semantics of worksheet programs.

### 6.1 Preparation and interpretation

`Session.plot_form` submits the selected expression to
`engine/plot_form.py`. Preparation is a worksheet command. It can
execute programs and update session bindings without appending an
algebraic answer. The resulting `PlotForm` supplies the expression,
its variables and domain information, and the evaluation strategy.

In exact mode, preparation first attempts to obtain closed numerical
data by approximation. This avoids expensive exact construction of
large point sets. A trial that produces a formula with free variables
or changes bindings is discarded with its effects. Exact evaluation
then establishes the symbolic formula and any effects to be retained.
Strict evaluation detects programs whose control flow requires a
numerical value for an independent variable. Such programs require
evaluation at individual sample points.

`model/plotting.py` derives possible two- and three-dimensional
interpretations from the prepared tree and its free variables. The
application supplies a default interpretation in a `plot.protocol.Add`
request. The receiving window determines the applicable interpretation
according to its dimension, coordinates and variable assignments. The
following examples assume Cartesian coordinates and the default
variable roles in a new window.

| Expression | Plane | Space |
|---|---|---|
| `SIN(x)` | Graph of a function | Height field constant along the second axis |
| `x^2 + y^2 = 4` | Implicit circle | Cylindrical surface |
| `[COS(t), SIN(t)]` | Parametric circle | Two height fields |
| `[COS(t), SIN(t), t]` | Family of three graphs | Parametric helix |

Vectors and matrices require structural classification. Two components
in one parameter can define a plane curve. Three components in one or
two parameters can define a space curve or a parametric surface,
respectively. An array of numerical points instead supplies discrete
geometry. A vector of explicit equations can describe a family of
graphs.

### 6.2 Window state and parameter binding

`plot/session.py` maintains the set of windows, their activation order
and persistent preferences. The active window receives new plots.
Within a window, the pair of worksheet identity and expression label
identifies a plot. Replotting an entry replaces its earlier plot while
keeping equally numbered entries from other worksheets distinct.

The `Plot` model in `plot/model.py` stores the expression, evaluation
context, variables and appearance. Sample arrays and toolkit objects
have separate lifetimes. The `Backend` and `WindowHandle` protocols in
`plot/backend.py` allow the session to manage windows without depending
on a particular rendering system.

Variable roles are consistent across a window. `plot/sliders.py`
distinguishes independent variables and curve parameters from names
assigned numerical values by sliders. A change of axis can alter the
interpretation of several plots and requires reclassification. A change
of slider value supplies a new argument to the existing numerical
function. Window-local parameter values do not assign worksheet
variables.

The shared control definitions in `plot/controls.py` and
`plot/forms.py` specify available operations, input fields and validation.
Bounds such as `-pi/2` use the worksheet parser. `plot/view.py` and
`plot/actions.py` implement framing, aspect constraints and view history.
The backends implement gestures and maintain the current display ranges.

### 6.3 Numerical evaluation

The sampling interface in `plot/evaluate.py` accepts arrays of
coordinates and returns values of the corresponding shape. It provides
two execution strategies with the same interface.

* **Compiled evaluation.** A closed expression is translated into a
  callable over NumPy and SciPy arrays. `engine/vectorized.py` supplies
  numerical translations for symbolic operations. It also substitutes
  stable evaluations such as `expm1(x)` for `EXP(x)-1` near zero, where
  subtraction would destroy significant digits. If vectorized evaluation
  fails, scalar evaluators based on mpmath or SymPy can supply values
  point by point. Probes limit the cost of unsuccessful fallbacks.
* **Program evaluation.** A program with input-dependent control flow,
  a deferred operation or a random draw may have no reusable symbolic
  formula. `engine.plot_form.Pointwise` evaluates the expression for
  each sample in an isolated environment. Assignments, definitions and
  output from these evaluations are discarded. Otherwise a change of
  resolution could change the worksheet. This interactive path has a
  time limit per sampling job.

Ordinary numerical functions admit complex intermediate values. The
sampler retains finite results whose imaginary component is negligible
relative to the real component and marks other samples with `NaN`.
Consequently `SQRT(x)` has a drawable real branch on the nonnegative
half-axis even when the view also contains negative arguments.
Inequalities use real inputs and yield Boolean masks. These numerical
conventions apply to rendering and do not establish symbolic domain
facts.

### 6.4 Plane curves, fields and measurements

An explicit curve is initially sampled across the visible interval.
Adaptive subdivision compares a midpoint with the chord between the
endpoints after transformation to screen coordinates. For a graph the
error is vertical. For a parametric or polar curve it is a distance in
the plane. A pixel-based tolerance allocates work according to the
detail visible at the current scale.

A large difference between adjacent ordinates can indicate either a
steep continuous slope or a discontinuity. The sampler examines how
the separation changes under bisection. A large unresolved gap that
persists at subpixel width causes a break in the polyline. This limits
spurious strokes across the poles of `TAN(x)` and the jump of `SIGN(x)`.
A finite sample set cannot certify continuity or reveal every feature
below the sampling scale.

Root, extremum and intersection detection uses the drawn samples to
locate candidate intervals. Numerical solvers refine the locations
against the underlying functions, including the difference of two
functions for intersections. Intervals across marked gaps are excluded.
A sign change that converges to a point with a large residual is
rejected as a possible pole. This separates measurement precision from
the pixel spacing of the displayed curve.

For an implicit equation `u = v`, the sampled quantity is the field
`u − v`. Marching squares in `plot/contour.py` locates sign changes
along cell edges. The sampler bisects each such edge until it finds
a zero or the gap in values shrinks enough to interpolate a crossing.
It discards segments where the gap persists, as at a pole or a
branch cut. A fixed rule resolves ambiguous saddle cells and also
determines connectivity on the shared faces of three-dimensional grid
cells. Inequalities produce shaded regions from the Boolean grid.

Polar coordinates belong to the window. An implicit polar curve may
require both representations of a point, `(r, θ)` and
`(−r, θ ± π)`. The sampler splits the plane at angle discontinuities
to avoid false contour crossings. Region membership uses the
nonnegative radius. Allowing either representation for `r < 1` would
include every point in the plane.

### 6.5 Spatial geometry and rendering

`plot/surface.py` constructs toolkit-independent geometry. A common
viewing box maps data coordinates into drawing coordinates. Independent
axis scaling makes the variation of a height field visible even when
its range differs greatly from the horizontal dimensions. Space curves,
parametric surfaces and numerical shapes require a common spatial scale
to preserve proportions. When several plots share a box, framing and
clipping apply to the collection.

| Representation | Sampling and reconstruction |
|---|---|
| Height field | A rectangular grid supplies heights. Finite ranges are pooled across surfaces. Percentile clipping can prevent isolated spikes from compressing the rest of the display. |
| Parametric surface | A grid in the two parameters maps to points in space. Domain boundaries are refined in parameter coordinates. |
| Space curve | Adaptive subdivision measures deviation relative to the spatial extent of the curve. Segments are clipped to the viewing box. |
| Implicit surface | Marching cubes extracts the zero level of a scalar field sampled throughout the box. Adjacent cells share vertices at interpolated edge crossings. |
| Numerical shape | The supplied points and their arrangement define segments and flat panels. |

For a height field or parametric surface, a grid cell can straddle the
edge of the real domain. The sampler refines crossings between valid
and invalid samples. The mesh and wireframe terminate at the resulting
boundary. For `SQRT(1-x^2-y^2)`, this reconstructs the circular rim of
the hemisphere without connecting vertices across the undefined
exterior.

For an implicit surface, the wireframe consists of zero contours on
grid planes. Shared contour rules align the sections with the triangles.
The field gradient supplies normals. Lighting for implicit and
parametric surfaces is invariant under reversal of the normal, since
exchanging the sides of an equation or reversing a parameter can
reverse orientation without changing the surface.

An implicit equation also presents a framing problem because its
extent is initially unknown. The View All operation samples a bounded
sequence of expanding boxes and estimates the extent on each axis
independently. A cylinder can have a finite transverse extent and
remain unbounded along its axis. The search detects sign crossings.
An isolated zero without a sign change may remain undetected.

### 6.6 Scheduling, invalidation and deployment

`plot/resample.py` constructs jobs from snapshots of the relevant plot,
view and parameter state. Jobs execute independently of live window
objects. The queue in `plot/session.py` replaces pending work with the
latest job for the same window and plot. Generation numbers prevent
obsolete results from replacing a newer view. During a slider drag,
the next sample can be requested at the latest value after the preceding
result is drawn. This permits visible progress under continuous input.

| Change | Work required |
|---|---|
| Pan, zoom or resize a plane view | Resample functions and fields at the new scale. Existing numerical data can be clipped and downsampled locally. |
| Move a slider | Evaluate affected plots with updated arguments. Compiled functions remain reusable. |
| Change the spatial domain, parameter interval or grid | Recompute affected samples and geometry. |
| Rotate or zoom the 3D camera | Project existing geometry with the updated camera. |

On the desktop, `plot/proxy.py` communicates with a persistent process
started on demand by `plot/qt/host.py`. A reader thread decodes requests
and posts them to the Qt event loop. A sampling thread performs the
expensive numerical work. The Qt thread handles interaction and
rendering. An acknowledgement establishes that a request was accepted.
Completion, failure and window closure are reported separately. This
protocol preserves existing windows across algebra worker restarts.

In the browser, `plot/web/backend.py` maintains the plot lists and
coordinates interaction with the page. `plot/web/sampler.py` executes
the common sampling jobs in the Web Worker and caches compiled functions
by expression, context and variables. Arrays pass directly to the
JavaScript renderers in the repository's `web/plot2d.js` and
`web/plot3d.js`, bypassing the page's Python runtime. For surfaces the
transferred data include triangles, wireframe and vertex colors. The
desktop and browser thus share the numerical definition of the geometry
while using independent rendering systems.

## 7. Architectural verification

The principal verification obligations correspond to the boundaries
between representations. The checks below run in the same `uv run pytest`
suite locally and in CI.

| Property | Evidence |
|---|---|
| Application and toolkit import isolation | [Package tests](../tests/test_packages.py) in fresh interpreters |
| Preservation of expression structure, spans and worksheet representation | [Answer round trips](../tests/test_answer_round_trip.py), [printer tests](../tests/test_engine_printer.py), [worksheet loading](../tests/test_worksheets.py) and [calculations from saved worksheets](../tests/test_worksheet_corpus.py) |
| Arithmetic equivalence, admissible changes of basis and domain restrictions | [Coordinate tests](../tests/test_coordinates.py), [logarithm tests](../tests/test_logarithm_coordinates.py), [wave identities](../tests/test_wave_laws.py) and [solver tests](../tests/test_solve.py) |
| Stability under fresh evaluation and bounded work | [Value construction](../tests/test_value_construction.py), [reader tests](../tests/test_value_reader.py), [statement tests](../tests/test_statement_forms.py), [idempotence tests](../tests/test_idempotence.py), [shipped expressions](../tests/test_simplify_corpus.py) and [command order tests](../tests/test_fresh.py) |
| Numerical sampling, geometry, parameter binding and backend behavior | [Plot tests](../tests/test_plot.py), [slider tests](../tests/test_plot_sliders.py) and [browser plot tests](../tests/test_plot_web.py) |

Mathematical correctness and representational stability are independent
properties. A stable expression can select the wrong branch. Equivalent
expressions can alternate on successive evaluations. Likewise, a
numerically accurate sample can produce a misleading graph if the
renderer connects points across a discontinuity. Verification therefore
covers both the values computed within each subsystem and the
interpretation of those values at the next boundary.

### Choosing regression cases

Choose the least expensive test that can observe each failure. When
several inputs exercise the same rule, keep the ones that distinguish
its decisions. A rewrite needs an example where it applies and a
nearby example where it would be wrong. A boundary value can require
a third answer. When a failure depends on scale, order or interaction
between subsystems, preserve that condition in the regression.

For example, the [library parser tests](../tests/test_expr_library.py)
read each file in source order so that earlier declarations affect
later expressions. Omitting a line would weaken that compatibility
check. The [writer tests](../tests/test_writer.py) check that saved
expressions reopen with the same tree. For the separate question of
whether an answer survives simplification and fresh evaluation, the
[corpus tests](../tests/test_simplify_corpus.py) select representative
expressions.

A development sweep compares many variations while a rule is under
investigation, as in the [generated wave cases](../tools/test_wave_readback.py).
Resolve discrepancies during that work. Put any new behavior that
needs continuing protection in the ordinary suite, as in the
[wave tests](../tests/test_wave_laws.py). No later run of the sweep
is required.
