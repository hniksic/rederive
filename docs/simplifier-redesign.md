# A value-based architecture for exact simplification

**Status** · Design proposal. [System architecture](ARCHITECTURE.md) describes the
implementation. The proposal concerns exact mathematical values in Simplify.
It would replace much of the general scalar writer. It preserves the worksheet
model, the evaluator, the solver's search and validation, and SymPy's algebraic
algorithms.

## 1. Decision and motivation

The remaining architectural problem is the lifetime of a mathematical
decision. A calculation may identify two expressions as the same coefficient,
eliminate a pole or select a trigonometric basis. If the result crosses the
next interface as an ordinary expression, the recipient must infer which
decisions have already been made. A subsequent construction can invalidate
them. The symptom visible to the user is that Simplify sometimes changes its
own answer.

The proposed remedy is to carry completed scalar values across the interfaces
where the current engine passes expressions. A completed value would specify
the generators, their relations, the surviving coefficients and any structure
that needs to survive emission. An operation that introduces a new coefficient
would construct it in the appropriate coefficient domain. A renderer would
choose among representations known to recover the same data.

The principal benefit would be a local argument for **idempotence**. There is
also a maintenance benefit. Changing the appearance of a fraction should
require no review of the real-root solver. Changing a polynomial algorithm
should require no review of the printer. Present behavior still contains
dependencies of both kinds.

This is a replacement project. Extending the current factored representation
at the two ends of the calculation alone would leave the central problem
intact. The investment is justified if a construction guarantee is a product
requirement and some existing presentation preferences can be relinquished.
For incremental improvements in the quality of typical answers, maintaining
the current implementation is a reasonable alternative.

Two alternatives have lower initial cost.

* **Check the answer by simplifying it again.** This detects interactions
  for which the individual constructors have no contract. Termination then
  requires cycle detection and a policy for inputs that fail to settle.
  The repeated work measured below is a direct cost. More importantly,
  this design gives no indication of which subsystem owns a new reduction.
* **Recognize completed syntax before doing any work.** A deterministic
  recognizer can admit an output language and leave every member unchanged.
  This is attractive for literals and simple products. A recognizer that
  accepts an arbitrary sum of logarithms would freeze `LN(2)+LN(3)` as
  entered. One that accepts precisely the output of the best available
  coefficient and frequency calculation risks duplicating that calculation.
  Use recognition where membership is cheap to establish independently.

## 2. How the current design arose

Commit `34819f6` separated evaluation, a normal form for arithmetic and
identities for function applications. This made it possible to reason about
variable ordering, polynomial cancellation and the behavior of individual
functions separately. The identities still ran in a prescribed order over
the expression. Some destroyed information needed later, and some created
work for an operation whose turn had passed.

The work associated with the earlier normal-form proposal introduced stronger
local contracts. Commit `6b33c63` collected logarithms in a common calculation.
Commit `3204291` sealed completed arguments behind names with known properties.
Commit `e5ca3d2` treated the imaginary unit as an algebraic generator. These
changes addressed real interference between operations. Sealing an argument
prevents an unrelated polynomial calculation from expanding it. Sealing
every call independently would also hide the relation between the sine and
cosine of one angle.

The subsequent rebuild moved from whole-expression rewrites to constructing
operands and collecting connected arithmetic regions. It kept logarithm
coordinates live through changes of frequency basis. For example, in

    (x+1)*(LN(2)+LN(3)) - x*LN(6) + LN(5)

the coefficient of x vanishes and the constant row contains the logarithms
of 2, 3 and 5. The answer is `LN(30)`. Committing to the logarithm arguments
before collecting the coefficient could leave `LN(6) + LN(5)`.

An intermediate implementation checked the stability of a result by
interpreting the emitted form again. It shared calculations and avoided
replaying effects. In a development sample of 714 generated wave cases and
636 mixed inputs, 575 required one request, 35 went on to a literal, 737
ran scalar collection twice and three ran it three times. The sample was
chosen to stress composition. It gives no estimate of the prevalence of
these cases in ordinary use. The experiment established that routine
successful reductions frequently paid for a second scalar calculation.
It also made a missing invariant difficult to distinguish from an ordinary
change of spelling. The production implementation discarded this check.

The rebuild introduced immutable factored arithmetic at input and emission,
and reduced representations in several domains. A product can distinguish
its rational scale from its primitive brackets. Thus `(2*x+2)*(3*x+3)`
has one bracket with multiplicity two and scale six. A one-axis wave
quotient has a reduced polynomial representation. These are useful parts
of the proposed design.

The remaining limitation is visible in the interfaces. `ValueReader` exports
the arithmetic it reads. The general writer in `normal.py` primarily consumes
and produces SymPy expressions. Some operations on coefficients return
ordinary products to that writer. The builder imports the result again in
`spell`, where `join` can still perform mathematical construction. Recovering
the same product from its layout proves a property of the product algebra.
It leaves open whether the intervening calculation would select the same
product.

## 3. Contract

Fix the declarations, settings, bindings, branch conventions and syntactic
role of an expression. Let T be the exact worksheet trees in that context,
V the admissible completed values, D the constructor and E the deterministic
emitter. Require the following laws for successful ordinary calculations.

    D : T → V                 E : V → T
    D(E(v)) = v               for every v in V
    S = E ∘ D
    S(S(t)) = E(D(E(D(t)))) = E(D(t))

Equality in V is structural equality of normalized data. Temporary names,
sharing, memo entries and incidental order are immaterial. The inverse law
is sufficient. It is stronger than observing stable text on a sample.
It does not require the converse implication that all mathematically equal
inputs have the same value in V. A factored polynomial and its expansion
may both be admissible. Neither optimality nor a decision procedure for
general mathematical equivalence is required.

Three obligations are independent.

* **Meaning.** A reduction must respect the domain, branches and the
  worksheet's treatment of exceptional values. A stable wrong answer
  violates this obligation.
* **Termination.** Each constructor must terminate, including operations on
  newly generated expressions. Recursion over the input tree accounts for
  only the original operands.
* **Closure.** Every constructor must return an admissible value. Decoding
  any spelling the emitter can select must reconstruct it in its enclosing
  role. The proof includes choices of domain, bounds and tie breaking.

The interface to the worksheet is the exact tree, including exact readback
from rational text. Decimal transcription can discard information. A
program can change bindings or consume input. Such effects must execute
once. An explicit request for a form also has its own contract. For example,
the text `2^2*3` cannot tell a fresh parser whether the author requested
`FACTOR(12)` or ordinary multiplication. Preserving that distinction on
reentry would require syntax for it. In contrast, the scalar on the right
of a solved equation is ordinarily a mathematical value.

## 4. Representation and ownership

The proposed interfaces separate three lifetimes.

    exact worksheet syntax
             │
       evaluation and scope
             │
       region constructor  ←→  temporary computational domain  ←→  SymPy
             │
       completed value
             │
       admissible presentation
             │
       exact worksheet syntax

**Syntax and evaluation.** Retain the parser's `Node`, the existing
environment, the worker and `Result.exact`. Resolve bindings, declarations,
literal semantics, angle conventions and command effects at their current
owners. An ordinary scalar region receives typed arithmetic operations and
completed operands. Capture original divisors before formal cancellation
where the operation requires them.

**Completed values.** Use a closed set of constructors with private
construction of their normalized results. A scalar is a number, a scoped
generator with completed arguments, a primitive product, a sum indexed on
an axis, or a supported reduced extension of these. An axis identifies a
variable and all the generators on which that variable acts. Coefficients
are themselves completed values on the remaining axes. A generator may
retain a SymPy object as an opaque identity, provided its arguments, scope
and interpretation are known. An unrestricted `sp.Add`, `sp.Mul` or
`sp.Pow` cannot stand for a completed region.

**Computational domains.** A domain names just the operands relevant to
its operation and admits only the relations it can justify. Map them to
temporary indeterminates. Use SymPy's exact domains, polynomial rings,
factorization, division, gcd and number fields. Return coefficients,
remainders, multiplicities and maps of generators. Restore the names by
constructing those data in their owning domains. A backend expression
from calculus or solving enters as input to a constructor. Its automatic
grouping conveys no presentation instruction.

This retains selective sealing for binders, protected values and opaque
calls. The seals used solely to keep a completed product from being
multiplied out during transfer should disappear. There is no reason to
reimplement polynomial algorithms or the general theory of functions.
Rederive owns the choice of algebra, admissibility proofs and worksheet
semantics.

### 4.1 Scalar constructors

| Constructor | Invariant on return |
|---|---|
| Product | One rational scale, primitive factors, signed nonzero multiplicities and no redundant unit. The domain's checks for identically zero divisors precede cancellation. |
| Sum on an axis | One nonzero coefficient per key. All contributions, including those from eliminated generators, have met. Coefficients are complete on smaller support. Empty and singleton supports have been reclassified. |
| Rational function | Coprime numerator and denominator with a fixed unit convention in the admitted field. A constant denominator belongs to the coefficients. Original domain exclusions remain available to their owner. |
| Algebraic extension | Coefficients are reduced by the defining relation. Inversion requires a valid unit or a separate proof. |
| Function | The branch and meaning of the head are fixed. Every argument is complete in its scope. Any lowering has reached the vocabulary selected for that value. |
| Relation or collection | Roles, comparison orientation, bindings and element identities are settled before ordering or chain notation is chosen. |

A large product need not become a dense polynomial. A product that remains
a product has structural data of its own. If an operation chooses the
rational-function domain, it must commit to a recoverable basis. Keeping an
arbitrary record of which factors were present on input would fail when
those factors are absent on output. Either select a presentation entirely
from reduced data or give the product a distinct, recoverable form.

### 4.2 Coupled operations

A source call descends into proper subtrees. The recursive coefficient
calculation removes the leading axis. Polynomial division reduces the
degree of the remainder. A generated call must use a strictly lower
vocabulary rank, for example when a reciprocal function is defined in terms
of its primary function. Before lowering `SINH(x)`, consume the sign and
parity information that its exponential definition would obscure.

Where the dependency goes both ways, a ranking based on call names is
invalid. Combine the operations in one calculation or forgo a reduction.
For example, wave multiplication can create a constant term with a log
coefficient. The frequency calculation must operate over coefficients
whose log columns remain available until all contributions to a frequency
are known. The new constant is an insertion into that coefficient domain.
It must not initiate a second general frequency selection.

A dependency table for every generating operation is a required design
artifact. Each edge must decrease a stated measure or be internal to one
joint algebra. Discovering a cycle without such an algebra is grounds to
restrict the candidate language. Memoization changes cost and supplies no
termination argument.

### 4.3 A concrete boundary for arithmetic

Consider a rational function of x with coefficients in a field K. For a
first specification, take K to be the rationals. A completed value in this
domain has two finite maps from natural exponents to nonzero elements of K.
The denominator is monic and coprime to the numerator. The zero value has
denominator 1. In a larger coefficient domain these field operations would
require explicit implementations or a certified embedding into an exact
SymPy domain. In particular, treating arbitrary symbolic coefficients as
independent indeterminates can give an invalid proof of nonvanishing.

The interface to a polynomial calculation can be as small as

    input     ordered generators, coefficient domain, two sparse polynomials
    result    reduced numerator, reduced denominator, removed common factor

The caller supplies the original exclusions where they matter. The backend
performs exact gcd and division. The domain constructor normalizes the unit,
drops a vacuous axis and inserts the remaining coefficients in the next
enclosing value. No step requires inspecting the arguments of a newly built
SymPy quotient to determine what was canceled.

For example, the formal quotient `(2*x²−2)/(4*x−4)` reduces to the two
rows {1 ↦ 1/2, 0 ↦ 1/2} over the denominator 1. A solver still owns the
exclusion x = 1. Both `(x+1)/2` and `x/2+1/2` recover the same maps.
The emitter could choose the shorter form in the applicable worksheet
role. The coefficient arithmetic needs no parameter for that preference.

There is a genuine choice about compact products. One possible restricted
policy admits all univariate rational functions over the rationals within
a fixed degree bound and uses rational arithmetic there. Permit a factored
display of such a value only when the factors decode within the same
domain. A separate structural product can retain `(x+1)^1000000` without
expanding it. The domains need an unambiguous intersection rule. If
cancellation in a structural product leaves a small polynomial, the product
constructor must classify that result before returning it. A large input
that reduces to `x+1` cannot leave behind a hidden instruction to treat
`x+1` as a large product. A practical specification must bound the cost
of deciding membership as well as that of computing in each domain.

### 4.4 Responsibilities in the current code

| Existing decision | Proposed owner and consequence |
|---|---|
| `normal._Writer._about`, `_common_factor`, `_shared` and `factored.grouped` decide which rows go together | The axis constructor owns coefficient insertion and common factors. A display of those rows can group a denominator only by an inverse-preserving operation. The emitter has no second factor search. |
| `factored.presentation` selects the origin of a Laurent polynomial | The Laurent domain fixes the origin and retains the offset in its value. Presentation can no longer change the support. |
| `scalars.scalar_form` can call `writer.finished` again after a wave basis change | The basis transformation produces indexed contributions to completed coefficients. It never hands the region back to a general arithmetic writer. |
| `_Builder.spell` imports a general expression and `_Builder.join` may discover a new sign, power or sum | The constructor that removes a row or factor must construct the surviving kind. Emission only traverses completed values. |
| `ValueReader` builds factored arithmetic and exports a computational expression | Keep the syntax fold. Export only a selected domain with its explicit map of operands, and return domain data directly to the fold. |

These are changes of responsibility. The formulas for sign products, the
selection of polynomial generators and the Laurent translation remain
useful even when their present callers disappear.

## 5. Examples and proof obligations

### 5.1 Polynomial factors in logarithms

A historical counterexample was

    LN(x^12 - 1) + LN(x^8 + x^4 + 1) - LN(x^6 + 1).

For real x put A = x⁴+x²+1 and B = x⁴−x²+1. Both are positive.
The relevant identities are

    A           = (x²+x+1)(x²−x+1)
    x⁸+x⁴+1    = A B
    x⁶+1        = (x²+1) B
    x¹²−1       = (x²−1) A (x²+1) B.

The reduced argument is (x²−1) A² B. An earlier implementation retained
a positive polynomial as a single column unless it had a repeated factor.
Consequently A could stand beside its own two factors. The first command
gave a partially factored argument, the second expanded it and the third
exposed the repeated factors. All three are mathematically equivalent on
the domain. The disagreement was in the comparison basis.

The current correction removes the multiplicity criterion for bounded
factorization. The proposed stronger contract is that the admitted positive
part has one factor basis across **every** representation the writer can
emit. Identify primitive factors over the declared ring, assign their
signed multiplicities and collect equal columns. Retain the uncertified
phase of an argument as a unit. The identity used to move a positive
factor p is `LN(p u) = LN(p) + LN(u)` on its domain. It gives no license
to split two unknown phases. For instance, two negative real factors
would introduce an extra full turn in the sum of principal logarithms.

The row may display a short polynomial in place of its factors only
where its decoder can recover those columns. Operation count on the
input alone is insufficient. A bounded integer analogue already exists
in the rational logarithm coordinates. A product of primes in a fixed
table can be decoded by division over that table. Multiplying two
unresolved residuals together would destroy their identities.

### 5.2 A closed trigonometric fragment

For finite waves on a fixed real axis t with integral frequencies, set
c = COS(t), s = SIN(t). Multiple-angle recurrences express COS(nt) as
a polynomial in c and SIN(nt) as s times a polynomial in c. Reduction
modulo the monic relation s² = 1−c² yields a unique pair of polynomials
A(c) + s B(c) over the chosen coefficient ring.

Both `(1-COS(2*t))/2` and `SIN(t)^2` give the pair (1−c², 0). An
emitter selecting the latter can prove its inverse by that identity.
If both candidates are admitted, a deterministic cost on the pair
selects the same one on reentry. A consistent choice of the polynomial
would work equally well.

This argument assumes a fixed axis. The greatest common divisor of the
**visible** frequencies changes with the presentation in this example.
For a variable step, reduce first, discard unused axes and recover a
primitive step from the surviving support, as in the existing one-axis
wave ratio. For a rational function of c over a field, cancel the gcd
and normalize the denominator to monic form. A quotient involving s,
a nonfield coefficient ring or multiple frequencies needs its own
inversion and basis argument. A proof for the polynomial pair does
not extend automatically to these cases.

The interaction with logarithms can be specified exactly in a small
domain. Consider the part linear in logarithms of positive rational
numbers whose prime factors are in a fixed table. Represent a coefficient
as a rational constant and one rational coordinate per prime. Addition
and multiplication by rational wave coefficients preserve that space.
For example,

    LN(2) SIN(t)² + LN(2) COS(t)² + LN(3)

has a contribution +1 to the 2-coordinate of c² and a contribution −1
from reducing s². The surviving constant row has coordinates 1 at 2
and 1 at 3. It emits `LN(6)`. On readback that argument recovers those
two entries and there is no wave axis. No subsequent log or wave pass is
necessary. Multiplication of two such log coefficients is outside this
linear space. Supporting that operation would require a larger algebra,
for example polynomial rows in formal logarithm generators with explicit
rules for rejoining them.

### 5.3 Zero divisors and branch information

The quadratic algebras for the imaginary unit and real signs have the
same multiplication algorithm with different defining relations.
When s² = 1 the product (s−1)(s+1) vanishes although neither factor
is zero in the quotient. At a zero of the sign argument Rederive
admits the two values ±1. The relation holds on both branches,
but duplicating an occurrence can introduce an independent choice.
The two real functions ABS(x)−x and ABS(x)+x have
identically zero product. Neither function is identically zero.
An inverse by conjugation requires a valid norm and the appropriate
domain proof. Formal cancellation must not erase the engine's check
for an identically zero divisor.

The solver must validate solutions against the original divisors.
If a real solution comes from a complex constant times a principal
root, the phase calculation must be valid whether the constant is
presented as one factor or as two coefficient rows. Presentation
changes cannot be allowed to imply a new branch choice.

### 5.4 Presentation at an enclosing operation

The arithmetic of `(1+COS(t))/2` is the same as that of two rows with
coefficient 1/2. Under a square root the half-angle identity can give
`ABS(COS(t/2))` for real t. In a development experiment, putting the
two rows over a bar inside the constructor obscured that identity.
A second experiment applied a common bar in the general printer.
This silently regrouped the output of an explicit expansion.

The proposed interface would give the square root the completed
coefficient data, independent of how a standalone scalar is displayed.
A form requested by Expand would instead be a presentation of the
expansion in the chosen variables. A global rule on printed sums cannot
recover that role after it has been erased.

## 6. Admissible output and limits

A domain specifies a finite set of presentation constructors and the
conditions under which each can be used. For each constructor P, derive
the readback law D(P(v)) = v from its parameters and the inverse laws
for its children. The derivation must include parsing, evaluation of
newly exposed heads, ordering, signs and branch conventions. A pretty
spelling that only works with a retained object in memory is invalid.

Choose among the admitted presentations with a deterministic order.
Examples of useful criteria are the number of printed coefficient
digits, the depth of nested fractions and the number of operations.
Selection may use an estimate. It must use only recoverable data. A
shorter expression has no priority over recoverability. Where a role
admits several irreducible forms, assigning each a separate structural
value can preserve a compact product without expanding it.

Structural bounds belong to the domain. Degree, the size of a dense
coefficient box and the surviving frequency support can be suitable
when invariant on the emitted language. A bound on the number of
operations in a particular spelling usually is not. A conservative
domain may instead restrict both its inputs and its emitted products
to a class closed under the relevant conversions.

The runtime work meter remains a separate safeguard. It counts operations,
independently of elapsed time. A construction interrupted by this safeguard
must not publish partial progress. The current exact-value path retains
the input and the command path reports an interruption without replay.
For a proof covering resource limits, decoding an emitted value must
either recover the value or return that exact input unchanged. A nested
failure must propagate to the owner of the enclosing choice. A partial
coefficient cannot be accepted as a completed one. Report the frequency of
declined reductions and failed commands separately from readback success.

As a baseline, a development run over all 2,751 entries in the shipped
expression groups in [the corpus harness](../tests/test_simplify_corpus.py)
read 2,696 inputs and recorded no work interruptions. The remaining 55
entries could not be read individually by the harness. The measurement
compared the thread-local interruption count before and after the first
Simplify of each input, including nested work. It measures exposure to
the current limits on that corpus. It supplies no bound on future workloads.

## 7. Replacement plan and removal criteria

The following are acceptance gates for a future implementation. The
first gate is a specification review. No new compatibility layer is
required in the shipping engine to conduct it.

| Gate | Deliverable | Machinery that must disappear |
|---|---|---|
| Domain specification | Grammar for completed scalars, role and support rules, dependency table, resource policy and a list of intentionally relinquished preferences | Ambiguous authority for a choice of basis or grouping |
| Rational arithmetic | One owner of coefficient insertion, primitive products, division and cancellation, preserving compact products | Repeated conversions between expressions and factor lists, duplicate common-content extraction, dispatch triggered by eager arithmetic rebuilding |
| Extensions | Quadratic, root, power, logarithm and wave operations over completed coefficients with explicit inversion rules | Late repairs of generated powers and signs, independent regrouping in the emitter, reconstruction of a whole expression to insert a coefficient |
| Composition | Closed interfaces for generated operands, calls, equations, conditions, containers and exact solver values | General reimport and mathematical repair in `_Builder.spell` and `join`, repeated general writer traversals caused by a change of basis |
| Emission | Constructors for exact worksheet syntax with readback proofs and separate requested-form semantics | SymPy arithmetic as the means of carrying a presentation to its next consumer |

Retain the existing evaluator, polynomial and calculus algorithms,
generator naming inside scoped computations, proof of sign and domain
facts, checks of original divisors, and specialized algorithms with
adequate contracts. Removing a pass by distributing equivalent tests
among its callers does not meet a gate. In particular, completion of
the arithmetic gate must establish which code owns each formerly
duplicated decision and show the deleted paths in the diff.

Before migrating the remaining domains, require a complete calculation
from parsed input to fresh exact worksheet syntax for the rational
fragment, a factored product and the mixed wave and logarithm example in
§5.2. Include each as an argument and in an equation. Instrument entry
to each domain and identify the constructor responsible for every new
operand. Reject the design if any of these cases needs the old general
writer to complete its output, a second interpretation of the emitted
region, or an unexplained refusal. A successful demonstration establishes
the feasibility of the interfaces. Shipping the replacement additionally
requires explicit coverage of the remaining domain interactions.

## 8. Verification and investment

The proof should proceed by induction over admissible values. Assume
the inverse laws for the completed operands. Show that the constructor
reconstructs the same support, coefficients and surviving kind for each
permitted emission, including degenerate results such as a constant or
a canceled denominator. Apply the same argument to the enclosing role.
Document separately the decreasing measure for generated operations.
An unsupported interaction requires a smaller admitted language or a
different representation.

Independent verification should include the following.

* Check multiplication, reduction, factor multiplicities and division
  identities over exact SymPy domains. Where possible, check the defining
  identity by a different algorithm from the one producing the result.
* Generate completed values directly. Exercise every admissible spelling
  through exact syntax, including fresh sessions with empty memo tables,
  alternate variable orders, branch settings and inputs next to limits.
* Test poles, zeros, unknown phases, sign discontinuities, complex
  parameters, inactive conditional arms, definitions and held binders.
  Preserve separate tests for evaluation count and command effects.
* Compare old and new answers on the full shipped corpus and on generated
  mixtures of domains. Classify changes in mathematical meaning, clarity,
  loss of reductions, determinism and cost separately. A second Simplify
  belongs in this diagnostic harness only.
* Inventory removed mechanisms, duplicated invariants, work-limit
  interruptions and maximum intermediate sizes. A smaller source tree is
  desirable but secondary to eliminating competing owners.

The main costs are specifying interacting domains, migrating every producer
of scalar results and reviewing changed output. The risk is greatest for
mixed symbolic coefficients, nested algebraic extensions, multiple
frequency axes and thresholds that depend on expression shape. There is
no evidence yet that the full set of present preferences admits a compact
closed specification. The design should be declined if preserving those
preferences requires a second general simplifier, unbounded expansion, or
an implicit reliance on the history of the input. A narrower set of
predictable reductions is a legitimate product decision if its tradeoffs
are made explicit.
