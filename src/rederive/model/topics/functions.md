# Functions

By default, names ignore case. The examples show what Simplify gives.

## Elementary

```examples
LOG(8, 2)             3
SIN(30 deg)           1/2
FLOOR(7/2)            3
ABS(3 + 4 #i)         5
```

| Function | Meaning |
|---|---|
| `EXP(z)`, `LN(z)`, `SQRT(z)` | #e^z, natural logarithm, square root |
| `LOG(z)`, `LOG(z, w)` | natural logarithm; logarithm to base w |
| `SIN`, `COS`, `TAN`, `COT`, `SEC`, `CSC` | sine, cosine, tangent, cotangent, secant, cosecant |
| `ASIN`, `ACOS`, `ATAN`, `ACOT`, `ASEC`, `ACSC` | inverse functions, returning angles in radians by default. `ATAN(y, x)` and `ACOT(x, y)` are the angle of the point (x, y) |
| `ARCSIN`, `ARCCOS`, `ARCTAN`, `ARCCOT`, `ARCSEC`, `ARCCSC` | inverse functions returning degrees, e.g. `ARCSIN(1/2)` gives 30 |
| `SINH`, `COSH`, `TANH`, `COTH`, `SECH`, `CSCH` | the hyperbolic functions |
| `ASINH`, `ACOSH`, `ATANH`, `ACOTH`, `ASECH`, `ACSCH` | their inverses |
| `ABS(z)` | magnitude |
| `SIGN(z)` | −1 for negative numbers, 1 for positive numbers and ±1 at zero. For a nonzero complex number or vector, divides by its magnitude |
| `STEP(z)` | 0 below zero, 1 above. At zero the result is `±1/2 + 1/2` (0 or 1) |
| `CHI(a, z, b)` | 1 for a < z < b, −1 for b < z < a, 0 outside. At either endpoint the default is 0 or the interior value. Use `CHI(a, z, b, c, d)` to specify c at a and d at b |
| `IF(test, u, v)` | u if true or zero, v if false or nonzero, else unevaluated |
| `MAX(...)`, `MIN(...)` | of the arguments, or of a vector's or set's elements |
| `FLOOR(u)`, `FLOOR(u, v)` | greatest integer not above u, or not above u/v |
| `CEILING(u)`, `CEILING(u, v)` | least integer not below u, or not below u/v |
| `ROUND(u)`, `ROUND(u, v)` | nearest integer to u or u/v, ties toward +∞ |
| `MOD(u, v)` | remainder of u divided by v; `MOD(u)` is the fractional part |
| `MODS(u, v)` | the same, symmetric about zero |
| `RE(z)`, `IM(z)`, `CONJ(z)` | real part, imaginary part, complex conjugate |
| `PHASE(z)` | angle with the positive real axis |

SIN, COS and the other trigonometric functions take radians. For degrees,
write `SIN(30 deg)`.

## Algebra and solving

```examples
FACTOR(x^2 - 1)    (x + 1) (x - 1)
EXPAND((x + 1)^3)
    x^3 + 3x^2 + 3x + 1
SOLVE(x^2 = 4, x)   x = -2 OR x = 2
NSOLVE(COS(x) = x, x)
    x = 0.7390851332
```

| Function | Meaning |
|---|---|
| `FACTOR(u)`, `FACTOR(u, x, ...)` | factor in all variables or just those named. For a matrix, see [Vectors and matrices](help:functions/vectors-and-matrices) |
| `EXPAND(u)`, `EXPAND(u, x, ...)` | write u as a sum or in partial fractions. [Radical or Complex](help:commands/factoring-and-expanding) can go before x. Complex also splits complex logarithms into real and imaginary parts |
| `APPROX(u)`, `APPROX(u, n)` | approximate to the current precision or to n significant digits |
| `TERMS(u)` | vector of terms in a sum. `TERMS(x + 1)` gives `[x, 1]` |
| `FACTORS(u)` | vector of base and exponent pairs. `FACTORS(2x^3)` gives `[[2, 1], [x, 3]]` |
| `NUMERATOR(u)`, `DENOMINATOR(u)` | the top and the bottom of a fraction |
| `VARIABLES(u)` | the free variables of u as written, before simplifying, the main one first |
| `SUBST(u, v, w)` | u with w in place of each v |
| `QUOTIENT(u, v)`, `QUOTIENT(u, v, x)` | polynomial quotient of u by v, in x |
| `REMAINDER(u, v)`, `REMAINDER(u, v, x)` | remainder of polynomial division of u by v in x |
| `POLY_GCD(u, v)` | greatest common divisor of two polynomials |
| `POLY_MOD(u, m)`, `POLY_MODS(u, m)` | u with its coefficients reduced by MOD or MODS |
| `GROEBNER_BASIS(v, [x, y, ...])` | reduced Groebner basis of the polynomials in v, lexicographic with x > y > ... |
| `SOLVE(u, x)` | solutions as equations. Returns true if every x solves u, false if none does |
| `SOLUTIONS(u, x)` | vector of solution values, or a matrix with one row per solution of a system |
| `NSOLVE(u, x)`, `NSOLUTIONS(u, x)` | find roots numerically. For polynomials, find all roots. Otherwise search for one real root |
| `LHS(u)`, `RHS(u)` | sides of a relation, or of each relation in a vector |
| `ROOT_OF(p, t, n)` | root number n of the polynomial p in t, counted from zero, real roots first |
| `ROOT_SUM(p, t, u)` | the sum of u over every root t of the polynomial p. Try Expand with Radical to combine conjugate pairs or Complex to see a term for each root |

FACTOR and EXPAND take an optional [factoring amount](help:commands/factoring-and-expanding)
before the variables. Choose Trivial, Squarefree, Rational (the default),
Radical or Complex, e.g. `FACTOR(x^2 - 2, Radical, x)` or
`EXPAND(1/(x^2 + 1), Complex, x)`.

For real solutions only, use `SOLVE(u, x, Real)`. To restrict the search to
an interval, use `SOLVE(u, x, a, b)` or `NSOLVE(u, x, a, b)`.

For a system, give the equations and the unknowns as vectors.

```examples
SOLVE([x+y=3, x-y=1], [x,y])
    [x = 2 AND y = 1]
SOLUTIONS([x+y=3, x-y=1], [x,y])
    [[2, 1]]
```

SUBST applies successive pairs in order. Use two vectors to make all
substitutions at once, for example to exchange x and y.

```examples
SUBST(x-y, x,y, y,x)        0
SUBST(x-y, [x,y], [y,x])    y - x
```

## Calculus

```examples
DIF(SIN(x)^2, x)       SIN(2x)
INT(#e^(-x^2), x, -inf, inf)
    SQRT(pi)
LIM(SIN(x)/x, x, 0)    1
SUM(1/k^2, k, 1, inf)  pi^2/6
```

| Function | Meaning |
|---|---|
| `DIF(u, x)`, `DIF(u, x, n)` | first or nth derivative with respect to x |
| `INT(u, x)` | indefinite integral; `INT(u, x, c)` adds the constant c; `INT(u, x, a, b)` is the definite integral from a to b |
| `LIM(u, x, a)` | limit at a; `LIM(u, x, a, d)` from the right if d > 0, from the left if d < 0 |
| `SUM(u, k, a, b)` | sum over k from a to b; `SUM(u, k, a, b, s)` in steps of s; `SUM(u, k, c)` and `SUM(v)` over the elements of a vector or set |
| `PRODUCT(u, k, a, b)` | product, with the same forms as SUM |
| `TAYLOR(u, x, a, n)` | Taylor polynomial through degree n about a; `TAYLOR(u, x, n)` about 0 |
| `SUBST_DIFF(u, x, a, b)` | u at x = b minus u at x = a, by limits where u is undefined |
| `GRAD(u)`, `DIV(v)`, `CURL(v)`, `LAPLACIAN(u)` | gradient, divergence, curl, Laplacian |
| `POTENTIAL(v)`, `POTENTIAL(v, p)` | candidate scalar potential of v by integration from p. Check that its gradient is v |
| `VECTOR_POTENTIAL(v)`, `VECTOR_POTENTIAL(v, p)` | candidate vector potential of v by integration from p. Check that its curl is v |
| `SUBS(u, [x, ...], [a, ...])` | substitute the values for the variables after evaluating u. `SUBS(DIF(F(x), x), [x], [2])` means differentiate F first, then set x to 2 |
| `INTERVAL(a, b)` | range of possible values. As x approaches 0, `SIN(1/x)` oscillates without a limit. LIM reports `INTERVAL(-1, 1)` |

GRAD, DIV, CURL and LAPLACIAN take a vector of coordinates as an optional second argument,
for cylindrical or spherical coordinates.

## Vectors and matrices

```examples
VECTOR(k^2, k, 1, 5)
    [1, 4, 9, 16, 25]
[a, b, c] SUB 2           b
[1, 2, 3] . [4, 5, 6]     32
DET([1, 2; 3, 4])         -2
```

| Function | Meaning |
|---|---|
| `VECTOR(u, k, ...)` | u at each value of k |
| `MAP_LIST(u, k, ...)` | values of u as a vector, or a set for set input. Evaluates u once for each k |
| `SELECT(u, k, ...)` | the values of k for which the test u holds |
| `TABLE(u, k, ...)` | the rows [k, u] at each value of k |
| `ITERATES(u, x, a, n)` | a, u(a), u(u(a)), ... as a vector; without n, until the value repeats |
| `ITERATE(u, x, a, n)` | value after n iterations of u in x starting at a |

VECTOR, MAP_LIST, SELECT and TABLE take the same index ranges.

```
VECTOR(u, k, n)        1 to n
VECTOR(u, k, a, b)     a to b
VECTOR(u, k, a, b, s)  step s
VECTOR(u, k, v)        elements of v
```

For a matrix, `VECTOR(u, [x, y], [a, c], [b, d])` runs x from a to b
and y from c to d. For a simple sequence, `[a, b, ..., c]` starts at a
and counts in steps of b − a up to c.

| Function | Meaning |
|---|---|
| `DIM(v)` | number of elements |
| `ELEMENT(v, i)` | element i, also written `v SUB i`. Count from 1, or from the right for negative indices. `ELEMENT(m, i, j)` selects row i, column j |
| `FIRST(v)` | the first element |
| `REST(v)`, `REST(v, n)` | drop the first element or the first n elements. A negative n drops elements from the end |
| `ADJOIN(u, v)` | prepend u to v |
| `APPEND(v, w, ...)` | join the vectors in order |
| `REVERSE(v)` | the elements in reverse order |
| `INSERT(u, v, n)` | v with u before its nth element |
| `DELETE(v, n)`, `DELETE(v, w)` | v without its nth element, or without those at the indices in w |
| `REPLACE(u, v, n)` | v with u as its nth element |
| `POSITION(u, v)`, `POSITION(u, v, n)` | index of the first u in v, from the nth element on; false if none |
| `SORT(v)` | sort in ascending order. For a custom order, `SORT(v, p, x, y)` puts x before y if p is true |

A matrix is a vector of rows. Many vector operations also work on the
characters of a string or the digits of an integer. For example,
`"Rederive" SUB 3` gives `"d"` and `REVERSE(123)` gives 321.

| Function | Meaning |
|---|---|
| `STRING(u)` | express u as text or as `[operator, operand, …]`. Names and nonnegative integers give text. `STRING(1/2)` gives `["/", 1, 2]` |
| `NAME_TO_CODES(s)` | the character codes: `NAME_TO_CODES("ab")` is `[97, 98]` |
| `CODES_TO_NAME(v)` | text or integer spelled by the character codes. For example, `CODES_TO_NAME([51, 53])` gives 35 |

| Function | Meaning |
|---|---|
| `IDENTITY_MATRIX(n)` | the n by n identity matrix |
| `DOTPRODUCT` | `u DOTPRODUCT v`, or `u • v`: dot product with the second vector conjugated, or matrix multiplication for matrices |
| `CROSS(u, v)`, `CROSSPRODUCT` | cross product of three-element vectors, also written `u CROSSPRODUCT v` |
| `ROW`, `COL` | `m ROW i`, `m COL j`: row i, column j; for a vector of indices, the matrix of those rows or columns |
| `DET(m)`, `TRACE(m)`, `RANK(m)` | determinant, trace, rank |
| `ROW_REDUCE(m)`, `ROW_REDUCE(m, b)` | reduced row echelon form. For a system `m.x = b`, the second form reduces the augmented matrix `[m \| b]` |
| `CHARPOLY(m, z)` | characteristic polynomial in z |
| `EIGENVALUES(m)` | vector of distinct eigenvalues of m; `EIGENVALUES(m, z)` gives them as equations in z |

Use a backtick after a matrix to transpose it. A dot multiplies matrices
or takes the dot product of two vectors. For complex vectors, only
DOTPRODUCT conjugates the second vector.

```examples
[1, #i] . [1, #i]           0
[1, #i] DOTPRODUCT [1, #i]  2
```

`FACTOR(A, Turing)` is the matrix A as P . L . D . U . R: permutation, unit lower
triangular, pivots, unit upper triangular, reduced echelon form. `FACTOR(A, Schmidt)` is
A as Q . R by Gram-Schmidt.

## Sets

```examples
{1, 2} UNION {2, 3}       {1, 2, 3}
POWER_SET({a, b})
    {{}, {a}, {b}, {a, b}}
```

| Function | Meaning |
|---|---|
| `{u, v, ...}` | a set; `{}` is the empty set |
| `{a, b, ..., c}` | start at a and step by b − a up to c. Omit b for a step of 1 |
| `UNION`, `INTERSECTION` | `s UNION t`, `s INTERSECTION t`; also typed `∪`, `∩` |
| `\` | `s\t`: the elements of s not in t |
| `SUBSET` | `s SUBSET t`, or `s ⊆ t`: whether every element of s is in t |
| `MEMBER?(u, s)` | whether u is an element of s |
| `POWER_SET(s)`, `POWER_SET(s, n)` | all subsets, or those of n elements |

`s*t` and `s^n` are Cartesian products, as sets of vectors, and a backtick after a set is
its complement. DIM, FIRST, REST and ADJOIN work on sets as on vectors. Elements are
compared after simplifying, so x + x and 2x are one element. AND, OR and NOT on sets are
the intersection, union and complement.

## Logic and tests

NOT, AND, OR, XOR, IMP and IFF are under
[Operators and constants](help:entering/operators-and-constants).

| Function | Meaning |
|---|---|
| `EVERY(u, k, ...)`, `SOME(u, k, ...)` | whether the test u holds at every value of k, or at one of them; the values of k are given as for [VECTOR](name:VECTOR) |
| `TRUTH_TABLE(p, q, ..., u, ...)` | truth table of the expressions u over the variables p, q, ... |

These tests check the form of u after simplification.

| Test | True for |
|---|---|
| `INTEGER?(u)`, `RATIONAL?(u)` | an integer, a rational number |
| `EVEN?(u)`, `ODD?(u)` | an even or odd integer |
| `NUMBER?(u)` | a rational number, or a + b #i with a and b rational |
| `VARIABLE?(u)` | a variable or a string |
| `STRING?(u)` | a string |
| `SUM?(u)` | a symbolic sum or difference |
| `PRODUCT?(u)` | a symbolic product, quotient or negation |
| `POWER?(u)` | a symbolic power with a numeric exponent |
| `VECTOR?(u)`, `MATRIX?(u)` | a vector, a vector of rows of one length |
| `SET?(u)`, `LOGICAL?(u)` | an explicit set, true or false |
| `IDENTICAL?(u, v)` | u and v that simplify to the same expression |

Type tests ask whether u has a given type for every allowed value of its variables.

| Test | True for |
|---|---|
| `INTEGER_TYPE?(u)`, `REAL_TYPE?(u)` | an integer, a real number |
| `NUMBER_TYPE?(u)` | a number, not a vector, set, string or truth value |
| `VECTOR_TYPE?(u)` | a vector, or a variable declared Vector |
| `SET_TYPE?(u)` | a set, or a variable declared Set |
| `LOGICAL_TYPE?(u)` | a truth value, relation or logical operation, or a variable declared Logical |

## Number theory

```examples
GCD(12, 18)                 6
NEXT_PRIME(100)             101
```

| Function | Meaning |
|---|---|
| `GCD(...)`, `LCM(...)` | greatest common divisor, least common multiple |
| `PRIME?(n)` | whether n is prime |
| `NEXT_PRIME(n)`, `PREVIOUS_PRIME(n)` | the first prime above n, the last prime below n |
| `INVERSE_MOD(a, m)` | multiplicative inverse of a modulo m, or `?` if none. The inverse x satisfies `0 ≤ x < ABS(m)` and `a x ≡ 1` modulo m |
| `POWER_MOD(a, n, m)` | MOD(a^n, m), without computing a^n |
| `SHIFT(n, k)` | n shifted left k bits, right if k is negative |

## Probability and statistics

```examples
COMB(5, 2)            10
AVERAGE(1, 2, 6)      3
NORMAL(0)             1/2
```

| Function | Meaning |
|---|---|
| `COMB(n, k)` | number of ways to choose k of n items |
| `PERM(n, k)` | number of ordered selections of k of n items |
| `AVERAGE(...)`, `RMS(...)` | mean or root mean square. With several vectors or sets, returns one result per collection |
| `VARIANCE(...)`, `STDEV(...)` | sample variance and sample standard deviation (divisor n − 1) |
| `NORMAL(z)`, `NORMAL(z, m, s)` | probability of a value at or below z for a normal distribution with mean m and standard deviation s. Defaults to mean 0 and standard deviation 1 |
| `FIT(v, A)` | least squares fit of the model in v to rows of A. List the independent variables followed by the formula in v. `FIT(A)` takes v from the first row |
| `RANDOM(n)` | for n above 1, a random integer from 0 to n - 1. `RANDOM(1)` draws a fraction from 0 up to 1, which can round up to 1 at the current precision. `RANDOM(-n)` restarts the random sequence from the seed n, and `RANDOM(0)` from the clock |

To fit a line to the points (0, 1), (1, 2) and (2, 5), give FIT the
variable x and the formula `a*x + b`. It finds a and b.

```examples
FIT([x, a*x+b], [0,1; 1,2; 2,5])
    2x + 2/3
```

## Finance

| Function | Meaning |
|---|---|
| `PVAL(i, n, p, f, t)` | present value |
| `FVAL(i, n, p, v, t)` | future value |
| `PMT(i, n, v, f, t)` | payment per period |
| `NPER(i, p, v, f, t)` | number of periods |
| `RATE(n, p, v, f, t)` | interest rate per period. To search between a and b, use `RATE(n, p, v, f, t, a, b)` |

Use i for interest per period, n for the number of periods, p for each
payment, v for present value and f for future value. Set t to 1 for payments
at the start of each period or 0 for payments at the end. Omitted trailing
arguments count as zero.

Money received and money paid have opposite signs. If you borrow 1000
interest-free and repay it in ten equal installments, `PMT(0, 10, 1000)`
gives `-100` for each payment.

A vector or set as the first argument gives one result per element.
RATE works only on numbers.

## Special functions

```examples
GAMMA(5)              24
ZETA(2)               pi^2/6
INT(SIN(x)/x, x)      SI(x)
INT(#e^(x^2), x)
    SQRT(pi) ERFI(x)/2
```

| Function | Meaning |
|---|---|
| `ERF(z)`, `ERFC(z)` | error function and its complement |
| `ERFI(z)` | imaginary error function, -#i ERF(#i z) |
| `GAMMA(z)`, `DIGAMMA(z)` | gamma function and its logarithmic derivative |
| `POLYGAMMA(n, z)` | nth derivative of DIGAMMA(z) |
| `ZETA(z)` | Riemann zeta function; `ZETA(s, z)` is the Hurwitz zeta function, the sum of 1/(k + z)^s from k = 0 |
| `DILOG(z)` | dilogarithm, POLYLOG(2, 1 - z) |
| `POLYLOG(s, z)` | polylogarithm of order s at z. `POLYLOG(s, z, m)` sums `z^k/k^s` from k = 1 to m |
| `EI(z)` | exponential integral Ei. `EI(z, m)` gives its series to m terms |
| `SI(z)`, `CI(z)` | sine and cosine integrals, of SIN(t)/t and COS(t)/t |
| `SINH_INT(z)`, `COSH_INT(z)` | hyperbolic sine and cosine integrals |
| `LAMBERTW(z)` | the w with w EXP(w) = z, on the principal branch; `LAMBERTW(z, k)` is the one on branch k, an integer |

## Utility library

Over 400 functions from Derive's utility files are ready to use. You
can override any of them by defining your own function of the same
name. A new session restores the original definitions.

- [Number theory and combinatorics](#number-theory-and-combinatorics)
- [Algebra and approximation](#algebra-and-approximation)
- [Linear algebra](#linear-algebra)
- [Calculus](#calculus)
- [Differential and recurrence equations](#differential-and-recurrence-equations)
- [Plotting](#plotting)
- [Special functions](#special-functions)
- [Probability and statistics](#probability-and-statistics)

Tables marked **Helpers** describe functions used in other library definitions.

### Number theory and combinatorics

```examples
DIVISORS(12)          [1, 2, 3, 4, 6, 12]
PARTS_LIST(4)         [1, 1, 2, 3, 5]
```

| Divisors and primes | |
|---|---|
| `DIVISORS(n)` | positive divisors of the positive integer n, in increasing order |
| `DIVISOR_TAU(n)` | number of positive divisors of n |
| `DIVISOR_SIGMA(k, n)` | sum of the kth powers of the positive divisors of n |
| `EULER_PHI(n)` | number of integers from 1 to n relatively prime to n |
| `MOEBIUS_MU(n)` | 0 if a prime square divides n, otherwise 1 for an even number of distinct prime factors and −1 for odd |
| `SQUAREFREE(n)` | whether the nonzero integer n has no repeated prime factor |
| `PRIME_POWER?(n)` | whether n is a positive power of a prime, including the prime itself |
| `NTH_PRIME(n)` | nth prime, starting with 2 for n = 1 |
| `PRIMEPI(x)`, `PRIMEPI(x, d, a)` | count of primes up to and including x. For d > 1, counts primes in a, a + d, a + 2d, … |
| `EXTENDED_GCD(a, b)` | `[g, [x, y]]` with g the greatest common divisor and ax + by = g. Also accepts Gaussian integers |

| Modular arithmetic | |
|---|---|
| `SOLVE_MOD(u, x, m)` | vector of solutions of the linear equation u in x modulo m, or `[]` if none |
| `CRT(a, m)` | least nonnegative integer with the remainders in vector a modulo the corresponding pairwise coprime moduli in m |
| `JACOBI(a, b)` | Jacobi symbol of a over b. Gives `?` for even or negative b |
| `SQUARE_ROOT(a, p)` | one square root of a modulo the prime p, or `?` if none |
| `PRIMITIVE_ROOT(n)`, `PRIMITIVE_ROOT(n, a)` | least primitive root modulo n, or `?` if none. With a, starts the search at a and can return a value larger than n |

| Fractions | |
|---|---|
| `FAREY(n)` | Farey sequence of order n, excluding 0 |
| `CONTINUED_FRACTION(x, n)` | `FLOOR(x)` and the next n partial quotients of the continued fraction of x |
| `CONVERGENTS(x, k)` | continued fraction convergents from index 0 through k. Stops early at the exact value |
| `CONVERGENT(x, k)` | continued fraction convergent at index k or the last if earlier. Index 0 gives `FLOOR(x)` |

| Integer sequences | |
|---|---|
| `FIBONACCI(n)` | nth Fibonacci number, starting with 0, 1 at indices 0, 1 |
| `LUCAS(n)` | nth Lucas number, starting with 2, 1 |
| `PELL(n)` | Pell term n, starting at index 0 with 1, 0, 1, 2, … |
| `GEN_LUCAS(n, p, q, l0, l1)` | nth Lucas term from l0, l1 using coefficients p and −q. After l0 at index 0 and l1 at index 1, each term is p times the last minus q times the preceding term |
| `U_LUCAS(n, p, q)` | nth Lucas U term, starting with 0 and 1 |
| `V_LUCAS(n, p, q)` | nth Lucas V term, starting with 2 and p |
| `U_MOD(n, p, q, m)`, `V_MOD(n, p, q, m)` | corresponding terms modulo m. U requires that p² − 4q be invertible modulo m |
| `RECURRENCE(u, v, v0, m)` | first m terms, computing each new term from u with the latest term first in v. Give the starting terms v0 in reverse order |

```examples
RECURRENCE(v SUB 1 + v SUB 2, v, [1, 0], 8)
    [0, 1, 1, 2, 3, 5, 8, 13]
```

| Mersenne primes | |
|---|---|
| `LUCAS_LEHMER(p)` | Lucas–Lehmer test for primality of 2^p − 1, for odd prime p |
| `NEXT_MERSENNE_DEGREE(n)` | smallest exponent p above n for which 2^p − 1 is prime |
| `MERSENNE_LIST(n)` | first n exponents from a table of 52 known Mersenne primes |
| `MERSENNE_DEGREE(n)` | exponent of the nth tabulated Mersenne prime |
| `MERSENNE(n)` | nth tabulated Mersenne prime. Its value is `2^MERSENNE_DEGREE(n) − 1` |
| `PERFECT(n)` | perfect number from the nth tabulated Mersenne prime |

| Counting and polynomials | |
|---|---|
| `CATALAN(n)` | nth Catalan number, `COMB(2n, n)/(n + 1)` |
| `BELL(n)` | number of partitions of an n-element set |
| `PARTS(n)` | number of ways to write n as a sum of positive integers, ignoring order. Gives 1 at zero |
| `DISTINCT_PARTS(n)` | number of partitions of n into distinct parts |
| `PARTS_LIST(n)` | vector of partition counts for 0 through n |
| `STIRLING1(n, k)`, `STIRLING_CYCLE(n, k)` | number of permutations of n items with k cycles. This is the unsigned Stirling number of the first kind |
| `STIRLING2(n, k)`, `STIRLING_SUBSET(n, k)` | number of partitions of n items into k nonempty subsets. This is the Stirling number of the second kind |
| `STIRLING(n, k)` | same as STIRLING2 for nonnegative indices. For nonpositive indices it gives `STIRLING1(-k, -n)`, and for opposite signs it gives 0 |
| `BERNOULLI(n)`, `BERNOULLI_POLY(n, x)` | nth Bernoulli number and polynomial. `BERNOULLI(1)` is −1/2 |
| `EULER(n)`, `EULER_POLY(n, x)` | nth Euler number and polynomial. The odd-indexed numbers vanish |
| `CYCLOTOMIC(n, x)` | monic polynomial whose roots are the primitive nth roots of unity |

| Figurate numbers | |
|---|---|
| `POLYGONAL(n, p)` | nth p-gonal number, e.g. p = 4 gives n² |
| `POLYGONAL_PYRAMID(n, p, d)` | nth d-dimensional pyramidal number based on a p-gon |
| `TRIANGULAR(n)`, `TETRAHEDRAL(n)`, `PENTATOPE(n)` | nth triangular, tetrahedral and four-dimensional simplex numbers |
| `CENTERED(n, p)` | nth centered p-gonal number, counting a central point and n − 1 rings |
| `HEX(n)`, `STAR(n)` | centered hexagonal and star numbers, given by p = 6 and p = 12 |
| `CENTERED_PYRAMID(n, p, d)` | nth d-dimensional pyramid number formed from centered p-gons |
| `OCTAHEDRAL(n)` | nth octahedral number, from centered squares |
| `CENTERED_CUBE(n, d)` | centered d-dimensional cube number, n^d + (n − 1)^d |
| `CENTERED_HEX(n, d)` | generalized centered hexagonal number, n^(d + 1) − (n − 1)^(d + 1) |
| `RHOMBIC_DODECAHEDRAL(n)` | nth rhombic dodecahedral number, `CENTERED_HEX(n, 3)` |

### Algebra and approximation

| Solving equations | |
|---|---|
| `NEWTON(u, x, x0, n)` | x0 and n Newton iterates for u = 0 |
| `NEWTONS(u, x, x0, n)` | Newton iterates for a system, one per row. Give vectors of expressions, variables and starting values |
| `FIXED_POINT(g, x, x0, n)` | vector of x0 followed by n fixed-point iterates of g |

Omit n in these three functions to iterate until a value repeats.

```examples
NEWTON(x^2 - 2, x, 1, 3)    [1, 3/2, 17/12, 577/408]
FIXED_POINT(x/2 + 1, x, 0, 3)    [0, 1, 3/2, 7/4]
```

| Inverses and series | |
|---|---|
| `INVERSE(u, x)` | inverse function of u, expressed in x |
| `TAYLOR_SOLVE(u, x, y, x0, y0, n)` | Taylor polynomial through degree n for y as a function of x near (x0, y0) on u = 0 |
| `TAYLOR_INVERSE(u, x, y, x0, n)` | Taylor polynomial through degree n for the inverse of y = u(x) near u(x0). Gives a message if the derivative vanishes at x0 |
| `LAGRANGE_EXPANSION(u, x, y, x0, y0, n)` | inverse series for x in powers of y − y0 through degree n by Lagrange inversion, with y0 = u(x0) |
| `PADE(y, x, x0, n, d)` | Padé approximant at x0 with numerator degree at most n and denominator degree at most d |
| `CHEBYSHEV_T_SERIES(u, x, a, b, k, n)` | expands the Taylor polynomial through degree n about the midpoint of [a, b] in Chebyshev polynomials and keeps degrees 0 through k |

| Polynomials and interpolation | |
|---|---|
| `POLY_DEGREE(u, x)` | degree of u in x. Gives −1 for the zero polynomial |
| `POLY_COEFF(u, x, n)` | coefficient of x^n in u |
| `POLY_INTERPOLATE(A, x)` | Lagrange polynomial in x through the points given as rows of A |
| `POLY_INTERPOLATE_EXPRESSION(u, x, a)` | polynomial interpolating u at the x values in vector a |

| Helpers | |
|---|---|
| `NEWTON_AUX(A, x, x0, n)` | Newton iterates from the Jacobian augmented with the column of expressions |
| `TAYLOR_SOLVE_AUX(x, y, x0, y0, n, v)` | builds the implicit Taylor polynomial from the slope v by repeated differentiation |
| `TAYLOR_SOLVE_AUX2(x, y, x0, y0, n, v)` | Taylor polynomial from derivatives v. Give a vector starting with the first derivative |
| `POLY_INTERPOLATE_AUX(A, x, k, n)` | Lagrange basis polynomial equal to 1 at node k and 0 at the other nodes among the first n rows |

### Linear algebra

| Matrices and eigenvectors | |
|---|---|
| `MINOR(A, i, j)` | matrix A with row i and column j removed |
| `COFACTOR(A, i, j)` | (−1)^(i+j) times `DET(MINOR(A, i, j))` |
| `ADJOINT(A)` | classical adjugate of A, the transpose of its cofactor matrix |
| `NULL_SPACE(A)` | matrix whose columns form a basis for the solutions of Ax = 0. Gives `[]` if the only solution is zero |
| `EXACT_EIGENVECTOR(A, λ)` | basis for the eigenspace of λ, one vector per column. Gives `[]` if λ is not an eigenvalue |
| `APPROX_EIGENVECTOR(A, μ)` | unit eigenvector estimate for eigenvalue near μ |
| `MATPROD(A, B, i, j)` | entry in row i and column j of the product AB |
| `OUTER(v, w)` | outer product, the matrix whose row i is w multiplied by element i of v |
| `KRONECKER(i, j)` | Kronecker delta, 1 for equal integers and 0 otherwise |

The element operations also work on matrices, where each element is a row.

| Elements and rows | |
|---|---|
| `SWAP_ELEMENTS(v, i, j)` | exchanges elements i and j |
| `SCALE_ELEMENT(v, i, s)` | multiplies element i by s |
| `SUBTRACT_ELEMENTS(v, i, j, s)` | subtracts s times element j from element i. The default multiplier is 1 |
| `FORCE0(A, i, j, p)` | zeros entry (i, j) by subtracting a multiple of row p from row i |
| `PIVOT(A, i, j)` | uses entry (i, j) to zero the entries below it in column j. Leaves the pivot row unchanged |
| `REMOVE_ELEMENTS(v, w)` | removes all occurrences of w from v. A vector w lists the values to remove |
| `PARTITION(v, n, d)` | groups n consecutive elements at a time, advancing by d (default n). Drops incomplete groups |
| `APPEND_COLUMNS(...)` | joins matrices side by side, treating vectors alongside a matrix as columns. With only vectors, concatenates them into one vector |

| Coordinates | |
|---|---|
| `JACOBIAN(u, α)` | matrix of partial derivatives of the components of u, one column per variable in α |
| `COVARIANT_METRIC_TENSOR(A)` | transpose of the Jacobian A multiplied by A |
| `GEOMETRY_MATRIX(α, g)` | two rows giving the coordinates α and the scale factors from the square roots of the diagonal of g |
| `RECTANGULAR_TO_POLAR(x, y)` | polar coordinates [r, θ] of the point (x, y) |
| `POLAR_TO_RECTANGULAR(r, θ)` | Cartesian coordinates [x, y] of the point with radius r and angle θ |
| `POLAR_SUM(p, q)` | vector sum in polar coordinates. Give both vectors as [radius, angle] |

### Calculus

```examples
TANGENT(x^2, x, 1)    2x - 1
TANGENT(SQRT(x^2 + 1), x, inf)    x
IMP_DIF(x^2 + y^2 - 1, x, y)    -x/y
```

The tangent and perpendicular functions give y as a function of x.
Curvature is signed, using the first and second derivatives of y with
respect to x.

| Graphs and surfaces | |
|---|---|
| `TANGENT(y, x, x0)` | tangent line at x0. Use `inf` or `-inf` for an asymptote |
| `PERPENDICULAR(y, x, x0)` | normal line at x0 |
| `CURVATURE(y, x)` | signed curvature of the graph of y |
| `CENTER_OF_CURVATURE(y, x)` | coordinates of the center of the osculating circle |
| `OSCULATING_CIRCLE(y, x, θ)` | point at angle θ on the osculating circle at x |
| `TANGENT_PLANE(u, v, v0)` | expression in v that vanishes on the tangent plane to u = 0 at v0 |
| `NORMAL_LINE(u, v, v0, t)` | point at parameter t on the normal through v0 in the direction of the gradient of u |

For a parametric curve give v as [x(t), y(t)]. For a polar curve give
the radius r as a function of θ. For an implicit curve give the expression
u whose zero set is the curve.

| Parametric curves | |
|---|---|
| `PARA_DIF(v, t, n)` | nth derivative of y with respect to x along v. Defaults to the first derivative |
| `PARA_TANGENT(v, t, t0, x)`, `PARA_PERPENDICULAR(v, t, t0, x)` | tangent and normal lines at t = t0 |
| `PARA_CURVATURE(v, t)` | curvature at parameter t |
| `PARA_CENTER_OF_CURVATURE(v, t)` | center of curvature at t |
| `PARA_OSCULATING_CIRCLE(v, t, t0, φ)` | osculating circle at t0, parametrized by φ |

| Polar curves | |
|---|---|
| `POLAR_DIF(r, θ, n)` | nth Cartesian derivative of y with respect to x. Defaults to the slope |
| `POLAR_TANGENT(r, θ, θ0, x)`, `POLAR_PERPENDICULAR(r, θ, θ0, x)` | tangent and normal lines at angle θ0 |
| `POLAR_CURVATURE(r, θ)` | curvature at angle θ |
| `POLAR_CENTER_OF_CURVATURE(r, θ)` | Cartesian coordinates of the center of curvature |
| `POLAR_OSCULATING_CIRCLE(r, θ, θ0, φ)` | osculating circle at θ0, parametrized by φ |

| Implicit curves | |
|---|---|
| `IMP_DIF(u, x, y, n)` | nth derivative of y with respect to x on u = 0. Defaults to the first derivative |
| `IMP_TANGENT(u, x, y, x0, y0)`, `IMP_PERPENDICULAR(u, x, y, x0, y0)` | tangent and normal lines at (x0, y0) |
| `IMP_CURVATURE(u, x, y)` | curvature on u = 0 |
| `IMP_CENTER_OF_CURVATURE(u, x, y)` | center of curvature at (x, y) |
| `IMP_OSCULATING_CIRCLE(u, x, y, x0, y0, θ)` | osculating circle at (x0, y0), parametrized by θ |

| Limits, sums and integrals | |
|---|---|
| `LIM2(u, x, y, x0, y0)` | limit along lines through (x0, y0) of slope `@1`. Agreement along lines alone cannot establish a two-variable limit |
| `RATIO_TEST(t, n)` | limit of the absolute ratio of successive terms |
| `PROVE_SUM(t, k, a, n, s)` | base and induction step errors for sum formula s. Both must vanish to prove that s sums t from k = a to n |
| `INT_PARTS(u, v, x)` | integrates the product uv by parts, differentiating u and integrating v |
| `DEF_INT_PARTS(u, v, x, a, b)` | integrate u v by parts on [a, b], differentiating u. Takes the endpoint limits from inside |
| `INT_SUBST(y, x, u)` | integrates y by changing variable to u(x), then substitutes back |
| `DEF_INT_SUBST(y, x, u, a, b)` | integrates y from a to b by changing variable to u(x) and transforming the bounds |

For lengths, areas and volumes in the next two tables, an extra final
argument gives a density to integrate. It defaults to 1. For example,
`PARA_ARC_LENGTH([t, 0], t, 0, 2, t)` integrates t along the segment.

| Length and area | |
|---|---|
| `ARC_LENGTH(y, x, a, b)` | length of the graph of y from x = a to b |
| `PARA_ARC_LENGTH(v, t, a, b)` | length of a parametric curve in two or more dimensions from t = a to b |
| `POLAR_ARC_LENGTH(r, θ, a, b)` | length of the polar curve from angle a to b |
| `AREA(x, a, b, y, c, d)` | area for x from a to b and y from c to d. The y bounds may depend on x |
| `POLAR_AREA(r, a, b, θ, c, d)` | area between radii a and b and angles c and d. The radii may depend on θ |
| `SURFACE_AREA(z, x, a, b, y, c, d)` | area of the graph of z for x in [a,b], y in [c,d]. The y bounds may depend on x |
| `AREA_CENTROID(x, a, b, y, c, d)` | center of mass [x, y] of the region |
| `AREA_INERTIA(x, a, b, y, c, d)` | 2 by 2 inertia tensor about the origin, divided by the total mass |

| Volume | |
|---|---|
| `VOLUME(x, a, b, y, c, d, z, e, f)` | volume over x in [a,b], y in [c,d], z in [e,f]. Integrates z first, then y, then x |
| `CYLINDRICAL_VOLUME(r, a, b, θ, c, d, z, e, f)` | volume in cylindrical coordinates. Integrates radius first, then angle, then height |
| `SPHERICAL_VOLUME(r, a, b, θ, c, d, φ, e, f)` | volume in spherical coordinates. Integrates azimuth φ first, then polar angle θ, then radius |
| `VOLUME_CENTROID(x, a, b, y, c, d, z, e, f)` | center of mass [x, y, z] of the solid |
| `VOLUME_INERTIA(x, a, b, y, c, d, z, e, f)` | 3 by 3 inertia tensor about the origin, divided by the total mass |

| Solids of revolution | |
|---|---|
| `VOLUME_OF_REVOLUTION(y, x, a, b)`, `VOLUMEY_OF_REVOLUTION(y, x, a, b)` | volume swept out by the region under y on [a, b] about the x-axis and y-axis respectively |
| `AREA_OF_REVOLUTION(y, x, a, b)`, `AREAY_OF_REVOLUTION(y, x, a, b)` | surface area swept out by the graph about the x-axis and y-axis respectively. Use nonnegative radii |

| Transforms | |
|---|---|
| `LAPLACE(y, t, s)` | Laplace transform of y from t to s |
| `INVERSE_LAPLACE(y, s, t)` | inverse Laplace transform from s to t |
| `FOURIER(y, t, a, b, n)` | Fourier series through harmonic n, taking [a, b] as one period |

| Numerical calculus and data | |
|---|---|
| `DIF_NUMERIC(y, x, x0, h, n)` | centered difference estimate of the nth derivative at x0 with spacing h. Defaults to n = 1 |
| `LEFT_RIEMANN(u, x, a, b, n)` | left endpoint sum for the integral over n equal subintervals of [a, b] |
| `DIF_DATA(A)`, `DIF2_DATA(A)` | first and second derivatives from successive triples of [x, y] rows. Returns the x values paired with the estimates |
| `INT_DATA(A)` | cumulative trapezoidal integral from [x, y] rows. Pairs each x with the integral so far, starting at zero |
| `SMOOTH_VECTOR(v)` | replaces each interior value by the mean of it and its two neighbors |
| `SMOOTH_COLUMN(A, j)` | applies the same smoothing to column j of A |

| Helpers | |
|---|---|
| `default1` | default derivative order and density, initially 1 |
| `LINE_AUX(a, b, m, x)` | line of slope m through (a, b), evaluated at x |
| `CIRCLE_AUX(v, r, θ)` | point at angle θ on the circle with center v and radius r |
| `CURVATURE_AUX(p, q)` | curvature from first and second derivatives p and q |
| `CENTER_OF_CURVATURE_AUX(v, p, q)` | center of curvature from point v and derivatives p and q |
| `IMP_DIF_AUX(p, x, y, n)` | nth implicit derivative starting from slope p |
| `DIF_DATA_AUX(v, w)`, `DIF2_DATA_AUX(v, w)` | first and second derivative estimates from the displacements to two nearby data points |
| `SMOOTH_COLUMN_AUX(A, j)` | smooths row j of the transposed data matrix |

### Differential and recurrence equations

In the first table, functions ending in `_GEN` give a general solution
with constant c. Their partners use the initial value y(x0) = y0. A
solution may be implicit. A method that doesn't apply can return the
string `"inapplicable"`.

```examples
DSOLVE1(2*x*y, 1 + x^2, x, y, 0, 1)    x^2 y + y = 1
DSOLVE2_BV(0, 1, 0, x, 0, 0, pi/2, 1)    SIN(x)
RK([y], [x, y], [0, 1], 1, 1)    [[0, 1], [1, 65/24]]
```

| First-order equations | |
|---|---|
| `DSOLVE1(p, q, x, y, x0, y0)`, `DSOLVE1_GEN(p, q, x, y, c)` | solves p dx + q dy = 0 by trying an integrating factor, homogeneity, separation and generalized homogeneity. For y′ = r use p = −r and q = 1 |
| `LINEAR1(p, q, x, y, x0, y0)`, `LINEAR1_GEN(p, q, x, y, c)` | solves the linear equation y′ + p(x)y = q(x) |
| `BERNOULLI_ODE(p, q, k, x, y, x0, y0)`, `BERNOULLI_ODE_GEN(p, q, k, x, y, c)` | solves y′ + p(x)y = q(x)y^k by making y^(1 − k) the dependent variable |
| `SEPARABLE(p, q, x, y, x0, y0)`, `SEPARABLE_GEN(p, q, x, y, c)` | solves y′ = p(x)q(y) by integrating 1/q with respect to y |
| `SEP(p, q, x, y, x0, y0)`, `SEP_GEN(p, q, x, y, c)` | solves p dx + q dy = 0 by separating the factors of −p/q |
| `EXACT(p, q, x, y, x0, y0)`, `EXACT_GEN(p, q, x, y, c)` | solves p dx + q dy = 0 when the partial derivatives of p in y and q in x agree |
| `INTEGRATING_FACTOR(p, q, x, y, x0, y0)`, `INTEGRATING_FACTOR_GEN(p, q, x, y, c)` | solves p dx + q dy = 0 using a factor depending on y alone or x alone |
| `HOMOGENEOUS(r, x, y, x0, y0)`, `HOMOGENEOUS_GEN(r, x, y, c)` | solves y′ = r when r depends only on y/x |
| `GEN_HOM(r, x, y, x0, y0)`, `GEN_HOM_GEN(r, x, y, c)` | looks for a constant k making y′ = r separable by substituting y x^k |
| `FUN_LIN_CCF(r, p, q, k, x, y, x0, y0)`, `FUN_LIN_CCF_GEN(r, p, q, k, x, y, c)` | solves y′ = r when r is a function of px + qy + k |
| `LIN_FRAC(r, a, b, d, p, q, k, x, y, x0, y0)`, `LIN_FRAC_GEN(r, a, b, d, p, q, k, x, y, c)` | solves y′ = r when r depends on (ax + by + d)/(px + qy + k). The two lines must intersect in a single point |
| `ALMOST_LIN(r, b, p, q, x, y, x0, y0)`, `ALMOST_LIN_GEN(r, b, p, q, x, y, c)` | solves r y′ + p(x)b(y) = q(x) by changing variable to b(y) when b′(y)/r is independent of y |

| Other first-order methods | |
|---|---|
| `CLAIRAUT(p, q, x, y, v, c)` | for p(xv − y) = q(v) with v = y′, returns the family obtained by setting v = c and the condition for its envelope |
| `MONOMIAL_TEST(p, q, x, y)` | seeks an integrating factor of the form x^a y^b for p dx + q dy = 0 |
| `INDEP_OF(f, x)` | whether x is absent from the variables of f |
| `SEPARATE(u, x, y)` | splits a product into factors depending on x and on y. The third entry is the next factor index. Two leading zeros signal failure |

The three DSOLVE2 functions solve y″ + p y′ + q y = r.
They require p²/4 − q + p′/2 to be constant. For independent constants
in Character mode use names such as a and b. Typing `c2` means 2 times c.

| Second-order equations | |
|---|---|
| `DSOLVE2(p, q, r, x, c1, c2)` | general solution for y with constants c1 and c2 |
| `DSOLVE2_IV(p, q, r, x, x0, y0, v0)` | solution with value y0 and slope v0 at x0 |
| `DSOLVE2_BV(p, q, r, x, x0, y0, x2, y2)` | solution passing through (x0, y0) and (x2, y2) |
| `AUTONOMOUS(r, v)` | reduces y″ = r(y, v) to dv/dy = r/v, where v = y′ |
| `AUTONOMOUS_CONSERVATIVE(q, x, y, x0, y0, v0)` | x in terms of y for y″ = q(y). The initial value is y0 and the slope is v0 at x0 |
| `LIOUVILLE(p, q, x, y, c1, c2)` | implicit general solution of y″ + p(x)y′ + q(y)(y′)² = 0 |
| `EXACT2(p, q, x, y, v, c)` | first integral of p y″ + q = 0 when exact, with v standing for y′ and c the integration constant |
| `LIN_SOLVE(A, b)` | solution vector of Ax = b by row reduction for a nonsingular square matrix A |

| Approximate solutions | |
|---|---|
| `EULER_ODE(r, x, y, x0, y0, h, n)` | Euler's method for y′ = r. Returns [x, y] rows for the initial point and n steps of size h |
| `RK(r, v, v0, h, n)` | fourth-order Runge–Kutta method for a vector r of derivatives. Include the independent variable first in v and its starting value first in v0. Returns the initial row and n more rows |
| `EXTRACT_2_ELEMENTS(v, p, q)` | vector of elements p and q of v |
| `EXTRACT_2_COLUMNS(A, i, j)` | columns i and j of A as a two-column matrix for plotting |
| `PICARD(r, p, x, y, x0, y0)` | one Picard iteration for y′ = r from the trial solution p(x), with y(x0) = y0 |
| `TAYLOR_ODE1(r, x, y, x0, y0, n)` | Taylor polynomial through degree n at x0 for y′ = r with y(x0) = y0 |
| `TAYLOR_ODES(r, x, y, x0, y0, n)` | Taylor polynomials for a first-order system. Give vectors of derivatives, dependent variables and initial values |
| `TAYLOR_ODE2(r, x, y, v, x0, y0, v0, n)` | Taylor polynomial through degree n for y″ = r(x, y, v), where v = y′ and v0 is the initial slope |
| `DIRECTION_FIELD(r, x, a, b, m, y, c, d, n)` | short segments of slope r on a grid dividing [a, b] into m intervals and [c, d] into n |

| Recurrence equations | |
|---|---|
| `RECURRENCE1(r, x, y, x0, y0, n)` | pairs [x, y] starting at [x0, y0], advancing x by 1 and replacing y by r(x, y) for n steps |
| `LIN1_DIFFERENCE(p, q, x, x0, y0)` | solves y(x + 1) = p(x)y(x) + q(x) with y(x0) = y0 |
| `GEOMETRIC1(k, p, q, x, x0, y0)` | solves y(kx) = p(x)y(x) + q(x) starting at (x0, y0) |
| `CLAIRAUT_DIF(p, q, d, x, y, c)` | family of solutions of a Clairaut difference equation from p = q by replacing the difference d with c |
| `LIN2_CCF(p, q, r, x, c1, c2)` | general solution of y(x + 2) + p y(x + 1) + q y(x) = r(x) for constant p and q |
| `LIN2_CCF_BV(p, q, r, x, x0, y0, x2, y2)` | solution of the same recurrence with y(x0) = y0 and y(x2) = y2 |

| Helpers for first-order equations | |
|---|---|
| `EXACT_GEN_AUX(s, q, y)` | add a term to s so its y derivative is q |
| `INTF_AUX(μ, p, q, x, y, x0, y0)`, `INTF_GEN_AUX(μ, p, q, x, y)` | integrates after multiplying by μ, giving the initial-value equation or the general potential |
| `INTF_HLP(p, q, x, y, x0, y0)`, `INTF_GEN_HLP(p, q, x, y, c)` | tries an integrating factor depending on x for the initial-value or general solution |
| `LIN_FRAC_AUX(r, a, b, x, y, x0, y0)`, `LIN_FRAC_AUX_GEN(r, a, b, x, y, c)` | shifts the origin to (a, b) to solve a homogeneous equation with initial data or a free constant |
| `GEN_HOM_AUX(k, r, x, y, x0, y0)`, `GEN_HOM_AUX_GEN(k, r, x, y, c)` | checks the exponent k and separates variables for the initial-value or general solution |
| `TESTM1(r, x, y)` | estimates the two exponents of a monomial integrating factor using two sample points, then calls TESTM2 |
| `TESTM2(r, s, x, y)` | verify exponents s for a monomial integrating factor. Returns the monomial if the pair s satisfies the equation with coefficients r |
| `SEPARATE_AUX(f, x, y)` | collects the list of factors f into separate products for x and y |
| `SEP_HELP(s, x, y, x0, y0)`, `SEP_GEN_HELP(s, x, y, c)` | uses the separated factors s to solve with initial data or a free constant |

| Helpers for second-order equations | |
|---|---|
| `DISC_AUX(p, q, x)` | computes p²/4 − q + p′/2 |
| `LIN2_HOM(d, x)`, `LIN2_HOM_AUX(d, x)` | two independent solutions of y″ = d y. The auxiliary function handles nonzero d |
| `LIN2_PARTIC(h, r, x)` | particular solution by variation of parameters from the homogeneous pair h and forcing term r |
| `LIN2_AUX(d, p, r, x, c)`, `LIN2_AUX2(h, r, x, c)` | checks that d is constant and constructs the homogeneous pair h, then combines it with the particular solution using constants c |
| `LIN2_IV_AUX(d, p, r, x, x0, y0, v0)`, `LIN2_BV_AUX(d, p, r, x, x0, y0, x2, y2)` | checks d and builds the homogeneous pair for the initial or boundary conditions |
| `LIN2_IV_AUX2(h, r, x, x0, y0, v0)`, `LIN2_BV_AUX2(h, r, x, x0, y0, x2, y2)` | finds a particular solution from h and r before imposing the initial or boundary conditions |
| `LIN2_IV_AUX3(h, u, x, x0, y0, v0)`, `LIN2_BV_AUX3(h, u, x, x0, y0, x2, y2)` | adds a combination of h to the particular solution u to match the initial or boundary conditions |
| `EXACT2_AUX1(s, q, x, y, v)` | starts the first integral with an antiderivative s of p in v and adds the missing terms |
| `EXACT2_AUX2(r, x, y, v)` | recovers the part independent of v from the remaining expression r |
| `EXACT2_AUX3(r, u, x)` | corrects r by a function of x so its partial derivative in x is u |

| Helpers for approximation and recurrences | |
|---|---|
| `TAYLOR_ODE2_AUX(x, y, v, x0, y0, v0, n, a)` | builds the Taylor polynomial from the initial data and successive derivatives a starting at order 2 |
| `RK_AUX0(p, v, v0, n)` | takes n Runge–Kutta steps with the step size already included in p |
| `RK_AUX1(p, v, u, a)`, `RK_AUX2(p, v, u, a, b)` | compute the first and second midpoint increments respectively and pass them to the next stage |
| `RK_AUX3(p, v, u, a, b, c)` | evaluates the endpoint increment and combines all four increments for one step |
| `SEG(r, x, y, a, b)` | endpoints of a segment of slope r centered at (x, y) with half-width at most a and half-height at most b |
| `LIN2_CCF_HOM(p, q, d, x)` | two homogeneous recurrence solutions for discriminant d = p² − 4q |
| `LIN2_CCF_HOM_AUX(b, x)` | recurrence basis term for real characteristic root b. For negative b uses a cosine and a positive base, with an overall sign reversal |
| `LIN2_CCF_PARTIC(h, r, x)` | particular recurrence solution from the homogeneous pair h and forcing term r |
| `LIN2_CCF_AUX(h, r, x, c)` | combines homogeneous and particular recurrence solutions using constants c |
| `LIN2_CCF_BV_AUX(h, r, x, x0, y0, x2, y2)` | computes a particular recurrence solution before fitting the boundary values |
| `LIN2_CCF_BV_AUX2(h, u, x, x0, y0, x2, y2)` | adjusts the particular solution u by a combination of h to fit both boundary values |

### Plotting

These functions return coordinates, matrices or regions that you can
plot. For instance, `SPHERE(1, θ, φ)` gives a point on the unit sphere
as θ runs from 0 to 2π and φ from 0 to π.

| Shapes and rotations | |
|---|---|
| `SPHERE(r, θ, φ)` | point on a sphere of radius r. Here θ is the azimuth and φ is measured from the positive z-axis |
| `CYLINDER(r, θ, z)` | point at angle θ and height z on a cylinder of radius r |
| `CONE(α, θ, z)` | point on a cone at angle θ and height z. The radial factor is `z SIN(α)` |
| `TORUS(rc, rs, θ, φ)` | point on a torus with center circle radius rc and tube radius rs. θ goes around the axis and φ around the tube |
| `POLAR(r, θ)` | point [x, y] at radius r and angle θ |
| `ROTATE_X(α)`, `ROTATE_Y(α)`, `ROTATE_Z(α)` | matrices for counterclockwise rotation through α about the respective coordinate axes |
| `SQUARE_WAVE(x)` | alternating values 1 and −1 on successive unit intervals, starting with 1 on [0, 1) |
| `POLYGON_FILL(v)` | closed outline and a fill made of triangles from the first vertex. Supply the vertices in order, without repeating the first |

| Grids and projections | |
|---|---|
| `GRID(u, s, a, b, m, t, c, d, n)` | samples u at m + 1 values of s from a to b for each of n + 1 values of t from c to d |
| `ISOMETRIC(v)` | planar projection [y − x, z − (x + y)/2] of the point v = [x, y, z] |
| `ISOMETRICS(v, s, a, b, m, t, c, d, n)` | samples the planar projection of a parametric surface on the same grid as GRID |
| `COPROJECTION(v)` | swaps the two grid indices so that points along the other parameter form each curve |
| `GRID_LINES(a, b, c, o)`, `GRID_POINTS(a, b, c, o)` | grid segments and points from a to b at spacing c on three coordinate planes through o. Defaults to spacing 1 and the origin |

| Complex mappings | |
|---|---|
| `RE_IM(w)` | point [real part, imaginary part] representing w |
| `RAYS(w, z, a, b, m, n)` | segments from z to z + w(z) on a rectangular grid with opposite corners a and b and m by n subdivisions |
| `HORIZONTALS(w, z, a, b, m, n)` | images under w of horizontal grid lines between corners a and b |
| `ARCS(w, z, a, b, m, c, d, n)` | images under w of circular arcs at m + 1 radii from a to b, sampling n + 1 angles from c to d |

| Shaded regions | |
|---|---|
| `AreaUnderCurve(u, x, a, b, y)` | graph and region between zero and the positive part of u on [a, b] |
| `AreaOverCurve(u, x, a, b, y)` | graph and region between the negative part of u and zero on [a, b] |
| `AreaBetweenCurves(u, v, x, a, b, y)` | both graphs and the region between them on [a, b], even where they cross |
| `PlotInt(u, x, a, b, y)` | graph and separate positive and negative regions for a definite integral. Reversing the bounds swaps the regions |

### Special functions

| Bessel and Airy functions | |
|---|---|
| `BESSEL_J(n, z)`, `BESSEL_Y(n, z)` | Bessel functions of the first and second kinds of order n |
| `BESSEL_I(n, z)`, `BESSEL_K(n, z)` | modified Bessel functions of the first and second kinds of order n |
| `SPHERICAL_BESSEL_J(n, z)`, `SPHERICAL_BESSEL_Y(n, z)` | spherical Bessel functions of the first and second kinds of order n |
| `BESSEL_J_SERIES(n, z, m)` | Bessel J series through index m |
| `BESSEL_Y_SERIES(n, z, m)` | Bessel Y series through index m for integer n ≥ 0 |
| `BESSEL_I_SERIES(n, z, m)` | modified Bessel I series through index m |
| `BESSEL_J_ASYMP(n, z)` | leading term of Bessel J for large positive z |
| `BESSEL_Y_ASYMP(n, z)` | leading term of Bessel Y for large positive z |
| `BESSEL_I_ASYMP(n, z)` | two-term Bessel I estimate for large positive z |
| `BESSEL_K_ASYMP(n, z)` | two-term Bessel K estimate for large positive z |
| `BESSEL_J_LIST(n, z)`, `SPHERICAL_BESSEL_J_LIST(n, z)` | estimates of ordinary and spherical J by backward recurrence. Each vector has n + 2 entries starting at order 0. The last entry is a zero seed |
| `AI_SERIES(z, m)` | Airy Ai from two series through index m |
| `BI_SERIES(z, m)` | Airy Bi from two series through index m |
| `HARMONIC_NUMBER(n)` | sum of the reciprocals of 1 through n, with value 0 for n = 0 |

The elliptic integrals take the parameter m, the square of the modulus.
The amplitude φ is the upper limit of integration. Use `pi/2` for a
complete integral.

| Elliptic integrals and Jacobi functions | |
|---|---|
| `ELLIPTIC_F(φ, m)`, `ELLIPTIC_E(φ, m)` | elliptic integrals of the first and second kinds |
| `ELLIPTIC_PI(φ, m, n)` | elliptic integral of the third kind with characteristic n |
| `EIF(φ, m, n)` | estimate of `ELLIPTIC_F(φ, m)` by n duplications. Use φ between −π/2 and π/2 |
| `KI(m, n)` | approximation to the complete integral of the first kind by n arithmetic–geometric mean steps |
| `JACOBI_AGM(m, n)` | table of arithmetic means, geometric means and half differences, starting with `[1, SQRT(1-m), SQRT(m)]` |
| `JACOBI_AM(u, m, n)` | approximation to the Jacobi amplitude φ satisfying F(φ, m) = u, using n iterations |

| Exponential and Fresnel integrals | |
|---|---|
| `LI(x, m)` | logarithmic integral via `EI(LN(x), m)` |
| `EN(n, z)` | generalized exponential integral of order n, the integral of `EXP(-z t)/t^n` from 1 to infinity where it converges |
| `EI1(z, m)` | expansion of `EN(1, z)` through the power z^m |
| `EN_ASYMP(n, z, m)` | large z expansion of EN through index m |
| `DAWSON(x)` | Dawson's integral, `EXP(-x^2)` times the integral of `EXP(t^2)` from 0 to x |
| `FRESNEL_SIN(z)`, `FRESNEL_COS(z)` | integrals from 0 to z of `SIN(pi t^2/2)` and `COS(pi t^2/2)` |
| `FRESNEL_SIN_SERIES(z, m)` | Fresnel sine series through index m |
| `FRESNEL_COS_SERIES(z, m)` | Fresnel cosine series through index m |
| `FRESNEL_SIN_ASYMP(z)` | Fresnel sine estimate for large positive z |
| `FRESNEL_COS_ASYMP(z)` | Fresnel cosine estimate for large positive z |
| `FRESNEL_SIN_J(z, m)` | Fresnel sine via m+1 odd-order spherical Bessel terms |
| `FRESNEL_COS_J(z, m)` | Fresnel cosine via m+1 even-order spherical Bessel terms |

| Hypergeometric and zeta functions | |
|---|---|
| `KUMMER(a, b, z)` | confluent hypergeometric function ₁F₁(a, b, z) |
| `GAUSS(a, b, c, z)` | hypergeometric function ₂F₁(a, b, c, z) |
| `KUMMER_SERIES(a, b, z, m)` | Kummer series through z^m |
| `GAUSS_SERIES(a, b, c, z, m)` | Gauss hypergeometric series through z^m |
| `HYPERGEOMETRIC_SERIES(p, q, z, m)` | generalized hypergeometric series through degree m. Give the upper and lower parameters as vectors p and q |
| `HURWITZ_ZETA(s, a, m)` | approximation to `ZETA(s, a)` using terms 0 through m and an integral estimate of the tail |
| `LERCH_PHI(z, s, a, m)` | partial sum of the Lerch transcendent, summing `z^k/(a + k)^s` from k = 0 to m |

| Orthogonal polynomials | |
|---|---|
| `CHEBYCHEV_T(n, x)`, `CHEBYCHEV_U(n, x)` | Chebyshev polynomials of degree n of the first and second kinds |
| `LEGENDRE_P(n, x)` | Legendre polynomial of degree n, normalized to 1 at x = 1 |
| `ASSOCIATED_LEGENDRE_P(n, m, x)` | associated Legendre function of degree n and order m, including the phase (−1)^m |
| `HERMITE_H(n, x)`, `HERMITE_HE(n, x)` | physicists' and probabilists' Hermite polynomials |
| `WEBER_D(n, x)` | parabolic cylinder function `EXP(-x^2/4) HERMITE_HE(n, x)` |
| `LAGUERRE_L(n, x)`, `GENERALIZED_LAGUERRE(n, a, x)` | ordinary and generalized Laguerre polynomials. Setting a = 0 gives the ordinary polynomial |
| `JACOBI_P(n, a, b, x)` | Jacobi polynomial of degree n with parameters a and b |
| `GEGENBAUER_C(n, a, x)` | Gegenbauer polynomial of degree n with parameter a. For a = 0 and positive n uses 2 times the first-kind Chebyshev polynomial divided by n |

For n at least 2, the list functions give the first n polynomials,
from degree 0 through n − 1.

| Polynomial lists | |
|---|---|
| `CHEBYCHEV_T_LIST(n, x)`, `CHEBYSHEV_T_LIST(n, x)` | first-kind Chebyshev polynomials |
| `CHEBYCHEV_U_LIST(n, x)` | second-kind Chebyshev polynomials |
| `LEGENDRE_P_LIST(n, x)` | Legendre polynomials |
| `HERMITE_H_LIST(n, x)`, `HERMITE_HE_LIST(n, x)` | physicists' and probabilists' Hermite polynomials |
| `LAGUERRE_L_LIST(n, x)`, `GENERALIZED_LAGUERRE_LIST(n, a, x)` | ordinary and generalized Laguerre polynomials |
| `JACOBI_P_LIST(n, a, b, x)` | Jacobi polynomials for fixed a and b |
| `GEGENBAUER_C_LIST(n, a, x)` | Gegenbauer polynomials by recurrence. At a = 0 all entries after the first vanish |

A squared norm is the integral of the polynomial squared times its
weight. The interval is [−1, 1] for Chebyshev, Legendre, Jacobi and
Gegenbauer, the whole real line for Hermite and [0, ∞) for Laguerre.

| Weights and squared norms | |
|---|---|
| `CHEBYCHEV_T_WEIGHT(x)` | first-kind Chebyshev weight `1/SQRT(1-x^2)` |
| `CHEBYCHEV_T_SQUARED_NORM(n)` | squared norm π for n = 0, π/2 otherwise |
| `CHEBYCHEV_U_WEIGHT(x)` | second-kind Chebyshev weight `SQRT(1-x^2)` |
| `CHEBYCHEV_U_SQUARED_NORM(n)` | squared norm π/2 for all degrees |
| `LEGENDRE_P_WEIGHT(x)` | constant Legendre weight 1 |
| `LEGENDRE_P_SQUARED_NORM(n)` | squared norm `2/(2n + 1)` |
| `HERMITE_H_WEIGHT(x)` | physicists' Hermite weight `EXP(-x^2)` |
| `HERMITE_H_SQUARED_NORM(n)` | squared norm `2^n n! SQRT(pi)` |
| `HERMITE_HE_WEIGHT(x)` | probabilists' Hermite weight `EXP(-x^2/2)` |
| `HERMITE_HE_SQUARED_NORM(n)` | squared norm `n! SQRT(2 pi)` |
| `LAGUERRE_L_WEIGHT(x)` | Laguerre weight `EXP(-x)` |
| `LAGUERRE_L_SQUARED_NORM(n)` | squared norm 1 for all degrees |
| `GENERALIZED_LAGUERRE_WEIGHT(a, x)` | generalized Laguerre weight `x^a EXP(-x)` |
| `GENERALIZED_LAGUERRE_SQUARED_NORM(a, n)` | squared norm `(n + a)!/n!` |
| `JACOBI_P_WEIGHT(a, b, x)` | Jacobi weight `(1-x)^a (1+x)^b` |
| `JACOBI_P_SQUARED_NORM(a, b, n)` | squared norm of the degree n Jacobi polynomial |
| `GEGENBAUER_C_WEIGHT(a, x)` | Gegenbauer weight `(1-x^2)^(a-1/2)` |
| `GEGENBAUER_C_SQUARED_NORM(a, n)` | squared norm of the degree n Gegenbauer polynomial |

| Helpers for Bessel, Airy and Fresnel functions | |
|---|---|
| `BESSEL_J1(n, z)`, `SPHERICAL_BESSEL_J1(n, z)` | unnormalized sequences for ordinary and spherical J by backward recurrence from [1, 0] |
| `BESSEL_J2(v)`, `SPHERICAL_BESSEL_J2(v)` | normalize those sequences by a sum of even orders or a weighted sum of squares respectively |
| `AI_AUX(z, m)` | Airy series in `z^(3k)` for k = 0 to m |
| `BI_AUX(z, m)` | Airy series in `z^(3k+1)` for k = 0 to m |
| `FRESNEL_AUX_F(z)` | two-term Fresnel factor starting at order 1/z |
| `FRESNEL_AUX_G(z)` | two-term Fresnel factor starting at order 1/z³ |
| `FRESNEL_SIN_J_AUX(v, m)` | sum of the first m+1 even-indexed entries of v |
| `FRESNEL_COS_J_AUX(v, m)` | sum of the first m+1 odd-indexed entries of v |

| Helpers for elliptic integrals | |
|---|---|
| `JACOBI_AUX(u, A, n)` | works back through the mean table A to obtain the amplitude and final index |
| `EIF_AUX1(v, λ)` | one duplication step, adding λ to each entry of v and dividing by 4 |
| `EIF_AUX2(v)` | sum of the square roots of the three pairwise products in v |
| `EIF_AUX3(x, y, z, n)` | Carlson RF arguments after n duplications |
| `EIF_AUX4(a, v)` | relative deviations `[1, 1, 1] - v/a` |
| `EIF_AUX5(v)` | quadratic and cubic correction terms from the three deviations |
| `EIF_AUX6(v, a)` | applies the two correction terms in v to the reciprocal square root of the mean a |
| `EIF_AUX7(v, a)` | Carlson RF estimate from triple v and mean a |
| `EIF_AUX8(v)` | Carlson RF estimate using the mean of triple v |
| `EIF_AUX9(x, y, z, n)` | estimates Carlson's symmetric integral RF by n duplications followed by the correction |

### Probability and statistics

| Discrete distributions | |
|---|---|
| `BINOMIAL_DENSITY(k, n, p)` | probability of exactly k successes in n independent trials with success probability p |
| `BINOMIAL_DISTRIBUTION(k, n, p)` | probability of at most k successes in those n trials |
| `POISSON_DENSITY(k, t)` | probability of exactly k events for a Poisson count with mean t |
| `POISSON_DISTRIBUTION(k, t)` | probability of at most k events for the same count |
| `HYPERGEOMETRIC_DENSITY(k, n, m, j)` | probability of exactly k marked items in n draws without replacement from j items of which m are marked |
| `HYPERGEOMETRIC_DISTRIBUTION(k, n, m, j)` | probability of at most k marked items in those draws |

| Continuous distributions | |
|---|---|
| `STUDENT(t, v)` | probability at or below t for Student's t distribution with v degrees of freedom |
| `CHI_SQUARE(x, v)` | probability at or below x for a chi-square distribution with v degrees of freedom |
| `F_DISTRIBUTION(f, v1, v2)` | **upper** tail probability above f for the F distribution with numerator and denominator degrees of freedom v1 and v2 |

```examples
BINOMIAL_DENSITY(2, 3, 1/2)    3/8
BINOMIAL_DISTRIBUTION(2, 3, 1/2)    7/8
F_DISTRIBUTION(0, 3, 4)    1
```

| Beta and gamma functions | |
|---|---|
| `EULER_BETA(z, w)` | beta function, `GAMMA(z) GAMMA(w)/GAMMA(z + w)` |
| `INCOMPLETE_BETA(x, z, w)` | regularized incomplete beta function, the beta integral up to x divided by the complete beta function |
| `INCOMPLETE_GAMMA(z, w)` | regularized lower incomplete gamma function, the gamma integral up to w divided by `GAMMA(z)` |
| `INCOMPLETE_GAMMA_SERIES(z, w, m)` | regularized lower gamma series, terms 0 to m |
| `DIGAMMA_PSI(z)` | integral representation of the logarithmic derivative of gamma for positive real part of z |
| `POCHHAMMER(a, n)` | rising factorial, the product of n consecutive factors starting with a |

| Fitting data | |
|---|---|
| `GOODNESS_OF_FIT(u, x, A)` | root mean square error of u at the [x, y] rows of A |
| `LINEAR_CORRELATION_COEFFICIENT(A)` | Pearson correlation coefficient of the first two columns of A |

The random vector, matrix and polynomial functions use `RANDOM(s)`
with a random sign. The default s = 1 gives fractional values. An
integer s above 1 gives integers of magnitude less than s.

| Random values | |
|---|---|
| `RANDOM_VECTOR(n, s)` | vector of n random entries |
| `RANDOM_MATRIX(m, n, s)` | random matrix with m rows and n columns |
| `RANDOM_POLY(x, d, s)` | polynomial of degree d in x with leading coefficient 1 and random lower coefficients |
| `RANDOM_NORMAL(s, m)` | normally distributed random number with standard deviation s and mean m |
| `random_sign` | randomly chooses −1 or 1 on each evaluation |

| Helpers | |
|---|---|
| `LCC_AUX(x, y, n)` | correlation coefficient from two vectors x and y of length n |
