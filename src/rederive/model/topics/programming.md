# Programming

A program can assign values to variables, test conditions, repeat statements
and return a result. You can enter it directly on the worksheet or use it
as the body of a function.

This program finds the first power of two greater than 1000.

```program
PROG(
  n := 1,
  LOOP(
    n := 2n,
    IF(n > 1000, RETURN n)))
```

Press Ctrl-Enter to run it. The result is `1024`.

`PROG` executes statements in order. `LOOP` repeats them until `exit` or
`RETURN`. Variables assigned on the worksheet retain their values.

## Defining functions and variables

Press **A**, type `F(x) := x^2 + 1` and press Enter. The definition takes
effect immediately. Now press **A**, type `F(3)` and press Ctrl-Enter.
The answer is `10`. You can also use a symbolic argument or take a derivative.

```
F(t + 1)     t^2 + 2t + 2
F'(x)        2x
F'(3)        6
```

Assign a value with `a := 3` and clear it with `a :=`. Deleting the
assignment from the worksheet leaves the value in effect.

To supply a default argument, write `G(x, y := 1) := x + y`.
Then `G(5)` gives 6. To collect any number of arguments in a vector,
omit the parentheses in the definition. For example, after
`CNT v := DIM(v)`, the call `CNT(a, b, c)` gives 3.

Parameters are local to the function. Other variables are global. To
use a temporary variable, add it as a parameter and omit it in the call.
Without a default, an omitted parameter starts out as a symbol.

Inside a program, `k :+ 1` adds 1 to k and `v SUB 2 := 7` sets the second
element of v to 7. If you enter either update on the worksheet, use
Simplify to carry it out.

## Conditions and loops

[IF](name:IF) chooses between two expressions. This function computes a
Fibonacci number by calling itself for the two preceding numbers.

```program
FIB(n) :=
  IF(n < 2,
    n,
    FIB(n - 1) + FIB(n - 2))
```

```
FIB(10)               55
```

Use comparisons such as `n < 2` or [tests](help:functions/logic-and-tests)
such as `EVEN?(n)`. Combine conditions with AND, OR and NOT.

PROG runs statements in order. Here d holds the discriminant of a
quadratic equation. The last expression gives the two roots.

```program
ROOTS(a, b, c, d) :=
  PROG(
    d := b^2 - 4 a c,
    [(-b + SQRT(d))/(2 a), (-b - SQRT(d))/(2 a)])
```

```
ROOTS(1, -3, 2)       [2, 1]
```

LOOP repeats a sequence of statements. This function counts how many
steps it takes to reach 1.

```program
COLLATZ(n, k := 0) :=
  LOOP(
    IF(n = 1,
      RETURN k),
    n := IF(EVEN?(n), n/2, 3n + 1),
    k :+ 1)
```

```
COLLATZ(27)           111
```

`RETURN k` ends the function and returns the count. Use `exit` to leave
just the innermost LOOP or PROG. For example, if a LOOP runs inside
a PROG, `exit` resumes execution at the next statement after the loop.

| Statement | Meaning |
|---|---|
| `PROG(s, t, ...)` | run the statements in order and return the last result |
| `LOOP(s, t, ...)` | repeat the statements until exit or RETURN |
| `MAP(u, k, ...)` | run u for each k and return true |
| `RETURN u` | return u from the current function or, at the top level, end the computation with result u |
| `exit` | leave the innermost LOOP or PROG |
| `ASSIGN(v, u)` | assign u to the variable that v holds: after `v := z`, `ASSIGN(v, 7)` sets z |
| `DISPLAY(u)` | add u to the worksheet as a line of text |
| `WRITE(u)` | show u on the message line while the program runs |
| `LOAD("file")` | read a file of definitions, as Transfer Load Utility does; false if there is no such file |

## Repeating over values

```examples
SQUARES(n) := VECTOR(k^2, k, 1, n)
    SQUARES(5) gives
    [1, 4, 9, 16, 25]
PRIMES(n) := SELECT(PRIME?(k),k,n)
    PRIMES(12) gives
    [2, 3, 5, 7, 11]
SUM(k^2, k, 1, 4)         30
ITERATES(x/2, x, 16, 4)
    [16, 8, 4, 2, 1]
EVERY(PRIME?(k), k, [2, 3, 5])
    true
```

Use the same ranges as for [VECTOR](name:VECTOR). To run a statement
for each value, use [MAP](name:MAP).

## Examples

Reduce a polynomial by applying a relation until the result stops changing.

```program
RED(u, v) := ITERATE(RHS(v) QUOTIENT(p, LHS(v)) + REMAINDER(p, LHS(v)), p, u)
```

```
RED(x^10, x^2 = x + 1)      55x + 34
```

By Johann Wiesenbauer, Derive Newsletter 20.

To differentiate f with respect to a subexpression a, replace a with a
temporary variable s, differentiate, then put a back.

```program
NEWDER(f, a, s) := SUBST(DIF(SUBST(f, a, s), s), s, a)
```

```
NEWDER(SIN(x)^3+2 SIN(x), SIN(x), s)
    3 SIN(x)^2 + 2
```

By Francisco Marcelo Fernández, Derive Newsletter 113.

Compute the Wronskian by forming a matrix of successive derivatives
and taking its determinant.

```program
WRONSKIAN(v, x) := DET(VECTOR(DIF(v, x, k), k, 0, DIM(v) - 1))
```

```
WRONSKIAN([SIN(x), COS(x)], x)   -1
```

Build each row of Pascal's triangle by adding two copies of the previous
row, one shifted by a place.

```program
PASCAL_ROW(n) := ITERATE(ADJOIN(0, v) + APPEND(v, [0]), v, [1], n)
```

```
PASCAL_ROW(6)
    [1, 6, 15, 20, 15, 6, 1]
```

Adapted from Johann Wiesenbauer, Derive Newsletter 47.

Show each step of Euclid's algorithm as an equation. The quote keeps
the right side from simplifying.

```program
EUCLID_STEPS(a, b, q, r, s:=[]) :=
  LOOP(
    IF(b = 0,
      RETURN s),
    q := FLOOR(a, b),
    r := a - q b,
    s := APPEND(s, ['(a = q b + r)]),
    [a := b, b := r])
```

```
EUCLID_STEPS(1071, 462)
    [1071 = 2*462 + 147,
     462 = 3*147 + 21,
     147 = 7*21 + 0]
```

Adapted from Johann Wiesenbauer, Derive Newsletter 37.
