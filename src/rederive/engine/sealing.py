"""Sealing: a finished part of an expression, seen from outside as one opaque thing.

When a step seals a finished subexpression, it can work on what stands around
it without rewriting inside it. The steps
hand their operands to sympy routines that go into the arguments of every function they
meet (`expand` multiplies out the argument of a sine, `factor_terms` takes a content out
of it), so a flag would not do. Each kernel is replaced by a placeholder for the step,
and put back afterwards. `a + SIN((a^2 + 1)*(t^2 - 4))` is then a sum of two terms to
the normal form, and the sine keeps the argument it has alone.

A kernel here is a function call, a root of a sum or a held answer (see `kind`).
A step can name the kinds of kernel it reads, leaving the others sealed. The
caller says how to finish arguments before sealing them.

Inside such a step, polynomial operations have a narrower view (see
`generators`). Even a call the step reads can be a single indeterminate for
an expansion or a gcd. Its value need only be put back after the operation.

A placeholder knows what is known of its kernel alone: asked whether it is positive or
real, it answers as the kernel does. `SQRT(q^2 + 1)` is positive, and so is its
placeholder. What needs the kernel beside something else, as that `SQRT(q^2 + 1) - q`
is positive, it cannot answer: a step that asks it reads roots.

Putting the kernels back rebuilds the expression, and sympy's constructors, knowing
more, may then evaluate what they could not while it was sealed. In a session the
rebuilt expression stands, with the same value. Under the test suite (see `CHECKED`) the
seal also checks that sealing the result again gives what the step returned, and records
in `BROKEN` each step and kind of kernel for which it does not. A step may
need to read the kernel, or use an equation it satisfies during the calculation.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Collection

import sympy as sp
from sympy.core.assumptions import StdFactKB
from sympy.core.function import Application
from sympy.core.mul import _keep_coeff
from sympy.core.relational import Relational
from sympy.functions.elementary.hyperbolic import (
    HyperbolicFunction,
    InverseHyperbolicFunction,
)
from sympy.functions.elementary.piecewise import ExprCondPair
from sympy.functions.elementary.trigonometric import (
    InverseTrigonometricFunction,
    TrigonometricFunction,
)
from sympy.logic.boolalg import Boolean, BooleanFunction

from rederive.engine import budget
from rederive.engine.branches import RealPower
from rederive.engine.evaluate import Commanded
from rederive.engine.expanding import _BOUND
from rederive.engine.reach import expands_within_reach
from rederive.engine.to_sympy import Antidifference, MovingLimit, is_conditional
from rederive.engine.vectors import Vector

__all__ = [
    "ANSWER",
    "ARC",
    "BROKEN",
    "CALCULUS",
    "CALL",
    "CHECKED",
    "EXPONENTIAL",
    "HYPERBOLIC",
    "KINDS",
    "LOGARITHM",
    "REACH",
    "ROOT",
    "SIGN",
    "TRIGONOMETRIC",
    "Seal",
    "Sealed",
    "finished_operand",
    "kernel_of",
    "sealed",
    "variables",
]

#: The kinds of kernel. A function call is one of a family, or `CALL`; `ROOT` is a power
#: to a fraction of a base holding a sum; `ANSWER` is the answer of `FACTOR`, `EXPAND` or
#: `SOLVE`, in the command's form; `CALCULUS` an integral, sum, product, limit or
#: derivative that stands, which binds its own variable. A call or a root is a kernel
#: only where it holds a variable: a number is arithmetic to every step.
LOGARITHM = "logarithm"
EXPONENTIAL = "exponential"
TRIGONOMETRIC = "trigonometric"
ARC = "arc"
HYPERBOLIC = "hyperbolic"
SIGN = "sign"
CALL = "call"
ROOT = "root"
ANSWER = "answer"
CALCULUS = "calculus"

#: Every kind of kernel.
KINDS = frozenset(
    {
        LOGARITHM,
        EXPONENTIAL,
        TRIGONOMETRIC,
        ARC,
        HYPERBOLIC,
        SIGN,
        CALL,
        ROOT,
        ANSWER,
        CALCULUS,
    }
)

#: An integer power whose expansion is past reach (see `reach`), though its base's is
#: not. No kernel, but sealed the same way where a step would multiply it out: in its
#: place a placeholder takes part in every identity that holds for any value the power
#: may take, so `SIN((x + 1)^(10^400))^2 + COS((x + 1)^(10^400))^2` is 1.
REACH = "reach"

#: The heads that bind a variable of their own.
_CALCULUS = (*_BOUND, MovingLimit, Antidifference)

#: Whether each seal checks that its kernels go back as they were (see the module's
#: docstring). The test suite sets the variable for the processes it runs.
CHECKED = os.environ.get("REDERIVE_CHECK_SEALS") == "1"

#: The steps, with the kinds of kernel, whose result changed as its kernels were put
#: back, while `CHECKED`.
BROKEN: list[str] = []


class Sealed(sp.Dummy):
    """A placeholder for a sealed kernel, which answers what is asked of its value as
    the kernel does."""

    __slots__ = ("kernel", "kernel_variables")

    kernel: sp.Basic
    #: The variables of the kernel, once asked (see `variables`).
    kernel_variables: frozenset[sp.Basic] | None

    def __new__(cls, kernel: sp.Basic) -> Sealed:
        placeholder = super().__new__(cls, "sealed")
        placeholder.kernel = kernel
        placeholder.kernel_variables = None
        # Sympy shares one table of facts among symbols made with the same assumptions,
        # where asking a plain symbol records each fact it doesn't know as unknown;
        # this one starts afresh, to learn the facts of its own kernel.
        placeholder._assumptions = StdFactKB({"commutative": True})
        return placeholder

    def __getnewargs_ex__(self) -> tuple[tuple, dict]:
        return (self.kernel,), {}

    def _eval_is_integer(self) -> bool | None:
        return self.kernel.is_integer

    def _eval_is_rational(self) -> bool | None:
        return self.kernel.is_rational

    def _eval_is_extended_real(self) -> bool | None:
        return self.kernel.is_extended_real

    def _eval_is_imaginary(self) -> bool | None:
        return self.kernel.is_imaginary

    def _eval_is_finite(self) -> bool | None:
        return self.kernel.is_finite

    def _eval_is_zero(self) -> bool | None:
        return self.kernel.is_zero

    def _eval_is_extended_positive(self) -> bool | None:
        return self.kernel.is_extended_positive

    def _eval_is_extended_negative(self) -> bool | None:
        return self.kernel.is_extended_negative

    def _eval_is_extended_nonnegative(self) -> bool | None:
        return self.kernel.is_extended_nonnegative

    def _eval_is_extended_nonpositive(self) -> bool | None:
        return self.kernel.is_extended_nonpositive


def kernel_of(expression: sp.Basic) -> sp.Basic:
    """The kernel a placeholder stands for, or `expression` itself."""
    return expression.kernel if isinstance(expression, Sealed) else expression


def variables(expression: sp.Basic) -> set[sp.Basic]:
    """The free symbols of `expression`, each placeholder for those of its kernel."""
    found = set()
    for symbol in expression.free_symbols:
        if not isinstance(symbol, Sealed):
            found.add(symbol)
            continue
        if symbol.kernel_variables is None:
            symbol.kernel_variables = frozenset(variables(symbol.kernel))
        found |= symbol.kernel_variables
    return found


def kind(node: sp.Basic) -> str | None:
    """The kind of kernel `node` is, or None if it is none."""
    if isinstance(node, Commanded):
        return ANSWER
    if isinstance(node, _CALCULUS):
        return CALCULUS
    if isinstance(node, RealPower) and node.exp.is_Rational:
        return ROOT
    if isinstance(node, sp.Pow):
        if _is_root(node) and node.free_symbols:
            return ROOT
        return None
    if not isinstance(node, Application) or isinstance(node, Boolean):
        return None
    if not node.free_symbols:
        return None
    if isinstance(node, sp.log):
        return LOGARITHM
    if isinstance(node, sp.exp):
        return EXPONENTIAL
    if isinstance(node, TrigonometricFunction):
        return TRIGONOMETRIC
    if isinstance(node, InverseTrigonometricFunction):
        return ARC
    if isinstance(node, (HyperbolicFunction, InverseHyperbolicFunction)):
        return HYPERBOLIC
    if isinstance(node, (sp.Abs, sp.sign)):
        return SIGN
    return CALL


def _is_root(power: sp.Pow) -> bool:
    """Whether `power` is a power to a fraction of a base holding a sum."""
    exponent = power.exp
    return (
        bool(exponent.is_Rational) and not exponent.is_Integer and _holds_sum(power.base)
    )


def _holds_sum(base: sp.Basic) -> bool:
    if base.is_Add:
        return True
    if base.is_Mul or base.is_Pow:
        return any(_holds_sum(part) for part in base.args)
    return False


def _past_reach(node: sp.Basic) -> bool:
    return (
        isinstance(node, sp.Pow)
        and node.exp.is_Integer
        and expands_within_reach(node.base)
        and not expands_within_reach(node)
    )


#: The heads besides sympy's functions a seal looks into: arithmetic, relations, logic
#: and vectors, whose value is a function of their operands' values. A function declared
#: in the session, a suspended conditional among them, is a kernel and never looked
#: into, nor is a head that binds a variable.
_POINTWISE = (sp.Add, sp.Mul, sp.Pow, Relational, BooleanFunction, Vector)


def _looked_into(node: sp.Basic) -> bool:
    if isinstance(node, _POINTWISE):
        return True
    if isinstance(node, _CALCULUS):
        return False
    # A function declared in the session is a class with no module.
    module = type(node).__module__ or ""
    return module.startswith("sympy.functions.")


class Seal:
    """The kernels one seal replaced, each by its placeholder, and the way back.

    `kinds` are the kinds of kernel sealed, `REACH` among them where powers past reach
    are. `finish` finishes each argument of a kernel before the kernel is sealed; without
    it the kernel is sealed as it stands.
    """

    def __init__(
        self,
        kinds: Collection[str],
        finish: Callable[[sp.Basic], sp.Basic] | None = None,
    ) -> None:
        self.kinds = frozenset(kinds)
        self.finish = finish
        self.placeholders: dict[sp.Basic, Sealed] = {}
        self.kernels: dict[Sealed, sp.Basic] = {}
        self._walked: dict[sp.Basic, sp.Basic] = {}
        #: The kernels of an earlier seal, put back into a kernel before it is looked
        #: up, while checking that seal (see `_check`).
        self._earlier: dict[Sealed, sp.Basic] = {}

    def placeholder(self, kernel: sp.Basic) -> Sealed:
        """The placeholder for `kernel`, one for each distinct kernel."""
        if self._earlier:
            kernel = _put_back(kernel, self._earlier, {})
        found = self.placeholders.get(kernel)
        if found is None:
            found = self.placeholders[kernel] = Sealed(kernel)
            self.kernels[found] = kernel
        return found

    def sealed(self, expression: sp.Basic) -> sp.Basic:
        """`expression` with each of its kernels of the kinds sealed replaced by its
        placeholder."""
        if not self.kinds or not isinstance(expression, sp.Basic):
            return expression
        return self._walk(expression, self.finish)

    def _walk(
        self, node: sp.Basic, finish: Callable[[sp.Basic], sp.Basic] | None
    ) -> sp.Basic:
        if node.is_Atom:
            return node
        found = self._walked.get(node)
        if found is not None:
            return found
        if self._sealing(node):
            answer = self._kernel(node, finish)
        elif _looked_into(node):
            arguments = [self._walk(argument, finish) for argument in node.args]
            if all(new is old for new, old in zip(arguments, node.args)):
                answer = node
            else:
                answer = _rebuilt(node, arguments)
        else:
            answer = node
        self._walked[node] = answer
        return answer

    def _sealing(self, node: sp.Basic) -> bool:
        found = kind(node)
        if found is not None:
            return found in self.kinds
        return REACH in self.kinds and _past_reach(node)

    def _kernel(
        self, node: sp.Basic, finish: Callable[[sp.Basic], sp.Basic] | None
    ) -> sp.Basic:
        """The placeholder for the kernel `node`, its arguments finished first. An
        answer is in the command's form, a calculus head binds its own variable, and a
        power past reach is no call: their arguments are left as they are."""
        if finish is None or kind(node) in (ANSWER, CALCULUS, None):
            return self.placeholder(node)
        arguments = [finished_operand(argument, finish) for argument in node.args]
        if all(new is old for new, old in zip(arguments, node.args)):
            return self.placeholder(node)
        rebuilt = node.func(*arguments)
        if rebuilt == node:
            return self.placeholder(node)
        # Built of finished arguments, the call may have evaluated to something else,
        # whose kernels are all finished.
        return self._walk(rebuilt, None)

    def restored(self, expression: sp.Basic, step: str) -> sp.Basic:
        """`expression`, which the step `step` made of a sealed one, with the kernels
        put back."""
        if not self.kernels or not isinstance(expression, sp.Basic):
            return expression
        if not (expression.free_symbols & self.kernels.keys()):
            return expression
        back = _put_back(expression, self.kernels, {})
        if CHECKED:
            # Not counted, so that a budget cuts off the same steps as in a session.
            budget.uncounted(lambda: self._check(expression, back, step))
        return back

    def _check(self, expression: sp.Basic, back: sp.Basic, step: str) -> None:
        """Record in `BROKEN` where sealing `back` again doesn't give `expression`, the
        kernels the step built sealed too, with the kernels it was given put back into
        them."""
        again = Seal(self.kinds)
        again.placeholders = dict(self.placeholders)
        again.kernels = dict(self.kernels)
        resealed = again.sealed(back)
        again._earlier = self.kernels
        again._walked = {}
        returned = again.sealed(expression)
        if resealed == returned:
            return
        counts = [Counter(sp.preorder_traversal(side)) for side in (resealed, returned)]
        changed = {
            kind(kernel) or REACH
            for placeholder, kernel in again.kernels.items()
            if counts[0][placeholder] != counts[1][placeholder]
        }
        BROKEN.append(f"{step}: {', '.join(sorted(changed)) or 'a kernel'}: {back}")


def _put_back(
    node: sp.Basic, kernels: dict[Sealed, sp.Basic], done: dict[sp.Basic, sp.Basic]
) -> sp.Basic:
    """`node` with each placeholder of `kernels` replaced by its kernel."""
    if node.is_Atom:
        return kernels.get(node, node) if isinstance(node, Sealed) else node
    found = done.get(node)
    if found is not None:
        return found
    arguments = [_put_back(argument, kernels, done) for argument in node.args]
    if all(new is old for new, old in zip(arguments, node.args)):
        answer = node
    else:
        answer = _rebuilt(node, arguments)
    done[node] = answer
    return answer


def _rebuilt(node: sp.Basic, arguments: list[sp.Basic]) -> sp.Basic:
    """`node` with new `arguments`, rebuilt as sympy builds it, except for what a step
    builds unevaluated on purpose: a relation or a conditional, which would be decided
    where it stands, and a number times a sum, which sympy would multiply out."""
    if isinstance(node, (Relational, sp.Piecewise, ExprCondPair)) or is_conditional(node):
        with sp.evaluate(False):
            return node.func(*arguments)
    if node.is_Mul and len(node.args) == 2 and node.args[0].is_Rational:
        if node.args[1].is_Add:
            return _keep_coeff(arguments[0], arguments[1])
    return node.func(*arguments)


def finished_operand(argument: sp.Basic, finish: Callable[[sp.Basic], sp.Basic]) -> sp.Basic:
    """A kernel's argument finished by `finish`. The cases of a conditional, and its
    tests, are finished part by part, each side of a relation, and the test is not
    decided: it stands as the conditional has it."""
    if isinstance(argument, (Relational, BooleanFunction, ExprCondPair)):
        parts = [finished_operand(part, finish) for part in argument.args]
        if all(new is old for new, old in zip(parts, argument.args)):
            return argument
        with sp.evaluate(False):
            return argument.func(*parts)
    if not isinstance(argument, sp.Expr) or argument.is_Atom:
        return argument
    try:
        return finish(argument)
    except Exception:
        return argument


def sealed(
    expression: sp.Basic,
    kinds: Collection[str],
    finish: Callable[[sp.Basic], sp.Basic] | None = None,
) -> tuple[sp.Basic, Seal]:
    """`expression` with its kernels of `kinds` sealed, and the seal to restore them
    with: each argument of a kernel finished by `finish` first, where it is given."""
    seal = Seal(kinds, finish)
    return seal.sealed(expression), seal
