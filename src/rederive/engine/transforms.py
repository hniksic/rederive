"""The calls `LAPLACE(y, t, s)` and `INVERSE_LAPLACE(y, s, t)`, unevaluated. `laplace`
evaluates them."""

from __future__ import annotations

import sympy as sp

__all__ = ["InverseLaplace", "Laplace", "Transform"]


class Transform(sp.Function):
    """A transform `F(y, u, v)`, unevaluated: of `y`, a function of the variable `u`, at
    the point `v`. `u` is bound in `y`."""

    nargs = 3

    @property
    def bound_symbols(self) -> list[sp.Basic]:
        return [self.args[1]]

    @property
    def free_symbols(self) -> set[sp.Basic]:
        function, variable, point = self.args
        return (function.free_symbols - {variable}) | point.free_symbols

    def _eval_subs(self, old: sp.Basic, new: sp.Basic) -> sp.Basic:
        """A substitution, which leaves the bound variable alone and renames it where the
        new expression mentions one of the same name."""
        function, variable, point = self.args
        replaced = point._subs(old, new)
        if old == variable or not function.has(old):
            return self.func(function, variable, replaced)
        if variable in new.free_symbols:
            taken = {s.name for s in function.free_symbols | new.free_symbols}
            name = variable.name + "_"
            while name in taken:
                name += "_"
            renamed = sp.Symbol(name, **variable.assumptions0)
            function, variable = function.xreplace({variable: renamed}), renamed
        return self.func(function._subs(old, new), variable, replaced)

    def _eval_derivative(self, symbol: sp.Basic) -> sp.Basic:
        """The derivative, which is taken inside the transform but for the point."""
        function, variable, point = self.args
        result = sp.S.Zero
        slope = sp.diff(point, symbol)
        if slope != 0:
            result = slope * self._by_the_point()
        if symbol != variable and symbol in function.free_symbols:
            result += self.func(sp.diff(function, symbol), variable, point)
        return result

    def _by_the_point(self) -> sp.Basic:
        return self.fdiff(3)


class Laplace(Transform):
    """`LAPLACE(y, t, s)`, the integral of `#e^(-s*t)*y` over `t` from 0 to `inf`."""

    def _by_the_point(self) -> sp.Basic:
        function, variable, point = self.args
        return -self.func(variable * function, variable, point)

    def integral(self) -> sp.Basic:
        function, variable, point = self.args
        inner = sp.Dummy(variable.name, real=True)
        function = function.xreplace({variable: inner})
        return sp.Integral(sp.exp(-point * inner) * function, (inner, 0, sp.oo))


class InverseLaplace(Transform):
    """`INVERSE_LAPLACE(y, s, t)`, the function of `t >= 0` whose Laplace transform at `s`
    is `y`."""
