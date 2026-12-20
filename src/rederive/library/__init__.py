"""The pre-defined utility library: Derive's utility functions, in force in every session.

Derive 6 loaded a utility file by itself the first time one of its functions was used.
Rederive has no files to load; instead every session starts with those functions in
force. Where SymPy has the same function, Rederive computes it (`COMPUTED`, by a
converter in `engine.to_sympy`), giving what the utility file's definition gives for the
arguments Derive documents and leaving any other call standing. The others are
definitions made in Derive's own language (`texts`). INVERSE_LAPLACE, the inverse of
LAPLACE, is the one function here that Derive's auto-loaded files don't have.

Derive 6.10's files also define names its auto-load table doesn't list, which a session
therefore doesn't know until their file is loaded: the compatibility aliases DIF_NUM,
DIF2_NUM, TAY_ODE1, TAY_ODES, ADJOIN_ELEMENT, PRIME_FACTORIZATION and CatalanConstant,
and the helpers CHEBYCHEV_T_NUMERIC, CHEBYCHEV_T_SYMBOLIC, CHEBYCHEV_U_NUMERIC,
CHEBYCHEV_U_SYMBOLIC and CHEBYSHEV_T_SERIES_AUX. With nothing loaded, Derive reads
`PRIME_FACTORIZATION(12)` as a product and `CatalanConstant` as a variable, and so does
Rederive: the library doesn't define them.

Neither kind of library function is a built-in:

- A definition of one of the names, typed, read from a file or restored from a
  worksheet's state, replaces the library's for the session, and an empty definition
  leaves an arbitrary function. Clearing the functions or variables removes the
  library's too. None of it comes back until a new session.
- The definitions call each other by name, at the time of the call, so a user's
  redefinition of one is what the others call. A computed function calls none of
  them, so redefining a name it would call changes nothing.

  Derive 6.10 gives `x^6 - 1` for `CYCLOTOMIC(6, x)` after a first call of CYCLOTOMIC
  and then `DIVISORS(n) := [1]`, and 0 for `STIRLING2(4, 2)` after `STIRLING(n, k) :=
  0`: its library functions see a user's helper only if the library file was loaded before
  the user defined it, so the same lines answer differently depending on what ran before.
  Rederive gives `x^2 - x + 1` and 7 whatever ran before. This departure is the
  maintainer's decision, made after reviewing Derive's answer; don't change it to follow
  Derive without asking.
- A library function is a function name only before `(`, directly or after spaces; in
  Character mode only when the whole run of letters is its name. So `star + 1` is
  still a product of letters and `star(3)` and `star (3)` are calls. The two
  library variables are variable names, as if declared.
- The definitions are never entries of the worksheet, so a save never writes them, and
  a load report never mentions them.

A few functions of Derive's utility files are built in here instead, such as `EI` and
`POLYGAMMA`. `BUILT_IN` holds Derive's definitions of them, which a worksheet's saved
state may repeat, only to recognize them.

This package is plain data, imported by the parse state. Each definition is parsed where
it is first called, once per process (`engine.context`), so starting a session costs
nothing and the engine worker never receives the library with a request.

`PENDING` holds the functions whose definitions need what Rederive does not compute
yet. They are not pre-defined until it does: a call of one stays a call.
"""

from __future__ import annotations

import re

from rederive.library.texts import BUILT_IN as BUILT_IN
from rederive.library.texts import TEXTS

#: The name a definition text defines, and what follows it: `(` for a function, `:=` for
#: a variable, and a parameter name for a variadic head such as `F v :=`.
_HEAD = re.compile(r"([^\s(:]+)\s*(\(|:=|\w)")

#: Library functions whose definitions need what Rederive does not compute yet, with the
#: reason. They are left out of `FUNCTIONS` until it does.
PENDING: dict[str, str] = {}

#: The library functions Rederive computes with SymPy, by the group of the utility file
#: that defined them. They have no text.
_COMPUTED: dict[str, str] = {
    "CombinatorialFunctions": """
        CATALAN BERNOULLI_POLY EULER_POLY EULER PARTS BELL STIRLING STIRLING1
        STIRLING_CYCLE STIRLING2 STIRLING_SUBSET
    """,
    "NumberTheoryFunctions": """
        NTH_PRIME DIVISORS DIVISOR_TAU EULER_PHI MOEBIUS_MU SQUAREFREE CYCLOTOMIC LUCAS
        FIBONACCI JACOBI PRIMITIVE_ROOT
    """,
    "LinearAlgebra": "MINOR COFACTOR ADJOINT NULL_SPACE",
    "VectorMatrixFunctions": "KRONECKER",
    "GraphicsFunctions": "ROTATE_X ROTATE_Y ROTATE_Z",
    "BesselFunctions": """
        BESSEL_J BESSEL_Y BESSEL_I BESSEL_K SPHERICAL_BESSEL_J SPHERICAL_BESSEL_Y
        HARMONIC_NUMBER
    """,
    "EllipticIntegrals": "ELLIPTIC_F ELLIPTIC_E",
    "ExponentialIntegrals": "EN",
    "FresnelIntegrals": "FRESNEL_SIN FRESNEL_COS",
    "HypergeometricFunctions": "KUMMER GAUSS",
    "IntegrationApplications": "LAPLACE INVERSE_LAPLACE",
    "OrthogonalPolynomials": """
        CHEBYCHEV_T CHEBYCHEV_U LEGENDRE_P ASSOCIATED_LEGENDRE_P HERMITE_H HERMITE_HE
        LAGUERRE_L GENERALIZED_LAGUERRE JACOBI_P
    """,
}


def _defined() -> tuple[dict[str, str], dict[str, str], frozenset[str]]:
    """Each definition text by the name it defines, the group of each name, computed
    ones included, and the names that are variables."""
    texts: dict[str, str] = {}
    groups: dict[str, str] = {
        name: group for group, names in _COMPUTED.items() for name in names.split()
    }
    variables: set[str] = set()
    for group, definitions in TEXTS.items():
        for text in definitions:
            found = _HEAD.match(text)
            assert found is not None, text
            name = found.group(1)
            assert name not in groups, name
            texts[name] = text
            groups[name] = group
            if found.group(2) == ":=":
                variables.add(name)
    return texts, groups, frozenset(variables)


_TEXTS, GROUPS, VARIABLES = _defined()

#: Every definition the library holds, pending or not.
DEFINED: frozenset[str] = frozenset(_TEXTS)

#: The library functions Rederive computes instead of defining them.
COMPUTED: frozenset[str] = frozenset(GROUPS) - DEFINED

#: The library functions in force when a session starts.
FUNCTIONS: frozenset[str] = (DEFINED - VARIABLES - frozenset(PENDING)) | COMPUTED

#: Every library name in force when a session starts.
NAMES: frozenset[str] = FUNCTIONS | VARIABLES


def text(name: str) -> str:
    """The definition text of the library name `name`."""
    return _TEXTS[name]
