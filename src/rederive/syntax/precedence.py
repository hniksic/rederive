"""Binding strengths in author notation, loosest first.

The parser and writer share these levels. The typesetter has its own,
which describe how the displayed expression reads.
"""

from rederive.model.expr import Kind

# `NOT` is a prefix operator: `NOT x = y` negates a relation, so it binds looser than
# relations and tighter than the logical operators.
(
    ASSIGN,
    IFF,
    IMP,
    XOR,
    OR,
    AND,
    NOT,
    RELATION,
    UNION,
    INTERSECTION,
    DIFFERENCE,
    SUM,
    DOT,
    CROSS,
    NEG,
    PRODUCT,
    POW,
    POSTFIX,
    SUB,
    ATOM,
) = range(20)

LOGICAL = {
    Kind.IFF: IFF,
    Kind.IMP: IMP,
    Kind.XOR: XOR,
    Kind.OR: OR,
    Kind.AND: AND,
}
SET = {"UNION": UNION, "INTERSECTION": INTERSECTION, "\\": DIFFERENCE}
INFIX = {"SUBSET": RELATION, "DOTPRODUCT": DOT, "CROSSPRODUCT": CROSS}
BINARY = {"/": PRODUCT, ".": PRODUCT, "^": POW}
