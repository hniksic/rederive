"""Rederive - a remake of the DOS-era Derive computer algebra system."""

import sys

__version__ = "2.4.15"

# CPython refuses int <-> decimal conversions beyond 4300 digits, as a defense against
# untrusted input. A CAS has no untrusted input, and `5000!` alone has 16326 digits.
# Without lifting the limit, the parser couldn't read back large numbers the printer
# writes, so e.g. Factor would fail on an integer Simplify just produced. Runaway
# computations are still bounded by the worker's memory cap and by Esc.
sys.set_int_max_str_digits(0)

# Expressions are trees, and nearly all that reads, writes, draws and computes them
# recurses once or more per level: the parser takes some thirty calls for each, so
# Python's default limit of a thousand ends at thirty-odd levels. Calls between Python
# functions take no C stack, and the interpreter watches the C stack by itself, so a
# runaway recursion still ends in a `RecursionError`. The parser limits the depth of what
# it reads itself (see `rederive.syntax.parser.MAX_DEPTH`).
sys.setrecursionlimit(max(sys.getrecursionlimit(), 100_000))
