"""Worked examples of books and teaching texts written for Derive, as the books show them.

The sources, with the Derive each was written for:

- Kutzler and Kokol-Voljc, *Introduction to Derive 6* (2003), ch. 1-2: Derive 6.
- Kutzler and Kokol-Voljc, *Introduction to Derive 5* (2000), ch. 1-2: Derive 5.
- Freese and Stegenga, *Calculus Concepts Using Derive for Windows* (R&D Publishing,
  University of Hawaii, 1994-98): Derive for Windows 4 and 5, with the course's utility
  file ADD-UTIL.MTH (TANGENT, CURVEFIT, NEWT, the numerical integration rules, DE, EULER,
  RK ...).
- Townsley Kulich and Victor, *Derive Workshop: Matrix Algebra and Linear Algebra* (ERIC
  ED355113, 1992), with the simplex utility LINPRO.MTH printed on its pp. 20-23: DOS
  Derive 2.
- Hagelgans, assignments in discrete mathematics (ERIC ED469612): DOS Derive.
- Gaulke, a table of (x^3 - 1)/(x - 1) near 1 (ERIC ED469077): DOS Derive.
- Glynn, *Exploring Math from Algebra to Calculus with Derive*, 3rd ed. (MathWare, 1992):
  DOS Derive 2.5.

A case is a short script and the answer its last line shows. A line starting with `S`,
`X`, `F` or `E` and a space applies Simplify, approXimate, Factor or Expand to the rest;
`L expression | variables` applies soLve, whose answer is the list of entries it appends;
`SET name value` changes a setting; any other line is authored, as a definition is.
Lines are separated by `; `.

The expected value is what the book prints, in author notation. Where a book shows six
digits, as the older Derives did, the case approximates at six. Where the book
shows the same answer in another spelling, or its solutions in another order, the case
asserts this program's and says so. Where the book's Derive is wrong, the case asserts
the right answer and says so.
Plots, and answers the program is known to get wrong, are left out.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rederive.model.session import Session


async def shown(session: Session, script: str) -> str | list[str] | None:
    """Run the lines of `script` in `session` and return what the last one shows."""
    result = None
    for line in script.split("; "):
        result = await _perform(session, line)
    return result


async def _perform(session: Session, line: str) -> str | list[str] | None:
    verb, _, rest = line.partition(" ")
    match verb:
        case "S":
            return (await session.simplify(rest)).text
        case "X":
            return (await session.approx(rest)).text
        case "F":
            return (await session.factor(rest)).text
        case "E":
            return (await session.expand(rest)).text
        case "L":
            expression, _, names = rest.partition(" | ")
            variables = tuple(name.strip() for name in names.split(",") if name.strip())
            return [entry.text for entry in await session.solve(expression, variables)]
        case "SET":
            name, _, value = rest.partition(" ")
            session.settings.apply({name: int(value) if value.isdigit() else value})
            return None
        case _:
            session.author(line)
            return None


def utility(path: Path, definitions: list[str]) -> Path:
    """A math file holding `definitions`, one per line, as Derive writes one."""
    path.write_text("\r\n".join(definitions) + "\r\n", encoding="utf-8")
    return path


# -- Introduction to Derive 6 ---------------------------------------------------------

DERIVE_6 = [
    ("p. 6", "S √24", "2*SQRT(6)"),
    ("p. 6", "X sqrt(24)", "4.898979485"),
    ("p. 7", "X 1234^56", "1.299119025*10^173"),
    ("p. 8", "S x/3+x/4", "7*x/12"),
    ("p. 8", "S xy+sinx", "SIN(x) + x*y"),
    ("p. 11", "S √x^2", "x"),
    ("p. 11", "S √(x^2)", "ABS(x)"),
    ("p. 12", "E (α-1)^3", "alpha^3 - 3*alpha^2 + 3*alpha - 1"),
    ("p. 13", "S sin(π/4)", "SQRT(2)/2"),
    # The book's 35 digits, its last truncated rather than rounded.
    (
        "p. 13",
        "SET PrecisionDigits 35; X sin(π/4)",
        "0.70710678118654752440084436210484903",
    ),
    ("p. 21", "S #e+#e+#e+e", "e + 3*#e"),
    # The book lists the solutions in Derive's order, `x = 1/2 - SQRT(5)/2 OR x =
    # SQRT(5)/2 + 1/2 OR x = -1/2`; this program lists them ascending.
    (
        "p. 36",
        "S SOLVE(0 = x^3 - x^2/2 - 3x/2 - 1/2, x)",
        "x = 1/2 - SQRT(5)/2 OR x = -1/2 OR x = SQRT(5)/2 + 1/2",
    ),
    # The book's Derive reorders the roots as it approximates them, `x = 1.618033988`
    # first; this keeps the exact answer's order.
    (
        "p. 37",
        "X SOLVE(0 = x^3 - x^2/2 - 3x/2 - 1/2, x)",
        "x = -0.6180339887 OR x = -0.5 OR x = 1.618033988",
    ),
]


@pytest.mark.parametrize("where, script, expected", DERIVE_6)
async def test_introduction_to_derive_6(where, script, expected):
    assert await shown(Session(), script) == expected


# -- Introduction to Derive 5 ---------------------------------------------------------

DERIVE_5 = [
    # As for Derive 6 above, the book lists the solutions in Derive's order, ending
    # with `x = -2`, and approximated, `x = 1.618033988` first.
    (
        "p. 36",
        "S SOLVE(0 = x^4/2 + 3x^3/4 - 5x^2/4 - 7x/4 - 1/2, x)",
        "x = -2 OR x = 1/2 - SQRT(5)/2 OR x = -1/2 OR x = SQRT(5)/2 + 1/2",
    ),
    (
        "p. 37",
        "X SOLVE(0 = x^4/2 + 3x^3/4 - 5x^2/4 - 7x/4 - 1/2, x)",
        "x = -2 OR x = -0.6180339887 OR x = -0.5 OR x = 1.618033988",
    ),
    (
        "p. 36",
        "L 0 = x^4/2 + 3x^3/4 - 5x^2/4 - 7x/4 - 1/2 | x",
        ["x = -2", "x = 1/2 - SQRT(5)/2", "x = -1/2", "x = SQRT(5)/2 + 1/2"],
    ),
    # The trace value of the plot.
    ("p. 29", "X SUBST(x^4/2 + 3x^3/4 - 5x^2/4 - 7x/4 - 1/2, x, 2.5)", "18.5625"),
]

#: How the book's six parenthesizations of `4x-1/x-5` read, in author notation.
PARENTHESIZED = {
    "4x-(1/x-5)": "4*x - (1/x - 5)",
    "(4x-1/x-5)": "4*x - 1/x - 5",
    "4(x-1/x-5)": "4*(x - 1/x - 5)",
    "4x-1/(x-5)": "4*x - 1/(x - 5)",
}


@pytest.mark.parametrize("typed, read", PARENTHESIZED.items())
def test_introduction_to_derive_5_parenthesizes(typed, read):
    """P. 10: the redundant parentheses are dropped, the others kept."""
    assert Session().author(typed).text == read


@pytest.mark.parametrize("where, script, expected", DERIVE_5)
async def test_introduction_to_derive_5(where, script, expected):
    assert await shown(Session(), script) == expected


# -- Calculus Concepts Using Derive for Windows ---------------------------------------

#: Definitions of the course's utility file, add-util.mth, as the course distributes
#: them; the drawing helpers no case uses are left out.
ADD_UTIL = [
    "SECANT(u,x,a,h):=y=(SUBST(u,x,a+h)-SUBST(u,x,a))/h*(x-a)+SUBST(u,x,a)",
    "TANGENT(u,x,a):=y=SUBST(u,x,a)+SUBST(DIF(u,x),x,a)*(x-a)",
    "POLY(x,a,n):=SUM(a SUB (i+1)*x^i,i,0,n)",
    "DPOLY(x,a,n):=SUM(i*a SUB (i+1)*x^(i-1),i,1,n)",
    (
        "EQNS(data,ddata,a,n):=APPEND(VECTOR(POLY(data SUB i SUB 1,a,n)=data SUB i SUB "
        "2,i,1,DIM(data),1),VECTOR(DPOLY(ddata SUB i SUB 1,a,n)=ddata SUB i SUB 2,i,1"
        ",DIM(ddata),1))"
    ),
    "UNK(n):=VECTOR((SOLUTIONS(upsilon=upsilon,upsilon)) SUB 1,i,1,n,1)",
    (
        "ANS(x,data,ddata,a,n,v):=PROG(v:=SOLUTIONS(EQNS(data,ddata,a,n),a),IF(DIM(v)="
        "0,[],POLY(x,v SUB 1,n)))"
    ),
    "CURVEFIT1(x,data):=ANS(x,data,[],UNK(DIM(data)),DIM(data)-1)",
    (
        "CURVEFIT2(x,data,ddata):=ANS(x,data,ddata,UNK(DIM(data)+DIM(ddata)),DIM(data)"
        "+DIM(ddata)-1)"
    ),
    (
        "CURVEFIT(x,data,ddata):=IF(DIM(ddata)>0,CURVEFIT2(x,data,ddata),CURVEFIT1(x,d"
        "ata),CURVEFIT1(x,data))"
    ),
    (
        "SPLINE_AUX(x,data,m):=SUM(CURVEFIT(x,[data SUB k,data SUB (k+1)],[[data SUB k"
        " SUB 1,m SUB k SUB 2]])*CHI(data SUB k SUB 1,x,data SUB (k+1) SUB 1),k,1,DIME"
        "NSION(data)-1)"
    ),
    (
        "SLOPE1(data,m1):=ITERATES([v SUB 1+1,2*(data SUB (v SUB 1+1) SUB 2-data SUB ("
        "v SUB 1) SUB 2)/(data SUB (v SUB 1+1) SUB 1-data SUB (v SUB 1) SUB 1)-v SUB 2"
        "],v,[1,m1],DIM(data)-1)"
    ),
    "SPLINE(x,data,m1):=SPLINE_AUX(x,data,SLOPE1(data,m1))",
    "NEWT_ITERATES(u,x,x0,k):=ITERATES(x-u/DIF(u,x),x,x0,k)",
    "NEWT(u,x,x0,k):=IF(k>0,NEWT_ITERATES(u,x,x0,k),?,SUBST(x-u/DIF(u,x),x,x0))",
    (
        "DRAW_NEWT(u,x,x0,k):=VECTOR([[v,0],[v,SUBST(u,x,v)],[NEWT(u,x,v),0]],v,ITERAT"
        "ES(NEWT(u,x,w),w,x0,k))"
    ),
    "DRAW_COMPLEX(v):=VECTOR([RE(z),IM(z)],z,v)",
    ("BIS_AUX(u,x,a,b):=IF(SUBST(u,x,a)*SUBST(u,x,(a+b)/2)<0,[a,(a+b)/2],[(a+b)/2,b])"),
    (
        "BISECT(u,x,v0,k):=IF(k>0,ITERATES(BIS_AUX(u,x,v SUB 1,v SUB 2),v,v0,k),?,BIS_"
        "AUX(u,x,v0 SUB 1,v0 SUB 2))"
    ),
    "LEFT(u,x,n,a,b):=(b-a)/n*SUM(SUBST(u,x,a+k*(b-a)/n),k,0,n-1)",
    "MID(u,x,n,a,b):=(b-a)/n*SUM(SUBST(u,x,a+(k+0.5)*(b-a)/n),k,0,n-1)",
    "RIGHT(u,x,n,a,b):=(b-a)/n*SUM(SUBST(u,x,a+k*(b-a)/n),k,1,n)",
    (
        "TRAP(u,x,n,a,b):=(b-a)/(2*n)*(SUBST(u,x,a)+SUBST(u,x,b)+2*SUM(SUBST(u,x,a+k*("
        "b-a)/n),k,1,n-1))"
    ),
    (
        "SIMP(u,x,n,a,b):=(b-a)/(6*n)*(SUBST(u,x,a)+SUBST(u,x,b)+2*SUM(SUBST(u,x,a+k*("
        "b-a)/n),k,1,n-1)+4*SUM(SUBST(u,x,a+(k+1/2)*(b-a)/n),k,0,n-1))"
    ),
    "D_BOX(x1,y1,x2,y2):=[[x1,y1],[x2,y1],[x2,y2],[x1,y2],[x1,y1]]",
    (
        "DRAW_LEFT(u,x,n,a,b):=VECTOR(D_BOX(t,0,t+(b-a)/n,SUBST(u,x,t)),t,a,b-(b-a)/n,"
        "(b-a)/n)"
    ),
    "DE(p,q,x,y,x0,y0):=y=(y0+INT(q*#e^INT(p,x,x0,x),x,x0,x))/#e^INT(p,x,x0,x)",
    "EULER(r,x,y,x0,y0,xn,n):=ITERATES(v+(xn-x0)/n*[1,LIM(r,[x,y],v)],v,[x0,y0],n)",
    "DE2(b,c,x,x0,y0,v0):=DSOLVE2_IV(b,c,0,x,x0,y0,v0)",
    "RK_AUX3(p,v,u_,c1,c2,c3):=(c1+LIM(p,v,u_+c3)+2*(c2+c3))/6",
    "RK_AUX2(p,v,u_,c1,c2):=RK_AUX3(p,v,u_,c1,c2,LIM(p,v,u_+c2/2))",
    "RK_AUX1(p,v,u_,c1):=RK_AUX2(p,v,u_,c1,LIM(p,v,u_+c1/2))",
    "RK_AUX0(p,v,v0,n):=ITERATES(u_+RK_AUX1(p,v,u_,LIM(p,v,u_)),u_,v0,n)",
    "RK(r,v,v0,h,n):=RK_AUX0(h*APPEND([1],r),v,v0,n)",
]

#: The course's names with digits, which Character mode would read as products.
POINTS = "[x0 :=, x1 :=, x2 :=, x3 :=, y0 :=, y1 :=, y2 :=, y3 :=]"

CALCULUS_CONCEPTS = [
    # Chapter 0, Derive basics
    ("0.6", "SET PrecisionDigits 6; X √8", "2.82842"),
    ("0.7", "F x^2 - x - 2", "(x + 1)*(x - 2)"),
    ("0.7", "L x^2 - x - 2 | x", ["x = -1", "x = 2"]),
    ("0.7", "L x^2 + 1 | x", ["x = #i", "x = -#i"]),
    ("0.8", "S SUBST(x^2 + 1/√x, x, 3)", "SQRT(3)/3 + 9"),
    ("0.8", "SET PrecisionDigits 6; X SUBST(x^2 + 1/√x, x, 3)", "9.57735"),
    ("Fig. 0.2", "S DIF(SIN(5x^2), x)", "10*x*COS(5*x^2)"),
    ("Fig. 0.2", "S INT(10 x COS(5x^2), x)", "SIN(5*x^2)"),
    ("Fig. 0.2", "S INT(10 x COS(5x^2), x, 0, √pi)", "0"),
    ("Fig. 0.2", "S LIM((x^2-1)/(x+1), x, -1)", "-2"),
    ("Fig. 0.2", "S PRODUCT(x^i, i, 1, 3)", "x^6"),
    ("Fig. 0.5", "F(x) := x^2 + 2x + 1; S F(x - 1)", "x^2"),
    ("Fig. 0.5", "G(n) := IF(n=0, 1, n G(n-1)); S G(20)", "2432902008176640000"),
    # The book says this doesn't work in its Derive, which takes DIF of F(2) by 2.
    ("0.12", "f(x) := x^3; g(x) := dif(f(x), x); S g(2)", "12"),
    ("0.12", "f(x) := x^3; h(x) := LIM(DIF(f(u), u), u, x); S h(x)", "3*x^2"),
    (
        "Fig. 0.6",
        "f(x) := IF(x < 1, 2x + 1, IF(x <= 2, x^2, 4)); S LIM(f(x), x, 1, 1)",
        "1",
    ),
    (
        "Fig. 0.6",
        "f(x) := IF(x < 1, 2x + 1, IF(x <= 2, x^2, 4)); S LIM(f(x), x, 1, -1)",
        "3",
    ),
    # The book's numeric integral is 4.33354; the exact value is 13/3.
    (
        "Fig. 0.6",
        "f(x) := IF(x < 1, 2x + 1, IF(x <= 2, x^2, 4)); S INT(f(x), x, 0, 2)",
        "13/3",
    ),
    (
        "0.13",
        "k(x) := (2x+1) CHI(-inf,x,1) + x^2 CHI(1,x,2) + 4 CHI(2,x,inf); "
        "S [k(1/2), k(3/2), k(3)]",
        "[2, 9/4, 4]",
    ),
    (
        "0.14",
        "S VECTOR([n, x^n, INT(x^n, x)], n, 0, 4)",
        "[[0, 1, x], [1, x, x^2/2], [2, x^2, x^3/3], [3, x^3, x^4/4], [4, x^4, x^5/5]]",
    ),
    ("0.17", "S SUBST(√(5 - x), x, 9)", "2*#i"),
    ("0.17", "F x^3 - 2x^2 + x - 2", "(x - 2)*(x^2 + 1)"),
    # Chapter 1, graphs and derivatives
    ("1.2", "S DIF(2x^4 - 3x^3, x)", "x^2*(8*x - 9)"),
    # The book lists `x = 9/8` first, in Derive's order.
    ("1.2", "S SOLVE(8x^3 - 9x^2 = 0, x)", "x = 0 OR x = 9/8"),
    ("1.2", "S SOLVE(DIF(a x^2 + b x + c, x), x)", "x = -b/(2*a)"),
    ("1.2", "S SUBST(a x^2 + b x + c, x, -b/(2a))", "c - b^2/(4*a)"),
    ("Fig. 1.2", "S LIM((3x^3 + 5x^2 - x + 1)/(x^3 - 1), x, inf)", "3"),
    (
        "Fig. 1.2",
        "E (3x^3 + 5x^2 - x + 1)/(x^3 - 1)",
        "7*x/(3*(x^2 + x + 1)) - 4/(3*(x^2 + x + 1)) + 8/(3*(x - 1)) + 3",
    ),
    ("lab 1.4", "S INT(x^2/(x^3 - 1)^2, x)", "-1/(3*(x^3 - 1))"),
    ("lab 1.4", "S INT((1 + cos x)^2, x, 0, pi/2)", "3*pi/4 + 2"),
    ("lab 1.4", "S INT(x sin(x^2), x, 0, pi/4)", "1/2 - COS(pi^2/16)/2"),
    ("lab 1.4", "S INT(x √(1 + x), x)", "2*(3*x - 2)*(x + 1)^(3/2)/15"),
    ("lab 1.4", "S DIF((x/(1 + x^2))^7, x)", "7*x^6*(1 - x^2)/(x^2 + 1)^8"),
    # Chapter 2, secant and tangent lines
    (
        "Fig. 2.1",
        "F(x) := x^3/3; SL(a, h) := F(a) + (F(a+h) - F(a))/h (x - a); "
        "S VECTOR(SL(1, 2^-n), n, 0, 4)",
        "[7*x/3 - 2, 19*x/12 - 5/4, 61*x/48 - 15/16, 217*x/192 - 51/64, "
        "817*x/768 - 187/256]",
    ),
    (
        "Fig. 2.1",
        "F(x) := x^3/3; SL(a, h) := F(a) + (F(a+h) - F(a))/h (x - a); "
        "S LIM(SL(1,h), h, 0)",
        "x - 2/3",
    ),
    # The book says this doesn't work in its Derive (it takes DIF(F(5), 5)).
    (
        "2.1",
        "F(x) := x^3/3; TL(a) := F(a) + DIF(F(a),a) (x - a); S TL(5)",
        "25*x - 250/3",
    ),
    (
        "Fig. 2.2",
        "F(x) := x^3; G(x, h) := (F(x + h) - F(x))/h; S G(x, 0.01)",
        "3*x^2 + 3*x/100 + 1/10000",
    ),
    (
        "lab 2.3",
        "p := x^3 + b x^2 + c x; S SOLVE(DIF(p, x), x)",
        "x = -SQRT(b^2 - 3*c)/3 - b/3 OR x = SQRT(b^2 - 3*c)/3 - b/3",
    ),
    ("lab 2.3", "S DIF(2 pi r (42/(pi r^2)) + 2 pi r^2, r)", "4*(pi*r^3 - 21)/r^2"),
    ("lab 2.3", "S SUBST(V/(pi r^2), r, (V/(2 pi))^(1/3))/(V/(2 pi))^(1/3)", "2"),
    (
        "lab 2.3",
        "a(r) := IF(r < 6.4*10^6, 4.002*10^14/(6.4*10^6)^3 r, 4.002*10^14/r^2); "
        "S LIM(DIF(a(r), r), r, 6.4*10^6, 1)",
        "-2001/655360000",
    ),
    (
        "lab 2.3",
        "a(r) := IF(r < 6.4*10^6, 4.002*10^14/(6.4*10^6)^3 r, 4.002*10^14/r^2); "
        "S LIM(DIF(a(r), r), r, 6.4*10^6, -1)",
        "2001/1310720000",
    ),
    # Chapter 3, families of functions and numeric solving
    (
        "lab 3.4",
        "f(x) := 1/(1 + 2x^2); S VECTOR(f(x + c), c, -1, 2)",
        "[1/(2*x^2 - 4*x + 3), 1/(2*x^2 + 1), 1/(2*x^2 + 4*x + 3), "
        "1/(2*x^2 + 8*x + 9)]",
    ),
    # The book approximates SOLVE with these bounds; NSOLVE finds the same roots for a
    # fraction of the time.
    ("3.3", "SET PrecisionDigits 6; X NSOLVE(#e^x = x^4, x, 2, 20)", "x = 8.61316"),
    ("3.3", "SET PrecisionDigits 6; X NSOLVE(#e^x = x^4, x, -2, 0)", "x = -0.815553"),
    (
        "lab 3.4",
        "g(t) := sin t + cos t; L DIF(g(t), t) | t",
        # The book's Derive gives `-3*pi/4` and `pi/4`; Derive 6.10 lists three members
        # of the solutions of `TAN(t) = 1`, of the family here.
        ["t = pi*@n1 + pi/4"],
    ),
    ("lab 3.4", "g(t) := sin t + cos t; S g(pi/4)", "SQRT(2)"),
    (
        "lab 3.4",
        "SET Trigonometry Expand; S a sin(t + b)",
        "a*(COS(b)*SIN(t) + SIN(b)*COS(t))",
    ),
    ("lab 3.4", "S DIF(#e^(-a x^2), x, 2)", "2*a*#e^(-a*x^2)*(2*a*x^2 - 1)"),
    (
        "lab 3.4",
        "SET PrecisionDigits 6; X SOLVE(LN(x) = x^(1/4), x, 1, 10)",
        "x = 4.17707",
    ),
    (
        "lab 3.4",
        "E (-2x^3 + 6x^2 - 3x + 5)/(4x^2 - 6x - 7)",
        "-x/2 - 2*x/(4*x^2 - 6*x - 7) + 41/(4*(4*x^2 - 6*x - 7)) + 3/4",
    ),
    ("lab 3.4", "S DIF(3x/√(4x^2 + 1), x)", "3/(4*x^2 + 1)^(3/2)"),
    ("lab 3.4", "S LIM(3x/√(4x^2 + 1), x, -inf)", "-3/2"),
    (
        "lab 3.4",
        "L DIF(1/(1 + 5000(x - 1)^2), x, 2) | x",
        ["x = 1 - SQRT(6)/300", "x = SQRT(6)/300 + 1"],
    ),
    ("lab 3.4", "S LIM(x sin(1/x), x, inf)", "1"),
    # Chapter 4, fitting curves
    (
        "4.2",
        "F(x) := ax^2 + bx + c; S SOLVE([F(0) = 0, F(1) = 2, F(2) = 8], [a, b, c])",
        "[a = 2 AND b = 0 AND c = 0]",
    ),
    (
        "lab 4.5",
        f"{POINTS}; S SOLVE([a x1^2 + b x1 + c = y1, a x2^2 + b x2 + c = y2], [b, c])",
        "[b = (a*(x2^2 - x1^2) + y1 - y2)/(x1 - x2) AND "
        "c = (a*(x1^2*x2 - x1*x2^2) + x1*y2 - x2*y1)/(x1 - x2)]",
    ),
    (
        "lab 4.5",
        f"{POINTS}; S SOLVE([a #e^(r x1) = y1, a #e^(r x2) = y2], [a, r])",
        "[a = y1*#e^(x1*LN(y2/y1)/(x1 - x2)) AND r = -LN(y2/y1)/(x1 - x2)]",
    ),
    (
        "lab 4.5",
        "SET PrecisionDigits 6; X SOLVE([a = 5.3, a #e^(10 r) = 7.2], [a, r])",
        # The book's Derive gives the real solution alone. Derive 6.10 lists three
        # members of the solutions of `#e^r = c`, a turn of `2*pi*#i` apart, alone or in
        # a system; here they are the family of all of them.
        "[a = 5.3 AND r = 0.0306374 + 0.628318*#i*@n1]",
    ),
    (
        "lab 4.5",
        "S SOLVE(5.3 #e^(190 r) = 248.7, r)",
        # The book's answer is the member at `@n1 = 0`, as in the case above.
        "r = LN(2487/53)/190 + #i*pi*@n1/95",
    ),
    # Chapter 5, Newton's method
    ("5.2", "NG(x) := x - (x^2+x-1)/(2x+1); S NG(5)", "26/11"),
    (
        "5.2",
        "NG(x) := x - (x^2+x-1)/(2x+1); SET PrecisionDigits 6; "
        "X ITERATES(NG(x), x, 5, 4)",
        "[5, 2.36363, 1.15007, 0.703807, 0.621089]",
    ),
    (
        "5.3",
        "g(x) :=; S ((x - (x-r)^m g(x)/DIF((x-r)^m g(x), x)) - r)/(x - r)",
        "1 - g(x)/(x*g'(x) - r*g'(x) + m*g(x))",
    ),
    (
        "lab 5.6",
        "NG(x) := x - x(x^2-2)^2/DIF(x(x^2-2)^2, x); S LIM(DIF(NG(x), x), x, √2)",
        "1/2",
    ),
    (
        "lab 5.6",
        "NH(x) := x - x(x^2-2)^3/DIF(x(x^2-2)^3, x); S LIM(DIF(NH(x), x), x, √2)",
        "2/3",
    ),
    ("lab 5.6", "NI(x) := x - x^(1/3)/DIF(x^(1/3), x); S NI(x)", "-2*x"),
    (
        "Fig. 5.8",
        "f(x) := ln(x) - 1; BIS2(a,b) := IF(f(a) f((a+b)/2) < 0, [a, (a+b)/2], "
        "[(a+b)/2, b]); BIS(v) := BIS2(v SUB 1, v SUB 2); SET PrecisionDigits 6; "
        "X ITERATES(BIS(v), v, [2,3], 6)",
        "[[2, 3], [2.5, 3], [2.5, 2.75], [2.625, 2.75], [2.6875, 2.75], "
        "[2.6875, 2.71875], [2.70312, 2.71875]]",
    ),
    # Chapter 6, numerical integration
    (
        "lab 6.6",
        "L DIF(1/(1+x^2), x, 5) = 0 | x",
        ["x = -SQRT(3)", "x = -SQRT(3)/3", "x = 0", "x = SQRT(3)/3", "x = SQRT(3)"],
    ),
    ("6.4", "S LIM(SQRT(x)*DIF(1/(1+x^(3/2)), x, 2), x, 0, 1)", "-3/4"),
    ("lab 6.6", "S INT(1/(1+x^(3/2)), x, 0, 1)", "2*SQRT(3)*pi/9 - 2*LN(2)/3"),
    (
        "lab 6.6",
        "S INT(1/(1+x^3), x, 0, 3)",
        "SQRT(3)*ATAN(5*SQRT(3)/3)/3 + SQRT(3)*pi/18 + LN(16/7)/6",
    ),
    ("lab 6.6", "SET PrecisionDigits 6; X INT(SIN(x^2), x, -1, 1)", "0.620536"),
    # Chapter 7, differential equations
    (
        "7.2",
        "L 1/2 = #e^(-k*t) | t",
        # The book's answer is the member at `@n1 = 0`; Derive 6.10 lists those a turn
        # of `2*pi*#i` in the exponent either side as well, as it lists three members
        # where the coefficient is a parameter, as for `SIN(k*x) = 1/2`.
        ["t = LN(2)/k + 2*#i*pi*@n1/k"],
    ),
    (
        "lab 7.6",
        "L 92 = (98.6-64)*#e^(-k*3)+64 | k",
        # The book's answer is the member at `@n1 = 0`; Derive 6.10 lists those a turn
        # of `2*pi*#i` in the exponent either side as well.
        ["k = LN(173/140)/3 + 2*#i*pi*@n1/3"],
    ),
    (
        "lab 7.6",
        "k :∈ Real (0, inf); m :∈ Real (0, inf); "
        "S LIM((g*m - g*m*#e^(-k*t/m))/k, t, inf)",
        "g*m/k",
    ),
    ("lab 7.6", "S LIM((g*m - g*m*#e^(-k*t/m))/k, k, 0)", "g*t"),
    # Chapter 8, polar and parametric curves
    (
        "Fig. 8.2",
        "S vector([1+cos(t), t], t, 0, pi, pi/4)",
        "[[2, 0], [SQRT(2)/2 + 1, pi/4], [1, pi/2], [1 - SQRT(2)/2, 3*pi/4], [0, pi]]",
    ),
    (
        "Fig. 8.3",
        "SET Trigonometry Expand; S (r*COS(t+pi/4))*(r*SIN(t+pi/4)) = 1",
        "r^2*(2*COS(t)^2 - 1)/2 = 1",
    ),
    (
        "Fig. 8.3",
        "S SUBST(SUBST(r^2*COS(t)^2 - r^2/2 = 1, r, SQRT(x^2+y^2)), t, ATAN(y/x))",
        # The book prints `x^2/2 - y^2/2 = 1`. Derive 6.10 rearranges an equation that
        # is the answer only once computed, as SUBST's is here.
        "x^2 - y^2 = 2",
    ),
    (
        "8.3",
        "SET Trigonometry Expand; S r*COS(t - pi/4) = 1",
        "r*(SQRT(2)*COS(t) + SQRT(2)*SIN(t))/2 = 1",
    ),
    ("8.3", "S ATAN(1, -1)", "3*pi/4"),
    ("8.4", "S ABS(DIF([4*cos(t), sin(t)], t))", "SQRT(16 - 15*COS(t)^2)"),
    ("lab 8.5", "S ABS(DIF([t - SIN(t), 1 - COS(t)], t))", "2*ABS(SIN(t/2))"),
    (
        "lab 8.5",
        "L [(x/2)^2 + (y/(-3))^2 = 1, 3*x/2 + y = 3] | x, y",
        ["x = 0 AND y = 3", "x = 2 AND y = 0"],
    ),
    # Chapter 9, series
    ("9.2", "S SUM(x^k, k, 0, n)", "IF(x = 1, n + 1, (1 - x^(n + 1))/(1 - x))"),
    ("9.2", "S (1-x)*SUM(x^k, k, 0, n)", "1 - x^(n + 1)"),
    ("9.2", "x :∈ Real (-1,1); S SUM(a*x^k, k, 0, inf)", "a/(1 - x)"),
    (
        "9.3",
        "s_bal(k,p,r,a) := IF(k=0,p,(1+r)*s_bal(k-1,p,r,a)+a); S s_bal(3,p,r,a)",
        "a*(r^2 + 3*r + 3) + p*(r + 1)^3",
    ),
    (
        "9.3",
        "l_bal(k,p,r,a) := IF(k=0,p,(1+r)*l_bal(k-1,p,r,a)-a); SET PrecisionDigits 6; "
        "X l_bal(48,20000,0.01,500)",
        "1633.21",
    ),
    (
        "9.3",
        "L (1+r)^k*p - a*((1+r)^k-1)/r = 0 | a",
        ["a = p*r*(r + 1)^k/((r + 1)^k - 1)"],
    ),
    ("9.3", "S 5/10 + SUM(10^(-3)*(10^(-2))^k, k, 0, inf)", "248/495"),
    ("9.4", "term(k) := 2^k/k!; S term(k+1)/term(k)", "2/(k + 1)"),
    ("9.4", "SET PrecisionDigits 6; X SUM(2^k/k!, k, 0, 13)", "7.38905"),
    ("9.4", "SET PrecisionDigits 6; X SUM(k!/k^k, k, 1, 15)", "1.87985"),
    ("lab 9.5", "S LIM(p*(1+r/k)^(k*n), k, inf)", "p*#e^(n*r)"),
    ("lab 9.5", "SET PrecisionDigits 12; X 1000*(1+0.045/4)^4", "1045.76508633"),
    ("lab 9.5", "S SUM(142857*10^(-6*k), k, 1, inf)", "1/7"),
    ("lab 9.5", "S LIM(((k+1)^3/4^(k+1))/(k^3/4^k), k, inf)", "1/4"),
    ("lab 9.5", "S (((k+1)!)^2/(2*k+2)!)/((k!)^2/(2*k)!)", "(k + 1)/(2*(2*k + 1))"),
    ("lab 9.5", "S SUM(k^3/4^k, k, 0, inf)", "44/27"),
    ("lab 9.5", "S SUM((k!)^2/(2*k)!, k, 0, inf)", "2*SQRT(3)*pi/27 + 4/3"),
    ("lab 9.5", "S INT(1/(x*LN(x)^2), x, 2, inf)", "1/LN(2)"),
    ("lab 9.5", "S SUM(1/#e^k, k, 0, inf)", "#e/(#e - 1)"),
    # Chapter 10, Taylor polynomials
    ("10.1", "S TAYLOR(COS(x), x, 0, 8)", "x^8/40320 - x^6/720 + x^4/24 - x^2/2 + 1"),
    (
        "10.2",
        "S VECTOR(DIF(SIN(x),x,k), k, 0, 4)",
        "[SIN(x), COS(x), -SIN(x), -COS(x), SIN(x)]",
    ),
    ("10.2", "S DIF((1-x)^(-k-1)*k!, x) - (1-x)^(-k-2)*(k+1)!", "0"),
    # The book's Derive gives 0.530973 and -0.506372, from pi taken as 355/113.
    ("Fig. 10.4", "S MOD(-100, 2*pi)", "32*pi - 100"),
    ("Fig. 10.4", "X MOD(-100, 2*pi)", "0.5309649148"),
    ("Fig. 10.4", "X SIN(100)", "-0.5063656411"),
    (
        "10.5",
        "N1(x,k) := IF(3^x*x^k/k! < 10^-6, k-1, N1(x,k+1)); N(x) := N1(x,1); S N(5)",
        "25",
    ),
    # The book's Derive shows one fraction over 60.
    (
        "10.6",
        "S TAYLOR(LN(x), x, 1, 5)",
        "x^5/5 - 5*x^4/4 + 10*x^3/3 - 5*x^2 + 5*x - 137/60",
    ),
    (
        "lab 10.8",
        "F(x) :=; S TAYLOR(F(x), x, 0, 3)",
        "F'''(0)*x^3/6 + F''(0)*x^2/2 + F'(0)*x + F(0)",
    ),
    (
        "lab 10.8",
        "S TAYLOR(LN((1+x)/(1-x)), x, 0, 9)",
        "2*x^9/9 + 2*x^7/7 + 2*x^5/5 + 2*x^3/3 + 2*x",
    ),
    ("lab 10.8", "S SUM(2/((2*k+1)*3^(2*k+1)), k, 0, inf)", "LN(2)"),
    ("lab 10.8", "S TAYLOR(ATAN(x), x, 0, 9)", "x^9/9 - x^7/7 + x^5/5 - x^3/3 + x"),
    (
        "lab 10.8",
        "S TAYLOR(#e^(#i*x), x, 0, 6)",
        "-x^6/720 + x^4/24 - x^2/2 + 1 + #i*(x^5 - 20*x^3 + 120*x)/120",
    ),
    (
        "lab 10.8",
        "S DIF(ATAN(x), x, 9)",
        "40320*(9*x^8 - 84*x^6 + 126*x^4 - 36*x^2 + 1)/(x^2 + 1)^9",
    ),
    # Chapter 11, approximating integrals
    ("11.3", "S INT(1/(1-t), t, 0, x)", "IF(x <= 1, -LN(1 - x), ?)"),
    (
        "11.4",
        "SET PrecisionDigits 20; X INT(SIN(x)/x, x, 0, 1)",
        "0.94608307036718301494",
    ),
    (
        "lab 11.5",
        "P(x) := TAYLOR(#e^x, x, 0, 8); S INT(P(SQRT(x)), x, 0, 2)",
        "656*SQRT(2)/405 + 4909/1575",
    ),
    (
        "lab 11.5",
        "S INT(#e^SQRT(x), x, 0, 2)",
        "2*SQRT(2)*#e^(SQRT(2)) - 2*#e^(SQRT(2)) + 2",
    ),
    (
        "lab 11.5",
        "Q(x) := TAYLOR(#e^(-x), x, 0, 8); S INT(Q(x^2), x, 0, 1)",
        "1098032417/1470268800",
    ),
    ("lab 11.5", "S INT(#e^(-x^2), x, 0, 1)", "SQRT(pi)*ERF(1)/2"),
    # Chapter 12, harmonic motion
    ("12.1", "S #e^(#i*t) - (COS(t) + #i*SIN(t))", "0"),
    (
        "12.3",
        "L [k*r*(1-r/s) - c*r*f = 0, d*r*f - e*f = 0] | r, f",
        [
            "r = 0 AND f = 0",
            "r = s AND f = 0",
            "r = e/d AND f = k*(d*s - e)/(c*d*s)",
        ],
    ),
    (
        "12.3",
        "L [0.1*r*(1-r/10000) - 0.005*r*f = 0, 0.0004*r*f - 0.04*f = 0] | r, f",
        ["r = 0 AND f = 0", "r = 10000 AND f = 0", "r = 100 AND f = 99/5"],
    ),
    (
        "lab 12.4",
        "S DIF(4*ATAN(#e^(5*t)) - pi, t, 2) + 25*SIN(4*ATAN(#e^(5*t)) - pi)",
        "0",
    ),
]


@pytest.mark.parametrize("where, script, expected", CALCULUS_CONCEPTS)
async def test_calculus_concepts(where, script, expected):
    assert await shown(Session(), script) == expected


CALCULUS_CONCEPTS_WITH_ADD_UTIL = [
    # The utility file's own examples (Appendix A). Example 2 fits [[0,1],[1,2],[2,8]]
    # and gives 2*x^2, which fits (0, 0) in place of (0, 1); the case fits the points
    # as printed.
    ("App. A", "S SECANT(x^2, x, 1, h)", "y = x*(h + 2) - h - 1"),
    ("App. A", "S CURVEFIT(x, [[0,1], [1,2], [2,8]])", "5*x^2/2 - 3*x/2 + 1"),
    ("App. A", "S CURVEFIT(x, [[0,0], [1,2], [2,8]], [])", "2*x^2"),
    ("App. A", "S CURVEFIT(x, [[1,1], [2,4], [3,9], [4,16]])", "x^2"),
    # The book misprints this as 2.63263; 26/11 is 2.36363...
    ("App. A", "S NEWT(x^2+x-1, x, 5)", "26/11"),
    (
        "App. A",
        "S BISECT(x^2-2, x, [1, 2], 4)",
        "[[1, 2], [1, 3/2], [5/4, 3/2], [11/8, 3/2], [11/8, 23/16]]",
    ),
    ("App. A", "S DE(x, x, x, y, 0, 0)", "y = 1 - #e^(-x^2/2)"),
    (
        "App. A",
        "S EULER(-(y-2), x, y, 0, 4, 1, 4)",
        "[[0, 4], [1/4, 7/2], [1/2, 25/8], [3/4, 91/32], [1, 337/128]]",
    ),
    ("App. A", "S SLOPE1([[0,0],[1,1],[2,0]], 0)", "[[1, 0], [2, 2], [3, -4]]"),
    # Chapter 2
    ("2.1", "S TANGENT(x^3/3, x, 5)", "y = 25*x - 250/3"),
    ("2.1", "S SECANT(x^3/3, x, 1, 1/16)", "y = 817*x/768 - 187/256"),
    ("lab 2.3", "S TANGENT(x^(1/3), x, 8)", "y = x/12 + 4/3"),
    # Chapter 4
    ("4.2", "F CURVEFIT(x, [[0,0],[1,2],[2,8]])", "2*x^2"),
    ("4.2", "S CURVEFIT(x, [[0,0],[1,2]], [[0,1]])", "x^2 + x"),
    (
        "Fig. 4.2",
        f"{POINTS}; F CURVEFIT(x, [[x1, y1], [x2, y2]], [[x3, y3]])",
        "-(x1*y3*x^2 - x2*y3*x^2 - y1*x^2 + y2*x^2 - x1^2*y3*x + x2^2*y3*x + 2*x3*y1*x "
        "- 2*x3*y2*x + x1^2*x2*y3 - x1^2*y2 - x1*x2^2*y3 + 2*x1*x3*y2 + x2^2*y1 "
        "- 2*x2*x3*y1)/((x1 + x2 - 2*x3)*(x1 - x2))",
    ),
    (
        "Fig. 4.3",
        "data := [[0,0],[1,1],[2,0],[3,1]]; S SLOPE1(data, 2)",
        "[[1, 2], [2, 0], [3, -2], [4, 4]]",
    ),
    # The spline is written with SIGN where the book's has CHI; the values agree.
    (
        "Fig. 4.3",
        "data := [[0,0],[1,1],[2,0],[3,1]]; S SPLINE(x, data, 2)",
        "(2 - x)*ABS(x)/2 - (3*x^2 - 14*x + 16)*SIGN(x - 3)/2 + 2*(x^2 - 4*x + 4)*SIGN(x - "
        "2)",
    ),
    (
        "Fig. 4.3",
        "data := [[0,0],[1,1],[2,0],[3,1]]; S SUBST(SPLINE(x, data, 2), x, 5/2)",
        "-1/4",
    ),
    # The book's SLOPE values drift in its six-digit arithmetic (-0.547286 ...).
    (
        "Fig. 4.3",
        "SET PrecisionDigits 6; X SLOPE1(VECTOR([k, SIN(k)], k, 0, 3, 1), 1)",
        "[[1, 1], [2, 0.682941], [3, -0.547289], [4, -0.989065]]",
    ),
    ("lab 4.5", "S CURVEFIT(x, [[1,1],[3,4]], [[2,2]])", "[]"),
    (
        "lab 4.5",
        "S CURVEFIT(x, [[0,0],[1,1],[2,0],[3,1],[4,5],[5,0],[6,2]])",
        "17*x^6/240 - 55*x^5/48 + 323*x^4/48 - 279*x^3/16 + 96*x^2/5 - 77*x/12",
    ),
    # Chapter 5
    (
        "5.2",
        "S NEWT(x^2+x-1, x, 5, 4)",
        "[5, 26/11, 797/693, 1115458/1584891, 3756126031645/6047638172037]",
    ),
    (
        "Fig. 5.2",
        "X NEWT(x^2-2, x, 2, 5)",
        "[2, 1.5, 1.416666666, 1.414215686, 1.414213562, 1.414213562]",
    ),
    (
        "5.2",
        "SET PrecisionDigits 6; X DRAW_NEWT(x^2+x-1, x, 5, 2)",
        "[[[5, 0], [5, 29], [2.36363, 0]], [[2.36363, 0], [2.36363, 6.95041], "
        "[1.15007, 0]], [[1.15007, 0], [1.15007, 1.47273], [0.703807, 0]]]",
    ),
    # The book shows 9.59747*10^-5*#i for the fourth iterate, and drops the imaginary
    # part of the fifth; exact iteration gives these digits.
    (
        "5.4",
        "SET PrecisionDigits 6; X NEWT(x^2-2, x, 3 + 2 #i, 5)",
        "[3 + 2*#i, 1.73076 + 0.846153*#i, 1.33170 + 0.195097*#i, "
        "1.40099 - 0.0101504*#i, 1.41423 + 9.59783*10^-5*#i, 1.41421 + 1.69194*10^-9*#i]",
    ),
    (
        "5.4",
        "SET PrecisionDigits 6; X DRAW_COMPLEX(NEWT(x^2+2, x, 1+#i, 5))",
        "[[1, 1], [0, 1], [0, 1.5], [0, 1.41666], [0, 1.41421], [0, 1.41421]]",
    ),
    ("lab 5.6", "S NEWT(x^2-2, x, 0, 3)", "[0, ±inf, ?, ?]"),
    (
        "lab 5.6",
        "X NEWT(x^3-7, x, 2, 5)",
        "[2, 1.916666666, 1.912938458, 1.912931182, 1.912931182, 1.912931182]",
    ),
    ("lab 5.6", "X NEWT(x^3-5x, x, 1, 5)", "[1, -1, 1, -1, 1, -1]"),
    (
        "lab 5.6",
        "S NEWT(x^(1/3), x, 0.1, 10)",
        "[1/10, -1/5, 2/5, -4/5, 8/5, -16/5, 32/5, -64/5, 128/5, -256/5, 512/5]",
    ),
    (
        "Fig. 5.8",
        "S BISECT(ln x - 1, x, [2,3], 5)",
        "[[2, 3], [5/2, 3], [5/2, 11/4], [21/8, 11/4], [43/16, 11/4], [43/16, 87/32]]",
    ),
    # Chapter 6, numerical integration
    ("6.2", "SET PrecisionDigits 6; X LEFT(1/x, x, 10, 1, 2)", "0.718771"),
    ("6.2", "SET PrecisionDigits 6; X TRAP(1/x, x, 10, 1, 2)", "0.693771"),
    ("6.4", "S MID(1/x, x, 10, 1, 2)", "358143560536/516924483075"),
    ("6.2", "S SIMP(1/x, x, 10, 1, 2)", "5555158368718531/8014397185594800"),
    (
        "6.2",
        "SET PrecisionDigits 15; X TRAP(1/x, x, 1000, 1, 2)",
        "0.693147243059937",
    ),
    (
        "6.2",
        "S DRAW_LEFT(1/x, x, 2, 1, 2)",
        "[[[1, 0], [3/2, 0], [3/2, 1], [1, 1], [1, 0]], "
        "[[3/2, 0], [2, 0], [2, 2/3], [3/2, 2/3], [3/2, 0]]]",
    ),
    ("lab 6.6", "SET PrecisionDigits 6; X TRAP(SIN(x^2),x,10,-1,1)", "0.627805"),
    ("lab 6.6", "SET PrecisionDigits 6; X SIMP(SIN(x^2),x,10,-1,1)", "0.620520"),
    ("lab 6.6", "SET PrecisionDigits 6; X SIMP(1/(1+x^3),x,30,0,3)", "1.15444"),
    # Simpson's rule, as the area under the parabola through three equally spaced
    # points.
    (
        "6.5",
        f"{POINTS}; S INT(CURVEFIT(x, [[x0, y0], [(x0+x2)/2, y1], [x2, y2]]), x, x0, x2)",
        "(x2 - x0)*(y0 + 4*y1 + y2)/6",
    ),
    # Simpson's rule is a weighted mean of the trapezoid and midpoint rules.
    (
        "lab 6.6",
        "f(x) :=; S SIMP(f(x),x,n,a,b) - ((1/3) TRAP(f(x),x,n,a,b) "
        "+ (2/3) MID(f(x),x,n,a,b))",
        "0",
    ),
    # Chapter 7, differential equations
    ("7.2", "S DE(-2,0,x,y,0,5)", "y = 5*#e^(2*x)"),
    ("7.3", "S DE(1,1,x,y,0,4)", "y = 3*#e^(-x) + 1"),
    (
        "7.3",
        "S DE(k,k/p,t,r,0,1/q)",
        "r = #e^(-k*t)*(1/q - 1/p) + 1/p",
    ),
    (
        "lab 7.6",
        "S DE(1,SIN(x),x,y,-1,-1)",
        "y = (SIN(1) + COS(1) - 2)*#e^(-x - 1)/2 - COS(x)/2 + SIN(x)/2",
    ),
    ("lab 7.6", "S DE(k/m,g,t,v,0,0)", "v = g*m*(1 - #e^(-k*t/m))/k"),
    ("lab 7.6", "S DE(0.05,0.05/10,t,r,0,1/2)", "r = 2*#e^(-t/20)/5 + 1/10"),
    (
        "7.4",
        "SET PrecisionDigits 6; X EULER(1-y,x,y,0,4,4,8)",
        "[[0, 4], [0.5, 2.5], [1, 1.75], [1.5, 1.375], [2, 1.1875], [2.5, 1.09375], "
        "[3, 1.04687], [3.5, 1.02343], [4, 1.01171]]",
    ),
    # Chapter 12, harmonic motion
    ("12.2", "S DE2(0, 1, t, 0, 1, 0)", "COS(t)"),
    (
        "12.2",
        "S DE2(1, 4, t, 0, 2, 0)",
        "2*#e^(-t/2)*(15*COS(SQRT(15)*t/2) + SQRT(15)*SIN(SQRT(15)*t/2))/15",
    ),
    # The book writes the phase as 2*ATAN(SQRT(15)/5), the same angle.
    (
        "12.2",
        "SET Trigonometry Collect; S DE2(1, 4, t, 0, 2, 0)",
        "8*SQRT(15)*#e^(-t/2)*SIN(SQRT(15)*t/2 + ATAN(SQRT(15)))/15",
    ),
    (
        "12.2",
        "k :∈ Real (0, inf); m :∈ Real (0, inf); S DE2(0, k/m, t, 0, -a, 0)",
        "-a*COS(SQRT(k)*t/SQRT(m))",
    ),
    (
        "12.3",
        "X RK([-4*(t-1)], [t, y], [0, 0], 0.5, 4)",
        "[[0, 0], [0.5, 1.5], [1, 2], [1.5, 1.5], [2, 0]]",
    ),
    (
        "12.3",
        "SET PrecisionDigits 6; X RK([w, -25*SIN(q)], [t, q, w], [0, pi/8, 0], 0.05, 2)",
        "[[0, 0.392699, 0], [0.05, 0.380797, -0.473742], [0.1, 0.345782, -0.920068]]",
    ),
]


@pytest.fixture(scope="module")
def add_util(tmp_path_factory):
    return utility(tmp_path_factory.mktemp("hawaii") / "add-util.mth", ADD_UTIL)


@pytest.mark.parametrize("where, script, expected", CALCULUS_CONCEPTS_WITH_ADD_UTIL)
async def test_calculus_concepts_with_the_course_utilities(
    add_util, where, script, expected
):
    session = Session()
    assert not session.load_utility(add_util)
    assert await shown(session, script) == expected


# -- ERIC ED355113: Derive Workshop, Matrix Algebra and Linear Algebra ---------------

#: The workshop's matrices of pp. 10-12.
A = "A := [[1,-1,4],[3,2,-1],[2,1,-1]]"
B = "B := [[3,.5,.45],[-4,1.5,-1],[0,0,-1]]"
U = "u := [[-1],[4],[1/2]]"
V = "v := [[-2,-3,1]]"

MATRIX_WORKSHOP = [
    # Info on Derive, pp. 1-5
    ("pp. 1-5", "S 2^(3+5/4)", "16*2^(1/4)"),
    ("pp. 1-5", "S 50%", "1/2"),
    ("pp. 1-5", "f(x) := sin(x); S f(pi/6)", "1/2"),
    ("pp. 1-5", "S SUM(i^2,i,1,n)", "n*(n + 1)*(2*n + 1)/6"),
    # Matrix algebra, pp. 6-7
    (
        "pp. 6-7",
        "S vector([x,x^2,x^3],x,1,4)",
        "[[1, 1, 1], [2, 4, 8], [3, 9, 27], [4, 16, 64]]",
    ),
    ("pp. 6-7", "S det([[1,-1,4],[3,2,-1],[2,1,-1]])", "-6"),
    ("pp. 6-7", "S cross([1,2,3],[4,5,6])", "[-3, 6, -3]"),
    (
        "pp. 6-7",
        f"{A}; S A^-1",
        "[[1/6, -1/2, 7/6], [-1/6, 3/2, -13/6], [1/6, 1/2, -5/6]]",
    ),
    (
        "pp. 6-7",
        f"{A}; S row_reduce(A,[1,2,3])",
        "[[1, 0, 0, 8/3], [0, 1, 0, -11/3], [0, 0, 1, -4/3]]",
    ),
    ("pp. 6-7", f"{A}; S trace(A)", "2"),
    # The book lists them in Derive's order, `[1, -2, 3]`.
    ("pp. 6-7", f"{A}; S eigenvalues(A)", "[-2, 1, 3]"),
    ("pp. 6-7", f"{A}; S charpoly(A)", "-w^3 + 2*w^2 + 5*w - 6"),
    ("pp. 6-7", f"{A}; L charpoly(A,z) = 0 | z", ["z = -2", "z = 1", "z = 3"]),
    ("pp. 6-7", f"{A}; S [element(A,2,3), element(A,2)]", "[-1, [3, 2, -1]]"),
    (
        "pp. 6-7",
        "S row_reduce([[1,-3,1],[1,1,-2],[2,-2,-1]],[5,4,9])",
        "[[1, 0, -5/4, 17/4], [0, 1, -3/4, -1/4], [0, 0, 0, 0]]",
    ),
    # FIT applied to a bracket, as DOS Derive took it.
    (
        "pp. 6-7",
        "S fit[[x, ax^2+bx+c],[-1.5,0],[0.5,-2],[1.5,-1.5]]",
        "x^2/2 - x/2 - 15/8",
    ),
    # Linear systems, pp. 8-9
    ("p. 8", "L [x+y=9, 2x-y=0]", ["x = 3 AND y = 6"]),
    (
        "p. 8",
        "L [3x-5y+11.5z=161.55, -3x+y+z=4.7, -9x+0y-2z=-29.4]",
        ["x = 2/3 AND y = -5 AND z = 117/10"],
    ),
    (
        "p. 8",
        "L [3x-y+11z-8w=-7, x+2y-z+w=0] | x,y",
        ["x = -3*z + 15*w/7 - 2 AND y = 2*z - 11*w/7 + 1"],
    ),
    ("p. 8", "L [x+y-z=2, 2x-y+3z=-5, -x+2y-5z=2, x+y+z=5]", []),
    (
        "p. 8",
        "S row_reduce([[-1,1,3.5,8],[5,2,-7,37],[4,4,-2,56]])",
        "[[1, 0, -2, 3], [0, 1, 3/2, 11], [0, 0, 0, 0]]",
    ),
    ("p. 9", "S fit[[x,ax+b],[2,-2],[-1,1.5],[6.2,3]]", "355*x/1308 + 119/654"),
    (
        "p. 9",
        "S fit[[x,ax^2+bx+c],[2,-2],[-1,1.5],[1,5],[0,37/6]]",
        "-35*x^2/12 + 7*x/4 + 37/6",
    ),
    # Linear algebra exercises, pp. 10-12
    ("ex. 1", f"{A}; {B}; S A+4B", "[[13, 1, 29/5], [-13, 8, -5], [2, 1, -5]]"),
    (
        "ex. 2",
        f"{A}; S [[2,pi,sqrt 2],[1,-.5,2/3]].A",
        "[[3*pi + 2*SQRT(2) + 2, 2*pi + SQRT(2) - 2, -SQRT(2) - pi + 8], "
        "[5/6, -4/3, 23/6]]",
    ),
    ("ex. 3", f"{U}; {V}; S v.u", "[[-19/2]]"),
    (
        "ex. 3",
        f"{U}; {V}; S u.v",
        "[[2, 3, -1], [-8, -12, 4], [-1, -3/2, 1/2]]",
    ),
    (
        "ex. 4",
        f"{A}; S A^10",
        "[[29866, 341, 28501], [58707, -340, 60071], [29183, -341, 30548]]",
    ),
    (
        "ex. 5",
        f"{A}; {U}; S A.[[x],[y],[z]] = u",
        "x - y + 4*z = -1 AND 2*x + y - z = 1/2 AND 3*x + 2*y - z = 4",
    ),
    (
        "ex. 7",
        f"{A}; {U}; S A^-1 . (A.[[x],[y],[z]] = u)",
        "x = -19/12 AND y = 61/12 AND z = 17/12",
    ),
    (
        "ex. 8",
        f"{A}; S (A`)^-1",
        "[[1/6, -1/6, 1/6], [-1/2, 3/2, 1/2], [7/6, -13/6, -5/6]]",
    ),
    ("ex. 8", f"{V}; S v`", "[[-2], [-3], [1]]"),
    # A flat vector is not transposed, as the book notes.
    ("ex. 8", "S [-2,-3,1]`", "[-2, -3, 1]"),
    ("ex. 9", "S cross([-2,-3,1],[-1,4,1/2])", "[-11/2, 0, -11]"),
    ("ex. 11", f"{V}; S |v|", "SQRT(14)"),
    (
        "ex. 13",
        f"{A}; {B}; S row_reduce(A,B)",
        "[[1, 0, 0, 5/2, -2/3, -71/120], [0, 1, 0, -13/2, 13/6, 71/120], "
        "[0, 0, 1, -3/2, 5/6, 49/120]]",
    ),
    (
        "ex. 14",
        "T(x,y,z) := [2x-3y,-2z,x+2y]; T1 := [T(1,0,0),T(0,1,0),T(0,0,1)]`; S T1",
        "[[2, -3, 0], [0, 0, -2], [1, 2, 0]]",
    ),
    ("ex. 14", "T(x,y,z) := [2x-3y,-2z,x+2y]; S T(2,-9,1.5)", "[31, -3, -16]"),
    ("ex. 15", f"{A}; S exact_eigenvector(A,1)", "[[1], [-4], [-1]]"),
    (
        "ex. 15",
        f"{A}; S row_reduce(A-3identity_matrix(3),[0,0,0])",
        "[[1, 0, -1, 0], [0, 1, -2, 0], [0, 0, 0, 0]]",
    ),
    (
        "ex. 16",
        "M := [[.5,.3,.2],[.3,.4,.3],[.2,.4,.4]]; s := [x,y,z]; L [s.M = s, x+y+z=1]",
        ["x = 24/71 AND y = 26/71 AND z = 21/71"],
    ),
    (
        "ex. 16",
        "M := [[.5,.3,.2],[.3,.4,.3],[.2,.4,.4]]; X M^50",
        "[[0.3380281690, 0.3661971830, 0.2957746478], "
        "[0.3380281690, 0.3661971830, 0.2957746478], "
        "[0.3380281690, 0.3661971830, 0.2957746478]]",
    ),
    # Linear programming by graphing, pp. 14-16
    ("pp. 14-16", "L [3x+4y=260, 2x+y=115]", ["x = 40 AND y = 35"]),
    ("pp. 14-16", "S SUBST(3x+2y,[x,y],[40,35])", "190"),
]


@pytest.mark.parametrize("where, script, expected", MATRIX_WORKSHOP)
async def test_matrix_algebra_workshop(where, script, expected):
    assert await shown(Session(), script) == expected


#: The workshop's simplex utility, LINPRO.MTH, as printed on its p. 23.
LINPRO = [
    (
        "MIX_ELEMENTS(v,r,c):=VECTOR(IF(m_<c,ELEMENT(v,m_),IF(m_=c+r,ELEMENT(v,c),"
        "ELEMENT(v,m_+1))),m_,r+c)"
    ),
    "FILL_MATRIX(v,r):=APPEND(v`,IDENTITY_MATRIX(r))",
    "SLACK_MATRIX(v,r,c):=MIX_ELEMENTS(FILL_MATRIX(v,r),r,c)`",
    (
        "DIVIDE_ELEMENTS(v,c):=VECTOR(IF(m_=DIMENSION(v),ELEMENT(v,m_),IF(ELEMENT(v,m_,"
        "c)<=0,ELEMENT(v,m_),ELEMENT(v,m_)/ELEMENT(v,m_,c))),m_,DIMENSION(v))"
    ),
    (
        "PIVOT(v,i,j):=VECTOR(IF(m_=i,ELEMENT(v,m_),ELEMENT(v,m_)-ELEMENT(v,m_,j)/"
        "ELEMENT(v,i,j)*ELEMENT(v,i)),m_,DIMENSION(v))"
    ),
    "DIVIDE_ROW(v,i,d):=VECTOR(IF(m_=i,ELEMENT(v,m_)/d,ELEMENT(v,m_)),m_,DIMENSION(v))",
    (
        "SCALE_ELEMENT(v,i,s):=VECTOR(IF(m_=i,s*ELEMENT(v,i),ELEMENT(v,m_)),m_,"
        "DIMENSION(v))"
    ),
    (
        "CHS(v,i,j):=VECTOR(IF(m_/=i,ELEMENT(v,m_),ELEMENT(v,m_) . SCALE_ELEMENT("
        "IDENTITY_MATRIX(DIMENSION(v`)),j,-1)),m_,DIMENSION(v))"
    ),
]

#: The worked example of pp. 20-22: maximize 3x + 2y under three constraints.
EXAMPLE = "v := [[1,2,120],[3,4,260],[2,1,115],[-3,-2,0]]; t0 := slack_matrix(v,4,3)"
EXAMPLE_PIVOTED = f"{EXAMPLE}; t1 := pivot(divide_elements(t0,1),3,1)"

SIMPLEX = [
    (
        "pp. 20-22",
        f"{EXAMPLE}; S t0",
        "[[1, 2, 1, 0, 0, 0, 120], [3, 4, 0, 1, 0, 0, 260], [2, 1, 0, 0, 1, 0, 115], "
        "[-3, -2, 0, 0, 0, 1, 0]]",
    ),
    (
        "pp. 20-22",
        f"{EXAMPLE}; S divide_elements(t0,1)",
        "[[1, 2, 1, 0, 0, 0, 120], [1, 4/3, 0, 1/3, 0, 0, 260/3], "
        "[1, 1/2, 0, 0, 1/2, 0, 115/2], [-3, -2, 0, 0, 0, 1, 0]]",
    ),
    (
        "pp. 20-22",
        f"{EXAMPLE_PIVOTED}; S t1",
        "[[0, 3/2, 1, 0, -1/2, 0, 125/2], [0, 5/6, 0, 1/3, -1/2, 0, 175/6], "
        "[1, 1/2, 0, 0, 1/2, 0, 115/2], [0, -1/2, 0, 0, 3/2, 1, 345/2]]",
    ),
    # The bottom row's last element is the maximum, z = 190.
    (
        "pp. 20-22",
        f"{EXAMPLE_PIVOTED}; t2 := pivot(divide_elements(t1,2),2,2); S t2",
        "[[0, 0, 2/3, -2/5, 4/15, 0, 20/3], [0, 1, 0, 2/5, -3/5, 0, 35], "
        "[2, 0, 0, -2/5, 8/5, 0, 80], [0, 0, 0, 1/5, 6/5, 1, 190]]",
    ),
    (
        "pp. 20-22",
        f"{EXAMPLE}; S chs(t0,1,3)",
        "[[1, 2, -1, 0, 0, 0, 120], [3, 4, 0, 1, 0, 0, 260], [2, 1, 0, 0, 1, 0, 115], "
        "[-3, -2, 0, 0, 0, 1, 0]]",
    ),
    # Exercise 1, to its maximum z = 159/5.
    (
        "ex. 1",
        "v := [[1,3,7,15],[2,1,5,12],[-5,-3,-2,0]]; t0 := slack_matrix(v,3,4); "
        "t1 := pivot(divide_elements(t0,1),2,1); S pivot(divide_elements(t1,2),1,2)",
        "[[0, 1, 9/5, 2/5, -1/5, 0, 18/5], [2, 0, 16/5, -2/5, 6/5, 0, 42/5], "
        "[0, 0, 57/5, 1/5, 12/5, 1, 159/5]]",
    ),
]


@pytest.fixture(scope="module")
def linpro(tmp_path_factory):
    return utility(tmp_path_factory.mktemp("eric") / "LINPRO.MTH", LINPRO)


@pytest.mark.parametrize("where, script, expected", SIMPLEX)
async def test_the_simplex_utility_of_the_matrix_workshop(
    linpro, where, script, expected
):
    session = Session()
    assert not session.load_utility(linpro)
    assert await shown(session, script) == expected


# -- ERIC ED469612 and ED469077: discrete mathematics, a table of values --------------

#: Hagelgans' third assignment defines list functions in Word mode, case sensitive.
LISTS = (
    "SET InputMode Word; SET CaseMode Sensitive; "
    "TAIL(v) := VECTOR(ELEMENT(v,i),i,2,DIMENSION(v)); CHECK(v,n) := (ELEMENT(v,1)=n); "
    "p := [[0,true],[1,false],[2,true]]; "
    "VAL(p,n) := IF(DIMENSION(p)=0,false,CHECK(FIRST(p),n) AND (FIRST(p)) SUB 2 "
    "OR (VAL(TAIL(p),n))); "
    "ALL(s,P) := IF(DIMENSION(s)=0,true,VAL(P,FIRST(s)) AND ALL(TAIL(s),P)); "
    "EXISTS(s,P) := IF(DIMENSION(s)=0,false,VAL(P,FIRST(s)) OR EXISTS(TAIL(s),P))"
)

#: Her 0-1 logic functions, also in Word mode, case sensitive.
LOGIC = (
    "SET InputMode Word; SET CaseMode Sensitive; not(p) := 1-p; and(p,q) := p*q; "
    "or(p,q) := not(and(not(p),not(q))); imp(p,q) := or(not(p),q); "
    "iff(p,q) := and(imp(p,q),imp(q,p))"
)

#: Predicates as tables, and quantifiers built on STEP.
ODD = (
    "SET InputMode Word; SET CaseMode Sensitive; "
    "TAIL(v) := VECTOR(ELEMENT(v,i),i,2,DIMENSION(v)); "
    "IS_ODD1 := VECTOR([i,MOD(i,2)],i,1,10); "
    "val(P,n) := IF(DIMENSION(P)=0,0,IF(ELEMENT(FIRST(P),1)=n,ELEMENT(FIRST(P),2),"
    "val(TAIL(P),n))); "
    "exists(S,P) := STEP(SUM(val(P,S SUB i),i,1,DIMENSION(S))-0.5); "
    "all(S,P) := STEP(SUM(val(P,S SUB i),i,1,DIMENSION(S))-DIMENSION(S)+0.5)"
)

DISCRETE_MATHEMATICS = [
    ("ED469612, logic", "S true OR false AND false", "true"),
    ("ED469612, logic", "S true XOR true AND false", "true"),
    ("ED469612, logic", "S false IMP true IMP false", "false"),
    ("ED469612, logic", "S true OR true XOR true", "false"),
    (
        "ED469612, logic",
        "S VECTOR(VECTOR((p IMP q) IFF (q IMP p),p,[true,false]),q,[true,false])",
        "[[true, false], [false, true]]",
    ),
    ("ED469612, logic", "S (p AND NOT p) IMP (p OR NOT p)", "true"),
    (
        "ED469612, logic",
        "S VECTOR(VECTOR(x<y IFF y<x,x,-1,1),y,-1,1)",
        "[[true, false, false], [false, true, false], [false, false, true]]",
    ),
    ("ED469612, logic", f"{LOGIC}; S or(p,q)", "p*(1 - q) + q"),
    (
        "ED469612, logic",
        f"{LOGIC}; S VECTOR(VECTOR([p,q,or(p,q),imp(p,q),iff(p,q)],p,0,1),q,0,1)",
        "[[[0, 0, 0, 1, 1], [1, 0, 1, 0, 0]], [[0, 1, 1, 1, 0], [1, 1, 1, 1, 1]]]",
    ),
    ("ED469612, lists", f"{LISTS}; S TAIL([15,2,9,19])", "[2, 9, 19]"),
    (
        "ED469612, lists",
        f"{LISTS}; S [VAL(p,0), VAL(p,1), VAL(p,5)]",
        "[true, false, false]",
    ),
    ("ED469612, lists", f"{LISTS}; S [ALL([0,2],p), ALL([0,1,2],p)]", "[true, false]"),
    (
        "ED469612, lists",
        f"{LISTS}; S [EXISTS([1,2],p), EXISTS([1],p)]",
        "[true, false]",
    ),
    (
        "ED469612, lists",
        f"{ODD}; S [exists([1,3,2],IS_ODD1), exists([8,4,0,6],IS_ODD1)]",
        "[1, 0]",
    ),
    (
        "ED469612, lists",
        f"{ODD}; S [all([1,3,5],IS_ODD1), all([1,3,4],IS_ODD1)]",
        "[1, 0]",
    ),
    (
        "ED469612, numbers",
        "S VECTOR(VECTOR([a,b,IF(2*GCD(a,b)=GCD(a+b,a-b))],a,1,4),b,1,2)",
        "[[[1, 1, 1], [2, 1, 0], [3, 1, 1], [4, 1, 0]], "
        "[[1, 2, 0], [2, 2, 1], [3, 2, 0], [4, 2, 0]]]",
    ),
    # Wilson's theorem.
    (
        "ED469612, numbers",
        "S VECTOR([n,MOD((n-1)!+1,n)=0],n,1,12)",
        "[[1, true], [2, true], [3, true], [4, false], [5, true], [6, false], "
        "[7, true], [8, false], [9, false], [10, false], [11, true], [12, false]]",
    ),
    (
        "ED469612, numbers",
        "S VECTOR(MOD(FIBONACCI(n),2),n,1,12)",
        "[1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0]",
    ),
    ("ED469612, numbers", "S PRODUCT(k,k,1,n)", "n!"),
    (
        "ED469612, sets",
        "SET InputMode Word; SET CaseMode Sensitive; "
        "set(v) := IF(DIMENSION(v)=0,[],IF(MEMBER?(FIRST(v),REST(v)),set(REST(v)),"
        "APPEND([FIRST(v)],set(REST(v))))); S set([1,2,1,3,2])",
        "[1, 3, 2]",
    ),
    (
        "ED469612, sets",
        "SET InputMode Word; SET CaseMode Sensitive; "
        "intersection(v,w) := SELECT(MEMBER?(x_,w),x_,v); "
        "S intersection([1,2,5],[2,5,7])",
        "[2, 5]",
    ),
    ("ED469077", "f(x) := (x^3-1)/(x-1); S f(.9999)", "299970001/100000000"),
    ("ED469077", "f(x) := (x^3-1)/(x-1); X f(.9999999)", "2.999999700"),
    ("ED469077", "S LIM((x^3-1)/(x-1),x,1,-1)", "3"),
]


@pytest.mark.parametrize("where, script, expected", DISCRETE_MATHEMATICS)
async def test_discrete_mathematics(where, script, expected):
    assert await shown(Session(), script) == expected


# -- Glynn, Exploring Math from Algebra to Calculus with Derive -----------------------

EXPLORING_MATH = [
    # Chapter 1, a tour
    ("p. 3", "F 123454321", "41^2*271^2"),
    ("p. 3", "L x^2-23x+132=0", ["x = 11", "x = 12"]),
    (
        "p. 4",
        "L x^3-1=0",
        ["x = 1", "x = -1/2 + SQRT(3)*#i/2", "x = -1/2 - SQRT(3)*#i/2"],
    ),
    (
        "p. 4",
        "S DIF(VECTOR(x^n,n,1,6),x)",
        "[1, 2*x, 3*x^2, 4*x^3, 5*x^4, 6*x^5]",
    ),
    (
        "p. 5",
        "SET PrecisionDigits 6; X iterates(cosx,x,0.3,4)",
        "[0.3, 0.955336, 0.577334, 0.837920, 0.669009]",
    ),
    (
        "p. 5",
        "S vector([sin(n*30deg),cos(n*30deg),tan(n*30deg),cot(n*30deg)],n,0,3)",
        "[[0, 1, 0, ±inf], [1/2, SQRT(3)/2, SQRT(3)/3, SQRT(3)], "
        "[SQRT(3)/2, 1/2, SQRT(3), SQRT(3)/3], [1, 0, ±inf, 0]]",
    ),
    (
        "p. 7",
        "m:=[[1,2],[3,4]]; p:=[[w,x],[y,z]]; S m.p",
        "[[2*y + w, x + 2*z], [4*y + 3*w, 3*x + 4*z]]",
    ),
    (
        "p. 7",
        "p:=[[w,x],[y,z]]; S p^-1",
        "[[-z/(x*y - w*z), x/(x*y - w*z)], [y/(x*y - w*z), -w/(x*y - w*z)]]",
    ),
    ("p. 8", "S LIM((sin(x+h)-sinx)/(x+h-x),h,0)", "COS(x)"),
    ("p. 8", "S (3x+5=21)-5", "3*x = 16"),
    ("p. 9", "F x^4+1", "x^4 + 1"),
    (
        "p. 9",
        "S FACTOR(x^4+1,Radical)",
        "(x^2 + SQRT(2)*x + 1)*(x^2 - SQRT(2)*x + 1)",
    ),
    # The book writes the roots as SQRT(2)*(-1 + #i)/2 and so on.
    (
        "p. 9",
        "S FACTOR(x^4+1,Complex)",
        "(x - SQRT(2)*(1 - #i)/2)*(x - SQRT(2)*(1 + #i)/2)*(x + SQRT(2)*(1 + #i)/2)"
        "*(x + SQRT(2)*(1 - #i)/2)",
    ),
    ("p. 9", "S (1+#i)^13", "-64 - 64*#i"),
    ("p. 13", "F 64x^6-125y^3", "(4*x^2 - 5*y)*(16*x^4 + 20*x^2*y + 25*y^2)"),
    (
        "p. 13",
        "distance(a,b,c,d):=sqrt((c-a)^2+(d-b)^2); S distance(17,11,-5,-13)",
        "2*SQRT(265)",
    ),
    (
        "p. 18",
        "SET Trigonometry Expand; SET Trigpower Sines; S sin(6x)",
        "32*SIN(x)^5*COS(x) - 32*SIN(x)^3*COS(x) + 6*SIN(x)*COS(x)",
    ),
    ("p. 19", "phi(x):=1+1/x; S phi(phi(phi(phi(1))))", "8/5"),
    # The book's Derive leaves LN(x^n) alone; x may be negative.
    (
        "p. 20",
        "S vector(ln(x^n),n,4)",
        "[LN(x), 2*LN(ABS(x)), LN(x^3), 4*LN(ABS(x))]",
    ),
    # Chapter 2, arithmetic
    ("p. 23", "S 38*42=1600", "1596 = 1600"),
    ("ch. 2", "S (n-1)^3+n^3+(n+1)^3=(3n)^2", "3*n^3 + 6*n = 9*n^2"),
    (
        "ch. 2",
        "SET PrecisionDigits 80; X 2/7",
        "0.28571428571428571428571428571428571428571428571428571428571428571428571428"
        "571428",
    ),
    ("p. 28", "SET PrecisionDigits 12; X 264/9990", "0.0264264264264"),
    # Chapter 4, factoring
    ("ch. 4", "F x^3y^2z-xy^2z^3", "x*y^2*z*(x + z)*(x - z)"),
    ("p. 50", "S FACTOR(7x^4+5x^3-3x^2,Trivial)", "x^2*(7*x^2 + 5*x - 3)"),
    ("ch. 4", "F 12a^3b^3c^3+24abc", "12*a*b*c*(a^2*b^2*c^2 + 2)"),
    (
        "ch. 4",
        "F [4x^2-y^2,25y^2-16x^2,441z^4-225x^2]",
        "[(2*x + y)*(2*x - y), -(4*x + 5*y)*(4*x - 5*y), -9*(5*x + 7*z^2)*(5*x - 7*z^2)]",
    ),
    (
        "p. 52",
        "S FACTOR(x^2-7x+5,Radical)",
        "(x - (7 - SQRT(29))/2)*(x - (SQRT(29) + 7)/2)",
    ),
    (
        "p. 52",
        "SET Precision Approximate; SET PrecisionDigits 6; S FACTOR(x^2-7x+5,Radical)",
        "(x - 0.807417)*(x - 6.19258)",
    ),
    ("ch. 4", "F [x^2+10x+25,121x^4-22x^2+1]", "[(x + 5)^2, (11*x^2 - 1)^2]"),
    ("p. 55", "E x^2-6x+7=(x-3)^2-2", "x^2 - 6*x + 7 = x^2 - 6*x + 7"),
    ("p. 57", "S FACTOR(x^2-5x+7,Radical)", "x^2 - 5*x + 7"),
    (
        "p. 57",
        "S FACTOR(x^2-5x+7,Complex)",
        "(x - (5 - SQRT(3)*#i)/2)*(x - (5 + SQRT(3)*#i)/2)",
    ),
    (
        "p. 57",
        "SET Precision Mixed; SET PrecisionDigits 6; S FACTOR(x^2-5x+7,Complex)",
        "(x - 5/2 + 0.866025*#i)*(x - 5/2 - 0.866025*#i)",
    ),
    ("ch. 4", "F x^4+64", "(x^2 + 4*x + 8)*(x^2 - 4*x + 8)"),
    (
        "p. 58",
        "F x^105-1",
        "(x - 1)*(x^2 + x + 1)*(x^4 + x^3 + x^2 + x + 1)"
        "*(x^6 + x^5 + x^4 + x^3 + x^2 + x + 1)*(x^8 - x^7 + x^5 - x^4 + x^3 - x + 1)"
        "*(x^12 - x^11 + x^9 - x^8 + x^6 - x^4 + x^3 - x + 1)"
        "*(x^24 - x^23 + x^19 - x^18 + x^17 - x^16 + x^14 - x^13 + x^12 - x^11 + x^10 "
        "- x^8 + x^7 - x^6 + x^5 - x + 1)"
        "*(x^48 + x^47 + x^46 - x^43 - x^42 - 2*x^41 - x^40 - x^39 + x^36 + x^35 + x^34 "
        "+ x^33 + x^32 + x^31 - x^28 - x^26 - x^24 - x^22 - x^20 + x^17 + x^16 + x^15 "
        "+ x^14 + x^13 + x^12 - x^9 - x^8 - 2*x^7 - x^6 - x^5 + x^2 + x + 1)",
    ),
    # Chapter 5, sums
    ("ch. 5", "S SUM(n^3,n,1,k)", "k^2*(k + 1)^2/4"),
    ("ch. 5", "S SUM(1/3^n,n,1,k)", "1/2 - 3^(-k)/2"),
    ("p. 64", "SET PrecisionDigits 6; X SUM(1/n,n,2,1000)", "6.48547"),
    # The book prints 6.48547086566; the sum is 6.4854708605503...
    ("p. 64", "SET PrecisionDigits 12; X SUM(1/n,n,2,1000)", "6.48547086055"),
    (
        "p. 65",
        "S SUM(n^7,n,1,k)",
        "k^2*(k + 1)^2*(3*k^4 + 6*k^3 - k^2 - 4*k + 2)/24",
    ),
    ("p. 65", "E SUM(n^7,n,1,k)", "k^8/8 + k^7/2 + 7*k^6/12 - 7*k^4/24 + k^2/12"),
    # Chapter 6, equations and systems
    ("p. 67", "S SUBST(127x-315+211-36x+2x=600+5x,x,8)", "true"),
    ("p. 67", "S 127x-315+211-36x+2x=600+5x", "93*x - 104 = 5*x + 600"),
    ("p. 71", "L 7x+22-6x+3-5236=-13x+889+64x | x", ["x = -122"]),
    ("p. 71", "L [x+y=27,2x+2y=54] | x,y", ["x = @1 AND y = 27 - @1"]),
    (
        "p. 72",
        "L [2x+3y+5z=11,11x-13y+17z=-1,x+y+z=23] | x,y,z",
        ["x = 1168/39 AND y = 92/13 AND z = -547/39"],
    ),
    (
        "p. 72",
        "L [ax+by=c,dx+ey=f] | x,y",
        ["x = (c*e - b*f)/(a*e - b*d) AND y = (a*f - c*d)/(a*e - b*d)"],
    ),
    # Chapter 7, iteration
    ("ch. 7", "S 5x-6+(x^2-5x+6=0)", "x^2 = 5*x - 6"),
    ("ch. 7", "E (x^2=5x-6)/x", "x = 5 - 6/x"),
    (
        "p. 76",
        "SET PrecisionDigits 6; "
        "X SUBST(5-6/(5-6/(5-6/(5-6/(5-6/(5-6/(5-6/(5-6/x))))))),x,35)",
        "3.03932",
    ),
    (
        "p. 78",
        "L ax^2+bx+c=0 | x",
        ["x = -(SQRT(b^2 - 4*a*c) + b)/(2*a)", "x = (SQRT(b^2 - 4*a*c) - b)/(2*a)"],
    ),
    (
        "p. 78",
        "SET PrecisionDigits 6; X iterates(5-6/x,x,1.8,6)",
        "[1.8, 1.66666, 1.4, 0.714285, -3.4, 6.76470, 4.11304]",
    ),
    ("ch. 7", "SET PrecisionDigits 6; X iterate(5-6/x,x,1.8)", "3.00000"),
    # Chapter 8, complex numbers
    (
        "ch. 8",
        "S [#i^3,#i^4,#i^10,#i^17,#i^100,#i^101,#i^99,#i^(-1),#i^(-2),#i^(-3)]",
        "[-#i, 1, -1, #i, 1, #i, -#i, -#i, -1, #i]",
    ),
    (
        "ch. 8",
        "S [re((1+#i)^n),im((1+#i)^n)]",
        "[2^(n/2)*COS(pi*n/4), 2^(n/2)*SIN(pi*n/4)]",
    ),
    # Glynn writes the COSH factor as (#e^x + #e^(-x))/2.
    ("p. 86", "S re(sin(x+x#i))", "COSH(x)*SIN(x)"),
    # Chapter 9, trigonometry in degrees
    (
        "p. 89",
        "S [sin(90deg),sin(270deg),cos(180deg),sin(120deg),sin(-30deg),cos(-30deg)]",
        "[1, -1, -1, SQRT(3)/2, -1/2, SQRT(3)/2]",
    ),
    (
        "p. 90",
        "S [cos(150deg),cos(300deg),cos(780deg),sin(150deg),sin(-60deg)]",
        "[-SQRT(3)/2, 1/2, 1/2, 1/2, -SQRT(3)/2]",
    ),
    ("p. 92", "S sin((30deg)+(60deg))=sin(30deg)+sin(60deg)", "1 = SQRT(3)/2 + 1/2"),
    (
        "ch. 9",
        "S [sin(15deg),sin(18deg),sin(36deg)]",
        "[SQRT(6)/4 - SQRT(2)/4, SQRT(5)/4 - 1/4, SQRT(2)*SQRT(5 - SQRT(5))/4]",
    ),
    (
        "p. 108",
        "L sin(2xdeg)=cos(xdeg) | x",
        # The book's -90, 30, 90 and 150 are the members of these in one turn.
        ["x = 120*@n1 + 30", "x = 360*@n1 + 90"],
    ),
    (
        "p. 96",
        "SET Trigonometry Expand; SET Trigpower Sines; S sin(x+30deg)",
        "COS(x)/2 + SQRT(3)*SIN(x)/2",
    ),
    # Chapter 11, Taylor polynomials and trigonometric equations
    ("p. 101", "S TAYLOR(tanx,x,0,7)", "17*x^7/315 + 2*x^5/15 + x^3/3 + x"),
    # The book's Derive 2 answers the vector [-7*pi/6, pi/6, 5*pi/6], the members of
    # these families that Derive 6.10 lists too, as a disjunction.
    ("p. 106", "S solve(sinx=1/2,x)", "x = 2*pi*@n1 + pi/6 OR x = 2*pi*@n1 + 5*pi/6"),
    (
        "ch. 11",
        "L (sin(x))^2=1/4 | x",
        # Those of `SIN(x) = 1/2` and `SIN(x) = -1/2`, of which Derive 6.10 lists three
        # members each, make two families of a half turn.
        ["x = pi*@n1 - pi/6", "x = pi*@n1 + pi/6"],
    ),
    (
        "ch. 11",
        "L sin(x^2)=1/2 | x",
        [
            "x = -SQRT(30)*SQRT(pi)/6",
            "x = -SQRT(6)*SQRT(pi)/6",
            "x = SQRT(6)*SQRT(pi)/6",
            "x = SQRT(30)*SQRT(pi)/6",
        ],
    ),
    # The book gives 15 and 75; Derive 6.10 lists the third member of `SIN(u) = 1/2`,
    # `-7*pi/6`, as well.
    ("p. 108", "L sin(2xdeg)=1/2 | x", ["x = 180*@n1 + 15", "x = 180*@n1 + 75"]),
    # Chapter 12, declarations
    (
        "p. 110",
        "x :epsilon Real (-inf, 0); S [abs x, abs(x^3), abs(x^4)]",
        "[-x, -x^3, x^4]",
    ),
    ("p. 111", "L -2x<12 | x", ["x > -6"]),
    ("p. 111", "L kx<12 | x", ["k*x < 12"]),
    ("p. 111", "k :epsilon Real (0, inf); L kx<12 | x", ["x < 12/k"]),
    ("p. 111", "k :epsilon Real (-inf, 0); L kx<12 | x", ["x > 12/k"]),
    ("p. 113", "S (ab)^2", "a^2*b^2"),
    (
        "p. 113",
        "SET InputMode Word; L force=mass*acceleration | mass",
        ["mass = force/acceleration"],
    ),
    ("p. 113", "S (-8)^(1/3)", "1 + SQRT(3)*#i"),
    ("p. 113", "SET Branch Real; S (-8)^(1/3)", "-2"),
    ("p. 114", "S INT(x^n,x)", "(x^(n + 1) - 1)/(n + 1)"),
    ("p. 114", "S LIM((x^(n+1)-1)/(n+1),n,-1)", "LN(x)"),
    # Chapter 14, slopes and areas
    (
        "p. 125",
        "line(g,h,i,j):=(h-j)/(g-i)x+h-(h-j)/(g-i)g; S line(0.8,0.6,0,1)",
        "1 - x/2",
    ),
    ("p. 126", "S LIM((sqrt(1-x^2)-0.6)/(x-0.8),x,0.8)", "-4/3"),
    ("ch. 14", "S INT(sinx,x,pi,0)", "-2"),
    ("p. 128", "S INT(x^b,x,0,1)", "IF(b > -1, 1/(b + 1), inf)"),
    ("p. 128", "b :epsilon Real (0, inf); S INT(x^b,x,0,1)", "1/(b + 1)"),
    ("ch. 14", "S INT(1/x^b,x,1,inf)", "IF(b > 1, 1/(b - 1), inf)"),
    ("ch. 14", "b :epsilon Real (1, inf); S INT(1/x^b,x,1,inf)", "1/(b - 1)"),
    # Chapter 16, more calculus and matrices
    (
        "p. 139",
        "f(x):=ax^2+bx+c; S vector([x,f(x),f(x+1)-f(x),f(x+2)-2f(x+1)+f(x)],x,3)",
        "[[1, a + b + c, 3*a + b, 2*a], [2, 4*a + 2*b + c, 5*a + b, 2*a], "
        "[3, 9*a + 3*b + c, 7*a + b, 2*a]]",
    ),
    # The book shows its Derive answering -2, as an example of a wrong answer.
    ("p. 140", "S int(1/x^2,x,-1,1)", "inf"),
    ("ch. 16", "SET Branch Real; S int(1/(x-1)^(2/3),x,0,3)", "3*2^(1/3) + 3"),
    ("p. 141", "m:=[[0,-1],[1,0]]; v:=[2x,x]; S m^3.v", "[x, -2*x]"),
    ("p. 142", "S EIGENVALUES([[1,-4],[-1,1]])", "[-1, 3]"),
    (
        "p. 142",
        "g(x):=3.7x(1-x); S g(g(x))",
        "1369*x*(1 - x)*(37*x^2 - 37*x + 10)/1000",
    ),
    # Appendix A, the function list
    ("App. A", "S [PERM(5,2),COMB(5,2),GAMMA(5)]", "[20, 10, 24]"),
    (
        "App. A",
        "S [AVERAGE(1,2,3,4), VAR(1,2,3,4), STDEV(1,2,3,4)]",
        "[5/2, 5/3, SQRT(15)/3]",
    ),
    ("App. A", "S FIT([x,a*x+b],[[1,2],[2,3],[3,5]])", "3*x/2 + 1/3"),
    ("App. A", "S ERF(1,2)", "ERF(2) - ERF(1)"),
    (
        "App. A",
        "S [PVAL(0.1,2,100,0,0), FVAL(0.1,2,100,0,0), PMT(0.1,2,100,0,0)]",
        "[-21000/121, -210, -1210/21]",
    ),
    ("App. A", "S SUM(n,n)", "n^2/2 - n/2"),
    ("App. A", "S PRODUCT(n,n)", "(n - 1)!"),
    ("App. A", "S CHARPOLY([[1,2],[3,4]],x)", "x^2 - 5*x - 2"),
    ("App. A", "S GRAD(x^2*y*z)", "[2*x*y*z, x^2*z, x^2*y]"),
    ("App. A", "S DIV([x^2,y^2,z^2])", "2*x + 2*y + 2*z"),
    # The book's Derive lists 1 before 0; in an interval this program lists the
    # solutions along the real line.
    ("App. A", "S SOLVE(x^3=x,x,0,2)", "x = 0 OR x = 1"),
]


@pytest.mark.parametrize("where, script, expected", EXPLORING_MATH)
async def test_exploring_math(where, script, expected):
    assert await shown(Session(), script) == expected
