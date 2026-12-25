"""Small calculations from Derive 6 worksheets in the Derive User Group newsletters.

Each case names the issue, file and original input number. Keep only the
state the calculation needs, in Derive's display notation. U+E7C0 through
U+E7C2 denote e, i and pi, and U+E7C4 denotes gamma. Split off inline answers
(User=Simp(User)) so the engine gets just the original input. `Sheet` supplies
the binary envelope.

Prefer interactions absent from the individual function tests, with a cheap
calculation and an answer independent of solution order or arbitrary constants.
"""

import re
from decimal import Decimal

import pytest
from dfwsheet import Sheet

from rederive.model.session import Session


def case(source, *state, query, answer, approximate=False, digits=None):
    """Choose the command independently of the tolerance. Simplify can
    print decimals too, and Approximate can return an exact string."""
    return pytest.param(list(state), query, answer, approximate, digits, id=source)


CASES = [
    # Find the entire row at the mode, comparing probabilities before
    # rounding them for display. Two SUBs select a column of the table.
    case(
        "10/kozubik.dfw#15",
        "Notation:=Decimal",
        "NotationDigits:=10",
        query=(
            "SELECT(v SUB 2=MAX((TABLE(BINOMIAL_DENSITY(x,21,1/6),x,1,21,1))"
            " SUB  SUB 2),v,TABLE(BINOMIAL_DENSITY(x,21,1/6),x,1,21,1))"
        ),
        answer="[[3, 0.2312786059]]",
        digits=10,
    ),
    # Pass y as the variable of successive limits. The x in the
    # expressions must remain free despite the parameter named x.
    case(
        "12/nested.dfw#5",
        "nested(funcs, x0, x, f_):=PROG(LOOP(IF(DIM(funcs) = 0, exit), "
        "f_ ≔ FIRST(funcs), x0 ≔ LIM(f_, x, x0), funcs ≔ REST(funcs)), x0)",
        query="nested([COS(y),x*y^2,#e^(x*y)],pi,y)",
        answer="#e^(x^2)",
    ),
    case(
        "13/lhopital_new.dfw#4",
        "L(n, d, x, a):=IF(LIM(n, x, a) = 0 ∧ LIM(d, x, a) = 0, "
        "L(∂(n, x), ∂(d, x), x, a), LIM(n, x, a)/LIM(d, x, a), "
        "LIM(n, x, a)/LIM(d, x, a))",
        query="L(SIN(x),SINH(x),x,0)",
        answer="1",
    ),
    # Build the cyclotomic polynomial from the primitive roots.
    case(
        "15/titbits3.dfw#13",
        query="APPROX(EXPAND(PRODUCT(x-EXP(2*pi*#i*k/12),k,SELECT(GCD(k,12)=1,k,1,12))))",
        answer="x^4 - x^2 + 1",
    ),
    case(
        "20/fuster_ode2_new.dfw#17",
        "y_(x):=x·\ue7c0^(- 2·k)/4 - x^2·\ue7c0^(-k)/4 + c",
        query="y_'(x)-(y_''(x)*x+y_''(x)^2)",
        answer="0",
    ),
    # Apply the substitution technique from #10 to the answer of #6 to
    # avoid depending on term order. Along (2+t, 3-t) the coefficient of
    # t^2 in 4*x^3*y^2 is -40.
    case(
        "56/TotalDifferential.dfw#6",
        "TotalDifferential(u, n ≔ 1, list, difvar, dz, z_):=PROG("
        'z_ ≔ APPEND("d", IF(n > 1, n, ""), STRING(LHS(u))), '
        'list ≔ VARIABLES(RHS(u)), difvar ≔ VECTOR(APPEND("d", STRING(list↓i)), '
        "i, DIM(list)), VariableOrder ≔ APPEND([x, y, z], difvar), "
        "dz ≔ GRAD(RHS(u), list)·difvar, LOOP(IF(n = 1, exit), "
        "dz ≔ GRAD(dz, list)·difvar, n :- 1), z_ = EXPAND(dz, Trivial))",
        query='SUBST(TotalDifferential(z=4*x^3*y^2,2),[x,y,"dx","dy"],[2,3,1,-1])',
        answer='"d2z" = -80',
    ),
    case(
        "60/ROSETTE.DFW#38",
        query="SUBST((x^2+y^2)^3=r^2*x^2*y^2,[x,y],[t-t^3/r^2,t^2*SQRT(r^2-t^2)/r^2])",
        answer="true",
    ),
    # Dependent bounds on the inner sums give the three rows weights 1:5:5.
    case(
        "82/david_general.dfw#6",
        "seqlim(ini, coeffs, d, den):=PROG(d ≔ DIM(ini), "
        "coeffs ≔ APPEND(coeffs, [1 - ∑(coeffs)]), den ≔ ∑(∑(coeffs↓k, k, 1, l), "
        "l, 1, d), ∑(ini↓i·∑(coeffs↓l, l, 1, i)/den, i, 1, d))",
        query="seqlim([[34,73],[5,3],[100,-36]],[0.2,0.8])",
        answer="[559/11, -92/11]",
    ),
    # Derangement numbers. The program writes k inside a VECTOR over k.
    case(
        "88/Tydeman_Recursion2Iteration.dfw#2",
        "g(n, p):=IF(n = 0, p, PROG(k ≔ 1, m ≔ [0, 1; 1, 1], "
        "LOOP(k ≔ k + 1, IF(k > n, RETURN (m·[p; p - 1])↓1↓1), "
        "m ≔ [0, 1; k, k]·m)))",
        query="VECTOR(g(k,1),k,0,10)",
        answer="[1, 0, 1, 2, 9, 44, 265, 1854, 14833, 133496, 1334961]",
    ),
    # The worksheet defines its Fresnel functions through complex ERF.
    case(
        "90/Clothoids.dfw#22",
        "FRESNEL_C(z):=1/4·((1 + \ue7c1)·ERF(√\ue7c2·z·(1 - \ue7c1)/2) + "
        "(1 - \ue7c1)·ERF(√\ue7c2·z·(1 + \ue7c1)/2))",
        "FRESNEL_S(z):=1/4·((1 + \ue7c1)·ERF(√\ue7c2·z·(1 + \ue7c1)/2) + "
        "(1 - \ue7c1)·ERF(√\ue7c2·z·(1 - \ue7c1)/2))",
        query="DIF([FRESNEL_C(z),FRESNEL_S(z)],z)",
        answer="[COS(pi*z^2/2), SIN(pi*z^2/2)]",
    ),
    # Reverse the digits of k in base two and read them after the point.
    case(
        "91/quasi_mc.dfw#3",
        'conv(x, b, r):=PROG(r ≔ "", LOOP(IF(x < b, RETURN APPEND('
        "IF(MOD(x, b) < 10, STRING(MOD(x, b)), CODES_TO_NAME(55 + MOD(x, b))), r)), "
        "r ≔ APPEND(IF(MOD(x, b) < 10, STRING(MOD(x, b)), "
        "CODES_TO_NAME(55 + MOD(x, b))), r), x ≔ FLOOR(x, b)))",
        "corput(x, b ≔ 2, r, y):=PROG(y ≔ REVERSE(conv(x, b)), "
        "y ≔ ∑(VECTOR(((NAME_TO_CODES(y))↓j - 48)·b^(-j), j, DIM(y))))",
        query="VECTOR(corput(k),k,10)",
        answer="[1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, 1/16, 9/16, 5/16]",
    ),
    # The stored implication becomes decidable only inside SELECT.
    case(
        "92/nueff.dfw#28",
        'ford5:=¬ v↓2 = "schwarz" ∧ ¬ v↓3 = "gelb" → v↓1 = "blau" ∨ v↓1 = "gruen"',
        'rest:=["gelb", "blau", "gruen", "schwarz"; "gelb", "schwarz", "gruen", '
        '"blau"; "schwarz", "blau", "gruen", "gelb"; "schwarz", "gelb", "blau", '
        '"gruen"; "schwarz", "gelb", "gruen", "blau"]',
        query="SELECT(ford5,v,rest)",
        answer='[["gelb", "schwarz", "gruen", "blau"]]',
    ),
    case(
        "93/Tribonacci.dfw#7",
        "S(T0, T1, T2, p, q, r, n):=(ITERATES([w↓2, w↓3, p·w↓1 + q·w↓2 + r·w↓3], "
        "w, [T0, T1, T2], n))↓↓1",
        "T(T0, T1, T2, p, q, r, n):=(S(T0, T1, T2, p, q, r, n))↓(n + 1)",
        query="T(1,1,2,24,-26,9,13)",
        answer="94314676",
    ),
    case(
        "102/DGL_System.dfw#22",
        "gensol:=[2·a·\ue7c0^t/3 + b·\ue7c0^(- 2·t)/3 - 9/2, "
        "- a·\ue7c0^t + \ue7c0^(-t)/2 - b·\ue7c0^(- 2·t) + 15/2]",
        query="SOLUTIONS(SUBST(gensol,t,0)=[2,1],[a,b])",
        answer="[[25/2, -11/2]]",
    ),
    # Two closed forms agree since (√2 + 1)^4 = 17 + 12·√2.
    case(
        "108/Glockenspiel.dfw#83",
        "T(n):=(√2 - 1)^(4·n)·(3/4 - √2/2) + (√2 + 1)^(4·n)·(√2/2 + 3/4) - 3/2",
        "a_(n):=(-6 + (3 - 2·√2)·(17 + 12·√2)^(-n) + (3 + 2·√2)·(17 + 12·√2)^n)/4",
        query="(T(n)-a_(n))*(SQRT(2)+1)^(+4*n)",
        answer="0",
    ),
    case(
        "108/Reuleaux.dfw#75",
        query="(x=-SQRT(3)*SQRT(a^2-t^2)/2-t/2)+(y=SQRT(a^2-t^2)/2+SQRT(3)*t/2)*SQRT(3)",
        answer="x + SQRT(3)*y = t",
    ),
    case(
        "119/Affine_Mappings.dfw#52",
        "sq:=[0, 0; 1, 0; 1, 1; 0, 1; 0, 0]",
        query="VECTOR(v_-[u,v],v_,sq)`",
        answer="[[-u, 1 - u, 1 - u, -u, -u], [-v, -v, 1 - v, 1 - v, -v]]",
    ),
    case(
        "126/Cello_gen.dfw#3",
        "f(x):=- x^4 + a·x^3 + b·x^2 + c·x + d",
        "f_(x):=- 4·x^3 + 3·a·x^2 + 2·b·x + c",
        query="(SOLUTIONS([f(-1)=0.4,f(1)=0.8,f_(-1)=0.2,f_(1)=0.2],[a,b,c,d])) SUB 1",
        answer="[0, 2, 1/5, -2/5]",
    ),
    # Only the two radii R and ρ are given. The equation must retain r.
    case(
        "131/Hemme_2.dfw#23",
        "CaseMode:=Sensitive",
        query=(
            "SUBST(r=R*(2*ρ^(3/2)*SQRT(R+2*ρ)+R^2+R*ρ-2*ρ^2)"
            "/(2*(R^2+2*R*ρ+ρ^2)),[R,ρ],[18,9])"
        ),
        answer="r = 8",
    ),
    # Calculus, complex variables and polynomial operations.
    case(
        "07/MACKIE_V6.dfw#19",
        query="LIM(b=α*p*#e^(-p*t-q*t)*(#e^(p*t)-#e^(q*t))/(p-q),q,p)",
        answer="b = p*t*alpha*#e^(-p*t)",
    ),
    case(
        "09/HORB1.dfw#18",
        "HERMITE_H(n, x):=(-1)^n·\ue7c0^x^2·∂(\ue7c0^(- x^2), x, n)",
        "herm(n):=ELEMENT(ITERATE([ELEMENT(w, 2), 2·x·ELEMENT(w, 2) - "
        "2·(ELEMENT(w, 3) + 1)·ELEMENT(w, 1), ELEMENT(w, 3) + 1], "
        "w, [1, 2·x, 0], n), 1)",
        query="VECTOR(herm(k),k,0,10)-VECTOR(HERMITE_H(k),k,0,10)",
        answer="[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]",
    ),
    case(
        "10/horbatsch.dfw#6",
        "cv(z):=[RE(z), IM(z)]",
        "zv(r, th):=r·\ue7c0^(\ue7c1·th)",
        query="cv(zv(0.5,t))",
        answer="[COS(t)/2, SIN(t)/2]",
    ),
    case(
        "12/strophoide.dfw#23",
        "Trigonometry:=Collect",
        query="(2*r*COS(φ)^2-r)/COS(φ)",
        answer="r*COS(2*phi)/COS(phi)",
    ),
    case(
        "28/VIVIANI/VIVPROJ.dfw#41",
        query="SUBST([2*SQRT(2)*SQRT(1-COS(t)),-2*SQRT(2)*SQRT(1-COS(t))],t,2*t)",
        answer="[4*ABS(SIN(t)), -4*ABS(SIN(t))]",
    ),
    case(
        "21/red_func.dfw#30",
        "RED(u, v):=ITERATE(RHS(v)·QUOTIENT(u_, LHS(v)) + REMAINDER(u_, LHS(v)), "
        "u_, u)",
        "u_new:=2·b^2 + b·(2·c - 6) + 2·c^2 - 6·c",
        "x_new:=2·b^4 + b^3·(4·c - 12) + b^2·(6·c^2 - 36·c + 54) + b·(4·c^3 - "
        "36·c^2 + 108·c - 108) + 2·c^4 - 12·c^3 + 54·c^2 - 108·c + 81",
        query="RED(x_new,u_new=0)",
        answer="12*c^3 - 36*c^2 + 81",
    ),
    case(
        "65/titbits33.dfw#2",
        "POLY_COEFF(u, x, n):=SUBST(QUOTIENT(u, x^n, x), x, 0)",
        "prob0(n, k, n_ ≔ 0, r_ ≔ 1, s_ ≔ 0, t_):=PROG(t_ ≔ ∑(x^k_/k_, k_, 1, k), "
        "LOOP(s_ :+ POLY_COEFF(r_, x, n), n_ :+ 1, IF(n_ > n, RETURN s_), r_ ≔ "
        "REMAINDER(r_·t_, x^(n + 1))/n_))",
        query="TABLE(prob0(4,k),k,1,4)`",
        answer="[[1, 2, 3, 4], [1/24, 5/12, 3/4, 1]]",
    ),
    case(
        "65/polypowers.dfw#12",
        "maxterm1(u, n, x, c_, v_):=PROG(v_ ≔ TERMS(EXPAND(u^n), x), c_ ≔ "
        "SUBST(v_, x, 1), v_↓POSITION(MAX(c_), c_))",
        query="maxterm1(x^100+4*x^3+3*x^2+2*x+1,5)",
        answer="17203*x^10",
    ),
    case(
        "90/Clothoids.dfw#9",
        "KLOTHOIDE_KOMPLEX(a, s):=(√\ue7c2·a/2 + √\ue7c2·\ue7c1·a/2)·ERF(s·(1 - "
        "\ue7c1)/(2·a))",
        "a:epsilon Real (0, ∞)",
        query="LIM([RE(KLOTHOIDE_KOMPLEX(a,s)),IM(KLOTHOIDE_KOMPLEX(a,s))],s,inf)",
        answer="[SQRT(pi)*a/2, SQRT(pi)*a/2]",
    ),
    case(
        "113/Simple pendulum.dfw#4",
        "newder(f, a, ξ):=SUBST(∂(SUBST(f, a, ξ), ξ), ξ, a)",
        "θ(t):=",
        "La:=g·l·m·COS(θ(t)) + l^2·m·θ'(t)^2/2",
        query="DIF(newder(La,θ'(t)),t)=newder(La,θ(t))",
        answer="l^2*m*θ''(t) = -g*l*m*SIN(θ(t))",
    ),
    case(
        "120/mtaylor.dfw#24",
        "pd(f, vs, mx, invs, i, d):=PROG(i ≔ 1, d ≔ f, LOOP(IF(i > DIM(mx), exit), "
        "d ≔ ∂(d, vs↓(mx↓[i])), i :+ 1), SUBST(d, vs, invs))",
        query="pd(4*x^3*y^2*z^2+3*y^2*x+z*y^3,[x,y,z],[1,2,3],[1,1,1])",
        answer="48",
    ),
    case(
        "124/beta_distr.dfw#11",
        "EULER_BETA(z, w):=\ue7c4(z)·\ue7c4(w)/\ue7c4(z + w)",
        "b_pdf(p, q, x, a ≔ 0, b ≔ 1):=IF(a ≤ x ≤ b, 1/EULER_BETA(p, q)·(x - "
        "a)^(p - 1)·(b - x)^(q - 1)/(b - a)^(p + q - 1), 0)",
        query="INT(b_pdf(2,5,x,2,8),x,2,8)",
        answer="1",
    ),
    case(
        "125/ode_3_9_2.dfw#4",
        "x(t):=\ue7c0^(- t/8)·(a·COS(√127/8·t) + b·SIN(√127/8·t))",
        query="SOLVE([x(0)=0,x'(0)=2],[a,b])",
        answer="[a = 0 AND b = 16*SQRT(127)/127]",
    ),
    case(
        "133/Dual Surfaces.dfw#3",
        "tf_expl(f):=SUBST(GRAD(f - z), [x, y], [u, v])·([x, y, z] - SUBST([x, y, "
        "f], [x, y], [u, v])) = 0",
        "f1:=x^2 + y^3",
        query="tf_expl(f1)",
        answer="2*u*x + 3*v^2*y - z - u^2 - 2*v^3 = 0",
    ),
    # Programs operating on vectors, matrices, sets and strings.
    case(
        "19/BEZIER.dfw#27",
        "RB(p, t, a):=ITERATE(VECTOR((1 - t)·x↓j + t·x↓(j + 1), j, DIM(x) - 1), "
        "x, p, a)",
        "p1:=[1, 1; 3/2, 0; 4, 1]",
        query="[RB(p1,0.6,0),RB(p1,0.6,1),RB(p1,0.6,2)]",
        answer=(
            "[[[1, 1], [3/2, 0], [4, 1]], [[13/10, 2/5], [3, 3/5]], [[58/25, 13/25]]]"
        ),
    ),
    case(
        "21/set.dfw#10",
        'subset?(u, v):=IF(u ∩ v = u, "true", "false", "false")',
        "s4:={2, 5, 10}",
        "u:={0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}",
        query="subset?(s4,u)",
        answer='"true"',
    ),
    case(
        "39/vectset.dfw#2",
        "b:=[1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9]",
        query="VECTOR(IF(b SUB (i+1)/=b SUB i,b SUB i),i,1,DIMENSION(b)-1)",
        answer="[?, 1, ?, ?, 2, ?, ?, 3, ?, 4, ?, ?, ?, 5, ?, 6, 7, 8]",
    ),
    case(
        "54/rule90dnl.dfw#2",
        "binar(n, n_, i_, j_):=PROG(OutputBase ≔ 2, n_ ≔ STRING(n), OutputBase ≔ "
        "10, i_ ≔ 1, j_ ≔ 8 - DIM(n_), LOOP(IF(i_ > j_, RETURN "
        'VECTOR(k_ - 48, k_, NAME_TO_CODES(n_))), n_ ≔ APPEND("0", n_), i_ :+ 1))',
        query="[binar(30),binar(110),binar(90)]",
        answer=(
            "[[0, 0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 0, 1, 1, 1, 0], "
            "[0, 1, 0, 1, 1, 0, 1, 0]]"
        ),
    ),
    case(
        "78/titbits38.dfw#7",
        'bin(n, k ≔ -1, s_ ≔ ""):=LOOP(IF(k = 0, RETURN s_), s_ ≔ APPEND('
        'IF(MOD(n, 2) = 0, "0", "1"), s_), n ≔ FLOOR(n, 2), '
        "IF(n = 0 ∧ k < 0, RETURN s_), k :- 1)",
        query="S:=MAP_LIST(bin(n,3),n,0,7)",
        answer='S := ["000", "001", "010", "011", "100", "101", "110", "111"]',
    ),
    case(
        "88/setif.dfw#5",
        "vari(n, f):=∑(n↓i^2·f↓i, i, 1, DIM(n))/∑(f) - (n·f/∑(f))^2",
        "freq:=[5, 18, 42, 27, 8]",
        "numbs:=[61, 64, 67, 70, 73]",
        query="vari(numbs,freq)",
        answer="3411/400",
    ),
    case(
        "101/StP_new.dfw#25",
        "Isect(g1, g2, p, q):=SUBST(g1, p, FIRST(FIRST(SOLUTIONS(g1 = g2, [p, q]))))",
        "l(U, V, s):=U + s·(V - U)",
        "A:=[-2, 1]",
        "B:=[3, 1]",
        "C:=[8, 6]",
        "D:=[3, 11]",
        query="(E:=Isect(l(A,D,p),l(B,C,q)))",
        answer="E := [-7, -9]",
    ),
    case(
        "112/DiceSum.dfw#57",
        "NoDuplicate(v):=PROG(w ≔ SORT(v), d ≔ DIM(w), j ≔ 1, p ≔ w↓1, i ≔ 2, "
        "LOOP(IF(i > d, exit), q ≔ w↓i, IF(p ≠ q, PROG(j ≔ j + 1, w↓j ≔ q, "
        "p ≔ q)), i ≔ i + 1), RETURN REST(w, j - d))",
        query="NoDuplicate([5,2,2,5,2])",
        answer="[2, 5]",
    ),
    case(
        "112/ThreeD_new.dfw#43",
        "NV(rU, rV, rW):=CROSS(rV - rU, rW - rU)",
        "NV0(rU, rV, rW):=NV(rU, rV, rW)/GCD((NV(rU, rV, rW))↓1, (NV(rU, rV, "
        "rW))↓2, (NV(rU, rV, rW))↓3)",
        "g_Uv(rU, v):=rU + p·v",
        "ge:=[-1, -1, -2]",
        "rA:=[2, -9, -2]",
        "rB:=[8, 0, 1]",
        "rD:=[-6, -3, 0]",
        "rP:=[1, 1, 8]",
        query="RHS(SOLVE(NV0(rA,rB,rD)*g_Uv(rP,ge)=NV0(rA,rB,rD)*rA,p))",
        answer="4",
    ),
    case(
        "127/sparse.dfw#52",
        "todense_coo(m, mat, r, c):=PROG(r ≔ m↓1↓1, c ≔ m↓1↓2, mat ≔ "
        "VECTOR(VECTOR(0, i, c), j, r), m ≔ REST(m), LOOP(IF(DIM(m) = 0, exit), "
        "r ≔ FIRST(m), IF(r↓3 ≠ 0, mat↓(r↓1 + 1)↓(r↓2 + 1) ≔ r↓3), "
        "m ≔ REST(m)), mat)",
        query=(
            "todense_coo([[7,5,0],[0,0,0],[0,0,8],[0,2,1],[0,4,-1],[1,1,8],[1,2,2],"
            "[2,2,3],[4,0,-2],[4,2,4],[4,3,8],[4,4,-2],[5,2,5],[5,4,8],[6,2,6]])"
        ),
        answer=(
            "[[8, 0, 1, 0, -1], [0, 8, 2, 0, 0], [0, 0, 3, 0, 0], [0, 0, 0, 0, 0], "
            "[-2, 0, 4, 8, -2], [0, 0, 5, 0, 8], [0, 0, 6, 0, 0]]"
        ),
    ),
    # The same function sees a rational in Simplify and a decimal in Approximate.
    case(
        "58/engel.dfw#2",
        "ZahlInWort(n):=STRING(n)",
        query="ZahlInWort(3.14159)",
        answer='["/", 314159, 100000]',
    ),
    case(
        "58/engel.dfw#4",
        "ZahlInWort(n):=STRING(n)",
        query="ZahlInWort(3.14159)",
        answer='"3.14159"',
        approximate=True,
    ),
    # Numerical calculations at different working and display precisions.
    case(
        "15/PI_Ramanujan.dfw#4",
        "p(m):=(-1)^m·(1123 + 21460·m)·∏(2·k - 1, k, 1, m)·∏(2·k - 1, k, 1, "
        "2·m)/(882^(2·m + 1)·32^m·m!^3)",
        "p_(n):=4/∑(p(m), m, 0, n)",
        "PrecisionDigits:=40",
        query="p_(5)",
        answer="3.141592653589793238462643383279502897644",
        approximate=True,
        digits=40,
    ),
    case(
        "17/pol2rec.dfw#3",
        "REC2POL(M):=VECTOR(VECTOR([ABS(ELEMENT(M, i, j)), "
        "180/\ue7c2·PHASE(ELEMENT(M, i, j))], j, DIM(ELEMENT(M, 1))), i, DIM(M))",
        "m1:=[4 + 3·\ue7c1; 1 - 8·\ue7c1; 7 + 3·\ue7c1]",
        query="REC2POL(m1)",
        answer=(
            "[[[5, 36.86989764]], [[8.062257748, -82.87498365]], [[7.615773105, "
            "23.19859051]]]"
        ),
        approximate=True,
        digits=10,
    ),
    case(
        "22/wunderling2.dfw#6",
        "NotationDigits:=6",
        query="QUOTIENT(z^4+5*z^3-3*z^2+15*z-7,z-0.4783)",
        answer="z^3 + 5.4783*z^2 - 0.379729*z + 14.8183",
        approximate=True,
        digits=6,
    ),
    case(
        "57/FRACTAL.DFW#6",
        query=(
            "IF(ITERATE(IF(ABS([x,y])<2,[x^2-y^2,2*x*y+1],[-2,-2]),[x,y],"
            "[0,0.2],20)=[-2,-2],[-2,-2],[0,0.2])"
        ),
        answer="[-2, -2]",
        approximate=True,
    ),
    case(
        "63/genreg.dfw#5",
        "test:=[1.36, 3.65; 2.14, 2.65; 2.76, -0.2; 4.4, -2.12; 4.99, -1.96; "
        "5.85, 0.49; 6.89, 3.44; 8.25, 2.88; 8.5, 0.97; 10.09, -2.11]",
        "NotationDigits:=6",
        query="FIT([x,a+b*SIN(x)+c*COS(x)],test)",
        answer="1.47185*COS(x) + 2.74818*SIN(x) + 0.544245",
        approximate=True,
        digits=6,
    ),
    case(
        "64/traffic.dfw#40",
        "tag0(t):=1000·\ue7c0^(- ((t - 8.45)/3.9)^2) + 900·\ue7c0^(- ((t - "
        "16.9)/3.1)^2)",
        "NotationDigits:=8",
        query="TABLE(tag0(t),t,[8.46,13.02,16.84])",
        answer="[[8.46, 1000.5367], [13.02, 441.21023], [16.84, 909.43706]]",
        approximate=True,
        digits=8,
    ),
    case(
        "73/ell_int.dfw#5",
        "ell_appr(a, b):=\ue7c2·(2·(FIRST(REVERSE(ITERATES([√(v↓1·v↓2), (v↓1 + "
        "v↓2)/2], v, [a, b]))))↓1)^(-1)",
        query="ell_appr(1,2)",
        answer="1.078257823",
        approximate=True,
        digits=10,
    ),
    case(
        "106/WEB.dfw#16",
        "last_k(r, x0, n, k):=VECTOR((ITERATES(r·x·(1 - x), x, x0, n))↓i, i, n - "
        "k + 1, n)",
        "Precision:=Approximate",
        "Notation:=Decimal",
        "NotationDigits:=4",
        query="last_k(3.5,0.75,100,10)",
        answer=(
            "[0.8749, 0.3828, 0.8269, 0.5008, 0.8749, 0.3828, 0.8269, 0.5008, "
            "0.8749, 0.3828]"
        ),
        approximate=True,
        digits=4,
    ),
    case(
        "110/Harvesting.dfw#3",
        "HDL(t):=1524/125 + 71/25·SIN(2·\ue7c2·500/182621·(t - 80))",
        query="SUM(HDL(t+0.5),t,60,79)",
        answer="234.1646987",
        approximate=True,
        digits=10,
    ),
    case(
        "110/poincare_110.dfw#39",
        "boxc2:=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192; "
        "1, 4, 14, 32, 98, 286, 617, 856, 952, 985, 988, 991, 993, 996]",
        "Precision:=Approximate",
        "Notation:=Scientific",
        "NotationDigits:=5",
        query=(
            "FIT([x,a*x+b],VECTOR([LOG(boxc2 SUB 1 SUB i),LOG(boxc2 SUB 2 SUB i)],"
            "i,6,12))"
        ),
        answer="0.24784*x + 5.2512",
        digits=5,
    ),
    case(
        "111/Beaudin_3.dfw#11",
        "ex1(n):=√((2·(1 - (-1)^n)/(n^2·\ue7c2))^2 + 0)/√(3^2·n^2 + (2 - n^2)^2)",
        "NotationDigits:=6",
        query="VECTOR(ex1(n),n,9)",
        answer=(
            "[0.402633, 0, 0.0124078, 0, 0.00185474, 0, 0.000504767, 0, 0.000188281]"
        ),
        approximate=True,
        digits=6,
    ),
    case(
        "124/beta2.dfw#9",
        "EULER_BETA(z, w):=\ue7c4(z)·\ue7c4(w)/\ue7c4(z + w)",
        "INCOMPLETE_BETA(x, z, w):=(x^z/z + (1 - (1 - x)^w)/w + ∫(t_^(z - 1)·"
        "((1 - t_)^(w - 1) - 1) - (1 - t_)^(w - 1), t_, 0, x))/EULER_BETA(z, w)",
        "PrecisionDigits:=20",
        query="INCOMPLETE_BETA(1.5+#i,1+#i,1)",
        answer="0.38390035848513992329 + 0.92481015229934462388*#i",
        approximate=True,
        digits=20,
    ),
    case(
        "129/shoot_simulation.dfw#15",
        "mt(k):=IF(k = 0, 0, IF(MOD(k, 2) = 0, mt(k/2), 1 - mt((k - 1)/2)))",
        "pa(p, ε, k):=IF(k = 0, p·(1 - p + ε), IF(round_(k) = [0, 1], "
        "pa(p, ε, k - 1) + (p·(p - ε) + (1 - p)^2)^k·p·(1 - p + ε), "
        "pa(p, ε, k - 1) + (p·(p - ε) + (1 - p)^2)^k·p·(1 - p)))",
        "round_(k):=[mt(2·k), mt(2·k + 1)]",
        "NotationDigits:=6",
        query="VECTOR(pa(0.75,0.05,k),k,1,8)",
        answer=(
            "[0.335156, 0.399873, 0.445498, 0.467835, 0.483583, 0.492835, 0.497365, "
            "0.500026]"
        ),
        approximate=True,
        digits=6,
    ),
    # In #8, its starts with [i]. Each pass appends a fresh row and then
    # mutates that row through i. The final saved definition starts with []
    # instead, losing the initial row and repeating the last one.
    case(
        "15/SCHEUER5.dfw#9",
        "r_mat:=[10, 20, 0, -10; 0, 20, -30, 0]",
        "e_mat:=[1, 1, 0, 0; 0, 1, -1, 0]",
        "i_vec:=[1, 1, 0, 1]",
        "lin_net(r,e,i,n,its,δ1,δ2,k):=PROG(its:=[i],k:=0,"
        "LOOP(i:=[i SUB 1,i SUB 2,i SUB 3,1],its:=APPEND(its,[i]),"
        "IF(k=n,RETURN(its SUB [1,...,n+1])),δ1:=-r SUB 1*i/(r SUB 1*e SUB 1),"
        "i SUB 1:=i SUB 1+δ1,i SUB 2:=i SUB 2+δ1,δ2:=-r SUB 2*i/(r SUB 2*e SUB 2),"
        "i SUB 2:=i SUB 2+δ2,i SUB 3:=i SUB 3-δ2,k:+1))",
        query="lin_net(r_mat,e_mat,i_vec,6)",
        answer=(
            "[[1, 1, 0, 1], [0.3333333333, 0.2, 0.1333333333, 1], "
            "[0.4222222222, 0.2533333333, 0.1688888888, 1], "
            "[0.4459259259, 0.2675555555, 0.1783703703, 1], "
            "[0.4522469135, 0.2713481481, 0.1808987654, 1], "
            "[0.4539325102, 0.2723595061, 0.1815730041, 1], "
            "[0.4543820027, 0.2726292016, 0.181752801, 1]]"
        ),
        approximate=True,
        digits=10,
    ),
    # Use the formulas from #76. By the time the worksheet was saved,
    # n had been assigned 2 and a1, b1 and c1 were constants.
    case(
        "23/lim_spec_rev.dfw#78",
        "[a1:=1/(pi/2+(2*n-1)*pi),b1:=1/(pi/2+2*pi*n),c1:=1/(pi/2+(2*n+1)*pi)]",
        "PrecisionDigits:=20",
        "NotationDigits:=6",
        query='APPEND([["n","a1","b1","c1"]],VECTOR([n,a1,b1,c1],n,2,7))',
        answer=(
            '[["n", "a1", "b1", "c1"], '
            "[2, 0.0909456, 0.0707355, 0.0578745], "
            "[3, 0.0578745, 0.0489707, 0.0424413], "
            "[4, 0.0424413, 0.0374482, 0.0335063], "
            "[5, 0.0335063, 0.0303152, 0.0276791], "
            "[6, 0.0276791, 0.0254647, 0.0235785], "
            "[7, 0.0235785, 0.0219524, 0.0205361]]"
        ),
        approximate=True,
        digits=6,
    ),
    # Use the parameters from #3. The final state has d = 0 from #13.
    case(
        "17/selfpoisoning_new.dfw#9",
        "F(x, y):=[x + z·(20000 - x) - a·x·y, y + c·x - d·y]",
        "TAB_PARSYS2(st_1, st_2, n):=[VECTOR(k, k, 0, n), ELEMENT(TAB_PH(st_1, "
        "st_2, n)`, 2)]`",
        "TAB_PH(st_1, st_2, n):=ITERATES(F(ELEMENT(v, 1), ELEMENT(v, 2)), v, "
        "[st_1, st_2], n)",
        "z:=0.3",
        "a:=0.001",
        "c:=0.01",
        "d:=0.1",
        query="(TAB_PARSYS2(5000,0,50)) SUB [48,...,51]",
        answer=(
            "[[47, 638.9606551], [48, 638.9654646], [49, 638.9693857], "
            "[50, 638.9725824]]"
        ),
        approximate=True,
        digits=10,
    ),
    # Cancellation spoils the first few entries in the saved table. Evaluate
    # the sin and cos terms at high precision for the reference values.
    case(
        "18/BESSEL_B_new.dfw#37",
        "NotationDigits:=6",
        query=(
            "[-541*COS(2)/32-495*SIN(2)/64,-65*COS(2)/16-59*SIN(2)/32,-11*COS(2)/8-"
            "9*SIN(2)/16,-3*COS(2)/4-SIN(2)/8,SIN(2)/4-COS(2)/2,SIN(2)/2]"
        ),
        answer="[0.00263517, 0.0140794, 0.0607221, 0.198448, 0.435398, 0.454649]",
        approximate=True,
        digits=6,
    ),
    # Derive saved zero. Rationalizing twice gives -2*x^(3/2) divided by
    # (x + sqrt(x^2-1)) * (sqrt(x-1) + sqrt(x+1) + 2*sqrt(x)).
    case(
        "69/Beaudin_solutions.dfw#55",
        "exp2(x):=x^(3/2)·(√(x - 1) + √(x + 1) - 2·√x)",
        query="exp2(10^6)",
        answer="-0.25",
        approximate=True,
        digits=10,
    ),
    # The saved 3.663211488 loses accuracy at the singular endpoint.
    # Reference value from the incomplete beta B_0.9(0.43, 0.12).
    case(
        "124/beta2.dfw#3",
        "PrecisionDigits:=20",
        query="INT(t^(-0.57)*(1-t)^(-0.88),t,0,0.9)",
        answer="3.6638146244822504490",
        approximate=True,
        digits=20,
    ),
]


@pytest.mark.parametrize(("state", "query", "answer", "approximate", "digits"), CASES)
async def test_a_worksheet_calculation(
    tmp_path, state, query, answer, approximate, digits
):
    sheet = Sheet(state=state).expression(query)
    session = Session()
    assert not session.load(sheet.write(tmp_path / "excerpt.dfw"))
    calculate = session.approx if approximate else session.simplify
    actual = (await calculate("#1")).text
    if digits is None:
        assert actual == answer
    else:
        # Allow one unit in the last displayed significant digit, even when
        # trailing zeros are suppressed. Keep signs, powers and shape exact.
        decimals = r"(\d+\.\d+)"
        got = re.split(decimals, actual)
        want = re.split(decimals, answer)
        assert got[::2] == want[::2]
        for x, y in zip(got[1::2], want[1::2], strict=True):
            expected = Decimal(y)
            unit = Decimal(1).scaleb(expected.adjusted() - digits + 1)
            assert abs(Decimal(x) - expected) <= unit


async def test_assignments_feed_later_lines(tmp_path):
    # 04/APPEL_TI_D6.dfw, inputs #1, #3, #5, #15 and #51. Loading final
    # state would mask any failure to install the variables and functions.
    lines = [
        ("PROG(a:=[[2],[1]],b:=[[9/2],[1/2]])", "b := [[9/2], [1/2]]"),
        ("line1:=a+t*(b-a)", "line1 := [[5*t/2 + 2], [1 - t/2]]"),
        ("line1 SUB 1 SUB 1", "5*t/2 + 2"),
        ("PROG(xt2(t):=t,yt2(t):=t/2+9/2)", "yt2(t) := t/2 + 9/2"),
        ("[[xt2(t),yt2(t)]]", "[[t, t/2 + 9/2]]"),
    ]
    sheet = Sheet()
    for query, _ in lines:
        sheet.expression(query)
    session = Session()
    assert not session.load(sheet.write(tmp_path / "lines.dfw"))
    for number, (_, answer) in enumerate(lines, 1):
        assert (await session.simplify(f"#{number}")).text == answer
