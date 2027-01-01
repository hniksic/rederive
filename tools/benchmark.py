"""Time self-contained calculations on a warm worker and adaptive plot sampling."""

import argparse
import asyncio
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod

import psutil

clock = time.perf_counter


def multinomial(variables, degree):
    """Build the expanded answer independently using multinomial coefficients."""
    terms = []
    for factors in combinations_with_replacement(variables, degree):
        powers = Counter(factors)
        coefficient = factorial(degree) // prod(factorial(n) for n in powers.values())
        term = [str(coefficient)] if coefficient > 1 else []
        term.extend(x if n == 1 else f"{x}^{n}" for x, n in powers.items())
        terms.append("*".join(term))
    return " + ".join(terms)


# Each timing is one request. The newsletter references are issue/file and entry.
WORKSHEET = {
    # DUG 78/Bugs_1.dfw #4
    "integral_log": (
        "INT(LN((d*x+c)/(b*x+a)),x)",
        (
            "x*LN((d*x + c)/(b*x + a)) + a*(LN(a) - LN(b*x + a))/b"
            " + c*(LN(d*x + c) - LN(c))/d"
        ),
    ),
    # Derive 6.10, IntegrationPlus.dmo. The integrand changes form at x = 1.
    "integral_asin": ("INT(ASIN(2*x/(x^2+1)),x,0,SQRT(3))", "SQRT(3)*pi/3"),
    # Adapted from DUG 46/partfrac.dfw #4,8 with a degree 10 denominator.
    "integral_check": (
        "DIF(INT(1/(1+x^10),x),x)",
        "1/((x^2 + 1)*(x^8 - x^6 + x^4 - x^2 + 1))",
    ),
    "derivative_tan": (
        "DIF(TAN(x),x,14)",
        (
            "2048*(TAN(x)^2 + 1)*(42567525*TAN(x)^12 + 170270100*TAN(x)^10 +"
            " 269594325*TAN(x)^8 + 212612400*TAN(x)^6 + 85630545*TAN(x)^4 +"
            " 15839460*TAN(x)^2 + 929569)*TAN(x)"
        ),
    ),
    "limit_cancellation": (
        "LIM((EXP(SIN(x))-EXP(x)+x^3/6+x^4/6+3*x^5/40+x^6/180)/x^7,x,0)",
        "11/1008",
    ),
    "taylor_composite": (
        "TAYLOR(EXP(SIN(x)),x,0,12)",
        (
            "181*x^12/14515200 - x^11/3150 - 2951*x^10/3628800 + x^9/5670 + 31*x^8/5760"
            " + x^7/90 - x^6/240 - x^5/15 - x^4/8 + x^2/2 + x + 1"
        ),
    ),
    "taylor_removable": (
        "TAYLOR((1+x)^(1/x),x,0,8)",
        (
            "559440199*#e*x^8/1393459200 - 67223*#e*x^7/165888 + 238043*#e*x^6/580608"
            " - 959*#e*x^5/2304 + 2447*#e*x^4/5760 - 7*#e*x^3/16 + 11*#e*x^2/24"
            " - #e*x/2 + #e"
        ),
    ),
    "inverse_laplace": (
        "INVERSE_LAPLACE(1/((s+1)^2*(s^2+2*s+5)^2),s,t)",
        "#e^(-t)*(2*t*COS(2*t) - 3*SIN(2*t) + 4*t)/64",
    ),
    # DUG 69/Beaudin_solutions.dfw #2
    "solve_cube_root": (
        "SOLVE(x+(x+1)^(1/3)=8,x,Real)",
        (
            "x = (12*SQRT(6573) - 972)^(1/3)/6"
            " - (SQRT(6573) - 81)^(1/3)*(SQRT(6573) + 81)^(2/3)/6 + 8"
        ),
    ),
    # DUG 01/equation_degree6.dfw #6
    "solve_reciprocal": (
        "SOLVE(x+1/x=-2*SQRT(7)*COS(ACOT(-SQRT(3)/9)/3)/3-1/3,x)",
        " OR ".join(
            f"x = -SQRT(7)*SIN(pi/3 - ATAN(SQRT(3)/9)/3)/3 - 1/6 {sign} "
            "#i*SQRT(-4*SQRT(7)*SIN(pi/3 - ATAN(SQRT(3)/9)/3)"
            " - 28*SIN(pi/3 - ATAN(SQRT(3)/9)/3)^2 + 35)/6"
            for sign in "+-"
        ),
    ),
    # DUG 124/F_distribution.dfw #45
    "nsolve_f": (
        "NSOLVE(F_DISTRIBUTION(x,14,11)=0.025,x)",
        "x = 3.358810223",
    ),
    # DUG 108/GlockenspielSum2.dfw #7
    "sum_radicals": (
        (
            "SUM((SQRT(2)-1)^(4*(n-1))*(99/4-35*SQRT(2)/2)"
            "+(SQRT(2)+1)^(4*(n-1))*(35*SQRT(2)/2+99/4)-3/2,n,0,m)"
        ),
        (
            "-SQRT(2)*(SQRT(2) + 1)^(-4*m - 4)/32"
            " + SQRT(2)*(SQRT(2) + 1)^(4*m + 4)/32 - 3*m/2 - 3/2"
        ),
    ),
    "sum_rational": (
        "SUM(1/(n^2*(n+1)^2*(n+2)^2),n,1,inf)",
        "pi^2/4 - 39/16",
    ),
    "product_wallis": (
        "PRODUCT(1-1/(4*n^2),n,1,inf)",
        "2/pi",
    ),
    # Adapted from Trigonometry.dmo with higher powers.
    "trig_powers": (
        "(1-COS(x)^2)^6*(1-SIN(x)^2)^5*(SIN(x)^2+COS(x)^2)^7",
        "SIN(x)^12*COS(x)^10",
    ),
    "expand_binomial_sum": (
        "EXPAND(SUM((-1)^k*COMB(24,k)/(x+k),k,0,24)*PRODUCT(x+k,k,0,24))",
        "620448401733239439360000",
    ),
    # The 3,003 terms exercise passing and rendering a large answer.
    "expand_multinomial": ("EXPAND((a+b+c+d+e+f)^10)", multinomial("abcdef", 10)),
    "det_vandermonde": (
        "FACTOR(DET(VECTOR(VECTOR(i^j,j,0,4),i,[a,b,c,d,e])))",
        (
            "(a - b)*(a - c)*(a - d)*(a - e)*(b - c)"
            "*(b - d)*(b - e)*(c - d)*(c - e)*(d - e)"
        ),
    ),
    "det_cauchy": (
        "FACTOR(DET(VECTOR(VECTOR(1/(i+j+x),j,1,6),i,1,6)))",
        (
            "1194393600/((x + 7)^6*(x + 6)^5*(x + 8)^5*(x + 5)^4*(x + 9)^4"
            "*(x + 4)^3*(x + 10)^3*(x + 3)^2*(x + 11)^2*(x + 2)*(x + 12))"
        ),
    ),
    "approx_hilbert_eigenvalues": (
        "APPROX(EIGENVALUES(VECTOR(VECTOR(1/(i+j-1),j,1,10),i,1,10)))",
        (
            "[1.093153819*10^-13, 2.266746747*10^-11, 2.147438817*10^-9,"
            " 1.228967738*10^-7, 4.729689293*10^-6, 0.0001287496142, 0.002530890768,"
            " 0.03574181627, 0.3429295484, 1.751919670]"
        ),
    ),
    # DUG 114/hank_probs2.dfw #9, h(n) at the worksheet's n = 10000.
    "approx_iteration": (
        (
            "APPROX(ITERATE([s+t*k*(k-1),t*(10001-k)/10000,k+1],"
            "[s,t,k],[0,1/10000,2],10000) SUB 1)"
        ),
        "125.9991218",
    ),
    "approx_binomial_sum": (
        "APPROX(SUM(1/(n^3*COMB(2*n,n)),n,1,inf),40)",
        "0.5229461921333351084911851835273035401630",
    ),
}


# Choose requests with noticeable end-to-end latency and a substantial cost
# in mpmath on a stock installation. Profile the whole request before adding one.
NUMERIC = {
    # DUG 104/Griffiths.dfw #3-4
    "approx_system": (
        "APPROX(SOLUTIONS([2*a+b+c=0,a*(b+c)+b*(c-1)=0,a*b*c+c=0],[a,b,c]))",
        (
            "[[0, 0, 0], [0.5651977173, -1.769292354, 0.6388969194], [1, -2, 0],"
            " [1, -1, -1], [-0.7825988586 + 0.5217137179*#i, 0.8846461771 + 0.5897428050*#i,"
            " 0.6805515402 - 1.633170240*#i], [-0.7825988586 - 0.5217137179*#i,"
            " 0.8846461771 - 0.5897428050*#i, 0.6805515402 + 1.633170240*#i]]"
        ),
    ),
    # Adapted from DUG 18/BESSEL_C_new.dfw #19,35.
    "approx_bessel": (
        "APPROX(SUM(BESSEL_Y(n,2),n,0,10),50)",
        "-1.4593079956788898454948568262143986285726571220018*10^5",
    ),
    # DUG 73/ell_int.dfw #1-3 at 50 digits.
    "approx_elliptic": (
        "APPROX(INT(1/SQRT(SIN(x)^2+4*COS(x)^2),x,0,pi/2),50)",
        "1.0782578237498216177193374994001610144320551082464",
    ),
    # Derive 6.10, NumericIntegration.dfw #2 at 50 digits.
    "approx_infinite_interval": (
        "APPROX(INT(#e^(-x)/(1+#e^(-3/2*x)),x,-inf,inf),50)",
        "2.4183991523122904674587710101895409763787549974569",
    ),
    # DUG 124/beta2.dfw #1-2. The incomplete beta integral is singular at zero.
    "approx_beta": ("APPROX(INT(t^(-0.88)*(1-t)^(-0.57),t,0,0.9))", "9.137344748"),
    # Derive 6.10, IntegrationPlus.dmo, approximated directly at 20 digits.
    "approx_tail": ("APPROX(INT(SIN(x)/LN(x),x,#e,inf),20)", "-0.69567215845279261929"),
    "approx_oscillatory": (
        "APPROX(INT(SIN(1000*t)*#e^SIN(t),t,0,1))",
        "-0.0003035592665",
    ),
    # tests/test_approximate.py. The offset survives cancellation over a full
    # period. Quadrature has to recover ten digits of the small remainder.
    "approx_cancellation": (
        "APPROX(INT(10^-30+COS(t)*#e^SIN(t)*SIN(SIN(t)^3),t,0,2*pi))",
        "6.283185307*10^-30",
    ),
    "approx_sharp_peak": (
        "APPROX(INT(COS(SIN(t))/(10^-4+(t-1/3)^2),t,0,1))",
        "292.7138670",
    ),
    # The two oscillating tails must converge separately.
    "approx_odd_tails": ("APPROX(INT(SIN(t)/LN(t^2+2),t,-inf,inf))", "0"),
    "approx_infinite_product": ("APPROX(PRODUCT(COS(1/k),k,1,inf))", "0.3885361533"),
    "approx_sum_of_integrals": (
        "APPROX(SUM(INT(SIN(t^k),t,0,1)/2^k,k,1,inf))",
        "0.3570287397",
    ),
    # CarlsonEllipticIntegrals.dmo, the seven real and complex R_F examples.
    # Twelve duplication steps suffice for ten digits without the correction series.
    "approx_carlson": (
        (
            "dup(v,s,h):=PROG(s:=VECTOR(SQRT(t),t,v),"
            "h:=s SUB 1*s SUB 2+s SUB 2*s SUB 3+s SUB 3*s SUB 1,"
            "VECTOR((t+h)/4,t,v))"
        ),
        "rf(v):=1/SQRT(AVERAGE(ITERATE(dup(u),u,v,12)))",
        (
            "APPROX(VECTOR(rf(v),v,[[1,2,0],[#i,-#i,0],[0.5,1,0],[#i-1,#i,0],"
            "[2,3,4],[#i,-#i,2],[#i-1,#i,1-#i]]))"
        ),
        (
            "[1.311028777, 1.854074677, 1.854074677, 0.7961258658 - 1.213856669*#i,"
            " 0.5840828416, 1.044144565, 0.9391205021 - 0.5329625201*#i]"
        ),
    ),
    # DUG 88/stat_4.dfw #79
    "nsolve_chi_square": (
        "NSOLVE(CHI_SQUARE(x,5)=0.95,x)",
        "x = 11.07049769",
    ),
}

# The browser runs both sets of worksheet requests on the same worker.
COMMANDS = WORKSHEET | NUMERIC


# Reduced examples from the contributed demos. Each case ends with the request
# and expected answer, preceded by any definitions to author in a fresh session.
DEMOS = {
    # TensorAlgebra1.dmo #67.
    # Transform the covariant derivative back to Cartesian coordinates.
    "tensor_transform": (
        "q:=[r,t,p]",
        "j:=JACOBIAN([r*SIN(t)*COS(p),r*SIN(t)*SIN(p),r*COS(t)],q)",
        "v:=GRAD(r*SIN(t)*COS(p),q)",
        "d:=a*VECTOR(VECTOR(v SUB i*v SUB k,k,3),i,3)",
        "u:=j^(-1)",
        "u` . d . u",
        "[[a, 0, 0], [0, 0, 0], [0, 0, 0]]",
    ),
    # TensorAlgebra2.dmo #50.
    # Group the 24 nonzero curvature components up to sign. Each off-diagonal
    # entry of m supplies a pair with opposite signs in the last two indices.
    "tensor_groups": (
        (
            "m:=[[0,-b/(2*r),-b*SIN(t)^2/(2*r),b^2/r^4-b/r^3],"
            "[b*(1-b/r)/(2*r*(r-b)^2),0,b*SIN(t)^2/r,b*(1-b/r)/(2*r^3)],"
            "[b*(1-b/r)/(2*r*(r-b)^2),-b/r,0,b*(1-b/r)/(2*r^3)],"
            "[1/r^2+1/(r*(b-r)),b/(2*r),b*SIN(t)^2/(2*r),0]]"
        ),
        (
            "entry(i,j):=[[[i,j,MIN(i,j),MAX(i,j)],m SUB i SUB j],"
            "[[i,j,MAX(i,j),MIN(i,j)],-m SUB i SUB j]]"
        ),
        "items:=APPEND(VECTOR(APPEND(VECTOR(IF(i=j,[],entry(i,j)),j,4)),i,4))",
        "match(u,v):=IF(u=v,1,IF(u=-v,-1,0,0),IF(u=-v,-1,0,0))",
        (
            "group(w,h,k,i,s,g,l):=PROG(h:=[],LOOP(IF(DIM(w)=0,RETURN(h)),"
            "k:=w SUB 1 SUB 2,g:=[],l:=[],i:=1,"
            "LOOP(IF(i>DIM(w),exit),s:=match(w SUB i SUB 2,k),"
            "IF(s=0,l:=APPEND(l,[w SUB i]),g:=APPEND(g,[s*(w SUB i SUB 1)])),i:+1),"
            "h:=APPEND(h,[[g,k]]),w:=l))"
        ),
        "group(items)",
        (
            "[[[[1, 2, 1, 2], [-1, -2, -2, -1], [-4, -2, -2, -4], [4, 2, 4, 2]], -b/(2*r)],"
            " [[[1, 3, 1, 3], [-1, -3, -3, -1], [-4, -3, -3, -4], [4, 3, 4, 3]],"
            " -b*SIN(t)^2/(2*r)], [[[1, 4, 1, 4], [-1, -4, -4, -1]], b^2/r^4 - b/r^3],"
            " [[[2, 1, 1, 2], [-2, -1, -2, -1], [3, 1, 1, 3], [-3, -1, -3, -1]],"
            " b*(1 - b/r)/(2*r*(r - b)^2)], [[[2, 3, 2, 3], [-2, -3, -3, -2]],"
            " b*SIN(t)^2/r], [[[2, 4, 2, 4], [-2, -4, -4, -2], [3, 4, 3, 4],"
            " [-3, -4, -4, -3]], b*(1 - b/r)/(2*r^3)], [[[3, 2, 2, 3], [-3, -2, -3, -2]],"
            " -b/r], [[[4, 1, 1, 4], [-4, -1, -4, -1]], 1/r^2 + 1/(r*(b - r))]]"
        ),
    ),
    # SolvePlus.dfw #7.
    # Four steps of steepest descent with a line search along the negative gradient.
    "gradient_descent": (
        (
            "f(x,y,z):=(3*x-COS(y*z)-1/2)^2+(x^2-81*(y+0.1)^2+SIN(z)+1.06)^2"
            "+(#e^(-x*y)+20*z+(10*pi-3)/3)^2"
        ),
        (
            "descent(u,v,p,g,d,h,t,s,w,c):=PROG(g:=GRAD(u,v),c:=[v,p],"
            "LOOP(IF(DIM(c)=6,RETURN(c)),d:=SUBST(g,v,p),h:=SUBST(u,v,p-t*d),s:=1,"
            "LOOP(IF(SUBST(h,t,s)<=SUBST(h,t,0),exit),s:/2),"
            "w:=DIF(h,t),w:=NSOLVE(w,t,0,2*s),"
            "IF(LOGICAL?(w),0,IF(SUBST(h,t,RHS(w))<SUBST(h,t,s),s:=RHS(w))),"
            "p:=p-s*d,c:=APPEND(c,[p])))"
        ),
        "APPROX(descent(f(x,y,z),[x,y,z],[0,0,0]))",
        (
            "[[x, y, z], [0, 0, 0], [0.01121421510, 0.01009279359, -0.5225562831],"
            " [0.1489853344, -0.2242627662, -0.5241260801],"
            " [0.2010531624, -0.01478373234, -0.5228280019],"
            " [0.3600627448, -0.004245886084, -0.5452795540]]"
        ),
    ),
    # MultipleIntegration.dfw #31.
    # Integrate over a cone in cylindrical coordinates.
    "integral_cylindrical": (
        "INT(INT(LIM(r*INT(SQRT(x^2+y^2),z,r,1),[x,y],[r*COS(t),r*SIN(t)]),r,0,1),t,0,2*pi)",
        "pi/6",
    ),
    # ErrorCorrectingCodes.dfw #34.
    # Build the generator and parity check matrices and check their product modulo 2.
    "parity_check": (
        "p:=x^3+x+1",
        "coeff(f,k):=LIM(DIF(f,x,k),x,0)/k!",
        "binary(f):=SUM(MOD(coeff(f,k),2)*x^k,k,0,4)",
        "g(f):=VECTOR(VECTOR(coeff(x^i*binary(f),j),j,0,6),i,0,3)",
        "h(f):=VECTOR(VECTOR(coeff(x^i*binary(QUOTIENT(x^7-1,f,x)),j),j,6,0,-1),i,2,0,-1)",
        "[g(p),h(p),MOD(g(p) . h(p)`,2)]",
        (
            "[[[1, 1, 0, 1, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 0, 1, 1, 0, 1, 0],"
            " [0, 0, 0, 1, 1, 0, 1]], [[1, 0, 1, 1, 1, 0, 0], [0, 1, 0, 1, 1, 1, 0],"
            " [0, 0, 1, 0, 1, 1, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]]"
        ),
    ),
}


async def calculations(engine, cases):
    from rederive.model.session import Session

    await Session(runner=engine).simplify("2+3")
    times = {}
    for name, (*definitions, source, expected) in cases.items():
        sheet = Session(runner=engine)
        for definition in definitions:
            sheet.author(definition)
        start = clock()
        actual = (await sheet.simplify(source)).text
        times[name] = clock() - start
        if actual != expected:
            raise ValueError((name, source, expected, actual))
    return times


async def worksheet(cases):
    from rederive.engine.remote import RemoteEngine

    engine = RemoteEngine()
    try:
        return await calculations(engine, cases)
    finally:
        engine.shutdown()


def plots():
    import mpmath as mp
    import numpy as np

    from rederive.engine.context import Context
    from rederive.plot.evaluate import closure, sample_adaptive
    from rederive.syntax import ParseState, parse_expression

    # Pay the one-time imports and lambdify setup before timing the first curve.
    closure(parse_expression("SIN(x)", ParseState()).node, Context(), ("x",))
    times = {}
    for name, text, reference in [
        ("sqrt", "SQRT(x)", mp.sqrt),
        (
            "li2",
            "POLYLOG(2,0.9*SIN(12*x))",
            lambda x: mp.polylog(2, 0.9 * mp.sin(12 * x)),
        ),
        (
            "li3",
            "POLYLOG(3,0.9*SIN(12*x))",
            lambda x: mp.polylog(3, 0.9 * mp.sin(12 * x)),
        ),
    ]:
        start = clock()
        f = closure(parse_expression(text, ParseState()).node, Context(), ("x",))
        times[name + "_build"] = clock() - start
        for change, view in [("first", (-5, 5)), ("pan", (-4, 6)), ("zoom", (-2, 3))]:
            key = name + "_" + change
            outline = []
            start = clock()
            xs, ys = sample_adaptive(
                f,
                view,
                (-2, 3),
                (800, 600),
                lambda x, y: outline.append((clock() - start, x, y)),
            )
            times[key] = clock() - start
            times[key + "_outline"], x, y = outline[0]
            for a, b in [(xs, ys), (x, y)]:
                gaps = a < 0 if name == "sqrt" else np.zeros_like(a, bool)
                np.testing.assert_array_equal(np.isnan(b), gaps)
                for i in np.linspace(0, len(a) - 1, 21, dtype=int):
                    if not gaps[i]:
                        np.testing.assert_allclose(
                            b[i], float(reference(a[i])), atol=1e-13
                        )
    return times


def measure(command):
    peak = 0
    with (
        tempfile.TemporaryFile(mode="w+") as log,
        subprocess.Popen(command, stdout=log) as child,
    ):
        root = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                peak = max(
                    peak, sum(p.memory_info().rss for p in [root, *root.children(True)])
                )
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.01)
        log.seek(0)
        output = log.read()
        if child.returncode:
            sys.exit(output or child.returncode)
    return json.loads(output), peak / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    requests = {"worksheet": WORKSHEET, "numeric": NUMERIC, "demos": DEMOS}
    groups = [*requests, "plots"]
    parser.add_argument("--only", nargs="+", choices=groups, default=groups)
    parser.add_argument("--child", choices=groups, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("use positive rounds")
    if args.child:
        if args.child == "plots":
            times = plots()
        else:
            times = asyncio.run(worksheet(requests[args.child]))
        print(json.dumps(times))
        return
    os.environ.update(OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    # A wheel on PYTHONPATH takes precedence over the same package in the venv.
    packages = {}
    for distribution in importlib.metadata.distributions():
        packages.setdefault(distribution.name, distribution.version)
    result = {
        "revision": subprocess.check_output(
            ["git", "describe", "--always", "--dirty"], text=True
        ).strip(),
        "python": sys.version,
        "flags": sysconfig.get_config_var("CONFIG_ARGS"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cores": os.cpu_count(),
        "frequency_MHz": getattr(psutil.cpu_freq(), "max", None),
        "ram": psutil.virtual_memory().total,
        "packages": packages,
        "cache": "fresh processes per round, OS cache not flushed",
        "groups": args.only,
        "rounds": [],
    }
    for _ in range(args.rounds):
        row = {}
        for name in args.only:
            print(name, file=sys.stderr, flush=True)
            command = [sys.executable, __file__, "--child", name]
            times, row[name + "_MiB"] = measure(command)
            row.update(times)
            if name == "numeric":
                row["numeric_total"] = sum(times.values())
        result["rounds"].append(row)
    result["peak_MiB"] = {
        k: max(r[k] for r in result["rounds"]) for k in row if k.endswith("_MiB")
    }
    result["median_seconds_or_MiB"] = {
        k: statistics.median(r[k] for r in result["rounds"]) for k in row
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
