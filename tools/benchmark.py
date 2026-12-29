"""Run from the checkout with uv run tools/benchmark.py > build/times.json.

Each round uses fresh processes, with the OS file cache left warm. Peak RSS is
sampled across each process tree, including the driver for the worksheet.
"""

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
import threading
import time
from pathlib import Path

import psutil

COMMANDS = {
    "integrals": [
        ("INT(x^2*SIN(2*x),x)", "-x^2*COS(2*x)/2 + COS(2*x)/4 + x*SIN(2*x)/2"),
        ("INT(x^2*SIN(3*x),x)", "-x^2*COS(3*x)/3 + 2*COS(3*x)/27 + 2*x*SIN(3*x)/9"),
        ("INT(x^2*SIN(4*x),x)", "-x^2*COS(4*x)/4 + COS(4*x)/32 + x*SIN(4*x)/8"),
    ],
    "edits": [
        (f"(x^4-{n**4})/(x-{n})", f"x^3 + {n}*x^2 + {n * n}*x + {n**3}")
        for n in range(2, 12)
    ],
    "algebra": [
        (
            "FACTOR(x^12-1)",
            "(x + 1)*(x - 1)*(x^2 + 1)*(x^2 + x + 1)*(x^2 - x + 1)*(x^4 - x^2 + 1)",
        ),
    ],
    "iteration": [("APPROX(ITERATE(COS(x),x,1,100),15)", "0.739085133215160")],
    "quadrature": [
        ("APPROX(INT(SIN(1000*t)*#e^SIN(t),t,0,1))", "-0.0003035592665"),
        ("APPROX(INT(1/(t^(11/10)+LN(t+2)),t,0,inf))", "9.957768556"),
    ],
    "precision": [
        (
            "APPROX(INT(1/(t^2+LN(t+2)),t,0,inf),50)",
            "1.6424323321858506105107239173917404344125785340616",
        ),
    ],
}
TESTS = ["-n", "2", "-q", "tests/test_simplify.py", "tests/test_programs.py"]
clock = time.perf_counter


async def run(sheet, times, name, commands):
    start = clock()
    for source, expected in commands:
        actual = (await sheet.simplify(source)).text
        if actual != expected:
            raise ValueError((source, expected, actual))
    times[name] = clock() - start


async def populated(sheet, times, count):
    for n in range(50):
        sheet.author(f"x^{n}+{n}")
    for name, commands in COMMANDS.items():
        await run(sheet, times, name, commands)
    if count:
        await run(
            sheet,
            times,
            "session",
            [(f"(x^2-{n * n})/(x-{n})", f"x + {n}") for n in range(1, count + 1)],
        )


async def worksheet(count):
    from rederive.engine.remote import EngineAborted, RemoteEngine
    from rederive.model.session import Session

    engine = RemoteEngine()
    sheet = Session(runner=engine)
    times = {}

    try:
        await run(sheet, times, "startup", [("2+3", "5")])
        sheet.author("spin(n) := LOOP(n := n+1)")
        # Abort only after the request is sent. The next receive waits for
        # the answer to the program, since the handshake is already over.
        sent = threading.Event()
        receive = engine._receive

        def waiting(deadline=None):
            sent.set()
            return receive(deadline)

        engine._receive = waiting

        task = asyncio.create_task(sheet.simplify("spin(0)"))
        while not sent.is_set() and not task.done():
            await asyncio.sleep(0.001)
        engine._receive = receive
        start = clock()
        engine.abort()
        try:
            await task
        except EngineAborted:
            pass
        else:
            raise RuntimeError("expected an abort")
        await run(sheet, times, "reply", [("2+3", "5")])
        times["recovery"] = clock() - start
        del times["reply"]
        await populated(sheet, times, count)
        return times
    finally:
        engine.shutdown()


def plots():
    import mpmath as mp
    import numpy as np
    from rederive.engine.context import Context
    from rederive.plot.evaluate import closure, sample_adaptive
    from rederive.syntax import parse_expression, ParseState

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
    start = clock()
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
    return output, clock() - start, peak / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--session", type=int, default=0, help="additional related edits")
    groups = ["worksheet", "plots", "pytest"]
    parser.add_argument("--only", nargs="+", default=groups, choices=groups)
    parser.add_argument("--child", choices=["plots", "worksheet"])
    args = parser.parse_args()
    if args.rounds < 1 or args.session < 0:
        parser.error("use positive rounds and a nonnegative session length")
    if args.child:
        print(
            json.dumps(
                plots() if args.child == "plots" else asyncio.run(worksheet(args.session))
            )
        )
        return
    os.environ.update(OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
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
        "packages": {d.name: d.version for d in importlib.metadata.distributions()},
        "cache": "fresh processes per round, OS cache not flushed",
        "pytest": TESTS,
        "session": args.session,
        "rounds": [],
    }
    for _ in range(args.rounds):
        row = {}
        for name in args.only:
            print(name, file=sys.stderr, flush=True)
            command = (
                ["-m", "pytest", *TESTS, "--no-header", "-rN"]
                if name == "pytest"
                else [
                    str(Path(__file__)),
                    "--child",
                    name,
                    "--session",
                    str(args.session),
                ]
            )
            output, elapsed, peak = measure([sys.executable, *command])
            row[name + "_MiB"] = peak
            row.update({"pytest": elapsed} if name == "pytest" else json.loads(output))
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
