"""Measure a local build with uv run --with playwright tools/benchmark_web.py build/web."""

import argparse
import inspect
import json
import sys
import time
from functools import partial
from pathlib import Path

import benchmark
from playwright.sync_api import sync_playwright
from smoke_web import MENU, SCREEN, _Quiet, _serving

# Use the page's actual worker, including its handshake and restart machinery.
SETUP = """
import asyncio, gc, js
from rederive.web.engine import WebEngine
from rederive.syntax import parse_expression, ParseState
from rederive.engine.client import Context
from rederive.plot.web.protocol import Sample, SAMPLE
from rederive.plot.protocol import PlotKind, Options
from rederive.plot.model import Plot

engine = next(o for o in gc.get_objects() if type(o) is WebEngine)
def node(text):
    return parse_expression(text, ParseState()).node

async def simplify(text):
    return (await engine.simplify(node(text), Context())).text

async def plot(low):
    text = "POLYLOG(3,0.9*SIN(12*x))"
    curve = Plot(1, "#1", text, PlotKind.CURVE, node(text), Context(),
                 Options(variables=("x",)))
    req = Sample(999, 1, 1, curve, (low, low+2), (-2, 3), (800, 600))
    number = engine.numbered()
    await engine.ask(number, SAMPLE, (req,))
    return number
"""


class _Measured(_Quiet):
    """Count static response bodies, including the worker's own requests."""

    def copyfile(self, source, outputfile):
        if self.path == "/worker.js" and self.server.compute:
            # Give Playwright access to the worker in this local run only.
            # Preserve the byte count announced by SimpleHTTPRequestHandler.
            script = source.read()
            if b"const pyodide =" not in script:
                raise ValueError("unrecognized worker bootstrap")
            outputfile.write(script.replace(b"const pyodide =", b"self.pyodide = "))
        else:
            super().copyfile(source, outputfile)
        self.server.transfers.append(source.tell())


def compute(page, url):
    """Run the same worksheet on the page and the same sampling in its worker."""
    page.goto(url)
    page.wait_for_function(
        f"() => ({SCREEN})().includes({json.dumps(MENU)})", timeout=120000
    )
    common = "import json\nfrom time import perf_counter as clock\n"
    driver = SETUP + common + f"COMMANDS = {benchmark.COMMANDS!r}\n"
    driver += inspect.getsource(benchmark.run) + inspect.getsource(benchmark.populated)
    driver += """
from rederive.model.session import Session
sheet = Session(runner=engine)
await sheet.simplify("2+3")
times = {}
await populated(sheet, times, 0)
json.dumps(times)
"""
    row = json.loads(
        page.evaluate("code => rederive.pyodide.runPythonAsync(code)", driver)
    )
    sampling = common + inspect.getsource(benchmark.plots) + "\njson.dumps(plots())"
    (worker,) = page.workers
    row.update(
        json.loads(worker.evaluate("code => self.pyodide.runPython(code)", sampling))
    )
    return row


def visit(page, url):
    def python(code):
        return page.evaluate("code => rederive.pyodide.runPythonAsync(code)", code)

    def check(code, expected):
        before = time.perf_counter()
        actual = python(code)
        if actual != expected:
            raise ValueError((expected, actual))
        return time.perf_counter() - before

    page.goto(url)
    page.wait_for_function(
        f"() => ({SCREEN})().includes({json.dumps(MENU)})", timeout=120000
    )
    times = {"prompt": page.evaluate("performance.now()") / 1000}
    python(SETUP)
    simple = 'await simplify("(x+1)^2-(x-1)^2")'
    times["first"] = check(simple, "4*x")
    times["edit"] = check('await simplify("(x^4-16)/(x-2)")', "x^3 + 2*x^2 + 4*x + 8")
    times["integral"] = check(
        'await simplify("APPROX(INT(SIN(t)^(2/3),t,0,pi),15)")', "2.24050260066656"
    )
    for name, low in [("plot", -1), ("pan", 0)]:
        page.evaluate("window.outline = window.done = 0")
        start = page.evaluate("performance.now()")
        python(f"await plot({low})")
        page.wait_for_function("() => window.outline || window.done", timeout=120000)
        times[name + "_outline"] = (page.evaluate("window.outline") - start) / 1000
        times[name + "_blocked"] = check(simple, "4*x")
        page.wait_for_function("() => window.done", timeout=120000)
        times[name] = (page.evaluate("window.done") - start) / 1000
        if not page.evaluate("window.valid"):
            raise ValueError(page.evaluate("window.problem"))
    if page.evaluate("typeof WebAssembly.Suspending === 'function'"):
        page.evaluate("window.outline = window.done = 0")
        number = python("await plot(-1)")
        page.wait_for_function("() => window.outline", timeout=120000)
        start = page.evaluate("performance.now()")
        times["after_cancel"] = check(f"engine.cancel({number})\n" + simple, "4*x")
        page.wait_for_function("() => window.done", timeout=120000)
        times["cancel"] = (page.evaluate("window.done") - start) / 1000
        if page.evaluate("window.problem") != "no longer wanted":
            raise ValueError("the worker finished the obsolete plot")
    times["recovery"] = check("engine.abort()\n" + simple, "4*x")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("rounds", type=int, nargs="?", default=3)
    parser.add_argument(
        "--compute", action="store_true", help="run the desktop workloads after boot"
    )
    args = parser.parse_args()
    directory = args.directory.resolve()
    server, port = _serving(directory)
    server.RequestHandlerClass = partial(_Measured, directory=str(directory))
    server.transfers = []
    server.compute = args.compute
    try:
        with sync_playwright() as pw:
            for name in ["chromium", "firefox"]:
                browser = getattr(pw, name).launch()
                try:
                    for round_number in range(args.rounds):
                        page = browser.new_page(viewport={"width": 1280, "height": 800})
                        page.on("pageerror", lambda e: print(e, file=sys.stderr))
                        page.add_init_script("""
                        window.Worker = class extends Worker {
                          constructor(...args) {
                            super(...args);
                            this.addEventListener('message', ({data}) => {
                              if (data.heap) {
                                window.workerPeak = Math.max(window.workerPeak || 0, data.heap);
                              }
                              if (data.pane !== 999) return;
                              if (data.partial) window.outline = performance.now();
                              else {
                                window.done = performance.now();
                                window.problem = data.trouble;
                                window.valid = !data.trouble && data.ys.length > 10 &&
                                  data.ys.every(Number.isFinite) &&
                                  data.ys.every((y, i) => {
                                    if (i % 31) return true;
                                    // Li3(z) converges absolutely for |z| <= 0.9.
                                    const z = 0.9 * Math.sin(12 * data.xs[i]);
                                    let ref = 0;
                                    for (let k = 240; k > 0; --k) ref = z*(ref + 1/k**3);
                                    return Math.abs(y-ref) < 1e-12;
                                  });
                              }
                            });
                          }
                        };
                        """)
                        for cache in (
                            ("compute",) if server.compute else ("cold", "reload")
                        ):
                            server.transfers.clear()
                            measure = compute if server.compute else visit
                            row = measure(page, f"http://127.0.0.1:{port}/")
                            row["heap_MiB"] = page.evaluate(
                                "(window.workerPeak + rederive.pyodide._module.HEAPU8.length) / 2**20"
                            )
                            row["download_bytes"] = sum(server.transfers)
                            print(
                                json.dumps(
                                    [name, browser.version, round_number, cache, row]
                                ),
                                flush=True,
                            )
                        page.context.close()
                finally:
                    browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
