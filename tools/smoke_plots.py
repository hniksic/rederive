"""Exercise the plot adapters in a built web page, including DOM event order.

    uv run --with playwright python tools/smoke_plots.py --directory build/web

Requires Playwright Chromium with software WebGL. Use the same plot commands
as tests/test_plot.py, going through the live plot session and sampling worker.
"""

import argparse
from pathlib import Path
from xml.etree import ElementTree

from playwright.sync_api import sync_playwright
from smoke_web import _serving

SETUP = """
import gc
from rederive.web.plots import WebPlots
from rederive.plot.protocol import Add, Options, PlotKind, WindowKind
from rederive.engine.context import Context, Angle
from rederive.syntax import parse_expression, ParseState

session = next(o for o in gc.get_objects() if type(o) is WebPlots).session

def draw(text, label=1, kind=PlotKind.CURVE, names=('x',), context=Context()):
    session.add(Add(
        worksheet=1, node=parse_expression(text, ParseState()).node,
        context=context, kind=kind, label=f'#{label}', text=text,
        options=Options(variables=names),
    ))
"""


def check(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.wait_for_function(
        "window.rederive?.timings.prompt !== undefined", timeout=90000
    )

    def run(code):
        page.evaluate("code => rederive.pyodide.runPython(code)", code)

    press = page.keyboard.press
    read = page.evaluate
    wait = page.wait_for_function
    run(SETUP)
    run("draw('SIN(x)'); draw('COS(x)', 2)")
    read("window.flat = rederive.plots.panes.get(1); undefined")
    wait("flat.plots.get(2)?.xs?.length > 100")
    assert read("flat.shown.x0") == -5
    press("ArrowRight")
    press("Backspace")
    page.locator(".u-over").click(position={"x": 180, "y": 45})
    press("Shift+Backspace")
    assert abs(read("flat.shown.x0") + 2.5) < 1e-8
    press("h")
    # The right-drag preview and the zoom must cover the same part of the graph.
    over = page.locator(".u-over")
    box = over.bounding_box()
    left, top = box["x"] + 160, box["y"] + 90
    start = read("flat._value(390, 240)")
    end = read("flat._value(160, 90)")
    page.mouse.move(left + 230, top + 150)
    page.mouse.down(button="right")
    page.mouse.move(left, top, steps=4)
    band = page.locator(".plot-band")
    assert band.bounding_box() == {"x": left, "y": top, "width": 230, "height": 150}
    page.mouse.up(button="right")
    assert band.is_hidden()
    expected = [end["x"], start["x"], start["y"], end["y"]]
    assert read("flat.view().slice(0,4)") == expected
    press("Backspace")
    assert read("flat.shown.x0") == -5
    before = read("flat.shown.y1 - flat.shown.y0")
    page.keyboard.down("Control")
    page.mouse.wheel(0, -120)
    page.keyboard.up("Control")
    wait("!flat.equal && flat.shown.x1 - flat.shown.x0 < 10")
    page.locator(".u-over").dblclick(position={"x": 140, "y": 45})
    assert not read("flat.equal")
    assert abs(read("flat.shown.y1 - flat.shown.y0") - before) < 1e-8
    press("h")
    press("t")
    wait("!!flat.tracedText")
    page.locator(".plot-row").first.click()
    assert read("flat.tracePoint === null && document.activeElement === flat.element")
    press("Enter")
    # A menu clamped to the right edge still has room for its widest label.
    over.click(
        button="right", position={"x": over.bounding_box()["width"] - 8, "y": 45}
    )
    assert page.locator(".plot-menu .plot-text").evaluate_all("""labels =>
        labels.every(label => {
            const range = document.createRange();
            range.selectNodeContents(label);
            return range.getClientRects().length === 1;
        })""")
    page.get_by_text("Variables...", exact=True).click()
    editor = page.locator(".plot-variables")
    assert editor.is_visible()
    box = editor.bounding_box()
    assert box["y"] + box["height"] <= page.locator(".plot-status").bounding_box()["y"]
    over.click(position={"x": 80, "y": 140}, button="middle")
    assert editor.is_visible() and read("document.activeElement === flat.element")
    press("Escape")
    assert not editor.is_visible()
    # Open a keyboard-accessible submenu and check the actual download.
    page.locator(".u-over").click(button="right")
    page.get_by_text("Export", exact=True).hover()
    with page.expect_download() as downloading:
        press("ArrowDown")
        press("Enter")
    download = downloading.value
    assert download.suggested_filename.endswith(".svg")
    svg = ElementTree.parse(download.path())
    words = "".join(svg.getroot().itertext())
    assert "COS(x)" in words and "SIN(x)" not in words
    assert len(svg.findall(".//{*}path")) >= 2
    press("Delete")
    run("draw('[[-20,-20],[20,20]]', 3, PlotKind.DATA, ())")
    wait("flat.shown.x0 === -24")
    press("a")
    assert read("flat.view().slice(0,4)") == [-22, 22, -22, 22]
    press("Delete")
    press("h")
    run("draw('x^2+y^2<9', 4, PlotKind.REGION, ('x','y'))")
    wait("!!flat.plots.get(4)?.region")
    page.locator(".u-over").click(button="right")
    assert "Remove #4" in page.locator(".plot-menu").inner_text()
    press("Escape")
    assert page.locator(".plot-menu").count() == 0
    assert page.locator(".plot-pane").count() == 1
    assert read("""async () => {
        const image = await flat._vector();
        return (await image.blob().text()).includes('data:image/png;base64,');
    }""")
    press("Delete")
    run("session.windows[1].typed('range',['1000000','1000000.001','-1','1'])")
    wait("flat.shown.x0 === 1000000")
    run("draw('1000*(x-1000000)', 5)")
    wait("flat.plots.get(5)?.xs?.length > 100")
    assert read("new Set(flat.plots.get(5).xs).size > 100")
    wait("flat.plot.axes[0].marks.some(([x,t]) => String(t).startsWith('+'))")
    press("Delete")
    press("h")
    run("draw('1', 6, PlotKind.CURVE, (), Context(angle=Angle.DEGREE))")
    press("p")
    wait("!!flat.plots.get(6)?.ts")
    read("flat._pointed(flat.plot.over.clientWidth / 2, 1)")
    assert "θ = 90.000000" in read("flat.readout.textContent")
    press("Delete")
    press("p")
    run("draw('SIN(x)', 7); draw('COS(x)', 8)")
    wait("flat.plots.get(8)?.xs?.length > 100")
    assert read(REVERSED)
    assert read(DELAYED)

    run("session.open(WindowKind.THREE_D); None")
    read("window.solid = rederive.solids.panes.get(2); undefined")
    wait("solid.frame.visible && solid.standing !== null")
    field = page.locator(".plot-tools input:visible").last
    read("""() => {
        window.commits = 0;
        window.copies = 0;
        const commit = solid._framed.bind(solid);
        solid._framed = () => { commits++; commit(); };
        solid._copied = () => { copies++; };
    }""")
    field.fill("q")
    press("Control+a")
    press("Control+c")
    assert read("copies") == 0
    press("Enter")
    wait("solid.status.textContent.includes('numbers')")
    assert field.input_value() == "1" and read("commits") == 1
    run("draw('x+y', 9, PlotKind.SURFACE, ('x','y'))")
    wait("solid.plots.get(1)?.mesh.visible")
    press("c")
    assert page.locator(".plot-form.floating").count() == 1
    box = page.locator(".plot-card").bounding_box()
    page.mouse.move(box["x"] + 80, box["y"] + 90)
    page.mouse.down(button="right")
    page.mouse.move(box["x"] + 150, box["y"] + 90, steps=4)
    page.mouse.up(button="right")
    assert page.locator(".plot-form.floating").count() == 1
    target = read("solid.controls.target.toArray()")
    distance = read("solid.where().distance")
    assert abs(target[0]) > 0.1
    press("ArrowLeft")
    after = read("solid.controls.target.toArray()")
    assert max(abs(a - b) for a, b in zip(target, after)) < 1e-8
    assert abs(read("solid.where().distance") - distance) < 1e-8
    assert abs(read("solid.where().azimuth") + 55) < 1e-8
    for fps in (30, 60, 120):
        assert abs(page.evaluate(SPIN, fps) + 12) < 1e-6
    press("Home")
    angles = page.locator(".plot-form.floating input")
    for _ in range(13):
        press("ArrowUp")
    assert angles.nth(0).input_value() == "-60"
    assert angles.nth(1).input_value() == "90"
    press("ArrowLeft")
    press("ArrowDown")
    assert angles.nth(0).input_value() == "-55"
    assert angles.nth(1).input_value() == "85"
    press("1")
    assert angles.nth(0).input_value() == "-90"
    assert angles.nth(1).input_value() == "90"
    press("3")
    assert angles.nth(0).input_value() == angles.nth(1).input_value() == "0"
    press("Delete")
    wait("!solid.plots.size")
    assert read("solid.frame.visible && solid.standing.ranges[5] === 1")
    # Bring the other pane forward with a legend click, without giving the
    # row that is about to be replaced the keyboard.
    read("flat.element.style.left = '0px'; solid.element.style.left = '430px'")
    page.locator(".plot-row").first.click()
    assert read(
        "flat.element.classList.contains('current') && document.activeElement === flat.element"
    )

    # Dragging takes focus from the terminal. The pane keeps its own keys and
    # passes unused ones to the gallery, including Enter when there's no trace.
    run(r"""
session.windows[1].close()
session.windows[2].close()
from rederive.web.boot import PageApp
app = next(o for o in gc.get_objects() if type(o) is PageApp)
app.call_next(app.demonstrate, 'gallery.mth', True, 'x*y\n\nx^2\n')
""")
    for selector, key in ((".plot-card", "Space"), (".u-over", "Enter")):
        box = page.locator(selector).bounding_box()
        page.mouse.move(box["x"] + 80, box["y"] + 100)
        page.mouse.down()
        page.mouse.move(box["x"] + 150, box["y"] + 100, steps=4)
        page.mouse.up()
        press("Shift")
        press("ArrowRight")
        assert read("document.activeElement.matches('.plot-pane')")
        press(key)
    wait("!rederive.solids.panes.size && !rederive.plots.panes.size")
    assert not errors, errors


# Simulate one second of animation without relying on the host frame rate.
SPIN = """fps => {
  const request = window.requestAnimationFrame;
  const cancel = window.cancelAnimationFrame;
  let frame;
  window.requestAnimationFrame = f => { frame = f; return 1; };
  window.cancelAnimationFrame = () => {};
  try {
    solid.spin('test');
    const start = performance.now();
    frame(start);
    const before = solid.where().azimuth;
    for (let n = 1; n <= fps; n++) frame(start + n * 1000 / fps);
    solid.spin('');
    return solid.where().azimuth - before;
  } finally {
    window.requestAnimationFrame = request;
    window.cancelAnimationFrame = cancel;
  }
}"""


# Deliver the two requests in reverse order, then replay an old answer after
# restarting on the same plot. Neither stale readings nor scans can move it.
REVERSED = """() => {
  const say = flat.say;
  const replies = [];
  let sent = false;
  flat.say = {
    traced(plot, at, revision) {
      replies.push({plot, at, revision, generation: flat.plots.get(plot).generation,
                    reply: 'trace', found: true, x: at, y: plot, point: String(plot)});
    },
    scanned(plot, revision) {
      replies.push({plot, revision, generation: flat.plots.get(plot).generation,
                    reply: 'features', features: [{x: 1, y: 1}]});
    },
    author() { sent = true; },
    untraced() {},
  };
  try {
    flat.trace();
    flat.snap(false);
    flat._traceCurve(1);
    flat.sendHome();
    flat.answered(replies[2]);
    flat.answered(replies[1]);
    flat.answered(replies[0]);
    if (flat.tracedText !== '8' || flat.traceAt !== 0 || sent) return false;
    flat.trace();
    flat.trace();
    flat.answered(replies[0]);
    flat.sendHome();
    return !sent && !flat.tracedText;
  } finally {
    flat._traceOff();
    flat.say = say;
  }
}"""


# Hold back every reading until the next movement. The marker must still
# advance, while copy and Enter wait for the requested point.
DELAYED = """() => {
  const say = flat.say;
  const copy = flat._copyImage;
  const readings = [];
  const scans = [];
  let images = 0;
  let sent = false;
  flat._copyImage = () => { images++; };
  flat.say = {
    traced(plot, at, revision) {
      readings.push({plot, at, revision, generation: flat.plots.get(plot).generation,
                     reply: 'trace', found: true, x: at, y: at, point: String(at)});
    },
    scanned(plot, revision) {
      scans.push({plot, revision, generation: flat.plots.get(plot).generation,
                  reply: 'features', features: [{x: 1, y: 1, words: 'maximum'}]});
    },
    author() { sent = true; },
    untraced() {},
  };
  try {
    flat.trace();
    flat.snap(false);
    for (let i = 0; i < 3; i++) {
      flat._traceStep(false, false);
      flat.answered(readings[i]);
      if (flat.tracePoint?.x !== readings[i].at || flat.traceAt !== readings[i+1].at)
        return false;
    }
    flat.answered(readings[0]);
    if (flat.tracePoint?.x !== readings[2].at) return false;
    flat.sendHome();
    flat.copy();
    if (sent || images || flat.tracedText) return false;
    flat.answered(scans[0]);
    if (flat.traceAt !== 1) return false;
    flat.answered(readings.at(-1));
    if (flat.tracedText !== '1' || !flat.message.includes('maximum')) return false;
    flat._invalidateFeatures();
    flat.snap(false);
    flat._invalidateFeatures(8);
    flat.answered(scans[1]);
    if (scans.length !== 3) return false;
    flat.answered(scans[2]);
    flat._traceStep(false, false);
    flat.answered({...readings.at(-1), found: false, point: '', words: 'not finite'});
    flat.copy();
    flat._copied(new ClipboardEvent('copy'));
    return images === 2;
  } finally {
    flat._traceOff();
    flat.say = say;
    flat._copyImage = copy;
  }
}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build/web"))
    directory = parser.parse_args().directory.resolve()
    if not (directory / "index.html").exists():
        raise SystemExit("Run tools/build_web.py first")
    server, port = _serving(directory)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(f"http://127.0.0.1:{port}/")
            check(page)
            browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
