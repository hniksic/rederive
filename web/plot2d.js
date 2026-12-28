// The 2D plot panes: uPlot for the frame, and everything a picture needs that a
// chart library has never heard of.
//
// What uPlot is here for is the furniture - the axes, their ticks and numbers,
// the ruling, the plot rectangle and the canvas - and it is very good at it.
// What it is not is a way to draw mathematics. A chart library holds one shared
// abscissa and wants it sorted, and neither is true of what this program draws:
// every curve is sampled adaptively over its own abscissa, and a parametric
// curve doubles back. So the series are empty and every stroke is drawn in a
// draw hook, on uPlot's own canvas, in uPlot's own coordinates. That is also
// where the polar grid, the region shading, the axis lines through the origin
// and the trace marker go, none of which a chart library has.
//
// Nothing here renders an expression and nothing here evaluates one. A curve's
// name is the one line Python wrote with the syntax writer; the reading under
// the trace marker, the sentence about a feature and the point sent home to the
// worksheet are all written where the numbers are, in the engine worker, and
// this file shows what it is handed. The one exception is the pointer readout,
// which is the coordinates of the pointer and not a value of anything.
//
// The samples never pass through the main thread's Python. The worker's Python
// sends them as typed arrays, they are drawn from here, and what goes back to
// the main thread's Python is the request number and whatever would not evaluate.
//
// Nor does this file own what a pane offers. The commands, their words, their
// keys and the order a menu stands them in are `plot/controls.py`'s, the same
// table the desktop's window renders; a pane is handed the ones this backend
// serves when it is made and the menu as it should currently read when a right
// click asks for one, and it answers with the name of a control. What is kept
// here is the view - the framing, the toggles, what the pointer is over - since
// a drag that had to ask Python where it was would be a drag nobody could use.
// The one thing kept here that a command needs is therefore handed over when
// the command runs: a gesture says where the view stood before it moved it, so
// that Back has a history to step through without a keystroke ever crossing.
//
// The dialogs are `plot/forms.py`'s in the same way, drawn by `forms.js`, and
// what is typed into one goes back as text - the parsing and the arithmetic are
// Python's, which is what lets a bound be written `-π` here as it is on a
// desktop.
//
// And what the picture is drawn *at* is `plot/appearance.py`'s: the ground, the
// ruling, the weight of a stroke, the trace marker, how far the arrow keys move
// it, how the polar grid is spaced. Those are the numbers a pane and the
// desktop's window have to agree about, so they are written once and handed
// over with `dress` before the first pane opens. What is left here is what only
// a page has: the wheel, the double click, the size a pane opens at.
//
// Copying and exporting are the one pair this file answers outright. A canvas
// has no painter path to write a vector file out of, so what leaves a pane is
// pixels, and the sentence Python says about it says so. What leaves is drawn
// on paper rather than on the pane's near-black, as the desktop's window draws
// it: a dark picture pasted into a document is a black rectangle.

import * as controls from './controls.js';
import * as sheets from './forms.js';
import * as keys from './keys.js';
import * as place from './place.js';
import * as sliders from './sliders.js';
import { Vector } from './vector.js';

// What the picture is drawn at, which is `plot/appearance.py`'s and arrives
// with `dress` below: the ground and the ruling, the weight of a stroke, the
// trace marker, how far the arrow keys move it, and how the polar grid is
// ruled. Not one of them is written here, because every one of them is a
// number this pane and the desktop's window have to agree about, and a number
// written twice is a number the two backends can drift apart on.
let look = null;

// The colors a picture that is *leaving* the pane is drawn in, which are the
// page's own: a white ground, every curve in the second color the plot list
// holds for it, and the numbers on the axes in black. A dark picture pasted
// into a document is a black rectangle, so what leaves is drawn the way it
// would be printed. The axes through the origin take `look.paper`, the one
// gray of the furniture that has to change to stay readable there; the ruling
// and the tick marks are left as they are, reading on either ground.
const PAPER = '#ffffff';
const PAPER_TEXT = '#000000';

// The muted gray of the chrome (`theme.py`'s MUTED), which the numbers along the
// axes are written in. A pane's chrome is the style sheet's, as the desktop's is
// `theme.py`'s, and this is the one of its colors the canvas itself writes with.
const MUTED = '#7d8595';

// How far a wheel zooms, and what one turn of one is worth in the units a page
// reports a scroll in.
//
// The factor is raised to the distance scrolled rather than applied whole per
// event, because a mouse fires one event per detent and a trackpad fires a
// stream of small ones: a step per event is right for the first and turns a
// short two-finger drag into a zoom of several hundred for the second. The
// desktop is proportional in the same way - pyqtgraph scales by 1.02 raised to
// the wheel's angle - but that rate is in Qt's eighth-of-a-degree units, which a
// page has no equivalent of, so the number here is this file's own and it is
// only the outcome that is comparable: one detent is 1.25 in a pane and 1.02^15,
// or 1.35, in a window.
//
// A page reports a scroll in pixels, in lines or in pages, and browsers differ
// on which; nothing measures a line or a page for us, so those two are
// what a line of text and a screenful of them come to. The cap is what stops one
// oversized event - a page of scroll, or a driver that batches a flick - from
// throwing the view away in a single frame.
const WHEEL_FACTOR = 1.25;
const WHEEL_DETENT_PX = 100;
const WHEEL_LINE_PX = 40;
const WHEEL_PAGE_PX = 800;
const WHEEL_MAX_DETENTS = 3;

// A trackpad pinch reaches a page as a wheel event with `ctrlKey` set though no
// key is down. Chromium makes a pinch that scales by s into deltaY = -100 ln s,
// so exp(deltaY / 100) is the zoom that keeps the picture under the fingers.
// No one event zooms further than the most one wheel event can.
const PINCH_PX = 100;
const PINCH_MAX_PX = PINCH_PX * Math.log(WHEEL_FACTOR ** WHEEL_MAX_DETENTS);

// How far past the picture, in pixels of the canvas, a line is drawn before it is cut
// off. A canvas computes in single precision and has a limit of its own to how far away
// a point may be: Chromium and Firefox draw nothing at all of a path that goes too far,
// not even the part in view, and a curve such as `EXP(x^3)*x^8` goes that far. The
// distance is well short of any such limit, and far enough out that neither the end of
// a line cut there nor the width of its stroke can show.
const BAND_PX = 10000;

// How the plot list is written into an exported picture: the size of the words
// and how far in from the corner they stand, in logical pixels. The card itself
// is a floating element and no part of the canvas, so an export that did not
// write the names would be a picture that had lost half of what it showed. The
// margin is the card's inset as well, so the picture that leaves the pane has
// its names where the pane has them.
const LEGEND_PX = 12;
const LEGEND_MARGIN_PX = 10;

// How big a fresh pane is. Where it is put is `place.js`'s, which both kinds of
// pane share so that they cascade off one another.
//
// The height is not a matter of taste. A fresh view is x in [-5, 5] with the
// ordinate following from equal scales, so what a pane opens showing is decided
// by the shape of its picture - and `plot/view.py` says that a browser opening
// on a different rectangle from a desktop would be two programs. The desktop
// window is 760 by 560 and gives 723 by 482 of that to the picture, a picture
// two thirds as tall as it is wide; a pane spends more of itself on chrome,
// having a title bar of its own that a window gets from the window manager and
// wider gutters for the numbers along its edges, so it has to stand taller to
// leave a picture of the same shape behind. These are the numbers that do: they
// leave about 640 by 427, which is two thirds, and `2*x + 3` traced at the
// middle of the view is on the picture here exactly as it is there.
const PANE_WIDTH = 720;
const PANE_HEIGHT = 590;

// The kinds, spelled as `plot/protocol.py` spells them. The page is told which
// kind a plot is and reads nothing else into it.
const CURVE = 'curve';
const FAMILY = 'family';
const PARAMETRIC = 'parametric';
const POLAR = 'polar';
const DATA = 'data';

// Which kinds a marker can ride, which a feature scan works on, and which are
// ridden at a parameter rather than at an abscissa. All three are
// `plot/protocol.py`'s answer: a region has no f(x) a marker could be at a point
// of, and a curve that doubles back has no abscissa that names one place on it.
const RIDEABLE = new Set([CURVE, FAMILY, PARAMETRIC, POLAR]);
const SCANNED = new Set([CURVE, FAMILY]);
const PARAMETRIZED = new Set([PARAMETRIC, POLAR]);

// How close together in time and in place two clicks have to be to be the one
// gesture that centers the view. The clicks counted are the releases `release`
// judges to be clicks, so two short pans never add up to a double click, as
// they would for `dblclick`, which follows any two clicks.
const DOUBLE_MS = 400;
const DOUBLE_PX = 6;

// The one place a plot pane is put, laid over the terminal and letting the
// pointer through everywhere it has no pane.
let root = null;
let landed = () => {};
let terminal = null;
// Whether the Ctrl key is really down, which a wheel event's `ctrlKey` cannot
// say: it is also set on a trackpad pinch.
let controlDown = false;

// Every open pane by its number, which is the number the plot session names it
// by at both ends. Exported because `main.js` hangs this module off
// `window.rederive`, where the console and a driving script can read what the
// page is actually showing; nothing in the program writes to it.
export const panes = new Map();

// The keyboard back to the terminal, as `files.js` does it for its buttons:
// the terminal is where the keys belong when no pane holds them.
function focus() {
  if (terminal !== null) keys.settle(terminal);
}

function surface() {
  if (root === null) {
    root = document.getElementById('panes');
  }
  return root;
}

// Holding on to a pointer for the length of a drag, so that a finger or a mouse
// that leaves the element it started on is still heard. A browser may refuse -
// a pointer it has already released is not one to capture - and a refusal is
// not worth an exception in the page: what capture buys is the end of the drag,
// not the drag.
function capture(element, event) {
  try {
    element.setPointerCapture(event.pointerId);
  } catch (refused) {
    /* the drag goes on without it, and ends wherever the element does */
  }
}

// -- what Python calls ---------------------------------------------------------

// Called by the page as it builds itself, so that a pane which closes while it
// holds the keyboard knows where to hand it back.
//
// The copy event is listened for here for a reason of its own. Ctrl+C reaches a
// pane as a `copy` and not as a key press: a page that cancels the keydown
// cancels the copy the browser was about to offer it, so the key ladder leaves
// the stroke alone and this is where it arrives. The listener is the document's
// because browsers differ on what a copy event is raised at (the focused element
// by the spec, where the selection is in Chromium), and it goes to the pane that
// has focus - which is also what keeps it away from the terminal, xterm.js having
// its own copy.
export function wire(term) {
  terminal = term;
  document.addEventListener('copy', (event) => {
    if (controls.editable(document.activeElement)) return;
    const pane = holding();
    if (pane !== null) pane._copied(event);
  });
  const control = (event) => {
    controlDown = event.ctrlKey;
  };
  const options = { capture: true, passive: true };
  document.addEventListener('keydown', control, options);
  document.addEventListener('keyup', control, options);
  window.addEventListener('blur', () => {
    controlDown = false;
  });
}

// What every pane is drawn at, handed over once before the first one opens.
// `plot/appearance.py` is where it is written down, for the desktop's windows
// and these panes alike.
export function dress(description) {
  look = description;
}

// The pane the keyboard is in, or null while it is anywhere else.
function holding() {
  for (const pane of panes.values()) {
    if (pane.element.contains(document.activeElement)) return pane;
  }
  return null;
}

// One pane, opened where the plot session asked for one. What comes back is
// what the session's window handle calls into: everything here is a method
// Python names, and nothing else on this side is reachable from there.
export function open(number, debounce, commands, strip, handlers) {
  const pane = new Pane(number, debounce, commands, strip, handlers);
  panes.set(number, pane);
  return pane;
}

// The one thing the page says that is about no pane in particular. The executor
// on the Python side is what it reaches, and hearing it is what lets the next
// sampling go out.
export function attend(handlers) {
  landed = handlers.landed;
}

// Every pane at once, for a program that is ending.
export function stop() {
  for (const pane of [...panes.values()]) pane.dismiss();
  panes.clear();
}

// One message off the engine worker. Everything the engine itself says is a
// pickle and belongs to Python; a sampling answer is typed arrays and belongs
// here, and the two are told apart by the field naming the pane.
export function heard(message) {
  if (message === null || typeof message !== 'object' || message.pane === undefined) {
    return;
  }
  const pane = panes.get(message.pane);
  if (pane !== undefined) pane.answered(message);
  // The acknowledgement goes out whether or not there was anything to draw:
  // it is what lets go of the request in flight, and a pane closed mid-sample
  // must not stop the queue.
  if (message.number !== undefined) landed(message.number, message.trouble || '');
}

// -- one pane -------------------------------------------------------------------

class Pane {
  constructor(number, debounce, commands, strip, handlers) {
    this.number = number;
    // How long the view has to stand still before the curves are sampled for
    // it, which is `plot/resample.py`'s figure and not this file's: long enough
    // that a drag is one re-sample rather than sixty, short enough that letting
    // go of the mouse feels like the end of the gesture.
    this.debounce = debounce;
    // What this pane offers, as `plot/controls.py` describes it: the keys, the
    // buttons and the words are read off this and are spelled nowhere here.
    this.commands = commands;
    // The parameter range as `plot/forms.py` describes it, which is the one
    // strip of fields a flat pane has.
    this.description = strip;
    this.say = handlers;
    this.plots = new Map();
    this.order = [];
    this.shown = { x0: -5, x1: 5, y0: -5, y1: 5 };
    this.polar = false;
    // Whether the two axes show the same number of units per pixel, which is
    // what a fresh pane opens on and what makes a circle round.
    this.equal = true;
    this.ruled = true;
    this.listed = true;
    this.tracing = null;
    this.traceAt = 0;
    this.tracePoint = null;
    // The chip beside the marker, made when the first one is drawn. An element
    // and not a stroke, so a redraw does not take it away the way it takes the
    // ring: whatever decides there is no marker has to put the chip away too.
    this.chipElement = null;
    // When and where the last click on the picture was, which is how the second
    // one is known to be the second.
    this.doubling = null;
    // Clicks on the picture and unused keys advance a demonstration.
    this.stepping = false;
    // Where the legend card was last put, so that a frame which did not move the
    // picture's corner does not touch the DOM.
    this.cardAt = null;
    // The traced point as the worker spelled it, which is what Ctrl+C carries
    // while the marker is up. null means a reading is pending, whereas
    // an empty string means there is no point and copy takes the picture.
    this.tracedText = '';
    this.features = null;
    this.message = '';
    this.reading = '';
    this.announce = '';
    this.revision = 0;
    this.applied = 0;
    this.scan = 0;
    this.rescan = false;
    this.traceX = 0;
    this.traceT = 0;
    this.featureBackwards = false;
    // Which plot the parameter range fields are about, or null while the pane
    // holds nothing with a parameter in it. Python says which.
    this.ranged = null;
    // The dialog now up over the pane, so that a second `Set range...` replaces
    // its own overlay rather than standing a second one on top of it.
    this.sheet = null;
    // Whether what is being drawn is going to leave the pane. Set for the one
    // redraw a photograph is taken off and cleared again before anything else
    // is painted, so the screen never shows the paper colors.
    this.papered = false;
    // The names on the two axes as a photograph has them, with no sign of a menu.
    this.labels = ['', ''];
    this._build();
    this._frame();
    this._home();
  }

  // -- the furniture ---------------------------------------------------------

  _build() {
    const pane = document.createElement('div');
    pane.className = 'plot-pane';
    pane.tabIndex = 0;
    place.pane(pane, PANE_WIDTH, PANE_HEIGHT);
    pane.innerHTML =
      '<div class="plot-bar"><span class="plot-title"></span>' +
      '<button class="plot-close" title="Close">×</button></div>' +
      '<div class="plot-tools"></div>' +
      '<div class="plot-canvas"><div class="plot-legend"></div></div>' +
      '<div class="plot-sliders"></div>' +
      '<div class="plot-status"><span class="plot-message"></span><span class="plot-readout"></span></div>';
    this.element = pane;
    this.bar = pane.querySelector('.plot-bar');
    this.titleText = pane.querySelector('.plot-title');
    this.tools = pane.querySelector('.plot-tools');
    this.canvas = pane.querySelector('.plot-canvas');
    this.card = pane.querySelector('.plot-legend');
    this.status = pane.querySelector('.plot-message');
    this.readout = pane.querySelector('.plot-readout');
    this.sliderLines = [];
    this.sliderRows = sliders.panel(
      pane.querySelector('.plot-sliders'), this.say, () => this.element.focus(),
      (by) => place.grow(this.element, by),
    );
    // The keyboard is taken back from the button before the command runs rather
    // than after it, so that a command which raises a dialog keeps the focus it
    // gives to the dialog's first field.
    this.buttons = controls.bar(this.tools, this.commands, (name) => {
      this.element.focus();
      this.say.command(name, null);
    });
    const clearing = document.createElement('span');
    clearing.className = 'plot-run';
    const divider = document.createElement('span');
    divider.className = 'plot-divider';
    const clear = this.buttons.get('clear');
    clear.before(clearing);
    clearing.append(divider, clear);
    // The names of the angle and the distance, which have no axes to stand on, beside
    // the button that makes the coordinates polar: the distance first.
    this.coordinateNames = [0, 1].map((at) => this._naming(at));
    for (const one of this.coordinateNames) {
      this.buttons.get('view.polar').after(one.element);
      one.show(null);
    }
    // The names on the axes, over the room uPlot leaves for its labels.
    this.axisNames = [0, 1].map((at) => this._naming(at));
    this.axisNames.forEach((one, at) => {
      one.element.classList.add('plot-axis', at ? 'up' : 'across');
      this.canvas.appendChild(one.element);
      one.show(null);
    });
    // The parameter range stands after the buttons and only while there is a
    // plot for it to be about: a range of nothing is not a control.
    this.range = sheets.strip(
      this.tools, this.description, () => this._ranged(),
      (which) => controls.naming(
        this.canvas,
        () => this.say.parameter(which),
        (name) => this.say.parametrize(which, name),
      ),
    );
    this.range.show(false);
    this.addParameter = controls.parameterAdder(this.tools, this.canvas, this.say);
    surface().appendChild(pane);
    pane.querySelector('.plot-close').addEventListener('click', () => {
      this.dismiss();
      this.say.closed();
    });
    pane.addEventListener('pointerdown', (event) => {
      this.raise(event.target);
      this.say.touched();
    }, true);
    pane.addEventListener('keydown', (event) => this._pressed(event));
    this._movable();
    this._watch();
    pane.focus();
  }

  // The names of one axis or polar coordinate, with their menu.
  _naming(at) {
    return controls.naming(
      this.canvas,
      () => this.say.axis(at),
      (name) => this.say.put(at, name),
      true,
    );
  }

  // Dragging by the title bar, which is what a pane has instead of a window
  // manager. Nothing here is a resize: the pane's own corner does that, and the
  // observer below hears about it.
  //
  // The pointer is captured by the bar, so the drag follows a finger or a mouse
  // that has left it, which every drag does, the bar being so short.
  //
  // The keyboard is handed over by hand, as it is over the picture: the press is
  // cancelled, and the pane takes the focus here rather than relying on the press
  // to give it.
  _movable() {
    let from = null;
    this.bar.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || event.target.tagName === 'BUTTON') return;
      from = { x: event.clientX, y: event.clientY, left: this.element.offsetLeft,
               top: this.element.offsetTop };
      capture(this.bar, event);
      this.element.focus();
      event.preventDefault();
    });
    this.bar.addEventListener('pointermove', (event) => {
      if (from === null) return;
      this.element.style.left = `${from.left + event.clientX - from.x}px`;
      this.element.style.top = `${from.top + event.clientY - from.y}px`;
    });
    const dropped = () => { from = null; };
    this.bar.addEventListener('pointerup', dropped);
    this.bar.addEventListener('pointercancel', dropped);
  }

  _watch() {
    const observer = new ResizeObserver(() => this._resized());
    observer.observe(this.canvas);
    this.observer = observer;
  }

  // uPlot lays the axes out only for another size, so where it is to do so `anew`
  // at the same one, it is given another first.
  _resized(anew = false) {
    const width = Math.max(this.canvas.clientWidth, 120);
    const height = Math.max(this.canvas.clientHeight, 120);
    if (this.plot === undefined) return;
    const before = this._picture();
    if (anew) this.plot.setSize({ width, height: height + 1 });
    this.plot.setSize({ width, height });
    if (this.initial) return this._home();
    const { x0, x1, y0, y1 } = this.shown;
    if (!this.equal) {
      this._look(x0, x1, y0, y1);
      return;
    }
    // With the scales locked, a picture of another shape shows more or less of
    // the plane at the scale it had, about the same middle. Reframing it to hold
    // what it was showing would grow one axis each time and shrink neither, so
    // that a phone turned on its side and back, or a keyboard that came up and
    // went, would leave the view zoomed out; this way the round trip comes back
    // to where it started.
    const after = this._picture();
    const unit = (x1 - x0) / before.wide;
    const middle = { x: (x0 + x1) / 2, y: (y0 + y1) / 2 };
    this.shown = {
      x0: middle.x - (unit * after.wide) / 2,
      x1: middle.x + (unit * after.wide) / 2,
      y0: middle.y - (unit * after.tall) / 2,
      y1: middle.y + (unit * after.tall) / 2,
    };
    this._scaled();
    this.moved();
  }

  // The picture's size in logical pixels, which is what the view is measured
  // against.
  _picture() {
    return {
      wide: Math.max(this.plot.bbox.width / devicePixelRatio, 1),
      tall: Math.max(this.plot.bbox.height / devicePixelRatio, 1),
    };
  }

  // uPlot with no series to speak of. The two it is given are the least it will
  // take, and neither is drawn: the data is a rectangle that keeps the library
  // happy while every scale it uses is set by hand.
  _frame() {
    const font = '11px "DejaVu Sans", "Liberation Sans", system-ui, sans-serif';
    const axis = {
      stroke: MUTED,
      font,
      // What the axis is a plot against, where Python has a name for it. Null
      // rather than empty, since an axis with a label of no words still takes
      // the room a label needs.
      label: null,
      labelFont: font,
      labelSize: 14,
      grid: { show: true, stroke: look.grid, width: 1 },
      ticks: { show: true, stroke: look.grid, width: 1, size: 4 },
    };
    this.plot = new uPlot(
      {
        width: Math.max(this.canvas.clientWidth, 120),
        height: Math.max(this.canvas.clientHeight, 120),
        padding: [10, 32, 4, 4],
        cursor: { show: false, drag: { x: false, y: false } },
        legend: { show: false },
        scales: { x: { time: false, auto: false }, y: { auto: false } },
        series: [{}, { show: false }],
        axes: [axis, { ...axis }],
        hooks: { draw: [(u) => this._draw(u)] },
      },
      [[0, 1], [0, 0]],
      this.canvas,
    );
    // Retain uPlot's splits and labels for vector export. Ask Python for
    // relative labels only when the interval is tiny compared with the offset.
    for (const axis of this.plot.axes) {
      const format = axis.values;
      axis.values = (u, values, index, space, step, ...args) => {
        let labels = format(u, values, index, space, step, ...args);
        if (values.length > 1 && Math.abs(values[0]) >= Math.abs(step) * 1e5) {
          const relative = this.say.ticks(values, step);
          if (relative.length) labels = relative;
        }
        axis.marks = values.map((value, i) => [value, labels[i]]);
        return labels;
      };
    }
    this.plot.root.style.background = look.ground;
    this._gestures(this.plot.over);
  }

  // The default framing is Python's - `plot/view.py` says what a fresh window
  // shows, and a browser opening on a different rectangle from a desktop would
  // be two programs. Every framing after this one arrives through `reframe`,
  // which is the same call with the numbers already worked out.
  _home() {
    this.initial = true;
    this._locked(true);
    const [x0, x1, y0, y1] = this.say.home(
      this.plot.bbox.width / devicePixelRatio,
      this.plot.bbox.height / devicePixelRatio,
    );
    this.shown = { x0, x1, y0, y1 };
    this._scaled();
    this.moved();
  }

  _scaled() {
    this.plot.setScale('x', { min: this.shown.x0, max: this.shown.x1 });
    this.plot.setScale('y', { min: this.shown.y0, max: this.shown.y1 });
  }

  // In front of the others, and still holding the keyboard. Moving an element
  // in the DOM takes it out and puts it back, and an element taken out is an
  // element blurred - so the pane that was just clicked would lose the keys the
  // click was meant to give it. Hence the check and the refocus.
  raise(target = null) {
    const layer = surface();
    if (layer.lastElementChild !== this.element) {
      layer.appendChild(this.element);
      if (controls.editable(target)) target.focus();
      else this.element.focus();
    }
  }

  // -- what the plot session calls -------------------------------------------

  // One more plot, `at` its place in the list, which one read again keeps.
  add(serial, spec, at) {
    this.degrees = spec.degrees;
    this._invalidateFeatures(serial);
    this.plots.set(serial, {
      serial,
      ...spec,
      xs: null,
      ys: null,
      // The parameter each sample came from, which only a curve ridden at one
      // has and which is how a click on such a curve names a place on it.
      ts: null,
      region: null,
      regionPaper: null,
      extent: null,
      bounds: null,
      generation: 0,
      fresh: false,
    });
    if (!this.order.includes(serial)) this.order.splice(at, 0, serial);
    this._relabel();
  }

  respec(serial, spec) {
    const plot = this.plots.get(serial);
    if (plot === undefined) return;
    if (plot.hidden && !spec.hidden) plot.fade = performance.now();
    const changed = plot.kind !== spec.kind;
    Object.assign(plot, spec);
    if (this.tracing === serial && (changed || PARAMETRIZED.has(plot.kind))) {
      this.traceAt = PARAMETRIZED.has(plot.kind) ? this.traceT : this.traceX;
    }
    this._invalidateFeatures(serial);
    // Read in other coordinates, a traced curve may be one no marker can ride.
    if (this.tracing === serial && (plot.hidden || !RIDEABLE.has(plot.kind))) this._traceOff();
    this._relabel();
    this.plot.redraw();
  }

  remove(serial) {
    this._invalidateFeatures(serial);
    this.plots.delete(serial);
    this.order = this.order.filter((one) => one !== serial);
    if (this.tracing === serial) this._traceOff();
    this._relabel();
    this.plot.redraw();
  }

  // A sampling has been asked for. What is worth remembering is which one, so
  // that an answer about a view that has moved on can be dropped.
  starting(serial, generation, fresh) {
    const plot = this.plots.get(serial);
    if (plot === undefined) return;
    this._invalidateFeatures(serial);
    if (serial === this.tracing) this.tracedText = null;
    plot.generation = generation;
    plot.fresh = plot.fresh || fresh;
  }

  // `quietly` is a step of a demonstration: the pane is shown and raised, and
  // the keyboard goes back to the terminal rather than to it. Given back rather
  // than never taken, because a pane takes it in more than one place - a pane
  // built for this plot focuses itself, and so does raising one.
  present(quietly) {
    this.element.style.display = '';
    this.raise();
    this.stepping = Boolean(quietly);
    if (quietly) focus();
    else this.element.focus();
  }

  // The demonstration is over, and a click on the picture is the pane's again.
  released() {
    this.stepping = false;
  }

  retitle(title, current) {
    this.titleText.textContent = title;
    this.element.classList.toggle('current', Boolean(current));
  }

  // What the axes are plots against, as Python worked it out off the plot list.
  // The room uPlot leaves for an axis depends on whether it has a label, so a
  // name that comes or goes lays the picture out again rather than merely redrawing
  // it - and one that did neither does neither.
  //
  // On the screen the names are elements, `tags`, since they drop menus. uPlot draws
  // a label only in a photograph, and keeps its room otherwise.
  named(across, up, tags) {
    this.labels = [across, up];
    this.axisNames.forEach((one, at) => one.show(tags[at]));
    const rooms = this.axisNames.map(({ element }) => (element.textContent ? ' ' : null));
    const changed = this.plot.axes.some((axis, at) => axis.label !== rooms[at]);
    this.plot.axes.forEach((axis, at) => { axis.label = rooms[at]; });
    if (changed) this._resized(true);
  }

  // The names of the angle and the distance, none while the coordinates are not polar.
  coordinates(tags) {
    this.coordinateNames.forEach((one, at) => one.show(tags[at]));
  }

  // Which plot the parameter range fields are about, under what name, and the
  // two bounds as Python spells them. Nothing on this side writes a number into
  // a field: what stands there is what the range came back as.
  parametrized(serial, tags, low, high, add) {
    this.addParameter.show(add);
    this.ranged = serial === null || serial === undefined ? null : serial;
    this.range.show(this.ranged !== null);
    if (this.ranged === null) return;
    this.range.names[0].show(tags[0]);
    const fields = this.range.fields;
    if (!fields.get('low').matches(':focus')) fields.get('low').value = low;
    if (!fields.get('high').matches(':focus')) fields.get('high').value = high;
  }

  // The sliders under the picture, as Python says they stand, and the lines that say
  // their values in a picture that leaves the pane.
  sliders(rows, lines) {
    this.sliderRows.show(rows);
    this.sliderLines = lines;
  }

  // Look at exactly this rectangle, with the scales locked or not as the
  // framing that asked for it left them. Every framing Python decides - the
  // history, the four typed bounds, Home - arrives here.
  reframe(x0, x1, y0, y1, equal, initial) {
    this.initial = initial;
    this._locked(Boolean(equal));
    this._look(x0, x1, y0, y1);
  }

  // The `1:1` button: hold the two axes to the same scale, or let them go.
  equalize() {
    this._locked(!this.equal, true);
    const { x0, x1, y0, y1 } = this.shown;
    this._look(x0, x1, y0, y1);
  }

  // One form, put up over the pane and filled with the values it opens on.
  // What is asked for and in what words is Python's; what comes back is the
  // text, in the order the description lists the fields.
  variables(sections, scope, message) {
    if (!this.variableEditor) {
      this.variableEditor = sheets.variables(this.element, this.say, scope, () => {
        this.variableEditor = null;
        this.say.variablesClosed();
      });
    }
    this.variableEditor.present(sections, message);
  }

  ask(form, values) {
    if (this.sheet !== null) this.sheet.close();
    this.sheet = sheets.ask(
      this.element,
      form,
      values,
      (said, role) => this.say.typed(form.name, said, role),
      () => {
        this.sheet = null;
        // The keyboard goes back to the pane, which is where it was before the
        // menu that raised the dialog took it away.
        this.element.focus();
      },
    );
  }

  // The view as Python reads it: four bounds and the size of the canvas, which
  // is the tolerance every sampling is measured against.
  view() {
    return [
      this.shown.x0,
      this.shown.x1,
      this.shown.y0,
      this.shown.y1,
      this.plot.bbox.width / devicePixelRatio,
      this.plot.bbox.height / devicePixelRatio,
    ];
  }

  // -- the picture, off the pane ----------------------------------------------

  // The command's copy, which is what the menu entry reaches. The key reaches
  // `_copied` below instead, and both end on the same two roads: a traced point
  // is text, and everything else is the picture.
  copy() {
    if (this.tracedText === null) return;
    const text = this.tracedText;
    if (!text) {
      this._copyImage();
      return;
    }
    const clipboard = navigator.clipboard;
    if (clipboard === undefined || clipboard.writeText === undefined) {
      this.say.copied(text, 'navigator.clipboard is unavailable');
      return;
    }
    clipboard.writeText(text).then(
      () => this.say.copied(text, ''),
      (refused) => this.say.copied(text, String(refused)),
    );
  }

  // Ctrl+C, arriving as the event it has to arrive as. The default is cancelled
  // because what is put in the event's clipboardData reaches the clipboard only
  // when it is, and so that a selection elsewhere on the page is not copied in
  // place of the picture.
  //
  // A traced point goes through the event's own clipboard, which is the road
  // that needs no permission of anybody: the browser is offering to be written
  // into, and text is what it will take. A picture goes through
  // `navigator.clipboard` instead, which is granted or refused, and a refusal is
  // a sentence and not a silence.
  _copied(event) {
    if (controls.evented(this.commands, 'copy') === null) return;
    event.preventDefault();
    if (this.tracedText === null) return;
    const text = this.tracedText;
    if (text && event.clipboardData !== null) {
      event.clipboardData.setData('text/plain', text);
      this.say.copied(text, '');
      return;
    }
    this._copyImage();
  }

  _copyImage() {
    const clipboard = navigator.clipboard;
    if (typeof ClipboardItem === 'undefined' || clipboard === undefined
        || clipboard.write === undefined) {
      this.say.copied('', 'ClipboardItem is unavailable');
      return;
    }
    this._photograph().then((shot) => {
      shot.toBlob((blob) => {
        if (blob === null) {
          this.say.copied('', 'canvas.toBlob gave nothing');
          return;
        }
        clipboard.write([new ClipboardItem({ 'image/png': blob })]).then(
          () => this.say.copied('', ''),
          (refused) => this.say.copied('', String(refused)),
        );
      }, 'image/png');
    }, (refused) => this.say.copied('', String(refused)));
  }

  // Export, which in a tab is a download: an object URL and a link clicked from
  // here, since that is the only way a file leaves a page.
  //
  // Ctrl-S downloads PNG. The Export submenu also offers SVG.
  async export(svg = false) {
    const name = 'plot' + this.number + (svg ? '.svg' : '.png');
    try {
      const shot = svg ? await this._vector() : await this._photograph();
      const blob = svg ? shot.blob() : await new Promise((resolve) => shot.toBlob(resolve));
      if (!blob) throw new Error('Empty image');
      const address = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = address;
      link.download = name;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(address), 0);
      this.say.exported(name, shot.width, shot.height, '');
    } catch (error) {
      this.say.exported(name, 0, 0, String(error));
    }
  }

  _vector() {
    return this._onPaper(() => {
      const ctx = new Vector(this.plot, devicePixelRatio, PAPER, PAPER_TEXT);
      this._draw(this.plot, ctx);
      this._namePlots(ctx, devicePixelRatio);
      return ctx;
    });
  }

  // The pane as one image: the ground it is drawn on, the picture, and the
  // names of what is in it, all in the colors a picture is read on paper in.
  //
  // The ground is painted rather than inherited - the canvas itself is
  // transparent and the color is the element's - so a picture pasted into a
  // document is not a picture of white curves on nothing. The legend is a card
  // floating over the canvas rather than anything drawn into it, so the names
  // are written on afterwards, exactly as the desktop's export writes them.
  _photograph() {
    return this._onPaper(() => {
      const source = this.plot.ctx.canvas;
      const shot = document.createElement('canvas');
      shot.width = source.width;
      shot.height = source.height;
      const ctx = shot.getContext('2d');
      ctx.fillStyle = PAPER;
      ctx.fillRect(0, 0, shot.width, shot.height);
      ctx.drawImage(source, 0, 0);
      this._namePlots(ctx, devicePixelRatio);
      return shot;
    });
  }

  // The pane in paper colors for as long as a photograph takes, which is
  // `plot/qt/window2d.py`'s `_on_paper` on a canvas.
  //
  // What the curves, the shading and the axes through the origin are drawn in
  // the pane reads off `papered` as it draws them. What the numbers along the
  // axes are drawn in is uPlot's, so its two strokes are swapped and put back.
  //
  // The picture is waited for rather than assumed: uPlot commits a redraw in a
  // microtask rather than in the call, and a photograph taken in the call
  // would be a photograph of the colors the pane had before. Waiting for a
  // microtask is not waiting for a frame - the two swaps still fall between
  // two paints - so the file is on paper and the pane on the screen stays dark
  // throughout, exactly as the desktop's window does.
  async _onPaper(take) {
    const strokes = this.plot.axes.map((axis) => axis.stroke);
    const rooms = this.plot.axes.map((axis) => axis.label);
    this.papered = true;
    this.plot.axes.forEach((axis, at) => {
      axis.stroke = () => PAPER_TEXT;
      if (axis.label !== null) axis.label = this.labels[at] || ' ';
    });
    this.plot.redraw(false, true);
    try {
      await null;
      return take();
    } finally {
      this.papered = false;
      this.plot.axes.forEach((axis, at) => {
        axis.stroke = strokes[at];
        axis.label = rooms[at];
      });
      this.plot.redraw(false, true);
    }
  }

  _namePlots(ctx, ratio) {
    if (!this.listed || this.order.length === 0) return;
    const size = LEGEND_PX * ratio;
    ctx.save();
    ctx.font = `${size}px "DejaVu Sans", "Liberation Sans", system-ui, sans-serif`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    let down = LEGEND_MARGIN_PX * ratio;
    for (const serial of this.order) {
      const plot = this.plots.get(serial);
      if (plot === undefined || plot.hidden) continue;
      ctx.fillStyle = this._ink(plot);
      ctx.fillText(plot.name, LEGEND_MARGIN_PX * ratio, down);
      down += size * 1.4;
    }
    ctx.fillStyle = PAPER_TEXT;
    for (const line of this.sliderLines) {
      ctx.fillText(line, LEGEND_MARGIN_PX * ratio, down);
      down += size * 1.4;
    }
    ctx.restore();
  }

  dismiss() {
    this.variableEditor?.close();
    controls.dismiss(this.element);
    if (this.animation) cancelAnimationFrame(this.animation);
    if (this.sheet !== null) this.sheet.close();
    // Where the keys go next. A pane that had them - the close button it was
    // shut with is inside it - would otherwise leave them on nothing, and the
    // program would look as though it had stopped listening.
    const held = this.element.contains(document.activeElement);
    if (this.observer) this.observer.disconnect();
    if (this.plot) this.plot.destroy();
    this.element.remove();
    panes.delete(this.number);
    if (held) focus();
  }

  // -- what the worker says ---------------------------------------------------

  answered(message) {
    if (message.reply === 'trace') return this._readTrace(message);
    if (message.reply === 'features') return this._readFeatures(message);
    const plot = this.plots.get(message.plot);
    if (plot === undefined || message.generation !== plot.generation) return;
    if (message.trouble) {
      this.said(`${plot.label}: ${message.trouble}`);
      return;
    }
    if (message.shape === 'region') {
      // Both washes at once, the truth grid being what either is made of and
      // arriving only here. Made once when the samples land rather than once a
      // frame, since a drag redraws sixty times over a grid the worker sent
      // once - and a picture leaving the pane has its own wash ready.
      plot.region = shading(message, plot.color);
      plot.regionPaper = shading(message, plot.paper);
      plot.extent = message.extent;
      plot.mask = message.mask;
      plot.xs = null;
      plot.ts = null;
    } else {
      plot.xs = typed(message.xs, plot.label);
      plot.ys = typed(message.ys, plot.label);
      plot.ts = message.ts ? typed(message.ts, plot.label) : null;
      plot.bounds = message.bounds && message.bounds.length ? message.bounds : null;
      if (message.trange) {
        plot.trange = message.trange;
        // The range came back with the arrays, so this side is the first to
        // know it; what the fields say about it is Python's to spell, as every
        // other number in a field of this pane is.
        this.say.spanned(
          plot.serial, message.trange[0], message.trange[1], message.spelled || [],
        );
      }
    }
    if (!message.partial && plot.fresh) {
      plot.fresh = false;
      this._fit(plot, message);
    }
    if (message.words) this.said(message.words);
    this.plot.redraw();
    if (!message.partial && this.tracing === plot.serial) this._retrace();
  }

  _readTrace(message) {
    const plot = this.plots.get(message.plot);
    if (!plot || plot.hidden || this.tracing !== plot.serial ||
        message.generation !== plot.generation || message.revision <= this.applied ||
        message.revision > this.revision) return;
    const latest = message.revision === this.revision;
    if (latest && message.at !== this.traceAt) return;
    // During a held key the worker can stay one or more positions behind.
    // Draw each newer reading without moving the requested position backwards
    // or making an intermediate point available to copy or send home.
    this.applied = message.revision;
    this.tracePoint = message.found ? { x: message.x, y: message.y } : null;
    this.reading = message.found ? message.words : '';
    if (!latest) {
      if (!this.announce) this.said(message.words);
      this.plot.redraw();
      return;
    }
    if (message.found) this.traceX = message.x;
    this.tracedText = message.point || '';
    // A feature was asked for by moving the marker to it, so the reading comes
    // back after the sentence that named it; the sentence is what the status
    // line is for and wins where there is one.
    this.said(this.announce || message.words);
    this.announce = '';
    this.plot.redraw();
  }

  _invalidateFeatures(serial = this.tracing) {
    // A changed crossing curve calls for a fresh scan when the current
    // one lands. A change to the traced curve or view cancels it.
    if (serial === this.tracing) this.scan += 1;
    else this.rescan = true;
    this.features = null;
  }

  _readFeatures(message) {
    const plot = this.plots.get(message.plot);
    if (!plot || plot.hidden || plot.serial !== this.tracing ||
        message.generation !== plot.generation || message.revision !== this.scan) return;
    if (this.rescan) return this.snap(this.featureBackwards);
    if (message.words) return this.said(message.words);
    this.features = { generation: message.generation, found: message.features };
    this._step(this.featureBackwards);
  }

  said(text) {
    this.message = text || '';
    this.status.textContent = this.message;
  }

  // -- drawing ----------------------------------------------------------------

  // What one plot is drawn in: the color it is read on the screen in, or the
  // one it is read on paper in while a picture is being taken. Both are the
  // plot list's own, so a curve copied out of a pane is the color the same
  // curve copied out of a window is.
  _ink(plot) {
    return this.papered ? plot.paper : plot.color;
  }

  _draw(u, ctx = u.ctx) {
    const ratio = devicePixelRatio;
    this._placeCard(u);
    ctx.save();
    ctx.beginPath();
    ctx.rect(u.bbox.left, u.bbox.top, u.bbox.width, u.bbox.height);
    ctx.clip();
    if (this.polar && this.ruled) this._polarGrid(u, ctx, ratio);
    const now = performance.now();
    let fading = false;
    const opacity = (plot) => {
      if (this.papered || plot.fade === undefined) return 1;
      const progress = (now - plot.fade) / look.fadeMs;
      if (progress >= 1) {
        delete plot.fade;
        return 1;
      }
      fading = true;
      return 1 - (1 - progress) ** 2;
    };
    this._axisLines(u, ctx, ratio);
    for (const serial of this.order) {
      const plot = this.plots.get(serial);
      if (plot === undefined || plot.hidden) continue;
      if (plot.region !== null) {
        ctx.globalAlpha = opacity(plot);
        this._region(u, ctx, plot);
      }
    }
    for (const serial of this.order) {
      const plot = this.plots.get(serial);
      if (plot === undefined || plot.hidden || plot.xs === null) continue;
      ctx.globalAlpha = opacity(plot);
      if (plot.kind === DATA) this._points(u, ctx, plot, ratio);
      else this._stroke(u, ctx, plot, ratio);
    }
    if (fading && !this.animation) {
      this.animation = requestAnimationFrame(() => {
        this.animation = null;
        this.plot.redraw();
      });
    }
    ctx.globalAlpha = 1;
    this._marker(u, ctx, ratio);
    ctx.restore();
  }

  // The card in the top left corner of the picture, which is the corner
  // `Window2D._place_legend` puts the desktop's card in. Not the corner of the
  // pane: how far in the picture starts depends on how wide the numbers down the
  // left edge have made the axis, and that changes as the view moves - so the
  // inset is worked out here, where the layout is known, rather than written
  // into the stylesheet. Only when it has moved, since this runs once a frame.
  _placeCard(u) {
    const ratio = devicePixelRatio;
    const left = Math.round(u.bbox.left / ratio + LEGEND_MARGIN_PX);
    const top = Math.round(u.bbox.top / ratio + LEGEND_MARGIN_PX);
    if (this.cardAt !== null && this.cardAt.left === left && this.cardAt.top === top) {
      return;
    }
    this.cardAt = { left, top };
    this.card.style.left = `${left}px`;
    this.card.style.top = `${top}px`;
  }

  // The axis lines go through the origin, because that is where mathematics
  // puts them, and at the edge nearest it where the view is framed away - the
  // clamp is `plot/view.py`'s `axis_at`, which is one expression and is written
  // here rather than asked for once per frame.
  _axisLines(u, ctx, ratio) {
    const across = (this.shown.x1 - this.shown.x0) / Math.max(u.bbox.width / ratio, 1);
    const up = (this.shown.y1 - this.shown.y0) / Math.max(u.bbox.height / ratio, 1);
    const at = (low, high, pixel) => Math.min(Math.max(0, low + pixel), high - pixel);
    ctx.save();
    ctx.strokeStyle = this.papered ? look.paper : look.axis;
    ctx.lineWidth = ratio;
    ctx.beginPath();
    const x = u.valToPos(at(this.shown.x0, this.shown.x1, across), 'x', true);
    const y = u.valToPos(at(this.shown.y0, this.shown.y1, up), 'y', true);
    ctx.moveTo(x, u.bbox.top);
    ctx.lineTo(x, u.bbox.top + u.bbox.height);
    ctx.moveTo(u.bbox.left, y);
    ctx.lineTo(u.bbox.left + u.bbox.width, y);
    ctx.stroke();
    ctx.restore();
  }

  // The rings and spokes a polar picture is read against. The curve is sampled
  // as x = r cos θ, y = r sin θ where the numbers are, and what is left here is
  // a few dozen lines of arcs.
  //
  // Both are loci in the plane rather than shapes on the screen: a ring is one
  // value of r and a spoke one value of θ, so each is measured in the two units
  // the view is drawn at. With the scales locked equal - which is what a pane
  // opens at - the two are one number and the rings are circles. With them
  // released a ring is an ellipse, because that is where constant r is when a
  // unit across is not a unit up, and a circle drawn there would be a ring
  // nobody could read a radius off.
  //
  // The desktop window draws the same picture on the same rule; see
  // `plot/qt/window2d.py`'s `_PolarGrid`.
  _polarGrid(u, ctx, ratio) {
    const reach = Math.max(
      Math.abs(this.shown.x0), Math.abs(this.shown.x1),
      Math.abs(this.shown.y0), Math.abs(this.shown.y1),
    );
    const step = ruled(reach);
    if (!(step > 0)) return;
    const origin = { x: u.valToPos(0, 'x', true), y: u.valToPos(0, 'y', true) };
    const across = Math.abs(u.valToPos(step, 'x', true) - origin.x);
    const up = Math.abs(u.valToPos(step, 'y', true) - origin.y);
    // Rings closer together than a couple of pixels are a wash rather than a
    // grid, and a wash over the picture is worse than no grid at all.
    if (!(Math.min(across, up) > look.polar.closest)) return;
    ctx.save();
    ctx.strokeStyle = look.grid;
    ctx.lineWidth = ratio;
    for (let ring = 1; ring <= Math.floor(reach / step) + 1; ring += 1) {
      ctx.beginPath();
      ctx.ellipse(origin.x, origin.y, ring * across, ring * up, 0, 0, 2 * Math.PI);
      ctx.stroke();
    }
    const far = Math.hypot(u.bbox.width, u.bbox.height);
    for (let turn = 0; turn < look.polar.spokes; turn += 1) {
      const angle = (turn * 2 * Math.PI) / look.polar.spokes;
      const dx = across * Math.cos(angle);
      const dy = -up * Math.sin(angle);
      const length = Math.hypot(dx, dy) || 1;
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(origin.x + (far * dx) / length, origin.y + (far * dy) / length);
      ctx.stroke();
    }
    ctx.restore();
  }

  // One stroke, with a gap wherever the samples say there is one. A NaN is how
  // the sampler marks a jump, a pole and the end of a contour's path, and a
  // canvas that was handed one would quietly join the two sides of it - so the
  // path is broken here and started again on the far side.
  //
  // It is broken as well where the curve is outside the band around the picture,
  // each segment being cut to the band before the canvas sees it. Cut rather than
  // left out, since the segment that leaves the view is drawn up to its edge, and
  // cut rather than its far end moved nearer, since that would turn the segment.
  _stroke(u, ctx, plot, ratio) {
    ctx.save();
    ctx.strokeStyle = this._ink(plot);
    ctx.lineWidth = look.stroke * ratio;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    const band = around(u);
    // The last sample, or null after a gap, and where the path now ends.
    let last = null;
    let pen = null;
    const xs = plot.xs;
    const ys = plot.ys;
    for (let index = 0; index < xs.length; index += 1) {
      const x = xs[index];
      const y = ys[index];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        last = null;
        continue;
      }
      const at = [u.valToPos(x, 'x', true), u.valToPos(y, 'y', true)];
      const kept = last === null ? null : cut(band, last, at);
      if (kept !== null) {
        const [from, to] = kept;
        if (from !== pen) ctx.moveTo(from[0], from[1]);
        ctx.lineTo(to[0], to[1]);
        pen = to;
      }
      last = at;
    }
    ctx.stroke();
    ctx.restore();
  }

  _points(u, ctx, plot, ratio) {
    if (plot.connected) this._stroke(u, ctx, plot, ratio);
    ctx.save();
    ctx.fillStyle = this._ink(plot);
    const radius = (plot.size / 2) * ratio;
    for (let index = 0; index < plot.xs.length; index += 1) {
      const x = plot.xs[index];
      const y = plot.ys[index];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      ctx.beginPath();
      ctx.arc(u.valToPos(x, 'x', true), u.valToPos(y, 'y', true), radius, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();
  }

  // A region is the shading the worker's truth grid was turned into, stretched
  // over the rectangle it was evaluated on. Stretched rather than resampled on
  // purpose: the boundary of a region is only known to the grid's accuracy, and
  // a fill drawn sharper than that would be claiming more than was computed.
  _region(u, ctx, plot) {
    const off = this.papered ? plot.regionPaper : plot.region;
    const [x0, x1, y0, y1] = plot.extent;
    const left = u.valToPos(x0, 'x', true);
    const right = u.valToPos(x1, 'x', true);
    const top = u.valToPos(y1, 'y', true);
    const bottom = u.valToPos(y0, 'y', true);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, left, top, right - left, bottom - top);
    ctx.restore();
  }

  // A ring rather than a dot, so the curve goes on through the point it names;
  // a dashed hairline down to the abscissa, because half of what a reading means
  // is where along the axis it is; and the chip, which says what the status line
  // says without the eye having to travel to the bottom of the pane for it.
  //
  // Every way out of here puts the chip away, since every way out is a frame
  // with no marker in it: trace let go of, the traced curve removed, a reading
  // not answered yet. The ring and the hairline need no such thing - they are
  // strokes, and the frame they are not drawn in is a frame without them.
  _marker(u, ctx, ratio) {
    const plot = this.tracing === null ? undefined : this.plots.get(this.tracing);
    if (plot === undefined || this.tracePoint === null) {
      if (this.chipElement !== null) this.chipElement.style.display = 'none';
      return;
    }
    const px = u.valToPos(this.tracePoint.x, 'x', true);
    const py = u.valToPos(this.tracePoint.y, 'y', true);
    ctx.save();
    ctx.strokeStyle = this._ink(plot);
    ctx.globalAlpha = look.marker.hairline;
    ctx.setLineDash([4 * ratio, 4 * ratio]);
    ctx.lineWidth = ratio;
    // Either end can be far outside the view: the point where the curve has run off
    // it, and the axis where the view is a small one a long way up.
    const line = cut(around(u), [px, py], [px, u.valToPos(0, 'y', true)]);
    if (line !== null) {
      ctx.beginPath();
      ctx.moveTo(line[0][0], line[0][1]);
      ctx.lineTo(line[1][0], line[1][1]);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.lineWidth = look.marker.width * ratio;
    ctx.beginPath();
    ctx.arc(px, py, (look.marker.size / 2) * ratio, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
    if (!this.papered) this._chip(u, px, py, plot);
  }

  // The chip stands beside the point and says what the status line says,
  // without the eye having to travel to the bottom of the pane for it. The
  // name of the curve is left off - the legend and the status line both say
  // which curve is being ridden, and the chip has room for numbers.
  _chip(u, px, py, plot) {
    const chip = this.chipElement || (this.chipElement = this._chipElement());
    const ratio = devicePixelRatio;
    const left = u.bbox.left / ratio;
    const top = u.bbox.top / ratio;
    const right = left + u.bbox.width / ratio;
    const bottom = top + u.bbox.height / ratio;
    // A point off the picture takes its chip with it. The ring and the hairline
    // are drawn on the canvas inside the clip the picture is drawn in, so they
    // simply leave the view the way the desktop's do; the chip is an element and
    // an element let out of the picture is drawn over the numbers along the axes.
    // The reading is on the status line either way, so a marker off the picture is
    // one whose value can still be read - just not beside a point nobody can see.
    const showing = this.reading &&
      px >= u.bbox.left && px <= u.bbox.left + u.bbox.width &&
      py >= u.bbox.top && py <= u.bbox.top + u.bbox.height;
    if (!showing) {
      chip.style.display = 'none';
      return;
    }
    chip.style.display = '';
    chip.style.color = plot.color;
    chip.textContent = this.reading.split('   ').slice(1).join('\n');
    // Up and to the right of the marker, which is where the pointer is not, and
    // around to the other side wherever that would put it off the picture. A
    // point too near a corner for either side to fit gets a chip pushed back
    // inside instead: a chip over its own ring can still be read, and one over
    // the numbers along the edge cannot.
    const beside = px / ratio + look.marker.chip + chip.offsetWidth > right
      ? px / ratio - look.marker.chip - chip.offsetWidth
      : px / ratio + look.marker.chip;
    const above = py / ratio - look.marker.chip - chip.offsetHeight < top
      ? py / ratio + look.marker.chip
      : py / ratio - look.marker.chip - chip.offsetHeight;
    chip.style.left = `${clamp(beside, left, Math.max(right - chip.offsetWidth, left))}px`;
    chip.style.top = `${clamp(above, top, Math.max(bottom - chip.offsetHeight, top))}px`;
  }

  _chipElement() {
    const chip = document.createElement('div');
    chip.className = 'plot-chip';
    this.canvas.appendChild(chip);
    return chip;
  }

  _relabel() {
    if (!this.listed || this.order.length === 0) {
      this.card.style.display = 'none';
      return;
    }
    this.card.style.display = '';
    this.card.textContent = '';
    for (const serial of this.order) {
      const plot = this.plots.get(serial);
      if (plot === undefined) continue;
      const row = document.createElement('div');
      row.className = 'plot-row';
      row.classList.toggle('hidden', plot.hidden);
      row.style.opacity = plot.hidden ? look.faded : 1;
      const swatch = document.createElement('span');
      swatch.className = 'plot-swatch';
      swatch.style.background = plot.color;
      const name = document.createElement('span');
      name.className = 'plot-name';
      // What the app wrote, cut to a line by Python, in the plot's color as on
      // the desktop. Nothing here renders any part of an expression.
      name.textContent = plot.name;
      name.style.color = plot.color;
      row.append(swatch, name);
      // The left button takes a curve out of the picture and puts it back; the
      // right one opens the menu about that curve, which is the same menu the
      // canvas offers about whatever a click there was over.
      row.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        event.stopPropagation();
        this.element.focus();
        if (event.button === 0) this.say.hide(serial, !plot.hidden);
      });
      row.addEventListener('contextmenu', (event) => {
        event.preventDefault();
        event.stopPropagation();
        this._card(event, serial);
      });
      this.card.appendChild(row);
    }
  }

  // -- the mouse ---------------------------------------------------------------

  // Pointer events rather than mouse ones, which is the whole of what a finger
  // needs from a flat picture: the same handler hears a mouse, a finger and a
  // pen, and a drag that leaves the picture is still delivered because the
  // pointer is captured. The one gesture a finger has that a mouse has not is
  // the second finger, and it is what a touch screen has instead of the wheel.
  _gestures(over) {
    let panning = null;
    let banding = null;
    //: Where every pointer now down on the picture is, which is how a pan
    //: knows it has become a pinch.
    const down = new Map();
    let pinch = null;
    const spread = () => {
      const [first, second] = [...down.values()];
      return {
        apart: Math.hypot(first.x - second.x, first.y - second.y),
        x: (first.x + second.x) / 2,
        y: (first.y + second.y) / 2,
      };
    };
    over.addEventListener('contextmenu', (event) => event.preventDefault());
    over.addEventListener('pointerdown', (event) => {
      this.element.focus();
      down.set(event.pointerId, { x: event.offsetX, y: event.offsetY });
      capture(over, event);
      if (down.size === 2) {
        // A second finger is a pinch and not a pan, so whatever the first one
        // had started is given up rather than left half done.
        panning = null;
        banding = null;
        this._band(null);
        pinch = spread();
        this._remember();
        event.preventDefault();
        return;
      }
      // The middle button pans as the left does, as in the desktop's window and
      // in both kinds of 3D view, but only a left press makes a click.
      if (event.button === 0 || event.button === 1) {
        panning = {
          x: event.offsetX, y: event.offsetY, view: { ...this.shown },
          button: event.button, moved: false,
        };
      } else if (event.button === 2) {
        banding = { x: event.offsetX, y: event.offsetY, moved: 0 };
        this._band(banding);
      }
      event.preventDefault();
    });
    over.addEventListener('pointermove', (event) => {
      if (down.has(event.pointerId)) {
        down.set(event.pointerId, { x: event.offsetX, y: event.offsetY });
      }
      if (pinch !== null && down.size === 2) {
        const now = spread();
        if (pinch.apart > 0 && now.apart > 0) {
          this._zoom(pinch.apart / now.apart, now.x, now.y, over);
        }
        pinch = now;
        return;
      }
      if (panning !== null) {
        if (!panning.moved) {
          const moved = Math.abs(event.offsetX - panning.x) + Math.abs(event.offsetY - panning.y);
          if (moved <= look.slop) return;
          panning.moved = true;
          this._remember();
        }
        const across = (this.shown.x1 - this.shown.x0) / over.clientWidth;
        const up = (this.shown.y1 - this.shown.y0) / over.clientHeight;
        const dx = (event.offsetX - panning.x) * across;
        const dy = (event.offsetY - panning.y) * up;
        this._look(
          panning.view.x0 - dx, panning.view.x1 - dx,
          panning.view.y0 + dy, panning.view.y1 + dy,
        );
        return;
      }
      if (banding !== null) {
        banding.moved = Math.max(
          banding.moved,
          Math.abs(event.offsetX - banding.x) + Math.abs(event.offsetY - banding.y),
        );
        this._band(banding, event.offsetX, event.offsetY);
        return;
      }
      this._pointed(event.offsetX, event.offsetY);
    });
    // A gesture is over before it is acted on, rather than after. What the
    // release comes to - a rectangle to look at, or a menu - can be a long way
    // from here, and a band still on the picture because something along that
    // road went wrong would follow the pointer about with no button held.
    const release = (event) => {
      down.delete(event.pointerId);
      if (down.size < 2) pinch = null;
      const banded = banding;
      const panned = panning;
      panning = null;
      banding = null;
      if (banded === null) {
        // A left press let go where it was pressed is a click and not a pan of
        // no distance, and a click on the picture is a gesture of its own.
        if (panned !== null && panned.button === 0 && event.type === 'pointerup') {
          const moved = Math.abs(event.offsetX - panned.x) +
            Math.abs(event.offsetY - panned.y);
          if (!panned.moved && moved <= look.slop) this._clicked(event);
        }
        return;
      }
      this._band(null);
      if (banded.moved > look.slop) {
        this._zoomTo(banded, event.offsetX, event.offsetY, over);
      } else {
        this._menu(event);
      }
    };
    over.addEventListener('pointerup', release);
    over.addEventListener('pointercancel', release);
    over.addEventListener('pointerleave', () => {
      panning = null;
      banding = null;
      this._band(null);
    });
    over.addEventListener('wheel', (event) => {
      event.preventDefault();
      this._remember();
      // Shift holds the width and Ctrl the height, which is how one axis is
      // stretched against the other, and is what the desktop's wheel takes them
      // to mean as well. A pinch, which comes with `ctrlKey` and no Ctrl key,
      // zooms both.
      const pinching = event.ctrlKey && !controlDown;
      this._zoom(
        pinching ? pinched(event) : wheeled(event),
        event.offsetX,
        event.offsetY,
        over,
        !event.shiftKey,
        !event.ctrlKey || pinching,
      );
    }, { passive: false });
  }

  // Zoom about a point of the picture: the wheel's gesture and the pinch's,
  // which differ in where the factor comes from and in nothing else.
  _zoom(factor, x, y, over, wide = true, tall = true) {
    const at = {
      x: this.shown.x0 + (x / over.clientWidth) * (this.shown.x1 - this.shown.x0),
      y: this.shown.y1 - (y / over.clientHeight) * (this.shown.y1 - this.shown.y0),
    };
    if (!wide || !tall) this._unlock();
    this._look(
      wide ? at.x + (this.shown.x0 - at.x) * factor : this.shown.x0,
      wide ? at.x + (this.shown.x1 - at.x) * factor : this.shown.x1,
      tall ? at.y + (this.shown.y0 - at.y) * factor : this.shown.y0,
      tall ? at.y + (this.shown.y1 - at.y) * factor : this.shown.y1,
    );
  }

  // Where a place on the picture is, in the units the picture is drawn in.
  _value(x, y) {
    const over = this.plot.over;
    return {
      x: this.shown.x0 + (x / over.clientWidth) * (this.shown.x1 - this.shown.x0),
      y: this.shown.y1 - (y / over.clientHeight) * (this.shown.y1 - this.shown.y0),
    };
  }

  // The pointer readout: where the pointer is, which is the one number on this
  // side that is not a value of anything and so is the one this file may write.
  // And the marker, while one is up and is the kind that follows the pointer.
  //
  // A marker riding a parametric curve stays where it is: its place is a
  // parameter value, and the pointer's x is not one - the arrow keys and a click
  // are how it moves. A marker on a function follows the pointer, which is what
  // makes trace feel like pointing at the curve.
  //
  // The readout gives way to the marker, because a pane has one line to say
  // things on where the desktop's window has two: there the pointer's position
  // is a widget of its own beside the status line the trace sentence is written
  // on, and here they would be the same line. What a person is reading while a
  // marker is up is the curve's own value, which arrives on that line with every
  // move the marker makes; a readout would take it away again as fast as it came.
  _pointed(x, y) {
    const at = this._value(x, y);
    let text = 'x = ' + at.x.toFixed(6) + '   y = ' + at.y.toFixed(6);
    if (this.polar) {
      const angle = Math.atan2(at.y, at.x) * (this.degrees ? 180 / Math.PI : 1);
      text += '   r = ' + Math.hypot(at.x, at.y).toFixed(6) + '   θ = ' + angle.toFixed(6);
    }
    this.readout.textContent = text;
    if (this.tracing !== null) {
      const plot = this.plots.get(this.tracing);
      if (plot !== undefined && !PARAMETRIZED.has(plot.kind)) {
        this.traceAt = at.x;
        this._retrace();
      }
    }
  }

  // A left click on the picture: the middle of the view, or a curve, or the
  // next step of a demonstration.
  //
  // Two clicks in the same place put that place in the middle of the canvas, and
  // one on a curve takes hold of it. Both are the desktop's gestures, and there
  // as here the first of a pair of clicks is still a click: a double click over
  // a curve traces it and then centres on it.
  //
  // While a demonstration step is showing, a click steps it instead, as a click
  // on the terminal does. On a phone the pane covers most of the screen, and the
  // strip of terminal left beside it is a small thing to aim at. A drag still
  // pans and a pinch still zooms.
  _clicked(event) {
    if (this.stepping) {
      this.doubling = null;
      this.say.stepped();
      return;
    }
    const at = this._value(event.offsetX, event.offsetY);
    const before = this.doubling;
    const twice = before !== null &&
      event.timeStamp - before.when < DOUBLE_MS &&
      Math.abs(event.offsetX - before.x) + Math.abs(event.offsetY - before.y) < DOUBLE_PX;
    this.doubling = twice
      ? null
      : { when: event.timeStamp, x: event.offsetX, y: event.offsetY };
    if (twice) {
      // The arithmetic and the history are `plot/actions.py`'s, as they are for
      // every other framing: what crosses is the point that was clicked.
      this.say.centred(at.x, at.y);
      return;
    }
    const plot = this._pointedPlot(event);
    if (plot !== null) this._takeHold(plot, at);
  }

  // Trace `plot`, at the place the click was pointing at.
  //
  // Which place that is depends on what the curve is parametrized by. A function
  // is ridden at an abscissa and the click names one; a parametric or polar curve
  // is ridden at a parameter, which a point in the plane does not name at all -
  // so the click snaps to the nearest point that was actually sampled, and the
  // parameter it came from is where the marker goes.
  _takeHold(plot, at) {
    if (!RIDEABLE.has(plot.kind)) return;
    const held = this.tracing === plot.serial;
    this._selectTrace(plot.serial);
    if (!PARAMETRIZED.has(plot.kind)) {
      this.traceAt = at.x;
    } else {
      const nearest = this._nearest(plot, at);
      if (nearest !== null) this.traceAt = nearest;
      else if (!held) this.traceAt = middle(plot.trange);
    }
    this._retrace();
  }

  // The parameter of the sampled point nearest a place on the picture, or null
  // where the curve has no samples to measure against. Measured in pixels, which
  // is what the eye measures it in: how near a curve looks is how near it is.
  _nearest(plot, at) {
    if (plot.xs === null || plot.ts === null) return null;
    const over = this.plot.over;
    const across = (this.shown.x1 - this.shown.x0) / Math.max(over.clientWidth, 1);
    const up = (this.shown.y1 - this.shown.y0) / Math.max(over.clientHeight, 1);
    let best = null;
    for (let index = 0; index < plot.ts.length; index += 1) {
      const away = Math.hypot(
        (plot.xs[index] - at.x) / across, (plot.ys[index] - at.y) / up,
      );
      if (Number.isFinite(away) && (best === null || away < best.away)) {
        best = { away, at: plot.ts[index] };
      }
    }
    return best === null ? null : best.at;
  }

  _band(state, x, y) {
    if (this.bandElement === undefined) {
      this.bandElement = document.createElement('div');
      this.bandElement.className = 'plot-band';
      // Pointer offsets are relative to the graph, inside the axis margins.
      this.plot.over.appendChild(this.bandElement);
    }
    if (state === null || x === undefined) {
      this.bandElement.style.display = 'none';
      return;
    }
    this.bandElement.style.display = '';
    this.bandElement.style.left = `${Math.min(state.x, x)}px`;
    this.bandElement.style.top = `${Math.min(state.y, y)}px`;
    this.bandElement.style.width = `${Math.abs(x - state.x)}px`;
    this.bandElement.style.height = `${Math.abs(y - state.y)}px`;
  }

  _zoomTo(band, x, y, over) {
    const value = (px, py) => ({
      x: this.shown.x0 + (px / over.clientWidth) * (this.shown.x1 - this.shown.x0),
      y: this.shown.y1 - (py / over.clientHeight) * (this.shown.y1 - this.shown.y0),
    });
    const one = value(band.x, band.y);
    const two = value(x, y);
    if (one.x === two.x || one.y === two.y) return;
    this._remember();
    // A rubber band is a rectangle the user drew, and drawing one is asking for
    // that rectangle rather than for a square-scaled version of it.
    this._unlock();
    this._look(
      Math.min(one.x, two.x), Math.max(one.x, two.x),
      Math.min(one.y, two.y), Math.max(one.y, two.y),
    );
  }

  // -- the view ----------------------------------------------------------------

  _look(x0, x1, y0, y1) {
    if (!(x1 > x0) || !(y1 > y0)) return;
    this._invalidateFeatures();
    this.shown = this.equal ? this._squared(x0, x1, y0, y1) : { x0, x1, y0, y1 };
    this._scaled();
    this.moved();
  }

  // Equal scales, so a circle is round. Whichever axis is showing less per
  // pixel is widened about its own centre until the two agree, which is what an
  // aspect lock does: a range is only ever grown, so nothing asked for goes off
  // the picture. Zooming one axis alone releases the lock - that gesture is a
  // request for unequal scales - and Home puts it back.
  _squared(x0, x1, y0, y1) {
    const wide = Math.max(this.plot.bbox.width / devicePixelRatio, 1);
    const tall = Math.max(this.plot.bbox.height / devicePixelRatio, 1);
    const unit = Math.max((x1 - x0) / wide, (y1 - y0) / tall);
    const across = (unit * wide - (x1 - x0)) / 2;
    const up = (unit * tall - (y1 - y0)) / 2;
    return { x0: x0 - across, x1: x1 + across, y0: y0 - up, y1: y1 + up };
  }

  // A gesture that asked for one axis has asked for unequal scales, and gets
  // them until the framing is put back to what a pane opens on.
  _unlock() {
    this._locked(false, true);
  }

  _locked(equal, local = false) {
    if (local) {
      this.initial = false;
      this.say.locked(equal);
    }
    this.equal = equal;
    this.lit('scales.equal', equal);
  }

  // Say where the view stands, before a gesture moves it off. Once per gesture
  // rather than once per frame, which is what makes a history of somewhere the
  // user was rather than of every pixel they passed through; Python keeps it,
  // because stepping back through one is a command and `plot/view.py` already
  // says what a step comes to.
  _remember() {
    this.initial = false;
    this.say.remembered(this.shown.x0, this.shown.x1, this.shown.y0, this.shown.y1);
  }

  // A view change asks for a sampling, once the view has stopped changing. The
  // keyed job queue on the Python side collapses whatever still gets through.
  moved() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.say.changed(), this.debounce);
    if (this.tracing !== null) this._retrace();
  }

  // The keyed zoom, which is about the middle of the picture: the wheel and the
  // pinch are about the point they happened at, and a key happened nowhere.
  zoom(factor) {
    const over = this.plot.over;
    this._remember();
    this._zoom(factor, over.clientWidth / 2, over.clientHeight / 2, over);
  }

  // Every plot's rectangle, unioned, and whether there was one to find. The
  // rectangles come off the worker with the samples, so nothing here scans an
  // array for one; what is said about the answer is Python's, which is why this
  // reports rather than speaks.
  autoscale() {
    let box = null;
    for (const plot of this.plots.values()) {
      if (plot.hidden || plot.bounds === null) continue;
      box = box === null ? [...plot.bounds] : [
        Math.min(box[0], plot.bounds[0]), Math.max(box[1], plot.bounds[1]),
        Math.min(box[2], plot.bounds[2]), Math.max(box[3], plot.bounds[3]),
      ];
    }
    return box || [];
  }

  // Test again only if a gesture changed the view while the job was running.
  _fit(plot, message) {
    if (plot.hidden || !plot.bounds || !message.sampledView) return;
    const { x0, x1, y0, y1 } = this.shown;
    const same = [x0, x1, y0, y1].every((v, i) => v === message.sampledView[i]);
    const outside = same ? message.outside : !plot.xs.some((x, i) =>
      x >= x0 && x <= x1 && plot.ys[i] >= y0 && plot.ys[i] <= y1);
    if (outside) this.say.fitted(plot.serial, ...plot.bounds);
  }

  // -- trace and features -------------------------------------------------------

  trace() {
    if (this.tracing !== null) {
      this._traceOff();
      return;
    }
    const rideable = this.order.filter((serial) => {
      const plot = this.plots.get(serial);
      return plot !== undefined && !plot.hidden && RIDEABLE.has(plot.kind);
    });
    if (rideable.length === 0) return;
    this._selectTrace(rideable[0]);
    const plot = this.plots.get(this.tracing);
    this.traceAt = PARAMETRIZED.has(plot.kind)
      ? middle(plot.trange)
      : (this.shown.x0 + this.shown.x1) / 2;
    this._retrace();
  }

  _selectTrace(serial) {
    if (this.tracing === serial) return;
    this.tracing = serial;
    this.applied = this.revision;
    this._invalidateFeatures();
    this.tracePoint = null;
    this.reading = '';
    this.announce = '';
    this.said('');
    this.plot.redraw();
  }

  _traceOff() {
    this._selectTrace(null);
    this.tracedText = '';
    this.say.untraced();
  }

  _traceCurve(step) {
    const rideable = this.order.filter((serial) => {
      const plot = this.plots.get(serial);
      return plot !== undefined && !plot.hidden && RIDEABLE.has(plot.kind);
    });
    if (rideable.length === 0 || this.tracing === null) return;
    const here = Math.max(rideable.indexOf(this.tracing), 0);
    this._selectTrace(rideable[(here + step + rideable.length) % rideable.length]);
    const plot = this.plots.get(this.tracing);
    this.traceAt = PARAMETRIZED.has(plot.kind) ? this.traceT : this.traceX;
    this._retrace();
  }

  _traceStep(backwards, fast) {
    const plot = this.plots.get(this.tracing);
    if (plot === undefined) return;
    const direction = backwards ? -1 : 1;
    if (PARAMETRIZED.has(plot.kind)) {
      const [low, high] = plot.trange || [-Math.PI, Math.PI];
      const share = fast ? look.step.fast : look.step.slow;
      this.traceAt = clamp(this.traceAt + direction * share * (high - low), low, high);
    } else {
      const pixels = fast ? look.nudge.fast : look.nudge.slow;
      const across = (this.shown.x1 - this.shown.x0) /
        Math.max(this.plot.bbox.width / devicePixelRatio, 1);
      this.traceAt += direction * pixels * across;
    }
    this._retrace();
  }

  // PlotSession coalesces pending readings by pane. A reply can still be in
  // flight across a curve switch, a resample or a complete stop and restart.
  _retrace(announce = '') {
    if (this.tracing === null) return;
    const plot = this.plots.get(this.tracing);
    if (PARAMETRIZED.has(plot.kind)) this.traceT = this.traceAt;
    else this.traceX = this.traceAt;
    this.tracedText = null;
    this.announce = announce;
    this.say.traced(this.tracing, this.traceAt, ++this.revision);
  }

  snap(backwards) {
    const plot = this.plots.get(this.tracing);
    if (plot === undefined) return;
    if (!SCANNED.has(plot.kind)) {
      this.said(`Tracing ${plot.name}: features are found on function curves`);
      return;
    }
    this.featureBackwards = backwards;
    if (this.features !== null && this.features.generation === plot.generation) {
      this._step(backwards);
      return;
    }
    this.rescan = false;
    this.say.scanned(plot.serial, ++this.scan);
  }

  // Past the marker rather than at it, and by more than a pixel, so that
  // pressing Tab twice moves twice.
  _step(backwards) {
    const plot = this.plots.get(this.tracing);
    if (plot === undefined || this.features === null) return;
    const step = (this.shown.x1 - this.shown.x0) /
      Math.max(this.plot.bbox.width / devicePixelRatio, 1);
    const found = this.features.found;
    const next = backwards
      ? [...found].reverse().find((one) => one.x < this.traceAt - step)
      : found.find((one) => one.x > this.traceAt + step);
    if (next === undefined) {
      this.said(
        `Tracing ${plot.name}: no further feature to the ${backwards ? 'left' : 'right'}`,
      );
      return;
    }
    this.traceAt = next.x;
    // The sentence is the worker's, written where the number was found.
    this._retrace('Tracing ' + plot.name + ': ' + next.words);
    this.said(this.announce);
  }

  sendHome() {
    if (this.tracing === null || !this.tracedText) return;
    this.say.author(this.tracing, this.tracedText);
    this.said(`Sent ${this.tracedText} to the worksheet`);
  }

  // -- the keyboard and the menu ------------------------------------------------

  // The gestures first, since they are what a key means while a marker is up
  // and are named by no entry of any menu; then the ladder, which is the keys
  // the description says this pane answers to. A demonstration gets the unused keys.
  _pressed(event) {
    // A key typed into a field stays in the field it was typed into, which is
    // the bargain the desktop's toolbar fields make as well. The fields stop
    // their own keys from getting here; this is what keeps a field added later
    // from having to remember to.
    if (controls.editable(event.target)) return;
    const key = event.key;
    if (key === 'Enter' && event.target instanceof HTMLButtonElement) return;
    if (key === 'Tab' && this.tracing !== null) {
      event.preventDefault();
      this.snap(event.shiftKey);
      return;
    }
    // Escape stops tracing, and closes the pane when there is nothing to stop, as
    // Q does.
    if ((key === 'Enter' && this.tracing !== null) || key === 'Escape') {
      event.preventDefault();
      if (key === 'Enter') this.sendHome();
      else if (this.tracing !== null) this._traceOff();
      else if (this.variableEditor) this.variableEditor.close();
      else this.say.command('close', null);
      return;
    }
    if (key === 'ArrowLeft' || key === 'ArrowRight') {
      event.preventDefault();
      if (this.tracing !== null) this._traceStep(key === 'ArrowLeft', event.shiftKey);
      else this._pan(key === 'ArrowLeft' ? -look.pan : look.pan, 0);
      return;
    }
    if (key === 'ArrowUp' || key === 'ArrowDown') {
      event.preventDefault();
      if (this.tracing !== null) this._traceCurve(key === 'ArrowUp' ? -1 : 1);
      else this._pan(0, key === 'ArrowUp' ? look.pan : -look.pan);
      return;
    }
    const command = controls.pressed(this.commands, event);
    if (command !== null) {
      event.preventDefault();
      this.say.command(command, null);
    } else if (this.stepping && controls.stepKey(event)) {
      event.preventDefault();
      this.say.stepped();
    }
  }

  _pan(across, up) {
    const dx = across * (this.shown.x1 - this.shown.x0);
    const dy = up * (this.shown.y1 - this.shown.y0);
    this._remember();
    this._look(
      this.shown.x0 + dx, this.shown.x1 + dx, this.shown.y0 + dy, this.shown.y1 + dy,
    );
  }

  grid() {
    this.ruled = !this.ruled;
    this._ruling();
    this.plot.redraw(false, true);
  }

  // Which grid the picture is read against: the rings and spokes while it is
  // polar and the ruled lines while it is not, and neither while the toggle is
  // off. One or the other, never both - a polar picture crossed by a
  // rectangular grid is two scaffolds over one drawing, and the rings are the
  // one of them that r and θ can be read off.
  _ruling() {
    for (const axis of this.plot.axes) axis.grid.show = this.ruled && !this.polar;
  }

  legend() {
    this.listed = !this.listed;
    this._relabel();
  }

  // Whether the pane's coordinates are polar, which is Python's to say: what a
  // plot is read as decides what is sampled for it, and this side draws the
  // rings and reads the pointer out in r and θ.
  polarized(polar) {
    this.polar = Boolean(polar);
    this.traceT = 0;
    this.tracePoint = null;
    this.tracedText = this.tracing === null ? '' : null;
    this.applied = this.revision;
    this._invalidateFeatures();
    this._ruling();
    this.plot.redraw(true, true);
  }

  // One button of the tool row, on or off, by the name of the control it is.
  lit(name, on) {
    controls.lit(this.buttons, name, on);
  }

  // A parameter range field was left or Enter was pressed in one: hand both
  // bounds over as they were typed. What they read as is Python's, since `-π`
  // is an answer here and reading one is a parse and an evaluation.
  _ranged() {
    if (this.ranged === null) return;
    this.say.ranged(
      this.ranged,
      this.range.fields.get('low').value.trim(),
      this.range.fields.get('high').value.trim(),
    );
  }

  // -- the menus -----------------------------------------------------------

  // The canvas menu, which is about the view and about whatever the click was
  // over. Both halves are Python's answer to the snapshot below; what is left
  // here is where to put the popup.
  _menu(event) {
    const at = this._pointedPlot(event, true);
    const state = this._state(at === null ? null : at.serial);
    this._offer(event, this.say.menu(state));
  }

  // The menu one legend row offers, which is about that curve alone.
  _card(event, serial) {
    this._offer(event, this.say.card(this._state(serial)));
  }

  // Either menu, put up where the click was: what comes back is the name of a
  // control, which goes where every other one goes.
  _offer(event, entries) {
    controls.menu(this.canvas, event, entries, (name, value) =>
      this.say.command(name, value));
  }

  // This pane as the description of its controls has to read it: the little of
  // the view state a menu depends on, and the serial of whatever the click was
  // over. Small on purpose, and it crosses only when a menu opens - the drag
  // that moved the view never asked anybody anything.
  _state(pointed) {
    return {
      tracing: this.tracing !== null,
      grid: this.ruled,
      legend: this.listed,
      equal: this.equal,
      pointed,
    };
  }

  // Which curve the pointer is on, for a click and for the menu that is about
  // one: the nearest sample within `look.hit` pixels.
  _pointedPlot(event, regions = false) {
    const over = this.plot.over;
    const at = this._value(event.offsetX, event.offsetY);
    const across = (this.shown.x1 - this.shown.x0) / over.clientWidth;
    const up = (this.shown.y1 - this.shown.y0) / over.clientHeight;
    let best = null;
    for (const serial of this.order) {
      const plot = this.plots.get(serial);
      if (plot === undefined || plot.hidden || plot.xs === null) continue;
      const stroke = plot.kind !== DATA || plot.connected;
      let px = NaN, py = NaN;
      for (let index = 0; index < plot.xs.length; index += 1) {
        const dx = (plot.xs[index] - at.x) / across;
        const dy = (plot.ys[index] - at.y) / up;
        let distance = Math.hypot(dx, dy);
        const vx = px - dx, vy = py - dy;
        const length2 = vx * vx + vy * vy;
        if (stroke && Number.isFinite(length2) && length2 > 0) {
          const t = clamp(-(dx * vx + dy * vy) / length2, 0, 1);
          distance = Math.hypot(dx + t * vx, dy + t * vy);
        }
        px = dx;
        py = dy;
        if (distance < look.hit && (best === null || distance < best.distance)) {
          best = { plot, distance };
        }
      }
    }
    if (best) return best.plot;
    if (regions) {
      for (const serial of [...this.order].reverse()) {
        const plot = this.plots.get(serial);
        if (!plot || plot.hidden || !plot.mask) continue;
        const [left, right, low, high] = plot.extent;
        if (at.x < left || at.x > right || at.y < low || at.y > high) continue;
        const { width, height } = plot.region;
        const col = Math.round((at.x - left) * (width - 1) / (right - left));
        const row = Math.round((high - at.y) * (height - 1) / (high - low));
        if (plot.mask[row * width + col]) return plot;
      }
    }
    return null;
  }
}

// -- odds and ends ---------------------------------------------------------------

// A typed array is what a 1-D contiguous float64 crosses as, and anything else
// means the conversion took the slow road. Saying so is cheaper than wondering
// why a drag stutters.
function typed(array, label) {
  if (!ArrayBuffer.isView(array)) {
    console.warn(`${label}: samples arrived as ${array && array.constructor
      && array.constructor.name}, not a typed array`);
    return Float64Array.from(array || []);
  }
  return array;
}

function middle(range) {
  return range === undefined || range === null ? 0 : (range[0] + range[1]) / 2;
}

// What one wheel event zooms by: how far it scrolled, as a number of detents,
// and the factor raised to that. The distance arrives in pixels, in lines or in
// pages, and `deltaMode` is which of the three - 0, 1 and 2 in that order.
function wheeled(event) {
  const perUnit = [1, WHEEL_LINE_PX, WHEEL_PAGE_PX][event.deltaMode] || 1;
  const detents = (event.deltaY * perUnit) / WHEEL_DETENT_PX;
  return WHEEL_FACTOR ** clamp(detents, -WHEEL_MAX_DETENTS, WHEEL_MAX_DETENTS);
}

function pinched(event) {
  return Math.exp(clamp(event.deltaY, -PINCH_MAX_PX, PINCH_MAX_PX) / PINCH_PX);
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

// The band around the picture that lines are cut to: its four edges, each as the
// coordinate it bounds (0 for x and 1 for y), where it is, and which way is out.
function around(u) {
  const { left, top, width, height } = u.bbox;
  return [
    [0, left - BAND_PX, -1],
    [0, left + width + BAND_PX, 1],
    [1, top - BAND_PX, -1],
    [1, top + height + BAND_PX, 1],
  ];
}

// The part of a segment inside the band, as its two ends, or null where there is none.
// An end that is inside comes back as the very array it was given as, which is how
// `_stroke` knows a path that goes on from one that starts again.
function cut(band, from, to) {
  for (const [axis, edge, way] of band) {
    const starts = (from[axis] - edge) * way > 0;
    const ends = (to[axis] - edge) * way > 0;
    if (starts && ends) return null;
    if (starts) from = crossing(axis, edge, from, to);
    else if (ends) to = crossing(axis, edge, from, to);
  }
  return [from, to];
}

// Where a segment crosses one edge of the band. Measured from the end nearer the edge:
// the other can be 1e40 pixels away, and the rounding of a number that size is itself
// far larger than the picture.
function crossing(axis, edge, from, to) {
  const nearer = Math.abs(from[axis] - edge) < Math.abs(to[axis] - edge);
  const [near, far] = nearer ? [from, to] : [to, from];
  const share = (edge - near[axis]) / (far[axis] - near[axis]);
  const other = 1 - axis;
  const at = [edge, edge];
  at[other] = near[other] + share * (far[other] - near[other]);
  return at;
}

// What the rings of a polar grid are spaced by: a round step, chosen so that
// about as many of them reach the edge of the view as the description asks
// for.
function ruled(reach) {
  if (!(reach > 0)) return 0;
  const rough = reach / look.polar.rings;
  const power = Math.pow(10, Math.floor(Math.log10(rough)));
  for (const step of [1, 2, 5, 10]) {
    if (step * power >= rough) return step * power;
  }
  return 10 * power;
}

function rgb(color) {
  const value = parseInt(color.slice(1), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

// One truth grid as the image a region is filled with: one pixel a cell, in the
// plot's own color at a quarter opacity, transparent where the inequality is
// false. Made once when the samples arrive rather than once a frame, since a
// drag redraws sixty times over a grid the worker only sent once.
function shading(message, color) {
  const [red, green, blue] = rgb(color);
  const image = new ImageData(message.nx, message.ny);
  const pixels = image.data;
  for (let at = 0; at < message.mask.length; at += 1) {
    const to = at * 4;
    pixels[to] = red;
    pixels[to + 1] = green;
    pixels[to + 2] = blue;
    pixels[to + 3] = message.mask[at] ? Math.round(look.region * 255) : 0;
  }
  const off = document.createElement('canvas');
  off.width = message.nx;
  off.height = message.ny;
  off.getContext('2d').putImageData(image, 0, 0);
  return off;
}
