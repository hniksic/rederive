// The 3D plot panes: three.js for the card, and a surface that was built in Python.
//
// Almost nothing here is about a surface. What a solid is - the box it stands
// in, its triangles, where its mesh stops at a hole, how bright each vertex is -
// is `plot/surface.py`'s, and it is the same file the desktop's window draws
// from; what arrives on this side is three flat arrays of numbers and a fourth
// of indices. So this file is a scene, a camera, two materials and the rule
// for putting new numbers into buffers that are already on the card.
//
// That is also why turning a surface costs nothing. The mesh is built once per
// box and grid; every orbit, every wheel click and every preset is a camera
// move over vertices that have not changed, and nothing the mouse can do starts
// an evaluation. Typed numbers are the only things that do - the box and the
// ranges of a parametric surface's parameters in the tool row, and the grid in
// its dialog - because they change what was computed rather than where it is
// looked at from.
//
// Nothing here renders an expression and nothing here evaluates one. A
// surface's name is the line Python wrote with the syntax writer, and the
// numbers behind the picture - the ends of the box on each axis, the z it was
// clipped to, every number along its edges - arrive spelled by the same
// function the desktop's toolbar spells them with. What this file writes for
// itself is where the camera is, which is a fact about the page and not a value
// of anything.
//
// The writing on the box is DOM and not geometry. A tick number is a `<span>`
// put where the same projection the card draws with says the point is, which
// costs one vector each per camera move and comes out at the screen's own
// resolution - where a font baked onto the card would cost a texture, a shader
// and a picture that softens as it is turned. What Python chose and spelled is
// where the ticks fall and what they read; this side projects a point it was
// handed and writes nothing.
//
// Nor does it own what a pane offers. The commands, their words, their keys and
// the order a menu stands them in are `plot/controls.py`'s, the same table the
// desktop's window renders, and where the camera goes for each of them is
// `plot/actions.py`'s; a pane is handed the ones this backend serves when it is
// made and the menu as it should currently read when a right click asks for
// one, and it answers with the name of a control. The box and the fields of its
// camera and grid dialogs are `plot/forms.py`'s in the same way, drawn by
// `forms.js`, and what is typed into any of them goes back as text - so `-π` is
// an answer in a page as it is on a desktop.
//
// And what the picture is drawn *at* is `plot/appearance.py`'s: the ground, the
// box, its axis rays and the marks along its edges, the shove that makes the wire
// a wire, how far a tick number stands out of the box. Those are the numbers a
// pane and the desktop's window have to agree about, so they are written once and
// handed over with `dress` before the first pane opens.

import * as THREE from 'three';
import { OrbitControls } from './three/OrbitControls.js';
import { LineSegments2 } from './three/LineSegments2.js';
import { LineSegmentsGeometry } from './three/LineSegmentsGeometry.js';
import { LineMaterial } from './three/LineMaterial.js';
import * as controls from './controls.js';
import * as sheets from './forms.js';
import * as keys from './keys.js';
import * as place from './place.js';
import * as sliders from './sliders.js';

// What the picture is drawn at, which is `plot/appearance.py`'s and arrives
// with `dress` below: the ground, the box, its rays and the marks along its
// edges, the wire's shove and how far a tick number stands out of the box. Not one of them is written here, because every one of
// them is a number this pane and the desktop's window have to agree about, and
// a number written twice is a number the two backends can drift apart on.
let look = null;

// Every color handed to three.js is a final screen value: the ground, the box and
// the rays from `look`, and the vertex colors Python shaded. three.js would
// otherwise take a color set through THREE.Color as sRGB and convert it to linear
// light, and with the output left unencoded (below) it would reach the screen
// darker than the desktop draws it.
THREE.ColorManagement.enabled = false;

// The field of view is measured across the picture, as pyqtgraph measures it
// and as three.js does not - three.js takes the angle up it - so the two are
// converted below. A pane and a window of the same shape would otherwise frame
// the same box at two different sizes. Where the camera stands is not here at
// all: `plot/actions.py` says where a pane opens and where each preset looks
// from, and a pane is told.
const FIELD_OF_VIEW = 60;
const NEAR = 0.5;
const FAR = 500;

// OrbitControls keeps its polar angle at least 1e-6 radians from either
// pole. Give it that horizontal offset along the requested azimuth before
// it converts the position to spherical coordinates, or it picks an
// azimuth from rounding noise. Report these views as exactly vertical.
const POLE = 1e-6;

// How big a fresh pane is. Where it is put is `place.js`'s, which both kinds of
// pane share so that they cascade off one another.
const PANE_WIDTH = 760;
const PANE_HEIGHT = 620;

// The three axes, in the order the box reports its ticks and its names in.
const AXES = ['x', 'y', 'z'];

// The four upright edges of the box, by the signs of their x and y, in the order
// `plot/surface.py` lists them, which decides a tie the same way.
const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

// How the plot list is written into an exported picture, in a strip above it:
// the size of the words and how far in from the strip's edges they stand, in
// logical pixels. The card is a picture of the scene alone, and the legend is a
// floating element over it, so an export that did not write the names would be a
// picture that had lost half of what it showed.
const LEGEND_PX = 12;
const LEGEND_MARGIN_PX = 10;

// Why a picture cannot leave a pane that has no card in it. The refusal a
// browser with no usable WebGL earns, said where the pane is looked at rather
// than swallowed: a copy that did nothing and said nothing would look exactly
// like a key bound to nothing.
const NO_CARD = 'this pane has no 3D drawing to take a picture of';

// The one place a plot pane is put, laid over the terminal and letting the
// pointer through everywhere it has no pane. The 2D panes are in the same
// layer, so a solid and a curve stack the way two windows do.
let root = null;
let landed = () => {};
let terminal = null;

// Every open 3D pane by its number, which is the number the plot session names
// it by at both ends. Exported because `main.js` hangs this module off
// `window.rederive`, where the console and a driving script can read what the
// page is actually showing; nothing in the program writes to it.
export const panes = new Map();

// The keyboard back to the terminal, as `files.js` does it for its buttons.
// Nothing else on the page reads keys, so there is nowhere else to put them.
function focus() {
  if (terminal !== null) keys.settle(terminal);
}

function surface() {
  if (root === null) {
    root = document.getElementById('panes');
  }
  return root;
}

// Holding on to a pointer for the length of a drag, so that its moves and its
// release are still heard after it leaves the element. The call throws for a
// pointer that is no longer active, and a refusal is not worth an exception in
// the page: the drag then follows only while the pointer is over the element.
function capture(element, event) {
  try {
    element.setPointerCapture(event.pointerId);
  } catch (refused) {
    /* without capture the drag follows only while the pointer is over the element */
  }
}

// -- what Python calls ---------------------------------------------------------

// Called by the page as it builds itself, so that a pane which closes while it
// holds the keyboard knows where to hand it back. The terminal is the only
// other thing on the page that takes keys.
//
// The copy event is listened for here for the reason `plot2d.js` listens for
// its own. Ctrl+C reaches a pane as a `copy` and not as a key press: a page
// that cancels the keydown cancels the copy the browser was about to offer it,
// so the key ladder leaves the stroke alone and this is where it arrives. The
// listener is the document's because browsers differ on whether a copy event is
// targeted at the selection or at the focused element, and it goes to the pane
// that has focus - which is what keeps it away from the terminal and from a flat
// pane alike.
export function wire(term) {
  terminal = term;
  document.addEventListener('copy', (event) => {
    if (controls.editable(document.activeElement)) return;
    const pane = holding();
    if (pane !== null) pane._copied(event);
  });
}

// What every pane is drawn at, handed over once before the first one opens.
// `plot/appearance.py` is where all of it is written down, for the desktop's
// windows and these panes alike; nothing here argues with any of it, and
// nothing here has a color or a length of its own to argue with.
export function dress(description) {
  look = description;
}

// The 3D pane the keyboard is in, or null while it is anywhere else.
function holding() {
  for (const pane of panes.values()) {
    if (pane.element.contains(document.activeElement)) return pane;
  }
  return null;
}

// One pane, opened where the plot session asked for one. What comes back is
// what the session's window handle calls into: everything here is a method
// Python names, and nothing else on this side is reachable from there.
export function open(number, commands, strip, ranges, form, handlers) {
  const pane = new Solid(number, commands, strip, ranges, form, handlers);
  panes.set(number, pane);
  return pane;
}

// The one thing the page says that is about no pane in particular. The executor
// on the Python side is what it reaches, and hearing it is what lets the next
// evaluation go out - the queue is one queue for curves and surfaces alike.
export function attend(handlers) {
  landed = handlers.landed;
}

// Every pane at once, for a program that is ending.
export function stop() {
  for (const pane of [...panes.values()]) pane.dismiss();
  panes.clear();
}

// One message off the engine worker, and whether it was a surface's.
//
// Answering that is the whole reason this returns anything: a sampling answer
// is acknowledged exactly once, and both drawing modules are listening to the
// same worker. So a message this file takes is a message `plot2d.js` never
// sees, and the acknowledgement below is the only one it gets.
export function heard(message) {
  if (message === null || typeof message !== 'object' || message.reply !== 'grid') {
    return false;
  }
  const pane = panes.get(message.pane);
  if (pane !== undefined) pane.answered(message);
  // The acknowledgement goes out whether or not there was anything to draw:
  // it is what lets go of the request in flight, and a pane closed mid-evaluation
  // must not stop the queue.
  if (message.number !== undefined) landed(message.number, message.trouble || '');
  return true;
}

// -- one pane -------------------------------------------------------------------

class Solid {
  constructor(number, commands, strip, ranges, form, handlers) {
    this.number = number;
    // What this pane offers, as `plot/controls.py` describes it: the keys, the
    // buttons and the words are read off this and are spelled nowhere here.
    this.commands = commands;
    // The box as a strip of fields, and the camera as a form: both are
    // `plot/forms.py`'s, and neither is laid out here.
    this.description = strip;
    this.viewForm = form;
    // The parameter ranges of a parametric surface or a space curve, also a strip
    // of `plot/forms.py`'s, and the plot they are about while one is: Python says
    // which, since the plot list is its.
    this.rangeDescription = ranges;
    this.parametric = null;
    this.say = handlers;
    this.plots = new Map();
    this.order = [];
    this.standing = null;
    // The upright edge the z axis was last put on, kept as the camera turns.
    this.upright = null;
    this.listed = true;
    // The first plot the legend names, where it has no room for all of them.
    this.first = 0;
    this.boxed = true;
    // Whether the axis rays are drawn, which the box's own toggle leaves alone.
    // Not `axes`, which is what the three axes are called, below.
    this.lined = true;
    // Whether the numbers along the box edges and the names of the axes are
    // drawn, which is the one furnishing with nothing else to say its state.
    // Spelled apart from `named` below, which is what Python calls to say what
    // the three axes are: a field and a method of one name are one name, and
    // the field would answer the call.
    this.lettered = true;
    // What the three axes are called. Python says, off the plots.
    this.axes = [...AXES];
    // The camera dialog now up over the pane, so that a second `Camera...` closes
    // it rather than standing a second one on top of it.
    this.sheet = null;
    this.spinning = null;
    // What stays said as the plots are drawn: which names got sliders.
    this.note = '';
    // Clicks on the picture and unused keys advance a demonstration.
    this.stepping = false;
    // Where the camera stood before a demonstration step that came with a camera
    // of its own, until a step without one turns back to it: the position and
    // the point it turns around.
    this.unposed = null;
    this._build();
    this._scene();
  }

  // -- the furniture ---------------------------------------------------------

  _build() {
    const pane = document.createElement('div');
    pane.className = 'plot-pane plot-solid';
    pane.tabIndex = 0;
    place.pane(pane, PANE_WIDTH, PANE_HEIGHT);
    pane.innerHTML =
      '<div class="plot-bar"><span class="plot-title"></span>' +
      '<button class="plot-close" title="Close">×</button></div>' +
      '<div class="plot-tools"></div>' +
      '<div class="plot-canvas"><div class="plot-legend"></div>' +
      '<div class="plot-marks"></div></div>' +
      '<div class="plot-sliders"></div>' +
      '<div class="plot-status"></div>';
    this.element = pane;
    this.bar = pane.querySelector('.plot-bar');
    this.titleText = pane.querySelector('.plot-title');
    this.tools = pane.querySelector('.plot-tools');
    this.canvas = pane.querySelector('.plot-canvas');
    this.card = pane.querySelector('.plot-legend');
    // Where the writing on the box goes: a layer over the card that the pointer
    // passes straight through, holding one element per number and per name.
    this.writing = pane.querySelector('.plot-marks');
    this.labels = [];
    this.status = pane.querySelector('.plot-status');
    this.sliderLines = [];
    this.sliderRows = sliders.panel(
      pane.querySelector('.plot-sliders'), this.say, () => this.element.focus(),
      (by) => place.grow(this.element, by),
    );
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
    this._toolbar();
    this._movable();
    this._menued();
    this._watch();
    pane.focus();
  }

  // A right click on the picture opens the menu, unless it was a drag: the
  // right button also pans the camera, and a menu at the end of a pan would be
  // a menu nobody asked for.
  //
  // A left click, which is otherwise only the start of a turn of the camera,
  // steps a demonstration while one is showing here, as a click on the terminal
  // does. On a phone the pane covers most of the screen, and the strip of
  // terminal left beside it is a small thing to aim at.
  //
  // A press made while another pointer is down is a pinch and clicks nothing.
  _menued() {
    let from = null;
    const down = new Set();
    this.canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    this.canvas.addEventListener('pointerdown', (event) => {
      down.add(event.pointerId);
      from = down.size === 1 && (event.button === 0 || event.button === 2)
        ? { x: event.clientX, y: event.clientY, button: event.button }
        : null;
    });
    this.canvas.addEventListener('pointercancel', (event) => {
      down.delete(event.pointerId);
      from = null;
    });
    this.canvas.addEventListener('pointerup', (event) => {
      down.delete(event.pointerId);
      if (from === null || event.button !== from.button) return;
      const moved =
        Math.abs(event.clientX - from.x) + Math.abs(event.clientY - from.y);
      from = null;
      if (moved > look.slop) return;
      if (event.button === 2) this._menu(event);
      else if (this.stepping) this.say.stepped();
    });
  }

  // The box, the ranges of a parametric surface's parameters, and the buttons
  // the description gives a word to, the last of which drops the pane's menu,
  // where everything else is. The camera is the mouse.
  //
  // The strip is `plot/forms.py`'s, down to the word standing in front of each
  // field and the hairline between one answer and the next: the box in x, y and
  // z is three answers rather than six numbers in a row, and the desktop's
  // toolbar is laid out from the same description.
  //
  // The box has the first row to itself, and the parameters and the buttons
  // share the second, with the buttons at its right end, as on the desktop. The
  // buttons stand together in a run of their own, as the fields of one answer do,
  // so that a row too narrow for everything wraps before them rather than
  // leaving one alone on a line.
  _toolbar() {
    this.strip = sheets.strip(
      this.tools, this.description, () => this._framed(),
      (at) => controls.naming(
        this.canvas,
        () => this.say.axis(at),
        (name) => this.say.put(at, name),
        true,
      ),
    );
    const split = document.createElement('span');
    split.className = 'plot-break';
    this.tools.appendChild(split);
    this.fields = this.description.fields.map((one) => one.name);
    // What each field was last filled with and last handed over as, so that
    // filling them again leaves alone one that is being typed into.
    this.written = new Map();
    this.sent = new Map();
    this.parameterLabel = document.createElement('span');
    this.parameterLabel.className = 'plot-label';
    this.parameterLabel.style.display = 'none';
    this.tools.appendChild(this.parameterLabel);
    this.ranges = sheets.strip(
      this.tools, this.rangeDescription, () => this._reranged(),
      (which) => controls.naming(
        this.canvas,
        () => this.say.parameter(which),
        (name) => this.say.parametrize(which, name),
      ),
    );
    this.ranges.show(false);
    this.addParameter = controls.parameterAdder(this.tools, this.canvas, this.say);
    // The keyboard is taken back from the button before the command runs rather
    // than after it, so that a command that raises a dialog keeps the focus it
    // gives to the dialog's first field.
    const buttons = document.createElement('span');
    buttons.className = 'plot-run plot-end';
    this.tools.appendChild(buttons);
    this.buttons = controls.bar(
      buttons,
      this.commands,
      (name) => {
        this.element.focus();
        this.say.command(name, null);
      },
      (button) => {
        this.element.focus();
        this._unfold(button);
      },
    );
  }

  // Dragging by the title bar, which is what a pane has instead of a window
  // manager. Nothing here is a resize: the pane's own corner does that, and the
  // observer below hears about it.
  //
  // The pointer is captured by the bar, so the drag follows a finger or a mouse
  // that has left it - which every drag does, a bar being twenty pixels tall.
  // The camera needs nothing of the sort: OrbitControls reads pointers itself
  // and has read a finger since long before this pane existed.
  //
  // The keyboard is handed over by hand. Cancelling the press is what stops the
  // drag from selecting the title as text, and it also cancels the focus the
  // press would have given the pane - so a pane taken hold of by its bar would
  // answer to none of its keys.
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

  _resized() {
    if (this.renderer === undefined) return;
    const width = Math.max(this.canvas.clientWidth, 120);
    const height = Math.max(this.canvas.clientHeight, 120);
    this.renderer.setSize(width, height, false);
    this._lens(width, height);
    if (this.homeView) this.look(...this.homeView, true, true);
    this._anchor();
    this._paint();
  }

  // The angle up the picture that shows what `FIELD_OF_VIEW` degrees across it
  // would, which is what the desktop's view is set up with.
  _lens(width, height) {
    const across = (FIELD_OF_VIEW * Math.PI) / 360;
    this.camera.fov = (360 * Math.atan((Math.tan(across) * height) / width)) / Math.PI;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  // The scene, and a pane that says so where there is no card to draw on.
  //
  // A page whose WebGL context cannot be had is the browser's answer to the
  // desktop's machine with no usable OpenGL, and it gets the same treatment:
  // no picture, but a pane, a plot list, a title and a line naming what
  // happened. Never a blank rectangle and no explanation.
  _scene() {
    try {
      // The drawing buffer is kept, so that it stays readable outside the task
      // that drew it rather than only until the browser composites the frame.
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
      });
    } catch (error) {
      this.said(`3D drawing is not available: ${error && error.message}`);
      return;
    }
    this.renderer.setPixelRatio(devicePixelRatio);
    this.renderer.setSize(
      Math.max(this.canvas.clientWidth, 120),
      Math.max(this.canvas.clientHeight, 120),
      false,
    );
    // The shading is Python's and is already in the vertex colors, which are
    // display values, as are the other colors (see `ColorManagement` above). The
    // card writes them unencoded and unlit, as the desktop does.
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(new THREE.Color(look.ground), 1);
    this.renderer.domElement.className = 'plot-card';
    this.canvas.appendChild(this.renderer.domElement);
    this.world = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, 1, NEAR, FAR);
    this._lens(
      Math.max(this.canvas.clientWidth, 120),
      Math.max(this.canvas.clientHeight, 120),
    );
    // z is up here, as it is in the arrays Python placed: the floor of the box
    // is the floor of the plot and the height is the value. three.js opens on y up, and a
    // camera left that way would orbit around the wrong axis.
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    // The mouse works as in the desktop's window: left drag orbits, Shift- or
    // Ctrl-left, right and middle drag pan in the view plane, and the wheel and a
    // pinch move nearer and further. The stock middle drag dollies, which the
    // wheel under the same finger already does.
    this.controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.PAN,
      RIGHT: THREE.MOUSE.PAN,
    };
    this.controls.addEventListener('change', () => {
      if (!this.settingCamera) this.homeView = null;
      this._anchor();
      this._followed();
      this._paint();
    });
    this.frame = this._frame();
    this.world.add(this.frame);
    this.rays = this._rays();
    this.world.add(this.rays);
    this.marks = this._marks();
    this.world.add(this.marks);
  }

  // The box the picture stands in: twelve edges, and the numbers along three of
  // them. A surface floating in the dark is a shape nobody can tell the size
  // of, and a box with no writing on it is a shape nobody can tell the scale
  // of - so both are drawn, the edges as geometry and the writing as DOM.
  _frame() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(24 * 3), 3),
    );
    const material = new THREE.LineBasicMaterial({
      color: look.box.color,
      transparent: true,
      opacity: look.box.alpha,
    });
    const lines = new THREE.LineSegments(geometry, material);
    lines.visible = false;
    return lines;
  }

  // The axis rays: a line along each axis from the data's origin to the far wall,
  // which is where the zeros are inside the box. Python works out where they go.
  _rays() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(6 * 3), 3),
    );
    const lines = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({
        color: look.ray.color,
        transparent: true,
        opacity: look.ray.alpha,
      }),
    );
    lines.visible = false;
    return lines;
  }

  // The dashes standing out of the three edges the numbers are written along.
  // Rebuilt on every camera move, as a fresh buffer of a few dozen points,
  // because which edges carry them changes as the picture turns.
  _marks() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    const lines = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({
        color: look.tick.color,
        transparent: true,
        opacity: look.tick.alpha,
      }),
    );
    lines.visible = false;
    return lines;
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
    const plot = new Standing(serial, spec);
    this.plots.set(serial, plot);
    if (!this.order.includes(serial)) this.order.splice(at, 0, serial);
    if (this.world !== undefined) plot.enter(this.world);
    this._relabel();
    this._paint();
  }

  respec(serial, spec) {
    const plot = this.plots.get(serial);
    if (plot === undefined) return;
    plot.respec(spec);
    this._relabel();
    this._paint();
  }

  // One button of the tool row, on or off, by the name of the control it is.
  // Which way the `mesh` box stands is Python's to say: the look is sticky, and
  // what a fresh pane opens on is what the last one was left in.
  lit(name, on) {
    controls.lit(this.buttons, name, on);
  }

  // One button of the tool row, pressable or grayed out. Whether there is a box
  // typed for `view all` to give back is Python's to say, as the box is.
  enable(name, on) {
    controls.enable(this.buttons, name, on);
  }

  remove(serial) {
    const plot = this.plots.get(serial);
    if (plot === undefined) return;
    plot.leave();
    this.plots.delete(serial);
    this.order = this.order.filter((one) => one !== serial);
    this._relabel();
    this._paint();
  }

  // An evaluation has been asked for. What is worth remembering is which one,
  // so that an answer about a box that has moved on can be dropped.
  starting(serial, generation) {
    const plot = this.plots.get(serial);
    if (plot !== undefined) plot.generation = generation;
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
    // A pane made while the page was busy may never have been measured.
    this._resized();
  }

  // The demonstration is over, and a click on the picture is the pane's again.
  released() {
    this.stepping = false;
  }

  retitle(title, current) {
    this.titleText.textContent = title;
    this.element.classList.toggle('current', Boolean(current));
  }

  // The six numbers of the box, as Python spells them and in the order the
  // description stands its fields in. It owns the box; these fields show what it
  // has and hand back what was typed. A field with the
  // keyboard that holds something neither shown nor handed over yet is being
  // typed into, and is left to the typing.
  bounds(...values) {
    this.fields.forEach((name, at) => {
      const edit = this.strip.fields.get(name);
      if (edit === undefined) return;
      const typing = edit.matches(':focus')
        && edit.value.trim() !== this.written.get(name)
        && edit.value.trim() !== this.sent.get(name);
      if (typing) return;
      edit.value = values[at];
      this.written.set(name, String(values[at]));
    });
  }

  // What to say once the plots are drawn, where they say nothing themselves.
  noted(note) {
    this.note = note;
  }

  varyParameter(name, entries) {
    controls.below(this.canvas, this.ranges.names[0].element, entries, (other) => {
      this.say.varyParameter(name, other);
    });
  }

  // Which plot the parameter fields are about, the `tags` of its parameters and
  // their bounds as Python spells them, two to a parameter; no plot at all hides
  // the fields. A space curve has one parameter, and the second group of fields,
  // with the hairline in front of it, stands down for it.
  parametrized(serial, tags, bounds, add) {
    this.addParameter.show(add);
    this.parametric = serial === null || serial === undefined ? null : serial;
    this.ranges.show(this.parametric !== null);
    this.parameterLabel.textContent = tags.length === 1 ? 'Parameter' : 'Parameters';
    this.parameterLabel.style.display = this.parametric !== null ? '' : 'none';
    if (this.parametric === null) return;
    const fields = this.ranges.fields;
    const one = tags.length < 2;
    grouped(fields.get('v0'), !one);
    this.ranges.names.forEach((name, which) => {
      if (which < tags.length) name.show(tags[which]);
    });
    ['u0', 'u1', 'v0', 'v1'].forEach((name, at) => {
      const edit = fields.get(name);
      if (at < bounds.length && !edit.matches(':focus')) edit.value = bounds[at];
    });
  }

  // What the three axes are called, at the box and, as the `tags` that drop menus,
  // before its fields. Python takes the names off the plot list; nothing here invents
  // a letter, and an empty pane is told the three every reader supplies anyway.
  named(across, along, up, tags) {
    this.axes = [across, along, up];
    this.strip.names.forEach((name, at) => name.show(tags[at]));
    this._anchor();
  }

  // The sliders under the picture, as Python says they stand, and the lines that say
  // their values in a picture that leaves the pane.
  sliders(rows, lines) {
    this.sliderRows.show(rows);
    this.sliderLines = lines;
  }

  // One form, put up over the pane and filled with the values it opens on, as a flat
  // pane puts one up: the grid, or the variables a plot is drawn over. A camera
  // dialog that is open gives way to it.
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
        this.element.focus();
      },
    );
  }

  // The camera dialog, opened over the pane or taken away again. Its three
  // numbers are the page's, being where a reader is standing rather than a
  // value of anything, so the page writes them.
  inspect() {
    if (this.sheet !== null) {
      this.sheet.close();
      return;
    }
    const at = this.where();
    this.sheet = sheets.ask(
      this.element,
      this.viewForm,
      [this.say.number(at.azimuth), this.say.number(at.elevation), this.say.number(at.distance)],
      (said, role) => this.say.typed(this.viewForm.name, said, role),
      () => {
        this.sheet = null;
        this.element.focus();
      },
    );
  }

  // Every field filled again after an answer, wherever the camera dialog is
  // still up, with the camera where it now stands, so that a refused answer
  // leaves no typing behind. Between answers the fields follow the mouse, in
  // `_followed` below, which is what the form's own subtitle promises.
  showing() {
    this._followed(true);
  }

  said(text) {
    this.status.textContent = text || '';
  }

  dismiss() {
    this.variableEditor?.close();
    controls.dismiss(this.element);
    if (this.sheet !== null) this.sheet.close();
    // Where the keys go next. A pane that had them - the close button it was
    // shut with is inside it - would otherwise leave them on nothing, and the
    // program would look as though it had stopped listening.
    const held = this.element.contains(document.activeElement);
    if (this.observer) this.observer.disconnect();
    if (this.spinning !== null) cancelAnimationFrame(this.spinning);
    for (const plot of this.plots.values()) plot.leave();
    if (this.controls) this.controls.dispose();
    if (this.renderer) this.renderer.dispose();
    this.element.remove();
    panes.delete(this.number);
    if (held) focus();
  }

  // -- what the worker says ---------------------------------------------------

  answered(message) {
    const plot = this.plots.get(message.plot);
    if (plot === undefined || message.generation !== plot.generation) return;
    if (message.trouble) {
      this.said(`${plot.label}: ${message.trouble}`);
      return;
    }
    plot.ranges = message.ranges;
    plot.upload(message);
    plot.match(this.standing);
    this.said(message.words || this.note);
    this._relabel();
    this._paint();
    // What the surface's values measure, the box it was drawn in, and the
    // parameter ranges it was sampled over and the texts of their ends. The pane
    // on the Python side is what pools the first into the second, since one box
    // for the window is a rule about a picture and not about a surface.
    this.say.stood(
      message.plot, message.span, message.ranges, message.parameters,
      message.spelled || [],
    );
  }

  // The pane owns the box even while empty. A late mesh may describe
  // another box. Keep it off the card until its ranges agree.
  stand(message) {
    for (const plot of this.plots.values()) plot.match(message);
    this.standing = message;
    if (this.frame === undefined) return;
    const half = message.world / 2;
    const low = [
      [-half, -half], [half, -half], [half, half], [-half, half],
    ];
    const corners = [
      ...low.map(([x, y]) => [x, y, -half]),
      ...low.map(([x, y]) => [x, y, half]),
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const points = this.frame.geometry.attributes.position;
    edges.forEach(([from, to], at) => {
      points.array.set(corners[from], at * 6);
      points.array.set(corners[to], at * 6 + 3);
    });
    points.needsUpdate = true;
    this.frame.geometry.computeBoundingSphere();
    this.frame.visible = this.boxed;
    const rays = this.rays.geometry.attributes.position;
    rays.array.set(message.rays);
    rays.needsUpdate = true;
    this.rays.geometry.computeBoundingSphere();
    this.rays.visible = this.lined;
    this._anchor();
    this._paint();
  }

  // -- drawing ----------------------------------------------------------------

  // The wide lines measure their width against the size of the card in CSS
  // pixels, which a resize changes, so they are told it before every frame,
  // including the one a picture of the pane is read from.
  _paint() {
    if (this.renderer === undefined) return;
    const size = this.renderer.getSize(new THREE.Vector2());
    for (const plot of this.plots.values()) plot.measure(size);
    this.renderer.render(this.world, this.camera);
  }

  _relabel() {
    if (!this.listed || this.order.length === 0) {
      this.card.style.display = 'none';
      return;
    }
    this.card.style.display = '';
    this.card.textContent = '';
    const rows = look.legend.rows;
    const listed = (first) => Math.max(0, Math.min(first, this.order.length - rows));
    this.first = listed(this.first);
    for (const serial of this.order.slice(this.first, this.first + rows)) {
      const plot = this.plots.get(serial);
      if (plot === undefined) continue;
      const row = document.createElement('div');
      row.className = 'plot-row';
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
      row.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        event.stopPropagation();
        this.element.focus();
        if (event.button === 0) this.say.hide(serial, !plot.hidden);
      });
      // The right button on a row opens the menu about that surface, which is
      // the same one the desktop's legend offers on the same click: hiding is
      // one button and what is done to the surface itself is the other.
      row.addEventListener('contextmenu', (event) => {
        event.preventDefault();
        event.stopPropagation();
        this._card(event, serial);
      });
      this.card.appendChild(row);
    }
    const more = rest(this.order.length);
    if (more) {
      const row = document.createElement('div');
      row.className = 'plot-more';
      row.textContent = more;
      // A click turns the legend to the next plots, and from the end back to the
      // first, as `turned` in `plot/actions.py` does for the desktop's.
      row.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        event.stopPropagation();
        this.element.focus();
        if (event.button !== 0) return;
        const onward = this.first + rows;
        this.first = onward >= this.order.length ? 0 : listed(onward);
        this._relabel();
      });
      this.card.appendChild(row);
    }
  }

  // -- the writing on the box ---------------------------------------------------

  // Put the tick marks and the numbers on the box edges nearest the camera.
  //
  // Three edges carry them, all on the box's outline as the camera sees it, where
  // nothing in the box stands in front of a number or under it: two floor edges
  // at the bottom of the picture (the two nearest the camera, or seen from below
  // the floor the two farthest, as `plot/surface.py`'s `floored` says), and for
  // the upright axis the left of the two upright edges on the outline (see
  // `_upright`). Which edges those are changes as the view turns, so this runs
  // on every camera move; it is a few dozen positions.
  //
  // An axis pointing at the camera is left unnumbered. Facing the xy plane
  // makes the whole z axis one point of the screen, and five numbers stacked on
  // that point are five numbers about nothing; the axis keeps its name, which
  // is all there is to say about it from there.
  //
  // Where each number falls and what it reads is Python's, in the same function
  // and off the same ruler the desktop's window uses. What is worked out here
  // is which edge it stands against and where that lands on the screen.
  _anchor() {
    const box = this.standing;
    if (this.camera === undefined || box === null) {
      this._write([], []);
      return;
    }
    // A camera move sets the position and orientation, but the matrices that
    // `_project` reads are brought up to date only by a render, which comes after
    // this. Without this the numbers would stand where the previous move left them.
    this.camera.updateMatrixWorld();
    const half = box.world / 2;
    const floor = -half;
    const at = this.camera.position;
    // Below the floor, the floor edges on the outline are the far ones.
    const flip = at.z < -half ? -1 : 1;
    const nearY = (at.y < 0 ? -half : half) * flip;
    const nearX = (at.x < 0 ? -half : half) * flip;
    this.upright = this._upright(half, this.upright);
    const sideX = this.upright[0] * half;
    const sideY = this.upright[1] * half;
    const outY = Math.sign(nearY);
    const outX = Math.sign(nearX);
    // The upright edge is a corner, so its numbers stand out along both floor
    // directions at once, away from the box.
    const up = [this.upright[0] * 0.7, this.upright[1] * 0.7];
    const headOn = this._headOn();
    const ticks = box.ticks || {};
    const segments = [];
    const written = [];
    const ruler = (axis, foot, out) => {
      if (headOn[AXES.indexOf(axis)]) return;
      for (const tick of ticks[axis] || []) {
        const from = foot(tick.at);
        segments.push(from, stepped(from, out, look.out.tick));
        written.push({ where: stepped(from, out, look.out.label), text: tick.text });
      }
    };
    ruler('x', (value) => [value, nearY, floor], [0, outY, 0]);
    ruler('y', (value) => [nearX, value, floor], [outX, 0, 0]);
    ruler('z', (value) => [sideX, sideY, value], [up[0], up[1], 0]);
    const names = [
      [0, nearY + outY * look.out.name, floor],
      [nearX + outX * look.out.name, 0, floor],
      [sideX + up[0] * look.out.name, sideY + up[1] * look.out.name, 0],
    ];
    this.axes.forEach((name, axis) => {
      if (name) written.push({ where: names[axis], text: name, name: true });
    });
    this._write(segments, written);
  }

  // The upright edge that carries the z axis, as the signs of its x and y: the
  // left of the two on the box's outline, kept while no other stands farther
  // left by more than the slack, so the numbers don't flicker where two edges
  // change places. This is `plot/surface.py`'s `upright` step for step, written
  // here because the page turns its camera without asking Python; the two must
  // stay in step, which the tests hold them to.
  _upright(half, held) {
    const at = this.camera.position;
    const target = this.controls.target;
    let aheadX = target.x - at.x;
    let aheadY = target.y - at.y;
    const length = Math.hypot(aheadX, aheadY);
    if (length < 1e-9) return held || CORNERS[0];
    aheadX /= length;
    aheadY /= length;
    const rightX = aheadY;
    const rightY = -aheadX;
    const spots = CORNERS.map(([signX, signY]) => {
      const awayX = signX * half - at.x;
      const awayY = signY * half - at.y;
      return [awayX * rightX + awayY * rightY, awayX * aheadX + awayY * aheadY];
    });
    const bearings = spots.every(([, ahead]) => ahead > 0)
      ? spots.map(([side, ahead]) => side / ahead)
      : spots.map(([side]) => side / half);
    const least = Math.min(...bearings);
    const kept = held
      ? CORNERS.findIndex(([x, y]) => x === held[0] && y === held[1])
      : -1;
    if (kept >= 0 && bearings[kept] <= least + look.slack) return CORNERS[kept];
    return CORNERS[bearings.indexOf(least)];
  }

  // Which axes point so nearly at the camera that they have no length on the
  // screen. The camera looks along the line from itself to the point it orbits,
  // which is the box's center until a pan moves it, so an axis is edge-on exactly
  // when it is parallel to that line - which is what each of the three presets
  // makes one of them. The desktop's `_head_on` measures from its view center
  // the same way.
  _headOn() {
    const away = this.camera.position.clone().sub(this.controls.target);
    const length = away.length();
    if (!length) return [false, false, false];
    return [away.x, away.y, away.z].map((value) => Math.abs(value) / length > look.edge);
  }

  // The dashes as geometry and the words as DOM, both from what `_anchor` just
  // worked out.
  //
  // What a frame costs is one projected point and two style writes per number,
  // which for a box of five ticks an axis and three names is under twenty of
  // each. The elements are pooled and their text is left alone where it has not
  // changed: a rotation runs this once a frame, and a layer emptied and
  // refilled that often is a layer the browser lays out that often.
  _write(segments, written) {
    if (this.marks !== undefined) {
      const flat = new Float32Array(segments.length * 3);
      segments.forEach((point, at) => flat.set(point, at * 3));
      this.marks.geometry.setAttribute('position', new THREE.BufferAttribute(flat, 3));
      this.marks.geometry.computeBoundingSphere();
      // The dashes belong to the box and the words to the naming, which is how
      // the desktop's two toggles divide them: a box with no numbers beside it
      // still says where its divisions fall.
      this.marks.visible = this.boxed && segments.length > 0;
    }
    const shown = this.lettered ? written : [];
    while (this.labels.length < shown.length) {
      const label = document.createElement('span');
      label.className = 'plot-mark';
      this.writing.appendChild(label);
      this.labels.push(label);
    }
    this.labels.forEach((label, at) => {
      if (at >= shown.length) {
        label.style.display = 'none';
        return;
      }
      const one = shown[at];
      const spot = this._project(one.where);
      label.style.display = '';
      label.classList.toggle('name', Boolean(one.name));
      if (label.textContent !== one.text) label.textContent = one.text;
      label.style.left = `${spot.x}px`;
      label.style.top = `${spot.y}px`;
    });
  }

  // One point of the box on the screen, through the very projection the card
  // draws the box with - which is what makes a number sit against the edge it
  // is about however the picture is turned.
  _project(where) {
    const point = new THREE.Vector3(where[0], where[1], where[2]);
    point.project(this.camera);
    const wide = this.canvas.clientWidth;
    const tall = this.canvas.clientHeight;
    return {
      x: (point.x * 0.5 + 0.5) * wide,
      y: (-point.y * 0.5 + 0.5) * tall,
    };
  }

  // -- the camera --------------------------------------------------------------

  // Where the camera stands, in the three numbers a person turns a picture by.
  // The page's own arithmetic, because a camera is a fact about the page: no
  // part of it is a value of anything that was evaluated.
  where() {
    const at = this.camera.position.clone().sub(this.controls.target);
    const distance = Math.hypot(at.x, at.y, at.z);
    const across = Math.hypot(at.x, at.y);
    const vertical = across <= distance * (POLE + 1e-9);
    const azimuth = (Math.atan2(at.y, at.x) * 180) / Math.PI;
    const elevation = (Math.atan2(at.z, across) * 180) / Math.PI;
    return {
      azimuth: Math.abs(azimuth) < 1e-8 ? 0 : azimuth,
      elevation: vertical ? Math.sign(at.z) * 90 : Math.abs(elevation) < 1e-8 ? 0 : elevation,
      distance,
    };
  }

  // The camera put where those three numbers say, which is where every preset,
  // every arrow key and a fresh pane leaves it. A distance of zero is no
  // distance at all: the presets turn the camera and leave it standing where it
  // was, so how far out the reader is looking from is not theirs to say.
  look(elevation, azimuth, distance, home = false, reset = false) {
    if (this.camera === undefined) return;
    this.homeView = home ? [elevation, azimuth, distance] : null;
    const far = home
      ? this.say.distance(this.canvas.clientWidth, this.canvas.clientHeight)
      : distance || this.where().distance;
    const up = (elevation * Math.PI) / 180;
    const around = (azimuth * Math.PI) / 180;
    const across = Math.cos(up);
    const radius = far * (Math.abs(across) < POLE ? POLE : across);
    this.camera.position.set(
      radius * Math.cos(around),
      radius * Math.sin(around),
      far * Math.sin(up),
    );
    if (reset) this.controls.target.set(0, 0, 0);
    this.camera.position.add(this.controls.target);
    this.settingCamera = true;
    this.controls.update();
    this.settingCamera = false;
    this._anchor();
    this._followed();
    this._paint();
  }

  // A demonstration step's own camera, which is that step's alone: where the
  // camera stood is kept, once, and the next step without a camera turns back
  // to it (`unpose`), so the steps after it arrive as they would have without
  // it. A turn by hand during the step goes with the step.
  pose(elevation, azimuth, distance) {
    if (this.camera === undefined) return;
    if (this.unposed === null) {
      this.unposed = {
        position: this.camera.position.clone(),
        target: this.controls.target.clone(),
        home: this.homeView,
      };
    }
    this.look(elevation, azimuth, distance, false, true);
  }

  unpose() {
    if (this.camera === undefined || this.unposed === null) return;
    this.camera.position.copy(this.unposed.position);
    this.controls.target.copy(this.unposed.target);
    this.homeView = this.unposed.home;
    this.unposed = null;
    if (this.homeView) return this.look(...this.homeView, true, true);
    this.controls.update();
    this._anchor();
    this._followed();
    this._paint();
  }

  orbit(across, up) {
    const at = this.where();
    this.look(
      Math.max(Math.min(at.elevation + up, 90), -90),
      at.azimuth + across,
      at.distance,
    );
  }

  // Turn the picture slowly, or stop turning it. Slow on purpose - a rotation
  // is for reading a shape from every side while the eye stays still. The
  // sentence is Python's, and names the key that stops it in the page's own
  // spelling.
  spin(rotating) {
    if (this.spinning !== null) {
      cancelAnimationFrame(this.spinning);
      this.spinning = null;
      this.said('');
      return;
    }
    let last = performance.now();
    const turn = (now) => {
      const ms = Math.min(Math.max(now - last, 0), look.maxSpinMs);
      last = now;
      this.orbit(look.spin * ms / 1000, 0);
      this.spinning = requestAnimationFrame(turn);
    };
    this.said(rotating);
    this.spinning = requestAnimationFrame(turn);
  }

  // -- the fields, the toggles and the keyboard ---------------------------------

  // A parameter field was left or Enter was pressed in one: hand the bounds
  // over as they were typed, two to a parameter. What they read as is Python's.
  _reranged() {
    if (this.parametric === null) return;
    this.say.ranged(
      this.parametric,
      ...['u0', 'u1', 'v0', 'v1'].map(
        (name) => this.ranges.fields.get(name).value.trim(),
      ),
    );
  }

  // A box field was left or Enter was pressed in one: hand all six over as
  // they were typed. What they read as is Python's, and an empty one
  // gives the box back to the plots.
  _framed() {
    this.say.framed(
      ...this.fields.map((name) => {
        const edit = this.strip.fields.get(name);
        const said = edit === undefined ? '' : edit.value.trim();
        this.sent.set(name, said);
        return said;
      }),
    );
  }

  // The camera dialog, kept up to date while it is open, which is what the
  // form's own subtitle promises: it is a readout as well as a field. The three
  // numbers are the page's own, so the page spells them.
  _followed(force = false) {
    if (this.sheet === null) return;
    const at = this.where();
    this.sheet.fill({
      azimuth: String(this.say.number(at.azimuth)),
      elevation: String(this.say.number(at.elevation)),
      distance: String(this.say.number(at.distance)),
    }, force);
  }

  legend() {
    this.listed = !this.listed;
    this._relabel();
  }

  // The box the picture stands in, on or off. It is drawn from the numbers the
  // last answer carried, so a pane with nothing in it has nothing to show.
  box() {
    this.boxed = !this.boxed;
    if (this.frame !== undefined) {
      this.frame.visible = this.boxed && this.standing !== null;
    }
    this._anchor();
    this._paint();
  }

  // The axis rays, on or off, apart from the box: like the box they wait for
  // the numbers of an answer.
  lining() {
    this.lined = !this.lined;
    if (this.rays !== undefined) {
      this.rays.visible = this.lined && this.standing !== null;
    }
    this._paint();
  }

  // The numbers along the box edges and the names of the axes, or neither.
  naming() {
    this.lettered = !this.lettered;
    this._anchor();
    this._paint();
  }

  // -- the picture, off the pane ------------------------------------------------

  // The command's copy, which is what the menu entry reaches. The key reaches
  // `_copied` below instead, and both end on the same road: a 3D pane has no
  // reading to carry, so what leaves it is always the picture.
  copy() {
    this._copyImage();
  }

  // Ctrl+C, arriving as a copy event. The default is cancelled so the browser
  // does not also copy whatever text happens to be selected; the picture is
  // written instead.
  _copied(event) {
    if (controls.evented(this.commands, 'copy') === null) return;
    event.preventDefault();
    this._copyImage();
  }

  _copyImage() {
    const shot = this._photograph();
    const clipboard = navigator.clipboard;
    if (shot === null) {
      this.say.copied('', NO_CARD);
      return;
    }
    if (typeof ClipboardItem === 'undefined' || clipboard === undefined
        || clipboard.write === undefined) {
      this.say.copied('', 'ClipboardItem is unavailable');
      return;
    }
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
  }

  // Export, which in a tab is a download: an object URL and a link clicked from
  // here, the one way to save a file that works in every browser.
  //
  // A PNG, which is also what the desktop's 3D window exports: there is no
  // painter path behind a card, so a picture of a solid is pixels on either
  // side of the program. The sentence Python says names the size.
  export() {
    const shot = this._photograph();
    const name = `plot${this.number}.png`;
    if (shot === null) {
      this.say.exported(name, 0, 0, NO_CARD);
      return;
    }
    shot.toBlob((blob) => {
      if (blob === null) {
        this.say.exported(name, 0, 0, 'canvas.toBlob gave nothing');
        return;
      }
      try {
        const address = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = address;
        link.download = name;
        document.body.appendChild(link);
        link.click();
        link.remove();
        // Freed on the next turn of the loop: revoked while the download is
        // still starting, the file is taken away from it.
        setTimeout(() => URL.revokeObjectURL(address), 0);
      } catch (refused) {
        this.say.exported(name, 0, 0, String(refused));
        return;
      }
      this.say.exported(name, shot.width, shot.height, '');
    }, 'image/png');
  }

  // The pane as one image in paper colors, as the desktop's export is: the card,
  // the writing on the box, and the names of what is standing on it.
  //
  // The card is painted on paper and read back in the same task, then painted
  // dark again, so the screen never shows the paper colors. The numbers and names
  // on the box are DOM over the card, so they are written onto the copy
  // afterwards, where `_write` last put them. The plot list goes in a strip of
  // its own above the picture rather than over it: a name is often as wide as
  // the pane allows, and the top of the picture is where the box, its z axis and
  // tall surfaces reach. A pane with no card answers with nothing, and the caller
  // says so.
  _photograph() {
    if (this.renderer === undefined) return null;
    const source = this.renderer.domElement;
    const ratio = source.width / Math.max(source.clientWidth, 1);
    const named = this._named();
    const strip = named.length
      ? Math.round((2 * LEGEND_MARGIN_PX + LEGEND_PX * 1.4 * named.length) * ratio)
      : 0;
    const shot = document.createElement('canvas');
    shot.width = source.width;
    shot.height = source.height + strip;
    const ctx = shot.getContext('2d');
    ctx.fillStyle = look.sheet.ground;
    ctx.fillRect(0, 0, shot.width, strip);
    this._onPaper(true);
    try {
      this._paint();
      ctx.drawImage(source, 0, strip);
    } finally {
      this._onPaper(false);
      this._paint();
    }
    ctx.save();
    ctx.translate(0, strip);
    this._letter(ctx, ratio);
    ctx.restore();
    this._namePlots(ctx, ratio, named);
    return shot;
  }

  // The names a photograph lists, each with its color on paper: those of the plots
  // drawn, while the legend is shown and as many as it has room for, and then the
  // values of their sliders.
  _named() {
    if (!this.listed) return [];
    const drawn = this.order
      .map((serial) => this.plots.get(serial))
      .filter((plot) => plot !== undefined && !plot.hidden);
    const named = drawn.slice(0, look.legend.rows)
      .map((plot) => ({ name: plot.name, paper: plot.paper }));
    const more = rest(drawn.length);
    if (more) named.push({ name: more, paper: look.sheet.text });
    for (const line of this.sliderLines) {
      named.push({ name: line, paper: look.sheet.text });
    }
    return named;
  }

  // The card's colors switched between the screen's and paper's: the ground, the
  // box, its rays and dashes, and every surface.
  _onPaper(on) {
    const inks = on ? look.sheet : look;
    this.renderer.setClearColor(new THREE.Color(inks.ground), 1);
    for (const [lines, ink] of [
      [this.frame, inks.box], [this.rays, inks.ray], [this.marks, inks.tick],
    ]) {
      lines.material.color.setHex(ink.color);
      lines.material.opacity = ink.alpha;
    }
    for (const plot of this.plots.values()) plot.onPaper(on);
  }

  // The numbers along the box edges and the names of the axes, written onto a
  // photograph where they stand over the card, in their own font and in the
  // paper's text color.
  _letter(ctx, ratio) {
    ctx.save();
    ctx.scale(ratio, ratio);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = look.sheet.text;
    for (const label of this.labels) {
      if (label.style.display === 'none') continue;
      const style = getComputedStyle(label);
      ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
      ctx.fillText(
        label.textContent,
        parseFloat(label.style.left),
        parseFloat(label.style.top),
      );
    }
    ctx.restore();
  }

  // The plot list, written into the strip above the picture, each name in its
  // paper color.
  _namePlots(ctx, ratio, named) {
    const size = LEGEND_PX * ratio;
    ctx.save();
    ctx.font = `${size}px "DejaVu Sans", "Liberation Sans", system-ui, sans-serif`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    let down = LEGEND_MARGIN_PX * ratio;
    for (const plot of named) {
      ctx.fillStyle = plot.paper;
      ctx.fillText(plot.name, LEGEND_MARGIN_PX * ratio, down);
      down += size * 1.4;
    }
    ctx.restore();
  }

  // -- the menus -----------------------------------------------------------

  // The canvas menu, which is every control the pane has an entry for. Every
  // word of it is Python's answer to the snapshot below.
  _menu(event) {
    this._offer(event, this.say.menu(this._state(null)));
  }

  // The same menu, dropped by the tool row's `menu` button under itself.
  _unfold(button) {
    controls.unfold(this.canvas, button, () => this.say.menu(this._state(null)),
      (name, value) => this.say.command(name, value));
  }

  // The menu one legend row offers, which is about that surface alone.
  _card(event, serial) {
    this._offer(event, this.say.card(this._state(serial)));
  }

  // Either menu, put up where the click was: what comes back is the name of a
  // control, which goes where every other one goes.
  _offer(event, entries) {
    controls.menu(this.canvas, event, entries, (name, value) =>
      this.say.command(name, value));
  }

  // This pane as the description of its controls has to read it: the panels and
  // the camera, which are the page's, and the serial of whatever the click was
  // over. What the surfaces are called and how they are drawn is Python's and
  // is not sent back to it.
  _state(pointed) {
    return {
      spinning: this.spinning !== null,
      boxed: this.boxed,
      axes: this.lined,
      names: this.lettered,
      legend: this.listed,
      pointed,
    };
  }

  // The gestures first - the arrow keys turn the camera and no menu entry names
  // them - and then the ladder, which is the keys the description says this
  // pane answers to.
  _pressed(event) {
    if (controls.editable(event.target)) return;
    const turns = {
      ArrowLeft: [look.orbit, 0],
      ArrowRight: [-look.orbit, 0],
      ArrowUp: [0, look.orbit],
      ArrowDown: [0, -look.orbit],
    };
    const turn = turns[event.key];
    if (turn !== undefined) {
      event.preventDefault();
      this.orbit(turn[0], turn[1]);
      return;
    }
    // Dismiss a floating editor before closing the pane.
    if (event.key === 'Escape') {
      event.preventDefault();
      if (this.variableEditor) this.variableEditor.close();
      else this.say.command('close', null);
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
}

// -- one surface on the card -------------------------------------------------------

// A surface as the card holds it: two drawings of one set of numbers.
//
// The solid is the triangles, colored a vertex at a time and lit; the lines are
// the wire grid of the samples, drawn over it in either look. Solid is the lit
// triangles with the lines on them in a dark shade of the surface's color; wire
// is the lines alone, lit as the triangles would be. Every color either look
// needs is uploaded whichever is on, because the toggle between them has to be
// a toggle - a round trip to the worker to see the same numbers drawn
// differently would be a wait for nothing.
//
// A wire surface has its hidden lines removed, the way Derive's plotter removed
// them: a see-through grid is a shape a reader has to solve rather than see.
// The triangles stay under the lines as an occluder, painted in the color of
// the canvas - an invisible body for the depth buffer to hide the far lines
// behind. In either look they are shoved a hair back by the polygon offset, so
// the lines lying on them win the depth test.
class Standing {
  constructor(serial, spec) {
    this.serial = serial;
    this.generation = 0;
    this.vertices = 0;
    this.triangles = 0;
    this.strandPoints = 0;
    this.geometry = new THREE.BufferGeometry();
    this.strands = new LineSegmentsGeometry();
    this.solid = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: look.wire.offset[0],
      polygonOffsetUnits: look.wire.offset[1],
    });
    this.occluder = new THREE.MeshBasicMaterial({
      color: new THREE.Color(look.ground),
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: look.wire.offset[0],
      polygonOffsetUnits: look.wire.offset[1],
    });
    this.mesh = new THREE.Mesh(this.geometry, this.solid);
    this.mesh.visible = false;
    // The lines are `look.wire.width` CSS pixels wide, like a 2D curve and like
    // the desktop's, at any pixel ratio. WebGL draws its own lines one pixel wide
    // whatever width is asked for, so these are three.js's wide lines: each
    // segment a strip of two triangles turned to face the camera, at the depth
    // of the line, so the depth test treats them as it would a line.
    this.lines = new LineSegments2(
      this.strands,
      new LineMaterial({ vertexColors: true, linewidth: look.wire.width }),
    );
    this.lines.visible = false;
    this.papered = false;
    this.respec(spec);
  }

  respec(spec) {
    this.label = spec.label;
    this.name = spec.name;
    this.color = spec.color;
    this.paper = spec.paper;
    this.wire = Boolean(spec.wire);
    this.hidden = Boolean(spec.hidden);
    this.mesh.material = this.wire ? this.occluder : this.solid;
    this._strandTints();
    this._shown();
  }

  enter(world) {
    world.add(this.mesh);
    world.add(this.lines);
  }

  // The size of the card in CSS pixels, which the lines' width is measured in.
  measure(size) {
    this.lines.material.resolution.copy(size);
  }

  leave() {
    if (this.mesh.parent) this.mesh.parent.remove(this.mesh);
    if (this.lines.parent) this.lines.parent.remove(this.lines);
    this.geometry.dispose();
    this.strands.dispose();
    this.solid.dispose();
    this.occluder.dispose();
    this.lines.material.dispose();
  }

  // The geometry Python built, put where the card can see it.
  //
  // A floor moved with the grid left alone gives a mesh of exactly the shape
  // the last one had - the same vertices in the same order, standing in
  // different places - so the buffers are written through and the index, which
  // says which of them make triangles, is left alone. That is the difference
  // between re-sampling a surface and building one: the triangles are already
  // on the card and are not sent again.
  upload(message) {
    const vertices = typed(message.vertices, this.label);
    const faces = typed(message.faces, this.label, Uint32Array);
    const colors = typed(message.colors, this.label);
    // The colors on the screen and on paper; the attribute holds a copy of one.
    this.tints = [colors, typed(message.papercolors, this.label)];
    this.vertices = vertices.length / 3;
    this.triangles = faces.length / 3;
    if (this._rewritable(vertices, faces)) {
      const position = this.geometry.attributes.position;
      position.array.set(vertices);
      position.needsUpdate = true;
      const color = this.geometry.attributes.color;
      color.array.set(colors);
      color.needsUpdate = true;
    } else {
      this.geometry.setIndex(new THREE.BufferAttribute(faces, 1));
      this.geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
      this.geometry.setAttribute('color', new THREE.BufferAttribute(colors.slice(), 3));
    }
    this.geometry.computeBoundingSphere();
    this._strands(message);
    this._shown();
  }

  // Whether the mesh on the card is the same mesh, standing somewhere else.
  //
  // The same size is not the same triangles: a surface with a hole in it keeps
  // only the faces that reach, so a hole that moved is a different mesh over
  // the same number of vertices. Hence the comparison, which is a pass over an
  // array that is already here and is what buys the pass over one that is not.
  _rewritable(vertices, faces) {
    const position = this.geometry.attributes.position;
    const index = this.geometry.index;
    if (position === undefined || index === null) return false;
    if (position.array.length !== vertices.length) return false;
    if (index.array.length !== faces.length) return false;
    for (let at = 0; at < faces.length; at += 1) {
      if (index.array[at] !== faces[at]) return false;
    }
    return true;
  }

  _strands(message) {
    const points = typed(message.wire, this.label);
    this.strandPoints = points.length / 3;
    this.wireTints = [
      typed(message.wirecolors, this.label),
      typed(message.paperwirecolors, this.label),
    ];
    this.edgeTints = [
      typed(message.edgecolors, this.label),
      typed(message.paperedgecolors, this.label),
    ];
    // Each segment's two ends are one instance of the strip; the buffers hold
    // them as the pairs of points Python sent, so they are written through when
    // their number stays the same. Otherwise the old buffers are let go first:
    // three.js keeps the number of instances it first drew a geometry with until
    // the geometry is disposed, and would draw only that many of a longer list.
    const start = this.strands.attributes.instanceStart;
    if (start !== undefined && start.data.array.length === points.length) {
      start.data.array.set(points);
      start.data.needsUpdate = true;
      this.strands.computeBoundingBox();
      this.strands.computeBoundingSphere();
    } else {
      this.strands.dispose();
      this.strands.setPositions(points.slice());
      this.strands.setColors(new Float32Array(points.length));
    }
    this._strandTints();
  }

  // The lines' colors for the look and the ground they are on: lit as a wire,
  // or dark over the lit triangles, on the screen or on paper.
  _strandTints() {
    const color = this.strands.attributes.instanceColorStart;
    const tints = this.wire ? this.wireTints : this.edgeTints;
    if (color === undefined || tints === undefined) return;
    color.data.array.set(tints[this.papered ? 1 : 0]);
    color.data.needsUpdate = true;
  }

  // The surface in its paper colors, or back in its screen colors. The wire's
  // occluder takes the ground's color, so it hides what is behind on either.
  onPaper(on) {
    this.papered = on;
    const color = this.geometry.attributes.color;
    if (color !== undefined && this.tints !== undefined) {
      color.array.set(this.tints[on ? 1 : 0]);
      color.needsUpdate = true;
    }
    this._strandTints();
    this.occluder.color.set(on ? look.sheet.ground : look.ground);
  }

  match(box) {
    this.matches = box && this.ranges && box.ranges.every((v, i) => v === this.ranges[i]);
    this._shown();
  }

  _shown() {
    const drawn = !this.hidden && Boolean(this.matches) && this.triangles > 0;
    this.mesh.visible = drawn;
    // A space curve is lines with no triangles, so the lines are counted alone.
    this.lines.visible = !this.hidden && Boolean(this.matches) && this.strandPoints > 0;
  }
}

// -- odds and ends ---------------------------------------------------------------

// A typed array is what a 1-D contiguous array crosses as, and anything else
// means the conversion took the slow road. Saying so is cheaper than wondering
// why a surface takes a second to appear - and a surface is thousands of
// numbers where a curve is hundreds.
function typed(array, label, kind = Float32Array) {
  if (!ArrayBuffer.isView(array)) {
    console.warn(`${label}: geometry arrived as ${array && array.constructor
      && array.constructor.name}, not a typed array`);
    return kind.from(array || []);
  }
  return array;
}

// What the legend says in its last row about the plots it has no room to name, of
// `count` in all, or nothing where it names them all. The words are Python's.
function rest(count) {
  const left = count - look.legend.rows;
  return left > 0 ? look.legend.more.replace('{count}', left) : '';
}

// Show or hide the group of a strip one field is in: the run of words and fields
// it stands in, and the hairline in front of it.
function grouped(field, on) {
  if (field === undefined) return;
  const run = field.parentElement;
  run.style.display = on ? '' : 'none';
  const before = run.previousElementSibling;
  if (before && before.classList.contains('plot-divider')) {
    before.style.display = on ? '' : 'none';
  }
}

// One point of the box stepped out of it, along a direction and by a distance,
// which is where a tick mark ends and where its number stands.
function stepped(from, out, far) {
  return [from[0] + out[0] * far, from[1] + out[1] * far, from[2] + out[2] * far];
}
