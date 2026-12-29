// The page: a terminal, a runtime, and the program between them.
//
// What runs here is the app instance - Textual, Rich and this package, and no
// mathematics at all. The mathematics is a Web Worker away, has a Pyodide of
// its own, and is reached only by the Python in `rederive.web.engine`; nothing
// in this file knows what a request looks like or what an answer means. That
// is the same split the desktop program has, with `postMessage` where the
// desktop has a pipe.
//
// The one message this file does look at is a plot sampling. Its answer is
// typed arrays and is for the canvas rather than for Python, so the worker's
// messages are listened to twice: Python's own handler takes the pickles and
// steps over these, and the drawing modules take these and step over the
// pickles. The arrays therefore go from the interpreter that computed them to
// the canvas that draws them, and never become a Python object on this thread.
//
// There are two drawing modules, a flat picture and a solid one sharing no
// drawing at all, and one of them is asked first: a sampling is acknowledged
// exactly once, and the acknowledgement is what lets the next one go out.
//
// Nor does this file render anything. The one spelling of an expression is the
// one Python wrote; what crosses to JS is the bytes a terminal would have been
// sent, and xterm.js draws them exactly as a terminal would.
//
// Every URL named below is relative to this file. Nothing is fetched from a
// CDN, which is what `tools/build_web.py` is for. The one thing this page ever
// asks another host for is one of the original's demonstrations, and only when
// the user has chosen one: see `demos.js`.

import * as demos from './demos.js';
import * as files from './files.js';
import * as keys from './keys.js';
import * as plots from './plot2d.js';
import * as solids from './plot3d.js';

const SCREEN = 'screen';
const CHROME = 'chrome';
// What the stylesheet reads to know there is a program behind the controls that
// ask it for something. The markup says which controls those are.
const RUNNING = 'running';
const MANIFEST = 'manifest.json';

// The title page, in the words the program opens with itself. What loads here
// stands where the greeting will stand and says the same things, so that the
// screen the program takes over is the one that was already there.
const TITLE = 'R E D E R I V E';
const TAGLINE = 'A Mathematical Assistant';

// What the page says for itself while there is nothing else to look at. The
// first paragraph is what the program is, since a minute spent waiting is the
// one minute a visitor will read anything at all; the second is what the wait
// is for, written against a measurement rather than an apology. The one thing
// neither may do is imply that something is wrong: a first visit spends most
// of its time on the wire.
//
// A paragraph is one string and is broken to the terminal it finds, since a
// phone is forty columns wide and prose hard-wrapped at seventy-six reads on
// one as every second line half empty.
const OPENING = [
  'Rederive simplifies, solves, expands and plots, symbolically and' +
    ' numerically, and typesets its answers. The menu along the foot of the' +
    ' screen is the whole of the interface.',
  'All of it runs in this tab. About 41 MB comes down the first time and is' +
    ' cached afterwards, and what follows that is compiling Python a desktop' +
    ' would have compiled once.',
];

// What the page says once the program has left the screen to it again.
const ENDED = 'Rederive has ended.';
const AGAIN = 'Press Enter or click here to start it again.';

// The widest the prose is set, however wide the window is: text is read across,
// and a line that runs the whole of a desktop screen is not.
const COLUMNS = 72;

// Four quadrants, turning, and how long each is held. They are block elements
// rather than the braille a spinner is usually made of because both renderers
// draw these themselves (the canvas one has no braille), so no font on the
// machine has to have them.
const SPINNER = ['▘', '▝', '▗', '▖'];
const TICK = 125;

// Bold for the name, dim for what is said around it, green for a phase that is
// done. The loading screen is the one place this file writes any style at all:
// everything after it is the terminal the program itself has written.
const BOLD = '\x1b[1m';
const DIM = '\x1b[2m';
const DONE = '\x1b[32m';
const PLAIN = '\x1b[0m';

// The font the display is measured in. DejaVu is what the typeset math was
// checked against, and the page serves it (see the `@font-face` rules in
// `index.html`); the rest are only for a page whose fonts failed to load. Box
// drawing does not come from the font at all under the canvas and WebGL
// renderers - xterm draws those itself, to the cell - which is why the
// fraction bars and integral rails join whatever this resolves to.
const FONT = '"DejaVu Sans Mono", "Liberation Mono", Menlo, Consolas, monospace';
const FONT_SIZE = 16;

// Each face of the font the program writes in: bold and italic as well as the
// plain one, since a glyph is drawn into the renderer's atlas once, the first
// time it is seen, and one drawn from a fallback before its face arrived would
// stay that way.
const FACES = ['normal 400', 'italic 400', 'normal 700', 'italic 700'];

// The faces loaded before the terminal is made, which measures its cells in
// the font it is given. A face that fails to load leaves the fallbacks in
// `FONT` to draw it, which is better than no page.
const faces = () =>
  Promise.all(
    FACES.map((face) =>
      document.fonts.load(`${face} ${FONT_SIZE}px "DejaVu Sans Mono"`).catch(() => []),
    ),
  );

// How far a finger moves before a touch is a swipe rather than a tap, in
// pixels, and how far a swipe goes for each notch of the wheel it stands for:
// two rows down, the scroll Textual gives a notch, and a third of the
// terminal's width across.
const SLOP = 10;
const NOTCH_ROWS = 2;
const NOTCH_SHARE = 3;

// How long a finger rests in one place before it is a long press, in
// milliseconds: about what a phone's own long press takes.
const HOLD = 500;
const HELD = 'held';

// What the page says while it is loading, and where it says it: in the
// terminal itself, since that is the one thing on the page and the program
// takes it over with the alternate screen the moment it starts.
const say = (term, text) => term.write(text + '\r\n');

// When each phase finished, for a measurement that does not need a stopwatch
// held to the screen. Read it out of the console, or off `window.rederive`.
const timings = {};
const mark = (name, since) => {
  timings[name] = Math.round(performance.now() - since);
};

// The turning of whichever phase is running, which nothing else on the page may
// be writing over: it lives out here so that the handler that reports a failure
// can stop it before it says anything.
let ticking = null;
const stop = () => {
  clearInterval(ticking);
  ticking = null;
};

// Prose broken to a width, on spaces, which is the one thing a terminal will
// not do for itself.
function wrapped(text, width) {
  const lines = [];
  let line = '';
  for (const word of text.split(' ')) {
    if (line && line.length + 1 + word.length > width) {
      lines.push(line);
      line = word;
    } else {
      line = line ? line + ' ' + word : word;
    }
  }
  return line ? lines.concat(line) : lines;
}

// Where the page sets its own writing: a column no wider than `COLUMNS`,
// centred in the window, and a way of centring one line inside that column. The
// title page and the card that closes a session are laid out through this, so
// the words a session ends with stand where the words it opened with stood.
function frame(term) {
  const width = Math.min(COLUMNS, Math.max(24, term.cols - 4));
  const left = ' '.repeat(Math.max(0, Math.floor((term.cols - width) / 2)));
  return {
    width,
    left,
    centred: (text) =>
      left + ' '.repeat(Math.max(0, Math.floor((width - text.length) / 2))) + text,
  };
}

// A block of that width, placed as a title page rather than run down from the
// top corner: high rather than halfway, which is how the program spaces its own
// greeting, and hard against the top of a window too short to spare the room.
function placed(term, height) {
  term.write('\r\n'.repeat(Math.max(0, Math.floor((term.rows - height) / 3))));
}

// The loading screen, and what drives it a phase at a time.
//
// The block is placed as a whole: its height is counted before a line of it is
// written, which is what `placed` is for.
//
// The version is the one thing here the page cannot know for itself, so the
// name goes up first and everything under it waits for the manifest.
function opening(term) {
  const { width, left, centred } = frame(term);
  const paragraphs = OPENING.map((text) => wrapped(text, width));
  // The two names, the version, the prose and the two phases, with the blank
  // lines that space them.
  const height = 5 + paragraphs.reduce((n, lines) => n + lines.length + 1, 0) + 2;

  placed(term, height);
  say(term, BOLD + centred(TITLE) + PLAIN);
  say(term, DIM + centred(TAGLINE) + PLAIN);

  // One line of the loading screen, opened when a phase starts and closed with
  // what it cost. A user watching a page load wants to know that it is still
  // going and roughly how far along it is, and the honest way to say both is to
  // name each piece as it is fetched, to keep something turning while it is,
  // and to print the seconds it took. The line is rewritten from its start
  // each time rather than appended to, which is what lets the count run.
  let phase = null;
  const named = (what) =>
    '\r\x1b[K' + left + '  ' + what + ' ' +
    DIM + '.'.repeat(Math.max(2, 22 - what.length)) + PLAIN + ' ';
  const opened = (what) => {
    phase = { what, since: performance.now() };
    term.write(named(what));
  };

  return {
    version(release) {
      say(term, '');
      // A build that names no version leaves the line blank rather than the
      // block a line shorter than it was placed for.
      say(term, release ? DIM + centred('Version ' + release) + PLAIN : '');
      say(term, '');
      for (const lines of paragraphs) {
        for (const text of lines) say(term, left + text);
        say(term, '');
      }
    },

    starting(what) {
      opened(what);
      ticking = setInterval(() => {
        const spent = performance.now() - phase.since;
        const turn = SPINNER[Math.floor(spent / TICK) % SPINNER.length];
        term.write(named(phase.what) + turn + ' ' + (spent / 1000).toFixed(1) + ' s');
      }, TICK);
    },

    finished(name) {
      stop();
      mark(name, phase.since);
      const spent = (timings[name] / 1000).toFixed(1);
      term.write(named(phase.what) + DONE + spent + ' s' + PLAIN + '\r\n');
    },

    // The last phase stands still. What follows it is the program taking the
    // screen for itself, and a timer still turning would be writing over it.
    last(what) {
      opened(what);
    },
  };
}

// The end of a session, on the screen the program hands back.
//
// A tab cannot start the program again where it stopped: this page loads
// Pyodide and the program once and does not restart them, so beginning again
// is a reload, and the only thing this card has to
// say is how to ask for one. It offers the gesture as well as the words, since
// a reader who has just quit is looking at this screen and not at the browser's
// toolbar - and it is Enter or a click rather than any key at all, so that a
// hand resting on the keyboard does not restart anything.
//
// The screen is cleared first. What is under it is the loading screen the
// program covered up, and a farewell written over the top of a half-finished
// title page is the one thing this card must not look like.
function ending(term) {
  const { centred } = frame(term);
  // Nothing is typed at this screen, and a cursor left blinking under the last
  // line reads as a prompt that answers nothing.
  term.write('\x1b[?25l\x1b[2J\x1b[H');
  placed(term, 5);
  say(term, BOLD + centred(TITLE) + PLAIN);
  say(term, DIM + centred(TAGLINE) + PLAIN);
  say(term, '');
  say(term, centred(ENDED));
  say(term, DIM + centred(AGAIN) + PLAIN);
  const again = () => location.reload();
  term.onKey(({ domEvent }) => {
    if (domEvent.key === 'Enter') again();
  });
  const screen = document.getElementById(SCREEN);
  screen.addEventListener('click', again);
  // A tap never becomes a click here, `tapping` having cancelled it.
  screen.addEventListener('touchend', again);
}

function terminal() {
  const term = new Terminal({
    fontFamily: FONT,
    fontSize: FONT_SIZE,
    // The program owns the whole screen and keeps no history above it: a
    // scrollback buffer here would only ever hold what the alternate screen
    // covered up.
    scrollback: 0,
    // What the unicode11 addon needs before it may be loaded.
    allowProposedApi: true,
    // The program takes the mouse, so selecting text off the screen is a
    // modified drag, as in a desktop terminal: Shift, or on a Mac Option, which
    // xterm.js honors only with this set (Shift does not select there).
    macOptionClickForcesSelection: true,
    // The kitty keyboard protocol, which the program turns on to tell keys
    // apart that a plain terminal sends alike, such as Shift-Enter and Enter.
    vtExtensions: { kittyKeyboard: true },
    theme: { background: '#000000', foreground: '#d0d0d0' },
  });
  // Ctrl-C over a selection copies it, which is what a page has taught everyone
  // to expect. Declining the key leaves the browser to fire its copy event, which
  // xterm.js answers with the selection; with nothing selected the key goes to
  // the program as before. Any key or click sent on clears the selection.
  //
  // Ctrl-V is declined always, for the same reason: the browser then fires its
  // paste event, which xterm.js sends on as a paste, the way Ctrl-Shift-V
  // arrives. Reading the clipboard from the program instead would be a
  // permission to ask for, where the browser's own paste needs none.
  term.attachCustomKeyEventHandler((event) => {
    const ctrl = event.ctrlKey && !event.shiftKey && !event.altKey && !event.metaKey;
    const key = event.key.toLowerCase();
    return !(ctrl && (key === 'v' || (key === 'c' && term.hasSelection())));
  });
  term.loadAddon(new Unicode11Addon.Unicode11Addon());
  term.unicode.activeVersion = '11';
  const fit = new FitAddon.FitAddon();
  term.loadAddon(fit);
  const screen = document.getElementById(SCREEN);
  term.open(screen);
  render(term, true);
  fit.fit();
  keys.settle(term);
  // A click anywhere puts the keyboard back on the terminal, since there is
  // nothing else on the page for it to be on.
  screen.addEventListener('mousedown', () => keys.settle(term));
  // The program has a right-click menu of its own while it takes the mouse, so the
  // browser's would only open on top of it. Shift still gets the browser's menu, as it
  // gets a selection.
  screen.addEventListener('contextmenu', (event) => {
    if (term.modes.mouseTrackingMode !== 'none' && !event.shiftKey) event.preventDefault();
  });
  tapping(term, screen);
  // Refitting posts a resize, which the driver turns into the event a program
  // on a desktop would have got from SIGWINCH.
  let pending = null;
  window.addEventListener('resize', () => {
    clearTimeout(pending);
    pending = setTimeout(() => fit.fit(), 100);
  });
  return term;
}

// A tap is a click, a swipe is the wheel and a long press is a right-click, which
// is the whole of what a touch screen needs from this program: the menus are words
// on a band, pointing at one is how the mouse works them on a desktop, the wheel is
// how a pane, a list and a page of help are scrolled, and a right-click opens the
// menu on an expression.
//
// The reports are written by hand and fed back in as if the terminal had sent them.
// SGR, because that is the encoding the driver turned on, and it is the only one
// that says which button was released. xterm.js has touch handling of its own, which
// turns a swipe into the wheel but not a tap into a click. It listens on the document,
// so a touch is stopped short of there, or each swipe would scroll twice.
//
// A swipe goes the way the page under it would go: a finger moving up brings in
// what is below. It is held to the axis it set off along, and it is heard where
// it started, which is the pane it was meant for.
//
// A long press is heard while the finger is still down, as a phone's own is, so
// that the menu coming up says when to let go. The rest of that touch does nothing:
// the menu opens under the finger, and letting go is not choosing from it.
//
// The touch is cancelled rather than let through: a tap the browser is allowed
// to finish produces a second, synthetic mouse press a moment later, and the
// program would see every tap twice. Cancelling it also takes away the focus a
// tap would have given, so the terminal is focused by hand where the program is
// waiting for text - on the release, which is the half of a tap a browser lets
// put a keyboard up. A keyboard put away with the phone's own key leaves the
// terminal focused, and focusing it again would not bring the keyboard back,
// which is what the blur is for.
function tapping(term, element) {
  let at = null;
  let from = null;
  // The axis of a swipe, or HELD once the touch has been a long press.
  let axis = null;
  let holding = null;
  const within = (value, most) => Math.min(most, Math.max(1, Math.ceil(value)));
  const measured = () =>
    (element.querySelector('.xterm-screen') || element).getBoundingClientRect();
  const cell = (touch) => {
    const box = measured();
    return {
      column: within((touch.clientX - box.left) / (box.width / term.cols), term.cols),
      row: within((touch.clientY - box.top) / (box.height / term.rows), term.rows),
    };
  };
  // Press and release in one go. A finger has no button to hold down, and a press
  // with no release would leave the program dragging.
  const click = (button) => {
    term.input(`\x1b[<${button};${at.column};${at.row}M`, false);
    term.input(`\x1b[<${button};${at.column};${at.row}m`, false);
  };
  const dropped = () => {
    clearTimeout(holding);
    at = null;
  };
  const held = () => {
    axis = HELD;
    click(2);
  };
  for (const name of ['touchstart', 'touchmove', 'touchend']) {
    element.addEventListener(name, (event) => event.stopPropagation());
  }
  element.addEventListener('touchstart', (event) => {
    dropped();
    if (event.touches.length !== 1) return;
    const touch = event.touches[0];
    at = cell(touch);
    from = { x: touch.clientX, y: touch.clientY };
    axis = null;
    holding = setTimeout(held, HOLD);
    event.preventDefault();
  }, { passive: false });
  element.addEventListener('touchmove', (event) => {
    if (at === null) return;
    event.preventDefault();
    if (axis === HELD) return;
    const touch = event.touches[0];
    const dx = from.x - touch.clientX;
    const dy = from.y - touch.clientY;
    if (axis === null) {
      if (Math.hypot(dx, dy) < SLOP) return;
      clearTimeout(holding);
      axis = Math.abs(dy) >= Math.abs(dx) ? 'y' : 'x';
    }
    const box = measured();
    const across = axis === 'x';
    const step = across ? box.width / NOTCH_SHARE : NOTCH_ROWS * box.height / term.rows;
    const travel = across ? dx : dy;
    const notches = Math.trunc(travel / step);
    if (notches === 0) return;
    // Up and down are 64 and 65, left and right 66 and 67.
    const button = (across ? 66 : 64) + (notches > 0 ? 1 : 0);
    for (let n = 0; n < Math.abs(notches); n += 1) {
      term.input(`\x1b[<${button};${at.column};${at.row}M`, false);
    }
    if (across) from.x -= notches * step;
    else from.y -= notches * step;
  }, { passive: false });
  element.addEventListener('touchend', (event) => {
    if (at === null) return;
    event.preventDefault();
    if (axis === null) {
      if (keys.wanted()) {
        if (document.activeElement === term.textarea) term.blur();
        term.focus();
      }
      click(0);
    }
    dropped();
  }, { passive: false });
  element.addEventListener('touchcancel', dropped);
}

// The browser's Back, as the program's Esc. A phone has a Back key and no Esc,
// and leaving the page would end the session with nothing to bring it back.
//
// What Back undoes is a history entry, so one is kept above the page and put
// back once Back has taken it. It is put back on the next touch or key rather
// than at once, because a browser skips over an entry that was added with no
// gesture behind it: two Backs in a row still leave the page, which is a way
// off it that stays.
//
// The address under that entry is the one the page was opened at, and the
// worksheet a link has written since is put back over it, so that taking the
// Esc does not take the link away.
//
// What comes back is how to stop, for the screen the program leaves behind: once
// there is no program, Back is the browser's again.
function backing(term) {
  if (!keys.TOUCH.matches) return () => {};
  let armed = false;
  const arm = () => {
    if (armed) return;
    armed = true;
    history.pushState(null, '');
  };
  const back = () => {
    armed = false;
    const written = files.written();
    if (written !== null) history.replaceState(null, '', written);
    term.input('\x1b', true);
  };
  const gestures = ['touchend', 'keydown'];
  for (const name of gestures) window.addEventListener(name, arm, true);
  window.addEventListener('popstate', back);
  return () => {
    for (const name of gestures) window.removeEventListener(name, arm, true);
    window.removeEventListener('popstate', back);
    if (armed) history.back();
  };
}

// WebGL, with canvas behind it. Both draw box-drawing and block glyphs
// themselves, to the cell, which is all the program's output relies on; the
// DOM renderer takes those from the font and is not used at all.
//
// A dropped context is the reason this is a function rather than four lines:
// the addon stops drawing and the terminal is left blank forever unless
// something puts a renderer back. One more attempt at WebGL, then canvas,
// whose context is far less likely to be lost.
function render(term, retry) {
  try {
    const webgl = new WebglAddon.WebglAddon();
    webgl.onContextLoss(() => {
      webgl.dispose();
      render(term, false);
    });
    term.loadAddon(webgl);
    return 'webgl';
  } catch (error) {
    console.warn('WebGL is unavailable, drawing on canvas instead:', error);
  }
  if (retry) {
    try {
      term.loadAddon(new CanvasAddon.CanvasAddon());
      return 'canvas';
    } catch (error) {
      console.warn('canvas is unavailable too, leaving the DOM renderer:', error);
    }
  }
  return 'dom';
}

// Start the first engine alongside the page. A second message releases its
// handshake when Python can receive it. A replacement after Esc uses the same
// protocol, with no delay between the two messages.
//
// A module worker, because Pyodide refuses to load in a classic one at all.
//
// The plot listener goes on here rather than anywhere else, because a worker is
// replaced whenever one dies and a listener attached elsewhere would be
// listening to a worker that is gone. It runs beside Python's own handler and
// neither knows about the other: each recognizes its own messages and lets the
// rest by.
function spawn(manifest) {
  const worker = new Worker('worker.js', { type: 'module' });
  worker.addEventListener('message', (event) => {
    if (!solids.heard(event.data)) plots.heard(event.data);
  });
  worker.postMessage({
    indexURL: new URL(manifest.pyodide, location.href).href,
    packages: manifest.packages,
    wheels: manifest.worker.map((name) => new URL(name, location.href).href),
  });
  return worker;
}

// The row of controls in the corner: the two things about it that are the
// page's own rather than any one control's.
//
// **The keyboard belongs to the program, whatever on the page is pressed.** A
// button or a link can take the focus when it is clicked, and the keystroke after
// that would be the page's rather than the program's - a `q` that quits nothing
// - so the press's default is cancelled, which leaves the focus in the terminal
// and still delivers the click. One listener for the whole corner, since this
// is true of every control in it and of the menus under them; what a
// control does once it has been used stays its own module's business.
//
// **And most of them are the program's.** Which ones is marked in the markup;
// all this holds is whether there is a program behind them, which is a fact
// about the page and known here and nowhere else.
function chrome() {
  const row = document.getElementById(CHROME);
  row.addEventListener('mousedown', (event) => event.preventDefault());
  return {
    working(state) {
      row.classList.toggle(RUNNING, state);
    },
  };
}

async function main() {
  await faces();
  const term = terminal();
  const corner = chrome();
  files.wire(term);
  demos.wire(term);
  plots.wire(term);
  solids.wire(term);
  const screen = opening(term);
  const started = performance.now();
  const manifest = await (await fetch(MANIFEST)).json();
  screen.version(manifest.rederive);
  let starting = spawn(manifest);
  // A failed worker script cannot wait for the connection message. If it
  // fails before Python installs its error handler, try again on connection.
  starting.onerror = () => {
    starting.terminate();
    starting = null;
  };

  screen.starting('the program');
  const { loadPyodide } = await import('./' + manifest.pyodide + 'pyodide.mjs');
  const pyodide = await loadPyodide({
    indexURL: manifest.pyodide,
    packages: manifest.page.map(name => new URL(name, location.href).href),
  });
  screen.finished('runtime');
  screen.last('the screen');

  pyodide.globals.set('TERMINAL', term);
  pyodide.globals.set('SPAWN', () => {
    const worker = starting || spawn(manifest);
    starting = null;
    worker.postMessage('ready');
    return worker;
  });
  pyodide.globals.set('PLOTS', plots);
  pyodide.globals.set('SOLIDS', solids);
  pyodide.globals.set('FILES', files);
  pyodide.globals.set('DEMOS', demos);
  pyodide.globals.set('KEYBOARD', keys.typing(term));
  window.rederive = { term, pyodide, timings, plots, solids, files, demos };
  // The first frame the program draws for itself, which is the moment there is
  // something behind the controls that ask it for anything: by now Python has
  // handed each of those modules what it does, and everything the corner offers
  // is answerable. It is also where the wait is taken as over, and the two are
  // the same instant rather than two guesses at it.
  let unbacking = null;
  term.onRender(() => {
    if (timings.prompt !== undefined) return;
    mark('prompt', started);
    corner.working(true);
    unbacking = backing(term);
  });

  // `run_async` and never `run`: there is one thread here and the loop is the
  // browser's, so the app is awaited rather than run inside a loop of its own.
  await pyodide.runPythonAsync(`
from rederive.web.boot import start

await start(TERMINAL, SPAWN, PLOTS, SOLIDS, FILES, DEMOS, KEYBOARD)
`);
  mark('session', started);
  corner.working(false);
  if (unbacking !== null) unbacking();
  ending(term);
}

main().catch((error) => {
  // Never silence: whatever went wrong goes where the user is looking as well
  // as into the console, since a page that stops loading and says nothing is
  // indistinguishable from a page that is still loading. The loading screen is
  // stopped first, so that nothing is still counting under the report.
  stop();
  console.error(error);
  const term = window.rederive && window.rederive.term;
  const said = '\r\n' + String(error && error.stack ? error.stack : error) + '\r\n';
  if (term) term.write(said.replace(/\n/g, '\r\n'));
  else document.body.textContent = said;
});
