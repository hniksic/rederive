// What a tab has instead of a filesystem: a download, a picker, an address.
//
// A page cannot open a file and cannot write one. What it has is a few
// gestures, and this file is those and the page's menu they are on, and
// nothing else - the store that gives them names, and every decision
// about what goes where, is Python's in `rederive.platform.web` and
// `rederive.web.files`.
//
// * **Save downloads.** A worksheet leaves the tab the only way anything
//   leaves a tab, as a file the browser puts wherever the user keeps them.
// * **A file comes in by being handed over.** A command that reads a file
//   opens the browser's file dialog, which a browser allows only for a few
//   seconds after a key or a click: the keypress that chose the command is
//   what lets it open, and where it cannot, the program asks for a name
//   instead. The files a worksheet loads are named inside it, and are handed
//   over beforehand, picked with Add supporting files or dropped on the page.
//   A single worksheet handed over that way is offered for opening as well.
// * **A link is the address.** The worksheet goes in the fragment, which is
//   the half of a URL no server is ever sent, so a shared link carries the
//   mathematics and tells nobody about it.
// * **A printout goes to the browser's print dialog.** A page can't reach a
//   printer either, but it can show the browser's dialog, which can.
//
// The controls are on one menu in a corner rather than in a bar, because the
// terminal is the page and a bar would take a row of it away from the program.
// It is faded until pointed at, and the keyboard goes back to the terminal the
// moment anything on it has been used. Its first two items are the program's
// own Transfer Load Derive and Transfer Save Derive, for a reader who has not
// learned the keys; Open's dialog is opened by the click itself, since by the
// time the program gets to it the click may no longer allow one. Beside the
// gestures the menu carries the one piece of housekeeping a tab that remembers
// its settings needs, which is a way to make it forget them.

const NOTICE_SECONDS = 8;

// Long enough for the browser to have started the download. Revoking sooner
// cancels it; never revoking leaks the whole worksheet for the life of the tab.
const REVOKE_MS = 60000;

import { settle } from './keys.js';
import { dropdown } from './menu.js';

let terminal = null;
let handlers = null;
let notice = null;
let timer = null;
let chooser = null;

// Called by the page as it builds itself, and before Python knows anything
// about any of this: the DOM is wired here, and what the controls *do* arrives
// later, with `attend`. A control pressed in between says so rather than
// throwing, since the interesting few seconds of this page are the ones before
// the program has started.
export function wire(term) {
  terminal = term;
  notice = document.getElementById('notice');
  notice.addEventListener('click', () => {
    unsaid();
    focus();
  });
  const menu = dropdown(term, named('page'), named('gestures'));
  // A choice closes the menu, whatever it was: the one that leaves the page
  // included, since the tab it opens takes the pointer with it.
  named('gestures').addEventListener('click', () => menu.show(false));
  const picker = document.getElementById('picker');
  named('pick').addEventListener('click', () => {
    // The value is cleared first so that picking the same file twice is two
    // events: `change` says nothing when what was picked has not changed.
    picker.value = '';
    picker.click();
  });
  picker.addEventListener('change', () => {
    take(picker.files);
    focus();
  });
  named('open').addEventListener('click', () => {
    if (ready()) handlers.open();
    focus();
  });
  named('save').addEventListener('click', () => {
    if (ready()) handlers.save();
    focus();
  });
  // The command's dialog has an input of its own, which takes one file and
  // passes it to the command rather than to the store alone. `cancel` is a
  // dismissed dialog, which abandons the command.
  chooser = document.getElementById('chooser');
  chooser.addEventListener('change', () => {
    const file = chooser.files[0];
    focus();
    if (file === undefined || !ready()) return;
    file
      .arrayBuffer()
      .then((buffer) => handlers.picked(file.name, new Uint8Array(buffer)))
      .catch((error) => {
        said(`${file.name} could not be read: ${error}`);
        handlers.dismissed();
      });
  });
  chooser.addEventListener('cancel', () => {
    focus();
    if (ready()) handlers.dismissed();
  });
  named('link').addEventListener('click', () => {
    if (ready()) handlers.linked();
    focus();
  });
  named('reset').addEventListener('click', () => {
    if (ready()) handlers.reset();
    focus();
  });
  document.addEventListener('dragover', (event) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
  });
  document.addEventListener('drop', (event) => {
    event.preventDefault();
    take(event.dataTransfer.files);
    focus();
  });
}

// Python's side of the controls: what to do with a file that arrived or was
// picked for a command, what to put in the address, and what a reset of the
// settings is. Held rather than called, since none of it happens until the
// user asks.
export function attend(given) {
  handlers = given;
}

// A worksheet on its way out of the tab. The name is the one the user typed at
// the prompt, so the file lands under the name the program thinks it has. A
// printout is bytes, which come in base64 and go into the blob decoded.
export function download(
  name, contents, type = 'text/plain;charset=utf-8', encoded = false,
) {
  const data = encoded
    ? Uint8Array.from(atob(contents), (character) => character.charCodeAt(0))
    : contents;
  const url = URL.createObjectURL(new Blob([data], { type }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_MS);
}

// A printout, a PDF document in base64, for the browser's print dialog, and
// where it went. Chromium prints a PDF from a frame on the page, so there the
// dialog opens over the worksheet. Other browsers show a PDF in a frame
// without printing it, so there it opens in a tab of its own, whose viewer
// prints it. That tab is a pop-up, which a browser allows only soon after a
// key and may refuse, and then the printout is downloaded instead, to print
// from wherever it lands. `userAgentData` tells Chromium from the others: no
// other engine has it.
let printing = null;

export function print(name, contents) {
  const data = Uint8Array.from(atob(contents), (byte) => byte.charCodeAt(0));
  const type = 'application/pdf';
  const url = URL.createObjectURL(new Blob([data], { type }));
  if (!navigator.userAgentData) {
    // The tab reads the document for as long as it is open, so the URL stays.
    if (window.open(url, '_blank')) return 'tab';
    URL.revokeObjectURL(url);
    download(name, contents, type, true);
    return 'downloaded';
  }
  // The last printout's frame stays until the next, since nothing says when
  // its dialog has closed.
  if (printing) {
    URL.revokeObjectURL(printing.src);
    printing.remove();
  }
  // Out of sight, but not `display: none`, which would keep the PDF viewer
  // from loading and leave nothing to print.
  const frame = document.createElement('iframe');
  frame.style.cssText =
    'position: fixed; right: 0; bottom: 0; width: 0; height: 0; border: 0';
  frame.onload = () => frame.contentWindow.print();
  frame.src = url;
  document.body.appendChild(frame);
  printing = frame;
  return 'dialog';
}

// The worksheet, in the one part of a URL that is never sent anywhere.
// `replaceState` rather than assigning to `location.hash`, which would put an
// entry in the history and turn the browser's Back button into something that
// undoes a save.
//
// What was written is kept as well, for the Back that a touch screen turns into
// Esc: that steps down to the entry under this one, which has never heard of
// the worksheet, and `written` is how it is put back there.
let wrote = null;

export function address(fragment) {
  wrote = fragment === '' ? location.pathname : '#' + fragment;
  history.replaceState(null, '', wrote);
}

// The address last written, or null where nothing has been.
export function written() {
  return wrote;
}

// The file dialog for a command that reads a file, accepting what `accept`
// lists, and whether it opened. It does not without the user activation the
// browser requires, which the key that chose the command grants for a few
// seconds, nor in a browser without `showPicker`, where a `click` that the
// browser ignores would leave the program waiting on a dialog nobody sees.
export function choose(accept) {
  if (chooser === null) return false;
  if (typeof chooser.showPicker !== 'function') return false;
  const activation = navigator.userActivation;
  if (activation !== undefined && !activation.isActive) return false;
  // Cleared for the same reason as Add supporting files' picker.
  chooser.value = '';
  chooser.accept = accept;
  try {
    chooser.showPicker();
  } catch {
    return false;
  }
  return true;
}

// What this file has instead of the program's message line, for the things
// that happen beside the program rather than inside it: a file dropped on the
// page, a link made, a store with no room left. A click on it dismisses it.
// A remark fades by itself; an instruction to follow is `kept`, and stays
// until it is dismissed or the next notice takes its place, since how long
// following it takes is not the page's to guess. A kept notice shows a mark
// to click, so that it does not look like something to be waited out.
//
// A notice can carry an `action`, a button with those words on it, which does
// what Python said it would when it offered it and dismisses the notice too.
export function said(text, kept = false, action = null) {
  if (notice === null) return;
  notice.textContent = text;
  if (action !== null && action !== undefined) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'notice-action';
    button.textContent = action;
    button.addEventListener('click', () => {
      if (ready()) handlers.acted();
    });
    notice.append(button);
  }
  notice.classList.toggle('kept', kept);
  notice.hidden = false;
  clearTimeout(timer);
  if (!kept) timer = setTimeout(unsaid, NOTICE_SECONDS * 1000);
}

function unsaid() {
  clearTimeout(timer);
  notice.hidden = true;
}

// Take back a notice that no longer holds, such as a download's once the file
// is in, if it is still the one showing: a later one says something else.
export function withdrawn(text) {
  if (notice !== null && !notice.hidden && notice.textContent === text) unsaid();
}

// -- what the gestures produce ------------------------------------------------

// Every file handed over, read as bytes and passed on together, as pairs of a
// name and its bytes, so that what is said about them is said once. Bytes
// rather than text: a Derive for Windows worksheet is binary, and an old math
// file is in a DOS code page, and which a file is Python decides. A file that
// will not read is passed on as a sentence saying so, and the rest still
// arrive: a drop of six worksheets should not be lost to one of them.
function take(files) {
  if (!ready()) return;
  const reading = Array.from(files, (file) =>
    file.arrayBuffer().then(
      (buffer) => [file.name, new Uint8Array(buffer)],
      (error) => `${file.name} could not be read: ${error}`,
    ),
  );
  if (reading.length === 0) return;
  Promise.all(reading).then((read) => {
    const given = read.filter((each) => typeof each !== 'string');
    const unread = read.filter((each) => typeof each === 'string');
    handlers.arrived(given, unread);
  });
}

function ready() {
  if (handlers !== null) return true;
  said('Rederive is still starting; try again once the screen is up');
  return false;
}

function named(id) {
  return document.getElementById(id);
}

// The keyboard goes back to the terminal after a control is used: a file
// dialog, a drop or Tab can leave the focus elsewhere, and on a touch screen
// whether the keyboard shows follows what the program is waiting for.
function focus() {
  if (terminal !== null) settle(terminal);
}
