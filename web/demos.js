// The original's own demonstrations, fetched from where they survive.
//
// Derive shipped a tour of itself - six scripts of a comment and an expression,
// in its DOS versions three galleries of expressions worth drawing, and in
// Derive 6 scripts and worksheets its users wrote - and those files are still
// what the program is best shown off with. They are not Rederive's to ship, so
// they are downloaded when one is asked for.
//
// The list, the titles and every address come from `rederive.model.demos` and
// arrive with `attend`, because a desktop wanting the same menu wants the same
// files. What is *here* is the browser's half and only that: two menus, a
// download, and one thing a page needs that nothing else does - a relay, for
// the road that is closed to pages. Until Python has attended there is nothing
// on the menus, which is why a button says so rather than opening an empty one.
//
// The demonstrations that compute are on one menu and those that draw on the
// other, so that the plots can be found without reading past the algebra.
//
// The download has two callers, since the same files are offered twice: the
// menus under the buttons, and the program's own Transfer Demo command, which
// comes back over the seam for it. A tab has one road out and it is the
// browser's, whichever side of the seam the choice was made on.
//
// **The scripts and worksheets are Derive 6's.** They are in its installer, a
// Wise package the archive cannot open, but each is a deflate stream at a known
// place in it, followed by its CRC. A page cannot ask for just those bytes: the
// address that serves a range sends no CORS headers, and the one that does
// sends the whole 7.5 MB whatever is asked. So the whole installer is fetched,
// which takes a few seconds, and every file the menu needs from it is taken out
// of it, which is why none of them is downloaded twice. A file a script loads
// is stored beside it, where the script's LOAD finds it.
//
// **Derive's own galleries are only on the DOS diskettes, which also stand in
// for the installer when it cannot be had, for Derive's own six scripts.** What
// its users contributed, a gallery picked from a worksheet among it, has no
// other road.
// Ordinarily a DOS file is one of a few kilobytes, which the archive's
// extractor takes out of one of two archived copies. Both are asked at once,
// but Derive 4's answer is the one used and 3.14's only stands in when it
// fails, Derive 4's scripts being nearly Derive 6's and a page having to show
// the same one every time. Both depend on that extractor, which has been seen
// to fail (another item's answered only 503), so when both refuse, the whole
// diskette is fetched instead and opened here. That download is three hundred
// kilobytes against one, which is why it is the last road and not the first,
// and it brings back all three galleries, which is why none of them is ever
// downloaded twice.
//
// The whole diskette is the one address a page may not read directly - the
// archive sends no CORS headers with it - so that road, and only that road,
// goes through a relay.
//
// What a file *is* stays Python's, as everything else across this seam does.
// The page knows a title and a URL, and hands over bytes.

import { said, withdrawn } from './files.js';
import { settle } from './keys.js';
import { dropdown } from './menu.js';

// Python says things about a demonstration too - which command runs it again,
// why one was refused - and it says them through this module, that being the
// object it was handed. One notice box, one way of writing in it, whichever
// side has something to say.
export { said };

// Public relays: they fetch a URL, follow the redirect the archive answers
// with, and hand back the body with the header that lets a page read it. Free
// servers promised to nobody, so they are asked all at once and the first to
// answer is the one used - on any given day some of them are rate-limited or
// down, and that is expected rather than a problem to be solved.
const RELAYS = [
  'https://api.cors.lol/?url={url}',
  'https://api.codetabs.com/v1/proxy?quest={url}',
  'https://corsproxy-8uo5.onrender.com/?url={url}',
];

// How long the archive may take with one file before the next copy is used
// instead. Without it a copy that never answers would hold the other one back
// for good, since only its failure lets the next answer through. The relays
// get no such limit: they are the last road, and a slow one only means a wait.
const PATIENCE = 10000;

// What a DOS file may be before it is taken for one, what a file of the
// installer may be, which is checked against its CRC as well, and what the
// whole diskette and the installer may be. A relay that answers with its own
// error page answers it with a 200, so a page that only looked at the status
// would put an HTML apology on the worksheet.
const LARGEST_FILE = 65536;
const LARGEST_PIECE = 1024 * 1024;
const LARGEST_IMAGE = 4 * 1024 * 1024;
const LARGEST_INSTALLER = 8 * 1024 * 1024;

let terminal = null;
let handlers = null;
let warmed = false;

// The two menus: the panel of each, its `show`, and whether it is the one of
// the demonstrations that draw.
const menus = [];

// Called as the page builds itself, before Python knows any of this exists.
// What a button opens does not exist yet either: the menus are filled when the
// list for them arrives, and until then a button says so rather than opening
// an empty one.
export function wire(term) {
  terminal = term;
  for (const control of document.querySelectorAll('[data-demos]')) {
    const panel = control.querySelector('.menu');
    const dropped = dropdown(term, control.querySelector('button'), panel, () => {
      if (handlers === null) {
        said('Rederive is still starting; the demonstrations arrive with it');
        return false;
      }
      warm();
      return true;
    });
    menus.push({ panel, dropped, plotting: control.dataset.demos === 'plots' });
  }
}

// Python's side: the demonstrations on offer, where the installer and the
// whole diskette are, whether one is here already, and what to do with what
// comes back. The menus are filled here because this is when there is anything
// to fill them with.
export function attend(given) {
  handlers = given;
  for (const menu of menus) {
    fill(menu, given.demos.filter((demo) => demo.plotting === menu.plotting));
  }
}

// One column: each group under its heading, in the order Python lists them. A
// menu of one group has no heading, since its button already names the group.
// The stylesheet lets the menu scroll where the page is too short for it.
function fill(menu, demos) {
  const headed = new Set(demos.map((demo) => demo.group)).size > 1;
  let group = '';
  for (const demo of demos) {
    if (headed && demo.group !== group) {
      group = demo.group;
      const heading = document.createElement('div');
      heading.className = 'gallery-heading';
      heading.textContent = group;
      menu.panel.appendChild(heading);
    }
    menu.panel.appendChild(entry(menu, demo));
  }
}

function entry(menu, demo) {
  const item = document.createElement('button');
  item.type = 'button';
  item.className = 'menu-item';
  item.textContent = demo.title;
  item.title = demo.note;
  item.addEventListener('click', () => {
    menu.dropped.show(false);
    chose(demo);
  });
  return item;
}

// The menu is open, so a download is likely: open the connection it would need
// now, while the list is being read. Once per page - a preconnect that is
// already made is not made again, and the browser drops an unused one itself.
function warm() {
  if (warmed) return;
  warmed = true;
  const urls = [handlers.installer, ...handlers.demos.flatMap((demo) => demo.urls)];
  const origins = new Set(urls.map((url) => new URL(url).origin));
  for (const origin of origins) {
    const link = document.createElement('link');
    link.rel = 'preconnect';
    link.href = origin;
    document.head.appendChild(link);
  }
}

// A demonstration was asked for: fetch it if it is not here already, and hand
// it over. The download is said out loud, because it is the one thing this page
// does that can take a visible while or fail outright - and it is not said at
// all when there is nothing to wait for.
async function chose(demo) {
  let bytes = null;
  if (!handlers.kept(demo.file)) {
    const fetching = `Fetching ${demo.file} from the Internet Archive...`;
    said(fetching);
    try {
      bytes = await fetched(demo);
    } catch (error) {
      said(`${demo.file} could not be downloaded: ${error}`);
      return;
    }
    // Left up, it would name this file over whatever is shown next.
    withdrawn(fetching);
  }
  // Said as well as rethrown: the throw from Python inside this async function
  // ends up as an unhandled rejection in the console, which nobody sees, so the
  // notice is what tells the user.
  try {
    handlers.chose(demo.file, bytes);
  } catch (error) {
    said(`${demo.file} could not be started: ${error}`);
    throw error;
  }
  if (terminal !== null) settle(terminal);
}

// The same download, asked for from Python's side of the menu. The program has
// a Transfer Demo command that offers the same files, and a command running in a
// tab cannot reach the archive itself: fetching is the browser's wherever the
// choice was made, and only the fetching comes here. What goes back is bytes -
// which file this is, where it is kept and what a step of it does stay Python's,
// exactly as they are for a choice made on the menu above.
export async function brought(file) {
  const demo =
    handlers === null
      ? undefined
      : handlers.demos.find((entry) => entry.file === file);
  if (demo === undefined) throw new Error(`${file} is not on the menu here`);
  return await fetched(demo);
}

// The file: a script out of the installer, and otherwise, or failing that,
// the DOS file out of the first image on the list that gives it, or out of the
// whole diskette when neither will. A file that is on no diskette has only the
// first road. Both images are asked at once rather than in turn, since the
// slow case is a server thinking and asking one after the other would add the
// waits together. The error reported is the first road's, the one that was
// meant to work.
async function fetched(demo) {
  let refused = null;
  if (demo.piece) {
    try {
      return await installed(demo);
    } catch (error) {
      if (!demo.urls.length) throw error;
      refused = error;
    }
  }
  const asked = demo.urls.map((url) => got(url, LARGEST_FILE, PATIENCE));
  try {
    return await preferred(asked);
  } catch (error) {
    refused ??= error;
    said(`The archive will not open ${demo.dos}; fetching the whole diskette...`);
  }
  try {
    return await unpacked(demo);
  } catch {
    throw refused;
  }
}

// The whole installer, with every file the menu needs taken out of it. All are
// kept, since they have all been paid for, the files the asked-for script loads
// among them; the script itself is handed back. If it or a file it loads is not
// what the installer should hold, nothing is handed back.
async function installed(demo) {
  const installer = await got(handlers.installer, LARGEST_INSTALLER);
  const needed = new Set([demo.file, ...demo.companions.map((part) => part.file)]);
  const parts = new Map();
  for (const other of handlers.demos) {
    if (other.piece) parts.set(other.file, other.piece);
    for (const part of other.companions) parts.set(part.file, part.piece);
  }
  const found = new Map();
  for (const [file, { start, length, crc }] of parts) {
    let bytes;
    try {
      bytes = await inflated(installer.subarray(start, start + length));
    } catch {
      bytes = null;
    }
    if (bytes !== null && bytes.length <= LARGEST_PIECE && crc32(bytes) === crc) {
      found.set(file, bytes);
    } else if (needed.has(file)) {
      throw new Error('what came back was not a file of the original');
    }
  }
  for (const [file, bytes] of found) {
    if (file !== demo.file) handlers.keep(file, bytes);
  }
  return found.get(demo.file);
}

// The whole diskette, opened here. The galleries in it are kept, since they
// have all been paid for, but not the scripts, whose own road is the installer
// and may well be open next time; the one that was asked for is handed back.
async function unpacked(demo) {
  const relayed = RELAYS.map((relay) =>
    got(relay.replace('{url}', encodeURIComponent(handlers.image)), LARGEST_IMAGE),
  );
  const found = await entries(await Promise.any(relayed));
  for (const other of handlers.demos) {
    const bytes = other.dos === null ? undefined : found.get(other.dos);
    if (bytes !== undefined && !other.piece && other.file !== demo.file) {
      handlers.keep(other.file, bytes);
    }
  }
  const wanted = found.get(demo.dos);
  if (wanted === undefined) throw new Error(`the diskette has no ${demo.dos}`);
  return wanted;
}

// The first of `asked` to succeed, in the order given rather than the order
// they settle in; the first failure if none does.
async function preferred(asked) {
  // An answer that is not waited for may still fail, and a failure with no one
  // listening is reported to the console as an error.
  for (const answer of asked) answer.catch(() => {});
  let refused = null;
  for (const answer of asked) {
    try {
      return await answer;
    } catch (error) {
      refused ??= error;
    }
  }
  throw refused;
}

async function got(url, largest, patience) {
  const signal =
    patience === undefined ? undefined : AbortSignal.timeout(patience);
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`the server said ${response.status}`);
  // Bytes rather than text: these are DOS files, and which of the two
  // encodings one is written in is a question Python already answers.
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (!bytes.length || bytes.length > largest || bytes[0] === 0x3c) {
    throw new Error('what came back was not a file of the original');
  }
  return bytes;
}

// -- the diskette --------------------------------------------------------------
//
// Enough of a zip reader for one written in 1996: the central directory, and
// deflate. No library, because a browser already has deflate
// (`DecompressionStream`) and every file in this one is stored or deflated.

const SIGNATURE_END = 0x06054b50;
const SIGNATURE_ENTRY = 0x02014b50;
const STORED = 0;
const DEFLATED = 8;

// The end record is last in the file but may be followed by a comment of any
// length, so it is found by scanning back from the end; `LOOKBACK` bounds the
// comment this tolerates.
const LOOKBACK = 1024;

async function entries(zip) {
  const view = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  let at = -1;
  for (let back = 22; back <= Math.min(LOOKBACK, zip.length); back++) {
    if (view.getUint32(zip.length - back, true) === SIGNATURE_END) {
      at = zip.length - back;
      break;
    }
  }
  if (at < 0) throw new Error('the diskette is not a zip file');
  let entry = view.getUint32(at + 16, true);
  const count = view.getUint16(at + 10, true);
  const found = new Map();
  for (let index = 0; index < count; index++) {
    if (view.getUint32(entry, true) !== SIGNATURE_ENTRY) break;
    const method = view.getUint16(entry + 10, true);
    const compressed = view.getUint32(entry + 20, true);
    const nameLength = view.getUint16(entry + 28, true);
    const extraLength = view.getUint16(entry + 30, true);
    const commentLength = view.getUint16(entry + 32, true);
    const start = view.getUint32(entry + 42, true);
    const name = new TextDecoder().decode(
      zip.subarray(entry + 46, entry + 46 + nameLength),
    );
    // The local header repeats the name and carries its own extra field, whose
    // length is its own: where the bytes start is only knowable from here.
    const local =
      30 + view.getUint16(start + 26, true) + view.getUint16(start + 28, true);
    const body = zip.subarray(start + local, start + local + compressed);
    if (method === STORED) found.set(name, body);
    else if (method === DEFLATED) found.set(name, await inflated(body));
    entry += 46 + nameLength + extraLength + commentLength;
  }
  return found;
}

async function inflated(body) {
  const stream = new Blob([body])
    .stream()
    .pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// -- the installer's check ----------------------------------------------------
//
// The CRC-32 that zip, gzip and the installer use, so a piece of the installer
// that is not the file it should be is never taken for one.

const CRC_TABLE = Array.from({ length: 256 }, (_, byte) => {
  let crc = byte;
  for (let bit = 0; bit < 8; bit++) {
    crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
  }
  return crc >>> 0;
});

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}
