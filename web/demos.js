// The original's own demonstrations, fetched from where they survive.
//
// Derive shipped a tour of itself - six scripts of a comment and an expression,
// and three galleries of expressions worth drawing - and those files are still
// what the program is best shown off with. They are not Rederive's to ship, so
// they are downloaded when one is asked for.
//
// The list, the titles and every address come from `rederive.model.demos` and
// arrive with `attend`, because a desktop wanting the same menu wants the same
// nine files. What is *here* is the browser's half and only that: a menu, a
// download, and one thing a page needs that nothing else does - a relay, for
// the road that is closed to pages. Until Python has attended there is no menu,
// which is why the button says so rather than opening an empty one.
//
// The download has two callers, since the same nine are offered twice: the menu
// under the button, and the program's own Transfer Demo command, which comes
// back over the seam for it. A tab has one road out and it is the browser's,
// whichever side of the seam the choice was made on.
//
// **Two roads, and the second one exists for a reason that has been seen to
// happen.** Ordinarily a demonstration is one file of a few kilobytes, which
// the archive's extractor takes out of one of two archived copies. Both are
// asked at once, but Derive 4's answer is the one used and 3.14's only stands
// in when it fails, since the two versions' scripts differ and a page should
// show the same one every time. Both depend on that extractor, which
// has been seen to fail (another item's answered only 503), so when both
// refuse, the whole diskette is fetched instead and opened here. That download
// is three hundred kilobytes against one, which is why it is the second road
// and not the first, and it brings back all nine demonstrations, which is why
// none of them is ever downloaded twice.
//
// The whole diskette is the one address a page may not read directly - the
// archive sends no CORS headers with it - so that road, and only that road,
// goes through a relay.
//
// What a file *is* stays Python's, as everything else across this seam does.
// The page knows a title and a URL, and hands over bytes.

import { said } from './files.js';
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

// What a demonstration file may be before it is taken for one, and what the
// whole diskette may be. A relay that answers with its own error page answers
// it with a 200, so a page that only looked at the status would put an HTML
// apology on the worksheet.
const LARGEST_FILE = 65536;
const LARGEST_IMAGE = 4 * 1024 * 1024;

let terminal = null;
let handlers = null;
let menu = null;
let dropped = null;
let warmed = false;

// Called as the page builds itself, before Python knows any of this exists.
// What the button opens does not exist yet either: the menu is built when the
// list for it arrives, and until then the button says so rather than opening
// an empty one.
export function wire(term) {
  terminal = term;
  menu = document.getElementById('gallery');
  dropped = dropdown(term, document.getElementById('demo'), menu, () => {
    if (handlers === null) {
      said('Rederive is still starting; the demonstrations arrive with it');
      return false;
    }
    warm();
    return true;
  });
}

// Python's side: the demonstrations on offer, where the whole diskette is,
// whether one is here already, and what to do with what comes back. The menu
// is built here because this is when there is anything to build it out of.
export function attend(given) {
  handlers = given;
  fill(menu, given.demos);
}

function fill(where, demos) {
  let group = '';
  for (const demo of demos) {
    if (demo.group !== group) {
      group = demo.group;
      const heading = document.createElement('div');
      heading.className = 'gallery-heading';
      heading.textContent = group;
      where.appendChild(heading);
    }
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'menu-item';
    item.textContent = demo.title;
    item.title = `${demo.file}, from the original Derive`;
    item.addEventListener('click', () => {
      dropped.show(false);
      chose(demo);
    });
    where.appendChild(item);
  }
}

// The menu is open, so a download is likely: open the connection it would need
// now, while the list is being read. Once per page - a preconnect that is
// already made is not made again, and the browser drops an unused one itself.
function warm() {
  if (warmed) return;
  warmed = true;
  const origins = new Set(
    handlers.demos.flatMap((demo) => demo.urls).map((url) => new URL(url).origin),
  );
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
    said(`Fetching ${demo.file} from the Internet Archive...`);
    try {
      bytes = await fetched(demo);
    } catch (error) {
      said(`${demo.file} could not be downloaded: ${error}`);
      return;
    }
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
// a Transfer Demo command that offers the same nine, and a command running in a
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

// The file: out of the first image on the list that gives it, or out of the
// whole diskette when neither will. Both images are asked at once rather than
// in turn, since the slow case is a server thinking and asking one after the
// other would add the waits together.
async function fetched(demo) {
  const asked = demo.urls.map((url) => got(url, LARGEST_FILE, PATIENCE));
  try {
    return await preferred(asked);
  } catch (refused) {
    said(`The archive will not open ${demo.file}; fetching the whole diskette...`);
    try {
      return await unpacked(demo.file);
    } catch {
      // The archive's own refusal rather than the diskette's: the first road
      // is the one that was meant to work, and its failure is the one worth
      // reading.
      throw refused;
    }
  }
}

// The whole diskette, opened here. Every demonstration in it is kept, since
// they have all been paid for; the one that was asked for is handed back.
async function unpacked(file) {
  const relayed = RELAYS.map((relay) =>
    got(relay.replace('{url}', encodeURIComponent(handlers.image)), LARGEST_IMAGE),
  );
  const found = await entries(await Promise.any(relayed));
  for (const demo of handlers.demos) {
    const bytes = found.get(demo.file);
    if (bytes !== undefined && demo.file !== file) handlers.keep(demo.file, bytes);
  }
  const wanted = found.get(file);
  if (wanted === undefined) throw new Error(`the diskette has no ${file}`);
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
