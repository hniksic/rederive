// Where a floating pane opens, and how big.
//
// A pane is what a page has instead of a window, and what is underneath one is
// the program: the worksheet's lines and the expression list are written down
// the left of the terminal, so a pane opening at the left corner covers the very
// expression it was asked to draw. It opens against the right edge instead, a
// little in from it and near the top, leaving the algebra showing beside the
// picture of it; each pane after it steps in and down, so that two panes are two
// panes and not one on top of another.
//
// A pane opens at the size its module asks for where the page has room for it,
// and as much of that as there is room for where it has not. A phone is narrower
// than a pane, and a pane wider than the page is a picture whose middle is off
// the screen, with the corner that resizes it off there too. The page's room
// changes under a pane that is already open - a phone turned on its side, a
// keyboard coming up over the bottom half - so a pane is fitted again each time
// it does, back up to the size it was given as the room comes back.
//
// The whole of this is arithmetic on a DOM element and there is no desktop
// spelling to share: a window manager puts the desktop's windows where it likes
// and nothing under `plot/` has an opinion about it. What the two pane modules
// share is this file, so a flat pane and a solid one open the same way and step
// off each other rather than each cascading on its own.

//: How far in from the right edge and down from the top the first pane opens,
//: how far each one after it steps, and how many step before the cascade starts
//: over at the corner again.
const MARGIN_PX = 40;
const STEP_PX = 28;
const CASCADE = 6;

//: How far a pane cut down to the page's width stays in from either side, so
//: that it reads as a pane over the page rather than as the page.
const EDGE_PX = 8;

//: How much of a pane must stay on the page. A title bar off the top or off the
//: side is one nothing can take hold of, and a pane cannot be dragged back from
//: where it cannot be picked up - so a page too narrow or too short for the
//: cascade gets a pane at the corner rather than a pane it has lost.
const HELD_PX = 120;

//: What is left clear at the foot of the page. The program's menu and its
//: message line are the bottom rows of the terminal and are what a person reads
//: while a plot is up, so a pane with no room to stand clear of them rises off
//: them rather than sitting on them.
const FOOT_PX = 72;

//: How many panes have opened, over both kinds.
let opened = 0;

//: Each pane's size as it was asked for - by its module when it opened, or by
//: the person dragging its corner since - and the size it was last fitted to.
//: A pane still at the size it was fitted to has not been resized by hand, so
//: it is the asked-for size that the next fitting works from.
const sizes = new WeakMap();

// Put one pane where the next one goes, at the size it opens at.
export function pane(element, width, height) {
  const step = (opened++ % CASCADE) * STEP_PX;
  const { wide, tall } = page();
  const size = fitted({ width, height });
  sizes.set(element, { asked: { width, height }, set: size });
  sized(element, size);
  const left = across(wide - MARGIN_PX - size.width - step, size, wide);
  element.style.left = `${Math.round(left)}px`;
  element.style.top = `${Math.round(down(MARGIN_PX + step, size, tall))}px`;
}

// Make a pane this much taller, or shorter, for what it now shows beside its picture.
// Where the page has no room for that, the picture gives way instead.
export function grow(element, by) {
  const known = sizes.get(element);
  if (known === undefined) return;
  known.asked = {
    width: pixels(element.style.width),
    height: pixels(element.style.height) + by,
  };
  known.set = fitted(known.asked);
  sized(element, known.set);
  const top = down(element.offsetTop, known.set, page().tall);
  element.style.top = `${Math.round(top)}px`;
}

// Fit every open pane to the page as it now is. A pane that the page has no
// longer room for is cut down to what there is, a pane cut down earlier grows
// back towards what it was given, and one that changed size is moved to where
// all of it shows. One that kept its size only has its title bar kept in reach.
function refit() {
  const { wide, tall } = page();
  for (const element of document.querySelectorAll('.plot-pane')) {
    const known = sizes.get(element);
    if (known === undefined) continue;
    const now = {
      width: pixels(element.style.width),
      height: pixels(element.style.height),
    };
    if (now.width !== known.set.width || now.height !== known.set.height) {
      known.asked = now;
    }
    const size = fitted(known.asked);
    known.set = size;
    let left = element.offsetLeft;
    let top = element.offsetTop;
    if (size.width !== now.width || size.height !== now.height) {
      sized(element, size);
      left = across(left, size, wide);
      top = down(top, size, tall);
    } else {
      left = held(left, wide);
      top = held(top, tall);
    }
    element.style.left = `${Math.round(left)}px`;
    element.style.top = `${Math.round(top)}px`;
  }
}

window.addEventListener('resize', refit);

// The page's own size, which is what is left of the window once the browser has
// taken its bars and a phone its keyboard.
function page() {
  return {
    wide: document.documentElement.clientWidth,
    tall: document.documentElement.clientHeight,
  };
}

// A size cut down to the room the page has for a pane: its width less a little
// at either side, and its height less the margin over a pane and the foot under
// it. Where that is less than a pane can be drawn in at all, the stylesheet's
// least size for a pane stands instead.
function fitted({ width, height }) {
  const { wide, tall } = page();
  return {
    width: Math.round(Math.min(width, wide - 2 * EDGE_PX)),
    height: Math.round(Math.min(height, tall - MARGIN_PX - FOOT_PX)),
  };
}

function sized(element, size) {
  element.style.width = `${size.width}px`;
  element.style.height = `${size.height}px`;
}

// Where a pane of this size stands across the page and down it, starting from
// where it would like to: no nearer the right edge than all of it showing allows
// and no lower than standing clear of the foot allows, and always with its
// title bar in reach.
function across(where, size, wide) {
  return held(Math.max(Math.min(where, wide - EDGE_PX - size.width), EDGE_PX), wide);
}

function down(where, size, tall) {
  return held(Math.min(where, tall - FOOT_PX - size.height), tall);
}

// One coordinate, kept where the bar can still be reached: never off the near
// edge, and never so far along that there is nothing of the pane left to grab.
function held(where, room) {
  return Math.max(0, Math.min(where, Math.max(room - HELD_PX, 0)));
}

function pixels(length) {
  return Math.round(parseFloat(length)) || 0;
}
