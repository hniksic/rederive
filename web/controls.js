// The controls of a plot pane, drawn from what Python describes them as.
//
// Nothing here knows what any command is called, what key presses it, or in
// what order a menu offers them. `plot/controls.py` is where that is written
// down, once, for the desktop windows and the panes alike; a pane is handed the
// controls it may offer when it is made and the menu as it should currently
// read when a right click asks for one, and this file turns either into DOM.
//
// So the whole of what is here is rendering: a row of buttons, a popup of
// lines, and the rule for deciding whether a key event is one of the keys a
// control answers to. A word in this file that a user can read would be a word
// the two backends could disagree about, and there is none.
//
// The gestures are not controls and are not here. A drag, a wheel, a pinch and
// the arrow keys mean one thing while a marker is up and another while it is
// not, no menu entry names them, and they belong to the pane that hears them.

// What a key of the table is spelled with when something has to be held down
// with it. The page's own alphabet, as `plot/controls.py` writes it: the keys
// a browser keeps for itself are simply absent from the description, so nothing
// here has to know which those are.
const HELD = { Ctrl: 'ctrlKey', Shift: 'shiftKey', Alt: 'altKey' };

// What a submenu is marked with where a key would otherwise be written, and
// what a ticked entry carries.
const DEEPER = '▸';
const TICK = '✓';

// Whether one key of the description is the key this event is.
//
// A single character matches whichever case it arrives in, because the page
// reports a letter as the letter that was typed and a control answers to its
// letter either way. Anything longer is a name - `Home`, `F3`, `Delete` - and
// is matched exactly. A modifier the key does not name must not be down, save
// for Shift, which is how `+` reaches a keyboard that spells it as a shifted
// `=`. The `+` between a modifier and its key is found before the key's last
// character, since the key may be `+` itself, as in `+` and `Ctrl++`.
function matches(key, event, relaxed) {
  const at = key.length > 1 ? key.lastIndexOf('+', key.length - 2) : -1;
  const wanted = key.slice(at + 1);
  const parts = at < 0 ? [] : key.slice(0, at).split('+');
  for (const [name, held] of Object.entries(HELD)) {
    const asked = parts.includes(name);
    if (asked !== Boolean(event[held]) && (asked || name !== 'Shift' || !relaxed || wanted.length !== 1)) return false;
  }
  return wanted.length === 1
    ? wanted.toLowerCase() === event.key.toLowerCase()
    : wanted === event.key;
}

// Which control a key press is, or null where it is none of them. The order is
// the description's, so a key claimed by two controls goes to the one the table
// names first - and the table is the only place that can be argued with.
//
// A control the description says arrives as an event is passed over here, keys
// and all. Cancelling the keydown of such a stroke is exactly what must not
// happen - it cancels the thing the browser was about to offer - so the ladder
// does not claim it and `evented` below is how the pane hears it instead.
export function pressed(commands, event) {
  // Shift-Backspace must win over Backspace, but a layout may need
  // Shift to produce a character such as +.
  for (const relaxed of [false, true]) {
    for (const one of commands) {
      if (one.event) continue;
      for (const key of one.keys) {
        if (matches(key, event, relaxed)) return one.name;
      }
    }
  }
  return null;
}

// A drag leaves the pane holding the keyboard. An unused key there steps a
// demonstration, but buttons keep their activation keys and the browser keeps
// Tab and shortcuts such as Ctrl+C, which must still raise a copy event.
const NON_STEPS = new Set([
  'Tab', 'Shift', 'Control', 'Alt', 'AltGraph', 'Meta', 'CapsLock', 'NumLock',
  'ScrollLock', 'Dead', 'Unidentified',
]);

export function stepKey(event) {
  return event.target === event.currentTarget && !event.isComposing &&
    !event.ctrlKey && !event.altKey && !event.metaKey && !NON_STEPS.has(event.key);
}

// Which control a page event of this name is, or null where none of them is
// heard that way. Copy image is the whole of the list, and which event carries
// it is the description's to say rather than this file's to know.
export function evented(commands, name) {
  for (const one of commands) {
    if (one.event === name) return one.name;
  }
  return null;
}

// The tool row: one button for every control the description gives a button's
// worth of words to. A toggle standing here shows its own state where it
// stands, which is worth more than an entry that has to be opened to be read,
// and `lit` below is how the state gets onto it.
//
// A button the description says opens something is the pane's menu, and runs
// no command: `open` is handed the button, to drop the menu under it.
//
// A button with an icon shows that drawing rather than words, and is named by
// its label for a screen reader. A button with no hint has no tooltip.
//
// What comes back is the buttons by the name of the control each is, since the
// pane is the side that hears a toggle change and has to light it.
export function bar(where, commands, run, open = null) {
  const buttons = new Map();
  for (const one of [...commands].sort((a, b) => a.order - b.order)) {
    if (!one.bar && !one.icon) continue;
    const button = document.createElement('button');
    button.className = 'plot-toggle';
    if (one.danger) button.classList.add('danger');
    if (one.icon) {
      button.classList.add('plot-icon');
      button.innerHTML = DRAWINGS[one.icon];
      button.setAttribute('aria-label', one.label);
    } else {
      button.textContent = one.bar;
    }
    if (one.hint) button.title = one.hint;
    button.addEventListener('click', () => {
      if (one.opens) open(button);
      else run(one.name);
    });
    where.appendChild(button);
    buttons.set(one.name, button);
  }
  return buttons;
}

// The drawings a button can show, by the name `plot/controls.py` gives them, in
// the color of the button's words. `lines` is three horizontal lines, the usual
// sign of a menu, as tall as a capital of the pane's 12px font and a little
// wider, and as heavy as its strokes, as the desktop draws it. The lines are a
// whole pixel thick and a whole number of pixels apart, so all three land on the
// pixel grid alike and come out equally sharp and heavy at any whole scale.
const DRAWINGS = {
  lines:
    '<svg viewBox="0 0 12 9" width="12" height="9" aria-hidden="true"' +
    ' shape-rendering="crispEdges" fill="currentColor">' +
    '<rect y="0" width="12" height="1"/><rect y="4" width="12" height="1"/>' +
    '<rect y="8" width="12" height="1"/></svg>',
};

// One button of the tool row, on or off, by the name of the control it draws.
export function lit(buttons, name, on) {
  const button = buttons.get(name);
  if (button !== undefined) button.classList.toggle('on', Boolean(on));
}

// One button of the tool row, there to be pressed or grayed out, by the name of
// the control it draws.
export function enable(buttons, name, on) {
  const button = buttons.get(name);
  if (button !== undefined) button.disabled = !on;
}

// The names of an axis or a parameter, which drop the menu of the names that can take
// their place. What they read, sign of a menu and all, and whether they have one is
// Python's to say, with `show`; without a menu they are mere words. The menu stands
// inside `where`, what it offers is asked for as it is raised, and `picked` is told
// the name chosen.
export function naming(where, offered, picked, axis = false) {
  const element = document.createElement('button');
  element.className = 'plot-naming';
  if (axis) element.classList.add('plot-axis-control');
  element.tabIndex = -1;
  element.addEventListener('click', () => {
    unfold(where, element, offered, (name) => picked(name));
  });
  return {
    element,
    show(tag) {
      const { text, opens } = tag || { text: '', opens: false };
      element.textContent = text;
      if (axis && opens) {
        const arrow = document.createElement('span');
        arrow.className = 'plot-axis-arrow';
        arrow.textContent = text.slice(-1);
        arrow.setAttribute('aria-hidden', 'true');
        element.replaceChildren(text.slice(0, -1), arrow);
        element.setAttribute('aria-haspopup', 'menu');
      } else {
        element.removeAttribute('aria-haspopup');
      }
      element.tabIndex = axis && opens ? 0 : -1;
      element.disabled = !opens;
      element.style.display = text ? '' : 'none';
    },
  };
}

// A menu beside the range fields, also available for a point with no range yet.
export function parameterAdder(tools, where, say) {
  const button = naming(where, () => say.addParameterChoices(), (name) => say.addParameter(name));
  tools.appendChild(button.element);
  button.show(null);
  return button;
}

// The menu a right click raises, where the click was and inside the element it
// is put in.
//
// Every entry is drawn as the description has it - the words, the key that does
// the same thing with no menu open, the tick, the greying and the rules between
// the groups - and a click hands the name of the control back. The pane never
// sees the words again.
export function menu(where, event, entries, run) {
  return raised(where, entries, run, null, () => ({
    left: event.clientX,
    top: event.clientY,
  }));
}

// A key can ask for a menu beside a field. The anchor isn't a toggle, so a
// press anywhere outside the menu, even on the field itself, dismisses it.
export function below(where, anchor, entries, run) {
  const { left, bottom } = anchor.getBoundingClientRect();
  return raised(where, entries, run, null, () => ({ left, top: bottom }));
}

// Every menu a tool row button has dropped and that is still up, by button, as
// the way to take it away again.
const dropped = new WeakMap();

// The same menu, dropped by a button of the tool row rather than raised by a
// right click: under the button, with its right edge at the button's, since the
// button stands at the end of the row. A second press on the button takes it
// away rather than raising it anew, as a menu under a button does anywhere, so
// the press on it is not one that takes the menu away by itself. `entries` is
// asked for only when the menu is raised.
export function unfold(where, button, entries, run) {
  const up = dropped.get(button);
  if (up !== undefined) {
    up();
    return null;
  }
  const at = button.getBoundingClientRect();
  return raised(
    where,
    entries(),
    run,
    button,
    (wide) => ({ left: at.right - wide, top: at.bottom }),
  );
}

export function editable(target) {
  return target && (target.isContentEditable || target.matches('input,textarea,select'));
}

// Keep each level inside the canvas, with its own scrolling and keyboard focus.
// Siblings of the parent menu escape its scroll clip.
let current = null;

export function dismiss(pane) {
  if (current && current.pane === pane) current.close();
}

function raised(where, entries, run, button, at) {
  if (current) current.close();
  const pane = where.closest('.plot-pane');
  const box = where.getBoundingClientRect();
  const levels = [];
  const trim = (count) => {
    while (levels.length > count) levels.pop().remove();
  };
  const outside = (event) => {
    if (button?.contains(event.target)) return;
    if (!levels.some((level) => level.contains(event.target))) close(false);
  };
  const close = (focus = true) => {
    trim(0);
    window.removeEventListener('pointerdown', outside, true);
    if (button) dropped.delete(button);
    current = null;
    if (focus) pane.focus();
  };
  const open = (items, parent = null) => {
    const depth = levels.length;
    const list = document.createElement('div');
    levels.push(list);
    list.className = 'plot-menu';
    list.role = 'menu';
    list.tabIndex = -1;
    list.addEventListener('pointerdown', (event) => event.preventDefault());
    for (const entry of items) {
      const row = line(entry);
      list.appendChild(row);
      if (!entry.enabled) continue;
      row.tabIndex = -1;
      const choose = () => {
        trim(depth + 1);
        if (entry.items.length) open(entry.items, row);
        else {
          close();
          run(entry.name, entry.value === undefined ? null : entry.value);
        }
      };
      row.addEventListener('pointerenter', () => {
        trim(depth + 1);
        row.focus({ preventScroll: true });
        if (entry.items.length) choose();
      });
      row.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        event.stopPropagation();
        choose();
      });
      row.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || (entry.items.length && event.key === 'ArrowRight')) {
          choose();
        }
      });
    }
    const rows = [...list.querySelectorAll('.plot-item:not(.off)')];
    list.addEventListener('keydown', (event) => {
      event.stopPropagation();
      event.preventDefault();
      const key = event.key;
      if (key === 'Escape' || key === 'Tab') close();
      if (parent && key === 'ArrowLeft') {
        trim(depth);
        parent.focus();
      }
      if (rows.length && (key === 'ArrowUp' || key === 'ArrowDown')) {
        trim(depth + 1);
        const delta = key === 'ArrowUp' ? -1 : 1;
        const index = rows.indexOf(document.activeElement);
        rows[(index + delta + rows.length) % rows.length].focus();
      }
    });
    if (items.some((entry) => entry.detail)) list.classList.add('with-details');
    where.appendChild(list);
    // Keep fractional pixels when clamping a menu to the right edge. Losing a
    // fraction of the widest line can push its last word to a second line.
    const wide = list.getBoundingClientRect().width;
    const anchor = parent?.getBoundingClientRect();
    const point = anchor ? {
      left: anchor.right + wide <= box.right ? anchor.right : anchor.left - wide,
      top: anchor.top - 4,
    } : at(wide);
    list.style.left = Math.max(0, Math.min(point.left - box.left, box.width - wide)) + 'px';
    list.style.top = Math.max(0, Math.min(point.top - box.top, box.height - list.offsetHeight)) + 'px';
    (rows[0] || list).focus({ preventScroll: true });
    return list;
  };
  window.addEventListener('pointerdown', outside, true);
  if (button) dropped.set(button, close);
  current = { pane, close };
  return open(entries);
}

// One line of a menu, and the submenu under it where it has one.
function line(entry) {
  const item = document.createElement('div');
  item.className = 'plot-item';
  if (entry.separated) item.classList.add('ruled');
  if (!entry.enabled) item.classList.add('off');
  if (!entry.enabled && !entry.name) item.classList.add('heading');
  const tick = document.createElement('span');
  tick.className = 'plot-tick';
  tick.textContent = entry.checked ? TICK : '';
  const label = document.createElement('span');
  label.className = 'plot-text';
  label.textContent = entry.label;
  const keys = document.createElement('span');
  keys.className = 'plot-keys';
  keys.textContent = entry.items.length ? DEEPER : entry.keys[0] || '';
  item.append(tick, label);
  if (entry.detail) {
    const detail = document.createElement('span');
    detail.className = 'plot-detail';
    detail.textContent = entry.detail;
    item.appendChild(detail);
  }
  item.appendChild(keys);
  item.role = 'menuitem';
  if (!entry.enabled) item.setAttribute('aria-disabled', 'true');
  if (entry.items.length) item.setAttribute('aria-haspopup', 'menu');
  return item;
}
