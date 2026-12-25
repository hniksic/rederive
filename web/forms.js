// The dialogs of a plot pane, drawn from what Python describes them as.
//
// `plot/forms.py` says what a form asks for - the fields, the words in front of
// them, the headings they stand under and the answers at the bottom - and this
// file turns one into an overlay. There is no word here a user can read, for
// the same reason there is none in `controls.js`: a word written twice is a word
// the two backends can disagree about, and the desktop draws these same fields
// as a QDialog.
//
// An overlay rather than a window, because a page has no window. It lies over
// the pane that opened it, takes the keyboard while it is up and hands it back
// when it goes, and it stops its own keys from reaching the pane underneath -
// a pane whose ladder heard the letters being typed into a field would frame
// the view every time somebody wrote an `a`.

// The roles a form's answers come in, as `plot/forms.py` spells them. A page
// has no button box, so the answers stand in a row in the order the description
// gives them, and what each does is its role and never its words.
const APPLY = 'apply';
const CLOSE = 'close';

// The pair a form that names no buttons takes, since accepting and cancelling
// are the two answers every dialog has and neither is worth describing. The
// words are the platform's on a desktop and the browser has no platform to ask,
// so they are the plainest two there are.
const STANDARD = [
  { label: 'OK', role: APPLY, primary: true },
  { label: 'Cancel', role: CLOSE, primary: false },
];

// Put one form up over an element, filled with the values it opens on.
//
// `done` is handed what the fields say, in the order the description lists
// them, and the role of the answer that was pressed. Nothing here argues with
// what was typed: a form collects strings, and the side that asked for them is
// the side that knows what they have to be. `gone` is told whichever way it
// closed, so that the pane can stop holding a dialog that is no longer there.
//
// A form that describes its own answers stays up until one of them says Close,
// which is what the desktop's camera dialog is - a sheet standing beside the
// picture while the picture is worked on. A form that takes the standard pair
// closes on either of them, which is what a dialog is. Neither rule is written
// here twice: it is whether the description named any buttons.
//
// What comes back is how to close it from outside and how to write into it,
// since a form that follows the picture has to be told when the picture moved.
export function ask(where, form, values, done, gone) {
  const held = document.activeElement;
  const overlay = document.createElement('div');
  overlay.className = 'plot-form';
  const sheet = document.createElement('div');
  sheet.className = 'plot-sheet';
  overlay.appendChild(sheet);
  sheet.appendChild(headed(form));
  const fields = new Map();
  for (const group of form.groups) sheet.appendChild(grouped(form, group, fields));
  form.fields.forEach((one, at) => {
    const edit = fields.get(one.name);
    if (edit !== undefined) edit.value = values[at] === undefined ? '' : values[at];
  });

  let up = true;
  const sticky = form.buttons.length > 0;
  const dirty = new Set();
  if (sticky) {
    overlay.classList.add('floating');
    for (const field of fields.values()) {
      field.addEventListener('input', () => dirty.add(field));
    }
    const header = sheet.querySelector('.plot-form-head');
    header.addEventListener('pointerdown', (event) => {
      const start = sheet.getBoundingClientRect();
      const bounds = overlay.getBoundingClientRect();
      header.setPointerCapture(event.pointerId);
      header.onpointermove = (move) => {
        const x = start.left + move.clientX - event.clientX - bounds.left;
        const y = start.top + move.clientY - event.clientY - bounds.top;
        sheet.style.position = 'absolute';
        sheet.style.left = Math.max(0, Math.min(x, bounds.width - start.width)) + 'px';
        sheet.style.top = Math.max(0, Math.min(y, bounds.height - start.height)) + 'px';
      };
      header.onlostpointercapture = () => { header.onpointermove = null; };
    });
  }
  const away = () => {
    if (!up) return;
    up = false;
    overlay.remove();
    // The keyboard goes back where it was, which is the pane: a dialog that
    // closed onto nothing would leave the program looking as though it had
    // stopped listening.
    if (held !== null && held.focus !== undefined) held.focus();
    if (gone !== undefined) gone();
  };
  const apply = (role) => {
    const said = form.fields.map((one) => {
      const edit = fields.get(one.name);
      return edit === undefined ? '' : edit.value.trim();
    });
    if (!sticky) away();
    done(said, role);
  };
  sheet.appendChild(answers(form, apply, away));

  // The overlay owns every key while it is up. Enter is the primary answer and
  // Escape is the way out, which is what a dialog means by both everywhere;
  // everything else stays in the field it was typed into rather than reaching
  // the pane's ladder underneath.
  overlay.addEventListener('keydown', (event) => {
    event.stopPropagation();
    if (event.key === 'Enter') {
      event.preventDefault();
      apply(APPLY);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      away();
    }
  });
  // A click outside the sheet is the same answer as Cancel, and a click inside
  // it must not reach the pane, whose own listeners would raise and refocus it.
  //
  // A press on the sheet itself - a heading, a rule, the space between two
  // fields - is cancelled, since none of those is something a page can focus and
  // the browser answers a press on such a thing by handing the keyboard to the
  // document. An overlay whose keys were going to the document behind it would
  // answer to neither Enter nor Escape. What can be focused is left alone: the
  // fields, the buttons, and the words in front of a field, which are labels and
  // reach their field by being pressed.
  overlay.addEventListener('pointerdown', (event) => {
    event.stopPropagation();
    if (event.target === overlay) {
      away();
      return;
    }
    if (event.target.closest('input, button, label') === null) {
      event.preventDefault();
    }
  });
  where.appendChild(overlay);
  const first = form.fields.length ? fields.get(form.fields[0].name) : undefined;
  if (first !== undefined) {
    first.focus();
    first.select();
  }
  return {
    close: away,
    // Write into the fields a description names, leaving the rest as they are.
    // A field somebody is typing into is left alone as well: a form that
    // follows the picture must not take a half-typed number away.
    fill(written, force = false) {
      if (force) dirty.clear();
      for (const [name, text] of Object.entries(written)) {
        const edit = fields.get(name);
        if (edit !== undefined && !dirty.has(edit)) edit.value = text;
      }
    },
  };
}

// What the form is about, and the one thing worth knowing that the fields
// themselves would not say.
function headed(form) {
  const holder = document.createElement('div');
  holder.className = 'plot-form-head';
  const title = document.createElement('div');
  title.className = 'plot-form-title';
  title.textContent = form.title;
  const subtitle = document.createElement('div');
  subtitle.className = 'plot-form-sub';
  subtitle.textContent = form.subtitle;
  holder.append(title, subtitle);
  return holder;
}

// One run of fields, laid out as the thing it describes: the columns carry the
// heads where the description gives them, each row its own name where it has
// one, and a field its own label where neither names it.
function grouped(form, group, fields) {
  const box = document.createElement('div');
  box.className = 'plot-group';
  if (group.title) {
    const title = document.createElement('div');
    title.className = 'plot-group-title';
    title.textContent = group.title;
    box.appendChild(title);
  }
  const labelled = group.rows.some((row) => row.label);
  const grid = document.createElement('div');
  grid.className = 'plot-grid';
  const wide = Math.max(...group.rows.map((row) => row.fields.length), 1);
  grid.style.gridTemplateColumns = `${labelled ? 'auto ' : ''}repeat(${wide}, auto)`;
  if (group.heads.length) {
    if (labelled) grid.appendChild(cell('plot-form-sub', ''));
    for (const head of group.heads) grid.appendChild(cell('plot-form-sub', head));
  }
  for (const row of group.rows) {
    if (labelled) grid.appendChild(cell('plot-label', row.label));
    for (const name of row.fields) {
      grid.appendChild(entry(named(form, name), fields));
    }
  }
  box.appendChild(grid);
  return box;
}

// One field, with the word in front of it where the description gives it one.
function entry(one, fields) {
  const holder = document.createElement('label');
  holder.className = 'plot-entry';
  if (one.label) {
    const label = document.createElement('span');
    label.className = 'plot-label';
    label.textContent = one.label;
    holder.appendChild(label);
  }
  const edit = document.createElement('input');
  edit.className = 'plot-field';
  edit.spellcheck = false;
  // The width is how much text is expected in it rather than a size, which is
  // what the description says it is; a bound is longer than a grid count.
  edit.style.width = `${one.width}px`;
  holder.appendChild(edit);
  fields.set(one.name, edit);
  return holder;
}

// The answers the form offers, the one it is for being the accented one.
function answers(form, apply, away) {
  const row = document.createElement('div');
  row.className = 'plot-answers';
  const offered = form.buttons.length ? form.buttons : STANDARD;
  for (const one of offered) {
    const button = document.createElement('button');
    button.className = 'plot-toggle';
    if (one.primary) button.classList.add('primary');
    button.type = 'button';
    button.textContent = one.label;
    button.addEventListener('click', () => {
      if (one.role === CLOSE) away();
      else apply(one.role);
    });
    row.appendChild(button);
  }
  return row;
}

function named(form, name) {
  return form.fields.find((one) => one.name === name) || { name, label: '', width: 90 };
}

function cell(className, text) {
  const one = document.createElement('div');
  one.className = className;
  one.textContent = text;
  return one;
}

// A run of fields along a tool row, built once from the description and shown
// only while there is something for it to be about.
//
// The same fields as a form's and a different arrangement, which is the whole
// of the difference between the two: a strip is a word, a field, another word,
// another field, in the order the description stands them in.
//
// What stands between two dividers is one answer - `x: -5 ... 5` - and is held
// together in a run of its own, so that a row too narrow for the pane's
// controls wraps between answers rather than between a word and its field.
//
// A piece with a name is where the names of an axis or a parameter are written: `naming`
// makes the element for each, in order, and `names` has them.
export function strip(where, description, edited, naming) {
  const fields = new Map();
  const names = [];
  const pieces = [];
  let run = null;
  for (const piece of description.pieces) {
    let element;
    if (piece.divider) {
      element = document.createElement('span');
      element.className = 'plot-divider';
      where.appendChild(element);
      pieces.push(element);
      run = null;
      continue;
    }
    if (run === null) {
      run = document.createElement('span');
      run.className = 'plot-run';
      where.appendChild(run);
      pieces.push(run);
    }
    if (piece.entry) {
      element = document.createElement('input');
      element.className = 'plot-field';
      element.spellcheck = false;
      const one = named(description, piece.entry);
      element.style.width = `${one.width}px`;
      // Enter and leaving the field are the same answer, which is what a
      // toolbar field means everywhere. The keys stay in the field they were
      // typed into rather than reaching the pane's ladder.
      element.addEventListener('change', edited);
      element.addEventListener('keydown', (event) => {
        event.stopPropagation();
        if (event.key === 'Enter') {
          event.preventDefault();
          element.blur();  // Commit through change exactly once.
          where.closest('.plot-pane').focus();
        }
      });
      fields.set(piece.entry, element);
    } else if (piece.name) {
      names.push(naming(names.length));
      element = names[names.length - 1].element;
    } else {
      element = document.createElement('span');
      element.className = 'plot-label';
      element.textContent = piece.word;
    }
    run.appendChild(element);
  }
  return {
    fields,
    names,
    // Whether the strip stands at all, which is what a range of nothing comes
    // to: a control about no plot is not a control.
    show(on) {
      for (const element of pieces) element.style.display = on ? '' : 'none';
    },
  };
}
