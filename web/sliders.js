// The sliders of a plot pane: a row under the picture for each variable the plots
// are not drawn over, with its value, and its track between the ends of its range.
//
// `plot/sliders.py` is what knows a slider: how far one step of a track goes, what
// may be typed and what a key does. A row here shows what Python says it shows, and
// hands back the step its track was dragged to or the text that was typed, since
// `π/2` is a value here as it is on a desktop.

// The fields of a row, as `plot/sliders.py` names them, in the order they stand with
// the track between the last two.
const FIELDS = ['value', 'low', 'high'];

// Put the rows of a pane in this element. `say` is the pane's callbacks, `settle`
// hands the keyboard back to the pane, whose keys it is everywhere but in a field, and
// `grown` is told how much taller the rows got, so that the pane makes the room and
// the picture keeps its shape.
export function panel(where, say, settle, grown) {
  let rows = new Map();

  function row(name) {
    const line = document.createElement('div');
    line.className = 'plot-slider';
    const label = document.createElement('span');
    label.className = 'plot-slider-name';
    label.textContent = `${name} :=`;
    label.addEventListener('click', () => say.selected(name));
    const fields = new Map(FIELDS.map((field) => [field, edit(name, field)]));
    const track = document.createElement('input');
    track.type = 'range';
    track.className = 'plot-track';
    track.tabIndex = -1;
    track.min = 0;
    track.addEventListener('pointerdown', () => say.selected(name));
    track.addEventListener('input', () => say.slid(name, track.valueAsNumber));
    track.addEventListener('change', settle);
    const swap = document.createElement('button');
    swap.className = 'plot-swap';
    swap.addEventListener('click', () => {
      settle();
      say.swap(name);
    });
    line.append(
      label, fields.get('value'), fields.get('low'), track, fields.get('high'), swap,
    );
    return { line, label, fields, track, swap };
  }

  function edit(name, field) {
    const element = document.createElement('input');
    element.className = 'plot-field';
    element.spellcheck = false;
    // Whether what stands in the field is being typed, which a slider that moves
    // meanwhile must not take away.
    element.typing = false;
    element.addEventListener('input', () => { element.typing = true; });
    element.addEventListener('change', () => {
      element.typing = false;
      say.slider(name, field, element.value.trim());
    });
    element.addEventListener('keydown', (event) => {
      event.stopPropagation();
      // Leaving the field is what hands its text over.
      if (event.key === 'Enter') settle();
    });
    return element;
  }

  // The sliders as they stand. The rows are kept while they are for the same ones,
  // since a track replaced in the middle of a drag is a drag that ends there.
  function show(sliders) {
    const names = sliders.map((one) => one.name);
    const before = where.offsetHeight;
    if (names.join() !== [...rows.keys()].join()) {
      rows = new Map(names.map((name) => [name, row(name)]));
      where.replaceChildren(...[...rows.values()].map((one) => one.line));
    }
    where.style.display = names.length ? '' : 'none';
    if (where.offsetHeight !== before) grown(where.offsetHeight - before);
    for (const one of sliders) {
      const { label, fields, track, swap } = rows.get(one.name);
      swap.textContent = one.swap;
      swap.title = one.hint;
      label.classList.toggle('on', Boolean(one.selected));
      track.max = one.steps;
      track.value = one.position;
      for (const [field, element] of fields) {
        if (!element.typing) element.value = one[field];
      }
    }
  }

  where.style.display = 'none';
  return { show };
}
