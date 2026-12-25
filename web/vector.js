// SVG target for plot2d's drawing operations. Coordinates are device pixels,
// including uPlot's tick positions. Only a region's sampled mask is a bitmap.
const NS = 'http://www.w3.org/2000/svg';

function append(parent, tag, attrs) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  parent.appendChild(node);
  return node;
}

export class Vector {
  constructor(u, ratio, paper, ink) {
    this.width = u.ctx.canvas.width;
    this.height = u.ctx.canvas.height;
    this.svg = document.createElementNS(NS, 'svg');
    this.svg.setAttribute('viewBox', '0 0 ' + this.width + ' ' + this.height);
    this.svg.setAttribute('width', this.width / ratio);
    this.svg.setAttribute('height', this.height / ratio);
    this.svg.setAttribute('font-family', 'DejaVu Sans, sans-serif');
    this.parent = this.svg;
    this.stack = [];
    this.globalAlpha = 1;
    this.setLineDash([]);
    append(this.svg, 'rect', { width: '100%', height: '100%', fill: paper });
    const { left, top, width, height } = u.bbox;
    const bottom = top + height;
    u.axes.forEach((axis, i) => {
      for (const [value, label] of axis.marks || []) {
        const pos = u.valToPos(value, i ? 'y' : 'x', true);
        if (axis.grid.show) {
          const line = i ? { x1: left, x2: left + width, y1: pos, y2: pos }
            : { x1: pos, x2: pos, y1: top, y2: bottom };
          append(this.svg, 'line', { ...line, stroke: '#ddd', 'stroke-width': ratio });
        }
        if (label == null) continue;
        const text = append(this.svg, 'text', {
          x: i ? left - 8 * ratio : pos,
          y: i ? pos + 4 * ratio : bottom + 16 * ratio,
          'text-anchor': i ? 'end' : 'middle', 'font-size': 11 * ratio, fill: ink,
        });
        text.textContent = label;
      }
      if (axis.label) {
        const text = append(this.svg, 'text', {
          x: i ? -top - height / 2 : left + width / 2,
          y: i ? 13 * ratio : this.height - 5 * ratio,
          transform: i ? 'rotate(-90)' : '',
          'text-anchor': 'middle', 'font-size': 11 * ratio, fill: ink,
        });
        text.textContent = axis.label;
      }
    });
  }

  save() {
    const { parent, globalAlpha, dash, fillStyle, strokeStyle, lineWidth, font } = this;
    this.stack.push({ parent, globalAlpha, dash, fillStyle, strokeStyle, lineWidth, font });
  }

  restore() { Object.assign(this, this.stack.pop()); }

  rect(x, y, width, height) { this.bounds = { x, y, width, height }; }

  clip() {
    const area = append(this.svg, 'clipPath', { id: 'plot' });
    append(area, 'rect', this.bounds);
    this.parent = append(this.svg, 'g', { 'clip-path': 'url(#plot)' });
  }

  setLineDash(pattern) { this.dash = pattern.join(' ') || 'none'; }

  beginPath() {
    this.path = [];
    this.oval = null;
  }

  moveTo(x, y) { this.path.push('M', x, y); }

  lineTo(x, y) { this.path.push('L', x, y); }

  // The plot uses only full circles and axis-aligned ellipses.
  arc(x, y, r) { this.ellipse(x, y, r, r); }

  ellipse(cx, cy, rx, ry) { this.oval = { cx, cy, rx, ry }; }

  shape(style) {
    if (this.oval) append(this.parent, 'ellipse', { ...this.oval, ...style });
    else if (this.path.length) append(this.parent, 'path', { d: this.path.join(' '), ...style });
  }

  fill() { this.shape({ fill: this.fillStyle }); }

  stroke() {
    this.shape({
      fill: 'none', stroke: this.strokeStyle, opacity: this.globalAlpha,
      'stroke-width': this.lineWidth, 'stroke-dasharray': this.dash,
      'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    });
  }

  drawImage(canvas, x, y, width, height) {
    append(this.parent, 'image', {
      x, y, width, height, href: canvas.toDataURL(), preserveAspectRatio: 'none',
    });
  }

  fillText(words, x, y) {
    const size = parseFloat(this.font);
    append(this.parent, 'text', {
      x, y: y + size, fill: this.fillStyle, 'font-size': size,
    }).textContent = words;
  }

  blob() {
    const xml = new XMLSerializer().serializeToString(this.svg);
    return new Blob([xml], { type: 'image/svg+xml' });
  }
}
