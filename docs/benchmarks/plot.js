// One point per split. Position is rank, never a date or a training step.
const ns = "http://www.w3.org/2000/svg";

function mark(svg, tag, attributes, content) {
  const node = document.createElementNS(ns, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (content !== undefined) node.textContent = content;
  svg.append(node);
  return node;
}

export function ratioText(n) {
  if (n === 1) return "1×";
  const digits = n < .01 ? 4 : n < 10 ? 2 : 1;
  const label = n.toFixed(digits);
  if (+label === 1) return n < 1 ? "<1×" : ">1×";
  return +label === 0 ? "<0.0001×" : `${label}×`;
}

function quartile(sorted, fraction) {
  const i = (sorted.length - 1) * fraction;
  const start = sorted[Math.floor(i)];
  return start + (sorted[Math.ceil(i)] - start) * (i % 1);
}

export function plot(root, rows, active, view, onPick) {
  const width = root.clientWidth;
  const left = 54, right = width - 10, top = 16, bottom = 197;
  const ratios = rows.map(r => r.ratio);
  const min = Math.min(-.35, Math.log2(ratios[0]));
  const max = Math.max(.35, Math.log2(ratios.at(-1)));
  const dx = (right - left) / rows.length;
  const x = i => left + (i + .5) * dx;
  const y = value => bottom - (Math.log2(value) - min) / (max - min) * (bottom - top);
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} 260`);
  svg.setAttribute("aria-hidden", "true");
  const line = (x1, y1, x2, y2, stroke, extra = {}) =>
    mark(svg, "line", {x1, y1, x2, y2, stroke, ...extra});
  const step = Math.ceil((max - min) / 5);
  for (let i = Math.ceil(min / step) * step; i <= max; i += step) {
    const value = 2 ** i, pos = y(value);
    line(left, pos, right, pos, i === 0 ? "var(--muted)" : "var(--line)", {"stroke-dasharray": i ? "" : "4 4"});
    mark(svg, "text", {x: left - 7, y: pos + 4, "text-anchor": "end"},
      `${+value.toPrecision(3)}×`);
  }
  const chosen = rows.findIndex(row => row.split.id === active);
  line(x(chosen), top, x(chosen), bottom, "var(--fg)", {"stroke-dasharray": "2 3"});
  if (view === "line") {
    const points = ratios.map((v, i) => `${x(i)},${y(v)}`).join(" ");
    mark(svg, "polygon", {points: `${x(0)},${y(1)} ${points} ${x(rows.length - 1)},${y(1)}`,
      fill: "var(--mint)", opacity: .08});
    mark(svg, "polyline", {points, stroke: "var(--fg)", "stroke-width": 1.5, fill: "none"});
  }
  rows.forEach((row, i) => {
    const pos = y(row.ratio);
    const fill = row.ratio === 1 ? "var(--muted)" : row.ratio > 1 ? "var(--mint)" : "var(--orange)";
    if (view === "bars") {
      mark(svg, "rect", {x: x(i) - dx * .36, y: Math.min(pos, y(1)), rx: 1, width: dx * .72,
        height: Math.max(1, Math.abs(pos - y(1))), fill});
    }
    if (view === "line" || chosen === i) {
      mark(svg, "circle", {cx: x(i), cy: pos, r: chosen === i ? 5 : Math.min(3.5, dx * .4),
        fill, stroke: chosen === i ? "white" : "var(--panel)", "stroke-width": chosen === i ? 2 : 1});
    }
    const hit = mark(svg, "rect", {class: "hit", x: x(i) - dx / 2, y: 0, width: dx, height: bottom + 6, fill: "transparent"});
    hit.addEventListener("click", () => onPick(row.split.id));
    mark(hit, "title", {}, `${row.split.name} · ${ratioText(row.ratio)}`);
  });
  mark(svg, "text", {x: left, y: 219}, "Lowest ratio");
  mark(svg, "text", {x: right, y: 219, "text-anchor": "end"}, "Highest ratio");
  const qs = [.25, .5, .75].map(q => quartile(ratios, q));
  const position = value => left + (Math.log2(value) - min) / (max - min) * (right - left);
  const low = position(ratios[0]), high = position(ratios.at(-1));
  line(low, 241, high, 241, "var(--muted)");
  for (const end of [low, high]) line(end, 236, end, 246, "var(--muted)");
  mark(svg, "rect", {x: position(qs[0]), y: 234, width: position(qs[2]) - position(qs[0]),
    height: 14, fill: "var(--panel)", stroke: "var(--mint)"});
  line(position(qs[1]), 231, position(qs[1]), 251, "var(--mint)", {"stroke-width": 3});
  root.replaceChildren(svg);
  root.setAttribute("aria-valuemax", rows.length);
  root.setAttribute("aria-valuenow", chosen + 1);
  root.setAttribute("aria-valuetext", `${rows[chosen].split.name}, ${ratioText(rows[chosen].ratio)}`);
  const pick = index => onPick(rows[Math.max(0, Math.min(rows.length - 1, index))].split.id);
  root.onkeydown = event => {
    const keys = {ArrowLeft: chosen - 1, ArrowDown: chosen - 1, ArrowRight: chosen + 1,
      ArrowUp: chosen + 1, Home: 0, End: rows.length - 1};
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    pick(keys[event.key]);
  };
  return qs.map(ratioText);
}
