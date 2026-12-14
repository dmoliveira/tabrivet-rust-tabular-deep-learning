// These are the four columns of the bundled Auto MPG training heatmap.
// The CLI supplies r and n; the browser only places points and labels.
(() => {
  const root = document.querySelector("[data-scatter]");
  if (!root || location.pathname.endsWith("/print.html")) return;
  const [data, pairs] = [...root.querySelectorAll("template")].map(t =>
    t.content.firstChild.data.trim().split(/\r?\n/).map(row => row.split(",")));
  const fields = data.shift();
  const axes = {
    weight: ["Weight (lb)", 1500, 5500],
    horsepower: ["Horsepower", 40, 240],
    year: ["Model year", 1970, 1978],
    mpg: ["Miles per gallon", 5, 45],
  };
  const select = root.querySelector("select");
  const score = root.querySelector("strong");
  const count = root.querySelector("span");
  for (const [x, y] of pairs) {
    select.add(new Option(`${axes[x][0]} × ${axes[y][0]}`, `${x},${y}`));
  }
  select.value = "weight,mpg";
  const svg = root.querySelector("svg");
  function add(parent, tag, attrs, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text) el.textContent = text;
    parent.append(el);
    return el;
  }
  const grid = add(svg, "g", {});
  const cars = data.map(row => {
    const point = add(svg, "circle", {});
    const title = add(point, "title", {});
    const values = {};
    for (const field of Object.keys(axes)) {
      const raw = row[fields.indexOf(field)];
      if (raw) values[field] = Number(raw) + (field === "year" ? 1900 : 0);
    }
    return { point, title, values };
  });
  function draw() {
    const [x, y, r, n] = pairs[select.selectedIndex];
    const [horizontal, x0, x1] = axes[x];
    const [vertical, y0, y1] = axes[y];
    const width = svg.clientWidth;
    const small = width < 390;
    const left = 42, right = width - 20, bottom = small ? 205 : 252, top = 33;
    svg.setAttribute("height", bottom + 46);
    score.textContent = `r = ${r.replace("-", "−")}`;
    count.textContent = `${n} training cars`;
    svg.setAttribute("aria-label", `${horizontal} and ${vertical}, Pearson ${score.textContent}, ${count.textContent}.`);
    grid.replaceChildren();
    const text = (x, y, label, anchor = "middle") =>
      add(grid, "text", { x, y, "text-anchor": anchor }, String(label));
    text(0, 13, vertical, "start");
    text((right + left) / 2, bottom + 42, horizontal);
    for (let i = 0; i <= 4; i++) {
      const py = bottom - (bottom - top) * i / 4;
      add(grid, "line", { x1: left, x2: right, y1: py, y2: py });
      text(left - 9, py + 4, y0 + i * (y1 - y0) / 4, "end");
      if (small && i % 2) continue;
      const px = left + (right - left) * i / 4;
      add(grid, "line", { x1: px, x2: px, y1: top, y2: bottom });
      text(px, bottom + 18, x0 + i * (x1 - x0) / 4);
    }
    for (const { point, title, values } of cars) {
      const a = values[x], b = values[y];
      point.style.display = a == null || b == null ? "none" : "";
      if (a == null || b == null) continue;
      point.setAttribute("r", small ? 2.6 : 3.8);
      point.setAttribute("cx", left + (a - x0) * (right - left) / (x1 - x0));
      point.setAttribute("cy", bottom - (b - y0) * (bottom - top) / (y1 - y0));
      title.textContent = `${horizontal}: ${a} · ${vertical}: ${b}`;
    }
  }
  select.addEventListener("change", draw);
  root.hidden = false;
  draw();
  new ResizeObserver(draw).observe(root);
})();
