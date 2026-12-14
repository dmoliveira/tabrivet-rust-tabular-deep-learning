// Shared by the manual and local reports. The compact CSV has fixed unquoted
// machine identifiers and numeric columns only. File URLs need no fetch server.
(() => {
  "use strict";
  const tasks = {
    binary: "Iris · Binary",
    multiclass: "Iris · Multiclass",
    regression: "Bike Sharing · Regression",
  };
  const models = {
    TabRivet: "TabRivet", XGBoost: "XGBoost trees",
    Standalone: "Standalone Rust", Previous: "Previous Rust build",
  };
  const percentile = p => [`p${p} latency`, "µs", 1, 3,
    `Time for ${p}% of warm calls to finish, measured separately in each process. One call scores a whole batch.`];
  const metrics = {
    p50_us: percentile(50),
    p90_us: percentile(90),
    p95_us: percentile(95),
    p99_us: percentile(99),
    p999_us: percentile(99.9),
    mean_us: ["Mean latency", "µs", 1, 3, "Average time for one warm call, including unusually slow calls."],
    max_us: ["Process maximum", "µs", 1, 3, "The slowest warm call in each process. The bars show the median of those maxima."],
    rows_per_second: ["Throughput", "rows/s", 1, 0, "Rows scored per second over the whole timed loop. A batch of 512 counts as 512 rows."],
    calls_per_second: ["Request rate", "calls/s", 1, 0, "Complete requests per second. A batch of 512 counts as one request."],
    load_us: ["Model load", "µs", 1, 1, "Time to open the saved model and prepare it for prediction. Excludes process startup."],
    first_us: ["First prediction", "µs", 1, 2, "Time for the first batch after loading, before warmup. Model load is timed separately."],
    model_bytes: ["Model size", "KiB", 1024, 1, "Size of the saved model on disk. Choose Peak RAM to see memory use while scoring."],
    peak_rss_bytes: ["Peak RAM (RSS)", "MiB", 1024 ** 2, 2, "Most RAM used by one inference process, including model loading, libraries, buffers and output checks. 1 MiB = 1,048,576 bytes."],
  };
  const number = (value, digits = 0) => Number(value).toLocaleString("en-US", {
    minimumFractionDigits: digits, maximumFractionDigits: digits, roundingMode: "halfEven",
  });
  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function mount(root) {
    const template = root.querySelector("template");
    if (!template) return;
    // In the manual the CSV is a comment so the book search indexes only prose.
    const csv = template.content.firstChild?.data;
    if (!csv) return;
    const [fields, ...data] = csv.trim().split(/\r?\n/).map(l => l.split(","));
    const records = data.map(row => Object.fromEntries(fields.map((key, i) => [key, row[i]])));
    if (!records.some(r => r.model === "TabRivet")) return;
    const controls = element("div", undefined, "tr-controls");
    function choose(name, entries) {
      const label = element("label", name);
      const select = element("select");
      for (const [key, text] of entries) select.add(new Option(text, key));
      select.addEventListener("change", draw);
      label.append(select);
      controls.append(label);
      return select;
    }
    const task = choose("Task", Object.entries(tasks).filter(([t]) => records.some(r => r.task === t)));
    const batches = [...new Set(records.map(r => r.batch))].sort((a, b) => a - b);
    const sizes = batches.map(n => [n, number(n)]);
    if (sizes.length > 1) sizes.push(["all", "All sizes"]);
    const batch = choose("Rows per call", sizes);
    const metric = choose("Metric", Object.entries(metrics).map(([id, [title]]) => [id, title]));
    metric.value = "p99_us";
    const plot = element("div", undefined, "tr-plot");
    plot.setAttribute("aria-live", "polite");
    plot.setAttribute("aria-atomic", "true");
    const details = element("div", undefined, "tr-values");
    details.setAttribute("role", "region");
    details.setAttribute("aria-label", "Response percentiles, throughput and peak RAM");
    details.tabIndex = 0;
    root.append(controls, plot, details);
    function draw() {
      const all = batch.value === "all";
      const rows = records.filter(r => r.task === task.value && (all || r.batch === batch.value));
      for (const option of metric.options) {
        option.disabled = rows.some(row => !row[option.value]);
      }
      if (!rows.length) return;
      if (metric.selectedOptions[0].disabled) metric.value = "p99_us";
      const key = metric.value;
      const [title, unit, scale, digits, meaning] = metrics[key];
      const rate = key.endsWith("_per_second");
      const max = Math.max(...rows.map(r => Number(r[key])));
      const head = element("div", undefined, "tr-plot-heading");
      head.append(element("strong", title + " · " + unit),
                  element("span", rate ? "↑ Higher is better" : "↓ Lower is better"));
      const context = tasks[task.value] + " · " + (all ? "All batch sizes" : number(batch.value) + (batch.value === "1" ? " row" : " rows") + " per call");
      plot.replaceChildren(element("p", context, "tr-print-context"), head, element("p", meaning, "tr-meaning"));
      const ordered = [];
      for (const size of all ? batches : [batch.value]) {
        const group = Object.keys(models).map(model => rows.find(r => r.model === model && r.batch === size)).filter(Boolean);
        if (!group.length) continue;
        ordered.push(...group);
        if (all) plot.append(element("strong", number(size) + (size === "1" ? " row" : " rows") + " per call", "tr-size"));
        for (const row of group) {
          const bar = element("div", undefined, "tr-bar");
          const track = element("span", undefined, "tr-track");
          track.setAttribute("aria-hidden", "true");
          const fill = element("span");
          fill.style.width = (max ? 100 * Number(row[key]) / max : 0) + "%";
          fill.dataset.model = row.model;
          track.append(fill);
          bar.append(element("span", models[row.model]), track,
                     element("strong", number(Number(row[key]) / scale, digits)));
          plot.append(bar);
        }
      }
      const n = ordered[0];
      const counts = all ? " per model and batch size" : ` per model · ${number(n.samples)} timed calls per model`;
      plot.append(element("p", `Median of ${n.processes} processes${counts}.`));
      if (key === "p99_us" && !all) {
        const ranges = rows.map(r => models[r.model] + " " + number(r.min_p99_us, 3)
          + "–" + number(r.max_p99_us, 3) + " µs");
        plot.append(element("p", "Range of process p99 values · " + ranges.join(" · ")));
      }
      const table = element("table");
      const heading = table.createTHead().insertRow();
      const titles = ["Model", "p50 µs ↓", "p95 µs ↓", "p99 µs ↓", "Rows/s ↑", "Peak RAM MiB ↓"];
      for (const text of titles) {
        const cell = element("th", text);
        cell.scope = "col";
        heading.append(cell);
      }
      const body = table.createTBody();
      const [, , divisor, decimals] = metrics.peak_rss_bytes;
      for (const r of ordered) {
        const tr = body.insertRow();
        const label = element("th", models[r.model] + (all ? " · " + number(r.batch) + (r.batch === "1" ? " row" : " rows") : ""));
        label.scope = "row";
        tr.append(label);
        for (const v of [r.p50_us, r.p95_us, r.p99_us]) tr.insertCell().textContent = number(v, 3);
        tr.insertCell().textContent = number(r.rows_per_second);
        tr.insertCell().textContent = r.peak_rss_bytes ? number(r.peak_rss_bytes / divisor, decimals) : "—";
        Array.from(tr.cells).forEach((cell, i) => { cell.dataset.label = titles[i]; });
      }
      details.replaceChildren(table);
    }
    draw();
  }
  document.querySelectorAll(".tr-response").forEach(mount);
})();
