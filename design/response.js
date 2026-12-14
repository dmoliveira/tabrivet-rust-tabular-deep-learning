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
  function panel(root, draw) {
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
    const plot = element("div", undefined, "tr-plot");
    plot.setAttribute("aria-live", "polite");
    plot.setAttribute("aria-atomic", "true");
    root.append(controls, plot);
    return { choose, plot };
  }
  function bar(plot, id, label) {
    const row = element("div", undefined, "tr-bar");
    const track = element("span", undefined, "tr-track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("span");
    fill.dataset.model = id;
    const value = element("strong");
    track.append(fill);
    row.append(element("span", label), track, value);
    plot.append(row);
    return (fraction, text) => {
      fill.style.width = (100 * fraction) + "%";
      value.textContent = text;
    };
  }
  function shortlists(root, data) {
    const methods = { popularity: "Popularity", repeats: "Repeats", content: "Text cosine", ranknet: "RankNet" };
    const scores = {
      hit_rate: ["Hit rate", "What share of shoppers got at least one match?"],
      precision: ["Precision", "What share of each recommended list did the shopper buy?"],
      recall: ["Recall", "What share of each shopper’s purchases did the list find?"],
      ndcg: ["NDCG", "How close was the list to the ideal order, giving more credit near the top?"],
      mrr: ["MRR", "How early was the first match? Rank 1 scores 1, rank 2 scores ½, a miss scores zero."],
    };
    const { choose, plot } = panel(root, draw);
    const split = choose("Purchase window", [["test", "Test · Oct–Nov"], ["validation", "Validation · Aug–Sep"]]);
    const size = choose("List size", data.test.ranknet.at_k.map(({ k }) => [k, k]));
    size.value = "3";
    const metric = choose("Metric", Object.entries(scores).map(([key, [title]]) => [key, title]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const meaning = element("p", undefined, "tr-meaning");
    const note = element("p");
    head.append(title, element("span", "↑ Higher is better"));
    plot.append(head, meaning);
    const bars = Object.entries(methods).map(([key, label]) => [key, bar(plot, key, label)]);
    plot.append(note);
    function draw() {
      const rows = data[split.value];
      const key = metric.value;
      const k = Number(size.value);
      const percent = !["ndcg", "mrr"].includes(key);
      title.textContent = `${scores[key][0]}@${k} · ${split.value}`;
      meaning.textContent = scores[key][1];
      for (const [method, update] of bars) {
        const value = rows[method].at_k.find(r => r.k === k)[key];
        update(value, percent ? `${number(100 * value, 2)}%` : number(value, 4));
      }
      const { groups, skipped_zero_gain, at_k } = rows.ranknet;
      const list = at_k.find(r => r.k === k);
      note.textContent = `RankNet found ${number(list.hits)} purchase matches for ${number(list.groups_with_hit)} of ${number(groups - skipped_zero_gain)} eligible shoppers. All methods skip ${number(skipped_zero_gain)} shoppers with no catalog purchase.`;
    }
    draw();
    root.hidden = false;
  }
  // The two studies rotate three methods through three fresh-process rounds.
  // RankNet returns scored lists; the retrieval study stops at text matches.
  function candidates(root, { studies, study }) {
    const ranking = root.hasAttribute("data-rerank");
    const methods = ranking ? { csv: "CSV", direct: "Direct", sparse: "Sparse" }
      : { dense: "Dense", stream: "Stream", sparse: "Sparse · CSR" };
    const measures = ranking ? {
      rank_seconds: ["Ranking time", 1000, "ms", "Build features, run RankNet and collect scored lists. CSV includes writing and reading both files."],
      wall_seconds: ["Wall time", 1000, "ms", "Start the process, load inputs and model, retrieve if needed, rank, validate and exit."],
    } : {
      search_seconds: ["Search time", 1000, "ms", "Multiply profiles, keep the best matches and include any dense index conversion."],
      wall_seconds: ["Wall time", 1000, "ms", "Start the process, read the catalog, build profiles, retrieve, validate and exit."],
    };
    measures.peak_at_exit_bytes = ["Peak RAM", 1 / 1048576, "MiB", "Highest resident memory of the whole process, including data and validation."];
    if (ranking) measures.csv_bytes = ["CSV files", 1 / 1048576, "MiB", "Combined size of temporary candidate and result files. The model and source data are separate."];
    const { choose, plot } = panel(root, draw);
    let catalog, size, round;
    if (ranking) {
      size = choose("Products to rank", study.results.map(({ report }) =>
        [report.pool ?? "all", report.pool ? `Up to ${report.pool}` : `All ${report.products}`]));
      size.value = "50";
      round = choose("Show", [["0", "Median"], [1, "Run 1"], [2, "Run 2"], [3, "Run 3"]]);
    } else {
      catalog = choose("Catalog", studies.map((s, i) =>
        [i, `${number(s.results[0].report.items.rows)} products`]).reverse());
      size = choose("Pool limit", studies[0].results.map(({ report }) => [report.top_k, report.top_k]));
    }
    const metric = choose("Measure", Object.entries(measures).map(([key, [name]]) => [key, name]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const note = element("p", undefined, "tr-meaning");
    const counts = element("p");
    head.append(title, element("span", "↓ Lower is better"));
    plot.append(head, note);
    const bars = Object.entries(methods).map(([key, label]) => [key, bar(plot, key, label)]);
    const heading = element("strong");
    const quality = element("div", undefined, "tr-plot-heading");
    quality.append(heading, element("span", "↑ Higher is better"));
    plot.append(counts, quality);
    const recall = bar(plot, "sparse", "Mean recall");
    const qualityScore = bar(plot, "sparse", ranking ? "NDCG@10" : "Hit rate");
    const detail = element("p");
    plot.append(detail);
    function draw() {
      const { report, trials } = ranking ? study.results[size.selectedIndex]
        : studies[catalog.value].results.find(r => r.report.top_k === +size.value);
      const { history, candidates, validation: v } = report;
      const [label, factor, unit, meaning] = measures[metric.value];
      const run = ranking && +round.value;
      const selected = run ? trials.filter(t => t.round === run) : trials;
      const values = bars.map(([key]) => selected.filter(t => t.method === key)
        .map(t => t[metric.value] * factor).sort((a, b) => a - b)[run ? 0 : 1]);
      title.textContent = `${label} · ${number(ranking ? v.groups : history.rows)} shoppers`;
      const scope = run ? `Run ${run}: ${selected.map(t => methods[t.method]).join(" → ")}.`
        : "Median of three runs per method.";
      note.textContent = `${meaning} ${scope}`;
      bars.forEach(([, update], i) =>
        update(values[i] / Math.max(...values), `${number(values[i], 2)} ${unit}`));
      if (ranking) {
        const scores = v.at_k[0];
        counts.textContent = `${number(report.network_rows)} products scored across shoppers. All methods returned the same ${number(v.rows)} IDs and scores in the same order.`;
        heading.textContent = `Validation · ${size.selectedOptions[0].text} → ${scores.k} slots`;
        recall(scores.recall, `${number(100 * scores.recall, 2)}%`);
        qualityScore(scores.ndcg, number(scores.ndcg, 4));
        detail.textContent = `${number(scores.groups_with_hit)} of ${number(v.groups - v.skipped_zero_gain)} buyers got a match. Recall counts missed purchases, even outside the pool. NDCG rewards early matches.`;
        return;
      }
      counts.textContent = `Identical scores for ${number(candidates.nonzero)} candidates. ${number(v.lists_shorter_than_k)} shoppers had fewer than ${size.value} matches with positive similarity.`;
      heading.textContent = `Validation · up to ${size.value} of ${number(history.columns)}`;
      recall(v.recall, `${number(100 * v.recall, 2)}%`);
      qualityScore(v.hit_rate, `${number(100 * v.hit_rate, 2)}%`);
      detail.textContent = `${number(v.shoppers_with_hit)} of ${number(v.eligible_shoppers)} buyers got a hit. ${number(v.purchases_found)} of ${number(v.unique_purchases)} distinct shopper–product pairs were found. Each buyer counts equally in mean recall.`;
    }
    draw();
    root.hidden = false;
  }
  function clicks(root, data) {
    const methods = { popularity: "Popularity", last_one: "Last one", last_two: "Last two", network: "TabRivet" };
    const { choose, plot } = panel(root, draw);
    const group = choose("Sixth request", [["all", "All visitors"], ["switch", "Changed section"], ["repeat", "Same section"]]);
    const size = choose("Slots", [[3, 3], [1, 1]]);
    const split = choose("Split", [["test", "Test"], ["validation", "Validation"]]);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const note = element("p", undefined, "tr-meaning");
    const matched = element("p");
    head.append(title, element("span", "↑ Higher is better"));
    plot.append(head, note);
    const bars = Object.keys(methods).map(id => [id, bar(plot, id, methods[id])]);
    plot.append(matched);
    function draw() {
      const rows = data[split.value];
      const key = `top${size.value}`;
      const all = group.value === "all";
      const total = all ? rows.network.rows : rows.network.hits[group.value].rows;
      const hits = id => all ? rows[id].top_k_hits[size.value - 1] : rows[id].hits[group.value][key];
      title.textContent = `Top ${size.value} accuracy · ${split.value}`;
      const who = { all: "visitors in total", repeat: "visitors who stayed in the same section", switch: "visitors who changed sections" };
      note.textContent = `How often did the shortlist include the next section? ${number(total)} ${who[group.value]}.`;
      for (const [id, update] of bars) {
        const fraction = hits(id) / total;
        update(fraction, `${number(100 * fraction, 2)}%`);
      }
      matched.textContent = `TabRivet matched ${number(hits("network"))} visitors. The last-two rule matched ${number(hits("last_two"))}.`;
      if (all) {
        const pair = rows.paired[key];
        matched.textContent += ` Only TabRivet: ${number(pair.network_only)}. Only the rule: ${number(pair.last_two_only)}.`;
      }
    }
    draw();
    root.hidden = false;
    const demo = document.querySelector("[data-trail]");
    if (demo && !location.pathname.endsWith("/print.html")) {
      const names = demo.querySelector("template").content.firstChild.data.trim()
        .split(/\r?\n/).slice(1).map(line => line.split(",")[1]);
      trail(demo, data.validation.examples, names);
    }
  }
  function trail(root, examples, names) {
    const select = root.querySelector("select");
    const steps = root.querySelector("ol");
    const reveal = root.querySelector("details");
    const answer = reveal.querySelector("p");
    const slots = reveal.querySelector("div");
    for (const { row } of examples) select.add(new Option(`Visitor ${row}`, row));
    select.value = "8";
    function draw() {
      const { path, top3, next } = examples[select.selectedIndex];
      reveal.open = false;
      steps.replaceChildren();
      path.forEach((id, i) => {
        const step = element("li");
        step.append(element("span", `0${i + 1}`), names[id]);
        step.style.setProperty("--step", i);
        steps.append(step);
      });
      slots.replaceChildren();
      let rank;
      for (let i = 0; i < 3; i++) {
        const id = top3[2 * i], p = top3[2 * i + 1];
        if (id === next) rank = i + 1;
        bar(slots, id === next ? "match" : "other", `${i + 1} · ${names[id]}`)(p, `${number(p * 100, 2)}%`);
      }
      const result = rank === 1 ? "Correct with just one slot." :
        rank ? `Rank ${rank}: a miss with one slot, a hit with three.` : "The network missed it even with three slots.";
      answer.textContent = `Request 6: ${names[next]}. ${result}`;
    }
    select.addEventListener("change", draw);
    draw();
    root.hidden = false;
  }
  function mount(root) {
    // Keep embedded measurements out of the book's full-text search.
    const source = root.querySelector("template")?.content.firstChild?.data;
    if (!source) return;
    if (root.matches("[data-candidates],[data-rerank]")) return candidates(root, JSON.parse(source));
    if (root.hasAttribute("data-clicks")) return clicks(root, JSON.parse(source));
    if (root.hasAttribute("data-shortlists")) return shortlists(root, JSON.parse(source));
    const [fields, ...data] = source.trim().split(/\r?\n/).map(l => l.split(","));
    const records = data.map(row => Object.fromEntries(fields.map((key, i) => [key, row[i]])));
    if (!records.some(r => r.model === "TabRivet")) return;
    const { choose, plot } = panel(root, draw);
    const task = choose("Task", Object.entries(tasks).filter(([t]) => records.some(r => r.task === t)));
    const batches = [...new Set(records.map(r => r.batch))].sort((a, b) => a - b);
    const sizes = batches.map(n => [n, number(n)]);
    if (sizes.length > 1) sizes.push(["all", "All sizes"]);
    const batch = choose("Rows per call", sizes);
    const metric = choose("Metric", Object.entries(metrics).map(([id, [title]]) => [id, title]));
    metric.value = "p99_us";
    const details = element("div", undefined, "tr-values");
    details.setAttribute("role", "region");
    details.setAttribute("aria-label", "Response percentiles, throughput and peak RAM");
    details.tabIndex = 0;
    root.append(details);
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
          const update = bar(plot, row.model, models[row.model]);
          update(max ? Number(row[key]) / max : 0, number(Number(row[key]) / scale, digits));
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
