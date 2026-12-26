import {plot, ratioText} from "./plot.js";

const repo = "https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning";
const bench = `${repo}/blob/main/benchmarks`;
const cycles = `${bench}/bench_atlas/cycles`;
const $ = id => document.getElementById(id);
const number = (n, digits = 0) => n == null ? "—" : n.toLocaleString("en-US", {
  minimumFractionDigits: digits, maximumFractionDigits: digits, roundingMode: "halfEven",
});
function element(tag, text, className = "") {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  node.className = className;
  return node;
}
function button(text, pressed, action) {
  const node = element("button", text);
  node.setAttribute("aria-pressed", pressed);
  node.onclick = action;
  return node;
}
function choose(group, key, value) {
  for (const node of $(group).children) node.setAttribute("aria-pressed", node.dataset[key] === value);
}
function restore(id, value, fallback) {
  $(id).value = value;
  if ($(id).selectedIndex < 0) $(id).value = fallback;
}

// Interpretation is editorial. The bars, totals and rankings come only from progress.json.
const findings = {
  "001": ["Start by checking the answers",
    "A disk stop and a memory stop interrupted HIGGS. After recovery all 58 jobs finished. One Forest Cover ridge margin differed in a serving check, but no predicted class changed.",
    "Check the margins", `${cycles}/margins-scores.md`],
  "002": ["Score forecasts in smaller blocks",
    "M5 no longer needed the whole hierarchy in memory at once. In three paired runs, median peak RAM for the Python evaluation fell from 3,332 to 677 MiB. All 12 level scores matched.",
    "M5 study", `${bench}/atlas_temporal/README.md#lower-memory-m5-evaluation`],
  "003": ["Read images a block at a time",
    "The Fashion-MNIST reader reproduced the same rows and labels. Across four pairs, median preparation RAM fell from 2,267 to 601 MiB. Preparation took slightly longer.",
    "Reader study", `${cycles}/fashion-scores.md`],
  "004": ["A slow tail can hide a faster median",
    "On ECG5000, typical batches got faster while p95 rose to 781 µs. Alternating the builds did not reproduce any of the five TabRivet cost flags. The cause is still open.",
    "Paired replay", `${cycles}/native-004-scores.md`],
  "005": ["Count time per row as well as per call",
    "Three TabRivet batch latencies crossed the review thresholds. Of those three, only Energy cooling also cost more per row in batches. Its seven slowest batches took about half the batch time.",
    "Batch study", `${cycles}/batch/005.md`],
  "006": ["Less RAM for Rust, more for the whole job",
    "HIGGS switched from sparse to dense rows. The Rust worker peaked at 1,338 MiB, down from 2,411 in 005. The group sample rose to 3,544 MiB. Four paired runs confirmed the worker saving with identical probabilities.",
    "Dense input study", `${bench}/atlas_higgs/layout-scores.md`],
  "007": ["Read sparse text directly into the training buffer",
    "In six pairs per dataset, the direct reader cut peak fit RAM by 61.7% on IMDb and 30.3% on 20 Newsgroups. All 16-epoch predictions matched. Raising the limit to 64 epochs lowered test scores on every seed.",
    "Text study", `${bench}/bench_atlas/sparse/scores.md`],
};
const topics = {
  time: {labels: ["Main", "Follow-up", "Companions"], unit: "min", stack: true,
    values: p => [p.seconds.main, p.seconds.followup, p.seconds.companions].map(s => s / 60)},
  flags: {labels: ["TabRivet incl. ramps", "Reference engines"], unit: "flags", stack: true,
    values: p => [p.flags.native, p.flags.references]},
  higgs: {labels: ["Rust worker peak", "Whole pilot sample"], unit: "MiB",
    values: p => [p.memory.worker, p.memory.pilot]},
  jobs: {labels: ["M5", "Dense HIGGS", "Fashion-MNIST"], unit: "MiB",
    values: p => [p.memory.m5, p.memory.dense, p.memory.fashion]},
  text: {labels: ["IMDb", "20 Newsgroups"], unit: "MiB",
    values: p => [p.results.imdb.native.train, p.results.news.native.train]},
};
const measures = {
  fit: ["Fit time", "s", 3], cpu: ["Fit CPU", "s", 3], train: ["Fit RAM", "MiB", 2],
  single: ["1 row p95", "µs", 3], batch: ["64 rows p95", "µs", 3], serve: ["Serve RAM", "MiB", 2],
  score: ["Test score", "", 5],
};
const format = (m, value) => number(value, m === "score" && value >= 1000 ? 2 : measures[m][2]);
const color = sign => sign > 0 ? "win" : sign < 0 ? "loss" : "tie";
const outcome = sign => sign > 0 ? "Ahead" : sign < 0 ? "Behind" : "Tied";
const metricLabel = (m, split) => m === "score" ? split.metric : `${measures[m][0]} · ${measures[m][1]}`;

function dashboard({passes, splits}) {
  const byId = new Map(passes.map(p => [p.id, p]));
  const query = new URLSearchParams(location.search);
  const latest = passes.at(-1);
  const total = passes.reduce((n, p) => n + p.fits, 0);
  const changed = passes.reduce((n, p) => n + p.changes.predictions, 0);
  $("summary").textContent = `${passes.length} passes on the same test sets. ${number(total - changed)} of ${number(total)} fits reproduced the original predictions.`;
  for (const p of passes) {
    $("pass").add(new Option(p.id, p.id));
    $("earlier").append(new Option(`TabRivet · ${p.id}`, p.id));
  }
  for (const s of splits) $("split").add(new Option(s.name, s.id));
  restore("pass", query.get("pass"), latest.id);
  restore("reference", query.get("vs"), "tree");
  restore("split", query.get("split"), "cover");
  restore("clock", query.get("clock"), query.get("metric") === "cpu" ? "cpu" : "fit");
  restore("filter", query.get("filter"), "all");
  let metric = Object.hasOwn(measures, query.get("metric")) ? query.get("metric") : "fit";
  let topic = Object.hasOwn(topics, query.get("topic")) ? query.get("topic") : "time";
  let view = query.get("view") === "bars" ? "bars" : "line";
  let order = "name", reverse = false;
  const current = () => byId.get($("pass").value);
  const reference = () => $("reference").value;
  const nativeLabel = () => byId.has(reference()) ? `TabRivet · ${current().id}` : "TabRivet";
  const refLabel = () => $("reference").selectedOptions[0].text;
  const columns = () => [$("clock").value, "train", "single", "batch", "serve", "score"];
  const selected = () => splits[$("split").selectedIndex];
  const fields = {pass: "pass", vs: "reference", split: "split", clock: "clock", filter: "filter"};

  function shareURL() {
    const url = new URL(location.href);
    url.pathname = url.pathname.replace(/\/index\.html$/, "/");
    url.search = "";
    for (const [key, id] of Object.entries(fields)) url.searchParams.set(key, $(id).value);
    for (const [key, value] of Object.entries({metric, view, topic})) url.searchParams.set(key, value);
    return url;
  }

  function updateAddress() {
    history.replaceState(null, "", shareURL());
    $("share").textContent = "Copy link";
  }

  function pickPass(id) {
    $("pass").value = id;
    render();
  }

  function timeline() {
    const p = current();
    const {labels, values, stack, unit} = topics[topic];
    const digits = topic === "time" ? 1 : topic === "text" ? 2 : 0;
    const total = row => row.every(v => v == null) ? null :
      stack ? row.reduce((a, b) => a + b) : Math.max(...row.filter(v => v != null));
    const ceiling = Math.max(1, ...passes.map(pass => total(values(pass))));
    choose("topics", "topic", topic);
    $("legend").replaceChildren(...labels.map((label, i) =>
      element("span", `${label} · ${number(values(p)[i], digits)} ${unit}`)));
    $("timeline").replaceChildren(...passes.map(pass => {
      const series = values(pass);
      const node = button(number(total(series), digits), pass === p, () => pickPass(pass.id));
      node.dataset.pass = pass.id;
      node.title = labels.map((s, i) => `${s}: ${number(series[i], digits)} ${unit}`).join(" · ");
      node.setAttribute("aria-label", `Pass ${pass.id}. ${node.title}`);
      const bars = element("span", undefined, stack ? "bars stack" : "bars");
      for (const value of series) {
        const bar = element("i");
        bar.style.height = `${100 * (value ?? 0) / ceiling}%`;
        bars.append(bar);
      }
      node.append(bars, element("b", pass.id));
      return node;
    }));
    const failures = p.retries ? ` Excludes ${p.retries} failed attempts (${number(p.seconds.failed / 60, 1)} min).` : " All finished on the first try.";
    const notes = {
      time: `${p.jobs} jobs on a shared machine · ${number(p.seconds.successful / 60, 1)} min of work.${failures} Setup and gaps excluded.`,
      flags: "Costs that rose past both review limits relative to the original study. An alternating replay checks whether the increase holds up.",
      higgs: `Input: ${p.layout ?? "unrecorded"}. Number above bars: larger value. The group includes the driver and reference engines. Pass 001 used a special allocator.`,
      jobs: "Highest group samples per successful job. The number above each group is the largest of the three, not their sum.",
      text: "Median peak RAM of three TabRivet training processes per dataset. The number above each pair is the larger peak. Each fit starts from encoded text.",
    };
    $("scope").textContent = notes[topic];
    $("passLabel").textContent = `Pass ${p.id} · ${new Date(p.date).toLocaleDateString("en-GB",
      {day: "numeric", month: "short", year: "numeric", timeZone: "UTC"})}`;
    $("source").href = `${repo}/commit/${p.revision}`;
    $("source").textContent = p.revision.slice(0, 7);
    $("source").title = `Source code tested in pass ${p.id}`;
    const [title, text, link, href] = findings[p.id] ?? ["Check the pass report",
      `${p.changes.predictions} changed prediction files across ${p.fits} fits.`, "History", `${cycles}/trends.md`];
    $("finding").textContent = title;
    $("explanation").textContent = text;
    $("evidence").textContent = `${link} ↗`;
    $("evidence").href = href;
    $("report").href = `${cycles}/${p.id}.md`;
    $("aggregate").href = `${cycles}/${p.id}.json`;
  }

  function pair(p, split) {
    const row = p.results[split.id];
    const a = row.native;
    const b = byId.has(reference()) ? byId.get(reference()).results[split.id].native : row[reference()];
    const lead = m => Math.sign(a[m] - b[m]) * (m === "score" && split.metric.endsWith("↑") ? 1 : -1);
    const ratio = metric === "score" || a[metric] == null || b[metric] == null ? null : b[metric] / a[metric];
    return {a, b, split, lead, ratio};
  }

  function metrics(rows) {
    $("comparisonNote").textContent = byId.has(reference()) ?
      `Compare pass ${current().id} with a fixed baseline (${reference()}). Ties don’t count. Host load can vary between runs.` :
      "Pick a measure to see where TabRivet scored better or cost less. Ties don’t count. CPU time starts at pass 004.";
    $("metrics").replaceChildren(...columns().map(m => {
      const n = rows.filter(r => r.lead(m) > 0).length;
      const b = button(measures[m][0], metric === m, () => {
        metric = m;
        render();
      });
      b.dataset.metric = m;
      b.setAttribute("aria-label", `${measures[m][0]}: ${n} of ${rows.length} splits`);
      const count = element("b", n);
      count.append(element("small", ` / ${rows.length}`));
      b.style.setProperty("--lead", `${100 * n / rows.length}%`);
      b.append(count, element("i"));
      return b;
    }));
    $("leadLabel").textContent = `${measures[metric][0]} leads by pass`;
    $("leads").replaceChildren(...passes.map(p => {
      const available = metric !== "cpu" || p.cpu;
      const n = available ? splits.filter(s => pair(p, s).lead(metric) > 0).length : null;
      const b = button(p.id, p === current(), () => pickPass(p.id));
      b.disabled = !available;
      b.dataset.pass = p.id;
      b.append(element("b", number(n)));
      b.setAttribute("aria-label", `Pass ${p.id}: ${available ? `${n} of ${rows.length} splits` : "unavailable"}`);
      return b;
    }));
  }

  function pickSplit(id, focus = false) {
    $("split").value = id;
    draw();
    list();
    updateAddress();
    if (focus) $("detail").focus();
  }

  function distribution(rows) {
    const scores = metric === "score";
    $("plotTitle").textContent = scores ? "Test results by metric" : `${measures[metric][0]} by rank`;
    $("views").hidden = $("ranked").hidden = $("quartiles").hidden = scores;
    $("quality").hidden = !scores;
    if (scores) {
      const n = sign => rows.filter(r => r.lead("score") === sign).length;
      $("plotNote").textContent = `TabRivet: ${n(1)} ahead (+), ${n(-1)} behind (−), ${n(0)} tied (=). Each square is one split. Select it to compare scores.`;
      const groups = new Map();
      for (const {split, lead} of rows) {
        if (!groups.has(split.metric)) {
          const row = element("div", undefined, "scoreGroup");
          row.append(element("span", split.metric));
          groups.set(split.metric, row);
        }
        const sign = lead("score");
        const b = button(["−", "=", "+"][sign + 1], selected() === split, () => pickSplit(split.id));
        b.className = color(sign);
        b.title = `${split.name} · ${split.metric}: ${outcome(sign)}`;
        b.setAttribute("aria-label", b.title);
        b.dataset.split = split.id;
        groups.get(split.metric).append(b);
      }
      $("quality").replaceChildren(...groups.values());
    } else {
      choose("views", "view", view);
      $("plotNote").textContent = `${refLabel()} ÷ ${nativeLabel()} · Above 1× favors ${nativeLabel()}. Pick a point or use the arrow keys.`;
      const ranked = rows.toSorted((a, b) => a.ratio - b.ratio);
      const qs = plot($("ranked"), ranked, selected().id, view, pickSplit);
      $("quartiles").replaceChildren(...["25th", "Median", "75th"].map((text, i) => element("span", `${text} ${qs[i]}`)));
    }
  }

  function historyBars(split) {
    const rows = passes.map(p => pair(p, split));
    const max = Math.max(...rows.flatMap(r => [r.a[metric], r.b[metric]]));
    $("unit").textContent = `${split.name} · ${metricLabel(metric, split)}`;
    $("versus").textContent = refLabel();
    $("history").replaceChildren(...rows.map(({a, b}, i) => {
      const pass = passes[i];
      const node = button(pass.id, pass === current(), () => pickPass(pass.id));
      node.dataset.pass = pass.id;
      node.disabled = a[metric] == null;
      node.setAttribute("aria-label", `Pass ${pass.id}: TabRivet ${format(metric, a[metric])}, ${refLabel()} ${format(metric, b[metric])}`);
      for (const v of [a[metric], b[metric]]) {
        const cell = element("span", format(metric, v));
        cell.style.setProperty("--length", `${max && v != null ? 100 * v / max : 0}%`);
        node.append(cell);
      }
      return node;
    }));
  }

  function detail({a, b, split, lead, ratio}) {
    const label = refLabel(), p = current();
    const name = metricLabel(metric, split);
    const result = metric === "score" ? `${outcome(lead(metric))} · ${format(metric, a[metric])} vs ${format(metric, b[metric])}` : ratioText(ratio);
    $("active").textContent = `${split.name} · ${result} · Inspect values →`;
    $("shape").textContent = `${split.split}. Fit / validation / test: ${split.rows.map(n => number(n)).join(" / ")} rows.`;
    const side = lead(metric);
    const best = side > 0 ? nativeLabel() : label;
    const lower = {fit: "trained faster", cpu: "used less CPU time", train: "used less RAM during training",
      single: "had lower single-row p95", batch: "had lower batch p95", serve: "used less RAM when serving", score: "scored better"};
    const summary = side === 0 ? "The values match" : `${best} ${lower[metric]}`;
    $("result").textContent = `${summary} on ${split.name}. ${name}: ${nativeLabel()} ${format(metric, a[metric])} vs ${label} ${format(metric, b[metric])}.`;
    $("native").textContent = nativeLabel();
    $("other").textContent = label;
    $("values").replaceChildren(...columns().map(m => {
      const tr = element("tr", undefined, m === metric ? "selected" : "");
      const th = element("th", metricLabel(m, split));
      th.scope = "row";
      tr.append(th, element("td", format(m, a[m])), element("td", format(m, b[m])));
      return tr;
    }));
    const counts = `${split.seeds.length === 1 ? "Seed" : "Seeds"}: ${split.seeds.join(", ")}.`;
    const linear = ["news", "imdb"].includes(split.id) ? "logistic regression" : "ridge";
    $("seeds").textContent = counts + " " + (reference() === "tree" ?
      `TabRivet beat XGBoost on test score for ${p.results[split.id].seedWins} of ${split.seeds.length} matching seeds.` :
      reference() === "linear" ? `The scikit-learn control is one ${linear} fit.` :
        "Both columns use the same native recipe. Separate passes can differ in host load.");
    $("probe").textContent = a.probe || b.probe ? "One ridge margin exceeded tolerance in the serving check. No class changed." : "";
    $("scores").href = `${cycles}/${p.id}.md#scores-latency-and-ram`;
    historyBars(split);
  }

  function draw() {
    const rows = splits.map(s => pair(current(), s));
    const focus = document.activeElement;
    distribution(rows);
    detail(rows[$("split").selectedIndex]);
    if (focus?.dataset.split) $("quality").querySelector(`[data-split="${selected().id}"]`).focus({preventScroll: true});
  }

  function list() {
    const q = $("search").value.trim().toLowerCase();
    const cols = columns();
    const accept = {
      all: () => true,
      lead: r => r.lead(metric) > 0,
      behind: r => r.lead(metric) < 0,
      sweep: r => cols.every(m => r.lead(m) > 0),
      trade: r => r.lead("score") > 0 && cols.some(m => r.lead(m) < 0),
    };
    const rows = splits.filter(s => `${s.name} ${s.metric}`.toLowerCase().includes(q))
      .map(s => pair(current(), s)).filter(accept[$("filter").value]);
    const value = r => order === "score" ? r.lead(order) : r.b[order] / r.a[order];
    rows.sort((a, b) => (reverse ? -1 : 1) * (order === "name" ?
      a.split.name.localeCompare(b.split.name, "en") : value(a) - value(b)));
    $("columns").replaceChildren(...["name", ...cols].map(m => {
      const th = element("th");
      th.scope = "col";
      const label = m === "name" ? "Dataset" : measures[m][0];
      const control = element("button", label + (order === m ? reverse ? " ↓" : " ↑" : ""));
      if (order === m) th.setAttribute("aria-sort", reverse ? "descending" : "ascending");
      control.onclick = () => {
        reverse = m === order ? !reverse : m !== "name";
        order = m;
        list();
        $("columns").children[["name", ...cols].indexOf(m)].firstElementChild.focus({preventScroll: true});
      };
      th.append(control);
      return th;
    }));
    $("rows").replaceChildren(...rows.map(r => {
      const tr = element("tr", undefined, r.split === selected() ? "selected" : "");
      const th = element("th");
      th.scope = "row";
      const pick = element("button", r.split.name);
      pick.onclick = () => pickSplit(r.split.id, true);
      th.append(pick);
      tr.append(th);
      for (const m of cols) {
        const sign = r.lead(m);
        const td = element("td", m === "score" ? outcome(sign) : ratioText(r.b[m] / r.a[m]), color(sign));
        td.title = `${metricLabel(m, r.split)}: ${format(m, r.a[m])} vs ${format(m, r.b[m])}`;
        tr.append(td);
      }
      return tr;
    }));
    $("count").textContent = `${rows.length} / ${splits.length}`;
    $("listNote").textContent = `Pass ${current().id} · ${refLabel()} ÷ ${nativeLabel()}. Above 1× favors ${nativeLabel()}. Outcome filter: ${measures[metric][0]}. Select a header to sort.`;
    $("empty").hidden = !!rows.length;
  }

  function render() {
    const focused = document.activeElement;
    const parent = focused?.parentElement?.id;
    const noCPU = !current().cpu || byId.get(reference())?.cpu === false;
    $("clock").disabled = noCPU;
    if (noCPU) $("clock").value = "fit";
    if (["fit", "cpu"].includes(metric)) metric = $("clock").value;
    if (["fit", "cpu"].includes(order)) order = $("clock").value;
    timeline();
    metrics(splits.map(s => pair(current(), s)));
    draw();
    list();
    updateAddress();
    if (parent === "metrics") $("metrics").querySelector(`[data-metric="${metric}"]`).focus({preventScroll: true});
    if (["history", "timeline", "leads"].includes(parent)) $(parent).querySelector(`[data-pass="${current().id}"]`).focus({preventScroll: true});
  }

  $("pass").onchange = $("reference").onchange = $("clock").onchange = render;
  $("split").onchange = () => pickSplit(selected().id);
  $("filter").onchange = () => { list(); updateAddress(); };
  $("search").oninput = list;
  $("empty").querySelector("button").onclick = () => {
    $("search").value = "";
    $("filter").value = "all";
    list();
    updateAddress();
    $("search").focus();
  };
  for (const b of $("topics").children) b.onclick = () => {
    topic = b.dataset.topic;
    timeline();
    updateAddress();
  };
  for (const b of $("views").children) b.onclick = () => {
    view = b.dataset.view;
    draw();
    updateAddress();
  };
  $("share").onclick = async () => {
    const url = shareURL();
    url.hash = "compare";
    try {
      await navigator.clipboard.writeText(url.href);
      $("share").textContent = "Link copied";
    } catch {
      window.prompt("Copy this comparison link", url.href);
    }
  };
  const csv = ["pass,revision,split,engine,metric,mean_score,fit_s,cpu_s,fit_mib,single_p95_us,batch64_p95_us,serve_mib,probe_outside_tolerance"];
  for (const p of passes) for (const s of splits) for (const e of ["native", "tree", "linear"]) {
    const r = p.results[s.id][e];
    csv.push([p.id, p.revision, s.name, {native: "TabRivet", tree: "XGBoost", linear: "scikit-learn"}[e],
      s.metric, r.score, r.fit, r.cpu, r.train, r.single, r.batch, r.serve, r.probe].join(","));
  }
  $("csv").href = URL.createObjectURL(new Blob([csv.join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"}));
  $("csv").hidden = $("status").hidden = true;
  $("dashboard").hidden = false;
  render();
  new ResizeObserver(() => { if (metric !== "score") draw(); }).observe($("ranked"));
  if (location.hash === "#method") $("method").open = true;
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}

document.querySelector('a[href="#method"]').onclick = () => { $("method").open = true; };
try {
  const response = await fetch("progress.json");
  if (!response.ok) throw Error(`HTTP ${response.status}`);
  dashboard(await response.json());
} catch (error) {
  $("dashboard").hidden = true;
  $("status").hidden = false;
  $("status").textContent = "Could not load the measurements. ";
  const link = element("a", "Read the findings and pass reports →");
  link.href = "../benchmark-progress.html";
  $("status").append(link);
  console.error(error);
}
