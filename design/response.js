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
    const caption = element("span", label);
    row.append(caption, track, value);
    plot.append(row);
    return (fraction, text, nextLabel, nextId) => {
      if (nextLabel !== undefined) caption.textContent = nextLabel;
      if (nextId !== undefined) fill.dataset.model = nextId;
      fill.style.width = (100 * fraction) + "%";
      value.textContent = text;
    };
  }
  // Both splits use one scale. Each fitted objective has its own unit and reference.
  function atlas(root, fits) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const recipe = choose("Dataset and recipe", fits.map(f => [f.config, `${f.title} · ${f.config.split("/")[1]}`]));
    const split = choose("Score on", [[0, "Validation"], [1, "Test"]]);
    recipe.value = "retail/ranking.yaml";
    split.value = "1";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const query = element("p", undefined, "tr-meaning");
    plot.append(heading, query);
    const base = bar(plot, "reference", ""), net = bar(plot, "TabRivet", "TabRivet");
    const reference = plot.querySelector(".tr-bar").firstChild;
    const result = element("p", undefined, "tr-meaning");
    const cost = element("div", undefined, "tr-atlas-cost");
    const train = element("p"), evaluate = element("p");
    cost.append(train, evaluate);
    const link = element("a");
    plot.append(result, cost, link);
    function draw() {
      const fit = fits[recipe.selectedIndex], row = fit.splits[split.selectedIndex];
      const max = fit.higher ? 1 : Math.max(...fit.splits.flatMap(s => [s.base, s.score]));
      const unit = fit.unit ? ` ${fit.unit}` : "";
      title.textContent = `${fit.metric} ${fit.higher ? "higher" : "lower"} is better`;
      count.textContent = `${number(row.rows)} ${row.with_gain == null ? "rows" : "candidate rows"} · ${number(row.missing)} missing inputs`;
      query.hidden = row.with_gain == null;
      const skipped = row.groups - row.with_gain;
      query.textContent = query.hidden ? "" :
        `${number(row.with_gain)} of ${number(row.groups)} queries count. ` +
        (skipped ? `${number(skipped)} have no positive grade.` : "Every list has a positive grade.");
      reference.textContent = fit.reference;
      base(row.base / max, number(row.base, fit.digits));
      net(row.score / max, number(row.score, fit.digits));
      const change = row.score - row.base;
      result.textContent = `TabRivet scored ${number(Math.abs(change), fit.digits)}${unit} ${change > 0 ? "above" : "below"} the reference. Both splits use a scale from 0 to ${number(max, fit.higher ? 0 : fit.digits)}${unit}.`;
      const peak = timing => `${number(timing.peak_rss_bytes / 1048576, 2)} MiB peak`;
      train.replaceChildren(`Train · ${number(fit.rows)} rows · ${fit.channels} channels`,
        element("strong", `${number(fit.training.wall_seconds, 3)} s · ${peak(fit.training)}`));
      evaluate.replaceChildren(`Evaluate · ${split.selectedOptions[0].text}`,
        element("strong", `${number(row.evaluate.wall_seconds * 1000, 2)} ms · ${peak(row.evaluate)}`));
      link.href = fit.href;
      link.textContent = `${fit.title}: split, settings and results →`;
    }
    draw();
    root.hidden = false;
  }
  function testRanges(plot, paired, names, digits, expanded = false) {
    const block = element("div", undefined, "tr-test-ranges");
    const heading = element("div", undefined, "tr-plot-heading");
    const title = expanded ? "RMSE saved by ramps" : "Score gap vs XGBoost";
    const winner = expanded ? "TabRivet ramps" : "TabRivet";
    heading.append(element("strong", title), element("span", `${number(paired.count)} ${paired.unit}`));
    block.append(heading, element("p", `The dot shows the observed gap. The line covers the middle 95% of ${number(paired.draws)} paired resamples. Positive favors ${winner}.`));
    const scale = Math.max(...Object.values(paired.gaps).flat().map(Math.abs)) || 1;
    const position = x => `${50 + 48 * x / scale}%`;
    const signed = x => (x > 0 ? "+" : "") + number(x, digits);
    for (const [key, [value, low, high]] of Object.entries(paired.gaps)) {
      const row = element("div", undefined, "tr-test-range");
      const caption = element("div");
      caption.append(element("strong", `${expanded ? "vs " : ""}${names[key]} ${signed(value)}`),
        element("span", `${signed(low)} to ${signed(high)}` + (low <= 0 && high >= 0 ? " · includes zero" : "")));
      const track = element("div");
      track.setAttribute("aria-hidden", "true");
      track.style.setProperty("--low", position(low));
      track.style.setProperty("--high", position(high));
      track.style.setProperty("--point", position(value));
      row.dataset.model = key;
      row.append(caption, track);
      block.append(row);
    }
    const axis = element("div", undefined, "tr-test-axis");
    axis.setAttribute("aria-hidden", "true");
    axis.append(element("span", expanded ? "← Other model" : "← XGBoost"), element("span", "0"),
      element("span", expanded ? "Ramps →" : "TabRivet →"));
    block.append(axis);
    plot.append(block);
  }
  function benchAtlas(root, tasks) {
    if (location.pathname.endsWith("/print.html")) return;
    const measures = [
      "Test score", "Accuracy ↑", "Log loss ↓", "Fit · seconds ↓", "Fit peak · MiB ↓",
      "Serve peak · MiB ↓", "Model · KiB ↓", "Load · µs ↓", "Cold call · µs ↓",
      ...[50, 95, 99].map(p => `Warm p${p} · µs ↓`),
    ];
    const { choose, plot } = panel(root, draw);
    const task = choose("Dataset and split", tasks.map(t => [
      t.name + (t.follow ? "-follow" : ""), t.label + (t.follow ? " · follow-up" : ""),
    ]));
    const measure = choose("Measure", measures.map((label, i) => [i, label]));
    const batch = choose("Warm request", [[1, "1 row"], [64, "64 rows"]]);
    const seed = choose("Training seed", [["all", "Summary"], [42, "42"], [7, "7"], [123, "123"]]);
    task.value = "cover";
    const colors = { native: "TabRivet", ramps: "Standalone", tree: "XGBoost", linear: "linear",
      "3.4.1": "direct", "3.2.0": "prior" };
    function draw() {
      const t = tasks[task.selectedIndex], runs = t.rows[0].values.length;
      seed.disabled = runs === 1;
      if (seed.disabled) seed.value = "all";
      for (const i of [1, 2]) {
        measure.options[i].disabled = t.rows[0].center[i] == null || measures[i] === t.metric;
      }
      if (measure.selectedOptions[0].disabled) measure.value = "0";
      const index = measure.selectedIndex, summary = seed.value === "all", score = index < 3;
      batch.disabled = index < 9;
      const col = batch.disabled ? index : index + batch.selectedIndex * 3;
      const metric = (index ? measures[index] : t.metric) +
        (batch.disabled ? "" : ` · ${batch.selectedOptions[0].text}`);
      const names = { native: "TabRivet", ramps: "TabRivet + ramps", tree: "XGBoost", linear: t.linear };
      const records = t.rows.map(r => {
        const values = summary ? r.center : r.values[r.values.length === 1 ? 0 : seed.selectedIndex - 1];
        return { ...r, value: values[col] };
      }).filter(r => r.value != null);
      const direct = records.some(r => r.engine === "3.4.1");
      if (direct) {
        names.tree = "XGB · DMatrix";
        names["3.4.1"] = "XGB 3.4.1 · in-place";
        names["3.2.0"] = "XGB 3.2.0 · in-place";
      }
      const max = metric.endsWith("↑") ? 1 : Math.max(...records.map(r => r.value));
      const digits = max >= 1000 ? 2 : score ? 5 : 3;
      const header = element("div", undefined, "tr-plot-heading");
      header.append(element("strong", metric), element("span", runs === 1 ? "One seed · 42" :
        summary ? (score ? "Mean · 3 seeds" : "Median · 3 processes") : `Seed ${seed.value}`));
      const widths = `${number(t.channels)} channels` + (t.ramps ? ` · ${number(t.ramps)} with ramps` : "");
      const split = t.sizes.map(n => number(n)).join(" / ") + (t.positives == null ? "" :
        ` · ${number(t.positives)} test positives (${number(100 * t.positives / t.sizes[2], 3)}%)`);
      plot.replaceChildren(header, element("p", `${t.split} · ${widths}`, "tr-meaning"),
        element("p", `Fit / validation / test: ${split}`));
      for (const r of records) {
        const text = number(r.value, digits) + (r.flagged && !score ? " †" : "");
        bar(plot, colors[r.engine], names[r.engine])(max ? r.value / max : 0, text);
      }
      const notes = [];
      if (t.follow) notes.push("Exploratory: these test scores were already known before the follow-up.");
      if (col === 0 && runs > 1 && summary) {
        if (t.paired) testRanges(plot, t.paired, names, digits);
        notes.push("Seed SD: " + records.filter(r => r.sd != null)
          .map(r => `${names[r.engine]} ${number(r.sd, digits)}`).join(" · ") + ".");
      }
      if (col === 2 && t.linear === "Ridge") notes.push("Ridge produces margins, so it has no log loss.");
      else notes.push(`${t.linear} is one scikit-learn fit, shared across seed views.`);
      if (!score) {
        if (col <= 4) notes.push(t.linear === "Logistic" ? "Each fit reads the same TF-IDF files." :
          "Native dense fits include CSV scans and checkpoints. Other fits read encoded inputs.");
        else if (col === 6) notes.push("Saved model only. Excludes shared feature extraction.");
        else if (direct) notes.push("Encoded inputs. XGB = XGBoost. The DMatrix path builds one per call. The in-place runs used the same trees under different host load. The linear model includes Python.");
        else notes.push("Encoded inputs. XGBoost builds a DMatrix per call. The linear model includes Python.");
        if (records.some(r => r.flagged)) notes.push("† One ridge margin exceeded tolerance; class unchanged.");
      }
      plot.append(element("p", notes.join(" "), "tr-size"));
    }
    draw();
    root.hidden = false;
  }
  function benchCombined(root, tasks) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const split = choose("Expanded split", Object.entries(tasks).map(([key, t]) => [key, t.label]));
    const measure = choose("Expanded measure", [
      ["rmse", "Test RMSE"], ["equal", "Equal-unit RMSE"], ["validation", "Validation RMSE"], ["mae", "Test MAE"],
      ["single", "1 row p95 · µs"], ["batch", "64 rows p95 · µs"], ["tail", "64 rows p99 · µs"],
      ["rss", "Serve peak · MiB"], ["fit", "Fit wall · s"], ["peak", "Fit peak · MiB"],
    ]);
    const seed = choose("Expanded seed", [["all", "Summary"], ...pairedSeeds]);
    const colors = { "TabRivet scalar": "Standalone", "TabRivet ramps": "TabRivet",
      "XGBoost 3.2.0": "prior", "XGBoost 3.4.1": "XGBoost" };
    split.value = "mixtures";
    function draw() {
      const t = tasks[split.value], key = measure.value, i = seed.selectedIndex;
      const score = ["rmse", "equal", "validation", "mae"].includes(key);
      const fit = ["fit", "peak"].includes(key);
      const digits = score ? (t.unit === "USD" ? 2 : 5) : 3;
      const label = i ? `Seed ${seed.value}` : score ? "Mean · 3 seeds" : "Median · 3 seeds";
      const title = measure.selectedOptions[0].text + (score ? ` · ${t.unit}` : "") + " ↓";
      const heading = element("div", undefined, "tr-plot-heading");
      heading.append(element("strong", title), element("span", label));
      plot.replaceChildren(heading);
      const max = Math.max(...Object.values(t.models).flatMap(row => row[key]));
      for (const [model, row] of Object.entries(t.models)) {
        const value = row[key][i];
        bar(plot, colors[model], model)(value / max, number(value, digits));
      }
      if (key === "rmse" && !i) {
        testRanges(plot, t.paired, { scalar: "TabRivet scalar", "3.2.0": "XGBoost 3.2.0", "3.4.1": "XGBoost 3.4.1" }, digits, true);
      }
      const note = key === "equal" ? `Each of ${number(t.paired.count)} ${t.paired.unit} counts equally, regardless of its share of the ${number(t.test)} test rows.` :
        score ? `${number(t.valid)} validation rows select the checkpoint. ${number(t.test)} rows measure test error.` :
        fit ? "Separate training runs under different loads. TabRivet includes CSV processing and checkpoints." :
          "Encoded validation rows. Median of eight worker orders per seed. XGBoost uses the in-place C API.";
      plot.append(element("p", `${note} ${t.scalar} scalar channels; ${t.ramps} with ramps.`, "tr-size"));
    }
    draw();
    root.hidden = false;
  }
  function benchQueue(root, { budget, positives, series, recipes, total }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const waiting = root.hasAttribute("data-bench-wait");
    const ramps = root.hasAttribute("data-bench-ramps");
    const inputs = recipes ? choose("Purchase inputs", Object.keys(recipes).map(k => [k, k])) : null;
    if (inputs) inputs.value = "Route";
    const orders = !root.hasAttribute("data-bench-ieee");
    const task = inputs ? "Cutoff" : ramps ? "Encoding" : waiting ? "Schedule" : orders ? "Delivery" : "Fraud";
    const measure = choose(`${task} comparison`, [
      ["hits", orders ? "Late orders found ↑" : "Frauds found ↑"],
      ["recall", "Recall at 1% ↑"], ["precision", "Precision at 1% ↑"],
      ["auc", "ROC-AUC ↑"], ["ap", "Average precision ↑"],
      ...(orders ? [["accuracy", "Accuracy ↑"], ["log_loss", "Log loss ↓"]] : []),
      ...(inputs ? [] : [
        ["single", "1 row p95 · µs ↓"], ["batch", "64 rows p95 · µs ↓"],
        ["tail", "64 rows p99 · µs ↓"], ["rss", "Serve peak · MiB ↓"],
      ]),
    ]);
    if (orders) measure.value = "ap";
    const seed = choose(`${task} model seed`, [["all", "Summary"], ...pairedSeeds]);
    function draw() {
      const metric = measure.value, index = seed.selectedIndex;
      const ratio = metric === "precision" || metric === "recall";
      const key = ratio ? "hits" : metric;
      const serving = ["single", "batch", "tail", "rss"].includes(key);
      const groups = inputs ? recipes[inputs.value] : series;
      const values = Object.values(groups).flatMap(group => Object.values(group).flatMap(r => r[key] || []));
      const scale = serving || (orders && key === "ap") ? Math.max(...values) :
        key !== "hits" ? 1 : metric === "recall" ? positives : budget;
      const label = index ? `Seed ${seed.value}` : serving ? "Median · 3 seeds" : "Mean · 3 seeds";
      const digits = serving ? 3 : key === "hits" ? (index ? 0 : 1) : 5;
      plot.replaceChildren();
      for (const [title, group] of Object.entries(groups)) {
        if (!Object.values(group).some(record => record[key])) continue;
        const heading = element("div", undefined, "tr-plot-heading");
        heading.append(element("strong", title), element("span", label));
        plot.append(heading);
        for (const [name, record] of Object.entries(group)) {
          if (!record[key]) continue;
          const value = record[key][record[key].length === 2 ? 0 : index];
          const text = ratio ? `${number(100 * value / scale, 2)}%` : number(value, digits);
          bar(plot, name, name)(value / scale, text);
        }
      }
      let note = "Ridge uses one fit per input set.";
      if (serving) {
        note = "Optimized Rust and in-place XGBoost. Medians of four processes per seed. Encoded inputs exclude history updates.";
        if (waiting) note += " Only the four-week models were timed together. The host was busy.";
        else if (ramps) note += " Only the ramp models were timed together.";
        else if (orders) note += " Only Route and Prior deliveries were timed together.";
      } else if (key === "hits") {
        note = `Review ${number(budget)} ${orders ? "orders" : "rows"}. Precision divides hits by ${number(budget)} reviews, recall by ${number(positives)} ${orders ? "late orders" : "frauds"}. ` + note;
      } else if (orders && key === "ap") {
        note = `Bars span 0 to ${number(scale, 5)} across all seeds. A constant score gives ${number(positives / total, 5)}. ` + note;
      } else if (key === "log_loss") {
        note = "Ridge returns margins, so it has no probability log loss.";
      } else if (key === "accuracy") {
        note = `Predicting every order on time gives ${number(1 - positives / total, 5)}. ` + note;
      }
      plot.append(element("p", note, "tr-size"));
    }
    draw();
    root.hidden = false;
  }
  function labelAudit(root, { windows }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const period = choose("Purchase window", [["fit", "Fit"], ["validation", "Validation"], ["test", "Test"]]);
    period.value = "validation";
    function draw() {
      const { visible, eventual, unobserved } = windows[period.value];
      const heading = element("div", undefined, "tr-plot-heading");
      heading.append(element("strong", "Share of labels visible"),
        element("span", period.value === "test" ? "No closing cutoff" : "Before the next window"));
      plot.replaceChildren(heading);
      const rate = (id, label, seen, total) => {
        const fraction = seen / total;
        bar(plot, id, label)(fraction, `${number(100 * fraction, 2)}%`);
        return `${number(seen)} of ${number(total)}`;
      };
      const onTime = rate("network", "On time", visible.rows - visible.positives, eventual.rows - eventual.positives);
      const late = rate("text", "Late", visible.positives, eventual.positives);
      plot.append(element("p", `Visible: ${onTime} on-time deliveries and ${late} late deliveries. ` +
        `${number(unobserved)} purchases had no label.`, "tr-size"));
    }
    draw();
    root.hidden = false;
  }
  function benchRefit(root, tasks) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const split = choose("Refit split", Object.entries(tasks).map(([key, t]) => [key, t.label]));
    const seed = choose("Refit seed", [["all", "Summary"], ...pairedSeeds]);
    const colors = { "XGBoost 3.2.0": "prior", "XGBoost 3.4.1": "XGBoost", "Ramps 64": "Standalone",
      "Ramps 32": "network", "scikit-learn": "linear" };
    const sum = xs => xs.reduce((a, b) => a + b, 0);
    split.value = "concrete";
    function draw() {
      const t = tasks[split.value];
      seed.disabled = t.rounds.length === 1;
      if (seed.disabled) seed.value = "all";
      const i = seed.selectedIndex - 1;
      const heading = element("div", undefined, "tr-plot-heading");
      const label = seed.disabled ? "One seed · 42" : i < 0 ? "Mean · 3 seeds" : `Seed ${seed.value}`;
      heading.append(element("strong", t.metric), element("span", label));
      plot.replaceChildren(heading);
      const classification = t.metric.endsWith("↑");
      const max = classification ? 1 : Math.max(...Object.values(t.scores).flat());
      for (const [name, series] of Object.entries(t.scores)) {
        const value = i < 0 ? sum(series) / series.length : series[series.length === 1 ? 0 : i];
        bar(plot, colors[name] || name, name)(value / max, number(value, max >= 1000 ? 2 : 5));
      }
      const rounds = i < 0 ? t.rounds : [t.rounds[i]];
      const count = i < 0 ? sum(t.changes) : t.changes[i];
      const field = classification ? "class decisions" : "predicted values";
      const note = `Retraining XGBoost changed ${number(count)} of ${number(t.rows * rounds.length)} ${field}. ` +
        `Selected rounds (3.2.0 → 3.4.1): ${rounds.map(pair => pair.join(" → ")).join(", ")}.`;
      plot.append(element("p", note, "tr-meaning"));
      const context = "One scikit-learn fit per split." +
        (t.scores["Ramps 32"] ? " Ramps 32 comes from the separate width study." : "");
      plot.append(element("p", context, "tr-size"));
    }
    draw();
    root.hidden = false;
  }
  function action(text, click) {
    const button = element("button", text);
    button.type = "button";
    button.addEventListener("click", click);
    return button;
  }
  function rangeControl(root, title, name, draw, options, jumps) {
    const count = element("b"), slider = element("input"), label = element("label", title + " ");
    Object.assign(slider, { type: "range", step: "1", ...options });
    slider.setAttribute("aria-label", `${title}: ${name}`);
    slider.addEventListener("input", draw);
    label.append(count, slider);
    const shortcuts = element("div", undefined, "tr-review-shortcuts");
    for (const [text, target] of jumps) {
      shortcuts.append(action(text, () => {
        slider.value = typeof target === "function" ? target() : target;
        draw();
      }));
    }
    root.querySelector(".tr-controls").append(label, shortcuts);
    return { slider, count };
  }
  // Bit i keeps word i. These small editors replay complete inputs encoded
  // by the lesson models; buttons don't add up individual feature effects.
  function wordEditor(root, label, restore, draw) {
    const controls = root.querySelector(".tr-controls");
    const switches = element("div", undefined, "tr-words");
    switches.setAttribute("role", "group");
    switches.setAttribute("aria-label", label);
    let mask, original;
    function set(bits) {
      mask = bits;
      Array.from(switches.children).forEach((b, i) => b.setAttribute("aria-pressed", Boolean(mask & (1 << i))));
      draw(mask);
    }
    controls.append(action("Clear words", () => set(0)), action(restore, () => set(original)), switches);
    return {
      load(words, bits = (1 << words.length) - 1) {
        original = bits;
        switches.replaceChildren(...words.map((word, i) => action(word, () => set(mask ^ (1 << i)))));
        set(original);
      },
      refresh() { draw(mask); },
    };
  }
  function headlines(root, { words, topics, states }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, () => editor.refresh());
    const model = choose("Reader", [["relu", "ReLU · 32 hidden units"], ["logistic", "Logistic regression"]]);
    const editor = wordEditor(root, "Words in this headline", "Restore story", draw);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(heading, meaning);
    const bars = topics.map(name => bar(plot, "network", name));
    const embedding = element("div", undefined, "tr-hidden-units");
    const units = states[0].hidden.map(() => element("span"));
    const max = Math.max(...states.flatMap(row => row.hidden));
    embedding.append(element("p", `Embedding · first 6 of 32 · bars from 0 to ${number(max, 2)}`), ...units);
    plot.append(embedding);
    function draw(mask) {
      const row = states[mask], scores = row[model.value];
      const order = scores.map((_, i) => i).sort((i, j) => scores[j] - scores[i]);
      const [first, next] = order;
      const active = words.filter((_, i) => mask & (1 << i));
      title.textContent = `First choice: ${topics[first]}`;
      count.textContent = `${active.length} of 12 words active`;
      meaning.textContent = (mask ? `${active.join(" · ")}. ` : "No known words. Only learned biases remain. ") +
        `Lead over ${topics[next]}: ${number((scores[first] - scores[next]) * 100, 2)} percentage points.`;
      bars.forEach((set, i) => set(scores[i], `${number(100 * scores[i], 2)}%`));
      embedding.hidden = model.value !== "relu";
      units.forEach((unit, i) => {
        unit.textContent = number(row.hidden[i], 3);
        unit.style.setProperty("--height", `${row.hidden[i] / max * 100}%`);
      });
    }
    editor.load(words, 7);
    root.hidden = false;
  }
  function reviews(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, load);
    const review = choose("Review", rows.map(({ words }, i) =>
      [i, words.length > 3 ? `${words[0]} … ${words.slice(-2).join(" ")}` : words.join(" ")]));
    const editor = wordEditor(root, "Words in this review", "Restore review", draw);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", "Probability of positive · 0–100%"));
    plot.append(heading);
    const bars = [bar(plot, "text", "Words"), bar(plot, "network", "Words + triples")];
    const note = element("p", undefined, "tr-meaning");
    const terms = element("p", undefined, "tr-terms");
    plot.append(note, terms);
    function load() { editor.load(rows[review.value].words); }
    function draw(mask) {
      const { words, features, probabilities } = rows[review.value];
      const keep = (_, i) => mask & (1 << i);
      const known = [...new Set(features.filter(keep).flat())];
      const triples = known.filter(s => s.startsWith("~"));
      const whole = known.filter(s => !s.startsWith("~"));
      title.textContent = words.filter(keep).join(" ") || "Empty review";
      bars.forEach((set, i) => {
        const [negative, positive] = probabilities[mask][i];
        set(positive, `${number(100 * positive, 2)}% · ${positive > negative ? "positive" : "negative"}`);
      });
      note.textContent = whole.length ? `Known words: ${whole.join(", ")}.` :
        "No known words. The words-only model uses its starting scores.";
      terms.replaceChildren(element("b", `${triples.length} known ${triples.length === 1 ? "triple" : "triples"}`),
        ...triples.map(t => element("code", t.slice(1))));
    }
    load();
    root.hidden = false;
  }
  // The loss entries are contributions per sentence in the whole split.
  // Use one upper bound across both encodings, all splits, models and seeds.
  function sentiment(root, { seeds, splits }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const split = choose("Reviews", [["target_test", "Yelp test"], ["source_test", "Familiar test"], ["validation", "Validation"]]);
    const model = choose("Model", [["logistic", "Logistic"], ["relu32", "ReLU 32"], ["trees", "XGBoost"]]);
    const seed = choose("Seed", seeds.map(s => [s, s]));
    const scale = choose("Bar length", [["loss", "Log loss ↓"], ["share", "Share of rows"]]);
    const maxLoss = Math.ceil(10 * Math.max(...Object.values(splits)
      .flatMap(data => Object.values(data).flatMap(fits => Object.values(fits).flatMap(row => row.loss))))) / 10;
    const guide = element("p", undefined, "tr-meaning");
    plot.append(guide);
    const blocks = [["words", "Words"], ["triples", "Words + triples"]].map(([key, label]) => {
      const heading = element("div", undefined, "tr-plot-heading");
      const total = element("span");
      heading.append(element("strong", label), total);
      plot.append(heading);
      const bars = [bar(plot, "match", "Correct"), bar(plot, "other", "Wrong · below 90%"),
        bar(plot, "text", "Wrong · 90% or more")];
      return { key, total, bars };
    });
    const change = element("p", undefined, "tr-meaning");
    plot.append(change);
    function draw() {
      const lossBars = scale.value === "loss";
      const sum = values => values.reduce((a, b) => a + b, 0);
      const results = blocks.map(({ key, total, bars }) => {
        const { counts, loss } = splits[split.value][`${key}/${model.value}`][seed.value];
        const rows = sum(counts), accuracy = counts[0] / rows, score = sum(loss);
        total.textContent = `Accuracy ↑ ${number(100 * accuracy, 2)}% · Log loss ↓ ${number(score, 5)}`;
        bars.forEach((set, i) => set(lossBars ? loss[i] / maxLoss : counts[i] / rows,
          `${number(counts[i])} ${counts[i] === 1 ? "row" : "rows"} · ${number(loss[i], 5)}`));
        return { rows, score, accuracy };
      });
      const [words, triples] = results;
      const range = lossBars ? `0–${number(maxLoss, 1)} nats` : "0–100% of rows";
      guide.textContent = `Bars: ${range}. Each line shows a count and its contribution to log loss across all ${number(words.rows)} sentences.`;
      const delta = (x, digits) => `${x > 0 ? "+" : ""}${number(x, digits)}`;
      change.textContent = `Adding triples: ${delta(100 * (triples.accuracy - words.accuracy), 2)} percentage points of accuracy, ` +
        `${delta(triples.score - words.score, 5)} log loss.`;
    }
    draw();
    root.hidden = false;
  }
  // Compare paired differences before sorting individual measurements.
  function bundles(root, cases) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const model = choose("Model", cases.map((c, i) => [i, c.name]));
    model.selectedIndex = cases.length - 1;
    const metric = choose("Measure", [["peak", "Peak RAM"], ["operation", "Operation"], ["wall", "Wall time"]]);
    const round = choose("Round", [[0, "Median"], ...Array.from({ length: 6 }, (_, i) => [i + 1, i + 1])]);
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const size = element("p", undefined, "tr-meaning");
    plot.append(heading, size);
    const bars = ["Save · before", "Save · after", "Load · before", "Load · after", "Inspect · CLI"]
      .map((name, i) => bar(plot, ["text", "network", "text", "network", "inspect"][i], name));
    const change = element("strong", undefined, "tr-size"), note = element("p");
    plot.append(change, note);
    function median(values) {
      const sorted = [...values].sort((a, b) => a - b);
      return (sorted[2] + sorted[3]) / 2;
    }
    function draw() {
      const c = cases[model.selectedIndex], r = round.selectedIndex, key = metric.value;
      const ram = key === "peak", unit = ram ? "MiB" : "ms";
      const rows = c.series.map(samples => samples.map(s => ram ? s.peak / 1048576 : s[key] * 1000));
      const max = Math.max(...rows.flat()), value = a => r ? a[r - 1] : median(a);
      title.textContent = `${metric.selectedOptions[0].text} (${unit})`;
      size.textContent = `${number(c.parameters)} parameters · ${number(c.bytes)} bytes on disk · ` +
        (r ? `round ${r}` : "median of six runs");
      bars.forEach((update, i) => update(value(rows[i]) / max, number(value(rows[i]), ram ? 2 : 3)));
      function delta(i) {
        const changes = rows[i + 1].map((v, j) => v - rows[i][j]);
        const diff = value(changes);
        return `${diff > 0 ? "+" : ""}${number(diff, ram ? 3 : 4)} ${unit}`;
      }
      change.textContent = `${r ? "After minus before" : "Median paired change"}: save ${delta(0)} · load ${delta(2)}.`;
      note.textContent = `All rounds for this model use a scale from 0 to ${number(max, 3)} ${unit}. ` +
        "Inspect checks the whole file and returns no predictor.";
    }
    draw();
    root.hidden = false;
  }
  // A window appears in one held-out fold under each policy. Keep the
  // loss scale fixed when switching people, models and training seeds.
  function folds(root, people) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const who = choose("Participant", people.map(p => [p.person, `Person ${p.person}`]));
    const model = choose("Model", [["TabRivet", "TabRivet"], ["XGBoost", "XGBoost"]]);
    const seed = choose("Training seed", [["mean", "Mean of 3"], [42, "42"], [7, "7"], [123, "123"]]);
    const metric = choose("Score", [[0, "Log loss ↓"], [1, "Accuracy ↑"], [2, "Macro F1 ↑"]]);
    who.value = "21";
    model.value = "XGBoost";
    const maxLoss = Math.ceil(10 * Math.max(...people.flatMap(p => Object.values(p.scores)
      .flatMap(m => Object.values(m).flatMap(s => Object.values(s).map(v => v[0])))))) / 10;
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", "Windows held out in each fold"));
    const table = element("table", undefined, "tr-fold-map");
    table.setAttribute("aria-label", "Held-out windows by split and fold number");
    const header = table.createTHead().insertRow();
    for (const name of ["Fold", "0", "1", "2", "3", "4"]) {
      const th = element("th", name);
      th.scope = "col";
      header.append(th);
    }
    const body = table.createTBody();
    const cells = ["Rows", "People"].map(name => {
      const row = body.insertRow(), th = element("th", name);
      th.scope = "row";
      row.append(th);
      return Array.from({ length: 5 }, () => row.insertCell());
    });
    const hint = element("p", undefined, "tr-meaning");
    plot.append(heading, table, hint);
    const bars = [bar(plot, "text", "Shuffled rows"), bar(plot, "network", "Whole people")];
    const delta = element("p", undefined, "tr-meaning");
    plot.append(delta);
    function draw() {
      const { person, counts, scores } = people[who.selectedIndex];
      const n = counts[0].reduce((a, b) => a + b, 0);
      title.textContent = `Person ${person} · ${number(n)} windows`;
      cells.forEach((row, i) => row.forEach((cell, j) => {
        const count = counts[i][j];
        cell.textContent = number(count);
        cell.style.setProperty("--share", `${100 * count / n}%`);
      }));
      const i = metric.selectedIndex, upper = i ? 1 : maxLoss;
      const label = ["Log loss ↓ lower is better", "Accuracy ↑ higher is better", "Macro F1 ↑ higher is better"][i];
      const range = ["0–" + number(maxLoss, 1) + " nats", "0–100%", "0–1"][i];
      hint.textContent = `Only fold ${counts[1].indexOf(n)} holds out this person completely. ${label}. Bars: ${range}.`;
      const values = ["rows", "people"].map(key => scores[model.value][key][seed.value][i]);
      const format = v => i === 1 ? number(100 * v, 2) : number(v, i === 0 ? 5 : 4);
      bars.forEach((set, j) => set(values[j] / upper, format(values[j]) + (i === 1 ? "%" : "")));
      const change = values[1] - values[0];
      delta.textContent = `Whole people minus shuffled rows: ${change > 0 ? "+" : ""}${format(change)} ` +
        ["log loss", "percentage points of accuracy", "macro F1"][i] + ".";
    }
    draw();
    root.hidden = false;
  }
  // Each section has the same denominator under both training policies.
  // Its contribution to the overall change depends on how we score visitors.
  function sections(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const current = choose("Fifth click", data.names.map((name, i) => [i, name]));
    const model = choose("Model", [["TabRivet", "TabRivet"], ["XGBoost", "XGBoost"]]);
    const split = choose("Score on", [["test", "Test"], ["validation", "Validation"]]);
    const seed = choose("Training seed", [["mean", "Mean of 3"], [42, "42"], [7, "7"], [123, "123"]]);
    current.value = "15";
    const max = Math.ceil(10 * Math.max(...data.fits.flatMap(f => [...f.test.loss, ...f.validation.loss]))) / 10;
    const context = element("p", undefined, "tr-meaning");
    plot.append(context);
    function pair(name, range) {
      const heading = element("div", undefined, "tr-plot-heading");
      heading.append(element("strong", name), element("span", range));
      plot.append(heading);
      const left = bar(plot, "text", "Train by visitor");
      const right = bar(plot, "network", "Train by section");
      const delta = element("p");
      plot.append(delta);
      return { left, right, delta };
    }
    const loss = pair("Log loss ↓", `Lower is better · 0–${number(max, 1)} nats`);
    const top = pair("Top three ↑", "Higher is better · 0–100%");
    const effect = element("strong", undefined, "tr-size");
    plot.append(effect);
    const signed = (v, digits) => `${v > 0 ? "+" : ""}${number(v, digits)}`;
    function draw() {
      const i = current.selectedIndex, rows = data[split.value], n = rows[i];
      const total = rows.reduce((a, b) => a + b);
      context.textContent = `${data.names[i]} · ${number(data.train[i])} training visitors. ` +
        `Weight per visitor: 1 → ${number(data.weights[i], 3)}. ` +
        `Scoring ${number(n)} of ${number(total)} ${split.value} visitors (${number(100 * n / total, 2)}%).`;
      function scores(policy) {
        const fits = data.fits.filter(f => f.engine === model.value && f.policy === policy &&
          (seed.value === "mean" || String(f.seed) === seed.value));
        const mean = field => fits.reduce((sum, f) => sum + f[split.value][field][i], 0) / fits.length;
        return [mean("loss"), 100 * mean("hits") / n];
      }
      const [a, p] = scores("visitor"), [b, q] = scores("section");
      loss.left(a / max, number(a, 5));
      loss.right(b / max, number(b, 5));
      top.left(p / 100, `${number(p, 2)}%`);
      top.right(q / 100, `${number(q, 2)}%`);
      loss.delta.textContent = `Change with section weights: ${signed(b - a, 5)} nats.`;
      top.delta.textContent = `Change with section weights: ${signed(q - p, 2)} percentage points.`;
      effect.textContent = `This section contributes ${signed((b - a) / rows.length, 6)} to the change in section loss ` +
        `and ${signed((b - a) * n / total, 6)} to the change in visitor loss.`;
    }
    draw();
    root.hidden = false;
  }
  const bucketEngines = [["TabRivet", "TabRivet"], ["XGBoost", "XGBoost"]];
  const pairedSeeds = [[42, "Seed 42"], [7, "Seed 7"], [123, "Seed 123"]];
  // Each example comes from the checked export, including exact class IDs.
  // The three scores and the score of the three predictions are different quantities.
  function ensemble(root, datasets) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", datasets.map((d, i) => [i, d.name]));
    const engine = choose("Model", datasets[0].methods.map((m, i) => [i, m.engine]));
    const split = choose("Split", [["validation", "Validation"], ["test", "Test"]]);
    const metric = choose("Measure", []);
    const example = choose("One row · compared with seed 42", [
      ["first", "First row"], ["best_change", "Largest drop in error"], ["worst_change", "Largest rise in error"],
    ]);
    const labels = [...pairedSeeds.map(([, name]) => name), "Mean"];
    const colors = ["original", "seed", "seed", "TabRivet"];
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    plot.append(heading);
    const fill = labels.map((label, i) => bar(plot, colors[i], label));
    const summary = element("p", undefined, "tr-meaning");
    const detail = element("div", undefined, "tr-plot-heading");
    const reading = element("strong"), actual = element("span");
    detail.append(reading, actual);
    plot.append(summary, detail);
    const rowBars = labels.map((label, i) => bar(plot, colors[i], label));
    const story = element("p", undefined, "tr-meaning");
    plot.append(story);
    let previous;
    function draw() {
      const task = datasets[data.selectedIndex];
      if (previous !== task) {
        const key = metric.value;
        metric.replaceChildren(...task.metrics.map(([id, name]) => new Option(name, id)));
        if (task.metrics.some(([id]) => id === key)) metric.value = key;
        previous = task;
      }
      const method = task.methods[engine.selectedIndex], result = method[split.value];
      const { rows, mean, repeated } = result;
      const key = metric.value, name = metric.selectedOptions[0].text;
      const higher = name.includes("↑"), regression = task.metrics[0][0] === "rmse";
      const unit = regression ? " dB" : "";
      const values = s => [...s.members, s.mean].map(v => v[key]);
      const max = higher ? 1 : Math.max(...task.methods.flatMap(m => [...values(m.validation), ...values(m.test)]));
      title.textContent = `${name} ${higher ? "higher" : "lower"} is better`;
      count.textContent = `${number(rows.lower + rows.tie + rows.higher)} rows · scale 0–${number(max, higher ? 0 : 6)}${unit}`;
      values(result).forEach((v, i) => fill[i](v / max, number(v, 6) + unit));
      const primary = task.metrics[0][0], metricName = regression ? "RMSE" : "log loss";
      const choice = split.value === "validation" ? method.selected : method.recommend;
      const action = split.value === "validation" ? "Validation choice" : "After both checks";
      summary.textContent = (repeated ? "All three prediction files are identical. Averaging gives the same answers." :
        `Average ${metricName} of three fits: ${number(result.mean_member_loss, 6)}${unit}. ` +
        `${regression ? "RMSE" : "Log loss"} of their mean prediction: ${number(mean[primary], 6)}${unit} ` +
        `(${result.change > 0 ? "+" : ""}${number(result.change, 2)}% vs seed 42).`) +
        ` This split ${result.passes ? "passes" : "misses"} the rule. ${action}: ${choice ? "mean" : "seed 42"}.`;
      example.disabled = repeated;
      if (repeated) example.value = "first";
      const row = rows[example.value];
      const points = [...row.members, row.mean];
      const losses = points.map(p => regression ? Math.abs(p[0] - row.actual) :
        -Math.log(Math.max(Number.EPSILON, p[row.actual + 1] / p.slice(1).reduce((a, b) => a + b, 0))));
      const scale = Math.max(...losses);
      const error = regression ? "absolute error" : "log loss";
      reading.textContent = `Row ${number(row.row)} · ${error} ↓`;
      actual.textContent = regression ? `Measured ${number(row.actual, 3)} dB` :
        `True ${task.name === "Digits" ? "digit" : "class"} ${row.actual}`;
      losses.forEach((v, i) => {
        const estimate = points[i][0];
        const label = regression ? `${labels[i]} · ${number(estimate, 3)}` : `${labels[i]} → ${estimate}`;
        const text = v > 0 && v < 0.000001 ? v.toExponential(2) : number(v, regression ? 3 : 6);
        rowBars[i](scale ? v / scale : 0, text + unit, label);
      });
      const chance = p => {
        const v = p[row.actual + 1];
        if (v > 0 && v < 0.000001) return v.toExponential(3);
        return v < 1 && v > 0.999999 ? `1 − ${(1 - v).toExponential(3)}` : number(v, 6);
      };
      const prefix = regression ? "Each prediction is on the left in dB. The bar shows how far it missed. " :
        `Probability of class ${row.actual} in seed order: ${row.members.map(chance).join(", ")}. Mean: ${chance(row.mean)}. `;
      story.textContent = prefix + `Across this split, the mean had lower ${error} on ${number(rows.lower)} rows, the same on ${number(rows.tie)} and higher on ${number(rows.higher)}.`;
    }
    draw();
    root.hidden = false;
  }
  const ensembleNames = ["Single", "Separate", "Shared"];
  function sharedChoices(root, datasets) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const { choose, plot } = panel(root, draw);
    const task = choose("Dataset", datasets.map((d, i) => [i, d.name]));
    const pair = choose("Compare", [["H_vs_I", "Separate → Shared"],
      ["H_vs_S", "Single → Shared"], ["I_vs_S", "Single → Separate"]]);
    const split = choose("Split", [["validation", "Validation"], ["test", "Test"]]);
    const measure = choose("Measure", [[0, "First loss"], [1, "Second loss"], [2, "File bytes"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), rule = element("p", undefined, "tr-meaning");
    heading.append(title, element("span", "↓ Lower is better"));
    plot.append(heading, rule);
    const before = bar(plot, "", ""), after = bar(plot, "", "");
    const result = element("strong", undefined, "tr-size"), detail = element("p");
    plot.append(result, detail);
    function draw() {
      const d = datasets[task.selectedIndex], key = pair.value, k = measure.selectedIndex;
      const [a, b] = [[1, 2], [0, 2], [0, 1]][pair.selectedIndex];
      const state = d[split.value], p = state.comparisons[key];
      const storage = key === "H_vs_I", size = k === 2, digits = size ? 0 : 6;
      const values = s => size ? d.bytes : s.metrics.map(row => row[k]);
      const x = values(state)[a], y = values(state)[b];
      const limit = size ? Math.floor(3 * x / 5) : x * (storage ? 1.01 : k ? 1 : 0.99);
      const max = Math.max(...[d.validation, d.test].flatMap(s => [values(s)[a], values(s)[b]]));
      title.textContent = size ? "Deployed bytes" : d.metrics[k];
      rule.textContent = size && !storage ? "File size does not decide a quality comparison with Single."
        : `${ensembleNames[b]} must be at or below ${number(limit, digits)}. ` +
          (size ? "Save at least 40% of the bytes." : storage ? "Allow a 1% increase."
            : k ? "The second loss cannot rise." : "Improve the first loss by at least 1%.");
      before(x / max, number(x, digits), ensembleNames[a], ensembleNames[a]);
      after(y / max, number(y, digits), ensembleNames[b], ensembleNames[b]);
      const change = 100 * (y - x) / x;
      const verdict = size && !storage ? "For context" : y <= limit ? "Pass" : "Miss";
      result.textContent = `${verdict} · ${change > 0 ? "+" : ""}${number(change, 2)}% · ` +
        `All checks on ${split.value}: ${p.passes ? "pass" : "miss"}.`;
      const r = p.rows;
      detail.textContent = `${number(state.rows)} rows: ${number(r.lower)} lower, ${number(r.equal)} equal, ` +
        `${number(r.higher)} higher ${d.name === "Airfoil" ? "absolute error" : "true-class log loss"}. ` +
        `Selected on validation: ${d.selected[key] ? "yes" : "no"}. ` +
        (split.value === "test" ? `Passes on both splits: ${d.recommended[key] ? "yes" : "no"}.`
          : "Switch to Test to check the locked choice.");
    }
    draw();
    root.hidden = false;
  }
  function ensembleCost(root, datasets) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", datasets.map((d, i) => [i, d.name]));
    const size = choose("Validation rows", [[0, "Original"], [1, "Repeat ×32"]]);
    const metric = choose("Measure", [["wall_ms", "Wall time"], ["predict_ms", "Prediction"], ["load_ms", "Initial load"], ["peak_mib", "Peak RAM"]]);
    data.value = "2";
    size.value = "1";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    plot.append(heading);
    const fill = ["Single", "Resident", "Stream"].map((label, i) => bar(plot, ["original", "TabRivet", "stream"][i], label));
    const summary = element("p", undefined, "tr-meaning");
    const note = element("p");
    plot.append(summary, note);
    function draw() {
      const task = datasets[data.selectedIndex], work = task.workloads[size.selectedIndex];
      const key = metric.value, ram = key === "peak_mib", unit = ram ? "MiB" : "ms";
      const max = Math.max(...work.values.map(v => v[key]));
      title.textContent = `${metric.selectedOptions[0].text} ↓ lower is better`;
      count.textContent = `${number(work.rows)} rows · ${number(Math.ceil(work.rows / 512))} batches · six rounds`;
      work.values.forEach((v, i) => fill[i](v[key] / max, `${number(v[key], 3)} ${unit}`));
      const delta = v => `${v[key] > 0 ? "+" : ""}${number(v[key], 3)} ${unit}`;
      const [resident, stream, reload] = work.changes.map(delta);
      summary.textContent = `Paired change from Single: Resident ${resident}, Stream ${stream}. Stream minus Resident: ${reload}.`;
      note.textContent = ram ? `Median peak bytes in chart order: ${work.values.map(v => number(v.peak_bytes)).join(" · ")}.` :
        `Stream reopened a file ${3 * Math.ceil(work.rows / 512)} times after initial verification. Reloads count toward prediction and wall time.`;
    }
    draw();
    root.hidden = false;
  }
  // Use the fitted f64 knots, with the same two f32 boundaries as a raw row.
  // The slider advances by example, not by physical distance.
  function ramps(root, knots) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const examples = [
      ["Frequency (Hz)", 500, [100, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
        2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000, 40000]],
      ["Shell weight", .25, [0, .0035, .05, .1, .125, .15, .2, .25, .3, .35, .4, .5, .75, 1, 1.005, 1.1]],
      ["Age (years)", 45, [17, 18, 22, 27, 31, 33, 36, 40, 42, 45, 49, 53, 58, 61, 65, 75]],
    ];
    const feature = choose("Input", examples.map(([label], i) => [i, label]));
    const design = choose("Intervals", [["ramp5", "Five"], ["ramp9", "Nine"]]);
    const reading = choose("Example", []);
    const track = element("label", "Step through the examples");
    const slider = element("input");
    slider.type = "range";
    slider.min = 0;
    slider.addEventListener("input", () => {
      reading.selectedIndex = +slider.value;
      draw();
    });
    track.append(slider);
    root.insertBefore(track, plot);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), flag = element("span");
    heading.append(title, flag);
    const explanation = element("p", undefined, "tr-meaning");
    plot.append(heading, explanation);
    const channels = Array.from({length: 9}, () => bar(plot, "network", ""));
    const bars = plot.querySelectorAll(".tr-bar");
    const result = element("strong", undefined, "tr-size");
    plot.append(result);
    let previous;
    function draw() {
      const i = feature.selectedIndex, [, start, values] = examples[i];
      const unit = [" Hz", "", " years"][i];
      const format = x => number(x, i === 1 ? 4 : Number.isInteger(x) ? 0 : 2);
      if (previous !== i) {
        previous = i;
        reading.replaceChildren(...values.map(x => new Option(format(x) + unit, x)), new Option("Missing", ""));
        reading.value = String(start);
        slider.max = values.length;
      }
      slider.value = reading.selectedIndex;
      const label = reading.selectedOptions[0].text;
      slider.setAttribute("aria-valuetext", label);
      const edges = knots[i][design.value], missing = reading.value === "";
      const x = Math.fround(+reading.value);
      const encoded = edges.slice(1).map((b, j) => {
        const a = edges[j];
        return missing ? 0 : Math.fround(Math.min(1, Math.max(0, (x - a) / (b - a))));
      });
      title.textContent = `${knots[i].name} · ${label}`;
      flag.textContent = `Missing flag: ${+missing}`;
      const partial = encoded.findIndex(v => v > 0 && v < 1);
      const full = encoded.filter(v => v === 1).length;
      explanation.textContent = missing ? "All ramps are empty. The flag distinguishes this from a low value." :
        x <= edges[0] ? "At or below the training minimum, every ramp is empty." :
        x >= edges.at(-1) ? "At or above the training maximum, every ramp is full." :
        partial < 0 ? `Exactly on a knot. The first ${full} of ${encoded.length} ramps are full.` :
        `Ramp ${partial + 1} is ${number(100 * encoded[partial], 2)}% full. ` +
        `The other ramps are either full (${full}) or empty (${encoded.length - full - 1}).`;
      channels.forEach((update, j) => {
        bars[j].hidden = j >= encoded.length;
        if (!bars[j].hidden) update(encoded[j], number(encoded[j], 6), `${format(edges[j])}–${format(edges[j + 1])}`);
      });
      result.textContent = `${encoded.length} values on a 0–1 scale. The flag follows the value channels.`;
    }
    draw();
    root.hidden = false;
  }
  function collision(root, examples) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const width = choose("Inputs", [[0, "Base"], [256, "Hash 256"], [1024, "Hash 1,024"]]);
    const model = choose("Learner", bucketEngines);
    const seed = choose("Training run", pairedSeeds);
    width.value = "256";
    const heading = element("div", undefined, "tr-plot-heading");
    heading.append(element("strong", "Chance of buying again"), element("span", "Validation · 0–100%"));
    const story = element("p", undefined, "tr-meaning");
    plot.append(heading, story);
    const items = [bar(plot, "network", "Harmonica"), bar(plot, "text", "Bunting")];
    const result = element("strong", undefined, "tr-size");
    plot.append(result);
    function draw() {
      const row = examples.find(r => r.buckets === +width.value && r.engine === model.value);
      const pair = row.p[seed.selectedIndex];
      story.textContent = {
        0: "The model sees the same two numbers for each product. There is no key.",
        256: "Both keys go to bucket 159. The two rows still look identical.",
        1024: "The harmonica goes to bucket 415 and the bunting to 671. The model can tell them apart.",
      }[width.value];
      pair.forEach((p, i) => items[i](p, `${number(p * 100, 4)}%`));
      const gap = (pair[0] - pair[1]) * 100;
      result.textContent = (gap === 0 ? "The scores tie." :
        `${gap > 0 ? "Harmonica" : "Bunting"} leads by ${number(Math.abs(gap), 4)} percentage points.`) +
        " Shopper 203 bought only the harmonica again.";
    }
    draw();
    root.hidden = false;
  }
  // A fit is paired by seed. A serving measurement is paired by round,
  // always on the first seed's checkpoint. Share both rules across studies.
  function pairedFits(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const ranking = root.hasAttribute("data-rank-weighting");
    const dataset = data.datasets && choose("Dataset", data.datasets.map(d => [d.key, d.name]));
    const classification = [
      ["log_loss", "Log loss ↓", "nats", 6],
      ["average_precision", "Average precision ↑", "", 6],
      ["roc_auc", "ROC AUC ↑", "", 6],
      ["brier_score", "Brier score ↓", "", 6],
    ];
    const rankScores = [
      ["ndcg", "NDCG@10 ↑", "", 6],
      ["mrr", "MRR@10 ↑", "", 6],
      ["hit_rate", "Hit rate@10 ↑", "", 6],
    ];
    function scoresFor(key) {
      if (ranking) return rankScores;
      if (key !== "airfoil" && key !== "abalone") return classification;
      const unit = key === "airfoil" ? "dB" : "rings";
      const scores = [["rmse", "RMSE ↓", unit, 6], ["mae", "MAE ↓", unit, 6]];
      if (key === "airfoil") scores.push(["sweep_rmse", "Sweep RMSE ↓", unit, 6]);
      return scores;
    }
    const splits = ranking ? ["Test", "Validation", "Reversed"] : ["Test", "Validation"];
    const ramDigits = ranking || dataset ? 3 : 2;
    const costs = [
      ["fit", "Fit time ↓", "ms", 2], ["fit_peak", "Fit peak RAM ↓", "MiB", ramDigits],
      ["export", "Test export time ↓", "ms", 2], ["export_peak", "Export peak RAM ↓", "MiB", ramDigits],
      ["model", "Model size ↓", "bytes", 0],
      ...[50, 95, 99].map(p => [`p${p}`, `Warm p${p} ↓`, "µs", 3, "requests"]),
      ["rate", "Warm calls/s ↑", "calls/s", 0, "requests"],
      ["peak", "Serving peak RAM ↓", "MiB", ramDigits, "requests"],
    ];
    const metric = choose("Measure", []);
    const model = ranking ? choose("Dataset", [...new Set(data.rows.map(r => r.dataset))].map(d => [d, d])) :
      choose("Learner", bucketEngines);
    const sample = choose("Show", [["all", "Mean of 3"], ...pairedSeeds]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), direction = element("span");
    heading.append(title, direction);
    const context = element("p", undefined, "tr-meaning");
    plot.append(heading, context);
    const bars = dataset ? ["text", "manual", "network", "manual", "network"].map(id => bar(plot, id, "")) :
      ranking ? ["Uniform", "Swap", "XGBoost"].map((label, i) =>
      bar(plot, ["network", "swap", "XGBoost"][i], label)) :
      ["Base", "Hash 256", "Hash 1,024", "Manual 256", "Manual 1,024"]
        .map((label, i) => bar(plot, i === 0 ? "text" : i < 3 ? "network" : "manual", label));
    const lines = plot.querySelectorAll(".tr-bar");
    const delta = element("strong", undefined, "tr-size");
    const bytes = element("p");
    plot.append(delta, bytes);
    let active, measures;
    function draw() {
      const source = dataset ? data.datasets[dataset.selectedIndex] : data;
      const { choices, rows } = source;
      if (source !== active) {
        const prior = measures?.[metric.selectedIndex];
        const scores = scoresFor(source.key);
        measures = [
          ...splits.flatMap(split => scores.map(([field, name, unit, digits]) =>
            [field, `${split} · ${name}`, unit, digits, split.toLowerCase()])),
          ...costs,
        ];
        metric.replaceChildren(...measures.map((m, i) => new Option(m[1], i)));
        const same = measures.findIndex(m => m[1] === prior?.[1]);
        metric.selectedIndex = same >= 0 ? same : prior?.[4] === "validation" ? scores.length : 0;
        active = source;
      }
      const [field, name, unit, digits, group] = measures[metric.selectedIndex];
      const serving = group === "requests", quality = group && !serving;
      const ram = unit === "MiB", divisor = ram ? 1048576 : 1;
      const selected = choices[model.value];
      sample.options[0].text = quality ? "Mean of 3" : "Median of 3";
      pairedSeeds.forEach(([, text], i) => {
        sample.options[i + 1].text = serving ? `Round ${i + 1}` : text;
      });
      const take = values => {
        if (sample.selectedIndex) return values[sample.selectedIndex - 1];
        return quality ? values.reduce((a, b) => a + b) / values.length : [...values].sort((a, b) => a - b)[1];
      };
      const fits = rows.filter(r => ranking ? r.dataset === model.value :
        r.engine === model.value && !(quality && r.manual));
      const values = fits.map(r => group ? r[group].map(x => x[field]) : r[field]);
      // Fix the zero-based scale across all seeds or rounds for this metric.
      const max = ranking && quality ? 1 : Math.max(...values.flat());
      const display = n => `${number(n / divisor, digits)}${unit ? ` ${unit}` : ""}`;
      title.textContent = name;
      direction.textContent = `${name.endsWith("↑") ? "Higher" : "Lower"} is better · 0–${display(max)}`;
      if (ranking) {
        context.textContent = serving ? "One complete encoded query · seed 42 · 4,096 calls per process." :
          group === "reversed" ? "Test queries. Only exact score ties change order; later rows go first." :
          quality ? "Each query with a positive grade counts equally. Earlier rows win exact ties." :
          "TabRivet reads CSV. XGBoost starts from encoded files. Fit time includes early stopping.";
      } else if (dataset) {
        context.textContent = serving ? "One encoded row · seed 42 · 16,384 timed calls per process." :
          quality ? `${number(source[group])} ${group} rows. ` +
            (model.value === "TabRivet" ? "Pads keep one scalar and match the ramp model’s width." :
              "The tree fits used the same encoded inputs as TabRivet.") :
          model.value === "TabRivet" ? "CSV inputs. Fit time includes early stopping and checkpoints." :
          "Prepared matrices. Time excludes encoding the CSV.";
      } else {
        context.textContent = serving ? "One encoded row per request · seed 42 · 16,384 timed calls per process." :
        quality ? `${group === "test" ? "37,060 test" : "30,946 validation"} pairs. The two manual controls match the corresponding hashed predictions.` :
        model.value === "TabRivet" ? "Native CSV workers. Manual starts with bucket names already written to disk." :
        "Tree workers start with prepared dense matrices. Preparation is excluded.";
      }
      const shown = values.map(take);
      bars.forEach((update, i) => {
        lines[i].hidden = i >= shown.length;
        if (!lines[i].hidden) {
          update(shown[i] / max, number(shown[i] / divisor, digits), dataset ? fits[i].name : undefined);
          if (dataset) lines[i].querySelector(".tr-track span").dataset.model =
            i === 0 ? "text" : fits[i].name.startsWith("Pad") ? "manual" : "network";
        }
      });
      const which = sample.selectedIndex ? "Change" : quality ? "Mean change" : "Median paired change";
      function difference(index, base = 0) {
        const change = take(values[index].map((x, i) => x - values[base][i]));
        return `${change > 0 ? "+" : ""}${display(change)}`;
      }
      if (dataset) {
        const changes = fits.flatMap((f, i) => f.name.startsWith("Ramp") ?
          [`${f.name}: ${difference(i)}` + (model.value === "TabRivet" ? ` (${difference(i, i - 1)} vs pad)` : "")] : []);
        delta.textContent = `Validation chose ${selected}. ${which} from Scalar · ${changes.join(" · ")}.`;
      } else {
        const index = ranking ? 1 : fits.findIndex(f => f.buckets === selected && !f.manual);
        const choice = ranking ? `${selected}. ${which}, Swap − Uniform` : `Hash ${number(selected)}. ${which} from Base`;
        delta.textContent = `Validation chose ${choice}: ${difference(index)}.`;
      }
      bytes.hidden = !ram;
      bytes.textContent = ram ? `Peak bytes in bar order: ${shown.map(v => number(v)).join(" · ")}.` : "";
    }
    draw();
    root.hidden = false;
  }
  // Measure before replacing the list so that a moving item keeps its
  // identity. Newly visible items and entirely different queries don't move.
  function reorder(list, rows, sameQuery) {
    const move = sameQuery && matchMedia("(prefers-reduced-motion: no-preference)").matches;
    const offsets = new Map();
    if (move) for (const row of list.children) offsets.set(row.dataset.item, row.offsetTop);
    list.replaceChildren(...rows);
    if (move) for (const row of list.children) {
      const y = offsets.get(row.dataset.item);
      if (y !== undefined && y !== row.offsetTop) {
        row.animate([{transform: `translateY(${y - row.offsetTop}px)`}, {transform: "none"}],
          {duration: 260, easing: "ease-out"});
      }
    }
  }
  function bookmarks(root, source) {
    if (location.pathname.endsWith("/print.html")) return;
    // The five fixed titles in the lesson CSV have no quoting or commas.
    const books = source.trim().split("\n").slice(1).map(row => {
      const [, title, grade] = row.split(",");
      return { title, grade: Number(grade) };
    });
    const matches = books.filter(b => b.grade > 0);
    const { choose, plot } = panel(root, draw);
    const first = choose("First book", matches.map(b => [b.title, b.title]));
    const second = choose("Second match", [2, 3, 4, 5].map(i => [i, `Rank ${i}`]));
    const length = choose("Show", [1, 3, 5].map(i => [i, `Top ${i}`]));
    second.value = length.value = "5";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scores = element("span");
    heading.append(title, scores);
    const formula = element("p", undefined, "tr-meaning");
    const list = element("ol", undefined, "tr-order");
    list.setAttribute("aria-label", "Book order and precision at each match");
    plot.append(heading, formula, list);
    function draw() {
      const k = Number(length.value);
      const order = books.filter(b => b.grade === 0);
      order.unshift(matches[first.selectedIndex]);
      order.splice(Number(second.value) - 1, 0, matches[1 - first.selectedIndex]);
      const terms = [];
      let credit = 0;
      const rows = order.map(({title, grade}, i) => {
        const shown = i < k, hit = shown && grade > 0;
        if (hit) {
          terms.push(`${terms.length + 1}/${i + 1}`);
          credit += terms.length / (i + 1);
        }
        const row = element("li"), book = element("span", title);
        row.dataset.item = title;
        row.dataset.hit = hit;
        book.append(element("small", `Grade ${grade}`));
        row.append(element("b", `${i + 1}.`), book,
          element("span", !shown ? `Outside ${k}` : hit ? `Precision ${terms.at(-1)}` : "No match"));
        return row;
      });
      const gain = items => items.slice(0, k).reduce((sum, b, i) =>
        sum + (2 ** b.grade - 1) / Math.log2(i + 2), 0);
      const divisor = Math.min(k, matches.length);
      const ap = number(credit / divisor, 4);
      title.textContent = `AP@${k} ↑ ${ap}`;
      scores.textContent = `Reciprocal rank ↑ 1 · NDCG@${k} ↑ ${number(gain(order) / gain(matches), 4)}`;
      formula.textContent = `(${terms.join(" + ")}) ÷ ${divisor} = ${ap}. ${terms.length} of ${matches.length} matches shown.`;
      reorder(list, rows, true);
    }
    draw();
    root.hidden = false;
  }
  function rankMap(root, { rows, seeds }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const datasets = [...new Set(rows.map(r => r.dataset))];
    const dataset = choose("Dataset", datasets.map(d => [d, d]));
    const split = choose("Split", [["test", "Test"], ["validation", "Validation"]]);
    const seed = choose("Show", [["mean", "Mean"], ...seeds.map(s => [s, `Seed ${s}`])]);
    const metrics = [
      ["map", "MAP", "Precision at each match, with credit for finding several matches early."],
      ["mrr", "MRR", "Reciprocal rank of the first match. Later matches add no credit."],
      ["ndcg", "NDCG", "Higher grades earn more credit, especially near the top."],
      ["hit_rate", "Hit rate", "Share of eligible queries with at least one match."],
      ["precision", "Precision", "Average fraction of returned items that matched."],
      ["recall", "Recall", "Average fraction of all relevant items found."],
    ];
    const metric = choose("Metric ↑", metrics);
    const cutoff = choose("List length", rows[0].stable.map(p => [p.k, `Top ${p.k}`]));
    const order = choose("Exact ties", [["stable", "Earlier first"], ["reversed", "Later first"]]);
    dataset.value = "Restaurants";
    cutoff.value = "10";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(heading, meaning);
    const bars = ["TabRivet", "swap", "XGBoost"].map(id => bar(plot, id, ""));
    const change = element("p"), selection = element("p");
    plot.append(change, selection);
    function draw() {
      const group = rows.filter(r => r.dataset === dataset.value && r.split === split.value);
      const { eligible, groups, selected } = group[0];
      const [key, name, description] = metrics[metric.selectedIndex];
      title.textContent = `${name}@${cutoff.value} ↑ · higher is better`;
      count.textContent = `${number(eligible)} of ${number(groups)} queries count`;
      meaning.textContent = description + " Scale: 0–1.";
      const differences = group.map((row, i) => {
        const scores = seed.value === "mean" ? row : row.seeds[seed.selectedIndex - 1];
        const value = tie => scores[tie][cutoff.selectedIndex][key];
        const x = value(order.value), delta = value("reversed") - value("stable");
        bars[i](x, number(x, 6), row.method);
        return `${row.method} ${delta > 0 ? "+" : ""}${number(delta, 6)}`;
      });
      change.textContent = `Later first minus earlier first: ${differences.join(" · ")}.`;
      selection.textContent = `Original RankNet choice by mean validation NDCG@10: ${selected}.`;
    }
    draw();
    root.hidden = false;
  }
  function rankEnsemble(root, { diners, seeds }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const query = choose("Validation diner", Object.keys(diners).map(id => [id, id]));
    const model = choose("Sort by", [...seeds.map((s, i) => [i, `Seed ${s}`]), ["mean", "Mean score"]]);
    const cutoff = choose("List length", [1, 3, 5, 10].map(k => [k, `Top ${k}`]));
    query.value = "U1023";
    cutoff.value = "10";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), hits = element("span");
    heading.append(title, hits);
    const detail = element("p", undefined, "tr-meaning");
    const list = element("ol", undefined, "tr-order");
    list.setAttribute("aria-label", "Restaurants in score order, with grades and positions at seed 42");
    plot.append(heading, detail, list);
    let previous;
    function draw() {
      const k = Number(cutoff.value);
      const rows = diners[query.value].map(([item, grade, scores], i) => {
        const mean = (scores[0] + scores[1] + scores[2]) / 3;
        const score = model.value === "mean" ? mean : scores[model.selectedIndex];
        return { item, grade, scores, mean, score, i };
      });
      const first = [...rows].sort((a, b) => b.scores[0] - a.scores[0] || a.i - b.i);
      const ideal = [...rows].sort((a, b) => b.grade - a.grade);
      const dcg = items => items.slice(0, k).reduce((sum, r, i) =>
        sum + (2 ** r.grade - 1) / Math.log2(i + 2), 0);
      const best = dcg(ideal);
      rows.sort((a, b) => b.score - a.score || a.i - b.i);
      const shown = rows.slice(0, k), leader = shown[0];
      title.textContent = `NDCG@${k} ↑ ${best ? number(dcg(shown) / best, 5) : "excluded"}`;
      hits.textContent = best ? `${shown.filter(r => r.grade > 0).length} of ${rows.filter(r => r.grade > 0).length} positive ratings shown` :
        "All ratings are zero";
      const terms = leader.scores.map(x => number(x, 5)).join(", ");
      detail.textContent = `Venue ${leader.item} · scores in seed order: ${terms}. Mean ${number(leader.mean, 5)}. ` +
        "Positions use full precision. Earlier rows win ties.";
      reorder(list, shown.map((r, i) => {
        const row = element("li"), label = element("span", `Venue ${r.item}`);
        row.dataset.item = r.item;
        row.dataset.hit = r.grade > 0;
        const tied = rows.some(other => other !== r && other.score === r.score);
        label.append(element("small", `Grade ${r.grade} · score ${number(r.score, 5)}${tied ? " · tied" : ""}`));
        row.append(element("b", `${i + 1}.`), label, element("span", `Seed 42: ${first.indexOf(r) + 1}`));
        return row;
      }), previous === query.value);
      previous = query.value;
    }
    draw();
    root.hidden = false;
  }
  function rankedLists(root, examples) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const datasets = [...new Set(examples.map(q => q.dataset))];
    const dataset = choose("Dataset", datasets.map(d => [d, d]));
    const query = choose("Validation query", []);
    const method = choose("Rank with", examples[0].rankings.map(r => [r.method, r.method]));
    const priority = choose("Exact ties", [[0, "Earlier first"], [1, "Later first"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), baseline = element("span");
    heading.append(title, baseline);
    const context = element("p", undefined, "tr-meaning");
    const list = element("ol", undefined, "tr-order");
    list.setAttribute("aria-label", "First ten results and their original Uniform positions");
    plot.append(heading, context, list);
    let previous;
    function draw() {
      const queries = examples.filter(q => q.dataset === dataset.value);
      if (previous?.dataset !== dataset.value) {
        query.replaceChildren(...queries.map((q, i) => new Option(q.title, i)));
      }
      const q = queries[query.selectedIndex];
      const current = q.rankings[method.selectedIndex], original = q.rankings[0];
      const reverse = priority.selectedIndex === 1;
      const before = original.blocks.flat().slice(0, 10);
      // Reverse inside each score block *before* truncating at ten.
      const top = current.blocks.flatMap(block => reverse ? [...block].reverse() : block).slice(0, 10);
      const count = top.filter(i => q.items[i][1] > 0).length;
      const score = current.ndcg ? number(current.ndcg[priority.selectedIndex], 5) : "excluded";
      title.textContent = `${current.method} · NDCG@10 ↑ ${score}`;
      baseline.textContent = original.ndcg ? `Uniform · earlier first: ${number(original.ndcg[0], 5)}` : "No positive grades";
      context.textContent = `${q.positive} of ${q.total} candidates have a positive grade. ${count} in the first ${top.length}. ` +
        "Previous positions use Uniform with earlier rows first.";
      reorder(list, top.map((i, rank) => {
        const [name, grade] = q.items[i], from = before.indexOf(i);
        const row = element("li");
        row.dataset.item = i;
        const tied = current.blocks.some(block => block.length > 1 && block.includes(i));
        const detail = q.dataset === "Retail" ? (grade ? "Bought" : "Not bought") :
          q.dataset === "Microsoft Web" ? (grade ? "Hidden visit" : "Other area") : `Grade ${grade}`;
        const item = element("span", name);
        item.append(element("small", `${detail}${tied ? " · tied score" : ""}`));
        row.dataset.hit = grade > 0;
        row.append(element("b", `${rank + 1}.`), item,
          element("span", from < 0 ? "Outside 10" : `Was ${from + 1}`));
        return row;
      }), q === previous);
      previous = q;
    }
    draw();
    root.hidden = false;
  }
  // A row answers "where did it go?", a column "what arrived here?".
  // Raw counts stay visible when precision and recall have different bases.
  function news(root, { topics, seeds, models, matrices }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const options = names => names.map((name, i) => [i, name]);
    const split = choose("Window", options(["June · validation", "July–August · test"]));
    const model = choose("Model", options(models));
    const seed = choose("Seed", options(seeds));
    const topic = choose("Desk", options(topics));
    const axis = choose("Follow", options(["Actual topic → predictions", "Prediction → actual topics"]));
    topic.value = "2";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), base = element("span");
    heading.append(title, base);
    const explain = element("p", undefined, "tr-meaning");
    const answer = element("p", undefined, "tr-meaning");
    plot.append(heading, explain);
    const bars = topics.map(label => bar(plot, "network", label));
    const fills = plot.querySelectorAll(".tr-track span");
    plot.append(answer);
    function draw() {
      const counts = matrices[split.value][model.value][seed.value];
      const column = axis.value === "1", k = topic.selectedIndex;
      const cells = column ? counts.map(row => row[k]) : counts[k];
      const total = cells.reduce((a, b) => a + b, 0);
      const name = topics[k], metric = column ? "Precision" : "Recall";
      const pct = n => `${number(100 * n / total, 2)}%`;
      title.textContent = `${name} · ${metric} ↑ ${total ? pct(cells[k]) : "undefined"}`;
      base.textContent = `${number(cells[k])} correct out of ${number(total)}`;
      explain.textContent = column
        ? `Of the headlines sent to ${name}, how many belonged to each desk?`
        : `Of the actual ${name} headlines, how many went to each desk?`;
      cells.forEach((n, i) => {
        fills[i].dataset.model = i === k ? "match" : "text";
        bars[i](total ? n / total : 0, `${number(n)} · ${total ? pct(n) : "—"}`);
      });
      const missed = total - cells[k];
      const other = cells.map((n, i) => i === k ? -1 : n);
      const largest = Math.max(...other);
      const where = topics[other.indexOf(largest)];
      answer.textContent = missed
        ? `${number(missed)} ${column ? "false positives" : "misses"}. ` +
          `The largest group ${column ? "came from" : "went to"} ${where}: ${number(largest)}.`
        : total ? "Every headline in this group was correct." : "No headlines in this group.";
    }
    draw();
    root.hidden = false;
  }
  // One point per measured band, ordered by frequency. Keep the axes fixed
  // across models in a sweep, including the three identical tree exports.
  function airfoil(root, sweeps) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const sweep = choose("Validation sweep", sweeps.map((s, i) => [i, `${i + 1} · ${s.rows.length} bands`]));
    const fit = choose("Model", [[0, "TabRivet · 42"], [1, "TabRivet · 7"], [2, "TabRivet · 123"], [3, "XGBoost · all"]]);
    sweep.value = "14";
    const settings = element("p", undefined, "tr-wind");
    const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    chart.setAttribute("aria-hidden", "true");
    chart.setAttribute("viewBox", "0 0 500 214");
    function mark(tag, attrs, text) {
      const shape = document.createElementNS(chart.namespaceURI, tag);
      for (const [key, value] of Object.entries(attrs)) shape.setAttribute(key, value);
      if (text != null) shape.textContent = text;
      chart.append(shape);
      return shape;
    }
    const nav = element("div", undefined, "tr-rank-nav");
    const band = element("input");
    Object.assign(band, { type: "range", min: "0", step: "1" });
    band.setAttribute("aria-label", "Frequency band");
    const first = action("First", () => move(0));
    const peak = action("Measured peak", () => move(peaks[0]));
    nav.append(band, first, peak);
    const now = element("strong"), count = element("span");
    const heading = element("div", undefined, "tr-plot-heading");
    heading.append(now, count);
    const cards = element("div", undefined, "tr-air-levels");
    const labels = ["Measured", "Raw inputs", "Logged inputs"];
    const outputs = labels.map(label => {
      const cell = element("div"), value = element("strong"), error = element("span"), high = element("span");
      cell.append(element("b", label), value, error, high);
      cards.append(cell);
      return { value, error, high };
    });
    const rmse = element("p", undefined, "tr-wind");
    plot.removeAttribute("aria-live");
    plot.removeAttribute("aria-atomic");
    const readout = element("div");
    readout.setAttribute("aria-live", "polite");
    readout.setAttribute("aria-atomic", "true");
    readout.append(heading, cards, rmse);
    plot.append(settings, chart, nav, readout);
    root.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    let cursor, points, peaks, xs;
    function move(i) {
      band.value = String(i);
      const [hz, actual] = points[i];
      now.textContent = `${number(hz)} Hz`;
      count.textContent = `Band ${i + 1} of ${points.length}`;
      band.setAttribute("aria-valuetext", `${now.textContent} · ${count.textContent}`);
      cursor.style.transform = `translateX(${xs[i]}px)`;
      outputs.forEach(({ value, error, high }, j) => {
        const level = points[i][j + 1], delta = level - actual;
        value.textContent = `${number(level, 2)} dB`;
        error.textContent = j ? `Error ${delta > 0 ? "+" : ""}${number(delta, 2)} dB` : "Reference";
        high.textContent = `Peak ${number(points[peaks[j]][0])} Hz`;
      });
    }
    band.addEventListener("input", () => move(+band.value));
    chart.addEventListener("click", event => {
      const rect = chart.getBoundingClientRect();
      const x = 500 * (event.clientX - rect.left) / rect.width;
      move(xs.reduce((a, v, i) => Math.abs(v - x) < Math.abs(xs[a] - x) ? i : a, 0));
    });
    function draw(event) {
      const s = sweeps[sweep.selectedIndex], k = 2 + 2 * fit.selectedIndex;
      settings.textContent = `${s.angle}° · chord ${s.chord} m · speed ${s.speed} m/s · thickness ${s.thickness} m`;
      points = s.rows.map(r => [r[0], r[1], r[k], r[k + 1]]);
      peaks = [1, 2, 3].map(j => points.reduce((a, r, i) => r[j] > points[a][j] ? i : a, 0));
      const levels = s.rows.flatMap(row => row.slice(1));
      const low = 5 * Math.floor(Math.min(...levels) / 5);
      const high = 5 * Math.ceil(Math.max(...levels) / 5);
      const start = points[0][0], end = points.at(-1)[0];
      xs = points.map(([hz]) => 48 + 434 * Math.log(hz / start) / Math.log(end / start));
      const y = db => 168 - 142 * (db - low) / (high - low);
      chart.replaceChildren();
      for (const db of [low, (low + high) / 2, high]) {
        mark("path", { d: `M48 ${y(db)}H482`, stroke: "var(--tr-rule)" });
        mark("text", { x: 39, y: y(db) + 5, "text-anchor": "end" }, db);
      }
      mark("text", { x: 48, y: 201 }, number(start));
      mark("text", { x: 265, y: 201, "text-anchor": "middle" }, "Hz · log scale");
      mark("text", { x: 482, y: 201, "text-anchor": "end" }, number(end));
      mark("text", { x: 265, y: 17, "text-anchor": "middle" }, "Sound level (dB)");
      cursor = mark("path", { class: "tr-band", d: "M0 24V172" });
      for (const j of [1, 2, 3]) {
        const line = points.map((r, i) => `${xs[i]},${y(r[j])}`).join(" ");
        mark("polyline", { points: line, class: `series-${j}`, "stroke-dasharray": ["none", "10 5", "3 4"][j - 1] });
      }
      points.forEach((r, i) => mark("circle", { cx: xs[i], cy: y(r[1]), r: 3.4 }));
      const score = j => number(Math.sqrt(points.reduce((sum, r) => sum + (r[j] - r[1]) ** 2, 0) / points.length), 2);
      rmse.textContent = `Whole sweep · RMSE ↓ · Raw ${score(2)} dB · Logged ${score(3)} dB`;
      band.max = String(points.length - 1);
      move(!event ? peaks[0] : event.target === fit ? +band.value : 0);
    }
    draw();
    root.hidden = false;
  }
  // Keep the two measured processes together, even when the session went
  // first. Each entry counts a whole histogram up to and including a limit.
  function messageDeadlines(root, { ns, workloads }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const input = choose("Input", [[0, "Reviews · words"], [2, "Reviews · both"], [4, "News · words"]]);
    const model = choose("Model", [[0, "Logistic"], [1, "ReLU 32"]]);
    const deadline = choose("Deadline", ns.map((t, i) => [i, `${number(t)} ns`]));
    const round = choose("Pair", workloads[0].on_time[0].map((_, i) => [i, `${i + 1} of 6`]));
    input.value = "4";
    model.value = "1";
    deadline.value = String(ns.indexOf(1000));
    const heading = element("div", undefined, "tr-plot-heading");
    const count = element("span");
    heading.append(element("strong", "On time ↑ · 0 to 100%"), count);
    const scope = element("p", undefined, "tr-meaning");
    plot.append(heading, scope);
    const bars = [bar(plot, "dense", "Owned"), bar(plot, "network", "Session")];
    const late = element("p", undefined, "tr-meaning");
    const range = element("p", undefined, "tr-meaning");
    plot.append(late, range);
    function draw() {
      const w = workloads[+input.value + +model.value], d = +deadline.value;
      count.textContent = `${number(w.calls)} calls per process`;
      scope.textContent = `${w.title}. How many calls finished in ${number(ns[d])} ns or less?`;
      const missed = w.on_time.map((pairs, i) => {
        const done = pairs[round.value][d], share = done / w.calls;
        const value = done && share < .0001 ? "<0.01%" :
          done < w.calls && share > .9999 ? ">99.99%" : `${number(100 * share, 2)}%`;
        bars[i](share, value);
        return pairs.map(pair => w.calls - pair[d]);
      });
      const [a, b] = missed.map(values => number(values[round.value]));
      late.textContent = `Late calls in pair ${+round.value + 1}: ${a} owned, ${b} with a session.`;
      const [x, y] = missed.map(v => `${number(Math.min(...v))} to ${number(Math.max(...v))}`);
      range.textContent = `Late calls across the six pairs: ${x} owned, ${y} with a session.`;
    }
    draw();
    root.hidden = false;
  }

  // Each weekday ranks its own rows. A global budget instead ranks all
  // contacts together. Sum the counts before dividing for the five queues.
  function weekdayQueues(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const days = { mon: "Monday", tue: "Tuesday", wed: "Wednesday", thu: "Thursday", fri: "Friday" };
    const metric = choose("Measure", [["recall", "Recall ↑"], ["precision", "Precision ↑"]]);
    const share = choose("Review share", data.all.budgets.map((b, i) => [i, `${b.percent}%`]));
    const day = choose("Inspect one day", Object.entries(days));
    day.value = "thu";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", `${number(data.all.rows)} validation contacts`));
    const scope = element("p", undefined, "tr-meaning");
    plot.append(heading, scope);
    const all = bar(plot, "network", "One queue");
    const byDay = bar(plot, "dense", "Five queues");
    const counts = element("p", undefined, "tr-meaning");
    plot.append(counts);
    const detail = bar(plot, "reference", "");
    const label = plot.lastChild.firstChild;
    const note = element("p", undefined, "tr-meaning");
    plot.append(note);
    function draw() {
      const i = +share.value, global = data.all.budgets[i], local = data[day.value];
      const week = Object.keys(days).map(key => data[key].budgets[i]);
      const total = key => week.reduce((n, b) => n + b[key], 0);
      const separate = { expected: total("expected"), reviewed: total("reviewed") };
      const recall = metric.value === "recall";
      title.textContent = recall ? "Recall ↑ · 0 to 100%" : "Precision ↑ · 0 to 100%";
      scope.textContent = recall ? "What share of subscribers did the queue find?" : "What share of the contacts in the queue subscribed?";
      function show(update, b, positives) {
        const fraction = b.expected / (recall ? positives : b.reviewed);
        update(fraction, `${number(100 * fraction, 2)}%`);
      }
      show(all, global, data.all.positives);
      show(byDay, separate, data.all.positives);
      const summary = b => `${number(b.expected, Number.isInteger(b.expected) ? 0 : 1)} subscriptions in ${number(b.reviewed)} places`;
      counts.textContent = `One queue: ${summary(global)}. Five queues combined: ${summary(separate)}.`;
      const b = local.budgets[i];
      label.textContent = `${days[day.value]} only`;
      show(detail, b, local.positives);
      const tie = b.min === b.max ? "" : ` A tie allows ${b.min} or ${b.max} hits.`;
      note.textContent = `${days[day.value]} had ${number(local.positives)} subscribers among ${number(local.rows)} contacts. Expect ${summary(b)}.${tie}`;
    }
    draw();
    root.hidden = false;
  }
  // Each budget has exact bounds and a mean computed in Rust. Never use the
  // CSV row order to choose which members of a tied group get the last places.
  function reviewSlider(controls, draw, half) {
    const slider = element("input"), label = element("label", "Review budget ");
    const value = element("b");
    Object.assign(slider, { type: "range", min: "1", max: "100", step: "1", value: "10" });
    slider.setAttribute("aria-label", "Review budget");
    slider.addEventListener("input", draw);
    label.append(value, slider);
    const shortcuts = element("div", undefined, "tr-review-shortcuts");
    const move = n => { slider.value = n; draw(); };
    const presets = [1, 10, 20, 50, 100].map(n => action(`${n}%`, () => move(n)));
    shortcuts.append(...presets, action("Find half", () => move(half())));
    controls.append(label, shortcuts);
    return {
      percent: () => +slider.value,
      describe(text) {
        value.textContent = `${slider.value}%`;
        slider.setAttribute("aria-valuetext", `${value.textContent} · ${text}`);
        presets.forEach(button => button.setAttribute("aria-pressed", String(button.textContent === value.textContent)));
      },
    };
  }
  function mailQueues(root, { pooled, groups, separate }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const measure = choose("Compare", [["hits", "Spam found ↑"], ["precision", "Precision ↑"], ["recall", "Recall ↑"]]);
    const policy = choose("Find half with", [["all", "One queue"], ["each", `${groups} queues`]]);
    const slider = reviewSlider(measure.parentElement.parentElement, draw, () =>
      pooled.budgets.findIndex((b, i) => (policy.value === "all" ? b : separate[i].total).mean >= pooled.positives / 2) + 1);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", `${pooled.positives} spam in ${pooled.rows} messages`));
    const scope = element("p", undefined, "tr-meaning");
    plot.append(heading, scope);
    const names = ["One queue", `${groups} queues`];
    const bars = names.map((n, i) => bar(plot, i ? "dense" : "network", n));
    const counts = element("p", undefined, "tr-meaning");
    const detail = element("p", undefined, "tr-meaning");
    plot.append(counts, detail);
    function draw() {
      const i = slider.percent() - 1, a = pooled.budgets[i], { total: b, active } = separate[i];
      const percent = measure.value !== "hits";
      slider.describe(`${a.reviewed} reviews pooled, ${b.reviewed} across groups`);
      title.textContent = measure.selectedOptions[0].textContent;
      scope.textContent = `Expected results · scale from 0 to ${percent ? "100%" : pooled.positives}`;
      counts.textContent = [a, b].map((q, j) => {
        const digits = q.min === q.max ? 0 : 2;
        const fraction = q.mean / (measure.value === "precision" ? q.reviewed : pooled.positives);
        bars[j](fraction, percent ? `${number(100 * fraction, 2)}%` : number(q.mean, digits));
        const tie = digits ? ` (${q.min}–${q.max} with ties)` : "";
        return `${names[j]}: ${number(q.mean, digits)} spam${tie} in ${q.reviewed} reviews.`;
      }).join(" ");
      detail.textContent = `Groups with a place: ${active} of ${groups}. Rounding down separately leaves ${a.reviewed - b.reviewed} fewer reviews.`;
    }
    draw();
    root.hidden = false;
  }
  function reviewView(root, { dataset, models, series }) {
    if (location.pathname.endsWith("/print.html")) return;
    const mail = dataset === "spam";
    const unit = mail ? "messages" : "contacts", target = mail ? "spam messages" : "subscriptions";
    const { choose, plot } = panel(root, draw);
    const split = choose("Score on", [["validation", "Validation"], ["test", "Test"]]);
    const method = choose("Inspect model", models.map((m, i) => [i, i < 3 ? `TabRivet · ${m}` : m]));
    const slider = reviewSlider(split.parentElement.parentElement, draw, () => {
      const q = series[method.value][split.value];
      return q.budgets.findIndex(b => b.mean >= q.positives / 2) + 1;
    });
    const heading = element("div", undefined, "tr-plot-heading");
    const count = element("strong"), total = element("span");
    heading.append(count, total);
    const scope = element("p", undefined, "tr-meaning");
    plot.append(heading, scope);
    const bars = models.map((m, i) => bar(plot, i === 3 ? "XGBoost" : "network", m));
    const random = bar(plot, "random", "Random");
    const cards = element("div", undefined, "tr-review-scores");
    const metrics = ["Precision ↑", "Recall ↑", "Lift ↑"].map(text => {
      const card = element("div", text), output = element("strong");
      card.append(output);
      cards.append(card);
      return output;
    });
    const message = element("p", undefined, "tr-meaning");
    plot.append(cards, message);
    function draw() {
      const k = slider.percent(), i = +method.value;
      const q = series[i][split.value], b = q.budgets[k - 1];
      slider.describe(`${number(b.reviewed)} ${unit}`);
      count.textContent = `Review ${number(b.reviewed)} of ${number(q.rows)}`;
      total.textContent = `${number(q.positives)} ${target} in all`;
      scope.textContent = `Expected ${target} found ↑ · scale 0 to ${number(q.positives)}`;
      bars.forEach((show, j) => {
        const r = series[j][split.value].budgets[k - 1];
        show(r.mean / q.positives, number(r.mean, r.min === r.max ? 0 : 2));
      });
      random(b.reviewed / q.rows, number(b.reviewed * q.positives / q.rows, 2));
      plot.querySelectorAll(".tr-bar").forEach((row, j) => row.classList.toggle("tr-selected", i === j));
      metrics[0].textContent = `${number(100 * b.mean / b.reviewed, 2)}%`;
      metrics[1].textContent = `${number(100 * b.mean / q.positives, 2)}%`;
      metrics[2].textContent = `${number(b.mean / b.reviewed / (q.positives / q.rows), 2)}×`;
      const tie = b.min === b.max
        ? `${number(b.mean)} found, ${number(q.positives - b.mean)} outside the queue.`
        : `A tie allows ${number(b.min)}–${number(b.max)} hits. With a fair draw, expect ${number(b.mean, 2)}.`;
      message.textContent = `${models[i]} · ${tie}`;
    }
    draw();
    root.hidden = false;
  }
  // Move across the boundary without fitting the later periods. The narrow
  // and wide layouts show the same split-relative row numbers and 0–100% scale.
  function callsView(root, { models, timeline }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const size = choose("Divide each split into", [[1, "One block"], [2, "Halves"], [3, "Thirds"], [4, "Quarters"]]);
    const model = choose("Expected count from", models.map((m, i) => [i, i < 3 ? `TabRivet · ${m}` : m]));
    size.value = "3";
    const periods = ["Validation", "Test"];
    const strip = element("div", undefined, "tr-periods");
    const key = element("div", undefined, "tr-period-key");
    key.append(element("span", "Expected"), element("span", "Observed"), element("span", "0–100% of calls"));
    const buttons = periods.map((title, s) => {
      const group = element("div");
      group.append(element("strong", title));
      strip.append(group);
      return Array.from({length: 4}, (_, j) => {
        const button = action("", () => { current = [s, j]; draw(); });
        const pair = element("span");
        const forecast = element("span"), actual = element("span");
        pair.setAttribute("aria-hidden", "true");
        pair.append(forecast, actual);
        button.append(pair, number(j + 1));
        group.append(button);
        return { button, forecast, actual };
      });
    });
    const earlier = action("← Earlier", () => step(-1)), later = action("Later →", () => step(1));
    const nav = element("div", undefined, "tr-period-nav"), index = element("strong");
    nav.append(earlier, index, later);
    const title = element("div", undefined, "tr-plot-heading"), span = element("span"), gap = element("strong");
    title.append(gap, span);
    plot.before(key, strip, nav);
    plot.append(title);
    const expected = bar(plot, "network", "Expected"), observed = bar(plot, "XGBoost", "Observed");
    const summary = element("p", undefined, "tr-meaning");
    plot.append(summary);
    let current = [0, 1];
    function step(delta) {
      const n = +size.value, next = current[0] * n + current[1] + delta;
      if (next < 0 || next >= 2 * n) return;
      current = [Math.floor(next / n), next % n];
      draw();
    }
    function draw() {
      const n = +size.value;
      current[1] = Math.min(current[1], n - 1);
      const [s, j] = current, pos = s * n + j;
      earlier.setAttribute("aria-disabled", String(pos === 0));
      later.setAttribute("aria-disabled", String(pos === 2 * n - 1));
      index.textContent = `${periods[s]} · ${j + 1} / ${n}`;
      buttons.forEach((group, k) => group.forEach(({ button, forecast, actual }, l) => {
        button.hidden = l >= n;
        button.setAttribute("aria-pressed", String(k === s && l === j));
        if (button.hidden) return;
        const b = timeline[k][n - 1][l], count = b.last - b.first + 1;
        forecast.style.height = `${100 * b.expected[model.value] / count}%`;
        actual.style.height = `${100 * b.observed / count}%`;
        button.setAttribute("aria-label", `${periods[k]} ${l + 1}: ${number(b.expected[model.value], 1)} expected, ${number(b.observed)} observed in ${number(count)} calls`);
      }));
      const b = timeline[s][n - 1][j], count = b.last - b.first + 1, e = b.expected[model.value];
      gap.textContent = `${number(100 * Math.abs(b.observed - e) / count, 2)} pt gap ↓`;
      span.textContent = `${periods[s]} rows ${number(b.first)}–${number(b.last)}`;
      expected(e / count, number(e, 1));
      observed(b.observed / count, number(b.observed));
      summary.textContent = `Of ${number(count)} calls, ${number(b.history)} had earlier campaign history and ${number(b.days)} recorded the days since contact. ${models[model.value]} expected ${number(100 * e / count, 2)}% to subscribe. The actual rate was ${number(100 * b.observed / count, 2)}%.`;
    }
    draw();
    root.hidden = false;
  }
  function timeFolds(root, { rows, weeks, scores }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const fold = choose("Evaluation week", weeks.map((_, i) => [i, `Fold ${i}`]));
    const gap = choose("Both gaps", [[5, "5 rows"], [4, "4 rows"]]);
    const seed = choose("Training seed", [["mean", "Mean of 3"], ...scores.seeds.map(n => [n, n])]);
    const metric = choose("Weekly error", [["rmse", "RMSE ↓"], ["mae", "MAE ↓"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scale = element("span", `Row 0 to ${number(rows - 1)}`);
    heading.append(title, scale);
    plot.append(heading);
    const timeline = ["Expanding", "Rolling", "Selection", "Evaluation"].map(name => {
      const row = element("div", undefined, "tr-time-range");
      row.dataset.period = name;
      const label = element("b", name), range = element("span"), track = element("div"), fill = element("span");
      track.setAttribute("aria-hidden", "true");
      track.append(fill);
      row.append(label, range, track);
      plot.append(row);
      return (start, end) => {
        range.textContent = `${start}..${end} · ${number(end - start)} rows`;
        fill.style.left = `${100 * start / rows}%`;
        fill.style.width = `${100 * (end - start) / rows}%`;
      };
    });
    const selection = element("p"), evaluation = element("p"), verdict = element("p", undefined, "tr-meaning");
    const results = element("div", undefined, "tr-week-scores"), note = element("p");
    const short = time => time.slice(0,16);
    const barLabels = scores.series.map(s => `${s.method} · ${s.policy}`);
    const bars = barLabels.map((label, i) => bar(results, i % 2 ? "Rolling" : "Expanding", label));
    bars.push(bar(results, "reference", "Last reading"));
    results.append(note);
    plot.append(selection, evaluation, verdict, results);
    function draw() {
      const i = fold.selectedIndex, w = weeks[i], shift = gap.selectedIndex;
      title.textContent = `First target: ${short(w.first)}`;
      // Dropping one row from both gaps moves training two rows later.
      // The rolling window moves as a unit. Evaluation never moves.
      timeline[0](0, w.train[0].end + 2 * shift);
      timeline[1](w.train[1].start + 2 * shift, w.train[1].end + 2 * shift);
      timeline[2](w.selection.start + shift, w.selection.end + shift);
      timeline[3](w.test.start, w.test.end);
      const edge = ([last, origin]) => `${short(last)} · next window starts forecasting at ${origin.slice(11,16)}.`;
      selection.textContent = `Last training label: ${edge(w.select_at[shift])}`;
      evaluation.textContent = `Last selection label: ${edge(w.predict_at[shift])}`;
      const late = [w.select_at, w.predict_at].some(cut => cut[shift][0] > cut[shift][1]);
      results.hidden = seed.disabled = metric.disabled = late;
      if (late) {
        verdict.textContent = "Rejected. At both boundaries the last label arrives ten minutes late. Restore five rows to see measured scores.";
        return;
      }
      const key = metric.value, upper = key === "rmse" ? 130 : 70;
      verdict.textContent = `Both labels arrive on time. ${key.toUpperCase()} ↓ lower is better. Bars: 0–${upper} Wh.`;
      const values = scores.series.map(s =>
        (seed.value === "mean" ? s.mean : s.by_seed[seed.selectedIndex - 1]).weeks[i][key]);
      values.push(scores.persistence.weeks[i][key]);
      bars.forEach((set, j) => set(values[j] / upper, `${number(values[j], 2)} Wh`));
      const delta = values[1] - values[0];
      note.textContent = `TabRivet · Rolling minus Expanding: ${delta > 0 ? "+" : ""}${number(delta, 2)} Wh this week.`;
    }
    draw();
    root.hidden = false;
  }
  // One native five-week command at a time. The two summaries refer to
  // the same 5,040 predictions; the weeks have equal numbers of readings.
  function backtest(root, { histories }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const history = choose("Training history", histories.map(h => [h.policy, h.policy]));
    const seed = choose("Training seed", histories[0].seeds.map(s => [s.seed, s.seed]));
    const metric = choose("Test score", [["rmse", "RMSE ↓"], ["mae", "MAE ↓"], ["r2", "R² ↑"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scale = element("span");
    heading.append(title, scale);
    plot.append(heading);
    const pooled = bar(plot, "pooled", "Pooled"),
      weekly = bar(plot, "weekly", "Mean of 5 folds");
    const meaning = element("p", undefined, "tr-meaning");
    const rows = element("div", undefined, "tr-week-scores");
    const bars = histories[0].seeds[0].weeks.map(() => bar(rows, "reference", ""));
    const file = element("p");
    plot.append(meaning, rows, file);
    function draw() {
      const run = histories[history.selectedIndex].seeds[seed.selectedIndex];
      const key = metric.value, higher = key === "r2";
      const max = { rmse: 110, mae: 70, r2: 0.35 }[key], unit = higher ? "" : " Wh";
      const set = (update, score, label) => {
        update(score[key] / max, number(score[key], 4) + unit, label);
      };
      title.textContent = higher ? "R² ↑ higher is better" : `${key.toUpperCase()} ↓ lower is better`;
      scale.textContent = `5,040 readings · scale 0–${max}${unit}`;
      set(pooled, run.pooled);
      set(weekly, run.equal_fold);
      meaning.textContent = {
        rmse: "Pooled RMSE takes one square root. The weekly mean takes five first, so a week with large misses has less influence.",
        mae: "Every fold has 1,008 readings. Averaging the five absolute-error means gives each reading the same weight as pooling.",
        r2: "Pooled R² compares forecasts with one mean reading for all five weeks. Each weekly R² uses that week’s own mean.",
      }[key];
      bars.forEach((update, i) => set(update, run.weeks[i], `Fold ${i} · epoch ${run.best_epochs[i]}`));
      file.textContent = `Seed ${run.seed} · out-of-fold.csv: ${number(run.export_bytes)} bytes. Each epoch was chosen on the preceding selection week.`;
    }
    draw();
    root.hidden = false;
  }
  const activities = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying down"];
  // The two file strips share a source-record axis. Only the six displayed
  // pairs are embedded per run; the pooled result comes from the whole file.
  function scoreFolds(root, runs) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const file = choose("Saved run", new Map(runs.map(r => [r.case, r.title])));
    const seed = choose("Training seed", new Map(runs.map(r => [r.seed, r.seed])));
    const record = choose("Export record", []);
    file.value = "Expanding";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), fold = element("span");
    heading.append(title, fold);
    const strips = element("div", undefined, "tr-file-strips");
    strips.setAttribute("aria-hidden", "true");
    const source = element("span"), exportStrip = element("span"), marker = element("i");
    strips.append(source, exportStrip, marker);
    const coverage = element("p"), pair = element("p", undefined, "tr-meaning");
    const pooled = element("strong", undefined, "tr-size");
    plot.append(heading, strips, coverage, pair, pooled);
    function draw(event) {
      const run = runs.find(r => r.case === file.value && r.seed === +seed.value);
      if (!event || event.target === file) {
        const index = Math.max(0, record.selectedIndex);
        record.replaceChildren(...run.records.map((r, i) => new Option(`${number(r.export)} · fold ${r.fold}`, i)));
        record.selectedIndex = index;
      }
      const row = run.records[record.selectedIndex], skip = run.source - run.rows;
      title.textContent = `Source ${number(row.source)} ↔ export ${number(row.export)}`;
      fold.textContent = `Fold ${row.fold}`;
      exportStrip.style.width = `${100 * run.rows / run.source}%`;
      marker.style.left = `${100 * (row.source - 0.5) / run.source}%`;
      coverage.textContent = `Source: ${number(run.source)} records. Export: ${number(run.rows)} predictions. ` +
        (skip ? `The first ${number(skip)} records are history.` : "Every source record has a prediction.");
      if (run.case === "motion") {
        pair.textContent = `Person ${row.id} · Actual: ${activities[row.actual]}. Prediction: ${activities[row.output]}. ` +
          `Probability of the actual class: ${number(row.probability * 100, 2)}%.`;
      } else if (row.option !== undefined) {
        const cars = run.case === "cars";
        pair.textContent = `${cars ? "Query" : "Diner"} ${row.id} · ${cars ? "option" : "venue"} ${row.option}. ` +
          `${cars ? "Grade" : "Rating"}: ${row.actual}. Ranking score: ${number(row.output, 4)}. Higher ranks first within this list.`;
      } else {
        pair.textContent = `${row.id.slice(0, 16)} · Reading: ${row.actual} Wh. Forecast: ${number(row.output, 2)} Wh. ` +
          `Absolute error: ${number(Math.abs(row.output - row.actual), 2)} Wh.`;
      }
      pooled.textContent = `All ${number(run.rows)} rows · ${run.score}`;
    }
    draw();
    root.hidden = false;
  }
  // Each forecast only sees readings t−11 through t−6. Show the outcome on request.
  function energyView(root, { first, readings, network }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, () => move(0));
    const target = choose("Validation target · 22 April 2016",
      readings.slice(11).map(([time], n) => [n + 11, `${time} · t = ${first + n + 11}`]));
    const back = action("−10 min", () => move(-1)), next = action("+10 min", () => move(1));
    const hour = action("+1 hour", () => move(6));
    const reset = action("Rewind", () => { target.value = 1011 - first; move(0); });
    reset.setAttribute("aria-label", "Rewind to row 1011");
    target.parentElement.after(back, next, hour, reset);
    const heading = element("div", undefined, "tr-plot-heading"), mean = element("span");
    heading.append(element("strong", "Last six readings · Wh"), mean);
    const history = element("div", undefined, "tr-energy-history");
    const columns = Array.from({ length: 6 }, () => {
      const box = element("div"), time = element("time"), value = element("b"), fill = element("span");
      box.append(time, value, fill);
      history.append(box);
      return ([clock, wh]) => {
        time.textContent = clock;
        value.textContent = wh;
        fill.style.height = `${wh / 10}%`;
      };
    });
    const timeline = element("div", undefined, "tr-energy-time");
    const origin = element("strong"), future = element("strong");
    timeline.append(origin, element("span", "6 × 10 min →"), future);
    const table = element("table");
    const header = table.createTHead().insertRow();
    for (const text of ["Method", "Forecast (Wh)", "Absolute miss (Wh)"]) {
      const th = element("th", text);
      th.scope = "col";
      header.append(th);
    }
    const body = table.createTBody();
    const forecasts = ["Persistence", "Trailing hour", "Network"].map(name => {
      const row = body.insertRow(), th = element("th", name);
      th.scope = "row";
      row.append(th);
      const prediction = row.insertCell(), error = row.insertCell();
      return (value, actual) => {
        prediction.textContent = number(value, 1);
        error.textContent = actual == null ? "—" : number(Math.abs(value - actual), 1);
      };
    });
    let shown = false;
    const result = element("div", undefined, "tr-energy-result"), answer = element("strong");
    const reveal = action("Reveal reading", () => { shown = !shown; draw(); });
    result.append(reveal, answer);
    plot.append(heading, history, timeline, table, result);
    function draw() {
      const i = +target.value;
      const past = readings.slice(i - 11, i - 5);
      const [now, last] = past[5], [time, truth] = readings[i];
      const average = past.reduce((sum, [, wh]) => sum + wh, 0) / 6;
      mean.textContent = `Dashed line · mean ${number(average, 1)} Wh`;
      history.style.setProperty("--tr-energy-mean", `${average / 10}%`);
      columns.forEach((update, j) => update(past[j]));
      origin.textContent = `Origin ${now}`;
      future.textContent = `Target ${time}`;
      table.setAttribute("aria-label", `Forecasts for the ten-minute reading at ${time}`);
      const values = [last, average, network[i - 11]];
      forecasts.forEach((update, j) => update(values[j], shown ? truth : null));
      reveal.textContent = shown ? "Hide reading" : "Reveal reading";
      answer.textContent = `${time} · ${shown ? truth + " Wh" : "unknown at origin"}`;
    }
    function move(delta) {
      const i = +target.value + delta;
      if (i < 11 || i >= readings.length) return;
      target.value = i;
      // Retain keyboard focus even when a step reaches the end of the record.
      back.setAttribute("aria-disabled", String(i === 11));
      next.setAttribute("aria-disabled", String(i + 1 >= readings.length));
      hour.setAttribute("aria-disabled", String(i + 6 >= readings.length));
      shown = false;
      draw();
    }
    reset.click();
    root.hidden = false;
  }
  // Index row IDs once. The selected subject, cell and probability bars always
  // refer to the same validation windows, even after a jump to another person.
  function motionView(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const names = activities;
    const short = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"];
    const ids = [0, ...new Set(data.map(row => row[0]))];
    const groups = new Map(ids.map(id => [id, {
      rows: [], cells: Array.from({ length: 36 }, () => []), correct: 0,
    }]));
    data.forEach(([id, actual, guess], i) => {
      for (const group of [groups.get(0), groups.get(id)]) {
        group.rows.push(i);
        group.cells[6 * actual + guess].push(i);
        if (actual === guess) group.correct++;
      }
    });
    const { choose, plot } = panel(root, draw);
    // Announce the two summaries rather than the whole interactive table.
    plot.removeAttribute("aria-live");
    plot.removeAttribute("aria-atomic");
    const subject = choose("Subject", ids.map(id => [id, id || "All subjects"]));
    const summary = element("div"), score = element("strong"), mistake = element("div");
    summary.setAttribute("role", "status");
    summary.append(score, mistake);
    subject.parentElement.after(summary);
    const matrix = element("div");
    const table = element("table", undefined, "tr-motion-grid");
    table.createCaption().textContent = "Actual activity down the side · Guess across the top. Up and Down mean stairs.";
    const header = table.createTHead().insertRow();
    header.append(element("th", "Actual"));
    const body = table.createTBody(), cells = [];
    short.forEach((label, a) => {
      const col = element("th", label), side = element("th", label);
      col.scope = "col";
      side.scope = "row";
      col.setAttribute("aria-label", `Guessed ${names[a]}`);
      side.setAttribute("aria-label", `Actual ${names[a]}`);
      header.append(col);
      const row = body.insertRow();
      row.append(side);
      short.forEach((_, g) => {
        const key = 6 * a + g;
        const button = action("", () => {
          filter = filter === key ? -1 : key;
          show(Math.max(0, selection().indexOf(current)));
        });
        button.className = a === g ? "hit" : "miss";
        button.setAttribute("aria-pressed", "false");
        row.insertCell().append(button);
        cells.push(button);
      });
    });
    matrix.append(table, element("p", "The diagonal shows correct guesses. Choose a count to browse those rows. Choose it again to clear."));
    const inspector = element("div"), jump = element("form"), input = element("input");
    Object.assign(input, { type: "number", inputMode: "numeric", required: true,
      min: "0", max: String(data.length - 1), step: "1" });
    const label = element("label", `Go to any row (0–${input.max})`);
    label.append(input);
    const go = element("button", "Go");
    go.type = "submit";
    jump.append(label, go);
    jump.addEventListener("submit", event => {
      event.preventDefault();
      if (input.checkValidity()) visit(input.valueAsNumber);
    });
    const quick = element("div", undefined, "tr-motion-quick");
    quick.append(element("span", "Compare"));
    const examples = [173, 0, 189, 520].map(i => {
      const button = action(`Row ${i}`, () => visit(i));
      quick.append(button);
      return () => button.setAttribute("aria-current", String(current === i));
    });
    const browse = element("div", undefined, "tr-motion-browse");
    const back = action("Previous", () => step(-1)), next = action("Next", () => step(1));
    const position = element("span");
    browse.append(back, position, next);
    const status = element("div"), title = element("strong"), result = element("div");
    status.setAttribute("role", "status");
    status.append(title, result);
    inspector.append(jump, quick, browse, status);
    function percent(p) {
      if (p > 0 && p < .0001) return "<0.01%";
      if (p < 1 && p > .9999) return ">99.99%";
      return `${number(100 * p, 2)}%`;
    }
    const bars = names.map((name, i) => {
      const update = bar(inspector, "other", name);
      const fill = inspector.lastElementChild.querySelector(".tr-track span");
      return (p, actual, guess) => {
        fill.dataset.model = i === actual ? "match" : i === guess ? "guess" : "other";
        update(p, percent(p));
      };
    });
    inspector.append(element("p", "Each full bar is 100% probability."));
    plot.append(matrix, inspector);
    let current = 173, group, filter = -1, index = 0, pressed;
    function selection() {
      return filter < 0 ? group.rows : group.cells[filter];
    }
    function step(delta) {
      const n = selection().length;
      show((index + delta + n) % n);
    }
    function visit(i) {
      current = i;
      if (+subject.value) subject.value = data[i][0];
      draw();
    }
    function draw() {
      const chosen = groups.get(+subject.value);
      if (group !== chosen) {
        group = chosen;
        const n = group.rows.length;
        score.textContent = `${percent(group.correct / n)} accuracy · ${number(group.correct)} of ${number(n)} correct`;
        let top = 0;
        mistake.textContent = "No mistakes.";
        cells.forEach((b, k) => {
          const a = Math.floor(k / 6), g = k % 6, count = group.cells[k].length;
          b.textContent = count;
          b.disabled = !count;
          b.setAttribute("aria-label", `${count} · Actual ${names[a]}, guessed ${names[g]}`);
          if (a !== g && count > top) {
            top = count;
            mistake.textContent = `Most common mistake: ${names[a]} guessed as ${names[g]} (${count}).`;
          }
        });
      }
      filter = -1;
      show(Math.max(0, group.rows.indexOf(current)));
    }
    function show(i) {
      index = i;
      const rows = selection();
      current = rows[i];
      const [id, actual, guess, ...p] = data[current];
      input.value = current;
      position.textContent = `${filter < 0 ? "All" : "Cell"} · ${number(i + 1)} of ${number(rows.length)}`;
      back.disabled = next.disabled = rows.length === 1;
      if (pressed !== cells[filter]) {
        if (pressed) pressed.setAttribute("aria-pressed", "false");
        pressed = cells[filter];
        if (pressed) pressed.setAttribute("aria-pressed", "true");
      }
      examples.forEach(update => update());
      title.textContent = `Row ${current} · Subject ${id} · ${actual === guess ? "Correct" : "Miss"}`;
      result.textContent = `Actual: ${names[actual]} · Guess: ${names[guess]} (${percent(p[guess])})`;
      bars.forEach((update, k) => update(p[k], actual, guess));
    }
    draw();
    root.hidden = false;
  }
  // Preserve the fitted temperature at full precision, even when it lies
  // between two slider ticks. A new seed has its own fitted value.
  function temperatureDial(plot, fitted, adjust) {
    const buttons = element("div", undefined, "tr-cutoffs");
    buttons.setAttribute("role", "group");
    buttons.setAttribute("aria-label", "Temperature for this example");
    const slider = element("input");
    Object.assign(slider, { type: "range", min: "0.25", max: "4", step: "0.01" });
    slider.setAttribute("aria-label", "Temperature");
    slider.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    const range = element("div", undefined, "tr-temperature");
    range.append(element("span", "0.25 · sharper"), slider, element("span", "4 · softer"));
    plot.before(buttons, range);
    let preset = 1;
    const presets = [["0.5", 0.5], ["1 · original", 1], ["Fitted", null], ["2", 2], ["4", 4]];
    function draw() {
      const t = preset === null ? fitted() : preset;
      slider.valueAsNumber = t;
      for (const [i, b] of Array.from(buttons.children).entries()) {
        b.setAttribute("aria-pressed", String(preset === presets[i][1]));
      }
      const value = preset === null ? number(t, 4) : String(t);
      slider.setAttribute("aria-valuetext", preset === null ? `${value} fitted` : value);
      adjust(t, value);
    }
    slider.addEventListener("input", () => { preset = slider.valueAsNumber; draw(); });
    for (const [label, t] of presets) {
      buttons.append(action(label, () => { preset = t; draw(); }));
    }
    return draw;
  }
  function scaleProbabilities(probabilities, t) {
    if (t === 1) return probabilities;
    const weights = probabilities.map(p => p ** (1 / t));
    const total = weights.reduce((a, b) => a + b);
    return weights.map(w => w / total);
  }
  // Test letter 12: use all 26 probabilities, including the ones off the list.
  function thermostat(root, { probabilities, temperature }) {
    if (location.pathname.endsWith("/print.html")) return;
    const plot = element("div", undefined, "tr-plot");
    plot.setAttribute("aria-live", "polite");
    plot.setAttribute("aria-atomic", "true");
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), loss = element("span");
    head.append(title, loss);
    plot.append(head);
    const first = bar(plot, "guess", "N · first guess");
    const actual = bar(plot, "match", "U · true letter");
    const third = bar(plot, "third", "D · third guess");
    const rest = bar(plot, "others", "Other 23 together");
    const note = element("p");
    plot.append(note);
    root.append(plot);
    const draw = temperatureDial(plot, () => temperature, (t, value) => {
      const p = scaleProbabilities(probabilities, t);
      const other = p.reduce((s, v, i) => [13, 20, 3].includes(i) ? s : s + v, 0);
      title.textContent = `T = ${value}`;
      loss.textContent = `Row log loss ↓ ${number(-Math.log(p[20]), 3)}`;
      for (const [update, v] of [[first, p[13]], [actual, p[20]], [third, p[3]], [rest, other]]) {
        update(v, v < 0.0001 ? "<0.01%" : v > 0.9999 ? ">99.99%" : `${number(100 * v, 2)}%`);
      }
      const kind = t === 1 ? "Original probabilities" : t === temperature ? "Fitted on 2,963 separate letters" :
        t < 1 ? "Sharper example" : "Softer example";
      note.textContent = `${kind}. N still ranks first and U second. The last bar combines 23 classes.`;
    });
    draw();
    root.hidden = false;
  }
  function digitGrid(parent) {
    const grid = element("div", undefined, "tr-pixels");
    grid.setAttribute("aria-hidden", "true");
    const pixels = Array.from({ length: 64 }, () => element("span"));
    grid.append(...pixels);
    parent.append(grid);
    return ink => pixels.forEach((pixel, i) => { pixel.style.opacity = ink[i] / 16; });
  }
  function choicePanel(root, draw) {
    // Let the select handle its own navigation keys before mdBook does.
    root.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    return panel(root, draw);
  }
  function probabilityBars(plot, n, digits) {
    const half = .005 / (10 ** digits);
    return Array.from({ length: n }, () => {
      const fill = bar(plot, "guess"), row = plot.lastChild;
      return (shown, label, p, correct) => {
        row.hidden = !shown;
        if (!shown) return;
        const percent = p > 0 && p < half ? `<${number(200 * half, digits)}%` :
          p < 1 && p >= 1 - half ? `>${number(100 - 200 * half, digits)}%` : `${number(p * 100, digits)}%`;
        fill(p, percent, label, correct ? "match" : "guess");
      };
    });
  }
  function digitShortlist(root, { images, hits, rows, bytes, full }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = choicePanel(root, draw);
    const image = choose("Validation image", images.map(({ row }) => [row, `Image ${row}`]));
    const size = choose("Guesses per image", hits.map((_, i) => [i + 1, i + 1]));
    image.value = "414";
    size.value = "2";
    const preview = element("div", undefined, "tr-digit-example");
    const ink = digitGrid(preview);
    const details = element("div"), title = element("strong"), members = element("p"), result = element("p");
    details.append(title, members, result);
    preview.append(details);
    plot.append(preview);
    const bars = probabilityBars(plot, hits.length, 2);
    const score = element("strong", undefined, "tr-size"), cost = element("p");
    plot.append(score, cost);
    function draw() {
      const { row, actual, winners, pixels, ranked } = images[image.selectedIndex];
      const k = Number(size.value), rank = ranked.findIndex(([digit]) => digit === actual) + 1;
      ink(pixels);
      title.textContent = `Image ${row} · true digit ${actual}`;
      members.textContent = `First choices for seeds 42, 7 and 123: ${winners.join(", ")}.`;
      result.textContent = `The mean puts ${actual} at rank ${rank}. ` +
        (rank <= k ? "It’s on the list." : "It’s outside the list.");
      ranked.forEach(([digit, p], i) => bars[i](i < k,
        `${i + 1}. Digit ${digit}` + (digit === actual ? " · correct" : ""), p, digit === actual));
      const change = bytes[k - 1] - full;
      score.textContent = `Top ${k} accuracy ↑ · ${hits[k - 1]} of ${rows} images (${number(100 * hits[k - 1] / rows, 2)}%)`;
      cost.textContent = `CSV ↓ · ${number(bytes[k - 1])} bytes. That’s ${number(Math.abs(change))} bytes ` +
        `${change < 0 ? "less" : "more"} than the full prediction file. Bars run from 0% to 100%.`;
    }
    draw();
    root.hidden = false;
  }
  function sectionLists(root, { names, examples }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = choicePanel(root, draw);
    const reader = choose("Validation visitor", examples.map(({ row }) => [row, `Visitor ${number(row)}`]));
    const models = ["Seed 42", "Seed 7", "Seed 123", "Mean", "XGBoost"];
    const model = choose("Model", models.map(name => [name, name]));
    const size = choose("Suggestions", names.map((_, i) => [i + 1, i + 1]));
    model.value = "Mean";
    size.value = "3";
    const title = element("strong"), history = element("p", undefined, "tr-meaning");
    plot.append(title, history);
    const bars = probabilityBars(plot, names.length, 3);
    const outcome = element("strong", undefined, "tr-size"), third = element("p");
    plot.append(outcome, third, element("p", "Bars run from 0% to 100% of the full distribution."));
    function draw() {
      const { row, actual, history: clicks, top, probabilities } = examples[reader.selectedIndex];
      const k = Number(size.value), p = probabilities[model.selectedIndex];
      const order = values => names.map((_, i) => i).sort((a, b) => values[b] - values[a] || a - b);
      const ranked = order(p), rank = ranked.indexOf(actual) + 1;
      title.textContent = `Visitor ${number(row)} · first five requests`;
      history.textContent = clicks.map(id => names[id]).join(" → ");
      ranked.forEach((id, i) => bars[i](i < k,
        `${i + 1}. ${names[id]}` + (id === actual ? " · correct" : ""), p[id], id === actual));
      outcome.textContent = `Next: ${names[actual]} · ${model.value} ranks it ${rank} of ${names.length}. ` +
        (rank <= k ? "It’s on the list." : "It’s outside the list.");
      const id = top[3][2], places = probabilities.slice(0, 3).map(v => order(v).indexOf(id) + 1);
      third.textContent = `Mean’s third choice is ${names[id]}. Seeds 42, 7 and 123 rank it ` +
        `${places[0]}, ${places[1]} and ${places[2]}, respectively.`;
    }
    draw();
    root.hidden = false;
  }
  function classAllocations(root, fixtures) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = choicePanel(root, draw);
    const dataset = choose("Data and model", fixtures.map(f => [`${f.dataset}-${f.mode}`, `${f.dataset} · ${f.mode}`]));
    const request = choose("Input and batch", fixtures[0].cases.map(c => [`${c.route}-${c.batch}`, `${c.route} · ${c.batch}`]));
    const metric = choose("Measure", [["allocated_bytes", "Allocated bytes"], ["requests", "Heap requests"]]);
    dataset.value = "MSNBC-Mean";
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const count = element("p", undefined, "tr-meaning");
    plot.append(heading, count);
    const owned = bar(plot, "text", "Owned"), session = bar(plot, "network", "Session");
    const reduction = element("strong", undefined, "tr-size"), setup = element("p"), scale = element("p");
    plot.append(reduction, setup, scale);
    function draw() {
      const f = fixtures[dataset.selectedIndex], c = f.cases[request.selectedIndex];
      const field = metric.value, [a, b] = c[field];
      const format = x => number(x) + (field === "requests" ? "" : " B");
      const max = Math.max(...f.cases.flatMap(r => r[field]));
      const last = f.rows - (c.calls - 1) * c.batch;
      title.textContent = `${metric.selectedOptions[0].text} in one pass`;
      count.textContent = `${number(f.rows)} rows · top ${f.k} · ${number(c.calls)} calls` +
        (last < c.batch ? ` · ${last} ${last === 1 ? "row" : "rows"} in the final call` : "");
      owned(a / max, format(a));
      session(b / max, format(b));
      reduction.textContent = `Session saves ${format(a - b)} (${number(100 * (a - b) / a, b / a < .001 ? 4 : 2)}%), including setup.`;
      const peak = f.peak_rss_bytes == null ? "unavailable" : `${number(f.peak_rss_bytes / 1048576, 2)} MiB`;
      setup.textContent = `${number(c.requests[1])} requests for ${number(f.buffer_bytes)} buffer bytes at setup. ` +
        `Zero further requests. Process peak for setup and both APIs: ${peak}.`;
      scale.textContent = `Scale: 0 to ${format(max)} across all ten ${f.dataset} · ${f.mode} inputs.`;
    }
    draw();
    root.hidden = false;
  }
  function rowGroups(root, fixtures) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = choicePanel(root, draw);
    const dataset = choose("Dataset", fixtures.map(f => [f.dataset, f.dataset]));
    const input = choose("Input", [["dense", "Dense"], ["csr", "CSR"]]);
    const batch = choose("Rows per batch", [["32", "32"], ["512", "512"], ["whole", "Whole file"]]);
    const metric = choose("Measure", [
      ["retained_bytes", "Retained bytes"], ["allocated_bytes", "Allocated bytes"],
      ["requests", "Heap requests"], ["scored", "Rows scored"], ["input_bytes", "Scorer input bytes"],
    ]);
    dataset.value = "MSNBC";
    input.value = "csr";
    batch.value = "whole";
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const count = element("p", undefined, "tr-meaning");
    plot.append(heading, count);
    const all = bar(plot, "text", "All rows"), shared = bar(plot, "network", "Grouped");
    const change = element("strong", undefined, "tr-size"), decision = element("p");
    const labels = element("p"), peak = element("p");
    plot.append(change, decision, labels, peak);
    function draw() {
      const f = fixtures[dataset.selectedIndex];
      const n = batch.value === "whole" ? f.rows : Number(batch.value);
      const c = f.cases.find(r => r.batch === n && r.route === input.selectedOptions[0].text);
      const key = metric.value, [a, b] = c.costs[key], max = Math.max(a, b);
      const format = v => number(v) + (key.endsWith("_bytes") ? " B" : "");
      title.textContent = metric.selectedOptions[0].text +
        (key === "retained_bytes" ? " · largest answer" : " · one pass");
      count.textContent = `${number(f.rows)} lists delivered · top ${f.k} hits ↑ ${number(f.hits)} · ` +
        (c.calls === 1 ? "one call" : `${number(c.calls)} calls · ${number(c.tail[0])} in the last batch`);
      all(a / max, format(a));
      shared(b / max, format(b));
      const lower = key.endsWith("_bytes") ? "less" : "fewer";
      change.textContent = a === b ? "Both methods use the same amount." :
        `Grouped: ${format(Math.abs(b - a))} ${b < a ? lower : "more"} (${number(100 * Math.abs(b - a) / a, 2)}%).`;
      decision.textContent = (c.qualified ? "Halved all three storage costs." : "Missed the 50% cutoff on at least one storage cost.") +
        ` Calls with no repeats: ${number(c.fallback)} of ${number(c.calls)}.`;
      labels.textContent = c.conflicts
        ? `${number(c.conflicts)} groups have different labels across ${number(c.affected)} rows. ` +
          `Copying the first label would change ${number(c.changed)} outcomes and give a false hit count of ${number(c.copied)}.`
        : "No group has conflicting labels in these batches.";
      const rss = f.peak_rss_bytes == null ? "unavailable" : `${number(f.peak_rss_bytes / 1048576, 2)} MiB`;
      peak.textContent = `Process peak for both methods and all ${f.dataset} batches: ${rss}. Scale: 0 to ${format(max)} for this pair.`;
    }
    draw();
    root.hidden = false;
  }
  function digitTemperature(root, fits) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, () => draw());
    const seed = choose("Seed", fits.map(f => [f.seed, f.seed]));
    const example = choose("Test example", [[0, "First mistake"], [1, "Same guess, correct"]]);
    const together = element("optgroup");
    together.label = "Both move together at fitted T";
    example.append(together);
    const fit = () => fits[seed.selectedIndex];
    let current;
    const preview = element("div", undefined, "tr-digit-example");
    const showDigit = digitGrid(preview);
    const details = element("div"), row = element("strong"), answer = element("p"), penalty = element("p");
    details.append(row, answer, penalty);
    preview.append(details);
    plot.append(preview);
    const first = bar(plot, "guess"), next = bar(plot, "match"), rest = bar(plot, "rest", "Other 8 together");
    const note = element("p");
    plot.append(note);
    const percent = p => p > 0 && p < 5e-9 ? "<0.000001%" :
      p < 1 && p >= 1 - 5e-9 ? ">99.999999%" : `${number(100 * p, 6)}%`;
    const loss = p => number(Math.max(0, -Math.log(Math.max(p, 1e-15))), 9);
    const draw = temperatureDial(plot, () => fit().temperature, (t, value) => {
      if (current !== fit()) {
        const previous = example.selectedIndex;
        const sameRow = current?.examples[previous]?.row;
        current = fit();
        const rows = current.examples.slice(2);
        together.replaceChildren(...rows.map(({ row, actual }, i) =>
          new Option(`Row ${row} · true ${actual}`, i + 2)));
        example.selectedIndex = previous < 2 ? previous :
          2 + Math.max(0, rows.findIndex(r => r.row === sameRow));
      }
      const { raw, scaled, actual, winner, pixels: ink, row: index } = current.examples[example.selectedIndex];
      const p = t === fit().temperature ? scaled : scaleProbabilities(raw, t);
      const correct = winner === actual;
      const other = correct ? raw.indexOf(Math.max(...raw.filter((_, i) => i !== winner))) : actual;
      const remaining = p.reduce((sum, v, i) => i === winner || i === other ? sum : sum + v, 0);
      showDigit(ink);
      row.textContent = `Test row ${index} · T = ${value}`;
      answer.textContent = `True digit ${actual} · guessed ${winner} · ${correct ? "correct" : "miss"}`;
      penalty.textContent = `Row log loss ↓ ${loss(raw[actual])} → ${loss(p[actual])}`;
      first(p[winner], percent(p[winner]), `${winner} · first guess`, correct ? "match" : "guess");
      next(p[other], percent(p[other]), `${other} · ${correct ? "runner-up" : "true digit"}`, correct ? "third" : "match");
      rest(remaining, percent(remaining));
      const source = t === fit().temperature ? "Fitted on 405 other digits" :
        t === 1 ? "Original mean of three members" : "Illustration only";
      const changes = digit => `Probability of ${digit}: ${percent(raw[digit])} → ${percent(p[digit])}. `;
      note.textContent = `${source}. ` + (correct ? "" : changes(winner)) + changes(actual) +
        "Each bar runs from 0% to 100%.";
    });
    draw();
    root.hidden = false;
  }
  function temperatureQuality(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", [["Digits", "Digits"], ["Spambase", "Spambase"]]);
    const split = choose("Score on", [["test", "Test"], ["calibration", "Calibration"]]);
    const seed = choose("Seed", [[3, "Mean"], [0, "42"], [1, "7"], [2, "123"]]);
    const metric = choose("Measure", [["log_loss", "Log loss"], ["brier_score", "Brier score"],
      ["accuracy", "Accuracy"], ["ece", "ECE"]]);
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong"), direction = element("span");
    heading.append(title, direction);
    const note = element("p", undefined, "tr-meaning");
    plot.append(heading, note);
    const modes = [["raw", "Raw"], ["scaled", "Scaled"], ["sklearn", "scikit-learn"]];
    const bars = modes.map(([id, label]) => [id, bar(plot, id, label)]);
    const delta = element("strong", undefined, "tr-size"), scale = element("p");
    plot.append(delta, scale);
    function draw() {
      const both = rows.filter(s => s.name === data.value);
      const s = both.find(r => r.split === split.value);
      const i = Number(seed.value), v = s.scores[i], key = metric.value;
      const higher = key === "accuracy", pct = higher || key === "ece";
      const format = x => pct ? `${number(x * 100, 6)}%` : number(x, 11);
      const max = higher ? 1 : Math.max(...both.flatMap(r => r.scores.flatMap(q => modes.map(([id]) => q[id][key]))));
      title.textContent = `${s.name} · ${metric.selectedOptions[0].text}`;
      direction.textContent = higher ? "↑ Higher is better" : "↓ Lower is better";
      note.textContent = `${number(s.rows)} ${s.split} rows · ` + (i === 3 ? "mean of three scores" :
        `seed ${seed.selectedOptions[0].text} · native T = ${number(s.temperatures[i], 5)}`);
      for (const [id, update] of bars) update(v[id][key] / max, format(v[id][key]));
      const change = v.scaled[key] - v.raw[key];
      delta.textContent = change === 0 ? "Raw and Scaled agree." :
        `Scaled is ${pct ? `${number(100 * Math.abs(change), 6)} percentage points` :
          `${number(100 * Math.abs(change) / v.raw[key], 2)}%`} ${change < 0 ? "lower" : "higher"} than Raw.`;
      scale.textContent = `Scale: 0 to ${format(max)} across both splits and all seeds for this dataset. ` +
        (s.split === "test" ? "All temperatures were fixed before testing." : "Both calibrators fitted on these rows.");
    }
    draw();
    root.hidden = false;
  }
  // Some datasets are single-request controls. Offer only measured
  // combinations and preserve the batch size when the new route permits.
  const sharedRoutes = { dense: "Dense", csr: "CSR", rows: "Rows", row: "Direct" };
  function sharedRequest(choose, rows, primary) {
    const dataset = choose("Dataset", ["Spambase", "Digits", "Airfoil"].map(d => [d, d]));
    const output = choose("Prediction", []), input = choose("Input · batch", []);
    const route = r => `${r.route}-${r.batch}`;
    const kind = r => `${r.scaled ? "scaled" : "raw"}-${r.k ? "top" : "full"}`;
    let previous, prediction, data, options;
    return () => {
      if (previous !== dataset.value) {
        data = rows.filter(r => r.dataset === dataset.value);
        const last = output.value || (primary && kind(primary));
        const top = data.find(r => r.k)?.k;
        const choices = dataset.value === "Airfoil" ? [new Option("Value", "raw-full")] :
          ["Scaled", "Raw"].flatMap(mode => [
            new Option(`${mode} · full`, `${mode.toLowerCase()}-full`),
            new Option(`${mode} · top ${top}`, `${mode.toLowerCase()}-top`),
          ]).filter(o => data.some(r => kind(r) === o.value));
        output.replaceChildren(...choices);
        output.disabled = choices.length === 1;
        if (choices.some(o => o.value === last)) output.value = last;
      }
      if (previous !== dataset.value || prediction !== output.value) {
        previous = dataset.value;
        prediction = output.value;
        options = data.filter(r => kind(r) === prediction);
        const last = input.value || (primary ? route(primary) : "dense-1");
        input.replaceChildren(...options.map(r => new Option(`${sharedRoutes[r.route]} · ${r.batch}`, route(r))));
        input.disabled = options.length === 1;
        const next = [last, last.replace("dense", "csr")].find(id => options.some(r => route(r) === id));
        if (next) input.value = next;
      }
      return options[input.selectedIndex];
    };
  }
  function categoryRequest(choose, rows) {
    const buckets = choose("Hash buckets", [...new Set(rows.map(r => r.buckets))].map(n => [n, number(n)]));
    buckets.value = "256";
    const output = choose("Prediction", [["mean", "Mean"], ["top", "Top 1"], ["member", "Member 1"]]);
    const input = choose("Input · batch", []);
    const id = r => `${r.route}-${r.batch}`;
    let previous;
    return () => {
      const options = rows.filter(r => r.buckets === Number(buckets.value) && r.output === output.value);
      if (previous !== output.value) {
        previous = output.value;
        const last = input.value;
        input.replaceChildren(...options.map(r => new Option(`${sharedRoutes[r.route]} · ${r.batch}`, id(r))));
        // Member 1 has no Direct call. Keep the batch size when changing routes.
        const keep = options.find(r => id(r) === last) || options.find(r => id(r) === last.replace(/^\w+/, "rows"));
        if (keep) input.value = id(keep);
      }
      return options[input.selectedIndex];
    };
  }
  function sharedScratch(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const categories = root.hasAttribute("data-shared-categories");
    const { choose, plot } = choicePanel(root, draw);
    const selected = categories ? categoryRequest(choose, rows) : sharedRequest(choose, rows);
    const metric = choose("Measure", [["allocated_bytes", "Allocated bytes"], ["requests", "Heap requests"],
      ["max_answer_bytes", "Largest answer"]]);
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const count = element("p", undefined, "tr-meaning");
    plot.append(heading, count);
    const after = categories ? "Active IDs" : "Reuse";
    const before = bar(plot, "text", categories ? "Dense scratch" : "Before"), reuse = bar(plot, "network", after);
    const change = element("strong", undefined, "tr-size"), answer = element("p"), scale = element("p");
    plot.append(change, answer, scale);
    const bytes = n => `${number(n)} B`;
    function draw() {
      const c = selected(), group = categories ? "buckets" : "dataset";
      const data = rows.filter(r => r[group] === c[group]);
      const key = metric.value, [a, b] = c[key];
      const max = Math.max(...data.flatMap(r => r[key]));
      const format = key === "requests" ? x => number(x) : bytes;
      const last = c.rows - (c.calls - 1) * c.batch;
      title.textContent = key === "max_answer_bytes" ? "Largest answer in one call" :
        `${metric.selectedOptions[0].text} in one pass`;
      count.textContent = (categories ? `${number(c.columns)} fitted columns · ` : "") +
        `${number(c.rows)} rows · ${number(c.calls)} calls` +
        (last < c.batch ? ` · ${last} rows in the final call` : "");
      before(a / max, format(a));
      reuse(b / max, format(b));
      change.textContent = a === b ? "Both builds used the same amount." :
        `${metric.selectedOptions[0].text} fell by ${number(100 * (a - b) / a, 2)}% with ${after}.`;
      const perRow = c.allocated_bytes[1] / c.rows;
      answer.textContent = `The ${after} answer uses ${number(perRow)} heap bytes per row. ` +
        `${number(c.batch)} × ${number(perRow)} = ${bytes(c.max_answer_bytes[1])} in the largest call.`;
      if (categories) {
        answer.textContent += c.affected ?
          ` Each call skips one ${number(c.columns * 4)}-byte input buffer.` :
          c.buckets === 128 && c.route.startsWith("row") ?
            " The input already fits inline." : " The caller supplied an encoded matrix.";
      }
      const scope = categories ? `inputs and outputs at ${number(c.buckets)} buckets` : `${c.dataset} inputs and outputs`;
      scale.textContent = `Scale: 0 to ${format(max)} across all ${scope}.`;
    }
    draw();
    root.hidden = false;
  }
  function classRequest(choose, rows) {
    // All eight fixtures have the same ten routes. Keep the current
    // input and batch when switching from one classifier to another.
    const fixtures = new Map();
    for (const row of rows) {
      const key = `${row.dataset}-${row.mode}`;
      if (!fixtures.has(key)) fixtures.set(key, []);
      fixtures.get(key).push(row);
    }
    const model = choose("Data and model", Array.from(fixtures, ([key, [s]]) =>
      [key, `${s.dataset} · ${s.mode}`]));
    model.value = "MSNBC-Mean";
    const request = choose("Input and batch", fixtures.get(model.value).map(s =>
      [`${s.route}-${s.batch}`, `${sharedRoutes[s.route]} · ${s.batch}`]));
    return () => fixtures.get(model.value)[request.selectedIndex];
  }
  function batchSpeed(root, rows) {
    const classes = root.hasAttribute("data-class-speed");
    const residual = root.hasAttribute("data-residual");
    const percent = x => x == null ? "unavailable" : `${x > 0 ? "+" : ""}${number(x, 2)}%`;
    return pairedProcesses(root, rows, {
      pick: classes ? classRequest : choose => sharedRequest(choose, rows, rows.find(r => r.primary)),
      control: classes ? "Owned" : residual ? "Generic" : "Before",
      after: classes ? "Session" : residual ? "Fixed" : "Reuse",
      name: s => `${s.dataset}${classes ? ` · ${s.mode} · top ${s.k}` : ""} · ${sharedRoutes[s.route]} · ` +
        (s.batch === 1 ? "one row" : `up to ${s.batch} rows`),
      size: s => {
        const total = `${number(s.rows * s.passes)} rows in ${number(s.calls)} warm calls per process`;
        if (!classes && !residual) return total;
        const last = s.rows - (s.calls_per_pass - 1) * s.batch;
        return total + (last < s.batch ? ` · ${last} ${last === 1 ? "row" : "rows"} in the last call of each pass` : "");
      },
      verdict: s => {
        const peak = s.peak_mib?.paired_delta;
        const memory = peak == null ? "unavailable" : `${peak > 0 ? "+" : ""}${number(peak, 3)} MiB`;
        const rule = `Speed rule: ${s.result}. Across six pairs: warm time ${percent(s.warm_change_percent)} ` +
          `(${s.warm_ns.wins} wins), p99 ${percent(s.p99_change_percent)}, peak RAM ${memory}.`;
        if (!residual) return rule;
        const scope = s.primary ? "Primary" : s.dataset === "Spambase" ? "Width 48" : "Control · no 48-wide block";
        return `${scope} · ${rule} In a separate pass, each build requested ${number(s.allocated_bytes)} bytes ` +
          `in ${number(s.requests)} heap requests for ${number(s.rows)} rows.`;
      },
      measures: {
        warm_ns: ["Warm call", "µs", 4, false, .001],
        rows_per_second: ["Rows/s", "rows/s", 1, true],
        calls_per_second: ["Calls/s", "calls/s", 1, true],
        p50_ns: ["Typical · p50", "µs", 4, false, .001],
        p95_ns: ["p95", "µs", 4, false, .001],
        p99_ns: ["p99", "µs", 4, false, .001],
        peak_mib: ["Peak RAM", "MiB", 3],
        load_us: ["Load and prep", "ms", 4, false, .001],
        ...(classes ? { session_setup_ns: ["Session setup", "µs", 4, false, .001] } : {}),
        first_ns: ["First call", "µs", 4, false, .001],
        wall_ms: ["Wall time", "ms", 3],
      },
    });
  }
  // A matching index in each per_shuffle vector uses the same donor rows.
  // Keep the axis fixed through all ten draws, including the mean view.
  function shuffles(root, examples) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const dataset = choose("Validation data", [[0, "Auto MPG"], [1, "Car Evaluation"],
      [2, "Online Retail"], [3, "Microsoft Web"]]);
    const round = choose("Paired shuffle", [[0, "Mean of all ten"],
      ...Array.from({length: 10}, (_, i) => [i + 1, `Shuffle ${i + 1}`])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    plot.append(heading);
    const original = bar(plot, "original", "Original");
    const left = bar(plot, "left", ""), right = bar(plot, "right", "");
    const both = bar(plot, "match", "Both together");
    const query = bar(plot, "control", "Query fields");
    const rows = plot.querySelectorAll(".tr-bar");
    const note = element("p", undefined, "tr-meaning"), scope = element("p");
    plot.append(note, scope);
    function draw() {
      const i = dataset.selectedIndex;
      const { baseline, groups } = examples[i];
      const ranking = baseline.kind === "ranking";
      const base = ranking ? baseline.ndcg_at_10 : baseline.rmse;
      const digits = i === 3 ? 5 : ranking ? 4 : 2;
      const units = ranking ? "" : " mpg";
      const max = ranking ? 1 : Math.ceil(base + Math.max(...groups.flatMap(g => g.per_shuffle)));
      const delta = g => +round.value ? g.per_shuffle[round.value - 1] : g.loss_increase;
      const display = (set, change) => {
        const value = base + (ranking ? -change : change);
        set(value / max, number(value, digits) + units);
      };
      const [a, b, labelA, labelB] = [
        ["weight", "horsepower", "Weight", "Horsepower"],
        ["seats", "safety", "Seats", "Safety"],
        ["similarity", "co_purchase", "Text similarity", "Co-purchase"],
        ["text", "cosine", "Text similarity", "Co-visit cosine"],
      ][i];
      const find = key => groups.find(g => g.features.join(",") === key);
      const joint = find(`${a},${b}`);
      title.textContent = ranking ? "NDCG@10 ↑ higher is better" : "RMSE ↓ lower is better";
      count.textContent = `${number(baseline.rows)} validation rows`;
      rows[1].firstChild.textContent = labelA;
      rows[2].firstChild.textContent = labelB;
      display(original, 0);
      display(left, delta(find(a)));
      display(right, delta(find(b)));
      display(both, delta(joint));
      rows[4].hidden = i !== 1;
      if (i === 1) display(query, delta(find("price,doors,boot")));
      const change = number(delta(joint), digits) + units;
      const when = +round.value ? `In shuffle ${round.value}` : "On average";
      note.textContent = `${when}, moving both inputs together ${ranking ? "lowered NDCG@10" : "raised RMSE"} by ${change}.`;
      scope.textContent = [
        "Each shuffle moves measurements among the same 58 cars. Fuel economy stays with its original row.",
        "Each search has 36 cars. Price, doors and boot size are fixed inside a search, so moving all three changes nothing.",
        "Products trade scores within one shopper’s list. Only the 1,161 shoppers who bought a catalog item contribute to NDCG.",
        `Shuffling text alone ${delta(find(a)) < 0 ? "raised" : "lowered"} NDCG@10 by ${number(Math.abs(delta(find(a))), digits)}. Shuffle 8 is the only round where text alone hurt the score.`,
      ][i];
    }
    draw();
    root.hidden = false;
  }
  // Each pair ran the same request in two fresh processes. A round number
  // selects a timing pair, not one of the ten shuffles inside each process.
  function queryReuse(root, results) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const dataset = choose("Ranking data", [["msweb", "Microsoft Web"], ["repeat", "Web · repeat"],
      ["retail", "Online Retail"], ["cars", "Car Evaluation"], ["wide", "Synthetic · 1k"]]);
    const request = choose("Inputs tested", [["context", "Context only"], ["all", "Singles"], ["focused", "Groups"]]);
    const threads = choose("Threads", [[1, "1"], [4, "4"]]);
    const round = choose("Timing pair", [[0, "Medians"], ...Array.from({length: 6}, (_, i) => [i + 1, `Pair ${i + 1}`])]);
    const descriptions = {
      msweb: ["Visible area count", "Eight inputs", "Text, cosine and both together"],
      retail: ["Number of distinct products bought before the window", "Six inputs", "Text, co-purchases and both together"],
      cars: ["Price, doors and boot size together", "Six inputs", "Seats, safety, both and the three search fields"],
      wide: ["A number and a category together", "Four inputs", "Four single inputs and the two candidate signals together"],
    };
    const about = element("p", undefined, "tr-meaning");
    plot.append(about);
    const panels = ["Wall time", "Peak RAM"].map(label => {
      const heading = element("div", undefined, "tr-plot-heading");
      heading.append(element("strong", label), element("span", "↓ Lower is better"));
      plot.append(heading);
      return [bar(plot, "original", "Row reuse"), bar(plot, "match", "+ Query reuse")];
    });
    const note = element("p", undefined, "tr-meaning");
    const detail = element("p");
    plot.append(note, detail);
    function draw() {
      const { pairs, medians, faster, paired_ms } = results[dataset.value][request.value][threads.value];
      const pair = +round.value;
      const values = pair ? pairs[pair - 1] : medians;
      const reversed = dataset.value === "repeat";
      const description = descriptions[reversed ? "msweb" : dataset.value][request.selectedIndex];
      about.textContent = description + (request.value === "all" ? ", one at a time." : ".") +
        (request.value === "context" ? " All ten shuffles gave exactly zero change in NDCG@10." : " Ten shuffles per input set.");
      // Hold each zero-based scale steady when switching between pairs.
      panels.forEach(([before, after], i) => {
        const start = 2 * i;
        const max = Math.max(...pairs.flatMap(p => p.slice(start, start + 2)));
        const label = x => number(x, i ? 2 : 3) + (i ? " MiB" : " ms");
        const a = values[start], b = values[start + 1];
        before(a / max, label(a));
        after(b / max, label(b));
      });
      const delta = 100 * (values[1] / values[0] - 1);
      const label = pair ? `Pair ${pair}` : "Medians";
      note.textContent = `${label} · wall time ${delta > 0 ? "+" : ""}${number(delta, 2)}% with query reuse. Faster in ${faster} of 6 pairs.`;
      const first = (pair % 2 === 1) !== reversed ? "Row reuse" : "Query reuse";
      detail.textContent = pair ? `${first} ran first. Both processes produced identical reports.`
        : `Median change within pairs: ${paired_ms > 0 ? "+" : ""}${number(paired_ms, 3)} ms. Each bar shows a separate median.`;
    }
    draw();
    root.hidden = false;
  }
  // The occupied bands and their populations can change after calibration.
  function reliability(root, models) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const seed = choose("Model seed", models.map(m => [m.seed, m.seed]));
    const scores = choose("Probabilities", [["original", "Original"], ["scaled", "Scaled"]]);
    const band = choose("Confidence band", []);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    head.append(title, count);
    plot.append(head);
    const confidence = bar(plot, "guess", "Mean confidence");
    const accuracy = bar(plot, "match", "Accuracy");
    const gap = element("p", undefined, "tr-meaning");
    const overall = element("p");
    plot.append(gap, overall);
    let displayed;
    function draw() {
      const model = models[seed.selectedIndex];
      const bins = model[scores.value];
      if (displayed !== bins) {
        const saved = band.value || "0.8";
        band.replaceChildren();
        for (const { lower, upper } of bins) {
          const limit = upper === 1 ? "100%" : `<${number(100 * upper)}%`;
          band.add(new Option(`${number(100 * lower)}% to ${limit}`, lower));
        }
        band.value = saved;
        if (band.selectedIndex < 0) band.selectedIndex = bins.length - 1;
        displayed = bins;
      }
      const b = bins[band.selectedIndex];
      const delta = b.mean_confidence - b.accuracy;
      title.textContent = `${number(Math.round(b.rows * b.accuracy))} of ${number(b.rows)} correct`;
      count.textContent = scores.value === "original" ? "T = 1" : `T = ${number(model.temperature, 4)}`;
      confidence(b.mean_confidence, `${number(b.mean_confidence * 100, 2)}%`);
      accuracy(b.accuracy, `${number(b.accuracy * 100, 2)}%`);
      gap.textContent = `Mean confidence is ${number(Math.abs(delta) * 100, 2)} percentage points ` +
        `${delta >= 0 ? "above" : "below"} accuracy in this band.`;
      const n = bins.reduce((s, x) => s + x.rows, 0);
      const ece = bins.reduce((s, x) => s + x.rows * Math.abs(x.mean_confidence - x.accuracy), 0) / n;
      overall.textContent = `All ${number(n)} letters · ${bins.length} occupied bands · ` +
        `expected calibration error ↓ ${number(100 * ece, 3)} percentage points.`;
    }
    draw();
    root.hidden = false;
  }
  // The Bookshelf notebook measures each batch and pooling rule in Rust.
  function formats(root, records) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const batch = choose("Compare training with", [
      ["candidates", "9 candidates"], ["validation", "9 validation rows"],
      ["extra", "Candidates + ebook + blank"],
    ]);
    const minimum = choose("Minimum training count", [[1, "1"], [2, "2 · recipe"], [20, "20"], [21, "21"]]);
    minimum.value = "2";
    const heading = element("div", undefined, "tr-plot-heading");
    const scope = element("span");
    heading.append(element("strong", "Book formats"), scope);
    const groups = element("ul");
    plot.append(heading, groups);
    const formats = [["Print", 20], ["Audio", 19], ["Braille", 1]].map(([name, count]) => {
      const item = element("li");
      const channel = element("span");
      item.append(element("b", `${name} · ${count}`), channel);
      groups.append(item);
      return { item, count, channel };
    });
    const raw = bar(plot, "raw", "Raw TV");
    const encoded = bar(plot, "encoded", "Encoded TV");
    const note = element("p", undefined, "tr-meaning");
    const counts = element("p");
    plot.append(note, counts);
    function draw() {
      const v = records.find(r => r.batch === batch.value && r.minimum === minimum.value);
      scope.textContent = `40 training rows · ${v.rows} incoming`;
      for (const { item, count, channel } of formats) {
        const pooled = count < +v.minimum;
        item.classList.toggle("pooled", pooled);
        channel.textContent = pooled ? "Rare group" : "Own input";
      }
      raw(+v.raw, `${number(100 * v.raw, 2)}%`);
      encoded(+v.encoded, `${number(100 * v.encoded, 2)}%`);
      const hidden = 100 * (v.raw - v.encoded);
      note.textContent = hidden > 0
        ? `Pooling hides ${number(hidden, 2)} percentage points of the shift.`
        : "The full change in shares is still visible after encoding.";
      counts.textContent = `Rare group: ${v.train_rare}/40 training rows and ${v.rare}/${v.rows} incoming rows. ` +
        `Incoming blanks: ${v.missing}. Unseen formats: ${v.unseen}.`;
    }
    draw();
    root.hidden = false;
  }
  function rankPairs(root, { diners, epochs, columns }) {
    const { choose, plot } = panel(root, draw);
    const epoch = choose("Epoch", epochs.map((_, i) => [i, `${i + 1} of ${epochs.length}`]));
    const update = choose("Update within epoch", []);
    const scope = element("p", undefined, "tr-rank-scope");
    scope.setAttribute("role", "status");
    const nav = element("div", undefined, "tr-rank-nav");
    const back = action("Previous pair", () => show(slider.valueAsNumber - 1));
    const next = action("Next pair", () => show(slider.valueAsNumber + 1));
    const slider = element("input");
    Object.assign(slider, { type: "range", min: "1", step: "1" });
    slider.setAttribute("aria-label", "Pair in training order");
    slider.addEventListener("input", () => show(slider.valueAsNumber));
    nav.append(slider, back, next);
    root.addEventListener("keydown", event => {
      // Keep native selection and scrubbing keys out of mdBook's chapter shortcuts.
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    plot.before(scope, nav);

    const context = element("div", undefined, "tr-print-context");
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), position = element("span");
    heading.append(title, position);
    const cards = element("div", undefined, "tr-rank-cards");
    const note = element("p", undefined, "tr-rank-note");
    const differences = element("ul", undefined, "tr-rank-differences");
    plot.append(context, heading, cards, note, differences);

    let order, diner;
    function draw() {
      if (order !== epochs[epoch.value]) {
        order = epochs[epoch.value];
        const saved = update.selectedIndex;
        update.replaceChildren(...order.map((id, i) =>
          new Option(`${i + 1} of ${order.length} · ${diners[id].group}`, i)));
        update.selectedIndex = Math.max(0, Math.min(saved, order.length - 1));
      }
      diner = diners[order[update.value]];
      const n = diner.venues.length, total = n * (n - 1) / 2;
      const count = diner.pairs.length;
      scope.textContent = `${n} venues make ${total} possible ${total === 1 ? "pair" : "pairs"}. ` +
        (total === count ? "No grades tie, so RankNet uses every pair." :
          `RankNet skips ${total - count} with equal grades and uses ${count}.`);
      context.textContent = `Epoch ${epoch.selectedIndex + 1} · Update ${update.selectedIndex + 1}`;
      title.textContent = `Diner ${diner.group}`;
      slider.max = count;
      slider.disabled = count === 1;
      show(1);
    }
    function show(k) {
      const count = diner.pairs.length;
      if (k < 1 || k > count) return;
      slider.value = k;
      position.textContent = `Pair ${k} of ${count}`;
      slider.setAttribute("aria-valuetext", position.textContent);
      back.setAttribute("aria-disabled", String(k === 1));
      next.setAttribute("aria-disabled", String(k === count));
      // Keep accumulation order and absolute CSV IDs. Only the lookups are local.
      const rows = diner.pairs[k - 1];
      rows.forEach((row, side) => {
        const old = cards.children[side];
        if (old?.dataset.row === String(row)) return;
        const i = row - diner.first_row;
        const card = element("div");
        card.dataset.row = row;
        card.append(element("b", side ? "Lower rated" : "Preferred"),
          element("strong", `Venue ${diner.venues[i]}`),
          element("span", `Grade ${diner.grades[i]} · CSV row ${row}`));
        if (old) old.replaceWith(card);
        else cards.append(card);
      });
      const [a, b] = rows.map(row => diner.features[row - diner.first_row]);
      const n = diner.input_differences[k - 1];
      note.textContent = n === 0
        ? `All ${columns.length} inputs match. The ratings differ, but the network has no information to tell these venues apart.`
        : `${n} of ${columns.length} inputs differ. Compare the preferred venue with the lower-rated one:`;
      const value = (v, column) => column === "franchise" && v ? (v === "t" ? "yes" : "no") : v || "missing";
      differences.replaceChildren();
      columns.forEach((column, i) => {
        if (a[i] === b[i]) return;
        const item = element("li"), label = column.replaceAll("_", " ");
        item.append(element("b", `${label[0].toUpperCase()}${label.slice(1)}: `),
          `${value(a[i], column)} vs ${value(b[i], column)}`);
        differences.append(item);
      });
      differences.hidden = n === 0;
    }
    draw();
    root.hidden = false;
  }
  // Same features, different grades. Always compare unrounded scores within
  // a single fit; changing the model can move both scores arbitrarily.
  function dining(root, { pairs, visits, designs, seeds }) {
    const { choose, plot } = panel(root, draw);
    const pair = choose("Validation pair", pairs.map(([a], i) => [i, `${i + 1} · Diner ${visits[a].diner}`]));
    const recipe = choose("Inputs", designs.map((name, i) => [i, name]));
    const seed = choose("Seed", seeds.map(s => [s, s]));
    recipe.value = "1";
    root.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    const head = element("div", undefined, "tr-plot-heading");
    const outcome = element("strong"), context = element("span");
    head.append(outcome, context);
    const cards = element("div", undefined, "tr-rank-cards");
    const note = element("p", undefined, "tr-rank-note");
    const track = element("div", undefined, "tr-dining-track");
    track.setAttribute("aria-hidden", "true");
    const parts = ["right", "tied", "wrong"].map(name => element("span", undefined, name));
    track.append(...parts);
    const summary = element("p");
    plot.append(head, cards, note, track, summary);

    function draw() {
      const i = pair.selectedIndex, model = recipe.selectedIndex;
      const fit = seed.selectedIndex * designs.length + model;
      const rows = pairs[i].map(id => visits[id]);
      const [a, b] = rows.map(v => v.scores[fit]);
      const correct = a > b, tied = a === b;
      outcome.textContent = tied ? "Scores tied" : correct ? "Preferred venue ahead" : "Lower-rated venue ahead";
      context.textContent = `Pair ${i + 1} · ${rows[0].diner} · ${designs[model]} · Seed ${seed.value}`;
      const score = x => !tied && number(a, 6) === number(b, 6) ? String(x) : number(x, 6);
      cards.replaceChildren(...rows.map((v, side) => {
        const card = element("div");
        const cuisine = v.match === null ? "Missing venue tags" : v.match ? "Cuisine match" : "No cuisine match";
        card.append(element("b", side ? "Lower rated" : "Preferred"),
          element("strong", `Venue ${v.id}`),
          element("span", `Grade ${v.grade} · Row ${pairs[i][side]}`),
          element("span", `${number(v.km, 3)} km`),
          element("span", cuisine),
          element("b", `Score ${score(v.scores[fit])}`));
        return card;
      }));
      const sameTag = Boolean(rows[0].match) === Boolean(rows[1].match);
      const missingVsNo = sameTag && rows[0].match !== rows[1].match;
      note.textContent = model === 0 ? "The original network sees neither distance nor cuisine. Its eight inputs match exactly."
        : model === 2 && missingVsNo ? "One venue has missing tags. The other has no match. Both get a zero, so the inputs still tie."
        : model === 2 && sameTag ? "Both venues get the same cuisine flag. The network still sees identical inputs."
        : tied ? "The added inputs differ, but the network assigned equal scores."
        : `The added inputs differ. The higher score ${correct ? "agrees" : "disagrees"} with the diner’s ratings.`;
      const counts = [0, 0, 0];
      for (const [high, low] of pairs) {
        const delta = visits[high].scores[fit] - visits[low].scores[fit];
        counts[1 - Math.sign(delta)]++;
      }
      parts.forEach((part, j) => part.style.width = `${100 * counts[j] / pairs.length}%`);
      summary.textContent = `All ${pairs.length} original ties · ${counts[0]} right · ${counts[1]} tied · ${counts[2]} wrong`;
    }
    draw();
    root.hidden = false;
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
  // One triangle of the distinct buyer counts, with supports on the diagonal.
  function neighbors(root, { names, shared }) {
    const { choose, plot } = panel(root, draw);
    const labels = names.map(s => s.charAt(0) + s.slice(1).toLowerCase());
    const item = choose("Starting product", labels.map((s, i) => [i, `${i} · ${s}`]));
    item.value = "82";
    const minimum = choose("Min. shared buyers", [1, 10, 25, 50, 100, 250].map(n => [n, n]));
    const sort = choose("Rank by", [["cosine", "Cosine"], ["buyers", "Shared buyers"]]);
    const title = element("strong");
    const head = element("div", undefined, "tr-plot-heading");
    head.append(title, element("span", "Through July 2011"));
    const note = element("p", undefined, "tr-meaning");
    plot.append(head, note);
    const slots = Array.from({length: 3}, () => {
      const button = element("button");
      button.type = "button";
      const name = element("span");
      const value = element("strong");
      const track = element("span", undefined, "tr-track");
      track.setAttribute("aria-hidden", "true");
      const fill = element("span");
      const detail = element("small");
      track.append(fill);
      button.append(name, value, track, detail);
      button.addEventListener("click", () => {
        item.value = button.value;
        draw();
        item.focus({ preventScroll: true });
      });
      plot.append(button);
      return (row, rank, cosine, support) => {
        button.hidden = !row;
        if (!row) return;
        const { id, score, both, buyers } = row;
        button.value = id;
        name.textContent = `${rank} · ${labels[id]} →`;
        value.textContent = cosine ? number(score, 4) : `${both} shared`;
        fill.dataset.model = cosine ? "sparse" : "dense";
        fill.style.width = 100 * (cosine ? score : both / support) + "%";
        const formula = `${both} / √(${support} × ${buyers})`;
        detail.textContent = cosine ? `${both} shared · ${buyers} buyers · ${formula}`
          : `${buyers} buyers · cosine ${formula} = ${number(score, 4)}`;
      };
    });
    function draw() {
      const i = Number(item.value);
      const support = shared[i][i];
      const cosine = sort.value === "cosine";
      const rows = [];
      for (let id = 0; id < names.length; id++) {
        const both = shared[Math.max(i, id)][Math.min(i, id)];
        if (i === id || both < Number(minimum.value)) continue;
        const buyers = shared[id][id];
        // Match the two float32 rounding steps of the Rust worker.
        const score = Math.fround(both / Math.fround(Math.sqrt(support * buyers)));
        rows.push({ id, score, both, buyers });
      }
      const key = cosine ? "score" : "both";
      rows.sort((a, b) => b[key] - a[key] || a.id - b.id);
      title.textContent = `${labels[i]} · ${support} buyers`;
      const scale = cosine ? "Cosine runs from 0 to 1." : `A full bar means all ${support} buyers bought both.`;
      note.textContent = rows.length
        ? `Showing ${Math.min(3, rows.length)} of ${rows.length} matches. ${scale} Select a product to follow its links.`
        : "No product meets this minimum. Lower the buyer count to see more matches.";
      slots.forEach((show, j) => show(rows[j], j + 1, cosine, support));
    }
    draw();
    root.hidden = false;
  }
  // Toy lists: mug, teapot and scales have IDs 0, 1, 2. Round each
  // reciprocal vote to float32 before summing, as in CsrMatrix::fuse_ranks.
  function votes(root) {
    const { choose, plot } = panel(root, draw);
    const weights = [1, 2, 3, 4].map(w => [w, w]);
    const text = choose("Text weight", weights);
    const buyers = choose("Buyer weight", weights);
    const constant = choose("Constant", [60, 10, 1, 0].map(c => [c, c]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    head.append(title, element("span", "↑ Highest score wins"));
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(head, meaning);
    const names = ["Mug", "Teapot", "Scales"];
    const bars = names.map(name => bar(plot, "text", name));
    const parts = Array.from(plot.querySelectorAll(".tr-track"), track => {
      const part = element("span");
      part.dataset.model = "hybrid";
      track.append(part);
      return part;
    });
    const note = element("p");
    plot.append(note);
    function draw() {
      const a = +text.value, b = +buyers.value, c = +constant.value;
      const left = [Math.fround(a / (c + 1)), Math.fround(a / (c + 2)), 0];
      const right = [0, Math.fround(b / (c + 2)), Math.fround(b / (c + 1))];
      const sums = left.map((x, i) => Math.fround(x + right[i]));
      const high = Math.max(...sums);
      const tie = sums.filter(v => v === high).length > 1;
      title.textContent = `${names[sums.indexOf(high)]} first${tie ? " · tie on votes" : ""}`;
      meaning.textContent = `The teapot earns ${a}/${c + 2} from text and ${b}/${c + 2} from buyers. The mug gets ${a}/${c + 1} and the scales get ${b}/${c + 1}.`;
      bars.forEach((update, i) => {
        update(left[i] / high, number(sums[i], 5));
        parts[i].style.width = `${100 * right[i] / high}%`;
      });
      note.textContent = `Copper: text. Green: shared buyers. ${tie ? "Ties favor the smaller ID: mug 0, teapot 1, scales 2." : "The longest bar is the winning score."}`;
    }
    draw();
    root.hidden = false;
  }
  function hybrid(root, { studies, compact_rerank }) {
    const { choose, plot } = panel(root, draw);
    const rules = { text: "Text", buyers: "Buyers", hybrid: "Hybrid" };
    const metrics = {
      recall: ["Recall", "What share of each buyer’s purchases did the list find?"],
      hit_rate: ["Hit rate", "What share of buyers got at least one match?"],
      ndcg: ["NDCG", "How close was the order to ideal? Purchases near the top earn more credit."],
      mrr: ["MRR", "How early was the first match? First scores 1, second ½, a miss zero."],
      precision: ["Precision", "What share of each returned list was purchased?"],
      hits: ["Matches", "How many distinct shopper–product purchases did the lists find?"],
      groups_with_hit: ["Buyers hit", "How many buyers got at least one match?"],
      catalog_coverage: ["Coverage", "What share of the catalog appeared in at least one list?"],
      returned: ["Items listed", "How many slots were filled across all shoppers?"],
      lists_shorter_than_k: ["Short lists", "How many shoppers received fewer than the requested number of items?"],
      retrieve_seconds: ["Retrieval time", "Build the search index or buyer graph and retrieve candidates. Hybrid includes both searches and fusion.", 1000, "ms"],
      wall_seconds: ["Wall time", "Start the process, prepare the data, retrieve, evaluate, check scores and exit.", 1000, "ms"],
      peak_at_exit_bytes: ["Peak RAM", "Highest resident memory of the entire process, measured at exit.", 1 / 1048576, "MiB"],
    };
    const catalog = choose("Catalog", studies.map((s, i) =>
      [i, `${number(s.results[0].report.history.columns)} products`]).reverse());
    const period = choose("Window", [[2, "Aug–Sep"], [1, "Jun–Jul"], [0, "Apr–May"]]);
    const metric = choose("Measure", Object.entries(metrics).map(([key, [name]]) => [key, name]));
    const view = choose("Show", []);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), direction = element("span");
    head.append(title, direction);
    const meaning = element("p", undefined, "tr-meaning");
    const note = element("p");
    plot.append(head, meaning);
    const bars = Object.entries(rules).map(([key, label]) => {
      const update = bar(plot, key, label);
      const row = plot.lastElementChild;
      return (name, color, value, formatted) => {
        row.firstChild.textContent = name;
        row.querySelector(".tr-track span").dataset.model = color;
        update(value, formatted);
      };
    });
    plot.append(note);
    function draw() {
      const { report, trials } = studies[catalog.value].results[period.value];
      const { outcomes, history, controls } = report;
      const key = metric.value;
      const [label, explanation, multiplier, unit] = metrics[key];
      const timing = !!unit;
      if (view.dataset.timing !== String(timing)) {
        view.dataset.timing = String(timing);
        const opts = timing ? [[0, "Median"], [1, "Run 1"], [2, "Run 2"], [3, "Run 3"]]
          : [["50", "Top 50"], ["10", "Top 10"], ["text", "Match text"], ["buyers", "Match buyers"], ["nn", "RankNet · 10"]];
        view.replaceChildren(...opts.map(([v, name]) => new Option(name, v)));
      }
      if (!timing) {
        view.options[4].disabled = history.columns !== 128 || report.start !== 243;
        if (view.selectedOptions[0].disabled) view.value = "50";
      }
      const mode = view.value;
      const sample = `${number(history.columns)} products · ${period.selectedOptions[0].text}`;
      meaning.textContent = explanation;
      if (timing) {
        const rows = +mode ? trials.filter(t => t.round === +mode) : trials;
        const values = Object.keys(rules).map(name => rows.filter(t => t.method === name)
          .map(t => t[key] * multiplier).sort((a, b) => a - b)[+mode ? 0 : 1]);
        title.textContent = `${label} · ${sample}`;
        direction.textContent = "↓ Lower is better";
        Object.entries(rules).forEach(([name, text], i) => bars[i](text, name,
          values[i] / Math.max(...values), `${number(values[i], 2)} ${unit}`));
        const scope = +mode ? `Run ${mode}: ${rows.map(t => rules[t.method]).join(" → ")}.` : "Median of three fresh processes per method.";
        note.textContent = `${scope} Up to 50 per shopper, before RankNet. The length checks ran separately.`;
        return;
      }
      const paired = mode === "text" || mode === "buyers";
      const k = mode === "10" || mode === "nn" ? 10 : 50;
      const index = k === 10 ? 0 : 1;
      const all = ["catalog_coverage", "returned", "lists_shorter_than_k"].includes(key);
      const percent = ["catalog_coverage", "hit_rate", "precision", "recall"].includes(key);
      const count = ["hits", "groups_with_hit", "returned", "lists_shorter_than_k"].includes(key);
      const data = mode === "nn" ? compact_rerank : outcomes;
      const entries = paired
        ? [[rules[mode], mode, data[mode].quality], ["Matched", "matched", controls[mode]], ["Hybrid", "hybrid", data.hybrid.quality]]
        : Object.entries(rules).map(([name, text]) => [text, name, data[name].quality]);
      const values = entries.map(([, , q]) => (all ? q.exposure : q.ranking.at_k)[index][key]);
      const max = count ? Math.max(1, ...values) : 1;
      title.textContent = `${label}@${k} · ${sample}`;
      direction.textContent = all ? (key === "catalog_coverage" ? "↑ Wider exposure" : "All shoppers") : "↑ Higher is better";
      entries.forEach(([name, color], i) => bars[i](name, color, values[i] / max,
        percent ? `${number(100 * values[i], 2)}%` : number(values[i], count ? 0 : 4)));
      const { groups, skipped_zero_gain } = data.hybrid.quality.ranking;
      const scope = all ? `${number(groups)} lists, including nonbuyers.` : `${number(groups - skipped_zero_gain)} buyers out of ${number(groups)} shoppers.`;
      const hint = paired ? `Matched trims the hybrid to each shopper’s ${rules[mode].toLowerCase()} list length. Hybrid keeps up to 50.`
        : mode === "nn" ? "One RankNet model reranked each pool of up to 50." : "Before RankNet. Only the 128-product August window also has neural results.";
      note.textContent = `${scope} ${hint}`;
    }
    draw();
    root.hidden = false;
  }
  // Keep a common scale across rounds so a slow trial stays visible when
  // switching from a single measurement to the median.
  function indexing(root, { studies }) {
    const methods = { matrices: "Matrices", serial: "1 thread", parallel: "4 threads" };
    const median = values => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
    const measures = {
      repeat: ["Repeat search", "Middle time of passes 2, 3 and 4 within each process.", t => median(t.reused_seconds)],
      start: ["Build + first", "Add build and first search within each process before taking the median.", t => t.build_seconds + t.first_seconds],
      build: ["Build index", "Build the buyer graph, transpose the product vectors and start any worker threads.", t => t.build_seconds],
      first: ["First search", "Pass 1 after building the index. All searches include combining both lists.", t => t.first_seconds],
      second: ["Pass 2", "First repeat with the same shoppers and index.", t => t.reused_seconds[0]],
      third: ["Pass 3", "Second repeat with the same shoppers and index.", t => t.reused_seconds[1]],
      fourth: ["Pass 4", "Last repeat. Quality checks run after this timer stops.", t => t.reused_seconds[2]],
      wall: ["Wall time", "Process start to exit, including input, build, four searches and verification.", t => t.wall_seconds],
      ram: ["Peak RAM", "Highest resident memory of the entire process, measured at exit.", t => t.peak_at_exit_bytes],
    };
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", studies.map((s, i) =>
      [i, `${number(s.results[0].report.history.columns)} products`]).reverse());
    const metric = choose("Measure", Object.entries(measures).map(([key, [title]]) => [key, title]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const meaning = element("p", undefined, "tr-meaning");
    const detail = element("p");
    head.append(title, element("span", "↓ Lower is better"));
    plot.append(head, meaning);
    const bars = Object.entries(methods).map(([id, label]) => bar(plot, id, label));
    plot.append(detail);

    let selected = 0;
    const rounds = studies[0].results[0].trials.length / bars.length;
    const controls = element("div", undefined, "tr-rounds");
    controls.setAttribute("role", "group");
    controls.setAttribute("aria-label", "Inspect a benchmark round");
    const top = element("div");
    function button(i, label) {
      const b = element("button", label);
      b.type = "button";
      b.addEventListener("click", () => { selected = i; draw(); });
      return b;
    }
    const reset = button(0, "Median");
    top.append(element("strong", "Pick a round"), reset);
    controls.append(top);
    const buttons = Array.from({ length: rounds }, (_, i) => {
      const b = button(i + 1, i + 1);
      const group = element("span");
      group.setAttribute("aria-hidden", "true");
      for (const id of Object.keys(methods)) {
        const fill = element("span");
        fill.dataset.model = id;
        group.append(fill);
      }
      b.prepend(group);
      controls.append(b);
      return b;
    });
    root.append(controls, element("p", "Left to right: Matrices, 1 thread, 4 threads. All bars start at zero.", "tr-round-key"));
    function draw() {
      const { report, trials } = studies[catalog.value].results[0];
      const [label, explanation, read] = measures[metric.value];
      const ram = metric.value === "ram";
      const format = x => `${number(x, 2)} ${ram ? "MiB" : "ms"}`;
      const rows = Object.keys(methods).map(id => trials.filter(t => t.method === id)
        .map(t => read(t) * (ram ? 1 / 1048576 : 1000)));
      const max = Math.max(...rows.flat());
      const scope = selected ? `Round ${selected}` : `Median of ${rounds}`;
      title.textContent = `${label} · ${scope}`;
      meaning.textContent = explanation;
      bars.forEach((update, i) => {
        const v = selected ? rows[i][selected - 1] : median(rows[i]);
        update(v / max, format(v));
      });
      const order = trials.filter(t => t.round === selected).map(t => methods[t.method]);
      const wins = rows[2].filter((v, i) => v < rows[0][i] && v < rows[1][i]).length;
      const reading = selected ? `Run order: ${order.join(" → ")}.`
        : `Four threads had the lowest ${ram ? "peak" : "time"} in ${wins} of ${rounds} rounds.`;
      detail.textContent = `${reading} Same ${number(report.candidates.nonzero)} scores for ${number(report.history.rows)} shoppers.`;
      reset.setAttribute("aria-pressed", String(!selected));
      buttons.forEach((b, i) => {
        const values = rows.map(row => row[i]);
        const summary = Object.values(methods).map((name, j) => `${name}: ${format(values[j])}`);
        b.title = `Round ${i + 1}. ${summary.join(", ")}`;
        b.setAttribute("aria-label", b.title);
        b.setAttribute("aria-pressed", String(selected === i + 1));
        Array.from(b.firstChild.children).forEach((fill, j) => {
          fill.style.height = `${100 * values[j] / max}%`;
        });
      });
    }
    draw();
    root.hidden = false;
  }
  // Count whole requests at or below a deadline, including exact ties.
  // The Rust verifier computes the counts from integer nanoseconds.
  function deadlines(root, { studies, us }) {
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", studies.map(({ products }, i) => [i, `${number(products)} products`]).reverse());
    const size = choose("Shoppers per call", [4, 1, 16].map(n => [n, n]));
    const deadline = choose("Deadline", us.map(n => [n, `${number(n)} µs`]));
    deadline.value = "100";
    const measure = choose("Measure", [["met", "On time"], ["late", "Late calls"]]);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const direction = element("span");
    const context = element("p", undefined, "tr-meaning");
    head.append(title, direction);
    plot.append(head, context);
    const rows = Object.entries({ serial: "Serial", session: "Session", parallel: "Parallel" })
      .map(([method, label]) => {
        const row = element("div", undefined, "tr-deadline");
        const update = bar(row, method, label);
        const note = element("p");
        row.append(note);
        plot.append(row);
        return { row, method, update, note };
      });
    const key = element("p");
    plot.append(key);
    function draw() {
      const { products, cases } = studies[catalog.value];
      const batch = Number(size.value);
      const late = measure.value === "late";
      const group = cases.filter(c => c.batch === batch);
      const limit = deadline.selectedIndex;
      const calls = group[0].calls * group[0].met.length;
      const results = group.map(({ method, met, calls: perRound }) => {
        const passed = met.reduce((sum, round) => sum + round[limit], 0);
        const good = met.filter(round => 100 * round[limit] >= 99 * perRound).length;
        return { method, passed, missed: calls - passed, good, rounds: met.length };
      });
      const max = Math.max(1, ...results.map(r => r.missed));
      title.textContent = `${late ? "Later than" : "Finished within"} ${number(us[limit])} µs`;
      direction.textContent = late ? "↓ Lower is better" : "↑ Higher is better";
      context.textContent = `${number(products)} products · ${batch} shopper${batch === 1 ? "" : "s"} per call · ${number(calls)} calls per method`;
      for (const { row, method, update, note } of rows) {
        const result = results.find(r => r.method === method);
        row.hidden = !result;
        if (!result) continue;
        const { passed, missed, good, rounds } = result;
        const pct = 100 * passed / calls;
        const rate = missed && pct > 99.99 ? ">99.99%" : passed && pct < 0.01 ? "<0.01%" : `${number(pct, 2)}%`;
        if (late) update(missed / max, number(missed));
        else update(passed / calls, rate);
        note.textContent = `${number(passed)} on time · ${number(missed)} late · At least 99% on time in ${good} of ${rounds} rounds.`;
      }
      key.textContent = late ? "Bars start at zero and scale to the largest late count in this view."
        : "A full bar is 100%. Switch to Late calls to compare small differences.";
    }
    draw();
    root.hidden = false;
  }
  function adaptiveRequests(root, studies) {
    pairedProcesses(root, studies, {
      task: "Call", after: "Adaptive",
      name: ({ method, batch }) => `${method[0].toUpperCase()}${method.slice(1)} · ${batch} shopper${batch === 1 ? "" : "s"}`,
      size: s => `${number(50208 / s.batch)} calls per process`,
      measures: {
        p50_us: ["Typical · p50", "µs", 3],
        p95_us: ["p95", "µs", 3],
        p99_us: ["p99", "µs", 3],
        p999_us: ["p99.9", "µs", 3],
        late_percent: ["Over 100 µs", "%", 3],
        rows_per_second: ["Throughput", "shoppers/s", 0, true],
        wall_seconds: ["Process time", "s", 3],
        peak_mib: ["Peak RAM", "MiB", 3],
      },
    });
  }
  function csvCosts(root, studies) {
    pairedProcesses(root, studies, {
      task: "Input and task", after: "Reuse",
      name: s => s.name, size: s => `${number(s.rows)} rows`,
      measures: { wall_ms: ["Wall time", "ms", 3], peak_mib: ["Peak RAM", "MiB", 3] },
    });
  }
  // These are distinct shopper–product–day events from the bundled CSV.
  // The matrix holds the whole request. A session holds one row at a time.
  // This eight-ticket fixture starts each line with three unquoted integers.
  // Ignore its free-text note. The Rust importer handles general CSV quoting.
  function purchaseTickets(root, source) {
    if (location.pathname.endsWith("/print.html")) return;
    const events = source.trim().split(/\r?\n/).slice(1).map(line => line.split(",", 3).map(Number));
    const { choose, plot } = panel(root, draw);
    const shopper = choose("Shopper", [[7, "7"], [8, "8"], [9, "9 · no purchases"], ["all", "All earlier buyers"]]);
    const before = choose("Before day", Array.from({ length: 9 }, (_, d) => [d, d]));
    before.value = "5";
    const n = events.length;
    const { slider, count } = rangeControl(root, "Input limit", "maximum purchase records", draw,
      { min: 0, max: n, value: n }, [["Stop at duplicate", 3], ["One short", n - 1], ["All eight", n]]);
    plot.setAttribute("aria-live", "off");
    const status = element("strong"), list = element("ol"), csv = element("pre"), flags = element("code");
    const labels = element("p", undefined, "tr-meaning");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    list.setAttribute("aria-label", "Receipts in file order, starting at record 1");
    csv.setAttribute("aria-label", "Purchase counts returned by history");
    const cards = events.map(([id, item, day], i) => {
      const card = element("li"), note = element("b");
      card.append(element("small", `#${i + 1} · ID ${id}`),
        element("span", `Day ${day} · ${item ? "Bag" : "Pot"}`), note);
      list.append(card);
      return { card, note };
    });
    plot.append(status, list, csv, labels, element("p", "Flags for the history example:"), flags);
    function draw() {
      const limit = +slider.value, day = +before.value, id = +shopper.value;
      const all = shopper.value === "all";
      count.textContent = `${limit} of ${n} records`;
      slider.setAttribute("aria-valuetext", count.textContent);
      const past = new Map();
      if (!all) past.set(id, [new Set(), new Set()]);
      events.forEach(([buyer, item, date], i) => {
        let state;
        if (i === limit) state = "Over limit";
        else if (i > limit) state = "Unread";
        else if (limit < n) state = "Read";
        else if (!all && id !== buyer) state = "Other ID";
        else if (date >= day) state = "Too late";
        else {
          if (!past.has(buyer)) past.set(buyer, [new Set(), new Set()]);
          const dates = past.get(buyer)[item];
          state = dates.has(date) ? "Duplicate" : "Counted";
          dates.add(date);
        }
        const { card, note } = cards[i];
        note.textContent = card.dataset.state = state;
      });
      const mode = all ? "--all-shoppers" : `--shopper ${id}`;
      flags.textContent = `--data examples/tickets --products 3 --max-events ${limit} --counts-before ${day} ${mode}`;
      labels.hidden = true;
      labels.textContent = "";
      csv.hidden = limit < n || !past.size;
      if (csv.hidden) {
        csv.textContent = "";
        status.textContent = limit < n ? `Record ${limit + 1} exceeds the input limit. No index or CSV returned.` :
          `No purchases before day ${day}. The index is ready, but there are no earlier buyers to export.`;
        return;
      }
      const ids = [...past.keys()].sort((a, b) => a - b);
      const rows = ids.flatMap((buyer, row) => past.get(buyer).flatMap((dates, item) =>
        dates.size ? [`${row},${buyer},${item},${dates.size}.0`] : []));
      csv.textContent = `row,shopper,item,days\n${rows.length ? rows.join("\n") : `0,${id},,`}`;
      if (all) {
        const bytes = 8 * (ids.length * 2 + 1 + rows.length);
        const future = ids.map(buyer => new Set(events.filter(([i, , d]) =>
          buyer === i && d >= day && d < day + 3).map(([, item]) => item)));
        const cells = future.reduce((sum, items) => sum + items.size, 0);
        const detail = future.map((items, i) => {
          const names = ["pot", "bag"].filter((_, item) => items.has(item));
          return `ID ${ids[i]}: ${names.join(" and ") || "none"}`;
        });
        status.textContent = `${ids.length} ${ids.length === 1 ? "buyer" : "buyers"} before day ${day} · IDs and counts: ${bytes} bytes on a 64-bit host.`;
        labels.textContent = `Later labels for days ${day}–${day + 2} · ${detail.join(" · ")}. With labels: ${bytes + 8 * (ids.length + 1 + cells)} bytes.`;
        labels.hidden = false;
        return;
      }
      const days = past.get(id);
      const total = dates => `${dates.size} ${dates.size === 1 ? "day" : "days"}`;
      status.textContent = `ID ${id} before day ${day} · Pot: ${total(days[0])} · Bag: ${total(days[1])}.`;
    }
    draw();
    root.hidden = false;
  }
  function historyRows(root, events) {
    if (location.pathname.endsWith("/print.html")) return;
    const ids = [0, 3976, 0], name = i => `Row ${i} · ID ${ids[i]}`;
    const { choose, plot } = panel(root, draw);
    const row = choose("Preview CSV for", ids.map((_, i) => [i, name(i)]));
    row.value = "1";
    const budget = choose("Byte budget", [
      ["exact", "Matrix · exact fit"], ["fixed", "Matrix · 416 bytes"], ["short", "Matrix · 1 byte short"],
      ["session", "Session · exact fit"], ["session-short", "Session · 1 byte short"],
    ]);
    const { slider, count } = rangeControl(root, "Before", "first day to exclude", draw,
      { min: 0, max: 365, value: 304 }, [["1 April", 121], ["1 October", 304], ["Day 364", 364], ["Day 365", 365]]);
    const date = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "numeric", month: "long", year: "numeric" });
    const max = Math.max(...ids.map(id => new Set(events.filter(e => e[1] === id).map(e => e[2])).size));
    const heading = element("div", undefined, "tr-plot-heading");
    heading.append(element("strong", "Distinct products per row"), element("span", `Scale: 0 to ${max}`));
    plot.append(heading);
    const bars = ids.map((_, i) => bar(plot, i === 1 ? "repeats" : "hybrid", name(i)));
    const size = element("p", undefined, "tr-meaning"), result = element("strong");
    const flags = element("code"), args = element("p");
    args.append("Flags for 64-bit hosts: ", flags);
    plot.append(size, result, args);
    const csv = element("pre");
    csv.tabIndex = 0;
    // Keep the scrollable CSV outside the live region.
    root.append(csv);
    function draw() {
      const day = +slider.value, i = row.selectedIndex;
      count.textContent = `${date.format(Date.UTC(2010, 11, 1 + day))} · day ${day}`;
      slider.setAttribute("aria-valuetext", count.textContent);
      const rows = ids.map((id, j) => {
        const counts = new Map();
        for (const [d, shopper, product] of events) {
          if (d < day && shopper === id) counts.set(product, (counts.get(product) || 0) + 1);
        }
        bars[j](counts.size / max, counts.size);
        return counts;
      });
      const cells = rows.reduce((n, r) => n + r.size, 0);
      const session = budget.value.startsWith("session");
      const bytes = session ? 128 * 12 : (ids.length + 1 + cells) * 8;
      const limit = budget.value === "fixed" ? 416 : bytes - Number(budget.value.endsWith("short"));
      size.textContent = session
        ? `128 products × (4 bytes per counter + 8 per result slot) = ${number(bytes)} bytes. Reuse this space for each row.`
        : `64-bit host: 4 offsets + ${cells} stored counts at 8 bytes each = ${bytes} bytes.`;
      const gap = bytes - limit;
      result.textContent = gap > 0 ? `${gap} ${gap === 1 ? "byte" : "bytes"} short. No CSV written.` :
        `${gap === 0 ? "Exact fit" : `${-gap} bytes spare`}. ${name(i)}: ${rows[i].size || "no"} ${rows[i].size === 1 ? "product" : "products"}.`;
      flags.textContent = `--counts-before ${day} --shopper ${ids.join(",")} --${session ? "session" : "max"}-bytes ${limit}`;
      csv.hidden = gap > 0;
      csv.setAttribute("aria-label", `CSV for ${name(i)}`);
      const prefix = `${i},${ids[i]},`;
      const lines = [...rows[i]].sort(([a], [b]) => a - b).map(([id, days]) => `${prefix}${id},${days}.0`);
      csv.textContent = gap > 0 ? "" : `row,shopper,item,days\n${lines.length ? lines.join("\n") : prefix + ","}`;
      csv.scrollTop = 0;
    }
    draw();
    root.hidden = false;
  }
  // Five cutoffs of the bundled example. Changing k takes a prefix of
  // the checked top ten and changes the session's reserved result slots.
  function liveList(root, { days, names }) {
    if (location.pathname.endsWith("/print.html")) return;
    const ids = [0, 3976, 0];
    const { choose, plot } = panel(root, draw);
    const row = choose("Preview row", ids.map((id, i) => [i, `Row ${i} · ID ${id}`]));
    row.value = "1";
    const date = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "numeric", month: "short" });
    const before = choose("Before day", days.map(({ day }) => [day,
      `${day} · ${date.format(Date.UTC(2010, 11, day + 1))}`]));
    const precision = choose("Index", [["f32", "Float32"], ["int8", "Int8"]]);
    const layout = choose("Search by", [["rows", "Product rows"], ["postings", "Word lists"]]);
    const budget = choose("Caller budget", [["exact", "Exact fit"], ["short", "1 byte short"]]);
    const { slider, count } = rangeControl(root, "Places", "maximum results per shopper", draw,
      { min: 1, max: 10, value: 5 }, [["First only", 1], ["Top 4", 4], ["Top 5", 5], ["Top 10", 10]]);
    // Announce the outcome, not the entire list or command on every edit.
    plot.setAttribute("aria-live", "off");
    const status = element("div"), result = element("strong"), scope = element("p");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    status.append(result, scope);
    const list = element("ol"), unit = element("p", "Cosine ↑ · from 0 to 1 for these product names");
    list.setAttribute("aria-label", "Ranked suggestions with product IDs and cosine scores");
    const space = element("p"), flags = element("code");
    plot.append(status, unit, list, space, flags);
    function draw() {
      const s = days[before.selectedIndex], id = ids[row.selectedIndex], i = ids.indexOf(id);
      const k = +slider.value, short = budget.value === "short";
      const inverted = layout.value === "postings", float = precision.value === "f32";
      const scratch = inverted ? 128 * (float ? 8 : 4) : 233 * (float ? 4 : 1);
      const search = scratch + k * 40;
      const bytes = 1536 + 1864 + s.active * 8 + search;
      const hits = short ? [] : s[precision.value][i].slice(0, k);
      count.textContent = k;
      result.textContent = `Row ${row.value} · ID ${id} · ` + (short ? "1 byte short. No CSV written."
        : !s.seen[i] ? "no_profile · No purchases before this day."
        : !hits.length ? "no_candidates · No eligible products."
        : `ok · ${hits.length} ${hits.length === 1 ? "suggestion" : "suggestions"}`);
      scope.textContent = `${s.seen[i]} bought before · ${s.active} active · ${s.eligible[i]} active and unseen · ${number(bytes)} caller bytes needed`;
      list.hidden = unit.hidden = !hits.length;
      list.replaceChildren(...hits.map(([item, score], rank) => {
        const card = element("li");
        card.dataset.item = item;
        const title = element("span", names[item]);
        title.append(element("small", `ID ${item}`));
        const value = number(score, 5);
        card.setAttribute("aria-label", `Rank ${rank + 1}, ${names[item]}, ID ${item}, cosine ${value}`);
        card.style.setProperty("--score", `${100 * score}%`);
        card.append(element("b", rank + 1), title, element("strong", value));
        return card;
      }));
      space.textContent = `${number(bytes)} bytes needed: 1,536 history + 1,864 profile + ${number(s.active * 8)} IDs + ${number(search)} search. ` +
        `Search uses ${number(scratch)} bytes for ${inverted ? "128 product sums" : "233 word weights"} and ${k * 40} for the top ${k}.`;
      flags.textContent = `--before ${s.day} --shopper ${ids.join(",")} --precision ${precision.value}` +
        `${inverted ? " --inverted" : ""} --top-k ${k} --max-bytes ${bytes - Number(short)}`;
    }
    draw();
    root.hidden = false;
  }
  // One real query, traversed in column order. The score and rank always
  // come from the complete Rust search, never from a prefix of the lists.
  function postingLists(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { names, lists } = data, eligible = new Set(data.eligible);
    const total = lists.reduce((sum, [, , ids]) => sum + ids.length, 0);
    const { choose, plot } = panel(root, draw);
    const precision = choose("Index", [["f32", "Float32"], ["int8", "Int8"]]);
    const rank = choose("Final rank", data.f32.map((_, i) => [i + 1, i + 1]));
    const step = term => lists.findIndex(([, word]) => word === term) + 1;
    const { slider, count } = rangeControl(root, "Words visited", "query prefix in column order", draw,
      { min: 0, max: lists.length, value: step("heart") },
      [["Start", 0], ["Bottle", step("bottle")], ["Cakestand", step("cakestand")],
       ["Heart", step("heart")], ["All words", lists.length]]);
    plot.setAttribute("aria-live", "off");
    const status = element("div"), heading = element("div", undefined, "tr-plot-heading");
    const term = element("strong"), tally = element("span"), caption = element("p"), prefix = element("p");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    heading.append(term, tally);
    status.append(heading, caption, prefix);
    const products = element("ul");
    plot.append(status, products);
    const visits = bar(plot, "text", "Posting visits"), distinct = bar(plot, "reference", "Distinct IDs");
    const matches = bar(plot, "match", "Eligible IDs");
    const title = element("strong", undefined, "tr-size"), trace = element("p"), flags = element("code");
    plot.append(title, trace, flags);
    function draw() {
      const n = +slider.value, hits = data[precision.value], [id, score] = hits[rank.selectedIndex];
      const [column, word, ids] = n ? lists[n - 1] : [null, "", []];
      const previous = lists.slice(0, Math.max(0, n - 1)).flatMap(([, , products]) => products);
      const seen = new Set(previous), touched = new Set([...previous, ...ids]);
      const shared = [...touched].filter(item => eligible.has(item)).length;
      const path = lists.filter(([, , group]) => group.includes(id)).map(([, token]) => token);
      const sum = previous.length + ids.length;
      count.textContent = `${n} / ${lists.length}`;
      slider.setAttribute("aria-valuetext", n ? `${n} of ${lists.length}: ${word}` : "Start, no words visited");
      term.textContent = n ? `“${word}” · column ${column}` : "No words visited";
      tally.textContent = `${ids.length} ${ids.length === 1 ? "product" : "products"} on this list`;
      caption.textContent = `So far: ${sum} visits, ${touched.size} distinct IDs, ${shared} eligible. ` +
        `Final rank ${rank.value}: ID ${id}, cosine ${number(score, 6)}.`;
      const kept = hits.filter(([, cosine]) => cosine > 0).length;
      prefix.textContent = `Positive only: ${kept} of ${hits.length} results. ` +
        (score > 0 ? `ID ${id} stays at rank ${rank.value}.` : `ID ${id} drops out at zero cosine.`);
      products.setAttribute("aria-label", n ? `Product IDs for ${word}` : "Empty list");
      products.hidden = !ids.length;
      products.replaceChildren(...ids.map(item => {
        const state = !eligible.has(item) ? "Excluded" : seen.has(item) ? "Again" : "New";
        const entry = element("li");
        entry.dataset.state = state;
        entry.dataset.selected = item === id;
        entry.title = names[item];
        entry.setAttribute("aria-label", `ID ${item} · ${names[item]} · ${state}${item === id ? " · selected rank" : ""}`);
        entry.append(element("b", item), element("small", state));
        return entry;
      }));
      visits(sum / total, sum);
      distinct(touched.size / total, touched.size);
      matches(shared / total, shared);
      title.textContent = `Rank ${rank.value} · ${names[id]} · ID ${id}`;
      trace.textContent = (path.length ? `Shared words: ${path.join(", ")}.` : "No shared words. This place goes to a zero score.") +
        ` Final cosine ↑ ${number(score, 6)}.`;
      flags.textContent = `--inverted --shopper 9 --precision ${precision.value} --top-k ${hits.length} --explain ${id}`;
    }
    draw();
    root.hidden = false;
  }
  // Reuse the verified columns and candidates from the word-by-word
  // trace. The tile width changes the work, never the final ranking.
  function postingTiles(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { names, lists, eligible } = data;
    const visits = names.map(() => 0);
    for (const [, , products] of lists) for (const id of products) visits[id]++;
    const allowed = new Set(eligible);
    const { choose, plot } = panel(root, draw);
    const precision = choose("Index", [["f32", "Float32"], ["int8", "Int8"]]);
    const tile = choose("Inspect tile", []);
    const { slider, count } = rangeControl(root, "Tile width", "product sums to reserve", draw,
      { min: 1, max: names.length, value: 32 },
      [1, 8, 20, 32, 64, names.length].map(n => [String(n), n]));
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), total = element("span");
    heading.append(title, total);
    const grid = element("div", undefined, "tr-product-map");
    grid.setAttribute("aria-hidden", "true");
    const cells = names.map((_, id) => {
      const cell = element("span", id);
      if (!allowed.has(id)) cell.className = "tr-gap";
      grid.append(cell);
      return cell;
    });
    const selected = element("p"), work = element("p"), space = element("p"), flags = element("code");
    plot.append(heading, grid, selected, work, space, flags);
    let spans = [], width = 0;
    function draw() {
      if (+slider.value !== width) {
        const position = width ? tile.selectedIndex : 1;
        width = +slider.value;
        spans = [];
        for (const id of eligible) {
          if (!spans.length || id - spans.at(-1).first >= width) {
            spans.push({ first: id, last: id, candidates: 0 });
          }
          const span = spans.at(-1);
          span.last = id;
          span.candidates++;
        }
        tile.replaceChildren(...spans.map(({ first, last }, i) =>
          new Option(`${i + 1} · IDs ${first}–${last}`, i)));
        tile.selectedIndex = Math.min(position, spans.length - 1);
      }
      const { first, last, candidates } = spans[tile.selectedIndex];
      let cleared = 0, added = 0, local = 0;
      for (const span of spans) {
        cleared += span.last - span.first + 1;
        for (let id = span.first; id <= span.last; id++) {
          added += visits[id];
          if (span.first === first) local += visits[id];
        }
      }
      cells.forEach((cell, id) => cell.classList.toggle("tr-current", id >= first && id <= last));
      const hits = data[precision.value], slot = precision.value === "f32" ? 8 : 4;
      const kept = hits.filter(([id]) => id >= first && id <= last).length;
      // The live command includes history and projection as well as search.
      const fixed = 12 * names.length + 8 * (233 + 126) + 40 * hits.length;
      const bytes = fixed + width * slot;
      count.textContent = width;
      slider.setAttribute("aria-valuetext", `${width} product sum${width === 1 ? "" : "s"} in ${number(width * slot)} bytes`);
      title.textContent = `Tile ${tile.selectedIndex + 1} of ${spans.length} · IDs ${first}–${last}`;
      total.textContent = `${candidates} eligible · ${local} addition${local === 1 ? "" : "s"}`;
      const excluded = names.flatMap((_, id) => id >= first && id <= last && !allowed.has(id) ? [id] : []);
      selected.textContent = `${last - first + 1} sum${first === last ? "" : "s"} cleared here. ` +
        (excluded.length ? `Excluded: ${excluded.join(", ")}.` : "Every ID here is eligible.") +
        ` Places in the final top ${hits.length} from this tile: ${kept}.`;
      work.textContent = `All tiles: ${cleared} sums cleared, ${number(spans.length * lists.length)} list lookups, ` +
        `${added} additions. Rank 37: ID ${hits[36][0]}, cosine ${hits[36][1]}.`;
      space.textContent = `Live caller: ${number(bytes)} bytes = ${number(fixed)} fixed + ${width} × ${slot} for sums.`;
      flags.textContent = `--inverted --tile-products ${width} --shopper 9 --precision ${precision.value} ` +
        `--top-k ${hits.length} --max-bytes ${bytes}`;
    }
    draw();
    root.hidden = false;
  }
  function historyCosts(root, studies) {
    pairedProcesses(root, studies, {
      task: "Products · Job · History", after: "Packed",
      name: s => s.name, size: s => `${number(s.rows)} events`,
      measures: {
        prepare_ms: ["Preparation", "ms", 3],
        wall_ms: ["Wall time", "ms", 3],
        peak_mib: ["Peak RAM", "MiB", 3],
        build_ms: ["Build log", "ms", 3],
        snapshot_ms: ["Snapshots", "ms", 3],
        label_ms: ["Labels", "ms", 3],
      },
    });
  }
  function buildMenus(choose, studies, task) {
    const rows = studies[0].batch !== undefined;
    const fields = rows ? [["name", "Model"], ["input", "Input"], ["batch", "Rows per request"]]
      : [["name", task], ["api", "API"]];
    const primary = studies.find(s => s.primary);
    const menus = fields.map(([key, title]) => {
      const values = [...new Set(studies.map(s => s[key]))];
      const menu = choose(title, values.map(v => [v, v]));
      menu.value = primary[key];
      return [key, menu];
    });
    return () => studies.find(s => menus.every(([key, menu]) => s[key] === menu.value));
  }
  function callMeasures(unit, rates) {
    return {
      warm_ns: [`Warm ${unit}`, "ns", 1],
      ...rates,
      p50_ns: ["Typical · p50", "ns", 1],
      p95_ns: ["p95", "ns", 1],
      p99_ns: ["p99", "ns", 1],
      wall_ms: ["Wall time", "ms", 3],
      peak_mib: ["Peak RAM", "MiB", 3],
      load_us: ["Model load", "µs", 3],
      first_ns: [`First ${unit}`, "ns", 1],
    };
  }
  function rankedTitles(plot, methods) {
    return methods.map(method => {
      const score = element("strong"), list = element("ol", undefined, "tr-story-list");
      list.setAttribute("aria-label", method + " results");
      plot.append(score, list);
      return { score, list };
    });
  }
  function titleCard(id, rank, hit, labels) {
    const cell = element("li");
    cell.dataset.hit = hit;
    cell.setAttribute("aria-label", `Rank ${rank}, catalog ID ${id}, ${labels[hit ? 0 : 1].toLowerCase()}`);
    cell.append(element("b", hit ? "✓" : "×"), element("span", id));
    return cell;
  }
  // Show the first example in each NDCG@10 outcome, in input order.
  // Changing k shortens the same two lists; it never reruns retrieval.
  function rankExamples(root, windows) {
    if (location.pathname.endsWith("/print.html")) return;
    const stock = root.hasAttribute("data-stock-examples");
    const methods = stock ? ["After", "Within"] : ["TF-IDF", "BM25"];
    const labels = stock ? ["Purchased later", "Not purchased later"] : ["Same story", "Other story"];
    const { choose, plot } = panel(root, draw);
    const archive = choose(stock ? "Window and products" : "Archive", windows.map((w, i) => [i, w.name]));
    archive.selectedIndex = Math.max(0, windows.findIndex(w => w.primary));
    const outcome = choose(`${methods[1]} at ten`, [[0, "Better"], [1, "Tied"], [2, "Worse"]]);
    const cutoff = choose("Show first", [1, 3, 5, 10].map(k => [k, k]));
    cutoff.value = "10";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), size = element("span");
    heading.append(title, size);
    const key = element("p", `✓ ${labels[0]} · × ${labels[1]} · Numbers are catalog IDs.`, "tr-meaning");
    plot.append(heading, key);
    const lists = rankedTitles(plot, methods);
    const mean = element("strong", undefined, "tr-size");
    plot.append(mean);
    const bars = [bar(plot, "text", methods[0]), bar(plot, "hybrid", methods[1])];
    function draw() {
      const w = windows[archive.selectedIndex], q = w.examples[outcome.selectedIndex];
      const k = Number(cutoff.value);
      title.textContent = `${w.name} · ${stock ? "Shopper" : "Query"} ${number(q.query_index)}`;
      size.textContent = stock ? `${number(q.positives)} later purchase${q.positives === 1 ? "" : "s"}`
        : `${number(q.positives)} same-story titles in the catalog`;
      const gain = hits => hits.reduce((sum, hit, i) => sum + (hit ? 1 / Math.log2(i + 2) : 0), 0);
      const ideal = gain(Array(Math.min(k, q.positives)).fill(true));
      for (const [i, { score, list }] of lists.entries()) {
        const hits = q.relevant[i].slice(0, k);
        const count = hits.filter(Boolean).length;
        score.textContent = `${methods[i]} · ${count} of ${hits.length} matched · NDCG@${k} ${number(gain(hits) / ideal, 4)}`;
        list.replaceChildren(...hits.map((hit, j) => titleCard(q.catalog_ids[i][j], j + 1, hit, labels)));
        const value = w.scores[i][cutoff.selectedIndex].ndcg;
        bars[i](value, number(value, 6));
      }
      mean.textContent = `All ${number(w.eligible)} ${stock ? "returning buyers" : "eligible queries"} · mean NDCG@${k} ↑`;
    }
    draw();
    root.hidden = false;
  }
  // One ranking per precision. After ends at `shared`; the slider only
  // changes the portion displayed, never the depth of the original search.
  function denseRanks(root, { shoppers, buyers, extra, recall }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const shopper = choose("Shopper", shoppers.map(s => [s.shopper, `Shopper ${s.shopper}`]));
    const precision = choose("Index", [[0, "Float32"], [1, "Int8"]]);
    const selected = () => shoppers[shopper.selectedIndex].rankings[precision.selectedIndex];
    const firstExtra = () => {
      const { items, shared } = selected();
      return 1 + items.findIndex(([, hit], i) => i >= shared && hit);
    };
    const { slider, count: depth } = rangeControl(root, "Show first", "number of places to show", draw,
      { min: 1, max: 50, value: 38 }, [["First 10", 10], ["Last shared", () => selected().shared],
        ["First extra hit", firstExtra], ["All 50", 50]]);
    // Announce the changed rank and counts once, not the entire growing list.
    plot.setAttribute("aria-live", "off");
    const scope = element("p", undefined, "tr-meaning"), result = element("div");
    result.setAttribute("role", "status");
    result.setAttribute("aria-atomic", "true");
    const detail = element("strong"), counts = element("p"), total = element("p");
    result.append(detail, counts, total);
    const list = element("ol", undefined, "tr-story-list");
    list.setAttribute("aria-label", "Ranked product IDs");
    plot.append(scope, result, element("p", "✓ Bought later · × No purchase · Dashed edge: Within only", "tr-meaning"), list);
    let previous;
    function draw() {
      const s = shoppers[shopper.selectedIndex], p = precision.selectedIndex;
      const { items, shared } = selected(), k = +slider.value;
      const [id, hit, score] = items[k - 1];
      const hits = n => {
        const found = items.slice(0, n).filter(([, bought]) => bought).length;
        return `${found} ${found === 1 ? "hit" : "hits"} in ${n} ${n === 1 ? "place" : "places"}`;
      };
      const n = Math.min(k, shared);
      depth.textContent = k;
      slider.setAttribute("aria-valuetext", `${k} of 50 places`);
      scope.textContent = `${number(s.seen)} products bought before · ${number(s.eligible)} eligible · ${s.eligible_labels} of ${s.labels} later purchases eligible`;
      detail.textContent = `Rank ${k} · ID ${id} · cosine ${number(score, 5)} · ${k <= shared ? "Both" : "Within only"} · ${hit ? "Bought later" : "No purchase"}`;
      counts.textContent = `After: ${hits(n)}. Within: ${hits(k)}.`;
      const more = extra[p].slice(0, k).reduce((a, b) => a + b, 0);
      const [a, b] = recall[p][k - 1].map(value => number(100 * value, 3) + "%");
      total.textContent = `All ${number(buyers)} returning buyers: ${number(more)} extra ${more === 1 ? "hit" : "hits"} through rank ${k}. Mean recall ↑: ${a} → ${b}.`;
      if (items !== previous) list.replaceChildren();
      previous = items;
      while (list.children.length > k) list.lastChild.remove();
      list.lastChild?.removeAttribute("aria-current");
      for (let i = list.children.length; i < k; i++) {
        const [product, bought] = items[i];
        const card = titleCard(product, i + 1, bought, ["Bought later", "No purchase"]);
        card.dataset.added = i >= shared;
        card.setAttribute("aria-label", card.getAttribute("aria-label") + (i >= shared ? ", Within only" : ", both lists"));
        list.append(card);
      }
      list.lastChild.setAttribute("aria-current", "true");
    }
    draw();
    root.hidden = false;
  }
  const engines = ["TabRivet", "Tantivy", "bm25"];
  // Follow one catalog ID, even when its position changes. Score strings
  // come straight from Rust: ordinary display rounding can conceal a swap.
  function engineRanks(root, windows) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const { choose, plot } = panel(root, draw);
    const archive = choose("Archive", windows.map((w, i) => [i, w.name]));
    archive.selectedIndex = windows.length - 1;
    const example = choose("NDCG@10 vs TabRivet", []);
    const follow = choose("Follow catalog ID", []);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), size = element("span");
    heading.append(title, size);
    plot.append(heading, element("p", "✓ Same story · × Other story · The outline follows the selected ID.", "tr-meaning"));
    const lists = rankedTitles(plot, engines);
    const labels = ["Same story", "Other story"];
    function draw(event) {
      const w = windows[archive.selectedIndex];
      if (!event || event.target === archive) {
        example.replaceChildren(...w.examples.map((q, i) => new Option(q.label, i)));
      }
      const q = w.examples[example.selectedIndex];
      if (event?.target !== follow) {
        const ids = q.catalog_ids[0];
        follow.replaceChildren(...ids.map(id => new Option(id, id)));
        const moved = ids.findIndex((id, j) => q.relevant[0][j] && q.catalog_ids.some(row => row[j] !== id));
        follow.selectedIndex = Math.max(0, moved);
        for (const [i, { list }] of lists.entries()) {
          list.replaceChildren(...q.catalog_ids[i].map((id, j) => titleCard(id, j + 1, q.relevant[i][j], labels)));
        }
      }
      const id = Number(follow.value);
      title.textContent = `Query ${number(q.query_index)} · ID ${id}`;
      size.textContent = `${number(q.positives)} same-story titles in the catalog`;
      for (const [i, { list, score }] of lists.entries()) {
        const j = q.catalog_ids[i].indexOf(id);
        const rank = j < 0 ? "outside top ten" : `rank ${j + 1} · score ${q.scores[i][j]}`;
        score.textContent = `${engines[i]} · ${rank} · NDCG@10 ↑ ${number(q.ndcg_at_10[i], 6)}`;
        for (const [position, cell] of [...list.children].entries()) {
          cell.setAttribute("aria-current", String(position === j));
        }
      }
    }
    draw();
    root.hidden = false;
  }
  // One TabRivet process is shared by two comparisons in each triple.
  // Round zero is the warm-up. The menu's zero selects the paired medians.
  function tripleCosts(root, { windows, order, batch }) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const shared = root.hasAttribute("data-shared-costs");
    const labels = shared ? ensembleNames : engines;
    const colors = shared ? ensembleNames : ["TabRivet", "text", "bm25"];
    const focus = shared ? 2 : 0, other = shared ? [0, 1] : [1, 2];
    const { choose, plot } = panel(root, draw);
    const archive = choose(shared ? "Validation input" : "Archive", windows.map((w, i) =>
      [i, shared ? `${w.name} · ${number(w.rows)} rows` : w.name]));
    archive.selectedIndex = windows.length - 1;
    const measure = choose("Measure", shared ? [["predict_ms", "Predict + CSV"], ["load_ms", "Load"],
      ["wall_ms", "Wall time"], ["peak_mib", "Peak RAM"]] : [["operation_ms", "Operation"], ["build_ms", "Load and build"],
      ["query_export_ms", "Search + CSV"], ["wall_ms", "Wall time"], ["peak_mib", "Peak RAM"]]);
    const round = choose("Round", [[0, "Median"], ...order.slice(1).map((_, i) => [i + 1, i + 1])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), note = element("p", undefined, "tr-meaning");
    heading.append(title, element("span", "↓ Lower is better"));
    plot.append(heading, note);
    const bars = labels.map((label, i) => bar(plot, colors[i], label));
    const delta = element("strong", undefined, "tr-size"), explanation = element("p");
    plot.append(delta, explanation);
    function draw() {
      const w = windows[archive.selectedIndex], key = measure.value, r = round.selectedIndex;
      const unit = key === "peak_mib" ? "MiB" : "ms";
      title.textContent = `${measure.selectedOptions[0].text} (${unit})`;
      const sequence = r ? `round ${r}: ${order[r].map(i => labels[i]).join(" → ")}`
        : `median of six processes per ${shared ? "mode" : "engine"}`;
      const workload = shared ? `${number(w.rows)} rows · ${w.copies}× validation` : `${number(w.catalog)} titles · ${batch} queries`;
      note.textContent = `${w.name} · ${workload} · ${sequence}`;
      const comparisons = shared ? [w.costs.single[key], w.costs.separate[key]] : [w.costs.tantivy[key], w.costs.bm25[key]];
      const max = Math.max(...comparisons.flatMap(m => m.pairs.flat()));
      const values = [];
      values[focus] = r ? comparisons[0].pairs[r - 1][1] : comparisons[0].current;
      comparisons.forEach((m, i) => { values[other[i]] = r ? m.pairs[r - 1][0] : m.previous; });
      bars.forEach((show, i) => show(values[i] / max, number(values[i], 3)));
      const changes = comparisons.map((m, i) => {
        const diff = r ? values[focus] - values[other[i]] : m.paired_delta;
        return `vs ${labels[other[i]]}: ${diff > 0 ? "+" : ""}${number(diff, 3)} ${unit}`;
      });
      delta.textContent = `${labels[focus]} ${r ? "change" : "median paired change"} · ${changes.join(" · ")}`;
      explanation.textContent = `All rounds use a scale from zero to ${number(max, 3)} ${unit}. ` +
        (unit === "MiB" ? "Peak in bytes: " + values.map((v, i) => `${labels[i]} ${number(v * 1048576)}`).join(", ") + "."
          : `Each change uses ${labels[focus]} minus the other ${shared ? "mode" : "engine"} in the same round.`);
    }
    draw();
    root.hidden = false;
  }
  // Keep the original ten visible while the reader fills the available
  // list. Both the denominator and the positions of retained hits stay put.
  function storyReplacements(root, examples) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const example = choose("Example", examples.map((e, i) => [i, e.name]));
    example.selectedIndex = examples.length - 1;
    const count = choose("Available results", [[0, "Shortcut only"],
      ...Array.from({ length: 10 }, (_, i) => [i + 1, `Fill to ${i + 1}`])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), score = element("span");
    heading.append(title, score);
    const note = element("p", undefined, "tr-meaning");
    plot.append(heading, note);
    const list = name => {
      const row = element("ol", undefined, "tr-story-list");
      row.setAttribute("aria-label", name);
      plot.append(element("strong", name), row);
      return row;
    };
    const original = list("Original top ten · keep the circled IDs");
    const result = list("Available titles · ✓ same story · × other story");
    const report = element("strong", undefined, "tr-size");
    plot.append(report);
    function card(rank, id, symbol, label, hit) {
      const cell = element("li");
      cell.dataset.hit = hit;
      cell.setAttribute("aria-label", `Rank ${rank}, ${id == null ? "empty" : `catalog ID ${id}, ${label}`}`);
      cell.append(element("b", symbol), element("span", id ?? "—"));
      return cell;
    }
    function draw() {
      const q = examples[example.selectedIndex], n = Math.min(q.exact.length, Math.max(Number(count.value), q.kept));
      title.textContent = `Query ${q.query} · ${n} of 10 places filled`;
      note.textContent = `${q.positives} available ${q.positives === 1 ? "title covers" : "titles cover"} the same story. ` +
        `Only IDs divisible by ${q.stride} are available.`;
      if (original.dataset.example !== example.value) {
        original.dataset.example = example.value;
        original.replaceChildren(...q.original.map((id, i) => {
          const keep = id % q.stride === 0;
          return card(i + 1, id, keep ? "○" : "–", keep ? "keep" : "unavailable", keep);
        }));
      }
      let gain = 0, ideal = 0, hits = 0;
      for (let i = 0; i < 10; i++) {
        const id = i < n ? q.exact[i] : null, hit = i < n && q.relevant[i];
        const discount = 1 / Math.log2(i + 2);
        if (i < q.positives) ideal += discount;
        if (hit) { gain += discount; hits++; }
        const current = result.children[i], key = `${id}:${hit}`;
        if (current?.dataset.key === key) continue;
        const cell = card(i + 1, id, id == null ? "·" : hit ? "✓" : "×", hit ? "same story" : "other story", hit);
        cell.dataset.key = key;
        if (current) current.replaceWith(cell);
        else result.append(cell);
      }
      score.textContent = `NDCG@10 ↑ ${number(gain / ideal, 4)}`;
      report.textContent = `${q.kept} kept from the original ten · ${n - q.kept} added · ${hits} same-story ${hits === 1 ? "hit" : "hits"}`;
    }
    draw();
    root.hidden = false;
  }
  // Only the original stored counts describe Retail. The slider models
  // other densities without claiming to predict speed, recall or peak RAM.
  function cosineBudget(root, catalogs) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", catalogs.map(({ items }, i) => [i, `${number(items)} products`]));
    catalog.selectedIndex = catalogs.length - 1;
    const precision = choose("Index", [[4, "Float32"], [1, "Int8"]]);
    const k = choose("Top k", [1, 5, 50, 500, 65536].map(n => [n, number(n)]));
    k.value = "50";
    let last;
    const { slider, count } = rangeControl(root, "Stored cells", "nonzero product coordinates", draw, {},
      [["Last saving", () => last], ["One more", () => +slider.value + 1],
        ["No zeros", () => slider.max], ["Retail", () => catalogs[catalog.selectedIndex].nonzero]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const source = element("strong"), density = element("span");
    heading.append(source, density);
    const detail = element("p", undefined, "tr-meaning");
    plot.append(heading, detail);
    const dense = bar(plot, "text", "Dense"), csr = bar(plot, "hybrid", "CSR");
    const saving = element("strong", undefined, "tr-size"), caller = element("p");
    plot.append(saving, caller);
    function draw(event) {
      const { items, width, nonzero } = catalogs[catalog.selectedIndex];
      const cells = items * width;
      if (!slider.min || event?.target === catalog) {
        // Every indexed row is nonempty, even after quantization.
        Object.assign(slider, { min: items, max: cells, value: nonzero });
      }
      const stored = +slider.value, bytes = +precision.value, pair = bytes === 4 ? 8 : 4;
      const offsets = 8 * (items + 1), norms = 8 * items;
      const full = cells * bytes + norms, sparse = stored * pair + offsets + norms;
      const scale = Math.max(full, sparse), delta = full - sparse;
      last = Math.floor((cells * bytes - offsets - 1) / pair);
      count.textContent = `${number(stored)} of ${number(cells)}`;
      slider.setAttribute("aria-valuetext", `${count.textContent} product cells`);
      source.textContent = stored === nonzero ? "Retail index · bytes ↓" : "What if? Index bytes ↓";
      density.textContent = `${number(100 * stored / cells, 3)}% stored`;
      detail.textContent = `${number(items)} rows × ${number(width)} columns. Both include ${number(norms)} bytes for lengths. ` +
        `CSR adds ${number(offsets)} bytes for row offsets and ${pair} bytes per stored cell.`;
      dense(full / scale, number(full));
      csr(sparse / scale, number(sparse));
      saving.textContent = delta === 0 ? "The indexes take exactly the same space." :
        `${delta > 0 ? "CSR" : "Dense"} saves ${number(Math.abs(delta))} bytes.`;
      const hits = Math.min(items, +k.value);
      caller.textContent = `Separate CSR session: ${number(width * bytes)} query bytes + ${number(hits)} slots × 40 bytes = ${number(width * bytes + hits * 40)} bytes.`;
    }
    draw();
    root.hidden = false;
  }
  // The CLI checks the logical index and document lengths independently.
  // File size and observed RSS are context, never part of that decision.
  function indexBudget(root, studies) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const { choose, plot } = panel(root, draw);
    const names = [...new Set(studies.map(s => s.name))];
    const catalog = choose("Catalog", names.map(name => [name, name]));
    const method = choose("Method", [["bm25", "BM25"], ["tfidf", "TF-IDF"]]);
    const limit = choose("Limit (MiB)", [1, 2, 3, 4, 5, 6, 64].map(n => [n, n]));
    catalog.value = "Unique";
    limit.value = "3";
    const heading = element("div", undefined, "tr-plot-heading");
    const status = element("strong"), minimum = element("span");
    heading.append(status, minimum);
    const summary = element("p", undefined, "tr-meaning");
    plot.append(heading, summary);
    const rows = ["Limit", "Index", "Lengths", "File"].map((label, i) =>
      bar(plot, i === 0 ? "text" : "hybrid", label));
    const margin = element("strong", undefined, "tr-size"), note = element("p");
    plot.append(margin, note);
    function draw() {
      const s = studies.find(x => x.name === catalog.value && x.method === method.value);
      const budget = Number(limit.value) * 1048576, lengths = s.titles * 8;
      const need = Math.max(s.index, lengths), left = budget - need;
      const values = [budget, s.index, lengths, s.file], max = Math.max(...values);
      status.textContent = left >= 0 ? "Fits the index limit" : "Over the index limit";
      minimum.textContent = `Minimum: --max-index-mib ${Math.ceil(need / 1048576)}`;
      summary.textContent = `${number(s.titles)} titles · ${number(s.terms)} terms · ${number(s.postings)} postings`;
      rows.forEach((update, i) => update(values[i] / max, number(values[i])));
      margin.textContent = `${number(Math.abs(left))} bytes ${left >= 0 ? "to spare" : "short"} · scale: 0 to ${number(max)} bytes.`;
      note.textContent = `Index and Lengths must each fit. File is for comparison. ` +
        `With the 64 MiB limit, median peak RAM for the inline build was ${number(s.peak, 3)} MiB.`;
    }
    draw();
    root.hidden = false;
  }
  // Compare a one-time cost with the accumulated paired saving. Subtracting
  // two independently sorted medians would give a different break-even rule.
  function savedSearch(root, studies) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog and method", studies.map((s, i) => [i, s.name]));
    catalog.selectedIndex = studies.findIndex(s => s.primary);
    const count = choose("Batches of 64", [1, 2, 3, 5, 10, 20].map(n => [n, n]));
    count.value = "2";
    const round = choose("Use timings from", [[0, "Median"], ...studies[0].pairs.map((_, i) => [i + 1, `Round ${i + 1}`])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), size = element("span");
    heading.append(title, size);
    const note = element("p", undefined, "tr-meaning");
    plot.append(heading, note);
    const upfront = bar(plot, "text", "Save once"), recovered = bar(plot, "hybrid", "Time recovered");
    const net = element("strong", undefined, "tr-size"), rule = element("p");
    plot.append(net, rule);
    function draw() {
      const s = studies[catalog.selectedIndex], n = Number(count.value), r = round.selectedIndex;
      const save = r ? s.saves[r - 1] : s.save;
      const gain = r ? s.pairs[r - 1][0] - s.pairs[r - 1][1] : s.gain;
      const total = n * gain, difference = total - save, max = Math.max(save, total);
      const ms = x => `${number(x, 2)} ms`;
      title.textContent = `Estimated wall time · ${number(64 * n)} queries`;
      size.textContent = `${number(s.titles)} titles`;
      const basis = r ? `Round ${r}: ${ms(s.pairs[r - 1][0])} to rebuild, ${ms(s.pairs[r - 1][1])} to reopen.`
        : "Use the median of the six paired savings.";
      note.textContent = `${basis} ${n} × ${ms(gain)} per batch = ${ms(total)} before the cost of saving.`;
      upfront(save / max, ms(save));
      recovered(Math.max(0, total) / max, ms(total));
      net.textContent = difference === 0 ? "The two approaches tie." :
        `${difference > 0 ? "Saving once" : "Rebuilding each time"} is faster by an estimated ${ms(Math.abs(difference))}.`;
      rule.textContent = gain > 0 ? `Saving once takes less time in total starting at batch ${number(Math.floor(save / gain) + 1)}.`
        : "Reopening does not save time on these measurements.";
    }
    draw();
    root.hidden = false;
  }
  function textPair(root, studies) {
    pairedProcesses(root, studies, {
      task: "Input and model", control: "Separate", after: "Together",
      name: s => s.name,
      size: s => `${number(s.calls)} messages per process · ${s.width} vector values · ${number(s.session_buffer_bytes)} bytes per session`,
      measures: {
        ...callMeasures("message", { messages_per_second: ["Throughput", "messages/s", 0, true] }),
        setup_ns: ["Session setup", "ns", 1],
      },
    });
  }
  function inferenceCalls(root, studies) {
    const shared = root.hasAttribute("data-ensemble-inputs");
    const direct = root.hasAttribute("data-rank-inputs");
    const rows = shared || root.hasAttribute("data-row-projection");
    const version = shared ? "Shared" : rows ? "Fixed 32" : direct ? "Direct"
      : root.hasAttribute("data-rank-projection") ? "Fixed 16" : null;
    const unit = rows ? "request" : "query";
    function size(s) {
      if (rows) return `${number(s.calls)} requests · ${number(s.rows)} rows per process`;
      const queries = `${number(s.calls)} queries per process`;
      if (root.hasAttribute("data-ensemble-session")) {
        return `${queries} · 3 models · ${number(s.session_buffer_bytes)} bytes of session buffers`;
      }
      if (!direct) return queries;
      const [a, b] = s.session_buffer_bytes;
      return `${queries} · session buffers: ${number(a)} → ${number(b)} bytes`;
    }
    pairedProcesses(root, studies, {
      task: direct ? "Dataset and model" : "Dataset and input", pick: version ? buildMenus : undefined,
      control: version ? "Before" : "Batch", after: version || "Session",
      name: s => rows ? `${s.name} · ${s.input} · ${s.batch}` : version ? `${s.name} · ${s.api}` : s.name,
      size,
      measures: callMeasures(unit, rows ? {
        requests_per_second: ["Request rate", "requests/s", 0, true],
        rows_per_second: ["Row rate", "rows/s", 0, true],
      } : { queries_per_second: ["Throughput", "queries/s", 0, true] }),
    });
  }
  // The Rust replay pairs each round before sorting the differences.
  function pairedProcesses(root, studies, { task, pick, control = "Before", after, name, size, measures, verdict }) {
    if (location.pathname.endsWith("/print.html")) return;
    root.classList.add("tr-paired");
    const { choose, plot } = choicePanel(root, draw);
    function singleMenu() {
      const workload = choose(task, studies.map((s, i) => [i, name(s)]));
      workload.selectedIndex = Math.max(0, studies.findIndex(s => s.primary));
      return () => studies[workload.selectedIndex];
    }
    const selected = pick ? pick(choose, studies, task) : singleMenu();
    const measure = choose("Measure", Object.entries(measures).map(([id, [label]]) => [id, label]));
    const round = choose("Round", [[0, "Median"], ...Array.from({ length: 6 }, (_, i) => [i + 1, i + 1])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), direction = element("span");
    heading.append(title, direction);
    const note = element("p", undefined, "tr-meaning");
    plot.append(heading, note);
    const before = bar(plot, "text", control), candidate = bar(plot, "hybrid", after);
    const delta = element("strong", undefined, "tr-size"), explanation = element("p");
    plot.append(delta, explanation);
    const result = verdict && element("p", undefined, "tr-verdict");
    if (result) plot.append(result);
    function draw() {
      const s = selected(), id = measure.value, r = round.selectedIndex;
      if (result) result.textContent = verdict(s);
      const [label, unit, digits, higher, scale = 1] = measures[id], m = s[id];
      title.textContent = label.toLowerCase() === unit ? label : `${label} (${unit})`;
      direction.textContent = higher ? "↑ Higher is better" : "↓ Lower is better";
      const median = s.session_setup_ns ? "median of six processes per API" : "median of six processes per version";
      note.textContent = `${name(s)} · ${size(s)} · ` +
        (r ? `round ${r}, ${r % 2 ? control : after} ran first` : median);
      for (const row of plot.querySelectorAll(".tr-bar")) row.hidden = !m;
      if (!m) {
        if (id === "peak_mib") {
          delta.textContent = "Peak RAM unavailable.";
          explanation.textContent = "At least one process had no peak reading. The comparison needs all six pairs.";
          return;
        }
        if (id === "label_ms") {
          delta.textContent = "Serving has no labels.";
          explanation.textContent = "Choose Late to include the next 61 days of purchases at the same cutoff.";
          return;
        }
        delta.textContent = "Too few calls for p99.9.";
        explanation.textContent = "We require 10,000 calls per process. Try p99 or a smaller batch.";
        return;
      }
      if (id === "session_setup_ns") {
        // Owned has no construction step. Never draw a zero for it.
        plot.querySelector(".tr-bar").hidden = true;
        const max = Math.max(...m.samples), ns = r ? m.samples[r - 1] : m.median;
        candidate(ns / max, number(ns * scale, digits));
        delta.textContent = `One setup per session · ${number(s.buffer_bytes)} bytes of reusable heap buffers.`;
        explanation.textContent = `Owned needs no session. Setup is separate from the first and warm calls. ` +
          `Scale: zero to ${number(max * scale, digits)} ${unit} across six rounds.`;
        return;
      }
      const [a, b] = r ? m.pairs[r - 1] : [m.previous, m.current];
      const max = Math.max(...m.pairs.flat(), 1e-12);
      before(a / max, number(a * scale, digits));
      candidate(b / max, number(b * scale, digits));
      const diff = r ? b - a : m.paired_delta;
      const change = `${diff > 0 ? "+" : ""}${number(diff * scale, digits)} ${unit === "%" ? "percentage points" : unit}`;
      delta.textContent = `${r ? "Change" : "Median paired change"}: ${change} · ${after} did better in ${m.wins} of 6 rounds.`;
      explanation.textContent = (r ? `Change = ${after} minus ${control}.` : "Subtract within each pair first, then take the median.") +
        ` All rounds here use a scale from zero to ${number(max * scale, digits)} ${unit}.`;
      if (unit === "MiB") explanation.textContent += ` Peak in bytes: ${number(a * 1048576)} → ${number(b * 1048576)}.`;
    }
    draw();
    root.hidden = false;
  }
  // Matched processes rotate the order of the methods in each round.
  function candidates(root, { studies, study }) {
    const ranking = root.hasAttribute("data-rerank");
    const graph = root.hasAttribute("data-graph");
    const methods = ranking ? { csv: "CSV", direct: "Direct", sparse: "Sparse" }
      : graph ? { dense: "Dense", sparse: "Sparse · CSR" }
      : { dense: "Dense", stream: "Stream", sparse: "Sparse · CSR" };
    const measures = ranking ? {
      rank_seconds: ["Ranking time", 1000, "ms", "Build features, run RankNet and collect scored lists. CSV includes writing and reading both files."],
      wall_seconds: ["Wall time", 1000, "ms", "Start the process, load inputs and model, retrieve if needed, rank, validate and exit."],
    } : graph ? {
      graph_seconds: ["Graph time", 1000, "ms", "Count shared buyers, compute cosines and keep the best links per product. Both methods return a sparse graph."],
      wall_seconds: ["Wall time", 1000, "ms", "Start the worker, prepare histories, build the graph, retrieve up to 50 products, validate and exit."],
    } : {
      search_seconds: ["Search time", 1000, "ms", "Multiply profiles, keep the best matches and include any dense index conversion."],
      wall_seconds: ["Wall time", 1000, "ms", "Start the process, read the catalog, build profiles, retrieve, validate and exit."],
    };
    measures.peak_at_exit_bytes = ["Peak RAM", 1 / 1048576, "MiB", "Highest resident memory of the whole process, including data and validation."];
    if (ranking) measures.csv_bytes = ["CSV files", 1 / 1048576, "MiB", "Combined size of temporary candidate and result files. The model and source data are separate."];
    const { choose, plot } = panel(root, draw);
    let catalog, size, round;
    const field = graph ? "neighbors" : "top_k";
    const rounds = graph ? 5 : 3;
    if (ranking) {
      size = choose("Products to rank", study.results.map(({ report }) =>
        [report.pool ?? "all", report.pool ? `Up to ${report.pool}` : `All ${report.products}`]));
      size.value = "50";
    } else {
      catalog = choose("Catalog", studies.map((s, i) =>
        [i, `${number(s.results[0].report.history.columns)} products`]).reverse());
      size = choose(graph ? "Links per item" : "Pool limit",
        studies[0].results.map(({ report }) => [report[field], report[field]]));
    }
    if (ranking || graph) {
      round = choose("Show", [["0", "Median"], ...Array.from({length: rounds}, (_, i) => [i + 1, `Run ${i + 1}`])]);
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
    const recall = bar(plot, "sparse", graph ? "Recall@10" : "Mean recall");
    const qualityScore = bar(plot, "sparse", graph ? "Recall@50" : ranking ? "NDCG@10" : "Hit rate");
    const detail = element("p");
    plot.append(detail);
    function draw() {
      const { report, trials } = ranking ? study.results[size.selectedIndex]
        : studies[catalog.value].results.find(r => r.report[field] === +size.value);
      const { history, candidates, validation: v } = report;
      const [label, factor, unit, meaning] = measures[metric.value];
      const run = round ? +round.value : 0;
      const selected = run ? trials.filter(t => t.round === run) : trials;
      const values = bars.map(([key]) => selected.filter(t => t.method === key)
        .map(t => t[metric.value] * factor).sort((a, b) => a - b)[run ? 0 : Math.floor(rounds / 2)]);
      title.textContent = `${label} · ${number(ranking ? v.groups : history.rows)} shoppers`;
      const scope = run ? `Run ${run}: ${selected.map(t => methods[t.method]).join(" → ")}.`
        : `Median of ${rounds} runs per method.`;
      note.textContent = `${meaning} ${scope}`;
      bars.forEach(([, update], i) =>
        update(values[i] / Math.max(...values), `${number(values[i], 2)} ${unit}`));
      if (graph) {
        const [ten, fifty] = v.at_k;
        counts.textContent = `Both methods returned the same ${number(report.graph.nonzero)} links and ${number(candidates.nonzero)} candidate scores.`;
        heading.textContent = `Validation · up to ${size.value} links per product`;
        recall(ten.recall, `${number(100 * ten.recall, 2)}%`);
        qualityScore(fifty.recall, `${number(100 * fifty.recall, 2)}%`);
        detail.textContent = `With 50 slots, ${number(fifty.groups_with_hit)} of ${number(v.groups - v.skipped_zero_gain)} buyers got a match. Each buyer counts equally in recall.`;
        return;
      }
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
  // A visitor's set has no timestamps. Keep it unordered; only the
  // recommendations have positions. Never use a model logit as a probability.
  function hiddenVisits(root, { examples, schema, names }, methods) {
    const { choose, plot } = panel(root, draw);
    const visitor = choose("Validation visitor", examples.map(e => [e.visitor, e.visitor]));
    const size = choose("Slots", schema.ks.map(n => [n, n]));
    const method = choose("Method", Object.entries(methods));
    method.value = "ranknet";
    size.value = "3";
    const visible = element("ul");
    visible.setAttribute("aria-label", "Visible site areas, unordered");
    const reveal = element("details");
    const answer = element("strong");
    const ranked = element("ol");
    const credit = element("p");
    reveal.append(element("summary", "Reveal the missing area and ranking"), answer, ranked, credit);
    plot.append(element("strong", "Visible visits"), visible, reveal);
    function draw(event) {
      const { seen, target, lists } = examples[visitor.selectedIndex];
      if (!event || event.target === visitor) {
        reveal.open = false;
        visible.replaceChildren(...seen.map(id => element("li", names[id])));
      }
      const k = Number(size.value);
      const ids = lists[schema.examples.indexOf(method.value)].slice(0, k);
      const rank = ids.indexOf(target) + 1;
      answer.textContent = `${names[target]} · ${rank ? `hit at rank ${rank}` : `miss at ${k}`}`;
      ranked.replaceChildren(...ids.map((id, i) => {
        const row = element("li", names[id]);
        if (id === target) {
          row.className = "tr-found";
          row.append(element("span", " ✓ Match"));
        }
        row.style.setProperty("--step", i);
        return row;
      }));
      const gain = rank ? `1 / log₂(${rank + 1}) = ${number(1 / Math.log2(rank + 1), 3)}` : "0";
      credit.textContent = `NDCG@${k} for this visitor: ${gain}. ${ids.length} of ${k} slots filled.`;
    }
    draw();
    root.hidden = false;
  }
  function webPairs(root, { names, shared, population }) {
    const { choose, plot } = panel(root, draw);
    const options = names.map((s, i) => [i, `${i} · ${s}`]);
    const from = choose("A · Given this visit", options);
    const to = choose("B · Also visited", options);
    from.value = "1";
    to.value = "3";
    const swap = element("button", "⇄ Swap areas");
    swap.type = "button";
    swap.addEventListener("click", () => {
      [from.value, to.value] = [to.value, from.value];
      draw();
    });
    root.querySelector(".tr-controls").append(swap);
    const counts = element("strong");
    const support = element("p", undefined, "tr-meaning");
    const lift = element("strong");
    const note = element("p");
    plot.append(counts, support);
    const overall = bar(plot, "other", "B · overall");
    const given = bar(plot, "match", "B given A");
    plot.append(lift, note);
    const percent = x => `${number(100 * x, 2)}%`;
    function draw() {
      const a = Number(from.value), b = Number(to.value);
      for (const option of from.options) option.disabled = Number(option.value) === b;
      for (const option of to.options) option.disabled = Number(option.value) === a;
      const left = shared[a][a], right = shared[b][b], both = shared[Math.max(a, b)][Math.min(a, b)];
      counts.textContent = `${names[a]} → ${names[b]}`;
      support.textContent = `Support: ${number(both)} of ${number(population)} visitors saw both (${percent(both / population)}).`;
      overall(right / population, percent(right / population));
      given(left ? both / left : 0, left ? percent(both / left) : "Undefined");
      const ratio = left && right ? both * population / (left * right) : null;
      lift.textContent = ratio === null ? "Lift: undefined" : `Lift: ${number(ratio, 2)}×`;
      note.textContent = `${number(left)} saw A; ${number(right)} saw B. ` +
        (!left ? "No one saw A, so there is no conditional rate." :
          `Confidence = ${number(both)} / ${number(left)}. ` +
          (!right ? "B’s overall rate is zero, so lift is undefined." :
            ratio === 0 ? "Both were observed, but never together." :
            `B was ${ratio === 1 ? "equally" : ratio > 1 ? "more" : "less"} common among visitors who saw A than overall.`));
    }
    draw();
    root.hidden = false;
  }
  function web(root, data) {
    const methods = { popularity: "Popularity", text: "Text", cosine: "Co-visits", confidence: "Confidence", hybrid: "Hybrid", ranknet: "RankNet" };
    const measures = {
      hit_rate: ["Hit rate", "How often did the list include the hidden area? Here recall is identical."],
      ndcg: ["NDCG", "A hit at rank r earns 1 / log₂(r + 1). A miss earns zero."],
      mrr: ["MRR", "First place earns 1, second ½, third ⅓. A miss earns zero."],
      catalog_coverage: ["Catalog coverage", "Share of the 294 areas shown at least once. Check how many hits those lists earned."],
      lists_shorter_than_k: ["Short lists", "Visitors with fewer suggestions than slots. The bars span all visitors."],
    };
    const { choose, plot } = panel(root, draw);
    const split = choose("Visitors", [["test", "Held-out test"], ["validation", "Validation"]]);
    const size = choose("Slots", data.schema.ks.map(n => [n, n]));
    size.value = "10";
    const metric = choose("Metric", Object.entries(measures).map(([k, [title]]) => [k, title]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    const direction = element("span");
    head.append(title, direction);
    const meaning = element("p", undefined, "tr-meaning");
    const note = element("p");
    plot.append(head, meaning);
    const bars = Object.entries(methods).map(([key, label]) => [key, bar(plot, key, label)]);
    plot.append(note);
    function draw() {
      const { groups, methods, paired } = data[split.value];
      const i = size.selectedIndex, key = metric.value;
      const count = key === "lists_shorter_than_k";
      const percent = key === "catalog_coverage" || key === "hit_rate";
      title.textContent = `${measures[key][0]}@${size.value} · ${split.value}`;
      direction.textContent = count ? "↓ Fewer gaps" : key === "catalog_coverage" ? "◎ Check relevance" : "↑ Higher is better";
      meaning.textContent = `${measures[key][1]} ${number(groups)} visitors.`;
      for (const [id, update] of bars) {
        const m = methods[id];
        const v = m.ranking.at_k[i][key] ?? m.exposure[i][key];
        update(count ? v / groups : v, count ? number(v) : percent ? `${number(v * 100, 2)}%` : number(v, 4));
      }
      const [miss, net, rule, both] = paired[i];
      note.textContent = `Hits at ${size.value} · RankNet only: ${number(net)}. Confidence only: ${number(rule)}. Both: ${number(both)}. Neither: ${number(miss)}.`;
    }
    draw();
    root.hidden = false;
    const visits = document.querySelector("[data-visits]");
    const pairs = document.querySelector("[data-web-pairs]");
    if (visits && pairs && !location.pathname.endsWith("/print.html")) {
      hiddenVisits(visits, data, methods);
      webPairs(pairs, data);
    }
  }
  function outcomeCards(plot, labels) {
    const group = element("div", undefined, "tr-outcomes");
    plot.append(group);
    return labels.map(label => {
      const box = element("div"), value = element("strong");
      box.append(value, element("span", label));
      group.append(box);
      return value;
    });
  }
  // The two methods have the same edge counts here: both use the same
  // nonempty buyer intersections. Their weights and pool sizes can differ.
  function graphSweep(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", [[2877, "2,877 products"], [128, "128 products"]]);
    const limit = choose("Links per product", rows[0].steps.map(r => [r.links, r.links]));
    const metric = choose("Compare", [["recall", "Recall@50"], ["ndcg", "Raw NDCG@10"], ["distinct", "Raw distinct@10"],
      ["ranked", "RankNet NDCG@10"], ["ranked_distinct", "RankNet distinct@10"]]);
    limit.value = "10";
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), direction = element("span");
    head.append(title, direction);
    plot.append(head);
    const pairs = ["Cosine", "Votes"].map(name => [
      bar(plot, "original", `${name} · 50`), bar(plot, "match", `${name} · selected`),
    ]);
    const pools = element("p"), size = element("div", undefined, "tr-plot-heading");
    size.append(element("strong", "Graph size"), element("span", "↓ Less storage"));
    plot.append(pools, size);
    const before = bar(plot, "original", "50 links"), after = bar(plot, "match", "Selected");
    const budget = element("p", undefined, "tr-meaning");
    plot.append(budget);
    function draw() {
      const width = +catalog.value, k = +limit.value;
      for (const option of metric.options) {
        if (option.value.startsWith("ranked")) option.disabled = width !== 128;
      }
      if (metric.selectedOptions[0].disabled) metric.value = metric.value === "ranked" ? "ndcg" : "distinct";
      const key = metric.value, exposure = key.endsWith("distinct");
      const graphs = rows.filter(r => r.products === width);
      const steps = graphs.map(r => r.steps.find(s => s.links === k));
      const value = x => key === "recall" ? `${number(100 * x, 2)}%` : number(x, exposure ? 0 : 5);
      title.textContent = `${metric.selectedOptions[0].text} · ${k} ${k === 1 ? "link" : "links"}`;
      direction.textContent = exposure ? `Products shown out of ${number(width)}` : "↑ Higher is better";
      const max = exposure ? width : 1;
      graphs.forEach((row, i) => {
        const a = row.steps[0][key], b = steps[i][key];
        pairs[i][0](a / max, value(a));
        pairs[i][1](b / max, value(b));
      });
      pools.textContent = `Candidates at this limit: ${number(steps[0].candidates)} with cosine and ${number(steps[1].candidates)} with votes. Each shopper gets up to 50.`;
      const base = graphs[0].steps[0].bytes, bytes = steps[0].bytes;
      before(1, `${number(base)} B`);
      after(bytes / base, `${number(bytes)} B`);
      const cap = width === 128 ? 12 : 256;
      const fits = bytes <= cap * 1024;
      budget.textContent = `Each graph uses ${number(bytes / 1024, 2)} KiB, ${number(100 * bytes / base, 1)}% of the 50-link size. It ${fits ? "fits within" : "exceeds"} the ${cap} KiB budget.`;
    }
    draw();
    root.hidden = false;
  }
  // A type of hit has its own scale, shared across all seven policies.
  // Keep the baseline fixed when readers switch between bonus weights.
  function repeats(root, studies) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", [[2877, "2,877 products"], [128, "128 products"]]);
    const names = ["Votes", "Bonus 0.1", "Bonus 0.25", "Bonus 0.5", "Bonus 1", "History only", "Bonus 1 · 1 in 3"];
    const rule = choose("Compare with votes", names.map((name, i) => [i, name]).slice(1));
    rule.value = "4";
    const slots = choose("Count hits in", [[10, "First 10"], [50, "First 50"]]);
    const pair = () => {
      const head = element("div", undefined, "tr-plot-heading");
      const title = element("strong"), scale = element("span");
      head.append(title, scale);
      plot.append(head);
      const plain = bar(plot, "original", "Votes"), selected = bar(plot, "match", "");
      const label = plot.lastElementChild.firstElementChild;
      const note = element("p");
      plot.append(note);
      return (heading, max, a, b, caption, percent = false) => {
        title.textContent = heading;
        scale.textContent = `↑ Higher is better · scale 0–${percent ? "100%" : number(max)}`;
        label.textContent = names[+rule.value];
        const format = x => percent ? `${number(100 * x, 2)}%` : number(x);
        plain(a / max, format(a));
        selected(b / max, format(b));
        note.textContent = caption;
      };
    };
    const recall = pair(), first = pair(), repeat = pair();
    const summary = element("p", undefined, "tr-size");
    plot.append(summary);
    function draw() {
      const rows = studies.find(s => s.products === +catalog.value).rules;
      const a = rows[0], b = rows[+rule.value], k = +slots.value, j = k === 10 ? 0 : 1;
      const max = key => Math.max(...rows.map(r => r[key][j]));
      const c = b.changes;
      recall("Mean recall@50", 1, a.recall, b.recall,
        `Buyers with higher recall than under votes: ${number(c.up)}. Lower: ${number(c.down)}. Unchanged: ${number(c.same)}.`, true);
      first(`First-time hits@${k}`, max("new"), a.new[j], b.new[j],
        `At 50 slots, ${number(c.lost_all_new)} of the ${number(a.buyers)} buyers with a first-time hit under votes lost them all. ${number(b.buyers)} buyers had a first-time hit with this rule.`);
      repeat(`Repeat hits@${k}`, max("repeats"), a.repeats[j], b.repeats[j],
        `Total hits@${k}: ${number(a.new[j] + a.repeats[j])} → ${number(b.new[j] + b.repeats[j])}. Each pair of bars has its own scale.`);
      summary.textContent = `NDCG@10 ↑ ${number(a.ndcg, 5)} → ${number(b.ndcg, 5)} · Distinct products shown@10: ${number(a.distinct)} → ${number(b.distinct)}.`;
    }
    draw();
    root.hidden = false;
  }
  function sparseReports(root, cases) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const period = choose("Products · start", [
      ["2877-304", "2,877 · October"], ["2877-243", "2,877 · August"],
      ["128-304", "128 · October"], ["128-243", "128 · August"],
    ]);
    const graph = choose("Links", [["BM25", "BM25"], ["Cosine", "Cosine"]]);
    const lengths = choose("Lengths", [[50, "1 to 50"], [2, "10 and 50"]]);
    const measures = {
      allocated: ["Allocated bytes", "All bytes requested during evaluation, including temporary buffers."],
      requests: ["Heap requests", "Allocations plus reallocations during evaluation."],
      retained: ["Retained bytes", "Only the report remains. Each requested length adds 160 bytes on this host."],
    };
    const metric = choose("Measure", Object.entries(measures).map(([key, [name]]) => [key, name]));
    const heading = element("div", undefined, "tr-plot-heading"), title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const workload = element("p", undefined, "tr-meaning");
    plot.append(heading, workload);
    const lists = bar(plot, "text", "Lists"), csr = bar(plot, "sparse", "Direct CSR");
    const result = element("strong", undefined, "tr-size"), scale = element("p");
    plot.append(result, scale);
    function draw() {
      const row = cases.find(s => `${s.products}-${s.start}` === period.value &&
        s.graph === graph.value && s.lengths === Number(lengths.value));
      const key = metric.value, [label, note] = measures[key], [a, b] = row[key];
      const max = Math.max(...cases.flatMap(s => s[key]));
      title.textContent = label;
      workload.textContent = `${number(row.scores)} scores for ${number(row.queries)} shoppers. ` +
        `${number(row.buyers)} buyers × ${row.lengths} lengths = ${number(row.buyers * row.lengths)} matching visits per method.`;
      lists(a / max, number(a));
      csr(b / max, number(b));
      result.textContent = a === b ? `Both reports keep ${number(a)} bytes.` :
        `Direct CSR uses ${number(a - b)} fewer ${key === "requests" ? "heap requests" : "bytes"} (${number(100 * (a - b) / a, 2)}% less).`;
      scale.textContent = `${note} Scale: 0 to ${number(max)} across all 16 comparisons.`;
    }
    draw();
    root.hidden = false;
  }
  function prefixReports(root, studies) {
    const ms = label => [label, "ms", 3, false, 1e-6];
    pairedProcesses(root, studies, {
      control: "Lists", after: "CSR",
      pick(choose, rows) {
        const products = choose("Products", [[2877, "2,877"], [128, "128"]]);
        const pool = choose("Scores", [["full", "Full"], ["ten", "Ten"]]);
        const kind = choose("Report", [["discovery", "Discovery"], ["ranking", "Ranking"]]);
        return () => rows.find(s => s.products === +products.value && s.pool === pool.value && s.kind === kind.value);
      },
      name: s => `${number(s.queries)} shoppers · ${number(s.scores)} scores`,
      size: s => (s.kind === "ranking"
        ? `CSR reads ${number(s.labeled_scores)} scores for ${number(s.labeled)} shoppers with later purchases`
        : "CSR reads every score to measure exposure") + ` · ${s.calls} warm reports per process`,
      measures: {
        warm_ns: ms("Warm report"),
        reports_per_second: ["Throughput", "reports/s", 2, true],
        p50_ns: ms("Typical · p50"), p95_ns: ms("p95"), p99_ns: ms("p99"),
        peak_mib: ["Peak RAM", "MiB", 3],
        wall_ms: ["Process wall", "ms", 2],
        load_us: ["CSV to scores", "ms", 3, false, .001],
        first_ns: ms("First report"),
      },
    });
  }
  // One hit per buyer suffices for reach. A buyer in both groups may have
  // matched a different product, or matched it at a different rank.
  function buyerReach(root, cases) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", [2877, 128].map(n => [n, `${number(n)} products`]));
    const cohort = choose("Shoppers", [["all", "All"], ["incoming", "Incoming"]]);
    const kind = choose("Purchase", [["new", "First-time"], ["repeat", "Repeat"]]);
    const { slider, count } = rangeControl(root, "List length", "recommendations per shopper", draw,
      { min: 1, max: 50, value: 10 }, [["First", 1], ["Top 10", 10], ["Top 20", 20], ["Top 50", 50]]);
    const header = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scale = element("span");
    header.append(title, scale);
    const totals = element("p", undefined, "tr-meaning");
    plot.append(header, totals);
    const both = bar(plot, "Standalone", "Both methods");
    const left = bar(plot, "dense", "Cosine only");
    const right = bar(plot, "network", "BM25 only");
    const neither = bar(plot, "tie", "Neither");
    const change = element("p", undefined, "tr-size");
    plot.append(change);
    function draw() {
      const row = cases.find(c => c.products === +catalog.value && c.cohort === cohort.value);
      const k = +slider.value, n = row.buyers;
      const { hits, buyers: [a, b], both: common } = row[kind.value][k - 1];
      count.textContent = k;
      slider.setAttribute("aria-valuetext", `Up to ${k} ${k === 1 ? "recommendation" : "recommendations"}`);
      title.textContent = `${kind.selectedOptions[0].text} hits · top ${k}`;
      scale.textContent = `Full bar = ${number(n)} returning buyers`;
      totals.textContent = `Cosine: ${number(hits[0])} hits for ${number(a)} buyers. ` +
        `BM25: ${number(hits[1])} hits for ${number(b)} buyers.`;
      for (const [show, buyers] of [[both, common], [left, a - common], [right, b - common], [neither, n - a - b + common]]) {
        show(buyers / n, number(buyers));
      }
      const delta = b - a;
      change.textContent = `Switch to BM25: ${number(b - common)} buyers gain a match and ${number(a - common)} lose their last one. ` +
        `Net change in buyers reached: ${delta > 0 ? "+" : ""}${number(delta)}.`;
    }
    draw();
    root.hidden = false;
  }
  // The two lists can end at different ranks. Recall always uses all later
  // purchases, including products absent from both lists.
  function snap(root, { shopper, history, labels, lists, titles }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { plot } = panel(root, draw);
    const last = Math.max(...lists.map(ids => ids.length));
    const { slider, count } = rangeControl(root, "Show up to", `suggestions for shopper ${shopper}`, draw,
      { min: 1, max: last, value: 4 }, [["Top 2", 2], ["Top 4", 4], ["Top 5", 5], ["Full lists", last]]);
    const header = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    header.append(title, element("span", `Full bar = ${labels.length} later purchases`));
    plot.append(header);
    const rows = ["Cosine", "BM25"].map((name, i) => {
      const show = bar(plot, i ? "network" : "dense", name);
      const item = element("p", undefined, "tr-meaning");
      plot.append(item);
      return k => {
        const ids = lists[i], id = ids[k - 1];
        const hits = ids.slice(0, k).filter(x => labels.includes(x)).length;
        show(hits / labels.length, `${hits} / ${labels.length}`);
        if (id === undefined) {
          item.textContent = `${name} ends at ${ids.length}. No suggestion in slot ${k}.`;
          return;
        }
        const result = !labels.includes(id) ? "No hit" : history.includes(id) ? "Repeat hit" : "First-time hit";
        item.replaceChildren(`Slot ${k}: ${titles[id]} (${id}) · `, element("strong", result));
      };
    });
    function draw() {
      const k = +slider.value;
      count.textContent = `${k} ${k === 1 ? "suggestion" : "suggestions"}`;
      slider.setAttribute("aria-valuetext", count.textContent);
      title.textContent = `Shopper ${shopper} · recall@${k} ↑`;
      rows.forEach(update => update(k));
    }
    draw();
    root.hidden = false;
  }
  // Changes pair the same buyer under both rules. The metric chooses the
  // cutoff for discovery too, so a new hit at 14 never counts at 10.
  function purchaseAge(root, studies) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const catalog = choose("Catalog", studies.map(s => [s.products, `${number(s.products)} products`]));
    const hybrid = root.dataset.purchaseAge === "hybrid";
    const group = hybrid
      ? choose("Shoppers", [["all", "All"], ["incoming", "Incoming"]])
      : choose("Last purchase", [["all", "Any time"], ["recent", "1–30 days ago"], ["older", "Over 30 days ago"]]);
    const rule = hybrid && choose("Weight recent days in", [["both", "Both"], ["text", "Text"], ["buyers", "Buyers"]]);
    const metric = choose("Score", [["ndcg10", "NDCG@10"], ["recall50", "Recall@50"]]);
    const header = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), population = element("span");
    const scores = element("p", undefined, "tr-meaning"), interval = element("p");
    header.append(title, population);
    plot.append(header, scores);
    const better = bar(plot, "network", "");
    const same = bar(plot, "tie", "Same score");
    const worse = bar(plot, "dense", "");
    const discovery = element("p", undefined, "tr-size"), hits = element("p");
    plot.append(interval, discovery, hits);
    const resources = element("p", undefined, "tr-size"), cost = element("p");
    if (hybrid) plot.append(resources, cost);
    function draw() {
      const sample = studies[catalog.selectedIndex][group.value];
      const row = hybrid ? sample[rule.value] : sample, s = row[metric.value];
      const label = hybrid ? rule.selectedOptions[0].text : "Decay";
      const name = hybrid ? label : "decay";
      const j = metric.selectedIndex, k = [10, 50][j];
      const signed = (v, digits) => (v > 0 ? "+" : "") + number(v, digits);
      const precision = s.mean_delta !== 0 && Math.abs(s.mean_delta) < 0.00005 ? 3 : 2;
      const format = v => j ? `${number(100 * v, precision)}%` : number(v, 5);
      const difference = v => j ? signed(100 * v, precision) : signed(v, 5);
      title.textContent = `${metric.selectedOptions[0].text} ↑ Higher is better`;
      population.textContent = `${number(row.buyers)} buyers · full bar = 100%`;
      scores.textContent = `Count ${format(s.means[1])} → ${label} ${format(s.means[0])}.`;
      for (const [set, n, caption] of [[better, s.wins, `Higher with ${name}`], [same, s.ties], [worse, s.losses, `Lower with ${name}`]]) {
        set(n / row.buyers, `${number(n)} · ${number(100 * n / row.buyers, 1)}%`, caption);
      }
      interval.textContent = `Change${j ? " in percentage points" : ""}: ${difference(s.mean_delta)}. ` +
        `Paired 95% interval: ${difference(s.ci95[0])} to ${difference(s.ci95[1])}.`;
      discovery.textContent = `First-time hit in the top ${k}: ${number(row.gained_first_new[j])} gained one or more, ` +
        `${number(row.lost_all_new[j])} lost their last one.`;
      hits.textContent = `Change in purchases found: ${signed(row.new_hits_delta[j], 0)} first-time, ` +
        `${signed(row.repeat_hits_delta[j], 0)} repeat. A buyer can have several hits.`;
      if (hybrid) {
        const pair = values => values.join(" → ");
        resources.textContent = `Count → ${label} · ${number(row.shoppers)} shoppers · median of 8 runs · lower is better`;
        cost.textContent = `Batch wall time ↓ ${pair(row.wall_ms)} ms · Peak RAM ↓ ${pair(row.peak_mib)} MiB · ` +
          `Warm p95 ↓ ${pair(row.p95_us)} µs per call.`;
      }
    }
    draw();
    root.hidden = false;
  }
  // The ten markers describe the source with first choice at each slot.
  // A bonus pool can also contain new products, so never label these hits.
  function shelves(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const rules = rows.filter(r => r.order === "raw");
    const shelf = choose("Display rule", rules.map((r, i) => [i,
      +r.step ? `Mixed · 1 in ${r.step}` : `${r.policy} only`]));
    shelf.value = "5";
    const fields = {
      new_hits: "First-time hits", repeat_hits: "Repeat hits",
      buyers_with_new_hit: "Buyers with a first-time hit", recall_at_10: "Mean recall",
      distinct_at_10: "Distinct products",
    };
    const metric = choose("Also compare at 10", Object.entries(fields));
    const places = element("ol", undefined, "tr-places");
    places.setAttribute("aria-hidden", "true");
    const priority = element("p", undefined, "tr-meaning");
    plot.append(places, priority);
    function pair() {
      const head = element("div", undefined, "tr-plot-heading");
      const label = element("strong"), scale = element("span");
      head.append(label, scale);
      plot.append(head);
      const raw = bar(plot, "original", "Raw");
      const net = bar(plot, "ranknet", "RankNet");
      return (title, field, a, b) => {
        const percent = field === "recall_at_10", ndcg = field === "ndcg_at_10";
        const distinct = field === "distinct_at_10";
        const max = percent || ndcg ? 1 : distinct ? 128 : Math.max(...rows.map(r => +r[field]));
        const format = v => percent ? `${number(v * 100, 2)}%` : number(v, ndcg ? 5 : 0);
        label.textContent = title;
        scale.textContent = `${distinct ? "Catalog" : "↑ Higher is better"} · 0–${percent ? "100%" : number(max)}`;
        raw(a[field] / max, format(a[field]));
        net(b[field] / max, format(b[field]));
      };
    }
    const quality = pair(), other = pair();
    const caption = element("p", undefined, "tr-size");
    plot.append(caption);
    function draw() {
      const a = rules[+shelf.value];
      const b = rows.find(r => r.order === "RankNet" && r.policy === a.policy && r.step === a.step);
      const gap = +a.step, preferred = [];
      places.replaceChildren(...Array.from({ length: 10 }, (_, i) => {
        const pos = i + 1;
        const newItem = gap ? pos % gap === 0 : a.policy === "Unseen";
        if (newItem) preferred.push(pos);
        const tile = element("li", pos, newItem ? "tr-found" : "");
        tile.append(element("span", newItem ? "N" : gap ? "B" : a.policy[0]));
        tile.style.setProperty("--step", i);
        return tile;
      }));
      priority.textContent = gap
        ? `N · Unseen first at ${preferred.join(", ")}. ${gap === 1 ? "Bonus is the fallback." : "B · Bonus first elsewhere."}`
        : `${a.policy === "Unseen" ? "N" : a.policy[0]} · ${a.policy} fills all ten slots.`;
      quality("NDCG@10", "ndcg_at_10", a, b);
      other(fields[metric.value], metric.value, a, b);
      caption.textContent = `First-time hits: ${number(a.new_hits)} → ${number(b.new_hits)}. Buyers with at least one: ${number(a.buyers_with_new_hit)} → ${number(b.buyers_with_new_hit)} of 1,161.`;
    }
    draw();
    root.hidden = false;
  }
  // The tiles show the first shopper. Only the two ranking controls move
  // them; changing the ruler measures the same lists a different way.
  function diversity(root, rows) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const baseline = rows[0];
    const signal = choose("Penalize similarity in", [["Text", "Descriptions"], ["Buyers", "Buyers"]]);
    const penalty = choose("Penalty in ranks", rows.slice(0, 6).map(r => [r.penalty,
      r.penalty ? String(r.penalty) : "0 · RankNet"]));
    const ruler = choose("Measure overlap in", [["text_overlap", "Descriptions"], ["buyer_overlap", "Buyers"]]);
    let previous = "8";
    penalty.value = previous;
    const toggle = element("button");
    toggle.type = "button";
    toggle.addEventListener("click", () => {
      penalty.value = +penalty.value ? "0" : previous;
      draw();
    });
    const heading = element("div", undefined, "tr-plot-heading");
    heading.append(element("strong", "One shopper’s shelf"), toggle);
    const list = element("ol", undefined, "tr-gifts");
    const note = element("p", undefined, "tr-meaning");
    plot.before(heading, list);
    plot.append(note);
    // Product IDs in the order of the artwork, five items per row.
    const items = [
      [82, "Green clock"], [83, "Red clock"], [84, "Pink clock"], [79, "Rose teacup"], [117, "Heart lantern"],
      [20, "Home mat"], [102, "Flag mat"], [0, "Dot mat"], [99, "Egg cup"], [26, "Card game"],
      [51, "Space bag"], [2, "Dot bag"], [122, "Jumbo bag"], [42, "Baking set"], [58, "Coat rack"],
    ];
    const tiles = new Map(items.map(([id, label], i) => {
      const tile = element("li");
      const icon = element("span");
      icon.setAttribute("aria-hidden", "true");
      icon.style.backgroundPosition = `${(i % 5) * 25}% ${Math.floor(i / 5) * 50}%`;
      tile.dataset.id = id;
      tile.append(icon, element("b"), element("span", label));
      return [id, tile];
    }));
    function move(ids) {
      const order = ids.map(id => tiles.get(id));
      if (order.every((tile, i) => list.children[i] === tile)) return;
      const animate = list.children.length > 0 && matchMedia("(prefers-reduced-motion: no-preference)").matches;
      const before = new Map();
      if (animate) for (const tile of list.children) before.set(tile, tile.getBoundingClientRect());
      list.replaceChildren(...order);
      order.forEach((tile, i) => { tile.querySelector("b").textContent = i + 1; });
      if (animate) for (const tile of order) {
        const old = before.get(tile), box = tile.getBoundingClientRect();
        if (old && old.x === box.x && old.y === box.y) continue;
        const from = old ? {transform: `translate(${old.x - box.x}px, ${old.y - box.y}px)`} : {opacity: 0};
        tile.animate?.([from, {transform: "none", opacity: 1}], {duration: 320, easing: "ease-out"});
      }
    }
    function comparison() {
      const heading = element("div", undefined, "tr-plot-heading");
      const name = element("strong"), axis = element("span");
      heading.append(name, axis);
      plot.append(heading);
      const base = bar(plot, "original", "RankNet");
      const after = bar(plot, "match", "Selected");
      return (row, title, field, limit, direction) => {
        name.textContent = title;
        axis.textContent = `${direction} · 0–${limit}`;
        base(baseline[field] / limit, number(baseline[field], 5));
        after(row[field] / limit, number(row[field], 5));
      };
    }
    const overlap = comparison(), quality = comparison();
    const hits = element("p", undefined, "tr-size");
    plot.append(hits);
    function draw() {
      const p = +penalty.value;
      if (p) previous = penalty.value;
      toggle.textContent = p ? "Show original" : `Restore penalty ${previous}`;
      const row = rows.find(r => r.signal === signal.value && r.penalty === p);
      const ids = row.first_shelf.split(" ").map(Number);
      move(ids);
      const red = ids.indexOf(83) + 1;
      const place = red === 2 ? "stays second" : red ? `moves from 2 to ${red}` : "leaves the top ten";
      note.textContent = `The red clock ${place}. The green clock stays first. Below: averages across shoppers.`;
      const text = ruler.value === "text_overlap";
      overlap(row, text ? "Text overlap" : "Buyer overlap", ruler.value, text ? 0.15 : 0.4, "↓ Less alike");
      quality(row, "NDCG@10", "ndcg", 1, "↑ Higher is better");
      hits.textContent = `First-time hits: ${baseline.first_time_hits} → ${row.first_time_hits}. `
        + `Buyers with at least one: ${baseline.buyers_with_new_hit} → ${row.buyers_with_new_hit} of 1,161.`;
    }
    draw();
    root.hidden = false;
  }
  // The graph limit applies per source area. Slots truncate the final list
  // after summing over visible areas and removing those the visitor saw.
  function peerLinks(root, { slots, rows }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const limit = choose("Links per area", rows.map(r => [r.neighbors, r.neighbors === 293 ? "293 · all" : r.neighbors]));
    const cutoff = choose("List slots", slots.map(k => [k, k]));
    const metric = choose("Compare", [["hits", "Hits"], ["ndcg", "NDCG"], ["areas", "Areas shown"], ["short", "Short lists"]]);
    limit.value = cutoff.value = "10";
    const full = rows.at(-1);
    const heading = (text, direction) => {
      const line = element("div", undefined, "tr-plot-heading");
      line.append(element("strong", text), element("span", direction));
      plot.append(line);
      return line;
    };
    const quality = heading("", "");
    const base = bar(plot, "original", "All links"), chosen = bar(plot, "match", "Selected");
    const cards = outcomeCards(plot, ["Lost hits", "Gained hits", "Areas shown", "Short lists"]);
    const summary = element("p");
    plot.append(summary);
    heading("Graph size", "↓ Less storage");
    const before = bar(plot, "original", "All links"), after = bar(plot, "match", "Selected");
    const memory = element("p");
    plot.append(memory);
    heading("Visitor d10003", "Hidden area: 3");
    const list = element("ol", undefined, "tr-places");
    const answer = element("p", undefined, "tr-meaning");
    plot.append(list, answer);
    function draw() {
      const row = rows.find(r => r.neighbors === +limit.value);
      const k = +cutoff.value, j = cutoff.selectedIndex, name = metric.value;
      const a = full.at[j], b = row.at[j];
      const [max, direction] = {
        hits: [3398, "↑ Higher is better"], ndcg: [1, "↑ Earlier hits earn more"],
        areas: [294, "Distinct areas out of 294"], short: [3398, "↓ Fewer is better"],
      }[name];
      quality.firstChild.textContent = `${metric.selectedOptions[0].text}@${k}`;
      quality.lastChild.textContent = direction;
      const value = x => number(x, name === "ndcg" ? 5 : 0);
      base(a[name] / max, value(a[name]));
      chosen(b[name] / max, value(b[name]));
      [b.lost, b.gained, b.areas, b.short].forEach((v, i) => { cards[i].textContent = number(v); });
      summary.textContent = `${number(b.hits)} of 3,398 hidden visits found. Net change from all links: ${b.hits > a.hits ? "+" : ""}${number(b.hits - a.hits)}.`;
      before(1, `${number(full.bytes)} B`);
      after(row.bytes / full.bytes, `${number(row.bytes)} B`);
      memory.textContent = `${number(row.edges)} links · ${number(100 * row.bytes / full.bytes, 1)}% of full graph storage. Whole process: ${number(row.wall_ms, 2)} ms · ${number(row.peak_mib, 2)} MiB peak RAM for ten slots.`;
      const shown = row.example.suggestions.slice(0, k);
      const pos = shown.findIndex(s => s.area === row.example.hidden);
      list.replaceChildren(...Array.from({length: k}, (_, i) => {
        const item = shown[i];
        const place = element("li", item ? item.area : "—");
        const label = item ? `area ${item.area}, ${item.title}` : "empty";
        place.setAttribute("aria-label", `Rank ${i + 1}: ${label}${i === pos ? ", hit" : ""}`);
        if (i === pos) place.className = "tr-found";
        return place;
      }));
      const found = pos < 0 ? "Knowledge Base missed." : `Knowledge Base at rank ${pos + 1}.`;
      answer.textContent = `First: ${shown[0].title} (${shown[0].area}). ${found} ${shown.length} of ${k} slots filled.`;
    }
    draw();
    root.hidden = false;
  }
  // Rows are the old model's ranks; columns are the vote model's ranks.
  // Rank zero means the hidden area did not reach the first ten.
  function peerRanks(root, data) {
    const { choose, plot } = panel(root, draw);
    const split = choose("Visitors", [["test", "Held-out test"], ["validation", "Validation"]]);
    const slots = choose("Slots", Array.from({ length: 10 }, (_, i) => [i + 1, i + 1]));
    slots.value = "10";
    const cohort = choose("Visible areas", [["all", "All"], [0, "One"], [1, "Two or three"], [2, "Four or more"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", "↑ Higher is better"));
    const people = element("p", undefined, "tr-meaning");
    plot.append(heading, people);
    const base = bar(plot, "original", "Base net");
    const vote = bar(plot, "match", "Vote net");
    const counts = outcomeCards(plot, ["Base only", "Votes only", "Both", "Neither"]);
    const note = element("p");
    const gain = element("div", undefined, "tr-plot-heading");
    const metric = element("strong");
    gain.append(metric, element("span", "↑ Earlier hits earn more"));
    plot.append(note, gain);
    const oldScore = bar(plot, "original", "Base net");
    const newScore = bar(plot, "match", "Vote net");
    function draw() {
      const k = Number(slots.value);
      const grids = data[split.value];
      const selected = cohort.value === "all" ? grids : [grids[Number(cohort.value)]];
      const credit = rank => rank > 0 && rank <= k ? 1 / Math.log2(rank + 1) : 0;
      let n = 0, a = 0, b = 0, both = 0, before = 0, after = 0;
      for (const grid of selected) {
        grid.forEach((row, i) => row.forEach((v, j) => {
          const x = credit(i), y = credit(j);
          n += v;
          if (x) a += v;
          if (y) b += v;
          if (x && y) both += v;
          before += x * v;
          after += y * v;
        }));
      }
      title.textContent = `Hit rate@${k}`;
      people.textContent = `${number(n)} visitors · ${number(a)} hits with the base net, ${number(b)} with votes.`;
      base(a / n, `${number(100 * a / n, 2)}%`);
      vote(b / n, `${number(100 * b / n, 2)}%`);
      [a - both, b - both, both, n - a - b + both].forEach((v, i) => { counts[i].textContent = number(v); });
      note.textContent = `Net change: ${b > a ? "+" : ""}${number(b - a)} hits. Both models rank the same unseen areas.`;
      metric.textContent = `NDCG@${k}`;
      oldScore(before / n, number(before / n, 5));
      newScore(after / n, number(after / n, 5));
    }
    draw();
    root.hidden = false;
  }
  // Lesson 36 starts with the sign's fixed forecast, before either fit.
  function stops(root, source) {
    if (location.pathname.endsWith("/print.html")) return;
    const rows = source.trim().split("\n").slice(1).map(row => row.split(","));
    const errors = name => rows.filter(r => r[0] === name).map(r => Math.abs(r[2] - r[3]));
    const market = errors("Market"), [hill] = errors("Hill");
    const { choose, plot } = panel(root, draw);
    const trips = choose("Market trips", market.map((_, i) => [i + 1, i + 1]));
    const error = choose("Hill error", Array.from({ length: 9 }, (_, i) => [i, `${i} min`]));
    const metric = choose("Error ↓", [["rmse", "RMSE"], ["mae", "MAE"]]);
    trips.value = market.length;
    error.value = hill;
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const formula = element("p", undefined, "tr-meaning");
    plot.append(heading, formula);
    const pooled = bar(plot, "network", "Per trip");
    const mean = bar(plot, "text", "Mean of stops");
    const weighted = bar(plot, "weighted", "Equal weight");
    const note = element("p", undefined, "tr-size");
    plot.append(note);
    function draw() {
      const n = Number(trips.value), h = Number(error.value);
      const square = metric.value === "rmse";
      const power = x => square ? x * x : x;
      const finish = x => square ? Math.sqrt(x) : x;
      const sum = market.slice(0, n).reduce((s, x) => s + power(x), 0);
      const perTrip = finish((sum + power(h)) / (n + 1));
      const perStop = (finish(sum / n) + h) / 2;
      const balanced = finish((sum / n + power(h)) / 2);
      title.textContent = `${square ? "RMSE" : "MAE"} ↓ · lower is better`;
      count.textContent = `${n + 1} trips · 2 stops`;
      const ratio = `(${sum} + ${power(h)}) / ${n + 1}`;
      formula.textContent = `Per trip: ${square ? `√(${ratio})` : ratio} = ${number(perTrip, 3)} min. ` +
        `Hill counts for ${number(100 / (n + 1), 1)}% of trips and 50% of stops.`;
      const show = (update, value) => update(value / 8, `${number(value, 3)} min`);
      show(pooled, perTrip);
      show(mean, perStop);
      show(weighted, balanced);
      const why = h === 1 ? "Every trip has the same error. All three scores agree." :
        square ? "Mean of stops takes two square roots first. Equal weight takes one square root at the end." :
        "MAE uses no square root. Both ways of giving the stops equal weight agree.";
      note.textContent = `${why} Scale: 0–8 min.`;
    }
    draw();
    root.hidden = false;
  }
  // Both experiments use a setup and two timed commands. Rust adds each
  // session's new fit times and file sizes, but takes the higher RAM peak.
  function searchCosts(root, data) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const [done, left] = data.epochs, all = done + left;
    const growing = root.hasAttribute("data-search-extension");
    const scopes = growing ? {
      incremental: ["Next command", "Fresh", "Extend", all, left,
        "Four settings are finished. Train six settings again, or copy twelve models and train only the two new settings."],
      from_start: ["Plan from scratch", "One run", "Two runs", all, all,
        "Compare six settings in one search with four settings followed by two more. Count both output folders for the two runs."],
    } : {
      second_session: ["Work after the pause", "Restart", "Resume", all, left,
        "The first six fits have already finished. Count only what happens next."],
      from_start: ["Plan from scratch", "One run", "Two runs", all, all,
        "Compare one uninterrupted search with two sessions of six fits each."],
      including_sunk: ["Include earlier work", "Restart", "Resume", done + all, all,
        "Count the first six fits on both sides. Starting over repeats them."],
    };
    const order = growing ? ["fresh", "extend"] : ["restart", "resume"];
    const scope = choose("What counts?", Object.entries(scopes).map(([k, [label]]) => [k, label]));
    const measures = [["wall_ms", "Wall time"], ["operation_ms", "Fit time"], ["peak_mib", "Peak RAM"]];
    if (growing) measures.push(["output_bytes", "Output size"]);
    const metric = choose("Measure", measures);
    const round = choose("Round", [[0, "Median"], ...Array.from({ length: 6 }, (_, i) => [i + 1, i + 1])]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong");
    heading.append(title, element("span", "↓ Lower is better"));
    const note = element("p", undefined, "tr-meaning");
    plot.append(heading, note);
    const first = bar(plot, "text", ""), second = bar(plot, "network", "");
    const delta = element("strong", undefined, "tr-size"), detail = element("p");
    plot.append(delta, detail);
    function draw() {
      const [, a, b, passesA, passesB, meaning] = scopes[scope.value];
      const key = metric.value, r = round.selectedIndex, ram = key === "peak_mib";
      const files = key === "output_bytes";
      const unit = files ? "KiB" : ram ? "MiB" : "ms", digits = ram ? 3 : 2;
      const format = n => number(files ? n / 1024 : n, digits);
      const bytes = n => number(n, Number.isInteger(n) ? 0 : 1);
      const m = data[scope.value][key];
      const [x, y] = r ? m.pairs[r - 1] : [m.previous, m.current];
      const max = Math.max(...m.pairs.flat());
      title.textContent = `${metric.selectedOptions[0].text} (${unit})`;
      note.textContent = `${meaning} ${r ? `Round ${r}: setup, then ${order[1 - r % 2]} and ${order[r % 2]}.` : "Medians of six pairs."}`;
      first(x / max, format(x), `${a} · ${passesA} epochs`);
      second(y / max, format(y), `${b} · ${passesB} epochs`);
      const d = r ? y - x : m.paired_delta;
      delta.textContent = `${r ? "Change" : "Median paired change"}: ${d > 0 ? "+" : ""}${format(d)} ${unit}. ${b} was lower in ${m.wins} of 6 pairs.`;
      detail.textContent = files ? `Logical file bytes: ${bytes(x)} → ${bytes(y)}. The new folder skips old logs and optimizer checkpoints. Physical disk use can differ.`
        : ram ? `Peak bytes: ${bytes(x * 1048576)} → ${bytes(y * 1048576)}. For two sessions, take the higher peak.`
        : key === "wall_ms" ? "Wall time includes startup, input scans, verification, training and output through exit."
        : "Sum the training, validation and checkpoint times of the fits actually run. Reused fits cost no new training time.";
    }
    draw();
    root.hidden = false;
  }
  // Keep the same seeds on both sides. Compare their mean scores without
  // pooling predictions or changing the saved model.
  function memberGrid(root, trials) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = choicePanel(root, draw);
    const ids = trials[0].map(f => f.seed);
    const pairs = [...ids].reverse().map(skip => ids.filter(s => s !== skip));
    const sets = [ids, ...pairs, ...ids.map(s => [s])];
    const sample = choose("Training seeds", sets.map((set, i) => [set.join(","), i === 0 ? "All three" : set.join(" + ")]));
    const metric = choose("Compare", [
      ["loss", "Log loss ↓"], ["hits", "Correct grades ↑"], ["f1", "Macro F1 ↑"], ["bytes", "File bytes ↓"],
    ]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const scale = element("p", undefined, "tr-meaning");
    plot.append(heading, scale);
    const single = bar(plot, "text", "Single"), shared = bar(plot, "network", "Shared");
    const gap = element("strong", undefined, "tr-size"), choice = element("p");
    plot.append(gap, choice);
    function draw() {
      const seeds = sets[sample.selectedIndex], n = seeds.length, key = metric.value;
      const fits = trials.map(runs => runs.filter(f => seeds.includes(f.seed)));
      const means = field => fits.map(rows => rows.reduce((sum, f) => sum + f[field], 0) / n);
      const [a, b] = means(key), [oneLoss, sharedLoss] = means("loss");
      const max = key === "hits" ? 288 : key === "f1" ? 1 : Math.max(...trials.flat().map(f => f[key]));
      const digits = key === "bytes" ? 0 : key === "hits" ? (n === 1 ? 0 : 2) : 6;
      const higher = key === "hits" || key === "f1";
      title.textContent = `${metric.selectedOptions[0].text} ${higher ? "Higher" : "Lower"} is better`;
      count.textContent = `${2 * n} fits · 288 validation rows each`;
      scale.textContent = (n === 1 ? `Seed ${seeds[0]}` : `Mean across seeds ${seeds.join(", ")}`) +
        ` · scale 0–${number(max, key === "loss" ? 6 : 0)}`;
      single(a / max, number(a, digits));
      shared(b / max, number(b, digits));
      const winner = sharedLoss < oneLoss ? "Shared" : "Single";
      gap.textContent = `${winner} has the lower log loss by ${number(Math.abs(oneLoss - sharedLoss), 6)}.`;
      const wins = fits[1].filter((f, i) => f.loss < fits[0][i].loss).length;
      choice.textContent = (n > 1 ? `Shared has lower log loss on ${wins} of ${n} seeds. ` : "") +
        "The full search picked Single on mean log loss and kept its first seed, 42.";
    }
    draw();
    root.hidden = false;
  }
  // Replay subsets of a measured leaderboard. Changing the displayed metric
  // never changes which trial won on the mean across the three model seeds.
  function searchBudget(root, { ranked, samples, subsets }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const metric = choose("Compare", [
      ["mean", "Mean NDCG@10 ↑"],
      ["first", "Seed 42 NDCG@10 ↑"],
      ["epochs", "Completed epochs ↓"],
    ]);
    const seed = choose("Search seed", samples.map(s => [s.seed, s.seed]));
    const budget = choose("Trial budget", ranked.map((_, i) => [i + 1, i + 1]));
    budget.value = "4";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const description = element("p", undefined, "tr-meaning");
    const cells = element("div", undefined, "tr-trials");
    cells.setAttribute("aria-hidden", "true");
    const tiles = ranked.map((_, i) => element("span", i + 1));
    cells.append(...tiles);
    const settings = element("p");
    const scale = element("p", undefined, "tr-size");
    plot.append(heading, description, cells, settings, scale);
    const sample = bar(plot, "network", ""), full = bar(plot, "text", "");
    const outcome = element("p"), possible = element("p", undefined, "tr-size");
    plot.append(outcome, possible);
    const epochs = trials => trials.reduce((n, t) => n + t.epochs, 0);
    const total = epochs(ranked);
    function draw() {
      const n = Number(budget.value);
      const ids = samples[seed.selectedIndex].order.slice(0, n).sort((a, b) => a - b);
      const trials = ranked.filter(t => ids.includes(t.id));
      const [pick] = trials, [best] = ranked;
      title.textContent = `Trial ${pick.id} wins`;
      count.textContent = `${n * 3} fits · ${epochs(trials)} epochs`;
      description.textContent = `Width ${pick.width} · learning rate ${pick.rate} · patience ${pick.patience}`;
      tiles.forEach((tile, i) => {
        tile.classList.toggle("included", ids.includes(i + 1));
        tile.classList.toggle("winner", i + 1 === pick.id);
      });
      settings.textContent = `Trials in fit order: ${ids.join(", ")}. The solid box marks the winner.`;
      const key = metric.value;
      const cost = key === "epochs";
      const limit = cost ? total : 1;
      scale.textContent = `${cost ? "" : "Validation · "}${metric.selectedOptions[0].text} · ${cost ? "lower" : "higher"} is better · scale 0–${limit}`;
      const a = cost ? epochs(trials) : pick[key], b = cost ? total : best[key];
      sample(a / limit, number(a, cost ? 0 : 6), `Sample · ${cost ? `${n * 3} fits` : `trial ${pick.id}`}`);
      full(b / limit, number(b, cost ? 0 : 6), `Full · ${cost ? "36 fits" : `trial ${best.id}`}`);
      outcome.textContent = `Gap in the three-seed mean: ${number(best.mean - pick.mean, 6)}. ` +
        (pick.same_model ? "The seed-42 models are identical." : "The seed-42 models differ.");
      const { total: sets, winner, model } = subsets[n - 1];
      possible.textContent = `All subsets of this size: ${winner} of ${sets} select trial ${best.id}. ` +
        `${model} of ${sets} select its seed-42 model.`;
    }
    draw();
    root.hidden = false;
  }
  // Step through the recorded decisions. Never extend a stopped run with
  // observations from the longer one, or use held-out scores for selection.
  function stopping(root, tasks) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", tasks.map(t => [t.title, t.title]));
    const seed = choose("Training seed", tasks[0].seeds.map(s => [s.seed, s.seed]));
    const fold = choose("Fold", tasks[0].seeds[0].folds.map((_, i) => [i, i]));
    const epoch = choose("Epoch", []);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(heading, meaning);
    const rules = ["Margin 0", "Margin 0.01"];
    const waits = rules.map((rule, i) => {
      const update = bar(plot, i ? "text" : "network", rule);
      const decision = element("p");
      plot.append(decision);
      return { update, decision };
    });
    const result = element("p", undefined, "tr-size");
    plot.append(result);
    const outer = rules.map((rule, i) => bar(plot, i ? "text" : "network", rule));
    const saved = element("p");
    plot.append(saved);
    let previous;
    function draw() {
      const task = tasks[data.selectedIndex];
      const run = task.seeds[seed.selectedIndex].folds[fold.selectedIndex];
      if (previous !== run) {
        epoch.replaceChildren(...run.curve.map((_, i) => new Option(i + 1, i + 1)));
        epoch.value = run.completed[1];
        previous = run;
      }
      const step = Number(epoch.value), higher = task.metric.endsWith("↑");
      title.textContent = `Validation ${task.metric} · ${number(run.curve[step - 1], 6)}`;
      count.textContent = `Epoch ${step} · limit ${task.limit}`;
      meaning.textContent = `${higher ? "Higher" : "Lower"} is better. The bars count epochs since a save. ` +
        `At ${task.patience}, patience runs out.`;
      for (const [i, { update, decision }] of waits.entries()) {
        const end = run.completed[i], seen = Math.min(step, end);
        const pick = run.accepted[i].findLast(e => e <= seen);
        const age = seen - pick;
        update(age / task.patience, `${age} / ${task.patience}`);
        const action = step > end ? `Stopped at epoch ${end}.` :
          age === task.patience ? "Patience exhausted." : step === task.limit ? "Epoch limit reached." :
          age === 0 ? "Saved." : "Waiting.";
        decision.textContent = `${action} Selected epoch ${pick} · ${number(run.curve[pick - 1], 6)}.`;
      }
      const max = higher ? 1 : Math.ceil(10 * Math.max(...task.seeds.flatMap(s =>
        s.folds.flatMap(f => f.outer)))) / 10;
      result.textContent = `Final held-out ${task.metric} · scale 0–${max}. Scored only after selection.`;
      outer.forEach((update, i) => update(run.outer[i] / max, number(run.outer[i], 6)));
      const [a, b] = run.completed;
      saved.textContent = `Total epochs: ${a} → ${b}. ` +
        (run.accepted[0].at(-1) === run.accepted[1].at(-1) ? "Both selected the same model." :
        `The margin saved ${a - b} ${a - b === 1 ? "pass" : "passes"}.`);
    }
    draw();
    root.hidden = false;
  }
  function crossValidation(root, tasks) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", tasks.map(t => [t.title, t.title]));
    data.value = "Motion";
    const seed = choose("Training seed", tasks[0].seeds.map(s => [s.seed, s.seed]));
    const metric = choose("Measure", []);
    const focus = choose("Inspect fold", tasks[0].seeds[0].folds.map((_, i) => [i, i]));
    focus.value = "4";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(heading, meaning);
    const pooled = bar(plot, "network", "Pooled"), equal = bar(plot, "text", "Fold mean");
    const delta = element("p", undefined, "tr-size");
    plot.append(delta);
    const bars = Array.from(focus.options, () => bar(plot, "outer", ""));
    const note = element("p", undefined, "tr-size");
    plot.append(note);
    let previous;
    function draw() {
      const task = tasks[data.selectedIndex];
      if (task !== previous) {
        const index = task.metrics.indexOf(metric.selectedOptions[0]?.text);
        metric.replaceChildren(...task.metrics.map((m, i) => new Option(m, i)));
        metric.selectedIndex = Math.max(0, index);
        previous = task;
      }
      const run = task.seeds[seed.selectedIndex], k = metric.selectedIndex;
      const sizes = run.folds.map(f => task.unit === "windows" ? f.rows : f.ids);
      const total = sizes.reduce((a, b) => a + b);
      const higher = task.metrics[k].endsWith("↑");
      const max = higher ? 1 : Math.ceil(10 * Math.max(...task.seeds.flatMap(s =>
        s.folds.map(f => f.outer[k])))) / 10;
      title.textContent = `${task.metrics[k]} · ${higher ? "higher" : "lower"} is better`;
      count.textContent = `${number(total)} ${task.unit} · seed ${run.seed}`;
      const macro = task.metrics[k].startsWith("Macro");
      meaning.textContent = (macro ? "Pooled F1 uses class counts across all five folds." :
        `Pooling counts all ${task.unit} equally.`) + ` The fold mean gives each fold 20%. Scale: 0–${max}.`;
      pooled(run.pooled[k] / max, number(run.pooled[k], 6));
      equal(run.equal[k] / max, number(run.equal[k], 6));
      const difference = run.equal[k] - run.pooled[k];
      delta.textContent = `Fold mean minus pooled: ${difference > 0 ? "+" : ""}${number(difference, 6)}. Held-out scores:`;
      const id = focus.selectedIndex, fold = run.folds[id];
      bars.forEach((update, i) => {
        const value = run.folds[i].outer[k];
        update(value / max, number(value, 6), `${i === id ? "→ " : ""}Fold ${i} · ${number(sizes[i])}`);
      });
      note.textContent = `Fold ${id}: ${number(fold.rows)} rows from ${fold.ids} ${task.unit === "windows" ? "people" : task.unit} ` +
        `(${number(100 * sizes[id] / total, 2)}% of all ${task.unit}). ` +
        `The selection set chose epoch ${fold.epoch} by ${task.metrics[0]}. ` +
        `${task.metrics[k]} at that epoch: ${number(fold.selection[k], 6)} on selection, ${number(fold.outer[k], 6)} on held-out data.`;
    }
    draw();
    root.hidden = false;
  }
  // Read the two fixed takes from the same unquoted numeric CSV as lesson 35.
  function listeners(root, source) {
    if (location.pathname.endsWith("/print.html")) return;
    const takes = source.trim().split("\n").slice(1).map(line => line.split(",").map(Number));
    const { choose, plot } = panel(root, draw);
    const counts = Array.from({length: 7}, (_, i) => [i, `${i} listener${i === 1 ? "" : "s"}`]);
    const audience = takes.map(([, seconds, n]) => {
      const control = choose(`${seconds} s recording`, counts);
      control.value = n;
      return control;
    });
    const metric = choose("Error ↓", [["rmse", "RMSE"], ["mae", "MAE"]]);
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), mass = element("span");
    heading.append(title, mass);
    const formula = element("p", undefined, "tr-meaning");
    plot.append(heading, formula);
    const bars = ["text", "network"].map((id, i) => bar(plot, id, `Predict ${takes[0][3 + i]} s`));
    const result = element("p", undefined, "tr-size");
    plot.append(result);
    function draw() {
      const [a, b] = audience.map(control => Number(control.value));
      const total = a + b;
      const square = metric.value === "rmse";
      const name = square ? "RMSE" : "MAE";
      title.textContent = `${name} ↓ · lower is better`;
      if (!total) {
        mass.textContent = "No listeners";
        formula.textContent = "The total weight is zero. Give at least one recording a listener.";
        bars.forEach(update => update(0, "—"));
        result.textContent = "The scorer would reject this file.";
        return;
      }
      const effective = total ** 2 / (a ** 2 + b ** 2);
      mass.textContent = `Total weight ${total} · effective rows ${number(effective, 2)}`;
      const errors = bars.map((update, i) => {
        const [x, y] = takes.map(row => Math.abs(row[1] - row[3 + i]) ** (square ? 2 : 1));
        const mean = (a * x + b * y) / total;
        const value = square ? Math.sqrt(mean) : mean;
        update(value / 5, `${number(value, 3)} s`);
        if (i === 1) {
          const ratio = `(${a} × ${x} + ${b} × ${y}) / ${total}`;
          formula.textContent = `Predict 8 s: ${square ? `√(${ratio})` : ratio} = ${number(value, 3)} s.`;
        }
        return value;
      });
      const winner = errors[0] === errors[1] ? "Both predictions tie." :
        `Predicting ${errors[0] < errors[1] ? 6 : 8} s gives the smaller error.`;
      result.textContent = `${winner} Scale: 0–5 s. The two recordings stay fixed.`;
    }
    draw();
    root.hidden = false;
  }
  function weightedEvaluation(root, { tasks, methods }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const data = choose("Dataset", tasks.map(t => [t.dataset, t.dataset]));
    const split = choose("Split", [["validation", "Validation"], ["test", "Test"]]);
    const vote = choose("One vote per", [["row", "Row"], ["group", "Class"]]);
    const metric = choose("Measure", []);
    data.value = "Spambase";
    const heading = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), count = element("span");
    heading.append(title, count);
    const meaning = element("p", undefined, "tr-meaning");
    plot.append(heading, meaning);
    const bars = methods.map((name, i) => bar(plot, i === 5 ? "XGBoost" : i === 4 ? "TabRivet" : "seed", name));
    const note = element("p"), comparison = element("p", undefined, "tr-size");
    plot.append(note, comparison);
    let previous;
    function draw() {
      const task = tasks[data.selectedIndex], { populations, metrics } = task;
      if (previous !== task) {
        const index = Math.max(metric.selectedIndex, 0);
        metric.replaceChildren(...metrics.map((name, i) => new Option(name, i)));
        metric.selectedIndex = index;
        vote.options[1].textContent = populations[1].vote;
        previous = task;
      }
      const pair = populations.filter(p => p.split === split.value);
      const group = pair[vote.selectedIndex], k = metric.selectedIndex;
      const higher = metrics[k].endsWith("↑");
      const max = higher ? 1 : Math.ceil(100 * Math.max(...populations.flatMap(p => p.scores.map(v => v[k])))) / 100;
      title.textContent = `${metrics[k]} · ${higher ? "higher" : "lower"} is better`;
      count.textContent = `${number(group.rows)} rows · ${number(group.effective, 2)} effective`;
      meaning.textContent = `One vote per ${group.vote.toLowerCase()} · total weight ${number(group.mass)}. ` +
        `Scale: 0–${number(max, higher ? 0 : 2)} for both splits and both voting rules.`;
      bars.forEach((update, i) => {
        const value = group.scores[i][k];
        update(value / max, number(value, 6));
      });
      note.textContent = "TabRivet: three seeds, their average score and the score after averaging predictions. XGBoost: identical seed exports.";
      const order = pair.map(p => {
        const ids = [0, 1, 2].sort((a, b) => (p.scores[a][k] - p.scores[b][k]) * (higher ? -1 : 1));
        const ranking = ids.map((id, i) => {
          const join = !i ? "" : p.scores[ids[i - 1]][k] === p.scores[id][k] ? " = " : " → ";
          return join + methods[id].split(" ")[1];
        });
        return `${p.vote}: ${ranking.join("")}`;
      });
      comparison.textContent = `Individual seeds, best first. ${order.join(". ")}.`;
    }
    draw();
    root.hidden = false;
  }
  // Exact constant-predictor optima, separate from the measured AdamW fits.
  function bells(root) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const short = choose("2 s take · weight", [0.5, 0, 1, 1.5, 2, 3].map(w => [w, w]));
    const long = element("input"), label = element("label", "10 s take · weight");
    Object.assign(long, { type: "range", min: "0", max: "3", step: "0.1", value: "1.5" });
    long.setAttribute("aria-label", label.textContent);
    const range = element("span", undefined, "tr-temperature");
    range.append(element("span", "0"), long, element("span", "3"));
    label.append(range);
    root.querySelector(".tr-controls").append(label);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scale = element("span");
    head.append(title, scale);
    plot.append(head);
    const left = bar(plot, "original", "2 s take"), right = bar(plot, "network", "10 s take");
    const formula = element("p", undefined, "tr-meaning"), result = element("p", undefined, "tr-size");
    plot.append(formula, result);
    function draw() {
      const a = +short.value, b = long.valueAsNumber, total = a + b;
      const percent = w => total ? `${number(100 * w / total, 1)}%` : "—";
      long.setAttribute("aria-valuetext", `${number(b, 1)} for the 10 second take`);
      title.textContent = `Weights: ${number(a, 1)} and ${number(b, 1)}`;
      scale.textContent = "Share of batch weight · 0–100%";
      left(total ? a / total : 0, percent(a));
      right(total ? b / total : 0, percent(b));
      if (!total) {
        formula.textContent = "All four rows now have weight zero.";
        result.textContent = "No optimum. A batch like this skips the update. A whole training CSV like this fails the check.";
        return;
      }
      const y = (2 * a + 10 * b) / total;
      const rmse = Math.hypot(y - 3, y - 9) / Math.SQRT2;
      formula.textContent = `Best constant: (2 × ${number(a, 1)} + 10 × ${number(b, 1)}) / ${number(total, 1)} = ${number(y, 2)} s.`;
      result.textContent = `Validation RMSE ↓ ${number(rmse, 2)} s. ` +
        (a === b ? "Equal weights minimize this error." : "Try equal weights to reach 3.00 s.");
    }
    long.addEventListener("input", draw);
    draw();
    root.hidden = false;
  }
  // Positive residuals suffice to show the change in slope. These are
  // derivatives with respect to the standardized prediction before averaging.
  function slopes(root) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const delta = choose("Huber threshold δ", ["0.25", "0.5", "1"].map(x => [x, x]));
    const slider = element("input");
    Object.assign(slider, { type: "range", min: "0", max: "2", step: "0.05", value: "1" });
    slider.setAttribute("aria-label", "Absolute error in training standard deviations");
    const range = element("div", undefined, "tr-temperature");
    range.append(element("span", "0 · exact"), slider, element("span", "2 · large miss"));
    root.querySelector(".tr-controls").append(range);
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), state = element("span");
    head.append(title, state);
    plot.append(head);
    const mse = bar(plot, "original", "MSE slope");
    const huber = bar(plot, "network", "Huber slope");
    const caption = element("p");
    plot.append(caption);
    function draw() {
      const x = slider.valueAsNumber, d = +delta.value;
      title.textContent = `Absolute error · ${number(x, 2)} SD`;
      state.textContent = x < d ? "Quadratic region" : x === d ? "At the join" : "Linear region";
      slider.setAttribute("aria-valuetext", `${number(x, 2)} training standard deviations`);
      mse(2 * x / 4, number(2 * x, 2));
      huber(Math.min(x, d) / 4, number(Math.min(x, d), 2));
      caption.textContent = `Absolute slopes · scale 0–4. ${x < d
        ? `Both grow with the miss up to δ = ${d}.`
        : `Huber stays at ${d} for larger misses. The squared-error slope keeps growing.`}`;
    }
    slider.addEventListener("input", draw);
    draw();
    root.hidden = false;
  }
  function robust(root, cases) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const table = choose("Dataset", [["2", "Abalone"], ["0", "Auto MPG"]]);
    const labels = choose("Training labels", [["1", "5% altered"], ["0", "Original"]]);
    const seed = choose("Seed", [["all", "All three"], ...cases[0].methods[0].rows.map(r => [r.seed, r.seed])]);
    const fields = {
      rmse: ["RMSE ↓", 4], mae: ["MAE ↓", 4], p50: ["p50 ↓", 3, "µs"],
      p95: ["p95 ↓", 3, "µs"], p99: ["p99 ↓", 3, "µs"],
      rate: ["Throughput ↑", 0, "rows/s"], mib: ["Peak RAM ↓", 2, "MiB"],
    };
    const metric = choose("Metric", Object.entries(fields).map(([key, [name]]) => [key, name]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scale = element("span");
    const note = element("p", undefined, "tr-meaning");
    head.append(title, scale);
    plot.append(head, note);
    const bars = cases[0].methods.map(({ label }) =>
      bar(plot, label.startsWith("δ") ? "network" : label, label.startsWith("δ") ? `Huber ${label}` : label));
    const summary = element("p", undefined, "tr-size");
    plot.append(summary);
    function draw() {
      const pair = cases.slice(+table.value, +table.value + 2);
      const current = pair[+labels.value], key = metric.value;
      const [name, digits, unit] = fields[key];
      const scope = unit ? "One-row inference" : "Validation";
      const aggregate = seed.value === "all" ? `${unit ? "median" : "mean"} of 3 seeds` : `seed ${seed.value}`;
      const max = Math.max(...pair.flatMap(c => c.methods.flatMap(m => m.rows.map(r => r[key]))));
      title.textContent = `${name} · ${unit || current.unit}`;
      scale.textContent = key === "rate" ? "Higher is better" : "Lower is better";
      note.textContent = `${scope} · ${aggregate} · ${current.changed} training labels changed.`;
      current.methods.forEach((method, i) => {
        const row = seed.value === "all" ? method.summary : method.rows.find(r => r.seed === +seed.value);
        bars[i](row[key] / max, number(row[key], digits));
      });
      const best = current.selected === "MSE" ? "MSE" : `Huber ${current.selected}`;
      summary.textContent = `Lowest mean validation RMSE: ${best}. At δ 0.25, the slope stops growing at ${number(current.std / 4, 2)} ${current.unit}.`;
    }
    draw();
    root.hidden = false;
  }
  // Each pair shares the two CSV splits, input matrix and tree reference.
  // Hold the axes fixed across label edits, seeds and losses for one dataset.
  function scaling(root, { cases, seeds }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const table = choose("Dataset", [[2, "Abalone"], [0, "Auto MPG"]]);
    const labels = choose("Training labels", [[1, "5% altered"], [0, "Original"]]);
    const loss = choose("Training loss", [
      [1, "Huber δ 0.25"], [2, "Huber δ 0.5"], [3, "Huber δ 1"],
      [4, "Huber 0.5 rings"], [5, "Huber 1 ring"], [6, "Huber 2 rings"], [0, "MSE"],
    ]);
    const seed = choose("Seed", [["mean", "All three"], ...seeds.map((s, i) => [i, s])]);
    function heading(detail) {
      const head = element("div", undefined, "tr-plot-heading");
      const title = element("strong");
      head.append(title, element("span", detail));
      plot.append(head);
      return title;
    }
    const modes = ["Standard", "Robust"];
    const scale = heading("Training labels only");
    const rulers = modes.map((label, i) => bar(plot, i ? "network" : "standard", label));
    const note = element("p");
    plot.append(note);
    const metric = heading("Lower is better");
    const scores = [...modes, "XGBoost"].map((label, i) => bar(plot, ["standard", "network", "XGBoost"][i], label));
    const change = element("p", undefined, "tr-size");
    plot.append(change);
    function draw() {
      const pair = cases.slice(+table.value, +table.value + 2);
      const current = pair[+labels.value], { unit, modes, trees } = current;
      const index = +loss.value, delta = [null, .25, .5, 1][index];
      const cutoffs = [.5, 1, 2], fixed = cutoffs[index - 4];
      cutoffs.forEach((x, i) => {
        const label = `Huber ${x} ${x === 1 && unit === "rings" ? "ring" : unit}`;
        if (loss.options[3 + i].text !== label) loss.options[3 + i].text = label;
      });
      const limit = Math.max(...pair.flatMap(c => c.modes.map(m => m.divisor)));
      const max = Math.max(...pair.flatMap(c => [...c.modes.flatMap(m => m.scores), c.trees].flatMap(s => s.seeds)));
      scale.textContent = `${index ? "Huber cutoff" : "One scaled unit"} · ${unit}`;
      modes.forEach(({ divisor }, i) => {
        const x = fixed ?? divisor * (delta ?? 1);
        rulers[i](x / limit, number(x, 3));
      });
      const centers = `${current.changed} labels changed. Mean ${number(modes[0].center, 2)} · median ${number(modes[1].center, 2)} ${unit}. `;
      if (fixed) {
        note.textContent = centers + `Same cutoff, different δ: standard ${number(fixed / modes[0].divisor, 4)}, robust ${number(fixed / modes[1].divisor, 4)}.`;
      } else {
        note.textContent = centers + (delta ? `Cutoff = ${delta} × divisor. A shorter bar means the slope levels off sooner.` : "Squared error has no cutoff.");
      }
      const mean = seed.value === "mean";
      const scope = mean ? "Mean validation" : `Seed ${seeds[+seed.value]} · validation`;
      metric.textContent = `${scope} RMSE ↓ · ${unit}`;
      const values = [...modes.map(m => m.scores[index]), trees].map(s => mean ? s.mean : s.seeds[+seed.value]);
      scores.forEach((update, i) => update(values[i] / max, number(values[i], 6)));
      const gap = values[1] - values[0];
      const better = modes[1].scores[index].seeds.filter((x, k) => x < modes[0].scores[index].seeds[k]).length;
      change.textContent = `Robust − standard: ${gap > 0 ? "+" : ""}${number(gap, 4)} ${unit}. `
        + `Robust scaling lowered RMSE on ${better} of ${seeds.length} seeds.`;
    }
    draw();
    root.hidden = false;
  }
  function sparseRow(root, { names, visitors }) {
    const { choose, plot } = panel(root, draw);
    const visitor = choose("Validation visitor", visitors.map((_, i) => [i + 1, `Visitor ${i + 1}`]));
    visitor.value = "8";
    const toggle = element("button", "Pack nine pairs");
    toggle.type = "button";
    visitor.parentElement.after(toggle);
    const title = element("strong");
    const path = element("p", "", "tr-meaning");
    const view = element("div", "", "tr-encoding");
    const note = element("p");
    plot.append(title, path, view, note);
    const features = ["Distinct", "Switches", "Streak", "Last count"];
    let packed = false;
    function draw() {
      const row = visitors[visitor.value - 1];
      const cells = new Map(row.cells);
      const sections = row.path.map(i => names[i]);
      title.textContent = packed ? "9 column–value pairs" : "103 channels · 94 zeros";
      path.textContent = sections.join(" → ");
      toggle.textContent = packed ? "Show 103 channels" : "Pack nine pairs";
      view.replaceChildren();
      view.classList.toggle("tr-packed", packed);
      if (packed) {
        row.cells.forEach(([j, value], i) => {
          const tile = element("div");
          tile.dataset.column = j;
          const label = i < 4 ? features[i] : `lag${9 - i} · ${sections[i - 4]}`;
          tile.append(element("span", label), element("b", `${j} : ${i < 4 ? number(value, 4) : 1}`));
          view.append(tile);
        });
        note.textContent = "Each pair stores a column number and a value. Row offsets tell us where to start and stop reading.";
      } else {
        ["Counts", "Missing", ...sections].forEach((label, i) => {
          const line = element("div", undefined, "tr-channel-line");
          const start = i < 2 ? i * 4 : 8 + (i - 2) * 19;
          const end = start + (i < 2 ? 4 : 19);
          const name = element("span", i < 2 ? label : `lag${7 - i} · ${label}`);
          name.append(element("small", `Columns ${start}–${end - 1}`));
          const strip = element("div");
          strip.setAttribute("aria-hidden", "true");
          for (let j = start; j < end; j++) {
            const v = cells.get(j);
            const dot = element("span", !v ? "" : j >= 8 ? "1" : v < 0 ? "−" : "+");
            if (v) dot.dataset.column = j;
            dot.title = `Column ${j}: ${v ?? 0}`;
            strip.append(dot);
          }
          line.append(name, strip);
          view.append(line);
        });
        const counts = features.map((label, i) => `${label} ${row.counts[i]} → ${number(row.cells[i][1], 4)}`);
        note.textContent = `${counts.join(" · ")}. All flags are zero. Ones at ${row.cells.slice(4).map(p => p[0]).join(", ")}.`;
      }
    }
    toggle.addEventListener("click", () => {
      const boxes = () => [...view.querySelectorAll("[data-column]")];
      const animate = matchMedia("(prefers-reduced-motion: no-preference)").matches;
      const before = animate && boxes().map(e => e.getBoundingClientRect());
      packed = !packed;
      draw();
      if (before) boxes().forEach((tile, i) => {
        const from = before[i], to = tile.getBoundingClientRect();
        const x = from.x - to.x + (from.width - to.width) / 2;
        const y = from.y - to.y + (from.height - to.height) / 2;
        tile.animate?.([{ transform: `translate(${x}px,${y}px) scale(${from.width / to.width},${from.height / to.height})` },
          { transform: "none" }], { duration: 320, easing: "ease-out" });
      });
    });
    draw();
    root.hidden = false;
  }
  function sparseBatches(root, cases) {
    const { choose, plot } = panel(root, draw);
    const batch = choose("Rows per batch", cases.map(c => [c.batch, number(c.batch)]));
    batch.value = "8192";
    const measures = {
      peak: ["Peak RAM", "MiB", "Whole process, including model, CSV reader, inputs, predictions, embeddings and checks."],
      max_input_bytes: ["Input storage", "bytes", "Largest encoded batch only. Sparse rows use the same space at either thread count."],
      transform_ms: ["Encode", "ms", "Apply the training scales and look up five category IDs. Encoding uses one thread in all three modes."],
      predict_ms: ["Predict", "ms", "Run the network and decode all 17 probabilities per visitor."],
      embed_ms: ["Embed", "ms", "Run the network through its last hidden layer and return 32 dense values per visitor."],
      wall_ms: ["Wall time", "ms", "From worker launch to exit, including CSV reads, both network calls and checks."],
      unchecked_wall_ms: ["Wall minus checks", "ms", "An estimate: subtract the timed scans, output checks and hashes inside each run before taking the median."],
    };
    const metric = choose("Compare", Object.entries(measures).map(([k, [name]]) => [k, name]));
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), scope = element("span");
    const info = element("p", "", "tr-meaning");
    head.append(title, scope);
    plot.append(head, info);
    const update = [bar(plot, "dense", "Dense · 1 thread"), bar(plot, "serial", "CSR · 1 thread"), bar(plot, "sparse", "CSR · 4 threads")];
    function draw() {
      const c = cases[batch.selectedIndex];
      const [name, unit, meaning] = measures[metric.value];
      const values = c[metric.value];
      title.textContent = `${name} (${unit}) ↓`;
      const n = Math.ceil(37053 / c.batch);
      scope.textContent = `${n} ${n === 1 ? "batch" : "batches"} · 37,053 visitors`;
      info.textContent = meaning;
      update.forEach((drawBar, i) => drawBar(values[i] / Math.max(...values), number(values[i], unit === "bytes" ? 0 : 2)));
    }
    draw();
    root.hidden = false;
  }
  function learnedVector(root, { names, readers }) {
    const { choose, plot } = panel(root, draw);
    const visitor = choose("Validation visitor", readers.map(r => [r.visitor, `Visitor ${r.visitor}`]));
    const form = choose("Send to the output layer", [["raw", "Original vector"], ["unit", "Unit-length copy"]]);
    visitor.value = "8";
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), length = element("span");
    head.append(title, length);
    const chart = element("div", undefined, "tr-vector");
    chart.setAttribute("aria-hidden", "true");
    const columns = Array.from({ length: 32 }, () => {
      const column = element("span");
      chart.append(column);
      return column;
    });
    const ruler = element("label", "Inspect a coordinate", "tr-coordinate");
    const slider = element("input"), value = element("output");
    Object.assign(slider, { type: "range", min: "0", max: "31", step: "1", value: "0" });
    ruler.append(slider, value);
    const neighbor = element("p", "", "tr-meaning");
    const label = element("strong", "", "tr-size");
    plot.append(head, chart, ruler, neighbor, label);
    const probability = bar(plot, "network", "Probability");
    const winner = element("p");
    plot.append(winner);
    let vector;
    function inspect() {
      const j = slider.valueAsNumber;
      columns.forEach((c, i) => c.classList.toggle("tr-selected", i === j));
      value.value = `#${j} · ${number(vector[j], 4)}`;
      slider.setAttribute("aria-valuetext", `Coordinate ${j}: ${number(vector[j], 4)}`);
    }
    slider.addEventListener("input", inspect);
    function draw() {
      const row = readers[visitor.selectedIndex], unit = form.value === "unit";
      const norm = Math.sqrt(row.vector.reduce((s, x) => s + x * x, 0));
      vector = unit ? row.vector.map(x => Math.fround(x / norm)) : row.vector;
      // Hold the scale fixed across both views of a visitor. Zero is the center line.
      const limit = Math.max(...row.vector.map(Math.abs)) / Math.min(1, norm);
      columns.forEach((c, i) => {
        c.style.setProperty("--amount", Math.abs(vector[i]) / limit);
        c.classList.toggle("tr-negative", vector[i] < 0);
        c.title = `#${i}: ${number(vector[i], 4)}`;
      });
      title.textContent = "32 learned features";
      length.textContent = `Vector length ${number(unit ? 1 : norm, 3)}`;
      inspect();
      const cosine = unit ? row.unit_cosine : row.cosine;
      neighbor.textContent = `Cosine with visitor ${row.neighbor}: ${number(cosine, 5)}. This is the closest other visitor to the original vector among the first ten.`;
      label.textContent = `Chance of ${names[row.favorite]} · original first choice`;
      const p = unit ? row.unit_probability : row.probability;
      probability(p, `${number(100 * p, 2)}%`);
      const best = unit ? row.unit_favorite : row.favorite;
      winner.textContent = best === row.favorite ? `${names[best]} ranks first.` :
        `The first choice changed to ${names[best]} (${number(100 * row.unit_best_probability, 2)}%).`;
    }
    draw();
    root.hidden = false;
  }
  function embeddingTimes(root, cases) {
    const { choose, plot } = panel(root, draw);
    const input = choose("Input and CPU threads", [["dense", "Dense · 1 thread"], ["csr", "CSR · 1 thread"], ["parallel", "CSR · 4 threads"]]);
    input.value = "csr";
    const round = choose("Measurement", [[0, "All six · medians"],
      ...cases[0].by_round_ms.map((_, i) => [i + 1, `Round ${i + 1}`])]);
    const head = element("div", undefined, "tr-plot-heading");
    const scope = element("span");
    head.append(element("strong", "Embed + predict (ms) ↓"), scope);
    plot.append(head);
    const update = [bar(plot, "dense", "Separate"), bar(plot, "network", "Reuse")];
    const note = element("p");
    plot.append(note);
    function draw() {
      const c = cases.find(c => c.mode === input.value);
      const i = round.selectedIndex;
      const pair = i ? c.by_round_ms[i - 1] : c.combined_ms;
      const max = Math.max(...c.by_round_ms.flat());
      update.forEach((updateBar, j) => updateBar(pair[j] / max, number(pair[j], 2)));
      scope.textContent = `Reuse faster in ${c.faster} of 6 rounds`;
      note.textContent = i ?
        `Round ${i}: reuse saved ${number(pair[0] - pair[1], 2)} ms. ${i % 2 ? "Separate" : "Reuse"} ran first.` :
        `Median saving across the six pairs: ${number(-c.paired_ms, 2)} ms. The bars show medians for each method.`;
    }
    draw();
    root.hidden = false;
  }
  function typeTray(root, rows) {
    const { choose, plot } = panel(root, draw);
    const letter = id => String.fromCharCode(65 + id);
    const row = choose("Validation letter", rows.map(r => [r.row, `Row ${r.row} · ${letter(r.actual)}`]));
    const rank = choose("Inspect the same rank", rows[0].inputs.map((_, i) => [i + 1, `Rank ${i + 1}`]));
    row.value = "9";
    // Only announce the inspected pair. Each block has its own accessible name.
    plot.removeAttribute("aria-live");
    const head = element("div", undefined, "tr-plot-heading");
    const actual = element("strong"), prediction = element("span");
    head.append(actual, prediction);
    plot.append(head);
    const trays = [["inputs", "Standardized inputs"], ["embeddings", "Learned vectors"]].map(([key, title]) => {
      const heading = element("div", undefined, "tr-plot-heading tr-tray-title");
      const total = element("span");
      heading.append(element("b", title), total);
      const tray = element("div", undefined, "tr-type-tray");
      tray.setAttribute("role", "group");
      tray.setAttribute("aria-label", title);
      const cells = Array.from({ length: 10 }, (_, i) => {
        const cell = element("button");
        cell.type = "button";
        const face = element("b"), mark = element("small");
        cell.append(face, mark);
        function inspect(j) {
          rank.selectedIndex = j;
          draw();
          tray.children[j].focus();
        }
        cell.addEventListener("click", () => inspect(i));
        cell.addEventListener("keydown", event => {
          if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
          const j = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: 9 }[event.key];
          if (j === undefined) return;
          event.preventDefault();
          event.stopPropagation(); // mdBook also uses the arrow keys to change chapters.
          inspect(Math.max(0, Math.min(9, j)));
        });
        tray.append(cell);
        return { cell, face, mark };
      });
      const note = element("p");
      plot.append(heading, tray, note);
      return { key, cells, total, note };
    });
    const status = element("strong", "", "tr-size");
    status.setAttribute("aria-live", "polite");
    plot.append(status);
    function draw() {
      const r = rows[row.selectedIndex], j = rank.selectedIndex;
      const truth = letter(r.actual);
      actual.textContent = `Row ${r.row} · true letter ${truth}`;
      prediction.textContent = `Network predicts ${letter(r.network)}`;
      for (const { key, cells, total, note } of trays) {
        let count = 0;
        r[key].forEach(([id, label, score], i) => {
          const { cell, face, mark } = cells[i], same = label === r.actual;
          count += Number(same);
          face.textContent = letter(label);
          mark.textContent = same ? "✓" : "×";
          cell.classList.toggle("tr-same", same);
          cell.setAttribute("aria-pressed", i === j);
          cell.tabIndex = i === j ? 0 : -1;
          const detail = `Rank ${i + 1} · ${letter(label)} · training row ${number(id)} · cosine ${number(score, 6)}`;
          cell.setAttribute("aria-label", `${detail} · ${same ? "match" : "miss"}`);
          if (i === j) note.textContent = detail;
        });
        total.textContent = `${count} of 10 match`;
      }
      status.textContent = `Rank ${j + 1} for ${truth}: inputs find ${letter(r.inputs[j][1])}, learned vectors find ${letter(r.embeddings[j][1])}.`;
    }
    draw();
    root.hidden = false;
  }
  function digitVotes(root, rows) {
    const { choose, plot } = panel(root, draw);
    const row = choose("Validation row", rows.map(r => [r.row, `Row ${r.row} · digit ${r.truth}`]));
    const weight = element("label", "Vote weight");
    const value = element("strong");
    value.setAttribute("aria-hidden", "true");
    const slider = element("input");
    Object.assign(slider, { type: "range", min: "0", max: "100", step: "5", value: "50" });
    weight.append(value, slider);
    const controls = root.querySelector(".tr-controls");
    controls.append(weight);
    // Keep native select and range navigation, without changing mdBook chapters.
    controls.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    plot.removeAttribute("aria-live");
    const preview = element("div", undefined, "tr-digits");
    const cards = Array.from({ length: 4 }, (_, i) => {
      const card = element("div");
      card.append(element("strong", i ? `Neighbor ${i}` : "Query"));
      const showDigit = digitGrid(card);
      const digit = element("b"), source = element("small");
      card.append(digit, source);
      preview.append(card);
      return sample => {
        showDigit(sample.pixels);
        digit.textContent = i ? `Digit ${sample.label}` : `True digit ${sample.truth}`;
        source.textContent = `${i ? "Training" : "Validation"} row ${sample.row}`;
      };
    });
    const status = element("div");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    const head = element("div", undefined, "tr-plot-heading");
    const outcome = element("strong"), mix = element("span"), predictions = element("p", "", "tr-meaning");
    head.append(outcome, mix);
    status.append(head, predictions);
    const comparison = element("div", undefined, "tr-digit-bars");
    plot.append(preview, status, comparison);
    const percent = p => `${number(100 * p, 2)}%`;
    const winner = p => p.indexOf(Math.max(...p)); // First maximum favors the lower digit.
    function draw() {
      const r = rows[row.selectedIndex];
      const { probabilities, truth, neighbors } = r;
      [r, ...neighbors].forEach((sample, i) => cards[i](sample));
      const counts = probabilities.map(() => 0);
      for (const { label } of neighbors) counts[label]++;
      const network = winner(probabilities);
      // Only voted digits can overtake the network winner. Keep their positions fixed.
      const digits = new Set([network, ...neighbors.map(n => n.label), truth]);
      comparison.replaceChildren();
      const bars = Array.from(digits, d => {
        const pair = element("div");
        pair.append(element("b", `Digit ${d} · ${counts[d]}/3 votes`));
        bar(pair, "network", "Network")(probabilities[d], percent(probabilities[d]));
        comparison.append(pair);
        return [d, bar(pair, "blend", "Blend")];
      });
      function adjust() {
        const w = slider.valueAsNumber / 100;
        value.textContent = `${slider.value}%`;
        slider.setAttribute("aria-valuetext", `${slider.value}% neighbor vote`);
        const blend = probabilities.map((p, d) => (1 - w) * p + w * (counts[d] / neighbors.length));
        const best = winner(blend);
        outcome.textContent = best === network ? "Kept the network’s answer" : best === truth ? "The vote fixed a mistake" :
          network === truth ? "The vote changed a correct answer to a wrong one" : "Both wrong";
        mix.textContent = `${100 - slider.valueAsNumber}% network · ${slider.value}% vote`;
        predictions.textContent = `True digit ${truth}. Network: ${network} (${percent(probabilities[network])}). ` +
          `Blend: ${best} (${percent(blend[best])}).` +
          (blend.lastIndexOf(blend[best]) !== best ? " Tie: the lower digit wins." : "");
        for (const [d, update] of bars) update(blend[d], percent(blend[d]));
      }
      slider.oninput = adjust;
      adjust();
    }
    draw();
    root.hidden = false;
  }
  function compactIndex(root, { row, truth, network, modes }) {
    const k = 3, alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const percent = p => `${number(100 * p, 2)}%`;
    const letters = new Set([truth, ...modes.flatMap(m => m.hits.map(h => h.label))]);
    const controls = element("fieldset");
    const choices = element("div", undefined, "tr-controls");
    controls.append(element("legend", "Index format"), choices);
    controls.addEventListener("keydown", event => {
      if (/^Arrow/.test(event.key)) event.stopPropagation();
    });
    const plot = element("div", undefined, "tr-plot");
    const head = element("div", undefined, "tr-plot-heading");
    head.append(element("strong", `Row ${row} · true letter ${truth}`), element("span", `Top ${k} vote`));
    const list = element("ol", undefined, "tr-index-ranks");
    list.setAttribute("aria-label", "Training rows by cosine similarity");
    const slots = modes[0].hits.map((_, i) => {
      const slot = element("li");
      slot.dataset.rank = i + 1;
      slot.dataset.vote = i < k;
      slot.append(element("span", `#${i + 1}`), element("strong", i < k ? "Votes" : "No vote"));
      list.append(slot);
      return slot;
    });
    const status = element("div");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    const outcome = element("strong"), detail = element("p", "", "tr-meaning");
    status.append(outcome, detail);
    const comparison = element("div", undefined, "tr-index-scores");
    plot.append(head, list, status, element("b", "Blend · 50% network + 50% neighbor vote"), comparison);
    root.append(controls, plot);

    const group = `tr-index-${document.querySelectorAll("[data-compact-index] fieldset").length}`;
    const tiles = new Map();
    const results = modes.map(({ name, bytes, hits }, i) => {
      const input = element("input"), label = element("label");
      Object.assign(input, { type: "radio", name: group, value: name, checked: i === 0 });
      input.addEventListener("change", () => draw(i));
      label.append(input, element("b", name), element("span", `${number(bytes / 1024 ** 2, 2)} MiB`));
      choices.append(label);

      const votes = hits.slice(0, k).map(h => h.label);
      const blend = network.map((p, id) => {
        const count = votes.filter(v => v === alphabet[id]).length;
        return (p + count / k) / 2;
      });
      const best = Math.max(...blend);
      const winner = alphabet[blend.indexOf(best)]; // First maximum wins in A–Z order.
      const card = element("div");
      card.dataset.mode = name;
      card.append(element("b", `${name} · ${winner} wins (${percent(best)})`));
      for (const letter of letters) {
        const p = blend[alphabet.indexOf(letter)];
        bar(card, letter === truth ? "match" : "dense", letter)(p, percent(p));
      }
      comparison.append(card);
      return { card, votes, winner, best };
    });

    function draw(index) {
      const { name, hits } = modes[index];
      const { votes, winner, best } = results[index];
      root.dataset.mode = name;
      results.forEach(({ card }, i) => card.setAttribute("aria-current", i === index));
      // Track identity by training row, leaving rank and voting eligibility in place.
      const before = new Map();
      if (window.matchMedia("(prefers-reduced-motion: no-preference)").matches) {
        for (const tile of tiles.values()) before.set(tile, tile.getBoundingClientRect().top);
      }
      hits.forEach(({ row, label, cosine }, i) => {
        let tile = tiles.get(row);
        if (!tile) {
          tile = element("div", undefined, "tr-index-hit");
          tile.dataset.row = row;
          tile.classList.toggle("tr-same", label === truth);
          tile.append(element("b", label), element("span", `Row ${row}`), element("span"));
          tiles.set(row, tile);
        }
        tile.lastChild.textContent = `Cosine ${number(cosine, 6)}`;
        if (tile.parentNode !== slots[i]) slots[i].insertBefore(tile, slots[i].lastChild);
      });
      for (const [tile, top] of before) {
        tile.getAnimations().forEach(animation => animation.cancel());
        const delta = top - tile.getBoundingClientRect().top;
        if (delta) tile.animate([
          { transform: `translateY(${delta}px)` }, { transform: "translateY(0)" },
        ], { duration: 320, easing: "ease-in-out" });
      }
      outcome.textContent = `${name} predicts ${winner} (${percent(best)}) · ${winner === truth ? "Correct" : "Incorrect"}`;
      detail.textContent = `Votes: ${votes.join(", ")}. Rank ${k} adds a vote for ${votes[k - 1]}; ` +
        `${hits[k].label} at rank ${k + 1} does not vote.`;
    }
    draw(0);
    root.hidden = false;
  }
  function suffix(root, { names, examples }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    // Announce the decision once, without rereading every click and bar.
    plot.removeAttribute("aria-live");
    plot.removeAttribute("aria-atomic");
    const visitor = choose("Validation visitor", examples.map(({ row }) => [row, String(row)]));
    const depth = choose("History depth", [5, 4, 3, 2, 1, 0].map(d => [d,
      d === 0 ? "0 · popularity" : d === 1 ? "1 · last click" : `${d} · last ${d} clicks`]));
    const strength = choose("Smoothing strength", [1, 17, 50, 100, 200, 500].map(s => [s, s]));
    const path = element("ol", undefined, "tr-suffix-path");
    path.setAttribute("aria-label", "Five clicks, oldest to newest");
    const cards = Array.from({length: 5}, () => {
      const li = element("li"), step = element("span"), name = element("b");
      li.append(step, name);
      path.append(li);
      return { li, step, name };
    });
    const evidence = element("strong");
    const mix = element("div", undefined, "tr-suffix-mix");
    const prior = element("span");
    mix.setAttribute("aria-hidden", "true");
    mix.append(prior);
    const weights = element("p");
    const heading = element("div", undefined, "tr-plot-heading");
    heading.append(element("strong", "Next section"), element("span", "Top 3 · full scale 0–100%"));
    plot.append(path, evidence, mix, weights, heading);
    const slots = [1, 2, 3].map(rank => {
      const update = bar(plot, "history", "");
      const row = plot.lastChild;
      return (name, p, hit) => {
        row.firstChild.textContent = `${rank} · ${name}${hit ? " · hit" : ""}`;
        row.classList.toggle("tr-found", hit);
        update(p, percent(p));
      };
    });
    const outcome = element("p");
    outcome.setAttribute("role", "status");
    outcome.setAttribute("aria-atomic", "true");
    plot.append(outcome);
    const percent = p => p > 0 && p < 0.0001 ? "<0.01%" : `${number(100 * p, 2)}%`;
    function draw() {
      const { history, truth, levels } = examples[visitor.selectedIndex];
      const d = Number(depth.value), s = Number(strength.value);
      cards.forEach(({li, step, name}, i) => {
        const used = i >= history.length - d;
        li.classList.toggle("tr-selected", used);
        step.textContent = `Click ${i + 1}${used ? " · in path" : ""}`;
        name.textContent = names[history[i]];
      });
      const base = levels[0];
      let p = base.counts.map(n => (n + 1) / (base.support + names.length));
      let matched = 0;
      for (let i = 1; i <= d && levels[i].support; i++) {
        const { counts, support } = levels[i];
        p = counts.map((n, j) => (n + s * p[j]) / (support + s));
        matched = i;
      }
      const n = levels[d].support;
      const share = s / (n + s);
      mix.hidden = d === 0;
      prior.style.width = `${100 * share}%`;
      if (!d) {
        evidence.textContent = `${number(n)} training visitors · no clicks used`;
        weights.textContent = "Start with one extra count for every section. Strength applies only when we add clicks.";
      } else if (!n) {
        evidence.textContent = `No training match at depth ${d}. Use depth ${matched}.`;
        weights.textContent = `100% from the shorter path · ${number(levels[matched].support)} training matches.`;
      } else {
        evidence.textContent = `${number(n)} training ${n === 1 ? "match" : "matches"} at depth ${d}`;
        weights.textContent = `${percent(share)} from ${d === 1 ? "popularity" : "the shorter path"} · ${percent(1 - share)} from these counts.`;
      }
      const ids = p.map((_, id) => id).sort((a, b) => p[b] - p[a] || a - b);
      slots.forEach((show, i) => show(names[ids[i]], p[ids[i]], ids[i] === truth));
      const rank = ids.indexOf(truth) + 1;
      outcome.textContent = `First choice: ${names[ids[0]]} (${percent(p[ids[0]])}). ` +
        `Actual: ${names[truth]} · rank ${rank} of ${names.length}. ${rank <= 3 ? "Top 3 hit." : "Outside the top 3."}`;
    }
    draw();
    root.hidden = false;
  }
  function letterPrecision(root, { seeds, queries, inputs }) {
    const { choose, plot } = panel(root, draw);
    const seed = choose("Training seed", seeds.map(s => [s.seed, `Seed ${s.seed}`]));
    const depth = choose("Neighbors per query", inputs.map((_, i) => [i + 1, `k = ${i + 1}`]));
    depth.value = "5";
    const head = element("div", undefined, "tr-plot-heading");
    const title = element("strong"), slots = element("span");
    head.append(title, slots);
    plot.append(head);
    const update = [bar(plot, "dense", "Inputs"), bar(plot, "network", "Learned vectors")];
    const counts = element("p"), joint = element("p", "", "tr-size");
    plot.append(counts, joint);
    function draw() {
      const s = seeds[seed.selectedIndex], k = Number(depth.value);
      const total = k * queries;
      const a = inputs[k - 1], b = s.hits[k - 1];
      title.textContent = `Precision@${k} ↑`;
      slots.textContent = `${number(queries)} queries · ${number(total)} slots`;
      [a, b].forEach((n, i) => update[i](n / total, `${number(100 * n / total, 2)}%`));
      counts.textContent = `Same-letter matches: ${number(a)} vs ${number(b)}. Difference: ${number(100 * (b - a) / total, 2)} percentage points.`;
      joint.textContent = `At rank 1, the nearest learned vector got ${number(s.hits[0] - s.both)} letters right that the network missed. The network got ${number(s.network - s.both)} right that the neighbor missed.`;
    }
    draw();
    root.hidden = false;
  }
  function packing(root, { rows, examples }) {
    if (location.pathname.endsWith("/print.html")) return;
    const { choose, plot } = panel(root, draw);
    const blocks = choose("Batches to mix", examples.map(e => [e.blocks,
      e.blocks === 337 ? "337 · all rows" : `${e.blocks} · ${number(e.blocks * 512)} rows`]));
    const seed = choose("Seed", examples[0].seeds.map(s => [s.seed, s.seed]));
    const batch = choose("Update in epoch 1", [[1, "1 · first"], [169, "169 · middle"], [337, "337 · last"]]);
    const head = element("div", undefined, "tr-plot-heading");
    const size = element("strong"), pool = element("span");
    head.append(size, pool);
    const field = element("div", undefined, "tr-packing-field");
    field.setAttribute("aria-hidden", "true");
    const block = element("span");
    field.append(block);
    const dots = Array.from({length: 512}, (_, i) => {
      const dot = element("i");
      dot.style.top = `${100 * ((i % 16) + 0.5) / 16}%`;
      field.append(dot);
      return dot;
    });
    const axis = element("div", undefined, "tr-packing-axis");
    axis.append(element("span", "Row ID 0"), element("span", number(rows - 1)));
    const ids = element("p");
    plot.append(head, field, axis, ids);
    const dense = bar(plot, "dense", "Dense block");
    const packed = bar(plot, "network", "Packed block");
    const budget = element("p"), score = element("p", undefined, "tr-size");
    plot.append(budget, score);
    function draw() {
      const example = examples[blocks.selectedIndex], fit = example.seeds[seed.selectedIndex];
      const { block_start: start, block_rows: length, row_ids: selected } = fit.batches[batch.selectedIndex];
      size.textContent = `${selected.length} visitors in update ${batch.value}`;
      pool.textContent = `Drawn from IDs ${number(start)}–${number(start + length - 1)}`;
      block.style.left = `${100 * start / rows}%`;
      block.style.width = `${100 * length / rows}%`;
      dots.forEach((dot, i) => {
        dot.hidden = i >= selected.length;
        if (!dot.hidden) dot.style.left = `${100 * (selected[i] + .5) / rows}%`;
      });
      ids.textContent = `First four IDs in order: ${selected.slice(0, 4).join(", ")}. This block holds ${number(length)} visitors.`;
      const old = example.blocks * 512 * 424;
      const scale = 337 * 512 * 424;
      const mib = bytes => `${number(bytes / 1048576, 2)} MiB`;
      dense(old / scale, mib(old));
      packed(example.bytes / scale, mib(example.bytes));
      budget.textContent = `Configured capacity · ${old > 64 * 1048576 ?
        "Only the packed block fits the 64 MiB limit." : "Both blocks fit the 64 MiB limit."} The expanded batch has its own 208 KiB budget.`;
      score.textContent = `Seed ${fit.seed} · best epoch ${fit.epoch} · validation log loss ↓ ${number(fit.loss, 6)} over 37,053 visitors.`;
    }
    draw();
    root.hidden = false;
  }
  // Keep the rank scale fixed when changing seed or purchase. A marker
  // sits in the middle of its slot, with the boundary after slot ten.
  function shoppers(root, { walkthroughs, names }) {
    const { choose, plot } = panel(root, draw);
    const seed = choose("Model seed", [42, 7, 123].map(s => [s, s]));
    const cases = element("div", undefined, "tr-shop-cases");
    cases.setAttribute("role", "group");
    cases.setAttribute("aria-label", "Validation example");
    seed.parentElement.before(cases);
    let selected = "gain";
    const buttons = ["gain", "loss"].map(key => {
      const button = action(key === "gain" ? "Gain" : "Loss", () => {
        selected = key;
        draw();
      });
      cases.append(button);
      return () => button.setAttribute("aria-pressed", String(selected === key));
    });
    seed.addEventListener("keydown", event => {
      if (/^(Arrow.*|Home|End|PageUp|PageDown)$/.test(event.key)) event.stopPropagation();
    });
    const bought = example => example.items.find(row => row.bought);
    const product = ({ item }) => `${names[item][0]}${names[item].slice(1).toLowerCase()} (ID ${item})`;
    const vote = row => `${number(100 * row.vote200, 2)}%`;
    const cutoff = 10;
    const last = Math.max(...Object.values(walkthroughs).flatMap(w => bought(w).ranks.flat()));
    const chart = element("div", undefined, "tr-shop-chart");
    chart.setAttribute("aria-hidden", "true");
    chart.style.setProperty("--cut", `${100 * cutoff / last}%`);
    chart.style.setProperty("--slot", `${100 / last}%`);
    const axis = element("div", undefined, "tr-shop-axis");
    axis.append(element("span", "1"), element("b", "Top ten"), element("span", last));
    chart.append(axis);
    const markers = ["Base", "Vote 200"].map(label => {
      const lane = element("div", undefined, "tr-shop-lane"), dot = element("span");
      lane.append(dot);
      chart.append(element("b", label), lane);
      return rank => { dot.style.left = `${100 * (rank - .5) / last}%`; };
    });

    // Announce just the purchase and its result on each change.
    plot.removeAttribute("aria-live");
    plot.removeAttribute("aria-atomic");
    const status = element("div"), heading = element("div", undefined, "tr-plot-heading");
    status.setAttribute("role", "status");
    status.setAttribute("aria-atomic", "true");
    const title = element("strong"), context = element("span"), outcome = element("div");
    heading.append(title, context);
    status.append(heading, outcome);
    const history = element("p"), weights = element("div", undefined, "tr-shop-vote");
    const comparison = element("div", undefined, "tr-shop-crossings"), list = element("ul");
    const contrast = element("b");
    comparison.append(contrast, list);
    plot.append(status, chart, history, weights, comparison);

    function draw() {
      buttons.forEach(update => update());
      const w = walkthroughs[selected], row = bought(w), i = seed.selectedIndex;
      const ranks = row.ranks[i], entered = ranks[1] <= cutoff;
      title.textContent = `Only catalog purchase: ${product(row)}`;
      context.textContent = `Validation · Shopper ${w.shopper} · Seed ${seed.value}`;
      const rank = n => `rank ${n} (${n <= cutoff ? "in" : "outside"} the top ten)`;
      outcome.textContent = `Base: ${rank(ranks[0])}. Vote 200: ${rank(ranks[1])}.`;
      markers.forEach((move, j) => move(ranks[j]));
      history.textContent = `Earlier history: ${w.history} distinct catalog products. ` +
        (row.days ? "This was a repeat purchase." : "This product wasn’t in that history.");
      weights.replaceChildren(
        element("b", `${row.peer_buyers} of ${w.retained} nearest neighbors bought it earlier.`),
        element("span", "Sum of cosine weights: buyers / all retained neighbors"),
        element("strong", `${number(row.buyer_mass, 5)} / ${number(w.total_mass, 5)} ≈ ${vote(row)} vote`));
      contrast.textContent = entered
        ? "It passed these unbought products, which left the top ten:"
        : "These unbought products passed it and entered the top ten:";
      const others = w.items.filter(other => {
        const [base, vote200] = other.ranks[i];
        return !other.bought && (base <= cutoff) === entered && (vote200 <= cutoff) !== entered;
      });
      const inside = entered ? 0 : 1;
      others.sort((a, b) => a.ranks[i][inside] - b.ranks[i][inside]);
      list.replaceChildren(...others.map(other => {
        const [base, vote200] = other.ranks[i], item = element("li");
        item.append(element("span", product(other)),
          element("b", `Rank ${base} → ${vote200} · ${vote(other)} vote`));
        return item;
      }));
    }
    draw();
    root.hidden = false;
  }
  function mount(root) {
    if (root.hasAttribute("data-bells")) return bells(root);
    if (root.hasAttribute("data-votes")) return votes(root);
    if (root.hasAttribute("data-slopes")) return slopes(root);
    // Keep embedded measurements out of the book's full-text search.
    const source = root.querySelector("template")?.content.firstChild?.data;
    if (!source) return;
    if (root.hasAttribute("data-stops")) return stops(root, source);
    if (root.hasAttribute("data-stopping")) return stopping(root, JSON.parse(source));
    if (root.hasAttribute("data-member-grid")) return memberGrid(root, JSON.parse(source));
    if (root.hasAttribute("data-search-budget")) return searchBudget(root, JSON.parse(source));
    if (root.matches("[data-search-recovery], [data-search-extension]")) return searchCosts(root, JSON.parse(source));
    if (root.hasAttribute("data-cv")) return crossValidation(root, JSON.parse(source));
    if (root.hasAttribute("data-listeners")) return listeners(root, source);
    if (root.hasAttribute("data-weighted-evaluation")) return weightedEvaluation(root, JSON.parse(source));
    if (root.hasAttribute("data-atlas")) return atlas(root, JSON.parse(source));
    if (root.hasAttribute("data-bench-atlas")) return benchAtlas(root, JSON.parse(source));
    if (root.matches("[data-bench-ieee], [data-bench-olist], [data-bench-wait], [data-bench-cutoffs], [data-bench-ramps]")) return benchQueue(root, JSON.parse(source));
    if (root.hasAttribute("data-label-audit")) return labelAudit(root, JSON.parse(source));
    if (root.hasAttribute("data-bench-refit")) return benchRefit(root, JSON.parse(source));
    if (root.hasAttribute("data-bench-combined")) return benchCombined(root, JSON.parse(source));
    if (root.hasAttribute("data-headlines")) return headlines(root, JSON.parse(source));
    if (root.hasAttribute("data-reviews")) return reviews(root, JSON.parse(source));
    if (root.hasAttribute("data-sentiment")) return sentiment(root, JSON.parse(source));
    if (root.hasAttribute("data-bundles")) return bundles(root, JSON.parse(source));
    if (root.hasAttribute("data-folds")) return folds(root, JSON.parse(source));
    if (root.hasAttribute("data-sections")) return sections(root, JSON.parse(source));
    if (root.hasAttribute("data-collision")) return collision(root, JSON.parse(source));
    if (root.hasAttribute("data-ensemble")) return ensemble(root, JSON.parse(source));
    if (root.hasAttribute("data-digit-shortlist")) return digitShortlist(root, JSON.parse(source));
    if (root.hasAttribute("data-ensemble-cost")) return ensembleCost(root, JSON.parse(source));
    if (root.hasAttribute("data-shared-choices")) return sharedChoices(root, JSON.parse(source));
    if (root.hasAttribute("data-ramps")) return ramps(root, JSON.parse(source));
    if (root.matches("[data-buckets],[data-rank-weighting],[data-piecewise]")) return pairedFits(root, JSON.parse(source));
    if (root.hasAttribute("data-ranked-lists")) return rankedLists(root, JSON.parse(source));
    if (root.hasAttribute("data-bookmarks")) return bookmarks(root, source);
    if (root.hasAttribute("data-rank-map")) return rankMap(root, JSON.parse(source));
    if (root.hasAttribute("data-rank-ensemble")) return rankEnsemble(root, JSON.parse(source));
    if (root.hasAttribute("data-news")) return news(root, JSON.parse(source));
    if (root.hasAttribute("data-airfoil")) return airfoil(root, JSON.parse(source));
    if (root.hasAttribute("data-energy-view")) return energyView(root, JSON.parse(source));
    if (root.hasAttribute("data-time-folds")) return timeFolds(root, JSON.parse(source));
    if (root.hasAttribute("data-backtest")) return backtest(root, JSON.parse(source));
    if (root.hasAttribute("data-score-folds")) return scoreFolds(root, JSON.parse(source));
    if (root.hasAttribute("data-motion-view")) return motionView(root, JSON.parse(source));
    if (root.hasAttribute("data-weekday-queues")) return weekdayQueues(root, JSON.parse(source));
    if (root.hasAttribute("data-message-deadlines")) return messageDeadlines(root, JSON.parse(source));
    if (root.hasAttribute("data-purchase-tickets")) return purchaseTickets(root, source);
    if (root.hasAttribute("data-history-rows")) return historyRows(root, JSON.parse(source));
    if (root.hasAttribute("data-live-list")) return liveList(root, JSON.parse(source));
    if (root.hasAttribute("data-posting-lists")) return postingLists(root, JSON.parse(source));
    if (root.hasAttribute("data-posting-tiles")) return postingTiles(root, JSON.parse(source));
    if (root.hasAttribute("data-dense-ranks")) return denseRanks(root, JSON.parse(source));
    if (root.hasAttribute("data-mail-queues")) return mailQueues(root, JSON.parse(source));
    if (root.hasAttribute("data-review-view")) return reviewView(root, JSON.parse(source));
    if (root.hasAttribute("data-calls-view")) return callsView(root, JSON.parse(source));
    if (root.hasAttribute("data-sparse-row")) return sparseRow(root, JSON.parse(source));
    if (root.hasAttribute("data-sparse-batches")) return sparseBatches(root, JSON.parse(source));
    if (root.hasAttribute("data-learned-vector")) return learnedVector(root, JSON.parse(source));
    if (root.hasAttribute("data-embedding-times")) return embeddingTimes(root, JSON.parse(source));
    if (root.hasAttribute("data-type-tray")) return typeTray(root, JSON.parse(source));
    if (root.hasAttribute("data-digit-votes")) return digitVotes(root, JSON.parse(source));
    if (root.hasAttribute("data-compact-index")) return compactIndex(root, JSON.parse(source));
    if (root.hasAttribute("data-suffix")) return suffix(root, JSON.parse(source));
    if (root.hasAttribute("data-section-lists")) return sectionLists(root, JSON.parse(source));
    if (root.hasAttribute("data-class-allocations")) return classAllocations(root, JSON.parse(source));
    if (root.hasAttribute("data-row-groups")) return rowGroups(root, JSON.parse(source));
    if (root.hasAttribute("data-packing")) return packing(root, JSON.parse(source));
    if (root.hasAttribute("data-letter-precision")) return letterPrecision(root, JSON.parse(source));
    if (root.hasAttribute("data-robust")) return robust(root, JSON.parse(source));
    if (root.hasAttribute("data-scaling")) return scaling(root, JSON.parse(source));
    if (root.hasAttribute("data-thermostat")) return thermostat(root, JSON.parse(source));
    if (root.hasAttribute("data-digit-temperature")) return digitTemperature(root, JSON.parse(source));
    if (root.hasAttribute("data-temperature-quality")) return temperatureQuality(root, JSON.parse(source));
    if (root.hasAttribute("data-shared-scratch")) return sharedScratch(root, JSON.parse(source));
    if (root.matches("[data-shared-speed],[data-class-speed]")) return batchSpeed(root, JSON.parse(source));
    if (root.hasAttribute("data-temperature-serving")) return pairedProcesses(root, JSON.parse(source), {
      task: "Dataset and batch", control: "Raw", after: "Scaled",
      name: s => `${s.dataset === "digits" ? "Digits" : "Spambase"} · batch ${s.batch_size}`,
      size: s => `${s.rows_per_pass} selection rows × 32 passes`,
      measures: {
        p99_us: ["Batch p99", "µs", 3], p95_us: ["Batch p95", "µs", 3], p50_us: ["Batch p50", "µs", 3],
        rows_per_second: ["Throughput", "rows/s", 1, true], load_us: ["Load", "µs", 3],
        wall_ms: ["Process wall", "ms", 3], peak_mib: ["Peak RAM", "MiB", 3],
      },
    });
    if (root.hasAttribute("data-shuffles")) return shuffles(root, JSON.parse(source));
    if (root.hasAttribute("data-query-reuse")) return queryReuse(root, JSON.parse(source));
    if (root.hasAttribute("data-reliability")) return reliability(root, JSON.parse(source));
    if (root.hasAttribute("data-neighbors")) return neighbors(root, JSON.parse(source));
    if (root.hasAttribute("data-hybrid")) return hybrid(root, JSON.parse(source));
    if (root.hasAttribute("data-indexing")) return indexing(root, JSON.parse(source));
    if (root.hasAttribute("data-deadlines")) return deadlines(root, JSON.parse(source));
    if (root.hasAttribute("data-adaptive")) return adaptiveRequests(root, JSON.parse(source));
    if (root.hasAttribute("data-csv-costs")) return csvCosts(root, JSON.parse(source));
    if (root.hasAttribute("data-history-costs")) return historyCosts(root, JSON.parse(source));
    if (root.hasAttribute("data-text-pair")) return textPair(root, JSON.parse(source));
    if (root.matches("[data-story-search],[data-stock-examples]")) return rankExamples(root, JSON.parse(source));
    if (root.hasAttribute("data-engine-ranks")) return engineRanks(root, JSON.parse(source));
    if (root.matches("[data-engine-costs],[data-shared-costs]")) return tripleCosts(root, JSON.parse(source));
    if (root.hasAttribute("data-index-budget")) return indexBudget(root, JSON.parse(source));
    if (root.hasAttribute("data-csr-budget")) return cosineBudget(root, JSON.parse(source));
    if (root.hasAttribute("data-ensemble-csv")) return pairedProcesses(root, JSON.parse(source), {
      task: "CSV workload", after: "Reuse", name: s => s.name,
      size: s => `${s.models} · ${number(s.rows)} rows · heap requests: ${number(s.requests[0])} → ${number(s.requests[1])} · allocated bytes: ${number(s.bytes[0])} → ${number(s.bytes[1])}`,
      measures: { operation_ms: ["Operation", "ms", 3], wall_ms: ["Wall time", "ms", 3], peak_mib: ["Peak RAM", "MiB", 3] },
    });
    if (root.hasAttribute("data-build-costs")) return pairedProcesses(root, JSON.parse(source), {
      task: "Catalog and method", after: "Inline", name: s => s.name,
      size: s => `${number(s.titles)} titles · heap requests in separate probes: ${number(s.requests[0])} → ${number(s.requests[1])}`,
      measures: { operation_ms: ["Operation", "ms", 3], wall_ms: ["Wall time", "ms", 3], peak_mib: ["Peak RAM", "MiB", 3] },
    });
    if (root.hasAttribute("data-replacements")) return storyReplacements(root, JSON.parse(source));
    if (root.hasAttribute("data-saved-search")) return savedSearch(root, JSON.parse(source));
    if (root.hasAttribute("data-selected-history")) return pairedProcesses(root, JSON.parse(source), {
      task: "Products and request", control: "Snapshot", after: "Direct", name: s => s.name,
      size: s => `${number(s.rows)} ${s.rows === 1 ? "row" : "rows"} (${s.empty} empty) · ${number(s.bytes)} output bytes · allocated per request in separate probes: ${number(s.allocated[0])} → ${number(s.allocated[1])} bytes`,
      measures: {
        ...callMeasures("request", { requests_per_second: ["Throughput", "requests/s", 2, true] }),
        load_us: ["Load and build log", "µs", 1],
      },
    });
    if (root.matches("[data-dense-costs],[data-csr-costs],[data-live-costs],[data-inverted-costs]")) {
      const dense = root.hasAttribute("data-dense-costs"), live = root.hasAttribute("data-live-costs");
      const inverted = root.hasAttribute("data-inverted-costs");
      const bytes = ([a, b]) => `${number(a)} → ${number(b)} bytes`;
      const [control, after, setup] = dense ? ["After", "Within", "Index and ID setup"]
        : inverted ? ["Rows", "Postings", "Index and caller setup"]
        : live ? ["Owned", "Borrowed", "Caller setup"] : ["Dense", "CSR", "Index and caller setup"];
      return pairedProcesses(root, JSON.parse(source), {
        task: dense ? "Index" : "Products and index", name: s => s.name, control, after,
        size: s => {
          if (dense) return `${number(s.calls)} shoppers · ${number(s.index_bytes)} index bytes · ID buffers: ${bytes(s.id_buffer_bytes)}`;
          const memory = live ? `allocated in one separate pass: ${bytes(s.allocated_bytes)}`
            : inverted ? `product index: ${bytes(s.index_bytes)}`
            : `index and profiles: ${bytes(s.shared_bytes)}`;
          return `${number(s.calls / s.passes)} shoppers × ${s.passes} ${s.passes === 1 ? "pass" : "passes"} · ${memory} · caller: ${bytes(s.caller_bytes)}`;
        },
        measures: {
          ...callMeasures("shopper", { shoppers_per_second: ["Throughput", "shoppers/s", 2, true] }),
          load_us: ["Load and prepare", "µs", 1],
          setup_ns: [setup, "ns", live || inverted ? 1 : 0],
        },
      });
    }
    if (root.hasAttribute("data-stock-costs")) return pairedProcesses(root, JSON.parse(source), {
      task: "Catalog", control: "After", after: "Within", name: s => s.name,
      size: s => `${number(s.available)} products available · ${number(s.calls)} calls · caller bytes: ${number(s.buffers[0])} → ${number(s.buffers[1])}`,
      measures: {
        ...callMeasures("shopper", { shoppers_per_second: ["Throughput", "shoppers/s", 0, true] }),
        load_us: ["Load and build", "µs", 3], setup_ns: ["Caller setup", "ns", 1],
      },
    });
    if (root.hasAttribute("data-filter-costs")) return pairedProcesses(root, JSON.parse(source), {
      task: "Archive and availability", control: "Exclude", after: "Within", name: s => s.name,
      size: s => `${number(s.available)} titles available · ${number(s.calls)} queries · session bytes: ${number(s.buffers[0])} → ${number(s.buffers[1])}`,
      measures: {
        ...callMeasures("query", { queries_per_second: ["Throughput", "queries/s", 0, true] }),
        load_us: ["Index load", "µs", 3], setup_ns: ["Setup with IDs", "ns", 1],
      },
    });
    if (root.hasAttribute("data-story-costs")) return pairedProcesses(root, JSON.parse(source), {
      task: "Archive", control: "TF-IDF", after: "BM25", name: w => w.name,
      size: w => `${number(w.catalog)} titles · ${number(w.queries)} queries`,
      measures: { wall_ms: ["Wall time", "ms", 2], operation_ms: ["Operation", "ms", 2], peak_mib: ["Peak RAM", "MiB", 3] },
    });
    if (root.matches("[data-rank-session],[data-ensemble-session],[data-rank-projection],[data-rank-inputs],[data-row-projection],[data-ensemble-inputs]")) return inferenceCalls(root, JSON.parse(source));
    if (root.matches("[data-candidates],[data-rerank],[data-graph]")) return candidates(root, JSON.parse(source));
    if (root.hasAttribute("data-clicks")) return clicks(root, JSON.parse(source));
    if (root.hasAttribute("data-web")) return web(root, JSON.parse(source));
    if (root.hasAttribute("data-graph-sweep")) return graphSweep(root, JSON.parse(source));
    if (root.hasAttribute("data-repeats")) return repeats(root, JSON.parse(source));
    if (root.hasAttribute("data-sparse-reports")) return sparseReports(root, JSON.parse(source));
    if (root.hasAttribute("data-prefix-reports")) return prefixReports(root, JSON.parse(source));
    if (root.hasAttribute("data-buyer-reach")) return buyerReach(root, JSON.parse(source));
    if (root.hasAttribute("data-snap")) return snap(root, JSON.parse(source));
    if (root.hasAttribute("data-buyer-costs")) return pairedProcesses(root, JSON.parse(source), {
      task: "Catalog · All shoppers", control: "Cosine", after: "BM25",
      name: s => `${number(s.products)} products`,
      size: s => `${number(s.shoppers)} queries · graph bytes ↓ ${s.graph_bytes.map(b => number(b)).join(" → ")}`,
      measures: { graph_ms: ["Graph build", "ms", 4], batch_ms: ["Batch retrieval", "ms", 4],
        wall_ms: ["Wall time", "ms", 4], peak_mib: ["Peak RAM", "MiB", 4] },
    });
    if (root.hasAttribute("data-purchase-age")) return purchaseAge(root, JSON.parse(source));
    if (root.hasAttribute("data-diversity")) return diversity(root, JSON.parse(source));
    if (root.hasAttribute("data-peer-links")) return peerLinks(root, JSON.parse(source));
    if (root.hasAttribute("data-peer-ranks")) return peerRanks(root, JSON.parse(source));
    if (root.hasAttribute("data-rank-pairs")) return rankPairs(root, JSON.parse(source));
    if (root.hasAttribute("data-dining")) return dining(root, JSON.parse(source));
    if (root.hasAttribute("data-shoppers")) return shoppers(root, JSON.parse(source));
    if (root.hasAttribute("data-shortlists")) return shortlists(root, JSON.parse(source));
    const [fields, ...data] = source.trim().split(/\r?\n/).map(l => l.split(","));
    const records = data.map(row => Object.fromEntries(fields.map((key, i) => [key, row[i]])));
    if (root.hasAttribute("data-shelves")) return shelves(root, records);
    if (root.hasAttribute("data-formats")) return formats(root, records);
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
