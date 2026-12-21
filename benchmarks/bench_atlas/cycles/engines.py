"""Compare the original native recipe with each reference on the same main splits."""
from statistics import median
from typing import NamedTuple

from evidence import BASE, EXTRA, SCALE, SEEDS, check
from report import ENGINES, METRICS, NAMES, observations, score, wins

SPLITS = (*BASE, *EXTRA, *SCALE)
CONTROLS = ("tree", "linear")
# Wall seconds, fit MiB, warm single and batch p95, serving MiB in report.observations.
COLUMNS = (3, 4, 10, 13, 5)
LABELS = ("Primary score", "Fit wall", "Fit RSS", "One-row p95", "Batch-64 p95", "Serve RSS")


class Comparison(NamedTuple):
    scores: tuple
    ratios: tuple
    leads: tuple
    seed_wins: int | None
    every_seed: bool | None
    cpu: float | None


def compare(task, rows, control):
    native, ref = rows["native"], rows[control]
    paired = control == "tree"
    a, b = native["center"], ref["center"]
    higher = METRICS[task["primary"]].endswith("↑")

    def leads(x, y):
        return (x[0] > y[0] if higher else x[0] < y[0], *(x[i] < y[i] for i in COLUMNS))

    count = every = None
    if paired:
        count = wins(task, native, ref)
        every = all(all(leads(x, y)) for x, y in zip(native["values"], ref["values"], strict=True))
    cpu = None
    if "cpu_s" in task["runs"][0]["fit"]:
        def seconds(engine):
            return median(sum(r["fit"]["cpu_s"].values()) for r in task["runs"] if r["engine"] == engine)
        cpu = seconds("native") / seconds(control)
    return Comparison((a[0], b[0]), tuple(a[i]/b[i] for i in COLUMNS), leads(a, b), count, every, cpu)


def comparisons(data):
    check(set(data["main"]) == set(SPLITS), "main split coverage")
    result = {k: {} for k in CONTROLS}
    for key in SPLITS:
        task = data["main"][key]
        rows = {row["engine"]: row for row in observations(task)}
        n = 1 if key in SCALE else len(SEEDS)
        check(len(rows["native"]["values"]) == len(rows["tree"]["values"]) == n
              and len(rows["linear"]["values"]) == 1, "engine coverage")
        for control in CONTROLS:
            result[control][key] = compare(task, rows, control)
    return result


def counts(rows):
    return [sum(column) for column in zip(*(r.leads for r in rows.values()), strict=True)]


def percent(ratio):
    """Keep near ties on the right side of 100% after formatting."""
    if ratio == 1:
        return "100%"
    text = f"{ratio:.2%}" if ratio < .1 else f"{ratio:,.1%}"
    if text == "100.0%":
        return "<100%" if ratio < 1 else ">100%"
    return "<0.01%" if text == "0.00%" else text


def table(data, label, control, rows):
    has_cpu = "fit_cpu" in data["manifest"]
    target = ENGINES[control]
    yield f"## Pass {label} · TabRivet versus {target}"
    yield ""
    if control == "tree":
        yield ("Seed wins count strictly better primary scores for TabRivet on matching seeds. "
               "A mean can lead even when most seeds lose. The scale screen uses only seed 42.")
    else:
        yield ("Each [linear control](../linear.py) ran once. Text uses logistic regression, other "
               "classification tasks use ridge classification, and regression tasks use ridge regression.")
    yield ""
    headers = ["Split", "Metric", f"TabRivet / {target}"]
    if control == "tree":
        headers.append("Seed wins")
    headers += ["Fit wall"] + (["Fit CPU"] if has_cpu else []) + ["Fit RSS", "1 row", "64 rows", "Serve RSS"]
    yield "| " + " | ".join(headers) + " |"
    yield "|---|---|" + "---:|" * (len(headers) - 2)
    for key, row in rows.items():
        task = data["main"][key]
        a, b = row.scores
        cells = [NAMES[key], METRICS[task["primary"]], f"{score(a)} / {score(b)}"]
        if row.seed_wins is not None:
            cells.append(f"{row.seed_wins}/{1 if key in SCALE else len(SEEDS)}")
        costs = list(row.ratios)
        if has_cpu:
            costs.insert(1, row.cpu)
        yield "| " + " | ".join([*cells, *map(percent, costs)]) + " |"
    if any(r["probe"]["outside_tolerance"] for task in data["main"].values()
           for r in task["runs"] if r["engine"] in ("native", control)):
        yield ""
        yield (f'See the [probe differences]({label}.md#fresh-fits-versus-the-published-baseline). '
               "The out-of-tolerance scores did not change a class decision.")


def engines(passes):
    history = {label: comparisons(data) for label, data in passes.items()}
    latest = next(reversed(history))
    rows = history[latest]
    tree, linear = (counts(rows[k]) for k in CONTROLS)
    both = sum(all(rows[k][name].leads[0] for k in CONTROLS) for name in SPLITS)
    yield "# TabRivet versus XGBoost and scikit-learn"
    yield ""
    yield (f'In [pass {latest}]({latest}.md), TabRivet had the better mean primary score on '
           f'**{tree[0]} of 34** main splits against XGBoost and **{linear[0]}** against sklearn. '
           f'It beat both on **{both}**. TabRivet had lower batch-64 p95 on **{tree[4]}** splits '
           f'against XGBoost and **{linear[4]}** against sklearn.')
    yield ""
    yield ("![Number of splits where TabRivet led on each measure. Counts appear below.](engines.svg)")
    yield ""
    yield ("The [main study](../scores.md) uses a fixed recipe per engine, including native sparse "
           "classifiers on text. This comparison excludes ramps and later experiments. "
           "The 34 splits include related targets and five folds of ESC-50. Repeating a pass measures "
           "the same tests again. Small differences may be sensitive to the [test sample](../sensitivity-scores.md).")
    yield ""
    yield "## How often did TabRivet lead?"
    yield ""
    yield ("One count per split, with ties excluded. Compare mean test scores and median costs "
           "across each engine’s scheduled fits. **All six** requires the better score and lower "
           "values for all five costs on the same split. **Every seed** requires those six leads "
           "on each matching seed individually; sklearn has no paired seeds.")
    yield ""
    yield "| Pass | Against | Score | Fit wall | Fit RSS | 1 row | 64 rows | Serve RSS | All six | Every seed |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for label, refs in history.items():
        for control, comparisons_by_split in refs.items():
            totals = counts(comparisons_by_split)
            all_six = sum(all(r.leads) for r in comparisons_by_split.values())
            paired = sum(r.every_seed for r in comparisons_by_split.values()) if control == "tree" else "—"
            yield (f'| [{label}]({label}.md) | {ENGINES[control]} | {" | ".join(map(str, totals))} '
                   f'| {all_six} | {paired} |')
    yield ""
    stable = [key for key in SPLITS if all(refs["tree"][key].every_seed for refs in history.values())]
    yield ("**All six against XGBoost on every seed in every pass:** "
           + (", ".join(NAMES[k] for k in stable) or "none")
           + ". The [scale screen](../scale.md) has one seed per split; the other splits have three.")
    minority = [f"{NAMES[k]} ({v.seed_wins}/3)" for k, v in rows["tree"].items()
                if k not in SCALE and v.leads[0] and v.seed_wins < 2]
    if minority:
        yield ""
        yield (f"**Better mean but fewer seed wins in pass {latest}:** " + ", ".join(minority)
               + ". TabRivet led XGBoost on the mean primary score but won fewer than two seeds.")
    yield ""
    yield "## Reading the cost columns"
    yield ""
    yield ("Each cost is **TabRivet as a percentage of the reference**: 50% means half the cost, "
           "200% means twice the cost. Ratios divide medians, not individual requests. "
           "The two latency columns use warm p95 for one row and a batch of 64. "
           "RSS is peak resident memory for the fit or serving process. "
           f'[Absolute seconds, microseconds and MiB]({latest}.md#scores-latency-and-ram).')
    yield ""
    yield ("The neural CLI reads CSV and learns preprocessing. Native text and both controls start "
           "from encoded files. The tree worker constructs a DMatrix per request; the "
           "[in-place XGBoost C API](../scores.md#in-place-requests) has a different cost. "
           "sklearn timings include the Python boundary. These are measured paths on a shared host, "
           "not isolated library speedups.")
    if "fit_cpu" in passes[latest]["manifest"]:
        yield ""
        yield ("Fit CPU uses [worker user plus system seconds](README.md#cpu-time-in-supervised-fits). "
               "Only fit wall enters the six-way count, so passes without CPU records remain comparable.")
    for control in CONTROLS:
        yield ""
        yield from table(passes[latest], latest, control, rows[control])
    yield ""
    yield ("[Full-pass history](trends.md) · "
           "[Rebuild from the numbered measurements](README.md#generate-and-verify-a-report)")


def chart(passes):
    label = next(reversed(passes))
    rows = comparisons(passes[label])
    description = ("Higher counts favor TabRivet. Compare the mean primary score "
                   "and five median costs separately on 34 splits. The table gives exact counts.")
    yield from lead_chart(label, LABELS, {k: counts(v) for k, v in rows.items()}, description)


def lead_chart(label, labels, totals, description):
    height = 126 + 44 * len(labels)
    yield (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 {height}" '
           'role="img" aria-labelledby="title desc">')
    yield f'<title id="title">Pass {label} · main splits where TabRivet led</title>'
    yield f'<desc id="desc">{description}</desc>'
    yield f'<rect width="830" height="{height}" rx="12" fill="#f6f8fb"/>'
    yield '<g font-family="system-ui,sans-serif" fill="#172e49">'
    yield f'<text x="24" y="38" font-size="22" font-weight="700">Pass {label} · where TabRivet led</text>'
    yield '<text x="24" y="66" font-size="16">Better score or lower cost · splits out of 34</text>'
    for i, name in enumerate(labels):
        yield f'<text x="24" y="{141+i*44}" font-size="16">{name}</text>'
    for j, control in enumerate(CONTROLS):
        x = 170 + 328*j
        color = ("#08766d", "#355ba7")[j]
        yield (f'<text x="{x}" y="102" font-size="17" font-weight="600" fill="{color}">'
               f'Against {ENGINES[control]}</text>')
        for i, count in enumerate(totals[control]):
            y = 124 + i*44
            yield f'<rect x="{x}" y="{y}" width="255" height="20" rx="3" fill="#dce5ed"/>'
            yield f'<rect x="{x}" y="{y}" width="{7.5*count}" height="20" rx="3" fill="{color}"/>'
            yield f'<text x="{x+268}" y="{y+17}" font-size="16" font-weight="600">{count}</text>'
    yield '</g></svg>'
