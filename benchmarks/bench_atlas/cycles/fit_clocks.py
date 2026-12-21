"""Compare elapsed and child CPU seconds for the same fits in consecutive passes."""
from collections import defaultdict
from itertools import pairwise
from math import fsum, isclose
from statistics import median
from typing import NamedTuple

from evidence import check
from report import ENGINES, NAMES


class Times(NamedTuple):
    wall: float
    user: float
    system: float

    @property
    def cpu(self):
        return self.user + self.system

    @property
    def gap(self):
        return self.wall - self.cpu


def clocks(row):
    fit = row["fit"]
    return Times(fit["wall_s"], fit["cpu_s"]["user"], fit["cpu_s"]["system"])


def groups(data):
    """The pass validator has already checked every seed against the original schedule."""
    result = defaultdict(dict)
    for track in ("main", "followup"):
        for name, task in data[track].items():
            for row in task["runs"]:
                group = result[track, name, row["engine"]]
                check(row["seed"] not in group, "duplicate fit clock")
                group[row["seed"]] = row
    check(len(result) == 121 and sum(map(len, result.values())) == 227, "fit clock coverage")
    return result


class Pair(NamedTuple):
    before: list
    after: list
    matched: bool

    def deltas(self):
        for a, b in zip(self.before, self.after, strict=True):
            yield Times(b.wall - a.wall, b.user - a.user, b.system - a.system)


def match(previous, current):
    a, b = previous["manifest"], current["manifest"]
    check(all(a[k] == b[k] for k in ("system", "python", "packages", "fit_cpu"))
          and a["workers"]["3.4.1"] == b["workers"]["3.4.1"], "different fit runtimes")
    old, new = groups(previous), groups(current)
    check(old.keys() == new.keys(), "different training groups")
    pairs = {}
    for key, rows in old.items():
        track, name, _ = key
        check(previous[track][name]["inputs"] == current[track][name]["inputs"]
              and rows.keys() == new[key].keys(), "different inputs or seeds")
        same = all(row[k] == new[key][seed][k] for seed, row in rows.items()
                   for k in ("model", "epochs", "selected", "answers", "metrics"))
        pairs[key] = Pair([clocks(r) for r in rows.values()], [clocks(new[key][s]) for s in rows], same)
    return pairs


class Change(NamedTuple):
    wall: bool
    cpu: bool
    joint: bool
    counts: tuple


def change(pair, *, increase):
    """Two majorities can overlap on just one of three seeds."""
    check(pair.matched, "different fitted work")
    first, last = (pair.before, pair.after) if increase else (pair.after, pair.before)
    half = len(first) // 2

    def crosses(x, y):
        return y - x >= max(1., .25*x)

    def screen(field):
        a, b = [[getattr(t, field) for t in series] for series in (first, last)]
        hits = {i for i, (x, y) in enumerate(zip(a, b, strict=True)) if crosses(x, y)}
        return len(hits) > half and crosses(median(a), median(b)), hits

    wall, w = screen("wall")
    cpu, c = screen("cpu")
    n = len(w & c)
    return Change(wall, cpu, wall and cpu and n > half, (len(w), len(c), n))


def totals(rows):
    values = list(rows)
    t = Times(*(fsum(col) for col in zip(*values, strict=True)))
    gap = fsum(r.gap for r in values)
    check(isclose(t.wall, t.cpu + gap, abs_tol=1e-8), "fit clocks do not balance")
    return t.wall, t.user, t.system, gap


def label(key):
    track, name, engine = key
    return f"{track} · {NAMES[name]} | {ENGINES[engine]}"


def details(prev, last, pairs):
    excluded = [key for key, p in pairs.items() if not p.matched]
    yield f"## Pass {last} minus pass {prev}"
    yield ""
    yield ("These totals include every successful supervised fit. All time columns show changes "
           "in seconds. User + system + gap equals wall before rounding.")
    yield ""
    yield "| Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |"
    yield "|---|---:|---:|---:|---:|---:|"
    for engine, name in [*ENGINES.items(), (None, "All")]:
        rows = [t for key, pair in pairs.items() if engine is None or key[2] == engine for t in pair.deltas()]
        cells = " | ".join(f"{v:+,.3f}" for v in totals(rows))
        yield f"| {name} | {len(rows)} | {cells} |"
    yield ""
    yield "### Largest changes in total fit wall"
    yield ""
    yield ("Ten groups by absolute wall change, summing all their fits. A group can move the "
           "total even when the median changes little.")
    yield ""
    yield "| Track · split | Engine | Fits | Δ wall | Δ user | Δ system | Δ gap |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    changes = {key: totals(pair.deltas()) for key, pair in pairs.items()}
    for key in sorted(changes, key=lambda k: -abs(changes[k][0]))[:10]:
        cells = " | ".join(f"{v:+,.3f}" for v in changes[key])
        yield f"| {label(key)} | {len(pairs[key].before)} | {cells} |"
    yield ""
    yield "### Which clocks changed together?"
    yield ""
    yield (f"**{len(pairs)-len(excluded)} of {len(pairs)} groups** matched on models, training lengths, "
           "checkpoints, predictions and scalar scores for every seed.")
    if excluded:
        yield ""
        yield "Excluded from the screen:"
        for key in excluded:
            yield "* " + label(key).replace(" | ", " · ")
    yield ""
    yield ("Each clock must rise by at least 25% and 1 s between medians and on a strict majority "
           "of seeds. For a fall, reverse the comparison. **Joint** requires a majority of seeds "
           "crossing both limits on both clocks. The last three columns count individual fits "
           "crossing the limits, even when a median misses. One fit gives no replication.")
    for up, title in ((True, "Increases"), (False, "Decreases")):
        hits = {}
        for key, pair in pairs.items():
            if pair.matched:
                result = change(pair, increase=up)
                if result.wall or result.cpu:
                    hits[key] = result
        yield ""
        yield (f"**{title}** · {sum(r.wall for r in hits.values())} wall, "
               f"{sum(r.cpu for r in hits.values())} CPU, {sum(r.joint for r in hits.values())} joint.")
        if not hits:
            continue
        yield ""
        yield "| Track · split | Engine | Screen | Median wall s | Median CPU s | Wall | CPU | Both |"
        yield "|---|---|---|---:|---:|---:|---:|---:|"
        for key, result in hits.items():
            pair = pairs[key]
            screen = ("Joint" if result.joint else "Separate majorities" if result.cpu and result.wall
                      else "Wall" if result.wall else "CPU")
            cells = [" → ".join(f"{median(getattr(t, field) for t in rows):,.3f}"
                                for rows in (pair.before, pair.after)) for field in ("wall", "cpu")]
            cells.extend(f"{n}/{len(pair.before)}" for n in result.counts)
            yield f'| {label(key)} | {screen} | {" | ".join(cells)} |'


def fit_clocks(passes):
    yield "# Training time and worker CPU"
    yield ""
    yield ("How much time elapsed during training, and how many CPU seconds did the workers use? "
           "These clocks include startup, input, validation and saving. They exclude shared "
           "preparation, exports, serving and companion jobs. A change in the gap between them "
           "cannot identify a cause on a shared host.")
    yield ""
    yield "## All 227 supervised fits"
    yield ""
    yield ("Totals in seconds. Gap is wall minus user and system CPU; helper threads can make it "
           "negative. A dash means no CPU measurement. The [comparison](fit-clocks.md) "
           "uses consecutive passes with both clocks. The [cost flags](trends.md) still compare "
           "against the original study.")
    yield ""
    yield "| Pass | Revision | Wall | User | System | Gap |"
    yield "|---|---|---:|---:|---:|---:|"
    for tag, data in passes.items():
        runs = [row for rows in groups(data).values() for row in rows.values()]
        if "fit_cpu" in data["manifest"]:
            cells = " | ".join(f"{v:,.3f}" for v in totals(map(clocks, runs)))
        else:
            cells = f'{fsum(r["fit"]["wall_s"] for r in runs):,.3f} | — | — | —'
        yield f'| [{tag}]({tag}.md) | `{data["manifest"]["revision"][:7]}` | {cells} |'
    for (prev, a), (last, b) in reversed(list(pairwise(passes.items()))):
        if "fit_cpu" in a["manifest"] and "fit_cpu" in b["manifest"]:
            yield ""
            yield from details(prev, last, match(a, b))
    yield ""
    yield "[Job durations](durations.md) · [CPU clock definition](README.md#cpu-time-in-supervised-fits)"
