"""Check warm request totals against numbered reports and compare adjacent four-pass windows."""
import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle_report import archive, serialize
from cycles import batch_cost as batch
from cycles.engines import percent
from evidence import check, read, sha
from report import ENGINES, NAMES

BATCH = HERE / "batch"


class Comparison(NamedTuple):
    ratios: list
    latest: list
    matched: bool
    every: bool
    repeated: bool


def identity(label):
    return dict(protocol=sha(BATCH / "README.md"), report=sha(HERE / f"{label}.json"))


def totals(rows):
    """Index totals by the request hashes already present in the numbered report."""
    values = {}
    for task in rows.values():
        for pair in task.values():
            for total, tail, digest in pair:
                check(digest not in values, "repeated request hash")
                values[digest] = [total, tail]
    return values


def measure(record, values, seen, *, legacy=None):
    groups = {}
    check(len(values) == 454, "expected two series for each of 227 models")
    for track, name, task in batch.splits(record):
        if legacy is None:
            requests = task["clocks"]["requests"]
        else:
            saved = legacy[f"{track}/{name}"]
            requests = [[item[2] for item in saved[batch.tag(r)]] for r in task["runs"]]
        walls = task["clocks"]["score_serve_s"]
        for row, keys, (_, wall) in zip(task["runs"], requests, walls, strict=True):
            pair = []
            for digest in keys:
                times = values.get(digest)
                check(isinstance(times, list) and len(times) == 2, "missing total or tail")
                pair.append([*times, digest])
            cost = batch.cost(pair, row["serving"], wall, seen)
            key = track, row["engine"], name
            pins, costs = groups.setdefault(key, ([], []))
            pins.append((task["inputs"], row["seed"], row["model"], row["epochs"],
                         row["selected"], row["answers"], row["metrics"]))
            costs.append(cost)
    check(len(groups) == 121 and sum(len(c) for _, c in groups.values()) == 227, "batch coverage")
    return groups


def compare(window):
    baseline = window[0][1]
    check(len(window) == 4 and all(r.keys() == baseline.keys() for _, r in window), "window coverage")
    sections = {}
    for key, (pins, _) in baseline.items():
        track, engine, name = key
        same = all(r[key][0] == pins for _, r in window)
        rows = [r[key][1] for _, r in window]
        ratios = [median(c.ratio for c in costs) for costs in rows]
        every = same and all(c.ratio < 1 for costs in rows for c in costs)
        repeated = same and sum(map(batch.flagged, rows)) >= 3
        sections.setdefault((track, engine), {})[name] = Comparison(ratios, rows[-1], same, every, repeated)
    return sections


def render(window, digest):
    labels = [label for label, _ in window]
    last = labels[-1]
    columns = " | ".join(labels)
    sections = compare(window)
    main = sections["main", "native"]
    cheaper = sum(r.ratios[-1] < 1 for r in main.values())
    yield f"# Warm cost per row · passes {labels[0]}–{last}"
    yield ""
    yield (f"In [pass {last}](../{last}.md), batching reduced mean time per row on **{cheaper} of 34** "
           f"main TabRivet splits at the median seed. **{sum(r.every for r in main.values())}** "
           "cost less on every seed in all four passes.")
    yield ""
    yield (f"[Protocol](README.md) · [Totals and tails]({last}.json) · [Fit, memory and scores](../engines.md) "
           "· [Earlier windows](../README.md#time-per-row)")
    yield ""
    yield "## Splits with lower batch cost"
    yield ""
    yield ("Compare each model to itself. The four pass columns count median ratios below 100%. "
           "Matched groups have identical inputs, models, checkpoints, training lengths, predictions "
           "and scores throughout. The last two columns count only those groups. **Review** requires "
           "at least 10% higher cost on the median and most seeds in at least three passes.")
    yield ""
    yield f"| Track · engine | Splits | {columns} | Matched | Every seed | Review |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for (track, engine), rows in sections.items():
        wins = [sum(r.ratios[i] < 1 for r in rows.values()) for i in range(4)]
        counts = [sum(r.matched for r in rows.values()), sum(r.every for r in rows.values()),
                  sum(r.repeated for r in rows.values())]
        yield f'| {track} · {ENGINES[engine]} | {len(rows)} | {" | ".join(map(str, wins + counts))} |'
    yield ""
    yield (f"Pass {last} includes 145,280 requests in 227 processes. Each process timed 512 rotating "
           "singles first, then 128 batches of the same 64 inputs. The clocks include DMatrix creation "
           "or the Python call where applicable. They exclude load, warm-ups and time waiting to fill a batch.")
    yield ""
    yield ("Ratios are batch time per row divided by single time per row. Times in ns and tail shares "
           f"refer to {last}. Tail is the share of measured time in the slowest 26 singles or seven batches. "
           "Each column takes its own median across the n models. One model gives no replication.")
    for (track, engine), rows in sections.items():
        yield ""
        yield f"## {'Main' if track == 'main' else 'Follow-up'} · {ENGINES[engine]}"
        yield ""
        yield f"| Split | n | {columns} | Single ns | Batch ns/row | Single tail | Batch tail | Four passes |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        for name, (ratios, latest, same, every, repeated) in rows.items():
            s, b, _, st, bt = map(median, zip(*latest, strict=True))
            mark = "Unmatched" if not same else "**Review**" if repeated else "Every seed" if every else "—"
            cells = " | ".join(percent(float(r)) for r in ratios)
            yield (f"| {NAMES[name]} | {len(latest)} | {cells} | {s:,.1f} | {b:,.1f} "
                   f"| {st:.1%} | {bt:.1%} | {mark} |")
    yield ""
    yield f"[Pass {last} clock totals]({last}.json) · SHA-256 `{digest}`"


def review(root=None, publish=None):
    paths = sorted(HERE.glob("[0-9][0-9][0-9].json"))
    labels = [p.stem for p in paths]
    check(labels == [f"{i+1:03}" for i in range(len(paths))] and len(labels) >= 4, "missing pass")
    if root:
        check(len(labels) > 4 and publish.name == paths[-1].name and not publish.exists()
              and not publish.with_suffix(".md").exists(), "use a new pair for the latest pass")
    expected = labels[4:-1] if root else labels[4:]
    for ext in (".json", ".md"):
        check(sorted(p.stem for p in BATCH.glob("[0-9][0-9][0-9]" + ext)) == expected, "batch archive gap")
    original = read(batch.SOURCE)
    check(original["meta"] == batch.identity() and sha(batch.SOURCE) ==
          "1bf8a0588491f54b6a717ededbebe1703467edab75f22d510f2acdbe8717cf32", "original batch identity")
    window, seen = deque(maxlen=4), set()
    for label, record in archive(paths, read(HERE.parent / "results.json")):
        if label in batch.PASSES:
            rows = original[label]
            window.append((label, measure(record, totals(rows), seen, legacy=rows)))
            continue
        check("request_hashes" in record["manifest"], "need ordered request hashes")
        creating = root and label == labels[-1]
        path = publish if creating else BATCH / f"{label}.json"
        if creating:
            data = dict(meta=identity(label), clocks=totals(batch.collect(root, record)))
        else:
            data = read(path)
        check(list(data) == ["meta", "clocks"] and data["meta"] == identity(label), "batch identity")
        window.append((label, measure(record, data["clocks"], seen)))
        raw = serialize(data)
        text = "\n".join(render(window, sha256(raw).hexdigest())) + "\n"
        report = path.with_suffix(".md")
        if creating:
            with path.open("xb") as f:
                f.write(raw)
            with report.open("x", encoding="utf-8") as f:
                f.write(text)
        else:
            check(path.read_bytes() == raw and report.read_text(encoding="utf-8") == text, "batch report drift")
    print(f"Verified {len(seen):,} series in {len(paths)} passes and {len(paths)-4} rolling reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=resolve, help="private root of latest complete pass")
    parser.add_argument("--publish", type=resolve, help="new NNN.json output and adjacent Markdown")
    args = parser.parse_args()
    if bool(args.collect) != bool(args.publish):
        parser.error("supply --collect and --publish together")
    review(args.collect, args.publish)
