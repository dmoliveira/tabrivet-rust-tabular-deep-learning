"""Compare actual warm time per row for singles and batches from the first four passes."""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import history
from cycle_clocks import check_requests, clocks, fingerprint
from cycle_records import signature, trial
from cycle_report import archive, serialize
from cycles.engines import percent
from evidence import check, read, sha
from report import ENGINES, NAMES
from request_clocks import SCHEDULE, request_floor_ns

PASSES = ("001", "002", "003", "004")
FILES = [HERE / f"{p}.json" for p in PASSES]
SOURCE = HERE / "batch-cost.json"
REPORT = HERE / "batch-cost-scores.md"


def identity():
    return dict(protocol=sha(HERE / "batch-cost.md"), passes={f.stem: sha(f) for f in FILES})


def splits(data):
    for group in ("main", "followup"):
        for name, task in data[group].items():
            yield group, name, task


def tag(row):
    return row["engine"] + (f'-{row["seed"]}' if row["seed"] is not None else "")


def collect(root, data):
    check(read(root / "pass.json") == data["manifest"], "wrong pass directory")
    output = {}
    for group, name, task in splits(data):
        job = name if group == "main" else "followup"
        _, folder = history(root, job)
        check(folder and sha(folder / "receipt.json") == data["processes"][job]["receipt"], "job seal")
        work = folder / "work" / name
        result = read(folder / "result.json")[name]
        check(signature(result) == task["inputs"] and result["primary"] == task["primary"],
              "input or primary score drift")
        summary = clocks(work, result, requests=True)
        requests = summary["requests"]
        if "request_hashes" not in data["manifest"]:
            del summary["requests"]
        check(summary == task["clocks"], "fit, score or serving record drift")
        rows = {}
        for r, old, hashes in zip(task["runs"], result["runs"], requests, strict=True):
            check(r == trial(old), "fit or serving record differs from report")
            raw = read(work / tag(r) / "serve.json")
            pair = []
            for (key, n), digest in zip(SCHEDULE, hashes, strict=True):
                times = raw[key]
                check(len(times) == n and fingerprint(times) == digest, "request series changed")
                rank = (95 * n + 99) // 100
                pair.append([sum(times), sum(sorted(times)[rank-1:]), digest])
            rows[tag(r)] = pair
        output[f"{group}/{name}"] = rows
    return output


class Cost(NamedTuple):
    single: float
    batch: float
    ratio: Fraction
    single_tail: float
    batch_tail: float


def cost(pair, serving, wall_s, seen):
    check(isinstance(pair, list) and len(pair) == 2
          and all(isinstance(row, list) and len(row) == 3 for row in pair), "clock summaries")
    check_requests([[row[2] for row in pair]], 1, seen)
    elapsed = serving["load_ns"] + serving["first_ns"]
    for (key, n), (total, tail, _) in zip(SCHEDULE, pair, strict=True):
        times = serving[key + "_ns"]
        p50, p95, p99 = times
        middle, slow, last = [(n * q + 99) // 100 for q in (50, 95, 99)]
        # Bound the calls before rank 95% separately. The earlier passes
        # rejected zero ticks, so even rank 1 took at least one ns.
        least = (middle - 1) + (slow - middle) * p50
        most = middle * p50 + (slow - middle - 1) * p95
        check(type(total) is int and type(tail) is int
              and total >= request_floor_ns(n, times, 0)
              and least <= total - tail <= most
              and tail >= (last - slow) * p95 + (n - last + 1) * p99, "impossible request total or tail")
        elapsed += total
    check(elapsed <= wall_s * 1e9, "request totals exceed serving wall")
    (s, st, _), (b, bt, _) = pair
    return Cost(s / 512, b / 8192, Fraction(b, 16 * s), st / s, bt / b)


def validate(data, passes):
    check(list(data) == ["meta", *PASSES] and data["meta"] == identity(), "batch comparison identity")
    matches, groups, seen = {}, {}, set()
    for label, record in passes.items():
        results = data[label]
        check(list(results) == [f"{g}/{k}" for g, k, _ in splits(record)], "batch split coverage")
        for group, name, task in splits(record):
            rows = results[f"{group}/{name}"]
            check(list(rows) == [tag(r) for r in task["runs"]], "batch model coverage")
            for row, (_, wall) in zip(task["runs"], task["clocks"]["score_serve_s"], strict=True):
                key = (group, row["engine"], name)
                trial = (*key, row["seed"])
                pins = (task["inputs"], row["model"], row["selected"], row["epochs"],
                        row["answers"], row["metrics"])
                check(matches.setdefault(trial, pins) == pins, "model, input or prediction drift")
                samples = groups.setdefault(key, {}).setdefault(label, [])
                samples.append(cost(rows[tag(row)], row["serving"], wall, seen))
    check(len(matches) == 227 and len(seen) == 2 * 227 * len(PASSES), "incomplete batch comparison")
    return groups


def flagged(rows):
    limit = Fraction(11, 10)
    ratios = [r.ratio for r in rows]
    return median(ratios) >= limit and sum(v >= limit for v in ratios) * 2 > len(rows)


def render(groups, digest):
    yield "# What did a row cost in a batch of 64?"
    yield ""
    main = {name: runs for (track, engine, name), runs in groups.items()
            if (track, engine) == ("main", "native")}
    always = sum(all(r.ratio < 1 for rows in runs.values() for r in rows) for runs in main.values())
    yield (f"**Batching took less time per row on {always} of {len(main)} main splits across all "
           "TabRivet seeds and passes.** Each comparison uses the same model and prepared rows. "
           "A ratio of 50% means batches cost half as much per row as singles. The clock excludes "
           "waiting to assemble a batch.")
    yield ""
    ecg = main["ecg"]["004"]
    yield (f'On ECG5000 in pass 004 the median ratio reached {float(median(r.ratio for r in ecg)):.1%}. '
           f'The seven slowest of 128 batches accounted for {median(r.batch_tail for r in ecg):.1%} '
           'of timed batch work at the median seed. See the [paired replay plan](native-004.md) '
           'for how to check whether the high batch p95 follows the release.')
    yield ""
    yield ("[Protocol](batch-cost.md) · [Totals and clock hashes](batch-cost.json) · "
           "[Scores, fit time and RAM](engines.md) · [Replay](README.md#time-per-row)")
    yield ""
    yield "## Splits with lower mean time per row in batches"
    yield ""
    yield ("Count a split when the median of the per-seed ratios is below 100%. "
           "“Every seed” requires a strict lead on every scheduled seed in all four passes. "
           "The last column counts splits with at least 10% higher batch cost on the median "
           "and most seeds in at least three passes.")
    yield ""
    yield "| Track · engine | Splits | 001 | 002 | 003 | 004 | Every seed | ≥10% higher repeatedly |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    sections = {}
    for (track, engine, name), runs in groups.items():
        sections.setdefault((track, engine), {})[name] = runs
    for (track, engine), tasks in sections.items():
        wins = [sum(median(r.ratio for r in runs[p]) < 1 for runs in tasks.values()) for p in PASSES]
        every = sum(all(r.ratio < 1 for rows in runs.values() for r in rows) for runs in tasks.values())
        high = sum(sum(map(flagged, runs.values())) >= 3 for runs in tasks.values())
        yield (f'| {track} · {ENGINES[engine]} | {len(tasks)} | {" | ".join(map(str, wins))} '
               f'| {every} | {high} |')
    yield ""
    yield ("The four passes contain **908 processes and 581,120 timed requests**. Each process "
           "visits the same 64 prepared rows eight times as singles and 128 times as batches. "
           "Divide total warm time by 512 or 8,192 rows respectively. Singles always ran first. "
           "The tree path builds a DMatrix per request and sklearn includes the Python call. "
           "The visits share a model and inputs. These timings cannot isolate a batch-size effect.")
    yield ""
    yield ("**004 times** are mean nanoseconds per row. **Tail** is the share of total time "
           "spent in the slowest 26 singles or seven batches. Each column shows its own median "
           "across the n fits, so the ratio can differ from the ratio of the displayed times. "
           "**Review** marks the repeated increases defined above.")
    for (track, engine), tasks in sections.items():
        yield ""
        yield f"## {'Main' if track == 'main' else 'Follow-up'} · {ENGINES[engine]}"
        yield ""
        yield "| Split | n | 001 | 002 | 003 | 004 | 004 single ns | 004 batch ns/row | Single tail | Batch tail | Review |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        for name, runs in tasks.items():
            ratios = [percent(float(median(r.ratio for r in runs[p]))) for p in PASSES]
            latest = runs["004"]
            s, b, _, st, bt = map(median, zip(*latest, strict=True))
            mark = "**Yes**" if sum(map(flagged, runs.values())) >= 3 else "—"
            yield (f'| {NAMES[name]} | {len(latest)} | {" | ".join(ratios)} | {s:,.1f} | {b:,.1f} '
                   f'| {st:.1%} | {bt:.1%} | {mark} |')
    yield ""
    yield f"[Clock summaries](batch-cost.json) · SHA-256 `{digest}`"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=resolve, nargs=4, metavar="PASS", help="private roots in pass order")
    parser.add_argument("--collect", type=resolve, help="new output directory")
    args = parser.parse_args()
    if bool(args.runs) != bool(args.collect):
        parser.error("supply --collect and --runs together")
    passes = dict(archive(FILES, read(HERE.parent / "results.json")))
    if args.collect:
        data = {"meta": identity()}
        for (label, record), root in zip(passes.items(), args.runs, strict=True):
            data[label] = collect(root, record)
    else:
        data = read(SOURCE)
    raw = serialize(data)
    text = "\n".join(render(validate(data, passes), hashlib.sha256(raw).hexdigest())) + "\n"
    if args.collect:
        args.collect.mkdir(mode=0o700)
        (args.collect / SOURCE.name).write_bytes(raw)
        (args.collect / REPORT.name).write_text(text, encoding="utf-8")
    else:
        check(raw == SOURCE.read_bytes() and text == REPORT.read_text(encoding="utf-8"),
              "batch report drift")
    print("Verified 908 serving processes, 1,816 clock summaries and 581,120 timed requests")
