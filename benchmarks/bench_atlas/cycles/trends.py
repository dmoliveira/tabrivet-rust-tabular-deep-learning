"""Check complete pass reports together and summarize recurring cost and quality flags."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from companions import published_tracks
from cycle_report import ENGINES, MIB, NAMES, archive, compared, cost_flags
from cycle_tracks import rows
from evidence import check, read


def summarize(data, reference, prior):
    trials = [(row, old) for _, _, row, old in compared(data, reference)]
    changes = [sum(row[k] != old[k] for row, old in trials) for k in ("model", "answers", "metrics")]
    values = [(a[3], b[3]) for job, item in data["companions"].items()
              for a, b in zip(rows(job, item), rows(job, prior[job]), strict=True)]
    check(len(trials) == 227 and len(values) == 33, "changed study schedule")
    flags = {(group, key, engine, unit): (before, after, count, n)
             for group, key, engine, unit, before, after, count, n in cost_flags(data, reference)}
    return changes, sum(a != b for a, b in values), flags


def flagged(history):
    latest = next(reversed(history))
    current = history[latest]
    previous = list(history.values())[-2] if len(history) > 1 else {}
    repeated = current.keys() & previous.keys()
    yield "## Which costs keep crossing the threshold?"
    yield ""
    if len(history) == 1:
        yield "Only one full pass is available. A recurring flag needs two consecutive passes."
        return
    yield (f'Of **{len(current)}** flags in pass {latest}, **{len(repeated)}** also crossed both '
           f'limits in the preceding pass. {len(previous.keys() - current.keys())} earlier flags '
           "fell below the screen. Each pass uses the same published baseline. "
           "A repeated flag warrants a paired measurement. It does not identify the cause.")
    if not current:
        return
    yield ""
    yield "| Track · split | Model | Cost | Original → latest | Seeds | Passes flagged | Consecutive now |"
    yield "|---|---|---|---:|---:|---|---:|"

    def streak(key):
        count = 0
        for flags in reversed(history.values()):
            if key not in flags:
                break
            count += 1
        return count

    for key in sorted(current, key=lambda k: (-streak(k), k)):
        group, name, engine, unit = key
        a, b, count, n = current[key]
        labels = ", ".join(label for label, flags in history.items() if key in flags)
        yield (f"| {group} · {NAMES[name]} | {ENGINES[engine]} | {unit} | {a:,.3f} → {b:,.3f} "
               f"| {count}/{n} | {labels} | {streak(key)} |")


def render(passes, reference):
    prior = published_tracks()
    history = {}
    yield "# Bench Atlas · full-pass history"
    yield ""
    yield ("Each linked report covers 50 catalogue entries: 44 full-data evaluations, five parser "
           "checks and one missing archive. Changes are relative to the [original scores](../scores.md). "
           "The three digest and metric columns count affected fits out of 227. The companion "
           "column counts changed primary values before rounding, out of 33 method rows.")
    yield ""
    yield "| Pass | Revision | Models | Prediction files | Scalar metrics | Companion | Native flags | Other flags | Failed attempts |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        changes, other, flags = summarize(data, reference, prior)
        history[label] = flags
        native = sum(key[2] in ("native", "ramps") for key in flags)
        failed = sum(map(len, data["failures"].values()))
        yield (f'| [{label}]({label}.md) | `{data["manifest"]["revision"][:8]}` | '
               f'{changes[0]} | {changes[1]} | {changes[2]} | {other} | '
               f'{native} | {len(flags)-native} | {failed} |')
    yield ""
    yield ("Flags count [supervised cost increases](README.md#cost-screen) by split, engine and "
           "cost. Native includes numeric ramps. Other flags are XGBoost and sklearn. Failed "
           "attempts count workload attempts, excluding setup. Click a pass number for the "
           "full scores, worker peaks, serving latency and retry log.")
    yield ""
    yield from flagged(history)
    yield ""
    yield "## Resource-intensive jobs"
    yield ""
    yield ("Successful process groups only. Each entry shows **highest sampled MiB / whole-job seconds**. "
           "An asterisk identifies a special allocator. Group samples are not worker high-water marks. "
           "Separate runs on a shared host cannot measure an isolated speedup.")
    yield ""
    yield "| Pass | M5 | HIGGS pilot | HIGGS dense | Highest group sample · MiB | Lowest free disk · MiB |"
    yield "|---|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        jobs = data["processes"]
        high = max(jobs, key=lambda k: jobs[k]["sampled_group_bytes"])
        low = min(v["minimum_free_bytes"] for v in jobs.values())
        costs = []
        for k in ("m5", "pilot", "dense"):
            p = jobs[k]
            mark = " \\*" if "allocator" in p else ""
            costs.append(f'{p["sampled_group_bytes"]/MIB:,.1f} / {p["wall_s"]:,.1f}{mark}')
        yield (f'| [{label}]({label}.md#run-log) | {" | ".join(costs)} | '
               f'{high} · {jobs[high]["sampled_group_bytes"]/MIB:,.1f} | {low/MIB:,.1f} |')
    yield ""
    yield ("[M5 paired study](../../atlas_temporal/#lower-memory-m5-evaluation) · "
           "[HIGGS bounded replay](../../atlas_higgs/memory-scores.md) · [Bike pairs](bike-scores.md)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate only the combined history")
    args = parser.parse_args()
    base = read(HERE.parent / "results.json")
    files = sorted(HERE.glob("[0-9][0-9][0-9].json"))
    check(files and [p.stem for p in files] == [f"{i:03}" for i in range(1, len(files)+1)], "pass numbering")
    verified = dict(archive(files, base))
    text = "\n".join(render(verified, base)) + "\n"
    dest = HERE / "trends.md"
    if args.write:
        dest.write_text(text, encoding="utf-8")
    else:
        check(text == dest.read_text(encoding="utf-8"), "full-pass history drift")
    print(f"Verified {len(verified)} full passes and their cost history")
