"""Time and verify shared OTTO prefixes, or recheck the aggregate offline."""
import argparse
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import os
from pathlib import Path
import shutil
from statistics import median
import sys

from successors import HERE, MIB, THREADS, WEIGHTS, check, minimum_elapsed_ns, pressure
from successors import read, resolve, run, sha, valid_sha, validate as check_discovery, write
from cycle_records import fingerprint

PRIOR = HERE / "successors.json"
PROTOCOL = HERE / "shared.md"
METHODS = ("separate", "shared")
TRIALS = range(1, 5)


def reduce_times(samples, rows):
    check(len(samples) == (rows + 4095) // 4096
          and all(type(t) is int and t > 0 for t in samples), "missing block times")
    ordered = sorted(samples)
    ranks = [ordered[(q * len(samples) + 99) // 100 - 1] for q in (50, 95, 99)]
    return dict(total_ns=sum(samples), block_ns=ranks, samples_sha256=fingerprint(samples))


def reduce_trial(folder):
    row = read(folder / "stdout")
    samples = row.pop("block_times")
    row.update({k: reduce_times(v, row["sessions"]) for k, v in zip(METHODS, samples, strict=True)})
    row["process"] = read(folder / "process.json")
    return row


def collect(atlas, worker, root):
    root.mkdir(mode=0o700)
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"))
    data = dict(protocol=sha(PROTOCOL), control=sha(PRIOR), worker=sha(worker),
                driver=sha(HERE / "session.py"), trials=[])
    baseline = check_discovery(read(PRIOR))
    for n in TRIALS:
        check(not pressure() and shutil.disk_usage(root).free > 1152 * MIB, "insufficient headroom")
        folder = root / str(n)
        folder.mkdir()
        cmd = [sys.executable, "-B", HERE / "session.py", atlas, worker, "--shared", str(n)]
        started = datetime.now(timezone.utc).isoformat()
        stats = run(cmd, folder, env, timeout_s=1800, rss_mib=4608, reserve_mib=1024)
        write(folder / "process.json", dict(started=started, **stats))
        check(stats["exit"] == 0 and not stats["stop"], f"trial {n}: {stats}")
        check(sha(worker) == data["worker"] and sha(HERE / "session.py") == data["driver"],
              "worker changed")
        row = reduce_trial(folder)
        check_trial(n, row, baseline)
        data["trials"].append(row)
        print("Verified trial", n, "positions", row["positions"], flush=True)
    validate(data)
    write(root / "shared.json", data)
    return data


def check_trial(n, row, prior):
    check(row["trial"] == n and all(row[k] == prior[k] for k in
          ("sha256", "sessions", "events", "fit_events", "equal_time_boundaries", "blocks",
           "fit_budget_bytes", "index_bytes", "audit")), "trial, split or index")
    check(row["positions"] == row["sessions"] * 60 and type(row["full"]) is int
          and 0 <= row["full"] <= row["sessions"], "position or shelf count")
    check(row["per_type"].keys() == WEIGHTS.keys(), "action coverage")
    for action, counts in row["per_type"].items():
        check(counts == {k: prior["per_type"][action][k] for k in
                         ("targets", "pop_hits", "next_hits", "next_new_hits")}, "changed hit count")
    elapsed = 0
    for key in METHODS:
        r = row[key]
        a, b, c = r["block_ns"]
        check(all(type(t) is int for t in (a, b, c, r["total_ns"]))
              and 0 < a <= b <= c and valid_sha(r["samples_sha256"])
              and r["total_ns"] >= minimum_elapsed_ns(row["blocks"], r["block_ns"]), "block clocks")
        elapsed += r["total_ns"]
    p = row["process"]
    check(p["exit"] == 0 and p["stop"] is None and p["samples"] > 0
          and 0 < p["sampled_group_bytes"] < 4608 * MIB and p["minimum_free_bytes"] >= 1024 * MIB
          and min(row["prepare_s"], row["build_s"], row["peak_bytes"]) > 0
          and row["prepare_s"] + row["build_s"] + elapsed / 1e9 <= row["wall_s"]
          <= p["wall_s"] <= 1802, "resource guard or elapsed time")


def validate(data):
    check(data["protocol"] == sha(PROTOCOL) and data["control"] == sha(PRIOR)
          and valid_sha(data["driver"]) and valid_sha(data["worker"]), "study identity")
    prior = check_discovery(read(PRIOR))
    end = None
    receipts = set()
    for n, row in zip(TRIALS, data["trials"], strict=True):
        check_trial(n, row, prior)
        p = row["process"]
        start = datetime.fromisoformat(p["started"])
        check(start.utcoffset() == timedelta() and (end is None or start >= end), "trial overlap")
        end = start + timedelta(seconds=p["wall_s"])
        check(row["full"] == data["trials"][0]["full"], "shelf count drift")
        for k in METHODS:
            digest = row[k]["samples_sha256"]
            check(digest not in receipts, "reused clocks")
            receipts.add(digest)
    return prior


def decision(rows):
    changes = []
    for row in rows:
        a, b = (row[k] for k in METHODS)
        left = [a["total_ns"], *a["block_ns"]]
        right = [b["total_ns"], *b["block_ns"]]
        changes.append([Fraction(y - x, x) for x, y in zip(left, right, strict=True)])
    wins = sum(t <= Fraction(-15, 100) and p95 <= Fraction(-1, 10) for t, _, p95, _ in changes)
    centers = list(map(median, zip(*changes, strict=True)))
    return wins, list(map(float, centers)), wins >= 3 and centers[-1] <= Fraction(1, 10)


def render(data):
    prior = validate(data)
    rows = data["trials"]
    wins, changes, passed = decision(rows)
    yield "# OTTO · share the prefix across clicks, carts and orders"
    yield ""
    yield ("**Share the prefix for this workload.**" if passed else "**The timing rule did not pass.**")
    yield (f'Generation time changed by {changes[0]:+.1%}, block p95 by {changes[2]:+.1%} '
           f'and p99 by {changes[3]:+.1%} (median paired percentages). '
           f'{wins}/4 runs met both the total time and p95 targets.')
    yield ""
    yield (f'All {rows[0]["positions"]:,} positions per replay matched across three lists for '
           f'{prior["sessions"]:,} sessions. Weighted Recall@20 stayed at '
           f'{prior["weighted_recall20"]["next"]:.6f}. The history and successor list already '
           f'filled all 20 slots in {rows[0]["full"]:,} sessions ({rows[0]["full"]/prior["sessions"]:.2%}).')
    yield ""
    yield ("Each pair shares one index. The control deduplicates successors for each action. "
           "The candidate adds them once, then fills any remaining slots from action popularity. "
           "Both look up the last product once. These measurements include all three output copies.")
    yield ""
    yield "| Pair | Method | Generation s ↓ | Sessions/s ↑ | Block p50 / p95 / p99 ms ↓ |"
    yield "|---|---|---:|---:|---:|"
    for row in rows:
        for k in METHODS:
            cost = row[k]
            latency = " / ".join(f"{v/1e6:.3f}" for v in cost["block_ns"])
            elapsed = cost["total_ns"] / 1e9
            yield (f'| {row["trial"]} | {k} | {elapsed:.3f} | {row["sessions"]/elapsed:,.0f} '
                   f'| {latency} |')
    yield ""
    yield ("One thread per process. First method alternated across blocks and processes. "
           "The last block contains 1,475 sessions; all others contain 4,096. "
           "Wall time starts after archive verification and includes preparation and checks. "
           "RSS includes both methods. The group sample also includes the Python driver.")
    yield ""
    yield "| Pair | First block starts with | Prepare s | Index s | Wall s | Worker MiB | Group sample MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for i, r in enumerate(rows):
        yield (f'| {i+1} | {METHODS[i%2]} | {r["prepare_s"]:.2f} | {r["build_s"]:.2f} | '
               f'{r["wall_s"]:.2f} | {r["peak_bytes"]/MIB:,.1f} | {r["process"]["sampled_group_bytes"]/MIB:,.1f} |')
    yield ""
    yield ("[Protocol](shared.md) · [Measurements](shared.json) · "
           "[Quality comparison](successors-scores.md) · [Reproduction](README.md)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--worker", type=resolve, default="target/release/examples/atlas_successors")
    args = cli.parse_args()
    result = collect(args.atlas, args.worker, args.collect) if args.collect else read(args.input or HERE / "shared.json")
    text = "\n".join(render(result)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "shared-scores.md").read_text(encoding="utf-8"), "shared report drift")
        print("Verified four paired OTTO replays, all action counts and the generation timing rule")
