"""Run the OTTO comparison under a memory guard or check its aggregate offline."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from evidence import check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns

WEIGHTS = {"clicks": .1, "carts": .3, "orders": .6}
REFERENCE = HERE / "fill.json"
PROTOCOL = HERE / "successors.md"


def collect(atlas, worker, folder):
    folder.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(folder).free > 1152 * MIB, "insufficient headroom")
    identity = dict(protocol=sha(PROTOCOL), control=sha(REFERENCE), worker=sha(worker))
    command = [sys.executable, "-B", HERE / "session.py", atlas, worker]
    process = run(command, folder, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                  timeout_s=1800, rss_mib=4608, reserve_mib=1024)
    write(folder / "process.json", process)
    check(process["exit"] == 0 and not process["stop"], str(process))
    check(sha(worker) == identity["worker"], "worker changed during replay")
    data = dict(**identity, process=process, result=read(folder / "stdout"))
    validate(data)
    write(folder / "successors.json", data)
    return data


def validate(data):
    check(data["protocol"] == sha(PROTOCOL) and data["control"] == sha(REFERENCE)
          and valid_sha(data["worker"]), "study identity")
    result, baseline = data["result"], read(REFERENCE)
    check(all(result[k] == baseline[k] for k in ("sha256", "events", "sessions", "fit_events",
                                                  "equal_time_boundaries", "blocks")), "split changed")
    rows = result["per_type"]
    check(rows.keys() == WEIGHTS.keys(), "action coverage")
    for action, row in rows.items():
        prior = baseline["per_type"][action]
        check(all(type(v) is int and v >= 0 for v in row.values())
              and all(row[k] == v for k, v in prior.items() if k != "fill_repeat_hits"),
              f"{action}: baseline changed")
        new = row["targets"] - row["repeats"]
        before, after = row["fill_new_hits"], row["next_new_hits"]
        check(row["repeat_losses"] == 0 and prior["fill_repeat_hits"] == row["recent_hits"]
              and row["next_hits"] == row["recent_hits"] + after <= row["targets"]
              and before + row["gained"] == after + row["lost"] <= new
              and row["lost"] <= before and row["gained"] <= after, f"{action}: paired hits")
    scores = result["weighted_recall20"]
    generation = 0
    for method in ("fill", "next"):
        expected = sum(w * rows[k][method + "_hits"] / rows[k]["targets"] for k, w in WEIGHTS.items())
        check(math.isclose(scores[method], expected, rel_tol=1e-14), "weighted recall")
        cost = result[method]
        p50, p95, p99 = cost["block_ns"]
        check(0 < p50 <= p95 <= p99
              and minimum_elapsed_ns(result["blocks"], cost["block_ns"]) <= cost["total_ns"]
              and math.isclose(cost["sessions_s"], result["sessions"] * 1e9 / cost["total_ns"],
                               rel_tol=1e-14), "generation clock")
        generation += cost["total_ns"] * 1e-9
    audit = result["audit"]
    check(489 <= audit["sources_checked"] <= 549
          and 0 < audit["links"] <= min(40_000_000, audit["transitions"])
          and audit["transitions"] <= result["fit_events"] - result["sessions"]
          and result["index_bytes"] == 4 * (2_000_001 + audit["links"])
          and result["index_bytes"] <= result["fit_budget_bytes"] <= 1 << 30, "index audit")
    p = data["process"]
    check(p["exit"] == 0 and p["stop"] is None and p["samples"] > 0
          and 0 < p["sampled_group_bytes"] < 4608 * MIB
          and p["minimum_free_bytes"] >= 1024 * MIB and result["peak_bytes"] > 0
          and min(result["prepare_s"], result["build_s"]) > 0
          and result["prepare_s"] + result["build_s"] + generation <= result["wall_s"]
          <= p["wall_s"] < math.inf, "resources or elapsed time")
    return result


def render(data):
    result = validate(data)
    scores = result["weighted_recall20"]
    yield "# OTTO · fill open slots with likely next products"
    yield ""
    decision = "improved" if scores["next"] > scores["fill"] else "did not improve"
    kept = sum(r["recent_hits"] for r in result["per_type"].values())
    yield (f'The successor list **{decision} weighted Recall@20** '
           f'({scores["fill"]:.6f} → {scores["next"]:.6f}). Both methods kept all '
           f'{kept:,} recent-item hits. This replay uses known targets and a session-local cutoff.')
    yield ""
    yield ("Keep the newest 20 distinct products. Fill empty slots from global popularity "
           "for the action (control), or first try the most frequent next products after the "
           "last item. A new product is one the shopper has not seen in this session. "
           "Gains and losses count individual held-out targets.")
    yield ""
    yield "| Action | Repeat hits / repeats | New targets | New hits: control → next | Gained | Lost | Recall@20 ↑ |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for action in WEIGHTS:
        r = result["per_type"][action]
        n = r["targets"]
        yield (f'| {action} | {r["recent_hits"]:,} / {r["repeats"]:,} | {n - r["repeats"]:,} '
               f'| {r["fill_new_hits"]:,} → {r["next_new_hits"]:,} | {r["gained"]:,} | {r["lost"]:,} '
               f'| {r["fill_hits"]/n:.6f} → {r["next_hits"]/n:.6f} |')
    yield ""
    audit = result["audit"]
    yield (f'The index retained {audit["links"]:,} links from {audit["transitions"]:,} changes '
           f'in {result["fit_events"]:,} prefix events. Independent counts matched the full rankings '
           f'through rank 20 for {audit["sources_checked"]:,} sources. Both scored lists passed '
           f'the ordering check in every one of the {result["sessions"]:,} sessions.')
    yield ""
    yield "## Time and memory"
    yield ""
    yield (f'Common input and popularity preparation took {result["prepare_s"]:.2f} s. '
           f'The index added {result["build_s"]:.2f} s and {result["index_bytes"]/MIB:.2f} MiB '
           f'of retained buffers. Its fit budget was {result["fit_budget_bytes"]/MIB:.2f} MiB.')
    yield ""
    yield "| Three lists per session | Sessions/s ↑ | Block p50 / p95 / p99 ms ↓ |"
    yield "|---|---:|---:|"
    for method, name in (("fill", "Popularity fill"), ("next", "Successors, then popularity")):
        cost = result[method]
        times = " / ".join(f"{x/1e6:.3f}" for x in cost["block_ns"])
        yield f'| {name} | {cost["sessions_s"]:,.0f} | {times} |'
    yield ""
    yield (f'One process, one thread, alternating order by block of 4,096. The last block is short. '
           f'Wall after archive verification: {result["wall_s"]:.2f} s. Whole-worker peak: '
           f'{result["peak_bytes"]/MIB:,.2f} MiB including both methods, histories and checks. '
           f'Highest driver + worker sample: {data["process"]["sampled_group_bytes"]/MIB:,.2f} MiB. '
           "This single replay measures costs under shared load.")
    yield ""
    yield "[Protocol](successors.md) · [Aggregate evidence](successors.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve, help="new private directory")
    mode.add_argument("--input", type=resolve, help="preview another aggregate")
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--worker", type=resolve, default="target/release/examples/atlas_successors")
    args = cli.parse_args()
    if args.collect:
        data = collect(args.atlas, args.worker, args.collect)
    else:
        data = read(args.input or HERE / "successors.json")
    text = "\n".join(render(data)) + "\n"
    if args.collect:
        with (args.collect / "successors-scores.md").open("x", encoding="utf-8") as out:
            out.write(text)
    elif args.input:
        print(text, end="")
    else:
        check(text == (HERE / "successors-scores.md").read_text(encoding="utf-8"), "report drift")
        print("Verified both OTTO lists on 12,899,779 sessions and the successor index audit")
