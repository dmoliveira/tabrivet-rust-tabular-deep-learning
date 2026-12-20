"""Collect the global-cutoff event replay or verify its public tables offline."""
import argparse
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import positive
from evidence import check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns

DATASETS = {"amazon": ("All Beauty", "ndcg"), "rocket": ("RetailRocket", "recall")}
METHODS = {"cosine": "Cosine", "recent": "Recent", "next": "Recent + next"}
CONTROLS = ("cosine", "recent")
PINS = ("history.md", "PROTOCOL.md", "paired.json", "amazon.json", "rocket.json")
FIELDS = ("requests", "targets", "repeat_targets", "reachable")


def collect(root, atlas, worker):
    check(__debug__, "assertions required")
    root.mkdir(mode=0o700)
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"))
    data = dict(pins={k: sha(HERE / k) for k in PINS}, python=platform.python_version(),
                worker=sha(worker), replays={})
    for task in ("fixture", *DATASETS):
        check(not pressure() and shutil.disk_usage(root).free > 1280 * MIB, "insufficient headroom")
        dest = root / task
        dest.mkdir()
        command = [sys.executable, "-B", HERE / "history_trial.py", worker]
        if task != "fixture":
            command.extend([atlas, task, dest])
        start = datetime.now(timezone.utc).isoformat()
        proc = run(command, dest, env, timeout_s=1800, rss_mib=4608, reserve_mib=1024)
        write(dest / "process.json", dict(started=start, **proc))
        check(proc["exit"] == 0 and proc["stop"] is None and sha(worker) == data["worker"], task)
        if task == "fixture":
            continue
        result = read(dest / "stdout")
        for key, row in result["costs"].items():
            check(row["clocks"] == sha(dest / (key + ".times"))
                  and row["ordered"] == sha(dest / (key + ".ranks")), "private file mismatch")
        data["replays"][task] = dict(process=read(dest / "process.json"), **result)
        print(task, result["requests"], "verified requests", flush=True)
    validate(data)
    write(root / "history.json", data)
    return data


def check_scores(scores, reference):
    check(scores.keys() == reference.keys(), "slice coverage")
    counts = {*FIELDS, *(f"{key}_{kind}" for key in METHODS for kind in ("new", "repeat")),
              *(f"{key}_{kind}_{delta}" for key in CONTROLS
                for kind in ("new", "repeat") for delta in ("gained", "lost"))}
    rates = {f"{key}_{metric}" for key in METHODS for metric in ("recall", "ndcg")}
    for name, row in scores.items():
        base = reference[name]
        check(row.keys() == counts | rates and all(row[k] == base[k] for k in FIELDS)
              and all(type(row[k]) is int and row[k] >= 0 for k in counts)
              and all(0 <= row[k] <= 1 for k in rates), "counts or score range")
        check(all(row["cosine_" + m] == base["native_" + m] for m in ("recall", "ndcg")),
              "cosine score drift")
        repeats = row["repeat_targets"]
        for key in METHODS:
            hits = row[key + "_repeat"] + row[key + "_new"]
            check(row[key + "_repeat"] <= repeats and row[key + "_new"] <= row["targets"] - repeats
                  and hits <= row["reachable"], "unreachable hit")
            effective = row[key + "_recall"] * row["requests"]
            check(hits - row["targets"] + row["requests"] - 1e-6 <= effective <= hits + 1e-6,
                  "recall incompatible with distinct targets")
        for key in CONTROLS:
            for kind, n in (("repeat", repeats), ("new", row["targets"] - repeats)):
                tag = key + "_" + kind
                gained, lost = row[tag + "_gained"], row[tag + "_lost"]
                check(lost <= row[tag] and row[tag] + gained == row["next_" + kind] + lost <= n,
                      "paired hit accounting")
        check(row["recent_repeat_lost"] == row["recent_repeat_gained"] == 0, "changed repeat hit")
        if name == "fallback":
            check(all(row["next_" + k] == row["recent_" + k] for k in ("recall", "ndcg", "new"))
                  and row["recent_new_gained"] == row["recent_new_lost"] == 0, "unknown seed")
    known, fallback, total = (scores[k] for k in ("known_seed", "fallback", "all"))
    check(all(total[k] == known[k] + fallback[k] for k in counts)
          and all(math.isclose(total[k], (known[k]*known["requests"] + fallback[k]*fallback["requests"])
                               / total["requests"], abs_tol=1e-11) for k in rates), "seed partition")


def check_costs(costs, ref, digest, seen):
    check(tuple(costs) == tuple(METHODS) and costs["cosine"]["ordered"] == digest, "methods or order")
    for key, row in costs.items():
        fields = {"build_ns", "index_bytes", "peak_bytes", "pipe_s", "clocks", "ordered",
                  "all_ns", "known_ns", "zeros"}
        if key == "cosine":
            fields.update(("csr_bytes", "distinct_pairs"))
            check(all(row[k] == ref["performance"][k] for k in ("csr_bytes", "index_bytes", "distinct_pairs")),
                  "cosine storage")
        else:
            fields.update(("fit_bytes", "transitions"))
            if key == "next":
                d = ref["data"]
                check(0 < row["transitions"] <= d["train"] + d["validation"] - d["fit_users"]
                      and (d["catalogue"] + 1)*4 < row["index_bytes"]
                      <= (d["catalogue"] + 1 + row["transitions"])*4
                      and row["index_bytes"] <= row["fit_bytes"] <= 128*MIB, "successor budget")
            else:
                check(row["index_bytes"] == row["transitions"] == row["fit_bytes"] == 0, "recent index")
        check(row.keys() == fields and type(row["zeros"]) is int and 0 <= row["zeros"] <= row["all_ns"]["n"]
              and positive(row["peak_bytes"]) and valid_sha(row["ordered"])
              and valid_sha(row["clocks"]) and row["clocks"] not in seen, "output or clock identity")
        seen.add(row["clocks"])
        for label, sample in (("all", "all_ns"), ("known_seed", "known_ns")):
            t = row[sample]
            check(t.keys() == {"n", "p50", "p95", "p99", "sum"}
                  and all(type(v) is int for v in t.values()) and t["n"] == ref["quality"][label]["requests"]
                  and 0 <= t["p50"] <= t["p95"] <= t["p99"]
                  and minimum_elapsed_ns(t["n"], [t["p50"], t["p95"], t["p99"]]) <= t["sum"],
                  "latency ranks")
        check(0 < row["known_ns"]["sum"] <= row["all_ns"]["sum"] and row["build_ns"] >= 0
              and row["build_ns"] + row["all_ns"]["sum"] <= row["pipe_s"]*1e9, "request clocks")


def validate(data):
    check(data.keys() == {"pins", "worker", "python", "replays"}
          and data["pins"] == {k: sha(HERE / k) for k in PINS} and valid_sha(data["worker"])
          and tuple(data["replays"]) == tuple(DATASETS), "protocol, release or dataset coverage")
    prior = read(HERE / "paired.json")
    seen = set()
    end = None
    for name, run in data["replays"].items():
        ref = read(HERE / (name + ".json"))
        check(run.keys() == {"process", "source", "requests", "python_bytes", "prepare_s",
                             "verify_s", "costs", "scores"}
              and run["source"] == ref["data"]["sha256"] and run["requests"] == prior[name]["requests"]
              and prior[name]["ids"] == ref["k"] * run["requests"], "archive or request count")
        check_scores(run["scores"], ref["quality"])
        check_costs(run["costs"], ref, prior[name]["ordered_ids_sha256"], seen)
        p = run["process"]
        start = datetime.fromisoformat(p["started"])
        check(p.keys() == {"started", "stop", "exit", "samples", "wall_s", "minimum_free_bytes", "sampled_group_bytes"}
              and start.utcoffset() == timedelta() and (end is None or start >= end)
              and p["exit"] == 0 and p["stop"] is None and p["samples"] > 0
              and 0 < p["sampled_group_bytes"] < 4608*MIB and p["minimum_free_bytes"] >= 1024*MIB
              and all(positive(run[k]) for k in ("prepare_s", "verify_s", "python_bytes"))
              and run["prepare_s"] + run["verify_s"] + sum(r["pipe_s"] for r in run["costs"].values())
              <= p["wall_s"] <= 1802, "resource limit, time or overlap")
        end = start + timedelta(seconds=p["wall_s"])


def improved(row, metric):
    return all(row["next_" + m] > row[c + "_" + m] for c in CONTROLS for m in (metric, "new"))


def render(data):
    validate(data)
    yield "# Across visits · recent products and likely next items"
    yield ""
    yield ("Both datasets use a global time cutoff. All methods rank before seeing the current group. "
           "A discovery improvement requires a better primary score **and** more hits on first-time "
           "products than both controls. Higher is better. These holdouts were already known.")
    for name, (label, metric) in DATASETS.items():
        run = data["replays"][name]
        row = run["scores"]["all"]
        k = read(HERE / (name + ".json"))["k"]
        decision = "discovery improved" if improved(row, metric) else "discovery rule not met"
        yield ""
        yield f'## {label} · {decision}'
        yield ""
        yield (f'Primary: {"NDCG" if metric == "ndcg" else "Recall"}@{k}. '
               f'{row["requests"]:,} groups, {row["reachable"]:,} of {row["targets"]:,} targets in the catalogue. '
               f'{run["scores"]["fallback"]["requests"]:,} groups had no known last product.')
        yield ""
        yield f"| Slice | Method | Recall@{k} | NDCG@{k} | Repeat hits / targets | New hits / targets |"
        yield "|---|---|---:|---:|---:|---:|"
        for group, title in (("all", "All"), ("transactions", "Transactions")):
            if group not in run["scores"]:
                continue
            r = run["scores"][group]
            n = r["repeat_targets"]
            for key, method in METHODS.items():
                yield (f'| {title} | {method} | {r[key+"_recall"]:.6f} | {r[key+"_ndcg"]:.6f} | '
                       f'{r[key+"_repeat"]:,} / {n:,} | {r[key+"_new"]:,} / {r["targets"]-n:,} |')
        yield ""
        yield "| Recent + next vs | Repeat gains / losses | New gains / losses |"
        yield "|---|---:|---:|"
        for key in CONTROLS:
            yield (f'| {METHODS[key]} | {row[key+"_repeat_gained"]:,} / {row[key+"_repeat_lost"]:,} | '
                   f'{row[key+"_new_gained"]:,} / {row[key+"_new_lost"]:,} |')
        yield ""
        yield "| Method | Build ms | Index MiB | All p50/95/99 µs | Known p50/95/99 µs | Total s | Zero ticks | Peak MiB |"
        yield "|---|---:|---:|---|---|---:|---:|---:|"
        for key, method in METHODS.items():
            cost = run["costs"][key]
            def times(key):
                return " / ".join(f'{cost[key][p]/1000:.3f}' for p in ("p50", "p95", "p99"))
            size = cost["index_bytes"] + cost.get("csr_bytes", 0)
            yield (f'| {method} | {cost["build_ns"]/1e6:.3f} | {size/MIB:.2f} | {times("all_ns")} | '
                   f'{times("known_ns")} | {cost["all_ns"]["sum"]/1e9:.3f} | {cost["zeros"]:,} | '
                   f'{cost["peak_bytes"]/MIB:.2f} |')
        yield ""
        yield (f'{run["costs"]["next"]["transitions"]:,} pre-test product changes. '
               f'Python preparation {run["prepare_s"]:.2f} s, verification and scoring {run["verify_s"]:.2f} s. '
               f'Python peak {run["python_bytes"]/MIB:,.1f} MiB; highest process group sample '
               f'{run["process"]["sampled_group_bytes"]/MIB:,.1f} MiB.')
    yield ""
    yield ("Recall and NDCG average over groups. Hit counts use distinct targets within each group. "
           "New means unseen by this shopper before the request. Ineligible targets still count. "
           "Transaction scores reuse the recommendations made before observing the action.")
    yield ""
    yield ("One run per method. Generation starts with the prior history available; zeros count as measured. "
           "Cosine includes the original CSR and inverted index, with median build time over five builds. "
           "The other methods reuse its popularity list. Recent builds a shelf; Recent + next also groups "
           "the training pairs and fits the index once. Index bytes exclude history, popularity and scratch. "
           "Peaks cover each Rust process. These clocks describe different work on a shared host.")
    yield ""
    yield "[Protocol](history.md) · [All slices and costs](history.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--worker", type=resolve, default="target/release/examples/atlas_events")
    args = cli.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    result = collect(args.collect, args.atlas, args.worker) if args.collect else read(args.input or HERE / "history.json")
    text = "\n".join(render(result)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "history-scores.md").read_text(encoding="utf-8"), "history report drift")
        print("Verified two cross-visit replays, all slices, paired targets and generation costs")
