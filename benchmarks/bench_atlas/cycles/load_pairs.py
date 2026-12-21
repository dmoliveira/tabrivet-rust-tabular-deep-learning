"""Run and verify paired load and prediction calls on saved native models."""
from math import fsum
from statistics import median

from cycle import write
from cycle_clocks import fingerprint, positive
from cycle_guard import MIB
from evidence import SEEDS, check, sha
from latency import balanced_orders
from native_004 import check_call


def cases(name):
    return [f"{name}-{seed}" for seed in SEEDS]


def schedule(arms, names):
    return balanced_orders(arms, [tag for name in names for tag in cases(name)])


def check_exports(exports, refs, arms, expected):
    check(exports.keys() == refs.keys(), "incomplete test exports")
    pins = {}
    for tag, (task, ref) in refs.items():
        records = exports[tag]
        check(tuple(records) == arms and records[arms[0]] == records[arms[1]], "release disagreement")
        row = records[arms[0]]
        check(row.keys() == {"model", "answers", "served", "primary"}
              and row["model"] == ref["fit"]["content_sha256"] and row["answers"] == ref["answers_sha256"]
              and row["primary"] == ref["metrics"][task["primary"]], "saved model, export or score changed")
        pins[tag] = [row["model"], row["answers"], row["served"]]
    check(fingerprint(pins) == expected, "unexpected saved probes")


def verify_pairs(data, order):
    seen, walls = set(), []
    for trial, (block, tag, arms) in zip(data["pairs"], order, strict=True):
        check(trial.keys() == {"case", "block", "pair"} and type(trial["block"]) is int
              and (trial["block"], trial["case"], tuple(trial["pair"])) == (block, tag, arms),
              "release or model order")
        for key, row in trial["pair"].items():
            check_call(row, seen, data["exports"][tag][key]["served"], data["runtime"]["fit_cpu"])
            walls.append(row["wall_s"])
    p = data["process"]
    check(p.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and type(p["exit"]) is int and p["exit"] == 0 and p["stop"] is None
          and positive(p["wall_s"]) and fsum(walls) <= p["wall_s"] <= 902
          and all(type(p[k]) is int and p[k] > 0 for k in ("samples", "sampled_group_bytes", "minimum_free_bytes"))
          and p["sampled_group_bytes"] < 1024*MIB <= p["minimum_free_bytes"], "load replay guard")


def replay(study, root, workers, refs, models, order, expected):
    from batch_replay import command, export, summarize
    from collect import fit_worker, run

    exports, pairs = {}, []
    for tag, (task, ref) in refs.items():
        exports[tag] = {}
        for arm, exe in workers.items():
            dest = root / f"export-{tag}-{arm}"
            dest.mkdir()
            exports[tag][arm] = export(study / task["id"], dest, exe, models[tag][0], task, ref)
    check_exports(exports, refs, tuple(workers), expected)
    print(len(refs) * len(workers), "test exports verified", flush=True)
    for block, tag, arms in order:
        task, ref = refs[tag]
        pair = {}
        for key in arms:
            dest = root / f"serve-{block}-{tag}-{key}"
            dest.mkdir()
            cmd = command(workers[key], "serve", study / task["id"], models[tag][0], task, ref, dest)
            raw = fit_worker(run, *cmd)
            write(dest / "serve.json", raw)
            served = sha(dest / "serve.bin")
            check(served == exports[tag][key]["served"], "serving output changed")
            pair[key] = dict(**summarize(raw), served=served)
        pairs.append(dict(block=block, case=tag, pair=pair))
        print(block, tag, "verified", flush=True)
    return exports, pairs


def costs(pairs, name, arms):
    tags = cases(name)
    trials = [p for p in pairs if p["case"] in tags]
    a, b = arms
    wins = {arm: sum(p["pair"][b]["load_ns"] < p["pair"][a]["load_ns"] for p in trials
                     if next(iter(p["pair"])) == arm) for arm in arms}
    improved = 0
    for tag in tags:
        before, after = (median(p["pair"][arm]["load_ns"] for p in trials if p["case"] == tag)
                         for arm in arms)
        improved += after < before

    def change(value):
        left, right = [[value(p["pair"][key]) for p in trials] for key in arms]
        return median(left), median(right), median(y-x for x, y in zip(left, right, strict=True))

    return dict(first=wins, models=improved, load=change(lambda r: r["load_ns"]),
                startup=change(lambda r: r["load_ns"] + r["first_ns"]),
                rss=change(lambda r: r["peak_rss_bytes"]), wall=change(lambda r: r["wall_s"]),
                cpu=change(lambda r: sum(r["cpu_s"].values())),
                single=change(lambda r: r["single_ns"][1]), batch=change(lambda r: r["batch_ns"][1]))
