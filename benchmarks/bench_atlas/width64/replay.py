"""Check allocations and time the frozen validation requests, one process at a time."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter_ns

from build import BASE, HERE, SIDES, TOOLS, check, save, sha

TASKS = {
    "concrete": (1024, "a48ef9980736de988b265c54124436f5c8fd9d50b8387320e484ebf425e57471"),
    "cancer": (1536, "d4344db7c7144ed275aa518f1e1fd2756a5faf058dac7811ef6768a59bd3c7b6"),
    "bank": (20, "c34088f8acb097889f0acf927e29d87180be0490d6149f68e476ec5b235e7ae2"),
    "ames": (640, "b28bdd8e36f4894ceedd9f490d65803bff0c2b924caf9e84a6001b0b7d3cf4a5"),
}
CASES = (("dense", 64), ("csr", 64), ("dense", 1), ("csr", 1), ("embeddings", 64))
ENV = dict(os.environ, RAYON_NUM_THREADS="1")


def read(path):
    return json.loads(path.read_bytes())


def workers(build, meta):
    tools = {}
    for side, info in meta.items():
        check(info["protocol"] == sha(HERE / "protocol.md") and info["revision"] == BASE,
              "wrong build")
        for name in TOOLS:
            exe = build / side / "target/release/examples" / name
            check(sha(exe) == info["tools"][name], "worker drift")
            tools[side, name] = exe
    return tools


def cases():
    main = read(HERE.parent / "results.json")["main"]
    for task, (passes, predictions) in TASKS.items():
        t = main[task]
        model, = [r for r in t["runs"] if r["engine"] == "native" and r["seed"] == 42]
        rows = t["partitions"]["valid"]["rows"]
        for fmt, batch in CASES:
            expected = dict(rows=rows, format=fmt, batch=batch, csv_sha256=predictions,
                            content_sha256=model["fit"]["content_sha256"])
            yield dict(task=task, output=expected, matrix=t["input"]["hashes"]["valid.f32"],
                       passes=passes, calls=passes * ((rows + batch - 1) // batch))


def quantiles(bins, calls):
    check(sum(count for _, count in bins) == calls and all(t >= 0 and n > 0 for t, n in bins)
          and all(a[0] < b[0] for a, b in zip(bins, bins[1:])), "invalid latency histogram")
    result, seen = [], 0
    for ns, count in bins:
        seen += count
        while len(result) < 3 and 100 * seen >= (50, 95, 99)[len(result)] * calls:
            result.append(ns)
    return result


def invoke(tool, folder, case, path, clock=None):
    expected = case["output"]
    command = [tool, folder, str(expected["batch"]), expected["format"]]
    if clock:
        command.append(str(case["passes"]))
        if clock == "latency":
            command.append("--histogram")
    start = perf_counter_ns()
    raw = subprocess.check_output(command, timeout=90, env=ENV)
    wall_ns = perf_counter_ns() - start
    rec = json.loads(raw)
    save(path, dict(wall_ns=wall_ns, **rec))
    check(rec["output"] == expected, f"{path.name}: output mismatch")
    if not clock:
        events = rec["events"]
        check(events["allocations"] == events["frees"] > 0
              and events["allocated_bytes"] == events["freed_bytes"] > 0, "unbalanced allocation")
        return dict(hidden=rec["hidden_sha256"], heap=events)
    check(rec["calls"] == case["calls"], "wrong number of calls")
    if clock == "latency":
        return quantiles(rec["bins"], rec["calls"])
    check(not rec["bins"] and 0 < rec["elapsed_ns"] < wall_ns and rec["peak_rss_bytes"] > 0,
          "outer clock or RSS missing")
    return [rec["elapsed_ns"], wall_ns, rec["peak_rss_bytes"]]


def replay(build, study, output):
    meta = {side: read(build / f"{side}.json") for side in SIDES}
    paths = workers(build, meta)
    output.mkdir(parents=True)
    schedule = list(cases())
    hidden = {}
    for i, case in enumerate(schedule):
        task = case["task"]
        folder = output / task
        if not folder.exists():
            # Match the row workers' original fixture layout.
            (folder / "TabRivet-42").mkdir(parents=True)
            shutil.copyfile(study / task / "native-42/best.safetensors", folder / "TabRivet-42/best.safetensors")
            shutil.copyfile(study / task / "valid.f32", folder / "input.f32")
            check(sha(folder / "input.f32") == case["matrix"], "validation input drift")
        a, b = [invoke(paths[side, "row_alloc"], folder, case, output / f"{i}-{side}-heap.json")
                for side in SIDES]
        check(a == b and hidden.setdefault(task, a["hidden"]) == a["hidden"], "heap or hidden bits changed")
        case.update(a)
    print("40 heap, model, embedding and output checks passed", flush=True)
    for i, case in enumerate(schedule):
        for clock in ("outer", "latency"):
            pairs = []
            for n in range(7):
                pair = {}
                for side in SIDES if n == 0 or n % 2 else SIDES[::-1]:
                    file = output / f"{i}-{clock}-{n}-{side}.json"
                    pair[side] = invoke(paths[side, "row_calls"], output / case["task"], case, file, clock)
                pairs.append(pair)
            case[clock] = pairs
        print(i, case["task"], case["output"]["batch"], case["output"]["format"], "complete", flush=True)
    workers(build, meta)
    save(output / "results.json", dict(builds=meta, cases=schedule))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    replay(args.build, args.study, args.output)
