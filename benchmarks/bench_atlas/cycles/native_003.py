"""Replay pass 003's two native training and two batch serving flags."""
import argparse
from importlib.metadata import version
from math import fsum
import os
from pathlib import Path
import platform
import shutil
import signal
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive
from evidence import SEEDS, check, read, sha, valid_sha
from fit_pairs import alternating, binaries, costs, dense_trial, verify_dense
from pair_recovery import check_resume, recover
from report import METRICS, NAMES

PROTOCOL = HERE / "native-003.md"
STUDY = HERE.parent / "results.json"
BUILDS = ("7ed8b30", "c52ed6f")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn")
# Pass 003 split metadata, including schema and ordered IDs, excluding preparation time.
SPLITS = {
    "santander": "ad51f62499a4db1bc1bff1a235bba5e2bac0b1c24938888a1abca289f7b17e32",
    "ieee": "12339b7e0f11bfe2246e412accb45abfc98aef452ad29ef68fabfc3de41a9eb6",
    "esc3": "1802dcad6b0b6b327d69e7f1c48e124904d49e133a10bd534e61bb2128160200",
    "housing": "47643f1bb2bfc08f2a0108e2f52501948788f991213ce58e49f4b3476d42abea",
}
HOUSING = "990e11a2703bcdb4f6a236a87ba394a1f2cea1c1efc131912d795fb808994f41"
TABLES = ("santander", "ieee")
RECOVERY = "1c59eb159ff078e2d6d5d5a204578f0a9a81358c3cb67da7bbb6e6711e4a8fd9"


def references():
    main = read(STUDY)["main"]
    refs = {}
    for name in SPLITS:
        engine = "ramps" if name == "housing" else "native"
        rows = [r for r in main[name]["runs"] if r["engine"] == engine]
        check([r["seed"] for r in rows] == (SEEDS if name == "housing" else [42]), "seed order")
        for row in rows:
            refs[f'{name}-{row["seed"]}'] = main[name], row
    return refs


def check_inputs(root, refs, names=SPLITS):
    from splits import digest

    for name in names:
        path = root / name
        task = refs[name + "-42"][0]
        info = read(path / "split.json")
        check(positive(info.pop("preparation_s")) and fingerprint(info) == SPLITS[name]
              and info["partitions"] == task["partitions"], "source, split or schema drift")
        for key, part in task["partitions"].items():
            check(digest(path / (key + ".csv")) == part["csv_sha256"]
                  and digest(path / (key + ".y")) == task["input"]["hashes"][key + ".y"], "CSV or label drift")


def check_stop(proc):
    check(proc.keys() == {"exit", "stop", "samples", "wall_s", "sampled_group_bytes", "minimum_free_bytes"}
          and proc["stop"] == "host pressure" and type(proc["exit"]) is int and proc["exit"] != 0
          and positive(proc["wall_s"]) and proc["wall_s"] <= 5402
          and type(proc["samples"]) is int and proc["samples"] > 0
          and type(proc["sampled_group_bytes"]) is int and 0 < proc["sampled_group_bytes"] < 4608*MIB
          and type(proc["minimum_free_bytes"]) is int and proc["minimum_free_bytes"] >= 1024*MIB,
          "expected a pressure stop")


def recover_tables(source, root, refs):
    """Use only complete source exports from a stopped preparation. Never reuse a fit."""
    records = {"process.json", "stdout", "stderr"}
    check({p.name for p in source.iterdir()} == records.union(TABLES)
          and all((source / k).is_file() and not (source / k).is_symlink() for k in records),
          "unexpected prior work")
    proc = read(source / "process.json")
    check_stop(proc)
    files = {"split.json", "native-42.yaml", *(part + ext for part in ("fit", "valid", "test")
                                               for ext in (".csv", ".y"))}
    for name in TABLES:
        path = source / name
        check(path.is_dir() and not path.is_symlink() and {p.name for p in path.iterdir()} == files
              and all(p.is_file() and not p.is_symlink() for p in path.iterdir())
              and sha(path / "native-42.yaml") == refs[name + "-42"][1]["fit"]["recipe_sha256"],
              "expected two complete preparations and no fits")
    check_inputs(source, refs, TABLES)
    for name in TABLES:
        target = root / name
        target.mkdir()
        # Copy into new inodes. Regenerate the recipe from the checked schema below.
        for key in sorted(files - {"native-42.yaml"}):
            shutil.copyfile(source / name / key, target / key)
    check_inputs(root, refs, TABLES)
    return dict(process=proc, splits={name: sha(root / name / "split.json") for name in TABLES})


def check_workers(workers):
    current = read(HERE / "003.json")["manifest"]
    check(current["revision"].startswith(BUILDS[1])
          and workers[BUILDS[0]] == read(HERE / "bike.json")["workers"][BUILDS[0]]
          and workers[BUILDS[1]] == [current["workers"][k] for k in ("cli", "atlas_native")],
          "wrong release workers")


def measure(args):
    from collect import write as write_recipe
    from splits import recipe
    from study import prepare_task

    root = args.measure
    builds = dict(zip(BUILDS, (args.original, args.current), strict=True))
    workers = binaries(builds)
    check(len(set(sum(workers.values(), []))) == 4, "need independent releases")
    refs = references()
    recovery, pairs, curves = {}, [], {}
    plan = list(alternating(BUILDS, refs, 6))
    if args.recover_tables:
        recovery["recovered"] = recover_tables(args.recover_tables, root, refs)
    if args.recover_pairs:
        check_workers(workers)
        check_stop(read(args.recover_pairs / "process.json"))
        prepared = recovery.get("recovered", {}).get("splits", {})
        pairs, curves, recovery["resumed"] = recover(args.recover_pairs, args.reviewed, root, refs, plan, prepared)
        check_stop(recovery["resumed"]["process"])
    for name in SPLITS:
        if args.recover_pairs or (name in TABLES and args.recover_tables):
            info = read(root / name / "split.json")
        else:
            info = prepare_task(name, args.atlas, args.data, root / name)
        for task, row in refs.values():
            if task["id"] == name:
                path = root / name / f'{row["engine"]}-{row["seed"]}.yaml'
                write_recipe(path, recipe(info, row["seed"], row["engine"] == "ramps"))
                check(sha(path) == row["fit"]["recipe_sha256"], "recipe changed")
    check_inputs(root, refs)
    for block, tag, order in plan[len(pairs):]:
        task, row = refs[tag]
        pair = {}
        for key in order:
            dest = root / f"{block}-{tag}-{key}"
            config = f'{row["engine"]}-{row["seed"]}'
            pair[key], curve = dense_trial(root / task["id"], dest, config, builds[key], task, row)
            check(curves.setdefault(tag, curve) == curve, "validation curve drift")
        pairs.append(dict(block=block, tag=tag, pair=pair))
        print(block, tag, "verified", flush=True)
    check_inputs(root, refs)
    check(workers == binaries(builds), "worker changed")
    write(root / "pairs.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), workers=workers,
                                    python=platform.python_version(), packages={k: version(k) for k in PACKAGES},
                                    splits=SPLITS, curves=curves, pairs=pairs, **recovery))


def collect(args):
    check(not any(k.startswith("Malloc") for k in os.environ), "use the standard allocator")
    root = args.collect
    root.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(root).free > 4096*MIB, "insufficient headroom")
    cmd = [sys.executable, "-B", Path(__file__), "--measure", root, "--atlas", args.atlas,
           "--data", args.data or args.atlas / "data", "--original", args.original, "--current", args.current]
    if args.recover_tables:
        cmd.extend(["--recover-tables", args.recover_tables])
    if args.recover_pairs:
        cmd.extend(["--recover-pairs", args.recover_pairs, "--reviewed", args.reviewed])
    proc = run(cmd, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
               timeout_s=5400, rss_mib=4608, reserve_mib=1024)
    write(root / "process.json", proc)
    check(proc["exit"] == 0 and proc["stop"] is None, str(proc))
    data = dict(process=proc, **read(root / "pairs.json"))
    validate(data)
    write(root / "native-003.json", data)
    return data


def validate(data, *, published=False):
    runtime = read(HERE / "002.json")["manifest"]
    fields = {"protocol", "study", "workers", "python", "packages", "splits", "curves", "pairs", "process"}
    if "recovered" in data:
        fields.add("recovered")
        prior = data["recovered"]
        check(prior.keys() == {"process", "splits"} and set(prior["splits"]) == set(TABLES)
              and all(map(valid_sha, prior["splits"].values())), "recovered inputs")
        check_stop(prior["process"])
    if "resumed" in data:
        fields.add("resumed")
    check(data.keys() == fields
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY) and data["splits"] == SPLITS
          and data["python"] == runtime["python"] and data["packages"] == {k: runtime["packages"][k] for k in PACKAGES},
          "protocol, inputs or environment changed")
    refs = references()
    plan = list(alternating(BUILDS, refs, 6))
    verify_dense(data, BUILDS, plan, refs)
    check(fingerprint({k: v for k, v in data["curves"].items() if k.startswith("housing-")}) == HOUSING,
          "archived Housing losses changed")
    if published or "resumed" in data:
        check_workers(data["workers"])
    if published:
        check(fingerprint({k: data[k] for k in ("recovered", "resumed") if k in data}) == RECOVERY,
              "changed stops or retained pairs")
    start = 0
    if "resumed" in data:
        note = data["resumed"]
        check_stop(note["process"])
        check_resume(note, data["pairs"], plan, data["curves"], data.get("recovered", {}).get("splits", {}))
        start = note["pairs"]
    wall = fsum(r["wall_s"] + r["serve_s"] for p in data["pairs"][start:] for r in p["pair"].values())
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "samples", "wall_s", "sampled_group_bytes", "minimum_free_bytes"}
          and type(proc["exit"]) is int and proc["exit"] == 0 and proc["stop"] is None
          and all(type(proc[k]) is int and proc[k] > 0 for k in ("samples", "sampled_group_bytes", "minimum_free_bytes"))
          and wall <= proc["wall_s"] <= 5402 and proc["sampled_group_bytes"] < 4608*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "process limits or wall time")


def decision(pairs, name):
    fit = name in ("santander", "ieee")

    def value(row):
        return row["wall_s"] if fit else row["serving"]["batch_ns"][1]

    def crosses(a, b):
        return 4 * (b - a) >= a and b - a >= (1 if fit else 10000)

    samples, centers = {}, []
    orders = dict.fromkeys(BUILDS, 0)
    for seed in SEEDS if name == "housing" else [42]:
        trials = [p["pair"] for p in pairs if p["tag"] == f"{name}-{seed}"]
        samples[seed] = [[t[k] for t in trials] for k in BUILDS]
        centers.append([median(map(value, runs)) for runs in samples[seed]])
        for trial in trials:
            orders[next(iter(trial))] += int(crosses(*(value(trial[k]) for k in BUILDS)))
    center = list(map(median, zip(*centers)))
    hits = sum(crosses(a, b) for a, b in centers)
    n = len(centers)
    found = crosses(*center) and 2*hits > n and 2*min(orders.values()) > 3*n
    return found, center, hits, orders, samples


def render(data):
    rows = {k: decision(data["pairs"], k) for k in SPLITS}
    yield "# Native pass 003 flags · paired results"
    yield ""
    yield (f'**{sum(v[0] for v in rows.values())} of four flags reproduced.** Original `7ed8b30` → '
           "pass 003 `c52ed6f`, six pairs per seed. Each cost must increase by at least 25% and "
           "1 s per fit or 10 µs per 64-row request. Both limits must hold on the median of seed "
           "medians and on most seeds and most pairs in each order.")
    yield ""
    yield "| Split | Cost | Median → median | Seeds | Original first | 003 first | Reproduced? |"
    yield "|---|---|---:|---:|---:|---:|---|"
    for name, (found, center, hits, orders, samples) in rows.items():
        unit, divisor = ("Fit s", 1) if name in ("santander", "ieee") else ("Batch p95 µs", 1000)
        left, right = orders.values()
        n = len(samples)
        yield (f"| {NAMES[name]} | {unit} | {center[0]/divisor:.3f} → {center[1]/divisor:.3f} | "
               f'{hits}/{n} | {left}/{3*n} | {right}/{3*n} | {"Yes" if found else "No"} |')
    yield ""
    yield ("Fit includes startup and input. The loop includes validation and checkpointing. "
           "CPU is fit child user + system time. Worker peaks are high-water marks. "
           "Fit wall includes the range in parentheses. Each serving p95 uses 512 timed singles "
           "or 128 timed batches per process.")
    main = read(STUDY)["main"]
    for name, (*_, samples) in rows.items():
        yield ""
        yield "## " + NAMES[name] + (" · ramps" if name == "housing" else "")
        yield ""
        quality = mean(group[0][0]["primary"] for group in samples.values())
        scope = "mean over three seeds" if len(samples) == 3 else "seed 42"
        yield f'{METRICS[main[name]["primary"]]}: {quality:.6f} on both releases ({scope}).'
        yield ""
        yield from costs(samples, loop=True)
        if name in ("esc3", "housing"):
            yield ""
            for seed, group in samples.items():
                limits = []
                for runs in group:
                    values = [r["serving"]["batch_ns"][1]/1000 for r in runs]
                    limits.append(f"{min(values):.3f}–{max(values):.3f}")
                yield f'* Seed {seed}, batch p95 ranges in µs: {" → ".join(limits)}.'
    yield ""
    proc = data["process"]
    if "recovered" in data:
        prior = data["recovered"]["process"]
        yield (f'Santander and IEEE-CIS used complete, reverified exports from a preparation stopped '
               f'for host pressure at {prior["wall_s"]:.2f} s ({prior["sampled_group_bytes"]/MIB:,.2f} MiB '
               'sampled group peak). This preparation is outside the replay wall and fit clocks.')
        yield ""
    if "resumed" in data:
        note = data["resumed"]
        stop = note["process"]
        item = data["pairs"][note["pairs"]]
        yield (f'Host pressure stopped the first training attempt after {stop["wall_s"]:.2f} s '
               f'({stop["sampled_group_bytes"]/MIB:,.2f} MiB sampled group peak). The first {note["pairs"]} '
               f'pairs retain their original times. For {NAMES[item["tag"].split("-")[0]]} in block '
               f'{item["block"]+1}, the first release finished and the second logged {note["epochs"]} epochs. '
               'Both ran again from the seed, back to back. The interrupted pair contributes no comparison.')
        yield ""
    label = "restarted group" if "resumed" in data else "replay"
    yield (f'Peak sampled group RSS: {proc["sampled_group_bytes"]/MIB:,.2f} MiB for the '
           f'{proc["wall_s"]:,.2f} s {label}. All 72 paired fits matched the archived checkpoints, selected '
           "models and predictions. The six validation traces matched across fresh fits (1,536 epoch "
           "checks). Housing also matched the archived trajectories. The three scale archives retain "
           "only the selected metrics. All 2,050,704 test rows and 9,288 probe rows matched across "
           "repetitions. The 46,080 request clocks cover fixed inputs on a shared host. A miss "
           "does not prove equal speed or explain why a pass ran slowly.")
    yield ""
    yield "[Protocol](native-003.md) · [Measurements](native-003.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("input", "collect", "measure"):
        mode.add_argument("--" + action, type=resolve)
    for option in ("atlas", "data", "original", "current"):
        cli.add_argument("--" + option, type=resolve)
    cli.add_argument("--recover-tables", type=resolve, help="pressure-stopped preparation with both scale tables")
    cli.add_argument("--recover-pairs", type=resolve, help="stopped before the second fit of a pair finished")
    cli.add_argument("--reviewed", help="reviewed SHA-256 inventory of the stopped replay")
    args = cli.parse_args()
    if bool(args.recover_pairs) != (args.reviewed is not None) or (args.recover_pairs and not valid_sha(args.reviewed)):
        cli.error("--recover-pairs requires --reviewed SHA256")
    if (args.recover_tables or args.recover_pairs) and not (args.collect or args.measure):
        cli.error("recovery requires a fresh collection")
    if (args.collect or args.measure) and not all((args.atlas, args.original, args.current)):
        cli.error("collection requires --atlas, --original and --current")
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        payload = collect(args) if args.collect else read(args.input or HERE / "native-003.json")
        validate(payload, published=not (args.collect or args.input))
        text = "\n".join(render(payload)) + "\n"
        if args.collect or args.input:
            print(text, end="")
        else:
            check(text == (HERE / "native-003-scores.md").read_text(encoding="utf-8"), "native replay report drift")
            print("Verified 36 native pairs, six validation traces, both orders and all four cost decisions")
