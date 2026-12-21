"""Compare the native online classifier's CSR and dense layouts on the same HIGGS handoff."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import signal
from statistics import median
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive
from evidence import check, read, sha, valid_sha

PROTOCOL = HERE / "layout.md"
MEMORY = HERE / "memory.json"
BASE = HERE / "results.json"
METHODS = ("csr", "dense")
TIMES = {"fit_s": 1., "infer_s": .01, "wall_s": 1.}
METRICS = ("roc_auc", "accuracy", "logloss")
SPLIT = [10_000_000, 500_000, 500_000]
LABELS = "e06774bf56e7d6c0f0a2707937fe12e8108567c724328163ba0dbdaafab95fcf"
PUBLISHED = "97cd46339845a830a0aaadab51a5fd21edc249eec19fbbcb1348339ed9c3c57b"


def stage_input(args):
    # stdout is the supervisor's anonymous file. Exit before starting any fit.
    from evaluate import decode, stage

    blocks, source, pandas = decode(args.atlas)
    positives, test = stage(blocks, sys.stdout.buffer)
    sys.stdout.buffer.flush()
    with (args.prepare / "test.y").open("xb") as out:
        test.astype("<f4").tofile(out)
    write(args.prepare / "input.json", dict(source=source, pandas=pandas, positives=positives))


def schedule():
    yield 0, "reference"
    for i in range(4):
        for key in METHODS[::(-1 if i % 2 else 1)]:
            yield i + 1, key


def trial(root, command, scratch, labels, index, key):
    import numpy as np
    from evaluate import verify

    folder = root / f"{index}-{key}"
    folder.mkdir()
    weights = folder / "weights.bin"
    if index:
        command.extend(["--layout", key, weights])
    scratch.seek(0)
    start = perf_counter()
    raw = subprocess.check_output(command, stdin=scratch, timeout=420)
    wall = perf_counter() - start
    check(scratch.tell() == 1_276_000_000, "incomplete handoff")
    scores = folder / "probabilities.bin"
    length = len(labels) * 4
    with scores.open("xb") as out:
        out.write(raw[:length])
    stats = dict(wall_s=wall, **json.loads(raw[length:]))
    write(folder / "worker.json", stats)
    metrics = verify(labels, np.frombuffer(raw, "<f4", count=len(labels)).astype("float64"))
    result = dict(pair=index, method=key, **stats, predictions_sha256=sha(scores), metrics=metrics)
    if index:
        check(weights.stat().st_size == 994 * 4 and np.isfinite(np.fromfile(weights, "<f4")).all(),
              "weight export")
        result["parameters_sha256"] = sha(weights)
    write(folder / "result.json", result)
    return result


def measure(args):
    import numpy as np

    root = args.measure

    def pins():
        return dict(protocol=sha(PROTOCOL), baseline=sha(BASE), handoff=sha(MEMORY),
                    decoder=sha(HERE / "evaluate.py"), reference=sha(args.reference), worker=sha(args.worker))

    data = dict(pins=pins(), system=[platform.system(), platform.machine()], python=platform.python_version(),
                packages={p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn")}, trials=[])
    with TemporaryFile(dir=root, buffering=0) as scratch:
        subprocess.run([sys.executable, "-B", __file__, "--prepare", root, "--atlas", args.atlas],
                       stdout=scratch, check=True, timeout=900)
        scratch.seek(0)
        digest = hashlib.file_digest(scratch, "sha256").hexdigest()
        data["input"] = dict(**read(root / "input.json"), decoded=digest, labels_sha256=sha(root / "test.y"))
        check_input(data)
        labels = np.fromfile(root / "test.y", "<f4")
        check(len(labels) == SPLIT[-1] and labels.sum() == data["input"]["positives"][-1], "test labels")
        for index, key in schedule():
            row = trial(root, [args.worker if index else args.reference], scratch, labels, index, key)
            data["trials"].append(row)
            check(pins() == data["pins"], "worker or input drift")
            check_trial(row, data["trials"])
            print(index, key, f'{row["peak_rss_bytes"]/MIB:.2f} MiB', flush=True)
        scratch.seek(0)
        check(hashlib.file_digest(scratch, "sha256").hexdigest() == digest, "handoff changed")
    write(root / "pairs.json", data)


def collect(args):
    check(__debug__ and not any(k.startswith("Malloc") for k in os.environ), "enable checks, standard allocator")
    root = args.collect
    root.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(root).free > 3072*MIB, "insufficient headroom")
    cmd = [sys.executable, "-B", __file__, "--measure", root, "--atlas", args.atlas,
           "--worker", args.worker, "--reference", args.reference]
    proc = run(cmd, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
               timeout_s=5400, rss_mib=4608, reserve_mib=1024)
    write(root / "process.json", proc)
    check(proc["exit"] == 0 and proc["stop"] is None, str(proc))
    data = dict(process=proc, **read(root / "pairs.json"))
    validate(data)
    write(root / "layout.json", data)
    return data


def check_input(data):
    memory = read(MEMORY)
    ref = memory["pilot"]
    pins = data["pins"]
    check(pins.keys() == {"baseline", "handoff", "protocol", "decoder", "reference", "worker"}
          and pins["protocol"] == sha(PROTOCOL) and pins["baseline"] == sha(BASE) and pins["handoff"] == sha(MEMORY)
          and pins["decoder"] == memory["drivers"]["evaluate.py"] and all(map(valid_sha, pins.values()))
          and pins["worker"] != pins["reference"], "pilot identity")
    check(data["system"] == [ref["platform"], ref["arch"]] and data["python"] == ref["python"]
          and data["packages"] == {**{p: ref[p] for p in ("numpy", "scipy", "pandas")}, "scikit-learn": ref["sklearn"]}
          and ref["rows"] == SPLIT and data["input"] == dict(
              source=ref["sha256"], pandas=ref["pandas"], positives=ref["positives"],
              decoded=memory["decode"]["decoded_sha256"], labels_sha256=LABELS), "environment or decoded input")


def check_trial(row, trials):
    fields = {"pair", "method", "peak_rss_bytes", *TIMES, "metrics", "predictions_sha256"}
    if row["pair"]:
        fields.update(("parameters_sha256", "online_loss", "validation_loss"))
        check(valid_sha(row["parameters_sha256"]) and positive(row["online_loss"]) and positive(row["validation_loss"])
              and all(row[k] == trials[1][k] for k in ("parameters_sha256", "online_loss", "validation_loss")),
              "training drift")
    check(row.keys() == fields and type(row["pair"]) is int
          and type(row["peak_rss_bytes"]) is int and 0 < row["peak_rss_bytes"] < 4608*MIB
          and all(positive(row[k]) for k in TIMES) and row["fit_s"] + row["infer_s"] <= row["wall_s"] <= 421,
          "trial clocks or RSS")
    scores = row["metrics"]
    old = read(BASE)["engines"]["tabrivet"]
    check(valid_sha(row["predictions_sha256"]) and row["predictions_sha256"] == trials[0]["predictions_sha256"]
          and scores.keys() == set(METRICS) and scores == trials[0]["metrics"]
          and scores["accuracy"] * SPLIT[-1] == 348_594 and all(abs(old[k] - scores[k]) <= 1e-12 for k in METRICS),
          "pilot output drift")


def validate(data, *, published=False):
    check(data.keys() == {"process", "pins", "packages", "system", "python", "input", "trials"}
          and isinstance(data["trials"], list) and len(data["trials"]) == 9, "study fields")
    check_input(data)
    if published:
        manifest = read(HERE.parent / "bench_atlas/cycles/003.json")["manifest"]
        check(data["pins"]["reference"] == manifest["workers"]["atlas_higgs"]
              and data["pins"]["worker"] == "5e720b4dee105e312d2e6a54685fe32e3e35ab3ccc01f4903d9a9b6c988519f5",
              "pilot releases")
    elapsed, seen = 0., set()
    for row, expected in zip(data["trials"], schedule(), strict=True):
        check((row["pair"], row["method"]) == expected, "layout order")
        check_trial(row, data["trials"])
        stamp = fingerprint([row[k] for k in TIMES])
        check(stamp not in seen, "repeated worker clocks")
        seen.add(stamp)
        elapsed += row["wall_s"]
    p = data["process"]
    check(p.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(p[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and p["exit"] == 0 and p["stop"] is None and p["samples"] > 0
          and positive(p["wall_s"]) and elapsed <= p["wall_s"] <= 5402
          and p["minimum_free_bytes"] >= 1024*MIB and 0 < p["sampled_group_bytes"] < 4608*MIB, "guard")


def decision(trials):
    by_method = [[r for r in trials if r["method"] == method] for method in METHODS]

    def compare(key):
        a, b = [[r[key] for r in group] for group in by_method]
        return median(a), [x-y for x, y in zip(a, b, strict=True)]

    base, savings = compare("peak_rss_bytes")
    wins = sum(v > 0 for v in savings)
    peak_ok = wins >= 3 and median(savings) >= max(700*MIB, .30*base)
    slower = []
    for key, allowance in TIMES.items():
        old, diff = compare(key)
        if -median(diff) > max(.10*old, allowance):
            slower.append(key)
    return wins, median(savings), slower, peak_ok and not slower


def report(data, *, published=False):
    validate(data, published=published)
    trials = data["trials"]
    wins, saved, slower, ok = decision(trials)
    yield "# HIGGS · dense and CSR inputs to the online classifier"
    yield ""
    yield ("**Dense met the pilot adoption rule.**" if ok else "**Dense missed the pilot adoption rule.**")
    base = median(r["peak_rss_bytes"] for r in trials if r["method"] == "csr")
    yield (f"Worker RSS was lower in {wins}/4 pairs. Median paired saving: {saved/MIB:,.2f} MiB "
           f"({saved/base:.1%} of the CSR median). "
           f"Clocks exceeding both slowdown limits: {', '.join(slower) if slower else 'none'}.")
    yield ""
    yield "| Layout | Worker peak MiB | Fit s | Inference ms | Whole process s |"
    yield "|---|---:|---:|---:|---:|"
    for name in METHODS:
        runs = [r for r in trials if r["method"] == name]

        def cell(key, scale):
            v = [r[key]*scale for r in runs]
            return f"{median(v):,.3f} ({min(v):,.3f}–{max(v):,.3f})"

        yield (f'| {name.upper() if name == "csr" else "Dense"} | {cell("peak_rss_bytes", 1/MIB)} | '
               f'{cell("fit_s", 1)} | {cell("infer_s", 1000)} | {cell("wall_s", 1)} |')
    yield ""
    yield ("Medians (ranges) over four fresh processes per layout. Each fits one shuffled epoch "
           "on 10 million rows, validates on 500,000 and scores 500,000 in one probability call. "
           "Whole-process wall includes the binary handoff, matrix construction and output. "
           "The input file is decoded once outside those clocks.")
    yield ""
    yield "| Pair | First | Worker MiB · CSR → dense | Fit s · CSR → dense | Inference ms · CSR → dense |"
    yield "|---|---|---:|---:|---:|"
    for i in range(1, 5):
        pair = {r["method"]: r for r in trials if r["pair"] == i}
        values = [" → ".join(f"{pair[k][field]*scale:,.3f}" for k in METHODS)
                  for field, scale in (("peak_rss_bytes", 1/MIB), ("fit_s", 1), ("infer_s", 1000))]
        yield f'| {i} | {next(iter(pair))} | {" | ".join(values)} |'
    yield ""
    scores = trials[0]["metrics"]
    reference = "retained pass 003 worker" if published else "reference worker"
    yield (f'The eight fits matched all 994 parameters and both losses. Every export matched the '
           f'{reference} byte for byte. ROC-AUC {scores["roc_auc"]:.9f}, '
           f'accuracy {scores["accuracy"]:.6f} (348,594 correct), log loss {scores["logloss"]:.9f}.')
    yield ""
    p = data["process"]
    yield (f'The replay took {p["wall_s"]:.2f} s including decoding, the reference and all eight fits. '
           f'The largest group sample was {p["sampled_group_bytes"]/MIB:,.2f} MiB including the '
           'driver, separate from the worker high-water marks. This measures only the native '
           'pilot worker. XGBoost and sklearn still prepare their own matrices in a full pass.')
    yield ""
    yield "[Protocol](layout.md) · [Measurements](layout.json) · [Reproduction](README.md#compare-pilot-layouts)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("prepare", "measure", "collect", "input"):
        mode.add_argument("--" + action, type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--reference", type=resolve)
    cli.add_argument("--worker", type=resolve)
    args = cli.parse_args()
    if (args.measure or args.collect) and not (args.worker and args.reference):
        cli.error("supply both --worker and --reference")
    if args.prepare:
        stage_input(args)
    elif args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        payload = collect(args) if args.collect else read(args.input or HERE / "layout.json")
        archived = not (args.collect or args.input)
        text = "\n".join(report(payload, published=archived)) + "\n"
        if archived:
            check(sha(HERE / "layout.json") == PUBLISHED, "published layout measurements changed")
            check(text == (HERE / "layout-scores.md").read_text(encoding="utf-8"), "layout report drift")
            print("Verified four HIGGS layout pairs and reference pilot")
        else:
            print(text, end="")
