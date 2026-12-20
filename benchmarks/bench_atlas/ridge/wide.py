"""Compare the scalar and four-row ridge operators, or verify an archived replay."""
import argparse
import math
from pathlib import Path
import platform
from statistics import median
import subprocess

from summary import HERE, NAMES, STUDY, TASKS, check, read, sha, valid_sha
from atlas_paths import resolve
from cycle import write
from cycle_records import fingerprint

BUILDS = ("base", "four")
FIT = Path("src/matrix/ridge/fit.rs")
SOURCES = {
    "base": "4315bb71d3ac9f3eb6bf6556779d37bb534c6d223027f074393d24fc8599f548",
    "four": "7921b5f7949f0ce9b4b330391c5a13d96be0c5390e6d27505f80232fe85b912e",
}
SYNTHETIC = {f"dense-{n}": n for n in (127, 128, 129, 256, 416, 1024)}
FIXTURES = "e438dd198671d0f277820faf0b117eccbd07efc6c358d984499d5b2b3a7285d6"
CASES = (*TASKS, *SYNTHETIC)
PRIMARY = ("ames", *(name for name, n in SYNTHETIC.items() if n >= 128))
PAIRS = 6


def order(i, j):
    return BUILDS if (i + j) % 2 == 0 else BUILDS[::-1]


def synthetic(folder, width):
    import numpy as np

    folder.mkdir()
    rng = np.random.Generator(np.random.PCG64(width))
    x = rng.uniform(-1, 1, (997 + 127, width)).astype("<f4")
    x[::3, 3::7] = 0.
    x[1::3, 3::7] = -0.
    x[:, -2] = x[:, 0]
    x[:, -1] = 1.
    y = x[:, 0] - .25 * x[:, 1] + x[:, 2]
    for part, rows in (("fit", slice(997)), ("test", slice(997, None))):
        x[rows].tofile(folder / (part + ".f32"))
        y[rows].astype("<f4").tofile(folder / (part + ".y"))
    x[997:1061].tofile(folder / "probe.f32")
    hashes = {p.name: sha(p) for p in folder.iterdir()}
    return dict(id=folder.name, classes=0, input=dict(width=width, hashes=hashes),
                partitions=dict(fit=dict(rows=997), test=dict(rows=127)))


def collect(study, root, dest):
    from replay import inputs, np, trial

    rust = subprocess.check_output(["rustc", "-vV"], text=True, timeout=15)
    check("host: aarch64-apple-darwin" in rust and "release: 1.100.1" in rust, "host/toolchain")
    workers = {k: root / k / "target/release/examples/atlas_ridge" for k in BUILDS}
    sources = {k: sha(root / k / FIT) for k in BUILDS}
    check(sources == SOURCES, "wrong fit sources")
    reference = read(STUDY)["main"]
    dest.mkdir(mode=0o700)
    evidence = dict(protocol=sha(HERE / "wide.md"), ridge=sha(HERE / "results.json"),
                    workers={k: sha(p) for k, p in workers.items()}, sources=sources,
                    python=platform.python_version(), numpy=np.__version__, rust=rust, cases={})
    tasks = {k: (study / k, reference[k]) for k in TASKS}
    for name, width in SYNTHETIC.items():
        folder = dest / name
        tasks[name] = folder, synthetic(folder, width)
    for folder, task in tasks.values():
        inputs(folder, task)
    check(fingerprint({k: fingerprint(tasks[k][1]["input"]["hashes"]) for k in SYNTHETIC}) == FIXTURES,
          "synthetic input drift")
    for i, (name, (folder, task)) in enumerate(tasks.items()):
        row = dict(inputs=fingerprint(task["input"]["hashes"]), trials=[])
        for j in range(PAIRS):
            pair = {}
            for build in order(i, j):
                work = dest / f"{name}-{j}-{build}"
                record, clocks, _ = trial(workers[build], folder, task, "rust", work)
                check(row.setdefault("record", record) == record, f"{name}: changed fit or predictions")
                pair[build] = [clocks[k] for k in ("solver_s", "fit_s", "fit_peak_bytes")]
            row["trials"].append(pair)
        inputs(folder, task)
        evidence["cases"][name] = row
        print(name, "verified", PAIRS, "pairs", flush=True)
    check(evidence["workers"] == {k: sha(p) for k, p in workers.items()}, "release changed")
    validate(evidence)
    write(dest / "wide.json", evidence)
    return evidence


def validate(data):
    check(data["protocol"] == sha(HERE / "wide.md") and data["ridge"] == sha(HERE / "results.json")
          and data["sources"] == SOURCES and tuple(data["workers"]) == BUILDS
          and all(map(valid_sha, data["workers"].values())) and len(set(data["workers"].values())) == 2
          and "host: aarch64-apple-darwin" in data["rust"] and "release: 1.100.1" in data["rust"],
          "study or build identity")
    original = read(HERE / "results.json")
    check(original["study"] == sha(STUDY) and data["numpy"] == original["numpy"]
          and tuple(data["cases"]) == CASES
          and fingerprint({k: data["cases"][k]["inputs"] for k in SYNTHETIC}) == FIXTURES,
          "input edition or schedule")
    main = read(STUDY)["main"]
    for i, (name, row) in enumerate(data["cases"].items()):
        r = row["record"]
        if name in TASKS:
            width = main[name]["input"]["width"]
            prior = original["tasks"][name]["records"]["rust"]
            check(row["inputs"] == fingerprint(main[name]["input"]["hashes"]) and
                  all(r[k] == prior[k] for k in ("model", "answers", "probe", "metrics", "alpha",
                                                  "iterations", "relative_residual", "workspace")), name)
        else:
            width = SYNTHETIC[name]
            check(valid_sha(row["inputs"]), "synthetic inputs")
        check(all(valid_sha(r[k]) for k in ("model", "answers", "probe"))
              and 0 < r["iterations"] <= 4096 and 0 <= r["relative_residual"] <= 1e-10
              and 0 <= r["residual"] <= 1.05e-10 and abs(r["relative_residual"] - r["residual"]) < 5e-12
              and r["alpha"] == (10 if name == "movies" else 1) and r["workspace"] == 40 * width
              and r["probe_max_abs"] == 0 and 0 <= r["metrics"]["mae"] <= r["metrics"]["rmse"] < math.inf,
              "fit, probe or budget")
        check(len(row["trials"]) == PAIRS, "pair count")
        for j, pair in enumerate(row["trials"]):
            check(tuple(pair) == order(i, j), "pair order")
            for solve, wall, rss in pair.values():
                check(0 < solve <= wall < math.inf and type(rss) is int and rss > 0, "time or memory")


def change(row):
    pairs = row["trials"]
    base, four = [[p[b][0] for p in pairs] for b in BUILDS]
    delta = median(y - x for x, y in zip(base, four, strict=True))
    relative = delta / median(base)
    wins = sum(y < x for x, y in zip(base, four, strict=True))
    growth = median(p["four"][2] - p["base"][2] for p in pairs)
    return relative, wins, growth, delta


def render(data):
    validate(data)
    cases = data["cases"]
    misses, warnings = [], []
    for name, row in cases.items():
        ratio, wins, growth, delta = change(row)
        if name in PRIMARY and (wins < 5 or ratio > -.10 or growth > 2**20):
            misses.append(name)
        if name not in PRIMARY and ratio > .10 and delta > .001:
            warnings.append(name)
    yield "# Ridge · four dense rows at a time"
    yield ""
    yield ("**Keep the scalar operator.** Missed the adoption rule on: " + ", ".join(misses) + "."
           if misses else "**Use the four-row operator for dense fits from 128 columns on macOS AArch64.**")
    yield ("All 84 pairs matched on parameters, predictions, probes, iterations, residuals and "
           "workspace. The eight regression splits also matched the [earlier Rust fits](scores.md). "
           "Synthetic cases measure numerical behavior and cost.")
    yield ""
    yield ("Solver time starts after loading. Process wall includes input and model I/O. "
           "Times below are medians in ms, scalar → four-row, with the full solver range. "
           "Δ divides the median paired difference by the scalar median. Peak Δ is the median "
           "paired change in worker high-water RSS. Lower is better for all costs.")
    yield ""
    yield "| Split or width | Steps | Solver ms (min–max) | Δ | Faster / 6 | Process ms | Peak MiB | Peak Δ KiB |"
    yield "|---|---:|---|---:|---:|---|---|---:|"
    for name, row in cases.items():
        def cell(index, scale):
            def fmt(build):
                v = [pair[build][index] * scale for pair in row["trials"]]
                span = f" ({min(v):.3f}–{max(v):.3f})" if index == 0 else ""
                return f"{median(v):.3f}{span}"
            return " → ".join(map(fmt, BUILDS))
        ratio, wins, growth, _ = change(row)
        yield (f'| {NAMES.get(name, name)} | {row["record"]["iterations"]} | {cell(0, 1000)} '
               f'| {ratio:+.1%} | {wins} | {cell(1, 1000)} | {cell(2, 2**-20)} | {growth/1024:+.1f} |')
    yield ""
    yield ("Control increases above both 10% and 1 ms: " + (", ".join(warnings) or "none") + ". "
           "These six alternating pairs on a shared host measure the native fit only. "
           "Prediction code and the sparse operator are the same in both builds.")
    yield ""
    yield "[Decision rule](wide.md) · [Measurements](wide.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    parser.add_argument("--study", type=resolve)
    parser.add_argument("--builds", type=resolve)
    args = parser.parse_args()
    if args.collect:
        if not args.study or not args.builds:
            parser.error("collection requires --study and --builds")
        result = collect(args.study, args.builds, args.collect)
    else:
        result = read(args.input or HERE / "wide.json")
    text = "\n".join(render(result)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "wide-scores.md").read_text(encoding="utf-8"), "wide ridge report drift")
        print("Verified six pairs across eight regression splits and six dense controls")
