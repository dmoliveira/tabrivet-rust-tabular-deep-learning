"""Run or verify the paired dense HIGGS CSV study. Offline checks use only the standard library."""
import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import os
from pathlib import Path
import platform
from shutil import disk_usage
import signal
from statistics import median
import sys
from tempfile import TemporaryDirectory

from memory import HERE, PASS
from atlas_paths import resolve
from companions import check_higgs
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import check_fields, fingerprint
from evidence import check, read, sha, valid_sha

METHODS = ("pandas", "rust")
ORDERS = (METHODS, METHODS[::-1], METHODS)
SCHEDULE = [(i, key) for i, order in enumerate(ORDERS, 1) for key in order]
FIXTURE = "e04fe6658ac5257d06c2d36d332a0efcaeb1865deb64c4a16606efd993662ca8"
PROTOCOL = HERE / "format.md"
SOURCES = ("dense.py", "evaluate.py", "check_format.py", "format_trial.py", "main.rs", "csv_block.rs")


def guarded(cmd, folder, env):
    check(not pressure() and disk_usage(folder).free > 5120 * MIB, "insufficient headroom")
    started = datetime.now(timezone.utc).isoformat()
    stats = run([sys.executable, "-B", *cmd], folder, env, timeout_s=1800, rss_mib=4608, reserve_mib=1024)
    write(folder / "process.json", dict(started=started, **stats))
    check(stats["exit"] == 0 and stats["stop"] is None, f"{folder.name}: {stats}")


def reduce_trial(folder, pair):
    clocks = read(folder / "blocks.json")
    row = read(folder / "prep.json")
    check(len(clocks) == 110 and all(type(t) is int and t > 0 and type(rss) is int
          and (rss > 0 if row["method"] == "rust" else rss == 0) for t, rss in clocks), "formatter calls")
    return dict(pair=pair, **row, format_ns=sum(t for t, _ in clocks), child_bytes=max(b for _, b in clocks),
                clocks=fingerprint(clocks), process=read(folder / "process.json"))


def collect(args):
    check(__debug__ and args.previous and not any(k.startswith("Malloc") for k in os.environ),
          "need assertions, previous release and ordinary allocator settings")
    release = Path(os.environ["ATLAS_BIN"]).resolve()
    paths = dict(cli=release / "tabrivet", atlas_native=release / "examples/atlas_native",
                 previous_cli=args.previous / "tabrivet", formatter=args.worker)
    files = {**paths, **{name: HERE / name for name in SOURCES}}
    pins = {name: sha(p) for name, p in files.items()}
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), ATLAS_BIN=str(release))
    root = args.collect
    root.mkdir(mode=0o700)
    fixture = root / "fixture"
    fixture.mkdir()
    guarded([HERE / "check_format.py", args.worker], fixture, env)
    sample = (fixture / "stdout").read_text().strip()
    check(sample == FIXTURE, "generated CSV bytes changed")
    data = dict(protocol=sha(PROTOCOL), baseline=sha(PASS), fixture=sample, pins=pins,
                python=platform.python_version(), numpy=version("numpy"), pandas=version("pandas"),
                system=[platform.system(), platform.machine()], trials=[])
    baseline = read(PASS)["companions"]
    for pair, method in SCHEDULE:
        folder = root / f"{pair}-{method}"
        folder.mkdir()
        with TemporaryDirectory(dir=folder) as temp:
            cmd = [HERE / "format_trial.py", args.atlas, folder, temp]
            if data["trials"]:
                cmd.extend(["--labels", data["trials"][0]["labels"]])
            if method == "rust":
                cmd.extend(["--worker", args.worker])
                if pair == 1:
                    cmd.extend(["--previous", args.previous])
            guarded(cmd, folder, env)
        check(all(sha(p) == pins[name] for name, p in files.items()), "driver or worker changed")
        row = reduce_trial(folder, pair)
        check_trial(row, baseline["dense"])
        if method == "rust" and pair == 1:
            data["dense"] = read(folder / "dense.json")
            check_score(data["dense"], baseline, row)
        data["trials"].append(row)
        print(pair, method, f'{row["prep_ns"]/1e9:.3f} s', flush=True)
    validate(data)
    write(root / "format.json", data)
    return data


def check_trial(row, base):
    sizes = read(HERE / "memory.json")["csv"]
    check(row["source"] == base["sha256"] and row["partitions"] == base["partitions"]
          and row["csv_bytes"] == {k: v[1] for k, v in sizes.items()}
          and sum(row["csv_bytes"].values()) == 3_083_879_418
          and valid_sha(row["labels"]) and valid_sha(row["clocks"]), "input or partition drift")
    p = row["process"]
    check(p["stop"] is None and p["exit"] == 0 and p["samples"] > 0
          and 0 < p["sampled_group_bytes"] < 4608 * MIB and p["minimum_free_bytes"] >= 1024 * MIB
          and 0 < p["wall_s"] <= 1802, "process guard")
    check(all(type(row[k]) is int for k in ("prep_ns", "format_ns", "parent_bytes", "child_bytes"))
          and 0 < row["format_ns"] < row["prep_ns"] <= p["wall_s"] * 1e9
          and row["parent_bytes"] > 0 and (row["child_bytes"] > 0 if row["method"] == "rust"
                                           else row["child_bytes"] == 0), "clocks or RSS")


def check_score(dense, baseline, trial):
    prior = baseline["dense"]
    check_fields(dense, prior)
    check_higgs(prior["sha256"], baseline["higgs"]["results"], dict(dense=dense, pilot=baseline["pilot"]))
    fit, before = dense["run"]["fit"], prior["run"]["fit"]
    check(dense["validation_losses"] == prior["validation_losses"] and dense["partitions"] == trial["partitions"]
          and all(dense["run"][k] == prior["run"][k] for k in
                  ("engine", "answers_sha256", "previous_sha256", "metrics", "model_bytes"))
          and all(fit[k] == before[k] for k in ("content_sha256", "recipe_sha256", "validation", "selected")),
          "model or score drift")
    prep = trial["prep_ns"] / 1e9
    check(dense["preparation_s"] <= prep and prep + fit["wall_s"] + dense["encoding"]["wall_s"]
          <= trial["process"]["wall_s"], "impossible preparation or scoring time")


def validate(data):
    first = read(PASS)
    base = first["companions"]
    check(data["protocol"] == sha(PROTOCOL) and data["baseline"] == sha(PASS) and data["fixture"] == FIXTURE
          and data["pins"].keys() == {"cli", "atlas_native", "previous_cli", "formatter", *SOURCES}
          and all(map(valid_sha, data["pins"].values()))
          and data["pins"]["evaluate.py"] == read(HERE / "memory.json")["drivers"]["evaluate.py"]
          and data["system"] == first["manifest"]["system"]
          and all(data[k] == base["pilot"][k] for k in ("pandas", "numpy", "python")), "source or environment")
    end = None
    seen = set()
    for expected, row in zip(SCHEDULE, data["trials"], strict=True):
        check((row["pair"], row["method"]) == expected and row["labels"] == data["trials"][0]["labels"]
              and row["clocks"] not in seen, "trial order, label drift or reused timings")
        seen.add(row["clocks"])
        check_trial(row, base["dense"])
        proc = row["process"]
        start = datetime.fromisoformat(proc["started"])
        check(start.utcoffset() == timedelta() and (end is None or end <= start), "overlapping trials")
        end = start + timedelta(seconds=proc["wall_s"])
    check_score(data["dense"], base, data["trials"][1])


def decision(trials):
    a, b = [[r for r in trials if r["method"] == key] for key in METHODS]
    savings = [x["prep_ns"] - y["prep_ns"] for x, y in zip(a, b, strict=True)]
    delta = median(savings)
    reference = median(r["prep_ns"] for r in a)
    growth = (median(r["parent_bytes"] for r in b) + max(r["child_bytes"] for r in b)
              - median(r["parent_bytes"] for r in a))
    wins = sum(d > 0 for d in savings)
    return wins, delta / reference, growth, wins == 3 and 100 * delta >= 15 * reference and growth <= 64 * MIB


def report(data):
    validate(data)
    trials = data["trials"]
    wins, fraction, growth, passed = decision(trials)
    yield "# HIGGS · formatting 11 million rows"
    yield ""
    yield ("**Use the Rust writer for these CSVs.**" if passed else "**Keep the pandas writer.**")
    yield (f'Rust reduced preparation time in {wins}/3 pairs. The median paired saving was '
           f'{fraction:.1%} of median pandas time. Median parent peak plus the largest Rust '
           f'formatter peak changed by {growth/MIB:+.2f} MiB against pandas alone.')
    yield ""
    yield ("The same verified gzip was decoded and clipped in 110 blocks per trial. "
           "Pandas parsed every CSV block back to float32. All 3,083,879,418 CSV bytes "
           "matched the earlier partition digests and all six test-label hashes agreed.")
    yield ""
    yield "| Pair | Writer | Prepare s ↓ | Format s | Other prep s | Parent MiB | Child MiB | Group sample MiB | Free disk MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for r in trials:
        p = r["process"]
        child = f'{r["child_bytes"]/MIB:.2f}' if r["child_bytes"] else "—"
        yield (f'| {r["pair"]} | {r["method"]} | {r["prep_ns"]/1e9:.2f} | {r["format_ns"]/1e9:.2f} '
               f'| {(r["prep_ns"]-r["format_ns"])/1e9:.2f} | {r["parent_bytes"]/MIB:,.2f} | {child} '
               f'| {p["sampled_group_bytes"]/MIB:,.2f} | {p["minimum_free_bytes"]/MIB:,.1f} |')
    yield ""
    yield ("Fresh processes in table order. Format includes the Rust pipe and process startup. "
           "Other preparation includes verification, decoding, readback, writes and hashes. "
           "Parent and formatter high-water marks may occur at different times. "
           "Group samples cover the entire job, including the single fit in pair 1.")
    yield ""
    d = data["dense"]["run"]
    fit, serve, scores = d["fit"], d["serving"], d["metrics"]
    yield (f'The first Rust split reproduced all four validation losses, epoch {fit["selected"]}, '
           f'model content and the 500,000 test predictions from [pass 001](../bench_atlas/cycles/001.md). '
           f'ROC-AUC {scores["auc"]:.6f}, accuracy {scores["accuracy"]:.6f}, log loss {scores["log_loss"]:.6f}. '
           f'Fit {fit["wall_s"]:.2f} s; warm p95 {serve["single_ns"][1]/1000:.3f} µs for one row and '
           f'{serve["batch_ns"][1]/1000:.3f} µs for 64. Trainer/server peaks '
           f'{fit["peak_rss_bytes"]/MIB:.2f}/{serve["peak_rss_bytes"]/MIB:.2f} MiB. '
           "These clocks are outside preparation.")
    yield ""
    yield "[Decision rule](format.md) · [Measurements](format.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--input", type=resolve)
    cli.add_argument("--atlas", type=resolve, default="../BenchAtlas")
    cli.add_argument("--worker", type=resolve, default="target/release/examples/atlas_higgs")
    cli.add_argument("--previous", type=resolve)
    args = cli.parse_args()
    if args.collect:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    payload = collect(args) if args.collect else read(args.input or HERE / "format.json")
    text = "\n".join(report(payload)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "format-scores.md").read_text(encoding="utf-8"), "CSV report drift")
        print("Verified six HIGGS preparations, one scored fit and the paired decision")
