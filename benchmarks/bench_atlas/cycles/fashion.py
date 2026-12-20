"""Rebuild the Fashion-MNIST split in fresh Python processes or check the paired report offline."""
import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
from shutil import disk_usage
import signal
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run
from cycle_records import fingerprint, positive
from evidence import check, read, sha

PROTOCOL = HERE / "fashion.md"
STUDY = HERE.parent / "results.json"
PASS = HERE / "002.json"
SPLIT = "30483dcde9f88a6e87fedb0a76db6ef25c2def2369df0a93f2937414c9cfc9c2"
READERS = {"original": "4ed6ed7306be59868fe7b8e376d9766e41004af6ec10063f5816ab7a97410ee1",
           "byte": "32e107374951992d5642be7556331f76dab4ef02befdb0a4dbc05f8ecefb1a26"}
ORDER = [(n, k) for n in range(1, 5) for k in (tuple(READERS) if n % 2 else tuple(reversed(READERS)))]
PACKAGES = ("pandas", "numpy", "scikit-learn")


def load(path, key):
    check(sha(path) == READERS[key], "unexpected split reader")
    spec = spec_from_file_location("reader", path)
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def fixture(path, folder):
    reader = load(path, "byte")
    table = folder / "boundary.csv"
    prefix = "a,b,target\n" + "255,0,9\n" * 4096
    table.write_text(prefix + "0,255,0\n")
    frame = reader.fashion_frame(table)
    check(frame.shape == (4097, 3) and all(dtype == "uint8" for dtype in frame.dtypes)
          and frame.iloc[:4096].eq([255, 0, 9]).all().all()
          and frame.iloc[-1].tolist() == [0, 255, 0], "block boundary")
    for invalid in ("-1,0,2", "256,0,2", "0.5,0,2", ",0,2", "X,0,2", "0,0,-1", "0,0,10"):
        table.write_text(prefix + invalid + "\n")
        try:
            reader.fashion_frame(table)
        except ValueError:
            continue
        raise ValueError("accepted invalid pixel or class")
    print("Verified byte boundaries and seven malformed inputs")


def measure(args):
    import resource

    reader = load(args.reader, args.method)
    task = read(STUDY)["main"]["fashion"]
    profile = reader.profiles(args.atlas)["fashion"]
    dest = args.trial / "fashion"
    info = reader.prepare(profile, "fashion", args.data or args.atlas / "data", dest)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resident = int(subprocess.check_output(["ps", "-p", str(os.getpid()), "-o", "rss="], timeout=5))
    check(read(dest / "split.json") == info, "written metadata")
    seconds = info.pop("preparation_s")
    check(fingerprint(info) == SPLIT and all(info[k] == task[k] for k in info if k != "schema"),
          "feature layout, split or overlap drift")
    for part, meta in info["partitions"].items():
        labels = part + ".y"
        check(reader.digest(dest / (part + ".csv")) == meta["csv_sha256"]
              and reader.digest(dest / labels) == task["input"]["hashes"][labels], "CSV or label drift")
    sizes = [sum(p.stat().st_size for p in dest.glob("*." + ext)) for ext in ("csv", "y")]
    print(json.dumps(dict(reader=sha(args.reader), split=fingerprint(info), sizes=sizes,
                          peak_bytes=peak * (1 if sys.platform == "darwin" else 1024),
                          resident_bytes=resident * 1024, preparation_s=seconds)))


def guarded(cmd, dest, env):
    check(not pressure() and disk_usage(dest).free > 1536 * MIB, "insufficient headroom")
    started = datetime.now(timezone.utc).isoformat()
    stats = run([sys.executable, "-B", Path(__file__), *cmd], dest, env,
                timeout_s=300, rss_mib=4608, reserve_mib=1024)
    write(dest / "process.json", dict(started=started, **stats))
    check(stats["exit"] == 0 and stats["stop"] is None, f"{dest.name}: {stats}")


def collect(args):
    check(__debug__ and not any(k.startswith("Malloc") for k in os.environ), "use standard allocator")
    paths = dict(original=args.original, byte=args.candidate)
    check({k: sha(p) for k, p in paths.items()} == READERS, "reader identity")
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"))
    data = dict(protocol=sha(PROTOCOL), study=sha(STUDY), baseline=sha(PASS),
                system=[platform.system(), platform.machine()], python=platform.python_version(),
                packages={k: version(k) for k in PACKAGES}, trials=[])
    root = args.collect
    root.mkdir(mode=0o700)
    test = root / "fixture"
    test.mkdir()
    guarded(["--fixture", test, "--candidate", args.candidate], test, env)
    for pair, key in ORDER:
        folder = root / f"{pair}-{key}"
        folder.mkdir()
        with TemporaryDirectory(dir=folder) as tmp:
            cmd = ["--reader", paths[key], "--method", key, "--trial", tmp, "--atlas", args.atlas]
            if args.data:
                cmd.extend(["--data", args.data])
            guarded(cmd, folder, env)
        trial = dict(pair=pair, method=key, process=read(folder / "process.json"), **read(folder / "stdout"))
        check(trial["reader"] == sha(paths[key]) == READERS[key], "reader changed")
        data["trials"].append(trial)
        print(pair, key, round(trial["peak_bytes"] / MIB, 2), "MiB", flush=True)
    validate(data)
    write(root / "fashion.json", data)
    return data


def validate(data):
    ref = read(PASS)["manifest"]
    check(data.keys() == {"protocol", "baseline", "study", "system", "python", "packages", "trials"}
          and data["protocol"] == sha(PROTOCOL) and data["baseline"] == sha(PASS)
          and data["study"] == sha(STUDY) == ref["baseline"] and data["system"] == ref["system"]
          and data["python"] == ref["python"] and data["packages"] == {k: ref["packages"][k] for k in PACKAGES},
          "study, protocol or environment")
    end = None
    for row, (n, key) in zip(data["trials"], ORDER, strict=True):
        check(row.keys() == {"pair", "method", "reader", "split", "sizes", "peak_bytes", "resident_bytes",
                             "preparation_s", "process"} and row["pair"] == n and row["method"] == key
              and row["reader"] == READERS[key] and row["split"] == SPLIT
              and row["sizes"] == [155_216_395, 280_000], "trial, reader or output")
        p = row["process"]
        check(p.keys() == {"started", "exit", "stop", "wall_s", "samples", "minimum_free_bytes", "sampled_group_bytes"}
              and all(type(p[k]) is int for k in ("exit", "samples", "minimum_free_bytes", "sampled_group_bytes"))
              and p["exit"] == 0 and p["stop"] is None and 0 < p["samples"]
              and p["minimum_free_bytes"] >= 1024 * MIB and 0 < p["sampled_group_bytes"] < 4608 * MIB
              and positive(row["preparation_s"]) and row["preparation_s"] < p["wall_s"] <= 302
              and all(type(row[k]) is int and row[k] > 0 for k in ("peak_bytes", "resident_bytes")), "cost or guard")
        start = datetime.fromisoformat(p["started"])
        check(start.utcoffset() == timedelta() and (end is None or start >= end), "overlapping trials")
        end = start + timedelta(seconds=p["wall_s"])


def change(trials, metric):
    before, after = [[row[metric] for row in trials if row["method"] == key] for key in READERS]
    deltas = [b - a for a, b in zip(before, after, strict=True)]
    return median(before), median(after), median(deltas) / median(before), sum(d < 0 for d in deltas)


def render(data):
    validate(data)
    rows = data["trials"]
    peak = change(rows, "peak_bytes")
    time = change(rows, "preparation_s")
    passed = peak[3] == 4 and peak[2] <= -.40 and time[2] <= .20
    yield "# Fashion-MNIST · memory during split preparation"
    yield ""
    yield "**Use checked byte blocks.**" if passed else "**Keep the original reader.**"
    yield (f"Peak RSS fell in {peak[3]}/4 pairs. Median peak {peak[0]/MIB:,.2f} → {peak[1]/MIB:,.2f} MiB "
           f"({peak[2]:+.1%} paired). Median preparation {time[0]:.3f} → {time[1]:.3f} s ({time[2]:+.1%} paired). "
           "Percentages divide the median paired difference by the original median.")
    yield ""
    yield ("Each process reproduced the exact 51,000 / 9,000 / 10,000 rows, ordered IDs, "
           "class counts, schema, 155,216,395 CSV bytes and 280,000 label bytes. "
           "No missing values or feature matches across the checked boundaries.")
    yield ""
    yield "| Pair | Reader | Preparation s ↓ | Peak MiB ↓ | After return MiB | Group sample MiB |"
    yield "|---|---|---:|---:|---:|---:|"
    for r in rows:
        yield (f'| {r["pair"]} | {r["method"]} | {r["preparation_s"]:.3f} | {r["peak_bytes"]/MIB:,.2f} '
               f'| {r["resident_bytes"]/MIB:,.2f} | {r["process"]["sampled_group_bytes"]/MIB:,.2f} |')
    yield ""
    yield ("Peak covers the Python process through preparation, including imports. The next column "
           "is a single RSS reading after the split returned. Group samples can miss short peaks. "
           "These trials exclude model fitting, encoding and prediction. They cannot attribute the "
           "whole-job peak in [pass 002](002.md#run-log) to a single phase.")
    yield ""
    yield "[Protocol](fashion.md) · [Measurements](fashion.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for key in ("input", "collect", "fixture", "trial"):
        mode.add_argument("--" + key, type=resolve)
    for key in ("original", "reader", "data"):
        parser.add_argument("--" + key, type=resolve)
    parser.add_argument("--candidate", type=resolve, default=HERE.parent / "splits.py")
    parser.add_argument("--atlas", type=resolve, default=resolve("../BenchAtlas"))
    parser.add_argument("--method", choices=READERS)
    args = parser.parse_args()
    if args.fixture:
        fixture(args.candidate, args.fixture)
    elif args.trial:
        measure(args)
    else:
        if args.collect and not args.original:
            parser.error("collection requires --original")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        payload = collect(args) if args.collect else read(args.input or HERE / "fashion.json")
        text = "\n".join(render(payload)) + "\n"
        if args.collect or args.input:
            print(text, end="")
        else:
            check(text == (HERE / "fashion-scores.md").read_text(encoding="utf-8"), "Fashion report drift")
            print("Verified eight Fashion-MNIST splits, four paired memory checks and training inputs")
