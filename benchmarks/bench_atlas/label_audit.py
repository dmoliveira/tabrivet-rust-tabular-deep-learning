"""Compare audit-labels with all Olist purchase windows, including missing outcomes."""
import argparse
import csv
from datetime import datetime
from io import StringIO, TextIOWrapper
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter
from zipfile import ZipFile

from atlas_paths import resolve
from evidence import HERE, check, read, sha, valid_sha

STARTS = ("2018-05-24 18:04:31", "2018-07-18 10:33:46")
PARTS = {"fit": "fit", "validation": "valid", "test": "test"}
# All purchases by origin, including cancellations and missing delivery dates.
PURCHASES = {"fit": 79552, "validation": 9944, "test": 9945}
PROJECTION = "489901a22b7a6af72a66d729bafcee72ac832e75f64b5f077fedffe5f98858e1"


def project(root, path, audit):
    """Use parsed dates for the reference and unsorted source strings for Rust."""
    base = read(HERE / "olist.json")["arms"]["original"]
    raw = root / "raw/olist" / base["revision"]
    receipt = read(raw / "receipt.json")
    source, = receipt["files"]
    archive = raw / "olist.zip"
    check(receipt["id"] == "olist" and receipt["revision"] == base["revision"]
          and Path(source["path"]).name == archive.name
          and archive.stat().st_size == source["bytes"] == base["source_bytes"]
          and [sha(archive)] == [source["sha256"]] == base["source_sha256"], "archive or receipt drift")
    a, b = map(datetime.fromisoformat, STARTS)
    counts = {key: dict(visible=[0, 0], excluded=[0, 0], unobserved=0) for key in PARTS}
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["purchase", "arrival", "late"])
    with ZipFile(archive) as z, z.open("olist_orders_dataset.csv") as f:
        for row in csv.DictReader(TextIOWrapper(f, encoding="utf-8", newline="")):
            purchase = row["order_purchase_timestamp"]
            when = datetime.fromisoformat(purchase)
            key, end = ("test", None) if when >= b else ("validation", b) if when >= a else ("fit", a)
            arrival = row["order_delivered_customer_date"]
            if not arrival or row["order_status"] != "delivered":
                counts[key]["unobserved"] += 1
                writer.writerow([purchase, "", ""])
                continue
            delivered = datetime.fromisoformat(arrival)
            due = datetime.fromisoformat(row["order_estimated_delivery_date"])
            late = int(delivered.date() > due.date())
            block = counts[key]["visible" if end is None or delivered < end else "excluded"]
            block[0] += 1
            block[1] += late
            writer.writerow([purchase, arrival, late])
    if not audit:
        with path.open("xb") as output:
            output.write(out.getvalue().encode())
    check(path.read_bytes() == out.getvalue().encode(), "CSV projection drift")
    return counts


def validate_windows(windows, study):
    check(list(windows) == list(PARTS), "purchase windows")
    for key, old in PARTS.items():
        w, ref = windows[key], study["windows"][old]
        check(set(w) == {"visible", "excluded", "eventual", "unobserved"}
              and type(w["unobserved"]) is int and w["unobserved"] >= 0
              and w["unobserved"] + w["eventual"]["rows"] == PURCHASES[key], f"{key}: missing outcomes")
        for part, n, hits in (("visible", ref["visible"], ref["late"]),
                              ("excluded", ref["excluded"], ref["excluded_late"]),
                              ("eventual", ref["visible"] + ref["excluded"], ref["late"] + ref["excluded_late"])):
            block = w[part]
            rate = block["positive_rate"]
            check(set(block) == {"rows", "positives", "positive_rate"}
                  and type(block["rows"]) is type(block["positives"]) is int
                  and block["rows"] == n and block["positives"] == hits
                  and (type(rate) is float and abs(rate - hits / n) <= 1e-14 if n else rate is None),
                  f"{key} {part}: count or rate drift")


def validate(data):
    study = read(HERE / "olist.json")
    check(set(data) == {"protocol", "study", "cli", "input", "costs", "windows"}
          and data["protocol"] == sha(HERE / "label-audit.md") and data["study"] == sha(HERE / "olist.json")
          and study["arms"]["original"]["outer"] == f"time: validation ≥ {STARTS[0]}, test ≥ {STARTS[1]}"
          and valid_sha(data["cli"]) and type(data["input"]["rows"]) is int
          and data["input"] == dict(rows=sum(PURCHASES.values()), sha256=PROJECTION), "audit inputs")
    validate_windows(data["windows"], study)
    check(len(data["costs"]) == 5, "process schedule")
    for scan, wall, peak in data["costs"]:
        check(type(scan) is type(wall) is float and 0 < scan <= wall < float("inf")
              and type(peak) is int and peak > 0, "audit costs")


def collect(args):
    cli, root = resolve(args.cli).resolve(strict=True), resolve(args.output)
    if not args.audit:
        root.mkdir(parents=True)
    path = root / "labels.csv"
    expected = project(resolve(args.data), path, args.audit)
    cmd = [cli, "audit-labels", path, "--origin", "purchase", "--available", "arrival",
           "--target", "late", "--validation-start", STARTS[0], "--test-start", STARTS[1]]
    data = dict(protocol=sha(HERE / "label-audit.md"), study=sha(HERE / "olist.json"), cli=sha(cli),
                input=dict(rows=sum(PURCHASES.values()), sha256=sha(path)), costs=[])
    check(data["input"]["sha256"] == PROJECTION, "unexpected projected CSV")
    study = read(HERE / "olist.json")
    for i in range(5):
        file = root / f"run-{i}.json"
        if not args.audit:
            start = perf_counter()
            raw = subprocess.check_output(cmd, timeout=30)
            wall = perf_counter() - start
            with file.open("x", encoding="utf-8") as f:
                json.dump(dict(wall=wall, report=json.loads(raw)), f, allow_nan=False)
        saved = read(file)
        result = saved["report"]
        check(type(result["input"]["rows"]) is int and result["input"] == data["input"]
              and result["columns"] == dict(origin="purchase", available="arrival", target="late", order="text")
              and (result["validation_start"], result["test_start"]) == STARTS, "audit settings")
        peak = result["peak_rss_bytes"]
        # ProcessMemory::capture rounds hundredths with round_ties_even.
        check(type(peak) is int and peak > 0 and type(result["peak_rss_mib"]) is float
              and result["peak_rss_mib"] == round(peak * 100 / 2**20) / 100, "RSS counters")
        windows = {key: result[key] for key in PARTS}
        validate_windows(windows, study)
        check(data.setdefault("windows", windows) == windows, "different audit reports")
        for key, window in windows.items():
            check(window["unobserved"] == expected[key]["unobserved"], "missing outcomes")
            for part in ("visible", "excluded"):
                check([window[part]["rows"], window[part]["positives"]] == expected[key][part],
                      "parsed date reference")
        data["costs"].append([result["elapsed_seconds"], saved["wall"], peak])
    check(sha(cli) == data["cli"] and sha(path) == PROJECTION, "CLI or input changed")
    validate(data)
    output = root / "label-audit.json"
    if args.audit:
        retained = read(output)
        validate(retained)
        check(retained == data, "saved reports differ from aggregate")
    else:
        with output.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    return data


def report(data):
    validate(data)
    yield "| Window | Visible | Excluded | All observed | No label |"
    yield "|---|---:|---:|---:|---:|"
    for key, w in data["windows"].items():
        def counts(name):
            r = w[name]
            return f'{r["positives"]:,} / {r["rows"]:,}' if r["rows"] else "—"
        yield (f'| {key.capitalize()} | {counts("visible")} | {counts("excluded")} | '
               f'{counts("eventual")} | {w["unobserved"]:,} |')
    yield ""
    yield "| Five fresh processes | Median | Range |"
    yield "|---|---:|---:|"
    for i, (label, scale) in enumerate((("Scan (ms)", 1000), ("Wall (ms)", 1000), ("Peak RSS (MiB)", 1 / 2**20))):
        values = [row[i] * scale for row in data["costs"]]
        yield f"| {label} | {median(values):.3f} | {min(values):.3f}–{max(values):.3f} |"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--input", type=Path, help="show a private replay")
    job = cli.add_subparsers(dest="action").add_parser("collect")
    job.add_argument("--audit", action="store_true", help="check saved reports without timing")
    job.add_argument("cli", type=Path)
    job.add_argument("data")
    job.add_argument("output")
    args = cli.parse_args()
    if args.action:
        check(not args.input and not args.write, "use collect separately")
        print("\n".join(report(collect(args))))
    else:
        source = resolve(args.input) if args.input else HERE / "label-audit.json"
        text = "\n".join(report(read(source))) + "\n"
        path = HERE.parents[1] / "design/bench-label-audit.md"
        if args.input:
            print(text, end="")
        elif args.write:
            path.write_text(text, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == text, "stale label audit table")
            print("Olist: cutoff totals for 99,441 purchases and five CLI cost records verified")
