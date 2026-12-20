"""Give two Olist purchase cohorts four weeks each to accumulate outcomes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from collect import CLI, digest, run, write
from evidence import HERE, SEEDS, check, extract, read, sha
from ieee import fit
from olist import bindings, check_clocks, serve_pairs, verify_run
from olist_features import routes
from splits import PARTS, resolve
from study import check_trees
from tables import export, olist, temporal

ARMS = ("original", "route")
WEEK4 = pd.Timedelta(weeks=4)


def schedule(purchase, arrival, a, b, target, folder, auditor, wait):
    """Select by purchase time before checking any label. Preserve all missing outcomes."""
    end_fit, end_valid = a - WEEK4, b - WEEK4
    fit_gap = (purchase >= end_fit) & (purchase < a)
    valid_gap = (purchase >= end_valid) & (purchase < b)
    keep = ~(fit_gap | valid_gap)
    # There are no retained origins anywhere in either gap. Moving a cutoff
    # to the start of its gap changes label availability, not the cohort.
    fit_cut = a if wait in ("both", "fit") else end_fit
    valid_cut = b if wait in ("both", "valid") else end_valid
    excluded = dict(fit_gap=int(fit_gap.sum()), valid_gap=int(valid_gap.sum()),
                    unobserved=int((keep & arrival.isna()).sum()))
    projection = pd.DataFrame(dict(purchase=purchase, arrival=arrival,
                                   late=target.astype("Int64").where(arrival.notna())))
    path = folder / "orders.csv"
    projection.loc[keep].to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")
    report = run(auditor, "audit-labels", path, "--origin", "purchase", "--available", "arrival",
                 "--target", "late", "--validation-start", str(fit_cut), "--test-start", str(valid_cut))
    check(report["input"] == dict(rows=int(keep.sum()), sha256=digest(path))
          and report["columns"] == dict(origin="purchase", available="arrival", target="late", order="text")
          and (report["validation_start"], report["test_start"]) == (str(fit_cut), str(valid_cut)), "audit settings")
    windows = {}
    for key, origins, stop, cutoff in (
        ("fit", purchase < end_fit, end_fit, fit_cut),
        ("valid", (purchase >= a) & (purchase < end_valid), end_valid, valid_cut),
        ("test", purchase >= b, None, None),
    ):
        cohort = arrival.notna() & origins
        observed = cohort if cutoff is None else cohort & (arrival < cutoff)
        rust = report["validation" if key == "valid" else key]
        missing = int((origins & arrival.isna()).sum())
        check(rust["unobserved"] == missing, "missing orders")
        counts = dict(unobserved=missing)
        for name, mask in (("eventual", cohort), ("visible", observed), ("excluded", cohort & ~observed)):
            n, late = int(mask.sum()), int(target.loc[mask].sum())
            check(rust[name] == dict(rows=n, positives=late, positive_rate=late / n if n else None),
                  f"Rust label mismatch: {key}/{name}")
            counts[name] = [n, late]
        if stop is not None:
            early = cohort & (arrival < stop)
            counts["before"] = [int(early.sum()), int(target.loc[early].sum())]
        windows[key] = counts
    return (arrival.where(keep), fit_cut, valid_cut), excluded, dict(input=report["input"], windows=windows)


def prepare(args, root, arm, wait="both", *, ramps=False):
    start = perf_counter()
    ref = read(HERE / "olist.json")["arms"][arm]
    raw = args.data / "raw/olist" / ref["revision"]
    receipt = read(raw / "receipt.json")
    source, = receipt["files"]
    path = raw / "olist.zip"
    check(receipt["id"] == "olist" and receipt["revision"] == ref["revision"]
          and Path(source["path"]).name == path.name and [digest(path)] == [source["sha256"]] == ref["source_sha256"]
          and path.stat().st_size == source["bytes"] == ref["source_bytes"], "archive or receipt drift")
    with ZipFile(path) as archive:
        frame, purchase, arrival, original_a, b = olist(archive)
        check(ref["outer"] == f"time: validation ≥ {original_a}, test ≥ {b}", "purchase boundaries")
        a = original_a - WEEK4
        timing, excluded, labels = schedule(purchase, arrival, a, b, frame.target, root, args.auditor, wait)
        _, parts, split = temporal((frame, purchase, *timing), excluded)
        if arm == "route":
            frame, _, _ = routes(archive, frame, purchase, np.concatenate(parts))
    folder = root / arm
    info = export(folder, "olist", 99441, "ap", ref["revision"], ref["source_bytes"], ref["source_sha256"],
                  start, frame, parts, split, excluded, bins=16 if ramps else None)
    check(info["partitions"]["test"] == ref["partitions"]["test"]
          and digest(folder / "test.y") == ref["input"]["hashes"]["test.y"], "test rows or features drift")
    for part in PARTS:
        p = info["partitions"][part]
        check([p["rows"], p["counts"][1]] == labels["windows"][part]["visible"], "labels in export")
    if ramps:
        from olist_ramps import check_scalar
        check_scalar(folder, info, arm)
    return info, labels


def variant_pins(wait, ramps):
    check(wait in ("close", "fit", "valid", "both"), "unknown observation schedule")
    if ramps:
        check(wait == "both", "ramps require both observation gaps")
        return dict(ramps=sha(HERE / "olist-ramps.md"), reference=sha(HERE / "olist-wait.json"))
    return {} if wait == "both" else dict(wait=wait, controls=sha(HERE / "olist-controls.md"),
                                         reference=sha(HERE / "olist-wait.json"))


def pins(args, wait, ramps):
    spec = bindings(args, "olist-wait.md")
    spec.update(variant_pins(wait, ramps))
    spec["baseline"] = sha(HERE / "olist.json")
    spec["workers"]["auditor"] = digest(args.auditor)
    return spec


def train(args, wait="both", *, ramps=False):
    spec = pins(args, wait, ramps)
    folder = args.study / args.arm
    args.study.mkdir(exist_ok=True, parents=True)
    check(not folder.exists(), "inspect the existing fit directory")
    with TemporaryDirectory(dir=args.study) as tmp:
        info, labels = prepare(args, Path(tmp), args.arm, wait, ramps=ramps)
        (Path(tmp) / args.arm).rename(folder)
    write(folder / "workers.json", spec)
    write(folder / "labels.json", labels)
    fit(folder, info, SEEDS, None, args.previous)
    check_trees(args, [folder], selected=SEEDS)
    check(pins(args, wait, ramps) == spec, "worker drift")


def assemble(args, wait="both", *, ramps=False):
    spec = read(args.study / "original/workers.json")
    check({k: spec[k] for k in ("wait", "controls", "ramps", "reference") if k in spec} == variant_pins(wait, ramps),
          "observation schedule drift")
    check(spec["protocol"] == sha(HERE / "olist-wait.md") and spec["main"] == sha(HERE / "results.json")
          and spec["baseline"] == sha(HERE / "olist.json") and digest(CLI) == spec["workers"]["cli"]
          and digest(args.auditor) == spec["workers"]["auditor"], "study or worker drift")
    saved = read(args.study / "original/labels.json")
    arms = {}
    for arm in ARMS:
        folder = args.study / arm
        check(read(folder / "workers.json") == spec and read(folder / "labels.json") == saved, "mixed schedules")
        with TemporaryDirectory(dir=args.study) as tmp:
            info, labels = prepare(args, Path(tmp), arm, wait, ramps=ramps)
        observed = read(folder / "split.json")
        check(labels == saved and dict(info, preparation_s=observed["preparation_s"]) == observed,
              "reconstructed split differs")
        task = extract(folder)
        for part in PARTS:
            check(digest(folder / f"{part}.csv") == info["partitions"][part]["csv_sha256"], "CSV drift")
        for name, pin in task["input"]["hashes"].items():
            check(digest(folder / name) == pin, "encoded data drift")
        y = np.fromfile(folder / "test.y", "<f4")
        for row in task["runs"]:
            verify_run(folder, row, y, archived=False)
        if ramps:
            from olist_ramps import check_encoding
            task["ramps"] = check_encoding(folder, info, task["input"]["width"])
        arms[arm] = task
    return dict(**spec, **saved, arms=arms)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    fits = sub.add_parser("fit")
    fits.add_argument("arm", choices=ARMS)
    service = sub.add_parser("serve")
    proof = sub.add_parser("audit")
    proof.add_argument("--ramp-auditor", type=resolve, help="also check every ramp model with this audit-ramps CLI")
    for job, flags in ((fits, ("old-xgb", "previous", "xgb")),
                       (service, ("output", "header", "optimized", "xgb")), (proof, ("input",))):
        job.add_argument("study", type=resolve)
        job.add_argument("--ramps", action="store_true", help="use 16 training-quantile bins per numeric input")
        for key in ("data", "auditor", *flags):
            job.add_argument("--" + key, type=resolve, required=True)
    args = cli.parse_args()
    if args.action == "audit" and args.ramp_auditor and not args.ramps:
        cli.error("--ramp-auditor requires --ramps")
    if args.action == "fit":
        train(args, ramps=args.ramps)
        return
    if args.ramps:
        from olist_ramps_report import validate
        name = "olist-ramps"
    else:
        from olist_wait_report import validate
        name = "olist-wait"
    rebuilt = assemble(args, ramps=args.ramps)
    if args.action == "serve":
        serve_pairs(args, rebuilt, ARMS, name + ".json", validate)
        return
    saved = read(args.input)
    validate(saved, read(HERE / "results.json"))
    for key, value in rebuilt.items():
        if key == "workers":
            check(all(saved[key][k] == v for k, v in value.items()), "changed workers")
        else:
            check(value == saved[key], f"{key} changed")
    check_clocks(args.input, saved, args.study)
    receipt = read(HERE / f"{name}-receipt.json")
    if sha(args.input) == receipt["study"]:
        check(sha(args.input.parent / "timings.json") == receipt["timings_sha256"], "first timing receipt changed")
    if args.ramp_auditor:
        from olist_ramps import check_auditor
        check_auditor(args.ramp_auditor, args.study, rebuilt["arms"])
    print("Verified both cohorts, 14 saved fits and 48 paired serving processes")


if __name__ == "__main__":
    main()
