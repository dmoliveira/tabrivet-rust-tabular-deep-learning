"""Test a fixed neighbor policy on synthetic sites excluded from training.

Build with cargo build --locked --release --bin tabrivet. Run this script
from the repository root. Report classwise AUC (higher is better), log loss
(lower is better), elapsed comparison time and process peak RSS. Check the
predictions separately so CSV export does not enter the latency measurement.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path


def site(number, rows, classes=3):
    rng = random.Random(42 + number)
    shift = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3))
    centers = [(-1, 0), (1, 0), (0, 1.5)]
    for i in range(rows):
        label = i % classes
        x, y = centers[label]
        yield number, x + shift[0] + rng.gauss(0, 1), y + shift[1] + rng.gauss(0, 1), label


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("site", "x", "y", "label"))
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc(labels, predictions, target):
    # Every positive beats the negatives strictly below its score and
    # receives half credit for tied negatives. A missing class has no AUC.
    pairs = sorted((p[target], y == target) for y, p in zip(labels, predictions, strict=True))
    wins = positives = negatives = 0
    for _, group in itertools.groupby(pairs, key=lambda pair: pair[0]):
        flags = [flag for _, flag in group]
        pos = sum(flags)
        neg = len(flags) - pos
        wins += pos * (2 * negatives + neg)
        positives += pos
        negatives += neg
    return wins / (2 * positives * negatives) if positives and negatives else None


def cli(binary, *args):
    result = subprocess.run(
        [binary, *args], check=True, text=True, stdout=subprocess.PIPE, timeout=180
    )
    return json.loads(result.stdout)


def compare(binary, model, root, queries, reference, repeats):
    labels = [row[-1] for row in queries]
    flags = [i in {r[-1] for r in reference} for i in range(3)]
    qpath, rpath = root / "query.csv", root / "reference.csv"
    qhash = write(qpath, queries)
    rhash = write(rpath, reference)
    args = [
        "classify-neighbors", model, qpath, "--reference", rpath, "--neighbors", "3",
        "--weight", "0.6", "--threads", "1", "--batch-size", "256",
    ]
    methods = {"ordinary": [], "preserve": ["--preserve-unrepresented"]}
    records = {key: {"ms": [], "peak_mib": []} for key in methods}
    network = None
    for trial in range(repeats + 1):
        for key in (reversed(methods) if trial % 2 else methods):
            report = cli(binary, *args, *methods[key], "--compare")
            assert report["input_sha256"] == qhash and report["reference_sha256"] == rhash
            assert report["searched"] == len(labels) and report["reference_rows"] == len(reference)
            if key == "preserve":
                assert report["reference_support"] == flags
            if network is None:
                network = report["network"]
            assert network == report["network"]
            record = records[key]
            if trial == 0:
                record["log_loss"] = report["blended"]["log_loss"]
            else:
                assert record["log_loss"] == report["blended"]["log_loss"]
                record["ms"].append(report["elapsed_seconds"] * 1000)
                record["peak_mib"].append(report["peak_rss_mib"])

    for key, extra in methods.items():
        output = root / f"{key}.csv"
        cli(binary, *args, *extra, "-o", output)
        with output.open() as f:
            predicted = [[float(r[f"probability_{i}"]) for i in range(3)] for r in csv.DictReader(f)]
        assert all(abs(sum(p) - 1) < 1e-12 and all(0 <= v <= 1 for v in p) for p in predicted)
        loss = -math.fsum(math.log(p[y]) for y, p in zip(labels, predicted, strict=True)) / len(labels)
        assert abs(loss - records[key]["log_loss"]) < 1e-10
        records[key]["auc"] = [auc(labels, predicted, i) for i in range(3)]
        records[key]["csv_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        output.unlink()
    if all(flags):
        assert records["ordinary"]["csv_sha256"] == records["preserve"]["csv_sha256"]
    return {
        "query_sha256": qhash, "reference_sha256": rhash,
        "query_counts": [labels.count(i) for i in range(3)],
        "reference_counts": [sum(row[-1] == i for row in reference) for i in range(3)],
        "network": network, **records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/tabrivet"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rows", type=int, default=1536, help="rows per query site")
    args = parser.parse_args()
    if args.repeats < 1 or args.rows < 3:
        parser.error("need at least one pair and three queries")
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train = write(root / "train.csv", (r for i in range(8) for r in site(i, 384)))
        validation = write(root / "validation.csv", site(8, 384))
        recipe = root / "model.yaml"
        recipe.write_text(
            "version: 1\ndata: {train: train.csv, validation: validation.csv}\n"
            "schema: {task: multiclass, classes: 3, target: label, features: [x, y]}\n"
            "model: {width: 16, blocks: 1}\n"
            "training: {threads: 1, batch_size: 128, seed: 42, epochs: 12, patience: 0}\n"
        )
        fit = cli(binary, "train", recipe, "--run", root / "model", "--quiet")
        reference = list(site(9, 768))
        partial = [r for r in reference if r[-1] != 2]
        queries = list(site(10, args.rows))
        absent = list(site(11, args.rows, classes=2))
        results = {"train_sha256": train, "validation_sha256": validation}
        for case, q, r in [
            ("complete", queries, reference),
            ("unlabeled", queries, partial),
            ("absent", absent, partial),
        ]:
            assert {row[0] for row in q}.isdisjoint(row[0] for row in r)
            results[case] = compare(binary, fit["best_model"], root, q, r, args.repeats)
        assert results["complete"]["query_sha256"] == results["unlabeled"]["query_sha256"]
        assert results["complete"]["network"] == results["unlabeled"]["network"]
        assert results["unlabeled"]["reference_sha256"] == results["absent"]["reference_sha256"]
        print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
