"""Compare three sequential masked fits to one shared fit on the same sensors.

Run after cargo build --release --locked --bin tabrivet. All inputs and
checkpoints are synthetic and temporary. No benchmark data is downloaded.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import subprocess
import tempfile
from pathlib import Path


HEADS = ("w2", "w5", "w9")


def fixture(root, groups):
    rng = random.Random(42)
    counts = {name: [0, 0] for name in HEADS}
    paths = [root / "train.csv", root / "validation.csv"]
    with paths[0].open("w", newline="") as a, paths[1].open("w", newline="") as b:
        writers = [csv.writer(file, lineterminator="\n") for file in (a, b)]
        for writer in writers:
            writer.writerow(["sensor", "x", "y", *HEADS, "m2", "m5", "m9"])
        for sensor in range(groups):
            side = int(sensor % 5 == 0)
            x = rng.randrange(-100, 101)
            for _ in range(2):
                y = rng.randrange(-100, 101)
                failure = 0.9 * x + 0.4 * y + rng.gauss(0, 55)
                observed = rng.choice([1, 2, 3, 3])
                masks = [int(i < observed) for i in range(3)]
                labels = []
                for name, threshold, mask in zip(HEADS, (70, 15, -40), masks):
                    counts[name][side] += mask
                    labels.append(int(failure > threshold) if mask else "?")
                writers[side].writerow([sensor, x, y, *labels, *masks])
    return counts, [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]


def cli(binary, *args):
    result = subprocess.run(
        [binary, "multi-binary", *args], text=True, stdout=subprocess.PIPE,
        check=True, timeout=180,
    )
    return json.loads(result.stdout)


def verify(root, names, scores):
    # Evaluate the probability CSV independently, including missing cells.
    with (root / "validation.csv").open() as a, (root / "predictions.csv").open() as b:
        predictions = csv.DictReader(b)
        assert predictions.fieldnames == ["p_" + n for n in names]
        losses = {n: [] for n in names}
        for labels, predicted in zip(csv.DictReader(a), predictions, strict=True):
            for name in names:
                p = float(predicted["p_" + name])
                assert 0 <= p <= 1
                if labels[name] != "?":
                    losses[name].append(-math.log(p if labels[name] == "1" else 1 - p))
        for name, score in zip(names, scores, strict=True):
            assert name == score["name"] and len(losses[name]) == score["observed"]
            assert abs(statistics.mean(losses[name]) - score["metrics"]["log_loss"]) < 1e-10


def trial(root, binary, shared, counts, digests):
    seconds, peak = 0, 0
    scores, epochs = {}, []
    for names in [HEADS] if shared else [(name,) for name in HEADS]:
        recipe = root / "fit.yaml"
        targets = "".join(f"  - {{name: {n}, mask: m{n[1:]}}}\n" for n in names)
        primary = "w5" if shared else names[0]
        recipe.write_text(
            "version: 1\ndata: {train: train.csv, validation: validation.csv}\n"
            f"schema: {{task: binary, target: {primary}, features: [x, y]}}\n"
            f"targets:\n{targets}"
            "model: {width: 32, blocks: 1}\n"
            "training: {batch_size: 256, threads: 1, seed: 42, epochs: 4, patience: 0}\n"
        )
        model = root / "best.safetensors"
        report = cli(binary, "train", recipe, "-o", model)
        assert report["completed_epochs"] == 4
        assert [report["inputs"][k]["sha256"] for k in ("train", "validation")] == digests
        seconds += report["elapsed_seconds"]
        peak = max(peak, report["peak_rss_mib"])
        epochs.append(report["best_epoch"])
        for head in report["validation"]:
            assert counts[head["name"]][1] == head["observed"]
            scores[head["name"]] = head["metrics"]["log_loss"]
        output = root / "predictions.csv"
        cli(binary, "predict", model, root / "validation.csv", "-o", output)
        verify(root, names, report["validation"])
        output.unlink()
        model.unlink()
    return {"fit_ms": 1000 * seconds, "peak_mib": peak, "log_loss": scores, "epochs": epochs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/tabrivet"))
    parser.add_argument("--groups", type=int, default=10240)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.groups < 100 or args.repeats < 1:
        parser.error("use at least 100 sensor groups and one measured pair")
    records = {"independent": [], "shared": []}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counts, digests = fixture(root, args.groups)
        for i in range(args.repeats + 1):
            for mode in (reversed(records) if i % 2 else records):
                result = trial(root, args.binary.resolve(), mode == "shared", counts, digests)
                if i:
                    records[mode].append(result)
    for trials in records.values():
        assert all(r["log_loss"] == trials[0]["log_loss"] for r in trials)
    print(json.dumps({"groups": args.groups, "observed": counts, "sha256": digests, **records}, indent=2))


if __name__ == "__main__":
    main()
