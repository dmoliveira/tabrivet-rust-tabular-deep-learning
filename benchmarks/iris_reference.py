# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "scipy==1.18.1", "scikit-learn==1.10.0",
#   "xgboost==3.4.1", "threadpoolctl==3.8.0",
# ]
# ///
"""Score TabRivet and XGBoost trees on identical Iris classification splits."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from pairs import export_pair
from sklearn.metrics import accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

DATA = Path("examples/iris")
SEEDS = (7, 41, 42)  # Include the example configuration's seed.


def table(schema, split):
    rows = np.genfromtxt(DATA / f"{split}.csv", names=True, delimiter=",")
    features = schema["features"]
    if {"virginica", "species"}.intersection(features):
        raise ValueError("Neither Iris label may be an input")
    return np.column_stack([rows[f] for f in features]), rows[schema["target"]].astype(int)


def scores(y, probabilities):
    p = probabilities.astype(np.float64)
    if p.shape[0] != len(y) or not np.allclose(p.sum(axis=1), 1) or np.any(p < 0):
        raise ValueError("Invalid probability matrix")
    p /= p.sum(axis=1, keepdims=True)
    labels = p.argmax(axis=1)
    return log_loss(y, p), accuracy_score(y, labels), f1_score(y, labels, average="macro")


def compare(task, args, work, writer):
    recipe = (DATA / f"{task}.toml").read_text()
    config = tomllib.loads(recipe)
    schema = config["schema"]
    x, y = table(schema, "train")
    validation = table(schema, "validation")
    metric = "logloss" if task == "binary" else "mlogloss"
    for seed in SEEDS:
        path = work / f"{task}-{seed}.toml"
        path.write_text(recipe.replace(f"seed = {config['training']['seed']}", f"seed = {seed}"))
        if tomllib.loads(path.read_text())["training"]["seed"] != seed:
            raise ValueError("Failed to set the TabRivet seed")
        run = path.with_suffix("")
        fit = subprocess.check_output([args.cli, "train", path, "--run", run, "--quiet"])
        epoch = json.loads(fit)["best"]["epoch"]
        trees = XGBClassifier(
            booster="gbtree", learning_rate=0.05, n_estimators=2000, early_stopping_rounds=50,
            eval_metric=metric, device="cpu", n_jobs=1, random_state=seed,
        )
        trees.fit(x, y, eval_set=[validation], verbose=False)
        for split in (["validation", "test"] if args.include_test else ["validation"]):
            features, labels = validation if split == "validation" else table(schema, "test")
            output = run / f"{split}.csv"
            subprocess.run([
                args.cli, "predict", run / "best.safetensors", DATA / f"{split}.csv",
                "--output", output,
            ], check=True, stdout=subprocess.DEVNULL)
            neural = np.loadtxt(output, delimiter=",", skiprows=1)[:, 1:]
            tree = trees.predict_proba(features)
            if neural.shape != tree.shape or not np.array_equal(
                trees.classes_, np.arange(tree.shape[1])
            ):
                raise ValueError("Class columns do not match")
            quality = {}
            for name, step, p in (
                ("TabRivet", epoch, neural),
                ("XGBoost", trees.best_iteration + 1, tree),
            ):
                metrics = scores(labels, p)
                quality[name] = dict(zip(("log_loss", "accuracy", "macro_f1"), metrics, strict=True))
                writer.writerow([task, seed, split, name, step, *metrics])
            if split == "validation" and args.export_pairs:
                export_pair(args.export_pairs, task, seed, run, epoch, trees, features,
                            neural, tree, quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Also score the frozen test split")
    parser.add_argument("--cli", default="target/release/tabrivet")
    parser.add_argument("--export-pairs", type=Path, help="Keep validation models for native timing")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "seed", "split", "model", "selected_round_or_epoch",
                     "log_loss", "accuracy", "macro_f1"])
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        work = Path(tmp)
        for split in ("train", "validation"):
            shutil.copyfile(DATA / f"{split}.csv", work / f"{split}.csv")
        for task in ("binary", "multiclass"):
            compare(task, args, work, writer)


if __name__ == "__main__":
    main()
