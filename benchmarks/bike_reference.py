# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.2",
#   "scikit-learn==1.10.0", "catboost==1.2.10", "xgboost==3.4.1",
#   "lightgbm==4.7.0", "threadpoolctl==3.8.0",
# ]
# ///
"""Independent reference estimators only. TabRivet itself runs as a native binary."""
import argparse
import json
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from pairs import export_pair
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

DATA = Path("data/bike")
SEEDS = (7, 41, 2026)


def table(split):
    frame = pd.read_csv(DATA / f"{split}.csv")
    y = frame.pop("cnt").to_numpy(dtype=np.float64)
    assert not {"casual", "registered", "instant", "dteday"} & set(frame)
    assert len(frame.columns) == 61
    return frame, y


def fit_references(train, val, seed):
    x, y = train
    common = {"learning_rate": 0.05, "n_estimators": 2000, "n_jobs": 1, "random_state": seed}
    xgb = XGBRegressor(**common, booster="gbtree", early_stopping_rounds=50, eval_metric="rmse")
    xgb.fit(x, y, eval_set=[val], verbose=False)
    gbm = lgb.LGBMRegressor(**common, verbosity=-1, metric="rmse")
    gbm.fit(x, y, eval_X=val[0], eval_y=val[1], callbacks=[lgb.early_stopping(50, verbose=False)])
    cat = CatBoostRegressor(
        learning_rate=0.05, iterations=2000, random_seed=seed, thread_count=1,
        loss_function="RMSE", allow_writing_files=False, verbose=False,
    )
    cat.fit(x, y, eval_set=val, early_stopping_rounds=50, use_best_model=True)
    return {
        "XGBoost": (xgb.best_iteration + 1, xgb),
        "LightGBM": (gbm.best_iteration_, gbm),
        "CatBoost": (cat.tree_count_, cat),
    }


def measure(name, seed, split, step, y, predictions):
    scores = {"rmse": root_mean_squared_error(y, predictions), "mae": mean_absolute_error(y, predictions)}
    print(json.dumps({
        "model": name, "seed": seed, "split": split, "selected_round_or_epoch": int(step),
        **scores,
    }), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Score the frozen test split too")
    parser.add_argument("--cli", default="target/release/tabrivet")
    parser.add_argument("--export-pairs", type=Path, help="Keep validation models for native timing")
    args = parser.parse_args()
    train, val = table("train"), table("validation")
    assert len(train[1]) == 13003 and len(val[1]) == 2208
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        for seed in SEEDS:
            run = Path(tmp) / str(seed)
            result = subprocess.check_output([
                args.cli, "train", DATA / f"seed-{seed}.toml", "--run", run, "--quiet"
            ])
            epoch = json.loads(result)["best"]["epoch"]
            references = fit_references(train, val, seed)
            for split in (["validation", "test"] if args.include_test else ["validation"]):
                x, y = val if split == "validation" else table("test")
                predictions = {}
                quality = {}
                for name, (step, estimator) in references.items():
                    predictions[name] = estimator.predict(x).astype(np.float64)
                    quality[name] = measure(name, seed, split, step, y, predictions[name])
                out = run / f"{split}.csv"
                subprocess.run([
                    args.cli, "predict", run / "best.safetensors", DATA / f"{split}.csv",
                    "--output", out, "--batch-size", "128",
                ], check=True, stdout=subprocess.DEVNULL)
                neural = pd.read_csv(out)["prediction"].to_numpy()
                quality["TabRivet"] = measure("TabRivet", seed, split, epoch, y, neural)
                if split == "validation" and args.export_pairs:
                    config = tomllib.loads((DATA / f"seed-{seed}.toml").read_text())
                    if list(x.columns) != config["schema"]["features"]:
                        raise ValueError("Feature order differs between predictors")
                    export_pair(args.export_pairs, "regression", seed, run, epoch,
                                references["XGBoost"][1], x, neural, predictions["XGBoost"], quality)


if __name__ == "__main__":
    main()
