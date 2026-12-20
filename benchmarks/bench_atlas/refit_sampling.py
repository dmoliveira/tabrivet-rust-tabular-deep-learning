"""Isolate row and column sampling in one Python wheel. No test rows or model selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def fit(xgb, data, seed, rows, columns, rounds):
    params = dict(device="cpu", nthread=1, seed=seed, tree_method="hist", objective="reg:squarederror",
                  base_score=0.5, eta=0.1, max_depth=6, subsample=rows, colsample_bytree=columns)
    return xgb.train(params, data, num_boost_round=rounds)


def cover(model):
    # With unit weights and square error each included row contributes one.
    tree = json.loads(model.get_dump(dump_format="json", with_stats=True)[0])
    value = tree["cover"]
    if value != int(value):
        raise ValueError("non-integer cover")
    return int(value)


def tiny(xgb):
    result = {}
    for rate in (1.0, 0.9):
        counts = []
        for n in (1, 2, 3):
            y = np.arange(n, dtype=np.float32)
            data = xgb.DMatrix(y[:, None], label=y, nthread=1)
            model = fit(xgb, data, 42, rate, 1.0, 1)
            counts.append(cover(model))
        result[str(rate)] = dict(cover=counts, last=float(model.predict(data)[-1]))
    return result


def concrete(xgb, source, trees):
    x = lambda key: np.fromfile(source / f"{key}.f32", "<f4").reshape(-1, 16)
    train = xgb.DMatrix(x("fit"), label=np.fromfile(source / "fit.y", "<f4"), nthread=1)
    valid = xgb.DMatrix(x("valid"), nthread=1)
    result = {}
    for seed in (42, 7, 123):
        saved = xgb.Booster(params={"nthread": 1}, model_file=trees / f"tree-{seed}/trees.ubj")
        trial = {}
        for key, rows, columns in (("full", 1, 1), ("rows", .9, 1), ("columns", 1, .9), ("both", .9, .9)):
            model = fit(xgb, train, seed, rows, columns, 5)
            outputs = []
            for n in range(1, 6):
                values = model.predict(valid, iteration_range=(0, n))
                if not np.isfinite(values).all() or len(values) != 128:
                    raise ValueError("invalid validation output")
                if key == "both" and not np.array_equal(values, saved.predict(valid, iteration_range=(0, n))):
                    raise ValueError("Python did not reproduce the first five validation predictions")
                outputs.append(hashlib.sha256(values.astype("<f4")).hexdigest())
            trial[key] = dict(cover=cover(model), hashes=outputs)
        result[str(seed)] = trial
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("--concrete", type=Path, nargs=2, metavar=("INPUTS", "FITS"))
    args = cli.parse_args()
    sys.path.insert(0, str(args.wheel.resolve()))
    import xgboost

    result = dict(version=xgboost.__version__, tiny=tiny(xgboost))
    if args.concrete:
        result["concrete"] = concrete(xgboost, *args.concrete)
    print(json.dumps(result, allow_nan=False))
