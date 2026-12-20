"""Check saved Rust/XGBoost exports independently via a specified Python wheel."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from collect import seeds, read, require, write
from linear import matrix
from verify import compare


def verify(xgb, folder, selected=()):
    info = read(folder / "split.json")
    width = read(folder / "encoded.json")["width"]
    k = info["classes"]
    test = matrix(folder / "test", width)
    checks = []
    for seed in selected or seeds(info["id"]):
        dest = folder / f"tree-{seed}"
        tree = xgb.Booster(params={"nthread": 1}, model_file=dest / "trees.ubj")
        fit = read(dest / "fit.json")
        require(tree.num_boosted_rounds() == fit["selected"] and tree.num_features() == width,
                "wrong tree slice or width")
        raw = tree.inplace_predict(test).astype(np.float64)
        pred = np.column_stack([1 - raw, raw]) if k == 2 else raw.reshape(-1, max(1, k))
        answer = np.fromfile(dest / "score.bin", dtype="<f8").reshape(-1, max(1, k))
        checks.append(dict(seed=seed, **compare(pred, answer, k)))
    return dict(version=xgb.__version__, checks=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("version", choices=["3.4.1", "3.2.0"])
    cli.add_argument("wheel", type=Path, help="directory containing the unpacked Python package")
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, action="append")
    args = cli.parse_args()
    sys.path.insert(0, str(args.wheel))
    import xgboost

    require(xgboost.__version__ == args.version, "runtime version")
    for folder in args.folders:
        result = verify(xgboost, folder, args.seed)
        write(folder / f"xgb-{args.version}.json", result)
        print(folder.name, json.dumps(result), flush=True)
