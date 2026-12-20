"""Independently bind checkpoints to the runtime, seed and complete test predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy


def trees(xgb, task, source, folder):
    from linear import matrix

    k, width = task["classes"], task["input"]["width"]
    test = matrix(source / "test", width)
    params = dict(device="cpu", nthread=1, tree_method="hist", base_score=.5, eta=.1,
                  max_depth=6, subsample=.9, colsample_bytree=.9,
                  objective={0: "reg:squarederror", 2: "binary:logistic"}.get(k, "multi:softprob"))
    if k > 2:
        params["num_class"] = k
    if xgb.__version__ == "3.2.0":
        train = xgb.DMatrix(matrix(source / "fit", width),
                            label=np.fromfile(source / "fit.y", "<f4"), nthread=1)
    result = {}
    for ref in task["runs"]:
        if ref["engine"] != "tree":
            continue
        seed = ref["seed"]
        path = folder / f"tree-{seed}/trees.ubj"
        model = xgb.Booster(params={"nthread": 1}, model_file=path)
        # A selected UBJ slice does not identify the training seed. Verify
        # its first round independently, including all multiclass trees.
        if xgb.__version__ == "3.2.0":
            first = xgb.train(dict(params, seed=seed), train, num_boost_round=1)
            if first.save_raw(raw_format="ubj") != model[:1].save_raw(raw_format="ubj"):
                raise ValueError(f"wrong first round for {task['id']} seed {seed}")
        raw = model.inplace_predict(test).astype("<f8")
        values = np.column_stack([1 - raw, raw]) if k == 2 else raw
        result[seed] = [digest(path), hashlib.sha256(values.tobytes()).hexdigest()]
    return result


def linear_scores(task, source, folder):
    from linear import main

    # The worker creates files exclusively. Use a fresh output and link only
    # the encoded test arrays and the checkpoint under examination.
    with TemporaryDirectory(dir=folder) as scratch:
        root = Path(scratch) / task["id"]
        dest = root / "linear"
        dest.mkdir(parents=True)
        for file in task["input"]["hashes"]:
            if file.startswith("test.") and file != "test.y":
                (root / file).symlink_to(source / file)
        model = folder / "linear/model.npz"
        (dest / model.name).symlink_to(model)
        main("score", root, task["input"]["width"], task["classes"])
        return [digest(model), digest(dest / "score.bin")]


def digest(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("xgb", type=Path)
    cli.add_argument("--sklearn", type=Path)
    args = cli.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    if args.sklearn:
        sys.path.insert(0, str(args.sklearn.resolve()))
    import sklearn

    sys.path.insert(0, str(args.xgb.resolve()))
    import xgboost

    from refit_report import TASKS

    main = json.loads((here / "results.json").read_bytes())["main"]
    result = dict(version=xgboost.__version__, library=digest(Path(xgboost.core._LIB._name)),
                  sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, tasks={})
    for name in TASKS:
        source = args.study.resolve() / name
        output = args.output.resolve()
        result["tasks"][name] = dict(tree=trees(xgboost, main[name], source, output / "tree" / name),
                                     linear=linear_scores(main[name], source, output / "linear" / name))
    print(json.dumps(result, allow_nan=False))
