"""Freeze the same two validation-selected models and rows for native timing."""
import hashlib
import json
import shutil

import numpy as np


def digest(file):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def export_pair(root, task, seed, run, epoch, estimator, x, neural, tree, quality):
    if estimator.booster != "gbtree":
        raise ValueError("The paired reference must use boosted decision trees")
    pair = root / f"{task}-{seed}"
    pair.mkdir(parents=True, exist_ok=False)
    rounds = int(estimator.best_iteration + 1)
    # Raw Booster.predict uses all stored rounds. Exclude the patience window.
    best = estimator.get_booster()[:rounds]
    if best.num_boosted_rounds() != rounds:
        raise ValueError("Unexpected number of boosting rounds")
    best.save_model(pair / "trees.ubj")
    shutil.copyfile(run / "best.safetensors", pair / "best.safetensors")
    inputs = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(inputs).all():
        raise ValueError("These comparison datasets should have finite features")
    inputs.tofile(pair / "input.f32")
    classes = 0 if task == "regression" else len(estimator.classes_)
    for name, values in [("TabRivet", neural), ("XGBoost", tree)]:
        scores = np.asarray(values, dtype="<f8").reshape(len(inputs), max(1, classes))
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite {name} reference")
        np.save(pair / f"{name}.npy", scores, allow_pickle=False)
    metadata = {
        "task": task, "seed": seed, "rows": len(inputs), "features": inputs.shape[1],
        "classes": classes, "TabRivet": epoch, "XGBoost": rounds, "quality": quality,
        "sha256": {f.name: digest(f) for f in sorted(pair.iterdir())},
    }
    (pair / "pair.json").write_text(json.dumps(metadata, indent=2) + "\n")
