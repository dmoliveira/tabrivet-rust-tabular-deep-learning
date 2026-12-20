"""Check the four-week Olist recipes and independently reconstruct the Rust ramp channels."""
import hashlib
import json

import numpy as np
import pandas as pd

from collect import run
from evidence import SEEDS, check, sha
from ieee_report import rows
from olist_wait_report import first_run
from splits import PARTS, recipe


def check_scalar(folder, info, arm):
    """Removing the ramp map must give the exact original training configuration."""
    ref = first_run()["arms"][arm]
    check(info["partitions"] == ref["partitions"] and info["exclusions"] == ref["exclusions"]
          and all(sha(folder / f"{p}.y") == ref["input"]["hashes"][f"{p}.y"] for p in PARTS),
          "changed four-week inputs")
    for run in rows(ref, "native"):
        config = recipe(info, run["seed"], False)
        schema = config["schema"]
        check(schema.pop("piecewise_bins") == dict.fromkeys(schema["features"], 16), "bin count")
        raw = json.dumps(config, allow_nan=False, indent=2) + "\n"
        check(hashlib.sha256(raw.encode()).hexdigest() == run["fit"]["recipe_sha256"], "changed scalar recipe")


def check_encoding(folder, info, width):
    features = info["schema"]["features"]

    def numbers(part):
        # Parse the exported decimals as float32, then interpolate in float64.
        frame = pd.read_csv(folder / f"{part}.csv", usecols=features, float_precision="round_trip")
        return frame[features].to_numpy(dtype=np.float32).astype(np.float64)

    fit = numbers("fit")
    edges = [np.unique(q) for q in np.quantile(fit, np.linspace(0, 1, 17), axis=0, method="linear").T]
    sizes = {name: max(1, len(e) - 1) for name, e in zip(features, edges, strict=True)}
    for seed in SEEDS:
        with (folder / f"native-{seed}/best.safetensors").open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            check(0 < length < 1 << 24, "invalid model header")
            meta = json.loads(f.read(length))["__metadata__"]
        profile = json.loads(meta["tabrivet"])["profile"]
        check(profile["piecewise_edges"] == [dict(feature=i, edges=e.tolist()) for i, e in enumerate(edges)],
              "saved knots differ from training quantiles")
    clipped = {}
    for part in PARTS:
        raw = fit if part == "fit" else numbers(part)
        encoded = np.fromfile(folder / f"{part}.f32", "<f4").reshape(len(raw), width)
        cursor = 0
        outside = np.zeros(len(raw), dtype=bool)
        counts = {}
        for name, x, knots in zip(features, raw.T, edges, strict=True):
            below, above = x < knots[0], x > knots[-1]
            outside |= below | above
            counts[name] = [int(below.sum()), int(above.sum())]
            if len(knots) == 1:
                expected = np.zeros((len(raw), 1))
            else:
                expected = np.clip((x[:, None] - knots[:-1]) / np.diff(knots), 0, 1)
            end = cursor + expected.shape[1]
            check(np.array_equal(encoded[:, cursor:end], expected.astype(np.float32)), f"{part} ramp drift")
            cursor = end
        check(not np.any(encoded[:, cursor:cursor + len(features)]), "unexpected missing flag")
        clipped[part] = dict(rows=int(outside.sum()), columns=counts)
    return dict(widths=sizes, clipped=clipped)


def check_auditor(cli, study, arms):
    """The post-training diagnostic may use a newer CLI than the original label audit."""
    for key, task in arms.items():
        folder = study / key
        for r in rows(task, "native"):
            model = folder / f'native-{r["seed"]}/best.safetensors'
            for part, p in task["partitions"].items():
                report = run(cli, "audit-ramps", model, folder / f"{part}.csv")
                clipped = task["ramps"]["clipped"][part]
                expected = clipped["columns"]
                cols = report["columns"]
                check(report["content_sha256"] == r["fit"]["content_sha256"]
                      and report["input"] == dict(rows=p["rows"], sha256=p["csv_sha256"])
                      and report["clipped_rows"] == clipped["rows"]
                      and report["clipped_values"] == sum(map(sum, expected.values()))
                      and [c["name"] for c in cols] == list(expected)
                      and all(c["missing"] == 0 and c["width"] == task["ramps"]["widths"][c["name"]]
                              and [c["below_train_min"], c["above_train_max"]] == expected[c["name"]]
                              for c in cols), f"{key}/{part}: Rust clipping audit mismatch")
    print("Checked the saved ramp ranges for all six models on fit, validation and test")
