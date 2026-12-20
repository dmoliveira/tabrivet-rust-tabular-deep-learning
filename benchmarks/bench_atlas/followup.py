"""Exploratory paired follow-up. Requires the original non-compact splits."""
import argparse
import shutil
from time import perf_counter

import numpy as np
import pandas as pd

from collect import SEEDS, dense_fit, digest, encoded, read, references, write
from splits import require, resolve
from study import check_trees
from verify import collect_predictions


def expand(name, frame):
    categorical = []
    if name == "bike":
        frame["commute"] = frame.hr + 24 * frame.workingday
        categorical = ["hr", "mnth", "weekday", "season", "commute"]
    elif name == "housing":
        categorical = ["ocean_proximity"]
        for key in ("total_rooms", "population"):
            frame[key + "_per_household"] = frame[key] / frame.households.replace(0, np.nan)
        frame["bedroom_share"] = frame.total_bedrooms / frame.total_rooms.replace(0, np.nan)
        for key in ("longitude", "latitude"):
            for j in range(8):
                angle = frame[key] * (2 * np.pi / (.08 * 2**j))
                frame[f"{key}_sin{j}"] = np.sin(angle)
                frame[f"{key}_cos{j}"] = np.cos(angle)
    elif name in ("concrete", "mixtures"):
        frame["log_age"] = np.log(frame.age)
        frame["binder"] = frame.cement + frame.slag + frame.ash
        for col in ("water", "cement", "slag"):
            frame[col + "_binder"] = frame[col] / frame.binder
        frame["water_cement"] = frame.water / frame.cement
        frame["aggregate_binder"] = (frame.fine + frame.coarse) / frame.binder
    else:
        require(name == "ecg", "unknown study")
    numeric = [key for key in frame if key not in categorical and key != "target"]
    require(not np.isinf(frame[numeric].to_numpy()).any(), "nonfinite transform")
    return dict(features=numeric, categorical=categorical)


def prepare(source, dest):
    start = perf_counter()
    dest.mkdir()
    info = read(source / "split.json")
    name = info["id"]
    require(name == source.name, "task identity")
    info["missing"] = 0
    for part, record in info["partitions"].items():
        path = source / f"{part}.csv"
        require(digest(path) == record["csv_sha256"], "source split drift")
        table = pd.read_csv(path, float_precision="round_trip")
        y = source / f"{part}.y"
        require(np.array_equal(table.target.to_numpy("<f4"), np.fromfile(y, "<f4")), "targets")
        schema = expand(name, table)
        info["schema"].update(schema)
        info["features"] = len(table.columns) - 1
        info["missing"] += int(table.isna().sum().sum())
        output = dest / path.name
        if name == "ecg":
            shutil.copyfile(path, output)
        else:
            table.to_csv(output, index=False, lineterminator="\n")
        shutil.copyfile(y, dest / y.name)
        record["csv_sha256"] = digest(output)
    info["preparation_s"] = perf_counter() - start
    write(dest / "split.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=resolve)
    parser.add_argument("root", type=resolve)
    for arg in ("previous", "old-xgb", "xgb"):
        parser.add_argument("--" + arg, required=True, type=resolve)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name in ("ecg", "bike", "concrete", "mixtures", "housing"):
        dest = args.root / name
        info = prepare(args.source / name, dest)
        weights = None
        if name == "ecg":
            counts = np.array(info["partitions"]["fit"]["counts"])
            weights = np.sqrt(counts.max() / counts).tolist()
        for seed in SEEDS:
            dense_fit(dest, info, seed, False, class_weights=weights)
        if name == "ecg":
            encoded(dest, info)
        else:
            references(dest, info, include_ramps=False)
        collect_predictions(dest, info, args.previous, include_ramps=False, native_only=name == "ecg")
        if name != "ecg":
            check_trees(args, [dest])
        print(name, "verified", flush=True)


if __name__ == "__main__":
    main()
