"""Resample saved expanded-input errors in whole mixtures or geographic tiles."""
import argparse

import numpy as np

from collect import write
from combined_report import fits, validate as check_deployments
from evidence import BASE, HERE, VERSIONS, check, read
from sensitivity import checked, mixtures, units
from splits import PARTS, resolve
from stability_report import DRAWS, PAIRS, inputs, validate


def groups(folder, task, original, prior):
    for part in PARTS:
        checked(folder / f"{part}.csv", task["partitions"][part]["csv_sha256"])
        check(task["input"]["hashes"][part + ".y"] == original["input"]["hashes"][part + ".y"],
              "different labels from the original split")
    if task["id"] == "housing":
        keys = units(folder, task)
    else:
        keys, origin, exact = mixtures(folder, task)
        check(set(origin) == set(prior["slices"])
              and (task["id"] != "mixtures" or set(origin) == {"new"}), "mixture overlap")
        for key, part in prior["slices"].items():
            mask = origin == key
            seen = {k for k, take in zip(keys, mask, strict=True) if take}
            check((len(seen), mask.sum(), exact[mask].sum()) ==
                  (part["units"], part["rows"], part["exact"]), "mixture membership")
    lookup = {}
    index = np.fromiter((lookup.setdefault(k, len(lookup)) for k in keys), dtype=np.int64)
    check(len(lookup) == prior["units"] and len(index) == task["partitions"]["test"]["rows"],
          "test group alignment")
    return index


def score_files(args, task, models, index):
    """Verify each saved score file before using it in a group comparison."""
    name = task["id"]
    folder = args.expanded / name
    y = np.fromfile(checked(folder / "test.y", task["input"]["hashes"]["test.y"]), "<f4").astype(float)
    check(y.shape == index.shape and np.isfinite(y).all(), "test targets")
    for key, fits_for_model in models.items():
        engine = "tree" if key in VERSIONS else "native"
        root = args.combined / engine / name if key in ("ramps", "3.2.0") else folder
        for fit in fits_for_model:
            path = root / f'{engine}-{fit["seed"]}' / "score.bin"
            prediction = np.fromfile(checked(path, fit["answers_sha256"]), "<f8")
            check(prediction.shape == y.shape and np.isfinite(prediction).all(), "test prediction")
            squared = (y - prediction) ** 2
            check(abs(np.sqrt(squared.mean()) - fit["metrics"]["rmse"]) <= 1e-10, "full RMSE drift")
            yield key, fit, y, prediction


def sample(name, counts, sums):
    count = len(counts)
    rng = np.random.default_rng(20261220 + BASE.index(name))
    # Row i records how often each whole unit occurs in paired draw i.
    copies = np.stack([np.bincount(rng.integers(count, size=count), minlength=count) for _ in range(DRAWS)])
    rows = copies @ counts
    full, draws, omission, equal = {}, {}, {}, {}
    for key, errors in sums.items():
        total = errors.sum(axis=0)
        full[key] = np.sqrt(total / counts.sum()).mean()
        draws[key] = np.sqrt((copies @ errors) / rows[:, None]).mean(axis=1)
        omission[key] = np.sqrt((total - errors) / (counts.sum() - counts)[:, None]).mean(axis=1)
        equal[key] = np.sqrt((errors / counts[:, None]).mean(axis=0)).tolist()
    pairs = {}
    for key, (model, ref) in PAIRS.items():
        gap = full[ref] - full[model]
        middle = np.quantile(draws[ref] - draws[model], [.025, .975], method="linear")
        one = omission[ref] - omission[model]
        pairs[key] = dict(gap=float(gap), middle=middle.tolist(),
                          omission=[float(one.min()), float(one.max())], lost=int((one * gap <= 0).sum()))
    return dict(units=count, equal=equal, pairs=pairs)


def collect(args):
    check(np.__version__ == "2.3.5" and not args.output.exists(), "NumPy version or existing output")
    study, combined = read(HERE / "results.json"), read(HERE / "combined.json")
    check_deployments(combined, study, published=True)
    prior = read(HERE / "sensitivity.json")
    data = dict(inputs=inputs(), draws=DRAWS, numpy=np.__version__, tasks={})
    deployments = {}
    for name, group in combined["tasks"].items():
        task, original = study["followup"][name], study["main"][name]
        folder = args.expanded / name
        index = groups(folder, task, original, prior["tasks"][name])
        deployments[name] = fits(task, group)
        errors = {k: [] for k in deployments[name]}
        for key, _, y, prediction in score_files(args, task, deployments[name], index):
            errors[key].append(np.bincount(index, weights=(y - prediction) ** 2))
        sums = {key: np.stack(values, axis=1) for key, values in errors.items()}
        data["tasks"][name] = sample(name, np.bincount(index), sums)
        print(name, len(index), "rows,", data["tasks"][name]["units"], "units", flush=True)
    validate(data, deployments)
    write(args.output, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("expanded", "combined", "output"):
        cli.add_argument(arg, type=resolve)
    collect(cli.parse_args())
