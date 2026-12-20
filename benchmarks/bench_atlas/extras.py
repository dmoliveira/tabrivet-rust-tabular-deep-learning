"""Dense, local-only Bench Atlas adapters for pinned raw archives."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

if __package__:
    from .splits import PARTS, digest, grouped, require
else:
    from splits import PARTS, digest, grouped, require


EXTRAS = ["adult", "ecg", "energy_heat", "energy_cool", "ames", "mol"]
PINS = {
    "adult": ("uci-2", "adult.zip", 620237,
              "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"),
    "ecg": ("ecg5000", "ECG5000.zip", 10614407,
            "41f6de20ac895e9ce31753860995518951f1ed42a405d0e51c909d27e3b3c5a4"),
    "energy": ("uci-242", "energy.zip", 76321,
               "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351"),
    "ames": ("kaggle", "house-prices-advanced-regression-techniques.zip", 203809,
             "65f769a9157a2581671957ed08da8a8162d53e67b4e9970ee856b634deb11d9f"),
    "mol": ("ogbg-molhiv", "hiv.zip", 2062527,
            "47d747664b9e1653de5aac99bf26c015d88a3daa474f5a32f3fe5c014111375b"),
}
SIZES = {"adult": (27676, 4885, 16281), "ecg": (425, 75, 4500),
         "energy": (448, 128, 192), "ames": (992, 176, 292), "mol": (32901, 4113, 4113)}


def _adult(z):
    columns = ("age workclass fnlwgt education education_num marital_status occupation "
               "relationship race sex capital_gain capital_loss hours_per_week native_country target")
    frames = []
    for file, rows, positives in (("adult.data", 32561, 7841), ("adult.test", 16281, 3846)):
        frame = pd.read_csv(z.open(file), header=None, skipinitialspace=True, comment="|",
                            keep_default_na=False, na_values=["?"])
        require(frame.shape == (rows, 15), "Adult shape")
        frame.columns = columns.split()
        labels = frame.target.str.strip().str.removesuffix(".")
        frame["target"] = labels.map({"<=50K": 0, ">50K": 1})
        require(frame.target.notna().all() and frame.target.sum() == positives, "Adult labels")
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    ix = np.arange(len(df))
    outer = ix[:32561]
    fit, valid = train_test_split(outer, test_size=0.15, random_state=42,
                                  stratify=df.target.iloc[outer])
    return df, (fit, valid, ix[32561:]), None, "UCI adult.test"


def _ecg(z):
    frames = []
    for part, counts in (("TRAIN", [292, 177, 10, 19, 2]), ("TEST", [2627, 1590, 86, 175, 22])):
        values = np.loadtxt(z.open(f"ECG5000_{part}.txt"))
        require(values.shape == (sum(counts), 141), "ECG shape")
        labels = values[:, 0]
        require(np.array_equal(np.sort(labels), np.repeat(np.arange(1, 6), counts)), "ECG labels")
        frame = pd.DataFrame(values[:, 1:], columns=[f"t{i}" for i in range(140)])
        frame["target"] = labels.astype(int) - 1
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    y = frames[0].target.to_numpy()
    # Ordinary proportional rounding can allocate both class-5 beats to fit.
    rare = np.random.RandomState(42).permutation(np.flatnonzero(y == 4))
    common = np.flatnonzero(y != 4)
    fit, valid = train_test_split(common, test_size=74, random_state=42, stratify=y[common])
    return df, (np.r_[fit, rare[0]], np.r_[valid, rare[1]], np.arange(500, 5000)), None, "UCR TEST"


def _energy(z, name):
    with ZipFile(BytesIO(z.read("ENB2012_data.xlsx"))) as book:
        strings = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        header = [t.text for t in strings.findall(".//{*}t")]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//{*}row"):
        cells = [c for c in row.findall("{*}c") if c.find("{*}v") is not None]
        if not cells:
            continue
        require([c.get("r") for c in cells] == [f"{col}{len(rows)+1}" for col in "ABCDEFGHIJ"],
                "Energy cell alignment")
        rows.append([c.findtext("{*}v") for c in cells])
    columns = "X1 X2 X3 X4 X5 X6 X7 X8 Y1 Y2".split()
    require(len(rows) == 769 and [header[int(i)] for i in rows[0]] == columns, "Energy sheet")
    values = np.asarray(rows[1:], dtype=float)
    df = pd.DataFrame(values[:, :8], columns=columns[:8])
    df["target"] = values[:, 8 if name == "energy_heat" else 9]
    groups = df.groupby(columns[:5], sort=True).ngroup().to_numpy()
    require(np.array_equal(np.bincount(groups), np.full(12, 64)), "Energy shapes")
    outer, test = next(GroupKFold(n_splits=5).split(df, groups=groups))
    fit, valid = grouped(outer, groups, 0.15)
    require(not np.intersect1d(groups[fit], groups[valid]).size and
            not np.intersect1d(groups[outer], groups[test]).size, "Energy geometry leakage")
    return df, (fit, valid, test), groups, "geometry GroupKFold 1/5"


def _ames(z):
    df = pd.read_csv(z.open("train.csv"), keep_default_na=False, na_values=["NA"],
                     dtype={"MSSubClass": object})
    ids = df.pop("Id")
    blind = pd.read_csv(z.open("test.csv"), usecols=["Id"]).Id
    require(df.shape == (1460, 80) and len(blind) == 1459 and
            np.array_equal(np.sort(np.r_[ids, blind]), np.arange(1, 2920)), "Ames IDs")
    price = df.pop("SalePrice")
    require((price > 0).all(), "Ames price")
    df["target"] = np.log(price)
    outer, test = train_test_split(np.arange(len(df)), test_size=292, random_state=42)
    fit, valid = train_test_split(np.sort(outer), test_size=0.15, random_state=42)
    return df, (fit, valid, np.sort(test)), None, "labelled train.csv random 80/20 seed 42"


def _mol(z):
    def table(member, rows, width=1):
        a = pd.read_csv(z.open(f"hiv/{member}.csv.gz"), compression="gzip", header=None,
                        dtype=np.int32).to_numpy()
        require(a.shape == (rows, width), f"MolHIV {member} shape")
        return a[:, 0] if width == 1 else a

    n = 41127
    parts = tuple(table(f"split/scaffold/{part}", size)
                  for part, size in zip(("train", "valid", "test"), SIZES["mol"], strict=True))
    nodes = table("raw/num-node-list", n)
    edges = table("raw/num-edge-list", n)
    require(nodes.min() > 0 and edges.min() > 0 and nodes.sum() == 1049163 and
            edges.sum() == 1129688, "MolHIV graph sizes")
    endpoints = table("raw/edge", edges.sum(), 2)
    require(endpoints.min() >= 0 and (endpoints < np.repeat(nodes, edges)[:, None]).all(),
            "MolHIV edge outside molecule")
    features = {"atoms": nodes, "bonds": edges, "mean_degree": 2 * edges / nodes}

    def histogram(values, sizes, fields):
        # Fixed OGB codes, never a vocabulary inferred from the held-out graphs.
        starts = np.cumsum(sizes) - sizes
        for col, (field, codes) in enumerate(fields):
            for code in codes:
                features[f"{field}_{code}"] = np.add.reduceat(values[:, col] == code, starts)

    atoms = table("raw/node-feat", nodes.sum(), 9)
    bonds = table("raw/edge-feat", edges.sum(), 3)
    histogram(atoms, nodes, [
        ("element", (0, 4, 5, 6, 7, 8, 13, 14, 15, 16, 34, 52)), ("chirality", (1, 2, 3)),
        ("degree", range(11)), ("charge", range(11)), ("hydrogens", range(9)),
        ("radicals", range(1, 5)), ("hybrid", range(6)), ("aromatic", (1,)), ("ring", (1,)),
    ])
    histogram(bonds, edges, [("bond", range(5)), ("stereo", range(1, 6)), ("conjugated", (1,))])
    df = pd.DataFrame(features)
    df["target"] = table("raw/graph-label", n)
    require(df.target.isin([0, 1]).all() and df.target.sum() == 1443, "MolHIV labels")
    return df, parts, None, "OGB scaffold train/valid/test"


def prepare_extra(name, data, folder):
    """Prepare one raw-only task in a new directory using the dense splits contract."""
    require(name in EXTRAS, "unknown extra task")
    start = perf_counter()
    source = name.split("_")[0]
    revision, filename, size, sha = PINS[source]
    raw = data / "raw" / source / revision
    files = json.loads((raw / "receipt.json").read_bytes())["files"]
    require(len(files) == 1 and Path(files[0]["path"]).name == filename and
            files[0]["bytes"] == size and files[0]["sha256"] == sha, f"{source} receipt drift")
    path = raw / filename
    require(path.stat().st_size == size and digest(path) == sha, f"{source} archive drift")
    with ZipFile(path) as z:
        if source == "energy":
            df, parts, groups, outer = _energy(z, name)
        else:
            reader = {"adult": _adult, "ecg": _ecg, "ames": _ames, "mol": _mol}[source]
            df, parts, groups, outer = reader(z)

    require(tuple(map(len, parts)) == SIZES[source] and
            np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(df))), "split coverage")
    fit, valid, test = parts
    fit = np.random.RandomState(42).permutation(np.sort(fit))
    valid = np.sort(valid)
    inputs = df.drop(columns="target")
    numeric = list(inputs.select_dtypes(include="number"))
    cat = [c for c in inputs if c not in numeric]
    missing = int(inputs.isna().sum().sum())
    require(missing == {"adult": 6465, "ames": 6965}.get(source, 0) and
            not np.isinf(inputs[numeric].to_numpy()).any() and np.isfinite(df.target).all(),
            "missing or nonfinite values")
    hashes = pd.util.hash_pandas_object(inputs, index=False).to_numpy()
    classes = {"adult": 2, "ecg": 5, "mol": 2}.get(source, 0)
    schema = dict(task={0: "regression", 2: "binary", 5: "multiclass"}[classes],
                  target="target", features=numeric, categorical=cat)
    if classes > 2:
        schema["classes"] = classes
    info = dict(id=name, revision=revision, features=len(inputs.columns), classes=classes,
                primary={0: "rmse", 2: "auc", 5: "macro_f1"}[classes], missing=missing,
                source_bytes=size, source_sha256=[sha], outer=outer,
                test_matching_outer_train=int(np.isin(hashes[test], hashes[np.r_[fit, valid]]).sum()),
                validation_matching_fit=int(np.isin(hashes[valid], hashes[fit]).sum()),
                partitions={}, schema=schema)
    folder.mkdir()
    for part, ix in zip(PARTS, (fit, valid, test), strict=True):
        frame = df.iloc[ix]
        item = dict(rows=len(ix), ordered_ids_sha256=hashlib.sha256(ix.astype("<i8")).hexdigest())
        if groups is not None:
            item["groups"] = len(np.unique(groups[ix]))
        if classes:
            counts = np.bincount(frame.target, minlength=classes)
            require(len(counts) == classes and counts.min() > 0, "class coverage")
            item["counts"] = counts.tolist()
        frame.target.to_numpy(dtype="<f4").tofile(folder / f"{part}.y")
        csv = folder / f"{part}.csv"
        frame.to_csv(csv, index=False, lineterminator="\n")
        item["csv_sha256"] = digest(csv)
        info["partitions"][part] = item
    if name == "adult":
        inputs.iloc[test][["sex", "race"]].to_csv(folder / "groups.csv", index=False, lineterminator="\n")
    info["preparation_s"] = perf_counter() - start
    (folder / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
