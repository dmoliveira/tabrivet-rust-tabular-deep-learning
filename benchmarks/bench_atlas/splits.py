"""Read verified Bench Atlas exports in place. All generated data stays in scratch."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from atlas_paths import resolve

PROFILES = "260d2698139324537d4cf7d5b81667c1847413270818a87bd769d3d1d4609398"
CLASSES = dict(cancer=2, bank=2, fraud=2, fashion=10, cover=7, har=6, news=20, imdb=2)
METRIC = dict(cancer="auc", bank="ap", fraud="ap", fashion="accuracy", cover="accuracy",
              har="macro_f1", imdb="accuracy", news="macro_f1", housing="rmse", concrete="rmse",
              movies="rmse", bike="mae", mixtures="rmse")
RAMPS = {"housing", "concrete", "mixtures", "bike", "bank", "cover"}
TEXT = {"news", "imdb"}
PARTS = ("fit", "valid", "test")
SCALE = ("credit", "santander", "porto", "ieee", "rossmann", "olist", "taxi", "rel",
         "cifar", "arxiv", "esc1", "esc2", "esc3", "esc4", "esc5")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def profiles(atlas):
    path = atlas / "docs/profiles.json"
    require(digest(path) == PROFILES, "expected Bench Atlas 0b742aa profiles")
    return {p["id"]: p for p in json.loads(path.read_bytes())}


def fashion_frame(path):
    # Direct uint8 parsing silently wraps out-of-range pixels. Check each
    # block before narrowing it, including the class column.
    frames = []
    with pd.read_csv(path, keep_default_na=False, chunksize=4096) as blocks:
        for block in blocks:
            values = block.to_numpy(copy=False)
            require(values.size and np.issubdtype(values.dtype, np.integer)
                    and values.min() >= 0 and values.max() <= 255, "expected Fashion-MNIST bytes")
            require(block.target.max() < 10, "invalid Fashion-MNIST class")
            frames.append(block.astype(np.uint8))
    return pd.concat(frames, ignore_index=True)


def read(data, profile):
    name, rev = profile["id"], profile["revision"]
    raw = data / "raw" / name / rev
    files = json.loads((raw / "receipt.json").read_bytes())["files"]
    actual = sorted((f.stat().st_size, digest(f)) for f in
                    (raw / Path(entry["path"]).name for entry in files))
    require(actual == sorted((v["bytes"], v["sha256"]) for v in profile["inputs"]), "source drift")
    base = data / "prepared" / name / rev
    frames, ordinals, groups = [], [], []
    for part in ("train", "test"):
        expected = profile[part]
        for ext in ("csv", "ids", "groups"):
            key = ext + "_sha256"
            if key in expected:
                require(digest(base / f"{part}.{ext}") == expected[key], f"{name} {part}.{ext} drift")
        path = base / f"{part}.csv"
        if name == "fashion":
            frame = fashion_frame(path)
        else:
            frame = pd.read_csv(path, keep_default_na=False, float_precision="round_trip",
                                na_values=[""] if name == "housing" else None)
        ids = np.loadtxt(base / f"{part}.ids", dtype=np.int64)
        require(len(ids) == len(frame) == expected["target"]["rows"], "row count")
        require(frame.shape[1] == profile["features"] + 1 and "target" in frame, "columns")
        if name == "har":
            subject = np.loadtxt(base / f"{part}.groups", dtype=np.int64)
            require(len(subject) == len(frame), "participant count")
            groups.append(subject)
        frames.append(frame)
        ordinals.append(ids)
    ids = np.concatenate(ordinals)
    require(len(np.unique(ids)) == len(ids) == profile["rows"], "overlapping source ordinals")
    if groups:
        require(not np.intersect1d(*groups).size, "participant leakage")
    frame = pd.concat(frames, ignore_index=True)
    require(frame.isna().sum().sum() == profile["missing_cells"], "missingness changed")
    if name in ("imdb", "news", "cover", "har"):
        frame["target"] -= 1
    if name == "bank":
        require("duration" not in frame, "post-call information")
    if name == "bike":
        require(list(frame) == "season yr mnth hr holiday weekday workingday target".split(), "calendar only")
        require(np.all(np.diff(ids) > 0), "hour order")
    if name == "fraud":
        require(frame.Time.is_monotonic_increasing, "time order")
    return frame, ids, np.concatenate(groups) if groups else None, len(frames[0])


def grouped(ix, groups, size):
    train, holdout = next(GroupShuffleSplit(n_splits=1, random_state=42, test_size=size)
                          .split(ix, groups=groups[ix]))
    return ix[train], ix[holdout]


def split(name, df, ids, groups, boundary):
    all_rows = np.arange(len(ids))
    outer, test = all_rows[:boundary], all_rows[boundary:]
    if name in ("concrete", "mixtures"):
        groups = df.groupby(list(df.drop(columns=["age", "target"])), sort=True).ngroup().to_numpy()
        if name == "mixtures":
            outer, test = grouped(np.argsort(ids), groups, 0.2)
    if groups is not None:
        fit, valid = grouped(outer, groups, 0.15)
        require(not np.intersect1d(groups[fit], groups[valid]).size, "validation groups")
        if name != "concrete":
            require(not np.intersect1d(groups[outer], groups[test]).size, "test groups")
    elif name in ("bike", "fraud"):
        cut = int(len(outer) * 0.85)
        if name == "fraud":
            time = df.Time.to_numpy()
            cut = int(np.searchsorted(time, time[cut]))
            require(time[cut - 1] < time[cut] and time[boundary - 1] < time[boundary], "timestamp tie")
        fit, valid = outer[:cut], outer[cut:]
    else:
        labels = df.target.to_numpy()[outer] if name in CLASSES else None
        fit, valid = train_test_split(outer, test_size=0.15, random_state=42, stratify=labels)
        fit.sort()
        valid.sort()
    parts = [np.random.RandomState(42).permutation(fit), valid, test]
    require(np.array_equal(np.sort(np.concatenate(parts)), all_rows), "incomplete split")
    return parts, groups


def matrix(path, x):
    x.sort_indices()
    x.data.astype("<f4").tofile(path.with_suffix(".f32"))
    x.indices.astype("<u4").tofile(path.with_suffix(".col"))
    x.indptr.astype("<u4").tofile(path.with_suffix(".ptr"))


def documents(folder, parts):
    # Match the reference ASCII tokenizer even for non-ASCII capital letters.
    lower = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    tf = TfidfVectorizer(preprocessor=lambda text: text.translate(lower),
                         token_pattern="[a-z0-9_]{2,}", min_df=2, sublinear_tf=True, dtype=np.float32)
    tf.fit(parts[0].text)
    for label, frame in zip(PARTS, parts, strict=True):
        x = tf.transform(frame.text)
        matrix(folder / label, x)
        if label == "test":
            matrix(folder / "probe", x[:64])
    return len(tf.vocabulary_)


def prepare(profile, name, data, folder):
    folder.mkdir()
    start = perf_counter()
    df, ids, groups, boundary = read(data, profile)
    indices, groups = split(name, df, ids, groups, boundary)
    parts = [df.iloc[ix] for ix in indices]
    hashes = pd.util.hash_pandas_object(df.drop(columns="target"), index=False).to_numpy()
    fit, valid, test = indices
    seen = np.isin(hashes[test], hashes[:boundary] if name != "mixtures" else hashes[np.r_[fit, valid]])
    info = dict(id=name, revision=profile["revision"], features=profile["features"],
                classes=CLASSES.get(name, 0), primary=METRIC[name], missing=profile["missing_cells"],
                source_bytes=sum(v["bytes"] for v in profile["inputs"]),
                source_sha256=[v["sha256"] for v in profile["inputs"]],
                outer="mixture groups" if name == "mixtures" else profile["split"],
                test_matching_outer_train=int(sum(seen)),
                validation_matching_fit=int(np.isin(hashes[valid], hashes[fit]).sum()), partitions={})
    if name == "imdb":
        exact = parts[2].text.isin(df.text.iloc[:boundary]).to_numpy()
        require(np.array_equal(seen, exact) and sum(seen) == 123, "review overlap")
        np.save(folder / "subset.npy", ~seen)
    if name == "news":
        nonblank = parts[2].text.str.strip().ne("").to_numpy()
        require(nonblank.sum() == 7317, "cleaned text changed")
        np.save(folder / "subset.npy", nonblank)
    if name == "har":
        np.save(folder / "subjects.npy", groups[test])
    for part, ix, frame in zip(PARTS, indices, parts, strict=True):
        item = {"rows": len(ix), "ordered_ids_sha256": hashlib.sha256(ids[ix].astype("<i8")).hexdigest()}
        if groups is not None:
            item["groups"] = len(np.unique(groups[ix]))
        if info["classes"]:
            counts = np.bincount(frame.target, minlength=info["classes"])
            require(len(counts) == info["classes"] and min(counts) > 0, "class order or coverage")
            item["counts"] = counts.tolist()
        frame.target.to_numpy(dtype="<f4").tofile(folder / f"{part}.y")
        if name not in TEXT:
            frame.to_csv(folder / f"{part}.csv", index=False, lineterminator="\n")
            item["csv_sha256"] = digest(folder / f"{part}.csv")
        info["partitions"][part] = item
    if name in TEXT:
        info["width"] = documents(folder, parts)
    else:
        inputs = df.drop(columns="target")
        cat = list(inputs) if name == "movies" else list(inputs.select_dtypes(include="object"))
        numeric = [c for c in inputs if c not in cat]
        info["schema"] = dict(task={0: "regression", 2: "binary"}.get(info["classes"], "multiclass"),
                              target="target", features=numeric, categorical=cat)
        if info["classes"] > 2:
            info["schema"]["classes"] = info["classes"]
    info["preparation_s"] = perf_counter() - start
    (folder / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def recipe(info, seed, ramps):
    n = info["partitions"]["fit"]["rows"]
    movies = info["id"] == "movies"
    epochs = 12 if movies else 80 if n < 2000 else 30 if n < 50000 else 15
    if info["id"] in SCALE:
        epochs = min(epochs, 6 if n > 500000 else 12 if n > 2000 else 80)
    batch = 64 if n < 2000 else 256
    schema = info["schema"].copy()
    if ramps:
        require(info["id"] in RAMPS, "no ramp trial here")
        schema["piecewise_bins"] = dict.fromkeys(schema["features"][:10], 16)
    return dict(version=1, data=dict(train="fit.csv", validation="valid.csv"), schema=schema,
                model=dict(width=16 if movies else 64, blocks=0 if movies else 1),
                training=dict(seed=seed, epochs=epochs, patience=6, checkpoint_steps=0,
                              batch_size=batch, shuffle_batches=16, threads=1, device="cpu",
                              dropout=0.1, weight_decay=0.01, learning_rate=0.003,
                              cosine_steps=epochs * ((n + batch - 1) // batch)))
