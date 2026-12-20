"""Full-data, feature-only adapters for pinned Bench Atlas archives."""
import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.io import wavfile
from sklearn.model_selection import train_test_split

if __package__:
    from .splits import PARTS, digest, require
else:
    from splits import PARTS, digest, require


SENSORS = ["cifar", "arxiv", "esc1", "esc2", "esc3", "esc4", "esc5"]
PINS = {
    "cifar": ("cifar-10-binary", "cifar-10-binary.tar.gz", 170052171,
              "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
    "arxiv": ("ogbn-arxiv", "arxiv.zip", 83058288,
              "49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276"),
    "esc": ("esc-50-33c8ce9", "esc-50.zip", 645832161,
            "661183a6f53ef04f12c9bd618fed0ddc1713280d6c94a5a5431e844ba6f6a21f"),
}
SIZES = {"cifar": (42500, 7500, 10000), "arxiv": (90941, 29799, 48603), "esc": (1200, 400, 400)}


def _cifar(path):
    batches = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    pixels = np.empty((60000, 192), dtype=np.float32)
    y = np.empty(60000, dtype=np.uint8)
    # Tar order differs from batch order. Decode once without extracting files.
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.name.endswith(".bin"):
                continue
            batch = Path(member.name).stem
            require(batch in batches and batch not in seen and member.size == 30730000, "CIFAR batch")
            seen.add(batch)
            start = batches.index(batch) * 10000
            rows = slice(start, start + 10000)
            raw = np.frombuffer(archive.extractfile(member).read(), dtype=np.uint8).reshape(10000, 3073)
            y[rows] = raw[:, 0]
            planes = raw[:, 1:].reshape(10000, 3, 8, 4, 8, 4)
            pixels[rows] = planes.mean(axis=(3, 5), dtype=np.float32).reshape(10000, 192)
    require(seen == set(batches) and np.bincount(y[:50000]).tolist() == [5000] * 10 and
            np.bincount(y[50000:]).tolist() == [1000] * 10, "CIFAR coverage")
    fit, valid = train_test_split(np.arange(50000), test_size=0.15, random_state=42,
                                  stratify=y[:50000])
    columns = [f"{c}_{r}_{s}" for c in "rgb" for r in range(8) for s in range(8)]
    return (pd.DataFrame(pixels, columns=columns), y, (fit, valid, np.arange(50000, 60000)),
            None, "CIFAR-10 test_batch.bin")


def _arxiv(path):
    with ZipFile(path) as z:
        def table(member, dtype=np.int32):
            with z.open(f"arxiv/{member}.csv.gz") as f:
                return pd.read_csv(f, compression="gzip", header=None, dtype=dtype)

        x = table("raw/node-feat", np.float32)
        require(x.shape == (169343, 128), "arxiv features")
        x.columns = [f"node_{i}" for i in range(128)]
        y = table("raw/node-label").to_numpy().reshape(len(x))
        years = table("raw/node_year").to_numpy().reshape(len(x))
        parts = tuple(table(f"split/time/{p}").to_numpy().ravel() for p in ("train", "valid", "test"))
    for ix, mask in zip(parts, (years <= 2017, years == 2018, years >= 2019), strict=True):
        require(np.array_equal(ix, np.flatnonzero(mask)), "arxiv time split")
    return x, y, parts, None, "OGB time train/valid/test"


def _spectrum(audio):
    rate, pcm = wavfile.read(BytesIO(audio))
    require(rate == 44100 and pcm.shape == (220500,) and pcm.dtype == np.int16, "ESC audio format")
    signal = pcm.astype(np.float32) / 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(signal, 1024)[::512]
    power = np.abs(rfft(frames * np.hanning(1024).astype(np.float32), axis=1)[:, 1:]) ** 2
    bands = np.log1p(power.reshape(len(frames), 64, 8).mean(axis=2))
    return np.concatenate((bands.mean(axis=0), bands.std(axis=0), bands.max(axis=0)))


def _esc(path, test):
    root = "ESC-50-33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
    valid = test % 5 + 1
    with ZipFile(path) as z:
        meta = pd.read_csv(z.open(f"{root}/meta/esc50.csv"))
        require(len(meta) == meta.filename.nunique() == 2000 and
                all(r.filename == f"{r.fold}-{r.src_file}-{r.take}-{r.target}.wav"
                    for r in meta.itertuples()), "ESC clip IDs")
        folds = meta.fold.to_numpy()
        y = meta.target.to_numpy()
        for fold in range(1, 6):
            require(np.bincount(y[folds == fold]).tolist() == [8] * 50, "ESC fold balance")
        # Four upstream source IDs cross folds. Preserve official membership
        # and fail on any change to the known exceptions.
        sources = meta.groupby("src_file").fold.unique()
        shared = sorted(sorted(v) for v in sources if len(v) > 1)
        require(len(sources) == 1524 and shared == [[2, 3], [2, 3], [4, 5], [4, 5]],
                "ESC recording overlap changed")
        features = np.stack([_spectrum(z.read(f"{root}/audio/{f}")) for f in meta.filename])
    columns = [f"{stat}_{i}" for stat in ("mean", "std", "max") for i in range(64)]
    parts = (np.flatnonzero((folds != test) & (folds != valid)), np.flatnonzero(folds == valid),
             np.flatnonzero(folds == test))
    return (pd.DataFrame(features, columns=columns), y, parts, meta.src_file.to_numpy(),
            f"ESC-50 test fold {test}, validation fold {valid}")


def prepare_sensor(name, data, folder):
    """Write one independent dense classification task under a new scratch folder."""
    require(name in SENSORS, "unknown sensor task")
    start = perf_counter()
    source = "esc" if name.startswith("esc") else name
    revision, filename, size, sha = PINS[source]
    raw = data / "raw" / source / revision
    files = json.loads((raw / "receipt.json").read_bytes())["files"]
    require(len(files) == 1 and Path(files[0]["path"]).name == filename and
            files[0]["bytes"] == size and files[0]["sha256"] == sha, f"{source} receipt drift")
    path = raw / filename
    require(path.stat().st_size == size and digest(path) == sha, f"{source} archive drift")
    if source == "esc":
        x, y, parts, groups, outer = _esc(path, int(name[-1]))
    else:
        x, y, parts, groups, outer = (_cifar if source == "cifar" else _arxiv)(path)
    require(tuple(map(len, parts)) == SIZES[source] and
            np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(x))), "split coverage")
    classes = {"cifar": 10, "arxiv": 40, "esc": 50}[source]
    require(np.isfinite(x.to_numpy()).all() and y.shape == (len(x),) and
            y.min() == 0 and y.max() == classes - 1, "features or labels")
    fit, valid, test = parts
    fit = np.random.RandomState(42).permutation(np.sort(fit))
    valid = np.sort(valid)
    hashes = pd.util.hash_pandas_object(x, index=False).to_numpy()
    schema = dict(task="multiclass", classes=classes, target="target", features=list(x), categorical=[])
    info = dict(id=name, revision=revision, features=len(x.columns), classes=classes,
                primary="accuracy", missing=0, source_bytes=size, source_sha256=[sha], outer=outer,
                test_matching_outer_train=int(np.isin(hashes[test], hashes[np.r_[fit, valid]]).sum()),
                validation_matching_fit=int(np.isin(hashes[valid], hashes[fit]).sum()),
                partitions={}, schema=schema)
    if groups is not None:
        info["shared_recording_counts"] = {
            "fit_valid": len(np.intersect1d(groups[fit], groups[valid])),
            "fit_test": len(np.intersect1d(groups[fit], groups[test])),
            "valid_test": len(np.intersect1d(groups[valid], groups[test])),
        }
    x["target"] = y
    folder.mkdir()
    for part, ix in zip(PARTS, (fit, valid, test), strict=True):
        counts = np.bincount(y[ix], minlength=classes)
        require(counts.min() > 0, "class coverage")
        item = dict(rows=len(ix), counts=counts.tolist(),
                    ordered_ids_sha256=hashlib.sha256(ix.astype("<i8")).hexdigest())
        if groups is not None:
            item["groups"] = len(np.unique(groups[ix]))
        y[ix].astype("<f4").tofile(folder / f"{part}.y")
        csv = folder / f"{part}.csv"
        # Keep feature columns float32 so pandas emits short round-trip decimals.
        x.iloc[ix].to_csv(csv, index=False, lineterminator="\n")
        item["csv_sha256"] = digest(csv)
        info["partitions"][part] = item
    info["preparation_s"] = perf_counter() - start
    (folder / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
