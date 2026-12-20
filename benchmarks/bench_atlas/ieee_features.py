"""Prediction-time features for the chronological IEEE-CIS follow-up."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from collect import digest, run, write
from evidence import check
from splits import PARTS
from tables import export

KEYS = {"card": ["card"], "pair": ["card", "address"],
        "amount": ["card", "address", "mills"], "anchor": ["card", "address", "anchor"]}


def chronological(source, task):
    frames = []
    for part in PARTS:
        path = source / f"{part}.csv"
        check(digest(path) == task["partitions"][part]["csv_sha256"], "source CSV drift")
        frames.append(pd.read_csv(path, float_precision="round_trip"))
    order = np.random.RandomState(42).permutation(len(frames[0]))
    frames[0] = frames[0].iloc[np.argsort(order)]
    frame = pd.concat(frames, ignore_index=True)
    time = frame.TransactionDT
    check(time.is_monotonic_increasing, "chronological input")
    parts = np.split(np.arange(len(frame)), np.searchsorted(time, [10117687, 12192900]))
    return frame, parts


def events(frame):
    mills = np.rint(frame.TransactionAmt * 1000).astype("int64")
    check((mills >= 0).all() and np.max(abs(mills / 1000 - frame.TransactionAmt)) < 1e-10
          and mills.sum() < 2**53, "inexact amount conversion")
    day = frame.TransactionDT // 86400
    return pd.DataFrame(dict(time=frame.TransactionDT, mills=mills, card=frame.card1,
                             address=frame.addr1.astype("Int64"), anchor=(day - frame.D1.round()).astype("Int64")))


def verify(events, fields, observed):
    """Independently collapse equal-time runs, then shift per-key aggregates."""
    active = events.anchor.notna() if "anchor" in fields else np.ones(len(events), dtype=bool)
    stream = events.loc[active]
    key = stream.groupby(fields, sort=False, dropna=False).ngroup()
    batches = stream.groupby([key.rename("key"), "time"], sort=False).mills
    table = batches.agg(["size", "sum"]).reset_index()
    rollup = table.groupby("key", sort=False)
    count = rollup["size"].cumsum() - table["size"]
    total = rollup["sum"].cumsum() - table["sum"]
    gap = table.time - rollup.time.shift()
    expected = np.column_stack([count, gap, total / count.where(count > 0)])
    check(np.array_equal(expected[batches.ngroup().to_numpy()], observed[active], equal_nan=True),
          "strictly earlier history mismatch")
    check(np.all(observed[~active, 0] == 0) and np.isnan(observed[~active, 1:]).all(),
          "skipped events must have no history")
    return int(key.nunique()), int((table["size"] > 1).sum())


def history(events, worker, parent):
    with TemporaryDirectory(dir=parent) as tmp:
        source, output = Path(tmp) / "events.csv", Path(tmp) / "prior.bin"
        events.to_csv(source, index=False, lineterminator="\n")
        report = run(worker, source, output)
        check(report["rows"] == len(events), "worker rows")
        values = np.fromfile(output, "<f8").reshape(len(events), len(KEYS), 3)
        report.update(worker=digest(worker), inputs=digest(source), outputs=digest(output))
    report["tied_groups"] = []
    extra = {}
    for i, (name, fields) in enumerate(KEYS.items()):
        n, ties = verify(events, fields, values[:, i])
        check(n == report["keys"][i], "key count")
        report["tied_groups"].append(ties)
        count, gap, average = values[:, i].T
        extra[name + "_count"] = np.log1p(count)
        extra[name + "_gap"] = np.log1p(gap)
        if name != "amount":
            extra[name + "_contrast"] = np.log1p(average / 1000) - np.log1p(events.mills / 1000)
    return extra, report


def prepare(source, folder, worker, task):
    start = perf_counter()
    frame, parts = chronological(source, task)
    stream = events(frame)
    frame.drop(columns="TransactionDT", inplace=True)
    for name, period in (("day", 86400), ("week", 604800)):
        phase = stream.time * (2 * np.pi / period)
        frame[name + "_sin"] = np.sin(phase)
        frame[name + "_cos"] = np.cos(phase)
    frame["fraction"] = stream.mills % 1000 / 1000
    frame["whole"] = (stream.mills % 1000 == 0).astype(int)
    logs = ["TransactionAmt", "dist1", "dist2"]
    logs.extend(f"{key}{i}" for key, n in (("C", 14), ("D", 15)) for i in range(1, n + 1))
    frame[logs] = np.sign(frame[logs]) * np.log1p(frame[logs].abs())
    if worker:
        extra, report = history(stream, worker, folder.parent)
        frame = frame.assign(**extra)
    info = export(folder, "ieee", 590540, "auc", task["revision"], task["source_bytes"],
                  task["source_sha256"], start, frame, parts, task["outer"], {})
    if worker:
        write(folder / "prior.json", report)
    return info
