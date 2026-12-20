"""Run one frozen control per fresh process; stdout is aggregate JSON."""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from array import array
from pathlib import Path
from time import perf_counter as clock
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def otto(root):
    kinds = ("clicks", "carts", "orders")
    counts = {k: array("I", [0]) * 2_000_000 for k in kinds}
    held = {k: array("I") for k in kinds}
    events = singletons = tied = 0
    start = clock()
    with ZipFile(next(root.glob("*.zip"))) as z, z.open("train.jsonl") as stream:
        for sessions, line in enumerate(stream, 1):
            row = json.loads(line)
            seq = row["events"]
            check(row["session"] == sessions - 1 and seq, "session sequence")
            events += len(seq)
            if len(seq) > 1:
                last = seq.pop()
                held[last["type"]].append(last["aid"])
                tied += seq[-1]["ts"] == last["ts"]
                check(seq[-1]["ts"] <= last["ts"], "suffix order")
            else:
                singletons += 1
            previous = -1
            for e in seq:
                if e["ts"] < previous or e["aid"] < 0:
                    raise ValueError("event order or item")
                previous = e["ts"]
                counts[e["type"]][e["aid"]] += 1
    check((sessions, events) == (12_899_779, 216_716_096), "train totals")
    top = {}
    fit_events = 0
    for k in kinds:
        freq = np.frombuffer(counts[k], dtype=np.uint32).astype(np.int64)
        fit_events += int(freq.sum())
        top[k] = np.argsort(-freq, kind="stable")[:20]
        check(freq[top[k][-1]] > 0, "empty candidates")
    fit_s = clock() - start
    n = sessions - singletons
    check(fit_events + n == events, "prefix accounting")
    scores = {}
    elapsed = weighted = 0.
    for k, weight in zip(kinds, (.1, .3, .6)):
        labels = np.frombuffer(held[k], dtype=np.uint32)
        start = clock()
        mask = np.zeros(len(counts[k]), dtype=bool)
        mask[top[k]] = True
        hits = int(np.count_nonzero(mask[labels]))
        elapsed += clock() - start
        check(hits == np.bincount(labels)[top[k]].sum(), "hit count")
        recall = hits / len(labels)
        weighted += weight * recall
        scores[k] = dict(targets=len(labels), hits=hits, recall20=recall)
    return dict(sessions=sessions, events=events, fit_events=fit_events,
                singletons=singletons, equal_time_boundaries=tied, fit_s=fit_s,
                suffixes=n, scored_suffixes_s=n/elapsed, per_type=scores,
                weighted_recall20=weighted)


LEVELS = ("total", "state", "store", "cat", "dept", "state cat", "state dept",
          "store cat", "store dept", "item", "item state", "item store")


def dollars(z, ids, units):
    import pandas as pd
    with z.open("calendar.csv") as stream:
        calendar = pd.read_csv(stream).set_index("d")
    weeks = calendar.loc[[f"d_{i}" for i in range(1886, 1914)], "wm_yr_wk"].to_numpy()
    with z.open("sell_prices.csv") as stream:
        chunks = pd.read_csv(stream, chunksize=200_000)
        prices = pd.concat([c[c.wm_yr_wk.isin(weeks)] for c in chunks])
    keys = ["store_id", "item_id"]
    price = prices.pivot(index=keys, columns="wm_yr_wk", values="sell_price")
    daily = price.reindex(pd.MultiIndex.from_frame(ids[keys]))[weeks].to_numpy()
    check(np.all((units == 0) | (daily > 0)), "unpriced sale")
    return np.nansum(daily * units, axis=1)


def scales(history):
    # Difference i is between days i and i+1 (zero-based).
    first = (history > 0).argmax(axis=1)
    diff = np.diff(history.astype(np.float64), axis=1)
    diff[np.arange(diff.shape[1]) < first[:, None]] = 0
    scale = np.einsum("ij,ij->i", diff, diff) / (diff.shape[1] - first)
    check(np.all(np.isfinite(scale) & (scale > 0)), "undefined RMSSE")
    return scale


def sales_panel(stream):
    """Keep one row-major panel, without a second full table during parsing."""
    import pandas as pd
    days = [f"d_{i}" for i in range(1, 1942)]
    values = np.empty((30490, len(days)), dtype=np.int32)
    keys = []
    offset = 0
    with pd.read_csv(stream, dtype=dict.fromkeys(days, "int32"), chunksize=1024) as chunks:
        for frame in chunks:
            end = offset + len(frame)
            check(end <= len(values), "extra sales rows")
            values[offset:end] = frame[days].to_numpy()
            keys.append(frame.iloc[:, :6].copy())
            offset = end
    check(offset == len(values) and values.min() >= 0, "sales panel")
    return pd.concat(keys, ignore_index=True), values


def group_scales(history, groups, count):
    """Reduce a block of complete time series before allocating the next."""
    result = np.empty(count, dtype=np.float64)
    for start in range(0, count, 512):
        end = min(count, start + 512)
        totals = np.zeros((end - start, history.shape[1]), dtype=np.int64)
        for row in np.flatnonzero((groups >= start) & (groups < end)):
            totals[groups[row] - start] += history[row]
        result[start:end] = scales(totals)
    return result


def m5(root):
    import pandas as pd
    start = clock()
    with ZipFile(next(root.glob("*.zip"))) as z:
        with z.open("sales_train_evaluation.csv") as stream:
            ids, values = sales_panel(stream)
        history = values[:, :1913]
        # Match the original column-major panel's floating-point reductions.
        revenue = dollars(z, ids, np.asfortranarray(history[:, -28:]))
    load_s = clock() - start
    start = clock()
    week = history[:, -7:].copy()
    fit_s = clock() - start
    start = clock()
    forecast = np.tile(week, (1, 4))
    inference_s = clock() - start
    check(np.array_equal(forecast, history[:, 1906 + np.arange(28) % 7]), "seasonality")
    errors = forecast - values[:, 1913:]
    levels = {}
    for level, expected in zip(LEVELS, (1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490)):
        if level == "total":
            groups = np.zeros(len(ids), dtype=int)
        else:
            groups = ids.groupby([k+"_id" for k in level.split()]).ngroup().to_numpy()
        check(np.array_equal(np.unique(groups), np.arange(expected)), "hierarchy")
        residual = np.zeros((expected, 28), dtype=np.float64)
        np.add.at(residual, groups, errors)
        weights = np.bincount(groups, weights=revenue) / revenue.sum()
        check(np.isclose(weights.sum(), 1) and np.array_equal(
            residual.sum(axis=0), errors.sum(axis=0)), "rollup totals")
        scale = group_scales(history, groups, expected)
        score = weights @ np.sqrt(np.mean(residual**2, axis=1) / scale)
        levels[level] = dict(series=expected, weighted_rmsse=float(score))
    return dict(bottom_series=len(ids), history_days=1913, horizon=28,
                all_series=sum(x["series"] for x in levels.values()), levels=levels,
                wrmsse=float(np.mean([x["weighted_rmsse"] for x in levels.values()])),
                load_weights_s=load_s, fit_s=fit_s, inference_s=inference_s,
                bottom_forecasts_per_s=forecast.size/inference_s, pandas=pd.__version__)


def database():
    import duckdb
    check(duckdb.__version__ == "1.4.4", "DuckDB version")
    return duckdb.connect(config={"threads": 1, "memory_limit": "1GB",
                                  "max_temp_directory_size": "0B",
                                  "autoinstall_known_extensions": False})


def click(root):
    con = database()
    shard, = root.glob("*.parquet")
    data = con.read_parquet(str(shard))
    nums = [f"integer_feature_{i}" for i in range(1, 14)]
    cats = [f"categorical_feature_{i}" for i in range(1, 27)]
    check(data.columns == ["label"] + nums + cats, "feature names")
    check(list(map(str, data.types)) == ["INTEGER"]*14 + ["VARCHAR"]*26, "schema")
    rows = data.aggregate("count(*)").fetchone()[0]
    # Force decoding even where null counts are available from Parquet metadata.
    missing = lambda names: " + ".join(f"count(*)-count({x})" for x in names)
    start = clock()
    valid, positive, num_nulls, cat_nulls, magnitude, chars, empty = data.aggregate(
        "count(*) filter(where label in (0,1)), sum(label), "
        + missing(nums) + ", " + missing(cats) + ", "
        + " + ".join(f"sum(abs({x}::bigint))" for x in nums) + ", "
        + " + ".join(f"sum(length({x}))" for x in cats) + ", "
        + " + ".join(f"count(*) filter(where {x}='')" for x in cats)
    ).fetchone()
    elapsed = clock() - start
    check(valid == rows and 0 < positive < rows and magnitude and chars, "decode")
    return dict(shards=1, rows=rows, numeric=13, categorical=26, positives=positive,
                numeric_nulls=num_nulls, categorical_nulls=cat_nulls,
                categorical_empty=empty, parse_s=elapsed, rows_per_s=rows/elapsed,
                fit_s=None, log_loss=None, duckdb="1.4.4")


def rel_inputs(root):
    """Return a point-in-time feature reader shared with the native comparison."""
    con = database()
    # Pack (customer, day) into int64. Reserve enough space for a 91-day
    # lookback within each customer's key range. Refuse sub-day timestamps.
    stride = 100_000

    def keys(data, col, extra=""):
        return data.project(f"""
            case when customer_id between 0 and 90000000000000
                 and {col} = date_trunc('day', {col})
                 and epoch({col})/86400 between 92 and 99999
                 then customer_id * {stride} + (epoch({col})/86400)::bigint
                 else error('invalid key') end as k {extra}
        """).fetchnumpy()

    start = clock()
    tables, splits = {}, {}
    previous = None
    for name in ("train", "val", "test"):
        tab = con.read_parquet(str(root / f"user-churn-{name}.parquet"))
        count, lo, hi, cuts = tab.aggregate(
            "count(*),min(timestamp),max(timestamp),count(distinct timestamp)").fetchone()
        if previous:
            check((lo - previous).days >= 91, "overlapping outcomes")
        previous = hi
        tables[name] = root / f"user-churn-{name}.parquet"
        splits[name] = dict(rows=count, first=str(lo.date()), last=str(hi.date()), cuts=cuts)
    test = con.read_parquet(str(tables["test"]))
    labelled = "churn" in test.columns and test.aggregate(
        "count(distinct churn)").fetchone()[0] == 2
    target = "test" if labelled else "val"
    reviews = con.read_parquet(str(root / "db-review.parquet"))
    total = reviews.aggregate("count(*)").fetchone()[0]
    history = keys(reviews.filter(
        f"review_time < timestamp '{splits[target]['last']}'"), "review_time")["k"]
    history.sort()
    index_s = clock() - start

    def features(name):
        # Capture the owning connection, not just its lazy relations.
        tab = con.read_parquet(str(tables[name]))
        # Fetch labels with their keys, so no scan-order assumption is needed.
        rows = keys(tab, "timestamp", ", churn")
        q = rows["k"]
        check(len(np.unique(q)) == len(q), "duplicate query")
        lo = history.searchsorted(q // stride * stride)
        recent = history.searchsorted(q - 91)
        hi = history.searchsorted(q, side="left")
        missing = hi == lo
        age = np.where(missing, 0, q - history[hi-1])
        check(np.all(age[~missing] > 0) and np.all(hi >= recent)
              and np.all(recent >= lo), "history boundary")
        splits[name]["no_history"] = int(missing.sum())
        x = np.column_stack((np.log1p(hi-lo), np.log1p(hi-recent), np.log1p(age), missing))
        y = rows["churn"]
        check(not np.ma.is_masked(y) and np.array_equal(np.unique(y), [0, 1]), "binary labels")
        return x, y

    return features, splits, target, total, len(history), index_s


def rel(root):
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    features, splits, target, total, indexed, index_s = rel_inputs(root)
    start = clock()
    x, y = features("train")
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=300).fit(x, y)
    fit_s = clock() - start
    check(model.n_iter_[0] < 300, "convergence")
    start = clock()
    x, y = features(target)
    prob = model.predict_proba(x)[:, 1]
    elapsed = clock() - start
    return dict(task="user-churn", splits=splits, scored=target, review_rows=total,
                indexed_rows=indexed, index_s=index_s, fit_s=fit_s,
                inference_s=elapsed, queries_per_s=len(y)/elapsed,
                roc_auc=float(roc_auc_score(y, prob)), sklearn=sklearn.__version__,
                duckdb="1.4.4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=["otto", "m5", "rel", "click"])
    parser.add_argument("--atlas", type=Path,
                        default=Path(__file__).resolve().parents[3] / "BenchAtlas")
    args = parser.parse_args()
    key = args.track
    meta = json.loads((args.atlas / "docs/datasets" / key / "metadata.json").read_text())
    native = meta["native"]
    revision = native["revision"] if native else "kaggle"
    root = args.atlas / "data/raw" / key / revision
    files = native["files"] if native else {
        Path(f["path"]).name: f for f in json.loads((root/"receipt.json").read_text())["files"]}
    load = os.getloadavg()[0]
    start = clock()
    for name, spec in files.items():
        path = root / name
        check(path.stat().st_size == spec["bytes"], "file size")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
            check(digest.hexdigest() == spec["sha256"], "source hash")
    verified = clock()
    result = globals()[key](root)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(track=key, revision=revision, verified_bytes=sum(
        f["bytes"] for f in files.values()), sha256_check_s=verified-start,
        wall_s=clock()-verified, peak_rss_mib=rss/(2**20 if sys.platform == "darwin" else 1024),
        load1_start_end=[load, os.getloadavg()[0]], logical_cpus=os.cpu_count(),
        machine=platform.machine(), python=platform.python_version(), numpy=np.__version__)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
