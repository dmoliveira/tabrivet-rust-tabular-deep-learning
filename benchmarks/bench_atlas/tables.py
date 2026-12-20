"""Additional supervised Bench Atlas tables. Keep all joins at prediction time."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from splits import PARTS, digest, require


# Raw row count before any time embargo or outcome exclusions.
TABLES = {
    "credit": (307511, "auc", "4e7a243b13f6e3d40f682a9a0cfd59c70910ca6c5a4289f71ca1f25efbd8e3de"),
    "santander": (200000, "auc", "b3a56d036b493a9cf0695018c968baba1ba7ef8c39d842cc5626e72f13c0ec69"),
    "porto": (595212, "gini", "53dd7b67b9b3df088c4e0814cba7317d3bc8f76094c726471c8f91e84f61ccdc"),
    "ieee": (590540, "auc", "4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829"),
    "rossmann": (1017209, "rmspe", "52ce715e02dc70cac16b14548580d656997f5d43ce3544220d5e574d26483cf3"),
    "olist": (99441, "ap", "967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784"),
    "taxi": (2964624, "mae", "c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510"),
}


def credit(z):
    df = pd.read_csv(z.open("application_train.csv"))
    require(df.pop("SK_ID_CURR").is_unique, "duplicate applicant")
    df["DAYS_EMPLOYED"] = df.DAYS_EMPLOYED.replace(365243, np.nan)
    return df.rename(columns={"TARGET": "target"})


def transactions(z, name):
    df = pd.read_csv(z.open("train.csv"))
    require(df.pop("id" if name == "porto" else "ID_code").is_unique, "duplicate transaction")
    if name == "porto":
        df.replace(-1, np.nan, inplace=True)
        for col in df:
            if col.endswith("_cat"):
                df[col] = df[col].astype("Int64").astype("string")
    return df


def calendar(date):
    return pd.DataFrame(dict(month=date.dt.month, weekday=date.dt.weekday, day=date.dt.day,
                             hour=date.dt.hour))


def code(parts, values, base):
    parts["region"] = (values // base).astype("category")
    parts["unit"] = (values % base).astype("category")


def ieee(z):
    columns = ("TransactionID isFraud TransactionDT TransactionAmt ProductCD card1 card2 card3 "
               "card4 card5 card6 addr1 addr2 dist1 dist2").split()
    columns.extend(f"{c}{i}" for c, n in (("C", 14), ("D", 15)) for i in range(1, n + 1))
    df = pd.read_csv(z.open("train_transaction.csv"), usecols=columns)
    cols = ["TransactionID", "DeviceType", *(f"id_{i:02}" for i in range(1, 12))]
    ids = pd.read_csv(z.open("train_identity.csv"), usecols=cols)
    require(ids.TransactionID.isin(df.TransactionID).all(), "orphan identity")
    df = df.merge(ids, on="TransactionID", how="left", validate="one_to_one")
    df.drop(columns=["TransactionID"], inplace=True)
    time = df.TransactionDT
    require(time.is_monotonic_increasing, "IEEE timestamp order")
    return df.rename(columns={"isFraud": "target"}), time, None, time.iloc[int(.68 * len(df))], time.iloc[int(.8 * len(df))]


def rossmann(z):
    df = pd.read_csv(z.open("train.csv"), parse_dates=["Date"], dtype={"StateHoliday": str})
    require(not df.duplicated(["Store", "Date"]).any(), "store-day repeat")
    stores = pd.read_csv(z.open("store.csv"), usecols=["Store", "StoreType", "Assortment"])
    df = df.merge(stores, how="left", validate="many_to_one", on="Store")
    date = df.pop("Date")
    df["month"], df["year"], df["day"] = date.dt.month, date.dt.year, date.dt.day
    code(df, df.pop("Store"), 32)
    out = df.drop(columns="Customers").rename(columns={"Sales": "target"})
    last = date.max()
    return out, date, None, last - pd.Timedelta(days=83), last - pd.Timedelta(days=41)


def olist(z):
    read = lambda table: pd.read_csv(z.open(f"olist_{table}_dataset.csv"))
    df = read("orders")
    customers = read("customers")
    require(customers.customer_unique_id.notna().all(), "missing customer identifier")
    items = read("order_items").groupby("order_id", sort=False).agg(
        items=("order_item_id", "size"), price=("price", "sum"), freight=("freight_value", "sum"))
    df = df.merge(items, how="left", on="order_id", validate="one_to_one")
    df = df.merge(customers, how="left", on="customer_id", validate="one_to_one")
    purchase = pd.to_datetime(df.order_purchase_timestamp)
    arrival = pd.to_datetime(df.order_delivered_customer_date).where(df.order_status == "delivered")
    promise = pd.to_datetime(df.order_estimated_delivery_date)
    x = calendar(purchase)
    x["promised_days"] = (promise.dt.normalize() - purchase.dt.normalize()).dt.days
    x["target"] = (arrival.dt.normalize() > promise.dt.normalize()).astype(int)
    x = x.join(df[["customer_state", "items", "price", "freight"]])
    require(promise.notna().all() and x.customer_state.notna().all(), "order join")
    order = purchase.sort_values()
    return x, purchase, arrival, order.iloc[int(.8 * len(df))], order.iloc[int(.9 * len(df))]


def taxi(path, excluded):
    import duckdb

    with duckdb.connect(config={"threads": 1}) as db:
        df = db.execute("""SELECT tpep_pickup_datetime AS pickup, tpep_dropoff_datetime AS finish,
            PULocationID AS zone, VendorID AS vendor FROM read_parquet(?)""", [str(path)]).df()
    start, end = df.pickup, df.finish
    y = (end - start).dt.total_seconds()
    month = start.between("2024-01-01", "2024-02-01", inclusive="left")
    valid = y.between(1, 86400)
    excluded.update(outside=int((~month).sum()), invalid=int((month & ~valid).sum()))
    x = calendar(start)
    x["target"] = y
    x["vendor"] = df.vendor.astype("category")
    code(x, df.zone, 10)
    return x, start, end.where(month & valid), pd.Timestamp("2024-01-21"), pd.Timestamp("2024-01-25")


def temporal(data, excluded):
    df, when, known, a, b = data
    require(when.notna().all() and a < b, "invalid time")
    keep = np.ones(len(df), dtype=bool)
    if known is not None:
        embargo = ((when < a) & (known >= a)) | ((when >= a) & (when < b) & (known >= b))
        if not excluded:
            excluded["unobserved"] = int(known.isna().sum())
        excluded["embargo"] = int(embargo.sum())
        keep = (known.notna() & ~embargo).to_numpy()
    ix = np.argsort(when.to_numpy(), kind="stable")
    ix = ix[keep[ix]]
    parts = np.split(ix, [(when.iloc[ix] < t).sum() for t in (a, b)])
    return df, parts, f"time: validation ≥ {a}, test ≥ {b}"


def prepare_table(name, data, folder):
    start = perf_counter()
    n, metric, sha = TABLES[name]
    rev = {"olist": "brazilian-ecommerce", "taxi": "yellow-2024-01"}.get(name, "kaggle")
    raw = data / "raw" / name / rev
    (source,) = json.loads((raw / "receipt.json").read_bytes())["files"]
    path = raw / Path(source["path"]).name
    require(source["bytes"] == path.stat().st_size and source["sha256"] == sha == digest(path),
            "source identity")
    excluded = {}
    if name == "taxi":
        df, parts, split = temporal(taxi(path, excluded), excluded)
    else:
        with ZipFile(path) as archive:
            if name in ("ieee", "rossmann", "olist"):
                reader = {"ieee": ieee, "rossmann": rossmann, "olist": olist}[name]
                df, parts, split = temporal(reader(archive), excluded)
            else:
                df = credit(archive) if name == "credit" else transactions(archive, name)
                def holdout(ix, size):
                    return sorted_split(train_test_split(ix, random_state=42, test_size=size,
                                                          stratify=df.target.iloc[ix]))
                train, test = holdout(np.arange(n), .2)
                parts = [*holdout(train, .15), test]
                split = "labelled, stratified 80/20"
    return export(folder, name, n, metric, rev, source["bytes"], [sha], start, df, parts, split, excluded)


def prepare_churn(atlas, data, folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from atlas_temporal.run import rel_inputs

    start = perf_counter()
    meta = atlas / "docs/datasets/rel/metadata.json"
    require(digest(meta) == "25875979e04a7c61e2c3266d0e4277534ddddec3dcf4ff996591bf6c172dcf9f",
            "churn revision")
    native = json.loads(meta.read_bytes())["native"]
    raw = data / "raw/rel" / native["revision"]
    hashes, size = [], 0
    for name, spec in sorted(native["files"].items()):
        path = raw / name
        require(digest(path) == spec["sha256"] and path.stat().st_size == spec["bytes"], "churn source")
        hashes.append(spec["sha256"])
        size += spec["bytes"]
    features, _, target, total, _, _ = rel_inputs(raw)
    require(target == "test" and total == 20862040, "missing labels or reviews")
    frames = []
    for split in ("train", "val", "test"):
        x, y = features(split)
        frame = pd.DataFrame(x.astype(np.float32), columns=["all_reviews", "recent", "age", "empty"])
        frame["target"] = y.astype(np.int32)
        frames.append(frame)
    require(list(map(len, frames)) == [4708383, 409792, 351885], "task row counts")
    df = pd.concat(frames, ignore_index=True)
    parts = np.split(np.arange(len(df)), [4708383, 4708383 + 409792])
    return export(folder, "rel", len(df), "auc", native["revision"], size, hashes, start, df, parts,
                  "RelBench user churn, supplied temporal splits", {})


def export(folder, name, n, metric, rev, size, hashes_in, start, df, parts, split, excluded, *, bins=None):
    ix = np.concatenate(parts)
    require(len(df) == n == len(ix) + sum(excluded.values()) and len(np.unique(ix)) == len(ix),
            "source ordinals")
    parts[0] = np.random.RandomState(42).permutation(parts[0])
    fit, valid, test = parts
    inputs = df.drop(columns="target")
    numeric = list(inputs.select_dtypes(include="number"))
    classes = 0 if metric in ("mae", "rmspe") else 2
    schema = dict(task="binary" if classes else "regression", target="target",
                  features=numeric, categorical=[c for c in inputs if c not in numeric])
    if bins is not None:
        schema["piecewise_bins"] = dict.fromkeys(numeric, bins)
    hashes = pd.util.hash_pandas_object(inputs, index=False).to_numpy()
    info = dict(id=name, revision=rev, features=len(inputs.columns), classes=classes, primary=metric,
                missing=int(inputs.isna().sum(axis=1).to_numpy()[ix].sum()), source_bytes=size,
                source_sha256=hashes_in, outer=split, exclusions=excluded, schema=schema, partitions={},
                test_matching_outer_train=int(np.isin(hashes[test], hashes[np.r_[fit, valid]]).sum()),
                validation_matching_fit=int(np.isin(hashes[valid], hashes[fit]).sum()))
    folder.mkdir()
    for part, ix in zip(PARTS, parts, strict=True):
        frame = df.iloc[ix]
        item = dict(rows=len(ix), ordered_ids_sha256=hashlib.sha256(ix.astype("<i8")).hexdigest())
        if classes:
            counts = np.bincount(frame.target)
            require(len(counts) == classes and counts.min() > 0, "class coverage")
            item["counts"] = counts.tolist()
        frame.target.to_numpy(dtype="<f4").tofile(folder / f"{part}.y")
        csv = folder / f"{part}.csv"
        frame.to_csv(csv, index=False, lineterminator="\n")
        item["csv_sha256"] = digest(csv)
        info["partitions"][part] = item
    info["preparation_s"] = perf_counter() - start
    (folder / "split.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def sorted_split(parts):
    return tuple(np.sort(ix) for ix in parts)
