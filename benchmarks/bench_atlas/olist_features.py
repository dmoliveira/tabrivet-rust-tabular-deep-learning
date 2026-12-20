"""Reconstruct Olist purchases and compute only histories visible at purchase."""
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from collect import digest, run, write
from evidence import check, read
from splits import PARTS
from tables import export, olist, temporal

KEYS = ("seller", "route", "area")


def audit(purchase, arrival, promise, a, b):
    late = arrival.dt.normalize() > promise.dt.normalize()
    windows = {}
    for name, lower, upper in zip(PARTS, (None, a, b), (a, b, None), strict=True):
        mask = arrival.notna()
        if lower is not None:
            mask &= purchase >= lower
        if upper is not None:
            mask &= purchase < upper
        missing = mask & (arrival >= upper) if upper is not None else mask & False
        overdue = missing & (promise.dt.normalize() < upper.normalize()) if upper is not None else missing
        seen = mask & ~missing
        check(not (overdue & ~late).any(), "excluded past-due order not late")
        windows[name] = dict(visible=int(seen.sum()), late=int((seen & late).sum()),
                             excluded=int(missing.sum()), excluded_late=int((missing & late).sum()),
                             overdue=int(overdue.sum()))
    return windows


def routes(archive, base, purchase, use):
    def table(name, columns):
        return pd.read_csv(archive.open(f"olist_{name}_dataset.csv"), usecols=columns.split())

    orders = table("orders", "order_id customer_id order_purchase_timestamp order_estimated_delivery_date")
    orders = orders.join(table("customers", "customer_id customer_zip_code_prefix customer_state")
                         .set_index("customer_id"), on="customer_id", validate="one_to_one")
    check(orders.order_id.is_unique and pd.to_datetime(orders.order_purchase_timestamp).equals(purchase)
          and orders.customer_state.equals(base.customer_state), "order or customer alignment")
    promise = pd.to_datetime(orders.order_estimated_delivery_date)
    check((promise.dt.normalize() - purchase.dt.normalize()).dt.days.equals(base.promised_days), "promise drift")
    items = table("order_items", "order_id order_item_id seller_id")
    sellers = table("sellers", "seller_id seller_state seller_zip_code_prefix")
    items = items.join(sellers.set_index("seller_id"), on="seller_id", validate="many_to_one")
    items = items.join(orders.set_index("order_id")[["customer_state", "customer_zip_code_prefix"]],
                       on="order_id", validate="many_to_one")
    check(not items.isna().any().any() and not items.duplicated(["order_id", "order_item_id"]).any(),
          "seller join or order item")
    items["local"] = items.seller_state == items.customer_state
    items["near"] = items.seller_zip_code_prefix // 1000 == items.customer_zip_code_prefix // 1000
    groups = items.groupby("order_id", sort=False)
    first = items[items.order_item_id == 1].set_index("order_id")
    orders = orders.join(first[["seller_id", "seller_state"]], on="order_id", validate="one_to_one")
    check(not orders.iloc[use].isna().any().any()
          and np.array_equal(orders.order_id.map(groups.size()).iloc[use], base["items"].iloc[use]),
          "first item or count mismatch")
    frame = base[["target", "customer_state", "weekday", "hour", "promised_days"]].copy()
    frame["seller_state"] = orders.seller_state
    frame["weekdays"] = np.busday_count(purchase.to_numpy("datetime64[D]"), promise.to_numpy("datetime64[D]"))
    for key in ("items", "price", "freight"):
        frame[key] = np.log1p(base[key])
    frame["sellers"] = np.log1p(orders.order_id.map(groups.seller_id.nunique()))
    frame["freight_share"] = (base.freight / (base.price + base.freight)).fillna(0)
    for key in ("local", "near"):
        frame[key] = orders.order_id.map(groups[key].mean())
    check(not frame.iloc[use].isna().any().any(), "missing route feature")
    # Dense identifiers are equality keys only. No keys enter the model.
    keys = pd.DataFrame(dict(seller=orders.seller_id, route=orders.seller_state + ":" + orders.customer_state,
                             area=orders.customer_zip_code_prefix // 100)).iloc[use]
    return frame, keys.apply(lambda column: pd.factorize(column)[0]), promise


def verify(key, queries, arrivals, actual):
    """Look up each prefix in a sorted list of deliveries, excluding timestamp ties."""
    times, totals = defaultdict(list), defaultdict(lambda: [0])
    for k, t, d in arrivals[[key, "time", "days"]].itertuples(index=False, name=None):
        times[k].append(t)
        totals[k].append(totals[k][-1] + int(d))
    size = len(times)
    for (k, t), (count, mean) in zip(queries[[key, "time"]].itertuples(index=False, name=None),
                                     actual, strict=True):
        n = bisect_left(times[k], t)
        check(count == n and (mean == totals[k][n] / n if n else np.isnan(mean)), "delivery history drift")
    return size


def prior(worker, folder, keys, parts, purchase, arrival, frame):
    fit, valid, _ = parts
    queries = keys.assign(time=purchase.loc[keys.index].to_numpy("datetime64[s]").astype(np.int64))
    days = (arrival.loc[fit].dt.normalize() - purchase.loc[fit].dt.normalize()).dt.days
    check((arrival.loc[fit] > purchase.loc[fit]).all() and (days >= 0).all(), "noncausal delivery")
    arrivals = keys.loc[fit].assign(time=arrival.loc[fit].to_numpy("datetime64[s]").astype(np.int64),
                                    days=days.astype("Int64")).sort_values("time", kind="stable")
    # Arrivals come first on ties, so a worker that leaked same-time updates would fail.
    stream = pd.concat([arrivals, queries]).sort_values("time", kind="stable")
    check(queries.time.is_monotonic_increasing and arrivals.time.max() < queries.time.iloc[len(fit)],
          "history extends into validation")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        source, dest = Path(tmp) / "stream.csv", Path(tmp) / "features.bin"
        stream.to_csv(source, index=False, lineterminator="\n")
        result = run(worker, source, dest)
        check(result["purchases"] == len(queries) and result["deliveries"] == len(fit), "event count")
        values = np.fromfile(dest, "<f8").reshape(len(queries), len(KEYS), 2)
        result.update(worker=digest(worker), inputs=digest(source), outputs=digest(dest))
    for i, key in enumerate(KEYS):
        check(verify(key, queries, arrivals, values[:, i]) == result["keys"][i], "history keys")
        count, mean = values[:, i].T
        frame.loc[queries.index, f"{key}_count"] = np.log1p(count)
        frame.loc[queries.index, f"{key}_mean"] = mean
        frame[f"{key}_slack"] = frame.promised_days - frame[f"{key}_mean"]
    result["no_prior"] = [(block[:, :, 0] == 0).sum(axis=0).tolist()
                          for block in np.split(values, [len(fit), len(fit) + len(valid)])]
    return result


def prepare(data, folder, task, worker=None):
    start = perf_counter()
    root = data / "raw/olist" / task["revision"]
    source, = read(root / "receipt.json")["files"]
    path = root / Path(source["path"]).name
    check(task["source_sha256"] == [digest(path)] == [source["sha256"]]
          and task["source_bytes"] == path.stat().st_size == source["bytes"], "Olist archive")
    with ZipFile(path) as archive:
        inputs = olist(archive)
        base, purchase, arrival, a, b = inputs
        excluded = {}
        _, parts, split = temporal(inputs, excluded)
        check(excluded == task["exclusions"] and split == task["outer"], "purchase cutoffs")
        frame, keys, promise = routes(archive, base, purchase, np.concatenate(parts))
    windows = audit(purchase, arrival, promise, a, b)
    if worker:
        stats = prior(worker, folder, keys, parts, purchase, arrival, frame)
    info = export(folder, "olist", 99441, "ap", task["revision"], task["source_bytes"],
                  task["source_sha256"], start, frame, parts, split, excluded)
    write(folder / "windows.json", windows)
    if worker:
        write(folder / "prior.json", stats)
    return info
