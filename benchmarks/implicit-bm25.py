"""Independent buyer BM25 reference. Usage: script CUTOFF OUTPUT.json|DIRECTORY"""
import argparse
import csv
import hashlib
import json
import math
import platform
import struct
from pathlib import Path

import implicit
import numpy as np
import scipy
from implicit.nearest_neighbours import BM25Recommender
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
CATALOGS = (
    (128, "examples/retail",
     "e7930b667a46c1edcc6b210a4565f79f9657bd9c1d76c4b6999a9f8f83fe6b40",
     "7e90e2226f7b5b04cc965e274f1192e047c581d4158f2deedced6542d9655703"),
    (2877, "data/shopping/retail-full",
     "3812cab97d025bea1dbd771266adb215d69fde731142128fbd909a821bbee7c8",
     "3dfbd477f43d5efba1730a7d7919666ee1da7ac261553dc34214c3b054d3649a"),
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(cutoff, width, directory, catalog_hash, events_hash):
    catalog, events = (ROOT / directory / f"{name}.csv" for name in ("catalog", "events"))
    if (sha(catalog), sha(events)) != (catalog_hash, events_hash):
        raise ValueError(f"unrecognized CSVs: {directory}")
    with catalog.open(newline="", encoding="utf8") as f:
        if [int(r["item"]) for r in csv.DictReader(f)] != list(range(width)):
            raise ValueError("nonlocal catalog IDs")

    history, labels = {}, {}
    previous = -1
    with events.open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            if day >= cutoff + 61:
                break
            if day < previous:
                raise ValueError("unsorted days")
            previous = day
            u, i = int(row["shopper"]), int(row["item"])
            if not 0 <= i < width:
                raise ValueError("unknown product")
            if day < cutoff:
                # One bit per purchase day, even if a record is duplicated.
                h = history.setdefault(u, {})
                h[i] = h.get(i, 0) | (1 << day)
            elif u in history:
                labels.setdefault(u, set()).add(i)
    ids = np.array(sorted(history), dtype=np.uint64)
    H = matrix((sorted((i, days.bit_count()) for i, days in history[u].items())
                for u in ids.tolist()), width, np.float64)
    Y = matrix(([(i, 1) for i in sorted(labels.get(u, ()))] for u in ids.tolist()), width)
    return ids, H, Y


def matrix(rows, width, dtype=np.float32):
    offsets, cols, values = [0], [], []
    for row in rows:
        for i, score in row:
            cols.append(i)
            values.append(score)
        offsets.append(len(cols))
    return csr_matrix((values, cols, offsets), shape=(len(offsets)-1, width), dtype=dtype)


def row(a, r):
    s = slice(a.indptr[r], a.indptr[r+1])
    return a.indices[s], a.data[s]


def digest(a, ids=None, labels=None):
    h = hashlib.sha256()
    sources = [a] if ids is None else [a, labels]
    for r in range(a.shape[0]):
        if ids is not None:
            h.update(struct.pack("<Q", ids[r]))
        for source in sources:
            cols, scores = row(source, r)
            h.update(struct.pack("<I", len(cols)))
            for i, score in zip(cols, scores):
                h.update(struct.pack("<If", i, score))
    return h.hexdigest()


def rank(cols, scores, k):
    # Inputs have ascending unique IDs. Stable ties therefore favor small IDs.
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite score")
    order = np.argsort(-scores, kind="stable")[:k]
    return [(cols[j], scores[j]) for j in order]


def graph(reference):
    m = reference.shape[1]
    model = BM25Recommender(K=m, K1=1.2, B=0.75, num_threads=1)
    model.fit(reference, show_progress=False)
    sim = model.similarity
    sim.sort_indices()
    if sim.dtype != np.float64 or not sim.has_canonical_format:
        raise ValueError("expected canonical float64 similarity")

    def links(i):
        cols, values = row(sim, i)
        scores = values.astype(np.float32)
        keep = (cols != i) & (scores > 0)
        return sorted(rank(cols[keep], scores[keep], 10))

    return matrix((links(i) for i in range(m)), m)


def retrieve(H, G, Y):
    discounts = [1 / math.log2(j+2) for j in range(10)]
    ndcg, recall, pools = [], [], []
    for r in range(H.shape[0]):
        scores = np.zeros(G.shape[1], dtype=np.float32)
        items, counts = row(H, r)
        for i, count in zip(items, counts):
            dst, weights = row(G, i)
            # Distinct destinations within each source; round twice, no FMA.
            products = np.multiply(weights, np.float32(count), dtype=np.float32)
            scores[dst] = np.add(scores[dst], products, dtype=np.float32)
        positive = np.flatnonzero(scores > 0)
        ranked = rank(positive, scores[positive], 50)
        pools.append(sorted(ranked))
        truth = set(row(Y, r)[0])
        if truth:
            hits = [i in truth for i, _ in ranked]
            dcg = sum(d for hit, d in zip(hits, discounts) if hit)
            ndcg.append(dcg / sum(discounts[:len(truth)]))
            recall.append(sum(hits) / len(truth))
    n = len(ndcg)
    return matrix(pools, H.shape[1]), n, math.fsum(ndcg)/n, math.fsum(recall)/n


def evaluate(cohort, ids, H, Y):
    if cohort == "all":
        ref = H
    else:
        odd = ids % 2 == 1
        ref, H, Y, ids = H[~odd], H[odd], Y[odd], ids[odd]
    G = graph(ref)
    P, n, ndcg, recall = retrieve(H, G, Y)
    case = dict(products=H.shape[1], cohort=cohort, returning_buyers=n,
                ndcg_at_10=ndcg, recall_at_50=recall, window_sha256=digest(H, ids, Y))
    for name, a in (("reference", ref), ("history", H), ("labels", Y),
                    ("graph", G), ("pool", P)):
        if not a.has_canonical_format or not np.isfinite(a.data).all():
            raise ValueError(name)
        case[name] = dict(rows=a.shape[0], nonzero=int(a.nnz))
        case[name + "_sha256"] = digest(a)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutoff", type=int, choices=(243, 304))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    out = args.destination
    if out.is_dir() or not out.suffix:
        out = out / f"implicit-{args.cutoff}.json"
    if out.exists():
        parser.error(f"output exists: {out}")
    if implicit.__version__ != "0.7.3":
        parser.error("requires implicit 0.7.3")
    result = dict(days=[args.cutoff, args.cutoff+61],
                  versions=dict(python=platform.python_version(), implicit=implicit.__version__,
                                scipy=scipy.__version__, numpy=np.__version__),
                  settings=dict(model="BM25Recommender", K="M", K1=1.2, B=0.75,
                                num_threads=1, fit="float64", links=10, pool=50,
                                product="ascending source, float32 multiply then float32 add"),
                  script_sha256=sha(Path(__file__)),
                  protocol_sha256=sha(ROOT / "benchmarks/buyer-bm25-protocol.md"),
                  inputs=[], cases=[])
    for spec in CATALOGS:
        inputs = load(args.cutoff, *spec)
        result["inputs"].append(dict(products=spec[0], directory=spec[1],
                                     catalog_sha256=spec[2], events_sha256=spec[3]))
        for cohort in ("all", "incoming"):
            result["cases"].append(evaluate(cohort, *inputs))
    payload = json.dumps(result, separators=(",", ":"), allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        f.write(payload + "\n")
    print(out, sha(out))


if __name__ == "__main__":
    main()
