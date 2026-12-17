"""Reconstruct sparse-report answers from both retail CSVs (Python 3.11+).

Run from the repo root after `cargo xtask retail --all-items`. Only the
standard library is needed. `cargo xtask charts` checks the heap records.
"""
import csv
import gzip
import hashlib
import heapq
import json
import math
import struct
from array import array
from collections import defaultdict
from pathlib import Path

BASE = "benchmarks/results/native-buyer-bm25"
STUDY = (10, 50)
SWEEP = range(1, 51)
FLOAT = struct.Struct("<f")
VISIT = struct.Struct("<6Q")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def checked(path, expected):
    path = Path(path)
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path
    return path


def csr(cells):
    return struct.pack("<I", len(cells)) + b"".join(
        struct.pack("<If", i, v) for i, v in sorted(cells))


def window(folder, n, start, ref):
    counts = defaultdict(dict)
    labels = defaultdict(set)
    seen = set()
    day = -1
    with (folder / "events.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["day", "shopper", "item"]
        for total, fields in enumerate(reader, 1):
            d, u, i = map(int, fields)
            assert day <= d and 0 <= i < n
            if day != d:
                day = d
                seen.clear()
            if d < start:
                if (u, i) not in seen:
                    seen.add((u, i))
                    row = counts[u]
                    row[i] = row.get(i, 0) + 1
            elif d < start + 61 and u in counts:
                labels[u].add(i)
    assert total == {128: 79150, 2877: 302614}[n]
    rows = []
    history, later, bound = (hashlib.sha256() for _ in range(3))
    for u in sorted(counts):
        h, l = dict(sorted(counts.pop(u).items())), labels[u]
        a, b = csr(h.items()), csr([(i, 1) for i in l])
        history.update(a)
        later.update(b)
        bound.update(struct.pack("<Q", u) + a + b)
        rows.append((u, h, l))
    for name, digest in zip(("history", "labels", "window"), (history, later, bound)):
        assert digest.hexdigest() == ref[name + "_sha256"], name
    return rows


def graph(rows, n, method):
    # Product documents, shopper terms. Postings preserve ascending shopper order.
    postings = [array("I") for _ in range(n)]
    length = [0] * n
    for r, (_, h, _) in enumerate(rows):
        for i, count in h.items():
            postings[i].append(r)
            length[i] += count
    bm = method == "bm25"
    if bm:
        avg = sum(length) / n
        scale = [1.2 * (0.25 + 0.75 * size / avg) for size in length]
        weights = []
        for _, h, _ in rows:
            idf = math.log(n) - math.log1p(len(h))
            weights.append({i: idf * c * 2.2 / (c + scale[i]) for i, c in h.items()})
    result = []
    for i, buyers in enumerate(postings):
        acc = [0] * n
        for r in buyers:
            if bm:
                w = weights[r]
                x = w[i]
                for j, y in w.items():
                    acc[j] += x * y
            else:
                for j in rows[r][1]:
                    acc[j] += 1
        acc[i] = 0

        def links():
            for j, v in enumerate(acc):
                if v > 0:
                    if not bm:
                        v /= f32(math.sqrt(f32(len(buyers) * len(postings[j]))))
                    yield (-f32(v), j)

        result.append(sorted((j, -v) for v, j in heapq.nsmallest(10, links())))
    return result


def rank(rows, links, ref, archived, index):
    pool, ranked = hashlib.sha256(), hashlib.sha256()
    for r, (u, h, labels) in enumerate(rows):
        scores = {}
        for i, count in h.items():
            for j, weight in links[i]:
                # Round the product and then the sum, in source ID order.
                scores[j] = f32(scores.get(j, 0.) + f32(count * weight))
        ids = heapq.nsmallest(50, scores, key=lambda j: (-scores[j], j))
        pool.update(csr([(j, scores[j]) for j in ids]))
        ranked.update(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
        if archived is not None:
            row = archived[r]
            assert (row["shopper"], row["history"], row["labels"]) == (u, list(h), sorted(labels))
            assert row["lists"][index]["ids"] == ids, u
        yield ids
    assert archived is None or len(archived) == len(rows)
    assert ranked.hexdigest() == ref["ranked_sha256"], ranked.hexdigest()
    assert pool.hexdigest() == ref["candidates_sha256"], pool.hexdigest()


def evaluate(rows, lists, n):
    # Binary purchases: the ideal list has a match in every available slot,
    # up to the number of distinct purchased items, including retrieval misses.
    discount = [0.] + [1 / math.log2(k + 1) for k in SWEEP]
    ideal = [sum(discount[:k+1]) for k in range(51)]
    stats = [dict(k=k, repeat_hits=0, new_hits=0, groups_with_repeat_hit=0,
                  groups_with_new_hit=0, hits=0, groups_with_hit=0, returned=0,
                  ndcg=0., map=0., recall=0., mrr=0., precision=0.,
                  exposure=dict(returned=0, lists_shorter_than_k=0)) for k in SWEEP]
    first = [51] * n
    digests = dict(study=hashlib.sha256(), sweep=hashlib.sha256())
    buyers = 0
    for r, ((_, h, labels), ids) in enumerate(zip(rows, lists, strict=True)):
        buyers += bool(labels)
        repeat = new = 0
        dcg = ap = rr = 0.
        for k, s in enumerate(stats, 1):
            size = min(k, len(ids))
            s["exposure"]["returned"] += size
            s["exposure"]["lists_shorter_than_k"] += size < k
            if size == k:
                i = ids[k-1]
                first[i] = min(first[i], k)
                if i in labels:
                    repeat += i in h
                    new += i not in h
                    dcg += discount[k]
                    ap += (repeat + new) / k
                    rr = rr or 1 / k
            if not labels:
                continue
            event = VISIT.pack(r, k, repeat, new, repeat > 0, new > 0)
            digests["sweep"].update(event)
            if k in STUDY:
                digests["study"].update(event)
            s["repeat_hits"] += repeat
            s["new_hits"] += new
            s["groups_with_repeat_hit"] += repeat > 0
            s["groups_with_new_hit"] += new > 0
            hits = repeat + new
            cap = min(k, len(labels))
            s["hits"] += hits
            s["returned"] += size
            s["groups_with_hit"] += hits > 0
            s["ndcg"] += dcg / ideal[cap]
            s["map"] += ap / cap
            s["recall"] += hits / len(labels)
            s["mrr"] += rr
            s["precision"] += hits / max(1, size)
    for k, s in enumerate(stats, 1):
        for field in ("ndcg", "map", "recall", "mrr", "precision"):
            s[field] /= buyers
        s["hit_rate"] = s["groups_with_hit"] / buyers
        distinct = sum(d <= k for d in first)
        s["exposure"].update(k=k, distinct_items=distinct, catalog_coverage=distinct/n)
    return stats, digests


def verify(rows, stats, report, cuts):
    rec = report["recommendations"]
    ranking = rec["ranking"]
    positives = sum(len(labels) for _, _, labels in rows)
    repeats = sum(len(h.keys() & labels) for _, h, labels in rows)
    assert repeats == report["repeat_positives"]
    assert positives - repeats == report["new_positives"]
    assert ranking["positive_rows"] == positives and ranking["groups"] == len(rows)
    assert ranking["skipped_zero_gain"] == sum(not labels for _, _, labels in rows)
    assert ranking["rows"] == stats[-1]["exposure"]["returned"]
    for metric in ("ndcg", "mrr"):
        assert abs(ranking[metric + "_at_10"] - stats[9][metric]) <= 1e-12
    for k, disc, ranks, exposure in zip(cuts, report["at_k"], ranking["at_k"],
                                        rec["exposure"], strict=True):
        assert disc["k"] == ranks["k"] == exposure["k"] == k
        recorded = {**disc, **ranks, "exposure": exposure}
        expected = stats[k-1]
        assert recorded.keys() == expected.keys()
        for group, ref in ((recorded, expected), (exposure, expected["exposure"])):
            assert group.keys() == ref.keys()
            for key, value in ref.items():
                if key != "exposure":
                    assert abs(group[key] - value) <= 1e-12, (k, key, group[key], value)


def main():
    if not __debug__:
        raise SystemExit("Run without -O: checks require assertions")
    anchors = json.loads(checked("benchmarks/selected-history-anchors.json",
        "e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca").read_bytes())
    lock = json.loads(checked(BASE+"-lock.json",
        "62ebdb175cd7ef4b82192ef357c4af702ff16c6936c68154999a1627ddf572af").read_bytes())
    study = json.loads(checked(BASE+".json",
        "0dd8322d047e3276bd7c3234ffe69ba73ba4368ee52c88c0793413e8ea7e1ef9").read_bytes())
    combined = hashlib.sha256()
    callbacks = cutoffs = scores = 0
    for n in (128, 2877):
        anchor = next(a for a in anchors["catalogs"] if a["products"] == n)
        folder = Path(anchor["folder"])
        for kind in ("catalog", "events"):
            checked(folder / (kind+".csv"), anchor["csv_sha256"][kind])
        with (folder / "catalog.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            next(reader)
            assert [int(t[0]) for t in reader] == list(range(n))
        def match(x):
            return x["cohort"] == "all" and x["history"]["columns"] == n

        august = next(x for x in lock["rehearsal"] if match(x))
        oct_case = next(c for c in study["cases"] if match(c["report"]))
        path = checked(f"{BASE}-{n}-all.json.gz", oct_case["trace_sha256"])
        record = json.loads(Path(f"benchmarks/results/sparse-reports-{n}.json").read_bytes())
        assert record["products"] == n
        for case, ref in zip(record["cases"], (august, oct_case["report"]), strict=True):
            start = ref["days"][0]
            assert case["days"] == ref["days"] == [start, start+61]
            assert case["window_sha256"] == ref["window_sha256"]
            rows = window(folder, n, start, ref)
            archived = None
            if start == 304:
                with gzip.open(path, "rb") as stream:
                    archived = json.load(stream)
            buyers = sum(bool(labels) for _, _, labels in rows)
            assert len(case["graphs"]) == 2
            for index, method in enumerate(("cosine", "bm25")):
                data = case["graphs"][index]
                assert data["method"] == method
                links = graph(rows, n, method)
                digest = hashlib.sha256()
                for row in links:
                    digest.update(csr(row))
                assert digest.hexdigest() == ref["graphs"][method]["sha256"] == data["graph_sha256"]
                target = ref["methods"][method]
                assert data["candidates_sha256"] == target["candidates_sha256"]
                lists = rank(rows, links, target, archived, index)
                stats, digests = evaluate(rows, lists, n)
                verify(rows, stats, target["report"], STUDY)
                scores += stats[-1]["exposure"]["returned"]
                for (mode, cuts), pair in zip((("study", STUDY), ("sweep", SWEEP)),
                                               data["pairs"], strict=True):
                    assert mode == pair["mode"]
                    verify(rows, stats, pair["report"], cuts)
                    for name, probe in zip(("lists", "csr"), pair["probes"], strict=True):
                        assert probe["method"] == name
                        assert probe["answers"]["visits"] == buyers * len(cuts)
                        assert probe["answers"]["visits_sha256"] == digests[mode].hexdigest()
                    combined.update(digests[mode].digest())
                    callbacks += buyers * len(cuts)
                    cutoffs += len(cuts)
                print(n, start, method, "verified", flush=True)
    print(f"{scores:,} scores, {cutoffs} cutoffs, {callbacks:,} callbacks per path")
    print("Combined visitor digest:", combined.hexdigest())


if __name__ == "__main__":
    main()
