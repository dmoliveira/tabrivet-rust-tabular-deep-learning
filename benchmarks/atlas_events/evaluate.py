"""Full event replay. Only aggregate results leave the process."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import resource
import subprocess
import sys
import zipfile
from array import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from time import perf_counter


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path, amazon):
    if amazon:
        with gzip.open(path) as f:
            for line in f:
                r = json.loads(line)
                yield r["timestamp"], r["user_id"], r["parent_asin"], "review"
    else:
        with zipfile.ZipFile(path) as z, z.open("events.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf8"))
            assert next(reader) == ["timestamp", "visitorid", "event", "itemid", "transactionid"]
            for t, u, kind, i, _ in reader:
                assert kind in ("view", "addtocart", "transaction")
                yield int(t), int(u), int(i), kind


def prepare(root, dataset):
    meta = root / "docs" / "datasets" / dataset / "metadata.json"
    native = json.loads(meta.read_text())["native"]
    amazon = dataset == "amazon"
    name = "All_Beauty.jsonl.gz" if amazon else "rocket.zip"
    path = root / "data" / "raw" / dataset / native["revision"] / name
    source = native["files"][name]
    assert path.stat().st_size == source["bytes"] and digest(path) == source["sha256"]
    events = list(records(path, amazon))
    assert len(events) == (701528 if amazon else 2756101)
    events.sort(key=lambda e: e[0])  # stable: retain source order on ties
    end = events[-1][0] + 1
    fortnight = 14 * 86400000
    valid, test = (1656633600000, 1672531200000) if amazon else (end - 2 * fortnight, end - fortnight)
    users, items, last = {}, {}, {}
    pairs = array("I")
    counts = Counter()
    validation = 0
    for t, user, item, kind in events:
        if t >= test:
            break
        assert user not in ("", None) and item not in ("", None)
        u, i = users.setdefault(user, len(users)), items.setdefault(item, len(items))
        pairs.extend((i, u))
        last[u] = i
        validation += t >= valid
        counts[kind] += 1

    width, size = len(users), len(items)
    fit = len(pairs) // 2
    seeds, labels = array("I"), []
    for _, rows in groupby(events[fit:], key=lambda e: e[0]):
        groups = defaultdict(list)
        for _, user, item, kind in rows:
            assert user not in ("", None) and item not in ("", None)
            u, i = users.setdefault(user, len(users)), items.setdefault(item, len(items))
            groups[u].append((i, kind == "transaction"))
            counts[kind] += 1
        for u, group in groups.items():
            seeds.append(last.get(u, size))
            labels.append((u, group))
            last[u] = group[-1][0]
    stats = dict(
        archive_bytes=source["bytes"], sha256=source["sha256"], revision=native["revision"],
        events=len(events), event_types=dict(counts), users=len(users), items=len(items),
        train=fit - validation, validation=validation, test=len(events) - fit,
        fit_users=width, catalogue=size, cold_users=len(users) - width,
        bounds_utc=[datetime.fromtimestamp(t / 1000, timezone.utc).isoformat(timespec="milliseconds")
                    for t in (events[0][0], valid, test, end)],
    )
    return stats, pairs, seeds, labels


def run(worker, width, size, k, pairs, seeds):
    header = array("I", [width, size, k, len(pairs) // 2, len(seeds)])
    assert header.itemsize == 4
    raw = subprocess.check_output([worker], input=b"".join((header, pairs, seeds)))
    n = (len(seeds) + 1) * k * 4
    ranks = array("I")
    ranks.frombytes(raw[:n])
    return ranks[:-k], list(ranks[-k:]), json.loads(raw[n:])


def oracle(pairs, seeds, size, k, pop, ranks):
    # Separate set-based co-occurrence calculation; no native index or scores.
    seen = {(i << 32) | u for i, u in zip(pairs[::2], pairs[1::2])}
    freq = Counter(p >> 32 for p in seen)
    assert pop == sorted(freq, key=lambda i: (-freq[i], i))[:k]
    sample = sorted(set(i for i in seeds if i < size), key=lambda i: (-freq[i], i))
    chosen = set(sample[::max(1, len(sample) // 32)][:32] + sample[-1:])
    audience = defaultdict(list)
    for p in seen:
        if p >> 32 in chosen:
            audience[p & 0xffffffff].append(p >> 32)
    overlap = defaultdict(Counter)
    for p in seen:
        for seed in audience.get(p & 0xffffffff, ()):
            overlap[seed][p >> 32] += 1
    expected = {}
    for seed, counts in overlap.items():
        def key(i):
            score = counts[i] / (math.sqrt(freq[i]) * math.sqrt(freq[seed]))
            return -min(1., score), i
        order = sorted(counts, key=key)
        expected[seed] = list(dict.fromkeys(order + pop))[:k]
    checked = 0
    for j, seed in enumerate(seeds):
        if seed >= size or seed in chosen:
            want = pop if seed >= size else expected[seed]
            assert list(ranks[j*k:(j+1)*k]) == want, f"oracle mismatch at request offset {j}"
            checked += 1
    return seen, dict(distinct_seeds=len(chosen), exact_lists_including_fallback=checked)


def metrics(order, truth, discounts):
    hits = [w for i, w in zip(order, discounts) if i in truth]
    return len(hits) / len(truth), sum(hits) / sum(discounts[:len(truth)])


def score(stats, k, seeds, labels, pop, ranks, seen):
    size = stats["catalogue"]
    discounts = [1 / math.log2(j + 2) for j in range(k)]
    totals, products = defaultdict(Counter), defaultdict(set)
    exposed = set()
    for j, (u, group) in enumerate(labels):
        result = ranks[j*k:(j+1)*k]
        assert len(set(result)) == k and max(result) < size
        exposed.update(result)
        truth = {i for i, _ in group}
        purchases = {i for i, purchase in group if purchase}
        slices = ["all", "known_seed" if seeds[j] < size else "fallback"]
        if u >= stats["fit_users"]:
            slices.append("cold_user")
        if max(truth) >= size:
            slices.append("contains_unseen")
        if purchases:
            slices.append("transactions")
        for name in slices:
            target = purchases if name == "transactions" else truth
            products[name].update(target)
            c = totals[name]
            c["requests"] += 1
            c["targets"] += len(target)
            c["reachable"] += sum(i < size for i in target)
            c["repeat_targets"] += sum(((i << 32) | u) in seen for i in target)
            for model, order in (("pop", pop), ("native", result)):
                recall, ndcg = metrics(order, target, discounts)
                c[model + "_recall"] += recall
                c[model + "_ndcg"] += ndcg
        seen.update((i << 32) | u for i in truth)
    for name, c in totals.items():
        for key in list(c):
            if key.endswith(("_recall", "_ndcg")):
                c[key] /= c["requests"]
        c["target_coverage"] = c["reachable"] / c["targets"]
        c["distinct_items"] = len(products[name])
        c["item_coverage"] = sum(i < size for i in products[name]) / len(products[name])
    stats["native_items_returned"] = len(exposed)
    return dict(totals)


def check(worker):
    # Duplicate pair, tied neighbours, isolated item, unknown seed, short positive prefix.
    pairs = array("I", [0, 0, 0, 0, 0, 1, 1, 0, 2, 1, 3, 2])
    seeds = array("I", [0, 3, 4])
    ranks, pop, _ = run(worker, 3, 4, 3, pairs, seeds)
    assert list(ranks) == [0, 1, 2, 3, 0, 1, 0, 1, 2]
    oracle(pairs, seeds, 4, 3, pop, ranks)
    # One reachable and one impossible target; both must contribute to IDCG.
    recall, ndcg = metrics([0, 1], {1, 4}, [1., 1 / math.log2(3)])
    assert recall == .5 and math.isclose(ndcg, .38685280723454163)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["amazon", "rocket"])
    parser.add_argument("--data-root", type=Path, required=True, help="BenchAtlas checkout")
    parser.add_argument("--worker", type=Path, default=Path("target/release/examples/atlas_events"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    check(args.worker.resolve())
    k = 10 if args.dataset == "amazon" else 20
    start = perf_counter()
    stats, pairs, seeds, labels = prepare(args.data_root, args.dataset)
    prepared = perf_counter()
    ranks, pop, perf = run(args.worker.resolve(), stats["fit_users"], stats["catalogue"], k, pairs, seeds)
    served = perf_counter()
    seen, checks = oracle(pairs, seeds, stats["catalogue"], k, pop, ranks)
    assert len(seen) == perf["distinct_pairs"]
    quality = score(stats, k, seeds, labels, pop, ranks, seen)
    perf.update(prepare_s=prepared-start, worker_with_pipe_s=served-prepared,
                verify_and_score_s=perf_counter()-served,
                python_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024))
    print(json.dumps(dict(dataset=args.dataset, k=k, data=stats, quality=quality,
                          performance=perf, oracle=checks, python=platform.python_version(),
                          protocol_sha256=digest(Path(__file__).with_name("PROTOCOL.md"))),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
