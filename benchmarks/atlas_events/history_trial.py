"""Replay one archive. The worker sees histories, never held-out actions or targets."""
from array import array
from collections import Counter, defaultdict
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import evaluate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from evidence import check, read


def prior_items(pairs, seeds, labels, size, k):
    """Append a whole group only after exporting its prior K available products."""
    active = {u: {} for u, _ in labels}

    def visit(row, item):
        if item < size:
            row.pop(item, None)
            row[item] = None
            if len(row) > k:
                del row[next(iter(row))]

    for item, user in zip(pairs[::2], pairs[1::2], strict=True):
        if user in active:
            visit(active[user], item)
    inputs = array("I")
    for seed, (user, group) in zip(seeds, labels, strict=True):
        row = active[user]
        inputs.extend((seed, len(row)))
        inputs.extend(row)
        for item, _ in group:
            visit(row, item)
    return inputs


def quantiles(times):
    ordered = sorted(times)
    n = len(times)
    return dict(n=n, sum=sum(times), **{f"p{q}": ordered[(n*q + 99)//100 - 1] for q in (50, 95, 99)})


def serve(worker, method, users, size, k, pairs, seeds, queries=None, pop=None):
    cosine = method == "cosine"
    events = array("I") if method == "recent" else pairs
    header = array("I", [users, size, k, len(events)//2, len(seeds)])
    payload = (seeds,) if cosine else (pop, queries)
    check(header.itemsize == 4 and array("Q").itemsize == 8, "unsupported word size")
    command = [worker, "--clocks" if cosine else "--" + method]
    raw = subprocess.check_output(command, input=b"".join((header, events, *payload)), timeout=900)
    end = 4 * k * len(seeds)
    ranks = array("I", raw[:end])
    if cosine:
        pop = array("I", raw[end:end + 4*k])
        end += 4*k
    times = array("Q", raw[end:end + 8*len(seeds)])
    report = json.loads(raw[end + 8*len(seeds):])
    known = [t for seed, t in zip(seeds, times, strict=True) if seed < size]
    if cosine:
        check(report["native_request_ns"] == quantiles(times)
              and report["known_seed_request_ns"] == quantiles(known), "cosine timing ranks")
        report = dict(build_ns=report["native_build_ns"]["p50"], index_bytes=report["index_bytes"],
                      csr_bytes=report["csr_bytes"], distinct_pairs=report["distinct_pairs"],
                      peak_bytes=report["worker_peak_rss_bytes"])
    report.update(all_ns=quantiles(times), known_ns=quantiles(known), zeros=times.count(0),
                  clocks=hashlib.sha256(times).hexdigest(), ordered=hashlib.sha256(ranks).hexdigest())
    return ranks, pop, times, report


def fixture(worker):
    evaluate.check(worker)
    # Item 0 has equally common successors 3 and 2, in that encounter order.
    pairs = array("I", [0, 0, 0, 1, 4, 2, 1, 3, 0, 0, 3, 0, 2, 1, 0, 2, 1, 3, 0, 4])
    seeds = array("I", [0, 2, 5, 5, 0])
    labels = [(2, [(3, False), (2, True)]), (2, [(5, False)]), (2, [(4, False)]),
              (5, [(1, False)]), (4, [(3, False)])]
    prior = prior_items(pairs, seeds, labels, 5, 3)
    pop = array("I", [0, 1, 2])
    for name, first, last in (("recent", [0, 4, 1], [0, 1, 2]), ("next", [0, 4, 2], [0, 2, 3])):
        ranks, _, _, report = serve(worker, name, 5, 5, 3, pairs, seeds, prior, pop)
        check(list(ranks) == first + [2, 3, 0] * 2 + [0, 1, 2] + last
              and report["transitions"] == (3 if name == "next" else 0), "event history fixture")


def oracle(pairs, labels, seeds, users, size, k):
    """Independent last-item scan and untruncated histories for the requested users."""
    history = {u: [] for u, _ in labels}
    requested = set(seeds)
    last = array("I", [size]) * users
    counts = defaultdict(Counter)
    transitions = 0
    for i, u in zip(pairs[::2], pairs[1::2], strict=True):
        before = last[u]
        if before < size and before != i:
            transitions += 1
            if before in requested:
                counts[before][i] += 1
        last[u] = i
        if u in history:
            history[u].append(i)
    order = {s: sorted(row, key=lambda i: (-row[i], i))[:k] for s, row in counts.items()}
    return history, order, transitions


def tally(row, truth, earlier, lists, discounts, size):
    repeat = truth & earlier
    row["requests"] += 1
    row["targets"] += len(truth)
    row["repeat_targets"] += len(repeat)
    row["reachable"] += sum(i < size for i in truth)
    hits = {}
    for key, order in lists.items():
        hits[key] = truth.intersection(order)
        row[key + "_repeat"] += len(hits[key] & repeat)
        row[key + "_new"] += len(hits[key] - repeat)
        recall, ndcg = evaluate.metrics(order, truth, discounts)
        row[key + "_recall"] += recall
        row[key + "_ndcg"] += ndcg
    for key in ("cosine", "recent"):
        for label, diff in (("gained", hits["next"] - hits[key]), ("lost", hits[key] - hits["next"])):
            row[f"{key}_new_{label}"] += len(diff - repeat)
            row[f"{key}_repeat_{label}"] += len(diff & repeat)


def check_lists(data, pairs, seeds, labels, k, pop, ranks, transitions):
    users, size = data["fit_users"], data["catalogue"]
    history, order, total = oracle(pairs, labels, seeds, users, size, k)
    check(total == transitions, "non-self transition count")
    earlier = {u: set(row) for u, row in history.items()}
    discounts = [1 / math.log2(i + 2) for i in range(k)]
    scores = defaultdict(Counter)
    for j, (seed, (u, group)) in enumerate(zip(seeds, labels, strict=True)):
        prefix = history[u]
        check(seed == (prefix[-1] if prefix else size), "last product drift")
        lists = {key: list(v[j*k:(j+1)*k]) for key, v in ranks.items()}
        common = []
        for i in reversed(prefix):
            if i < size and i not in common:
                common.append(i)
                if len(common) == k:
                    break
        for key, extra in (("recent", ()), ("next", order.get(seed, ()))):
            expected = list(dict.fromkeys(chain(common, extra, pop)))[:k]
            check(len(expected) == k and expected == lists[key], f"{key}: ordered list mismatch")
        truth = {i for i, _ in group}
        purchases = {i for i, bought in group if bought}
        slices = ["all", "known_seed" if seed < size else "fallback"]
        if u >= users:
            slices.append("cold_user")
        if max(truth) >= size:
            slices.append("contains_unseen")
        for name in slices:
            tally(scores[name], truth, earlier[u], lists, discounts, size)
        if purchases:
            tally(scores["transactions"], purchases, earlier[u], lists, discounts, size)
        earlier[u].update(truth)
        prefix.extend(i for i, _ in group)
    for row in scores.values():
        for key in row:
            if key.endswith(("_recall", "_ndcg")):
                row[key] /= row["requests"]
    return scores


def trial(worker, atlas, dataset, folder):
    baseline = read(HERE / (dataset + ".json"))
    k = baseline["k"]
    start = perf_counter()
    data, pairs, seeds, labels = evaluate.prepare(atlas, dataset)
    users, size = data["fit_users"], data["catalogue"]
    queries = prior_items(pairs, seeds, labels, size, k)
    prep = perf_counter() - start
    ranks, costs, pop = {}, {}, None
    for method in ("cosine", "recent", "next"):
        start = perf_counter()
        ranks[method], pop, times, report = serve(worker, method, users, size, k, pairs, seeds, queries, pop)
        report["pipe_s"] = perf_counter() - start
        costs[method] = report
        for suffix, values in (("times", times), ("ranks", ranks[method])):
            with (folder / f"{method}.{suffix}").open("xb") as out:
                values.tofile(out)
    start = perf_counter()
    seen, audit = evaluate.oracle(pairs, seeds, size, k, list(pop), ranks["cosine"])
    check(len(seen) == costs["cosine"]["distinct_pairs"] and audit == baseline["oracle"], "cosine oracle")
    quality = evaluate.score(data, k, seeds, labels, pop, ranks["cosine"], seen)
    check(data == baseline["data"] and quality == baseline["quality"], "cosine baseline")
    del seen
    scores = check_lists(data, pairs, seeds, labels, k, pop, ranks, costs["next"]["transitions"])
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(prepare_s=prep, verify_s=elapsed, python_bytes=peak * (1 if sys.platform == "darwin" else 1024),
                costs=costs, scores=scores, source=data["sha256"], requests=len(seeds))


if __name__ == "__main__":
    check(__debug__, "run with assertions enabled")
    if len(sys.argv) == 2:
        fixture(Path(sys.argv[1]))
        print("Verified cosine, duplicate, simultaneous, cold, tied and unavailable-item cases")
    else:
        _, binary, root, name, output = sys.argv
        print(json.dumps(trial(Path(binary), Path(root), name, Path(output)), allow_nan=False))
