"""Run the MovieLens comparison from the original noncompact study."""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
from time import perf_counter

from summary import ARCHIVE, HERE, INPUTS, METHODS, SEEDS, STUDY, archive_digest, check, fingerprint, read, sha, validate
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run

COLD = 2**32 - 1


def partitions(source, task):
    info = read(source / "split.json")
    check(info["partitions"] == task["partitions"] and info["source_sha256"] == task["source_sha256"]
          and info["outer"] == task["outer"], "MovieLens source or split")
    splits = []
    for name, n in (("fit", 68_000), ("valid", 12_000), ("test", 20_000)):
        path = source / f"{name}.csv"
        labels = source / f"{name}.y"
        check(sha(path) == task["partitions"][name]["csv_sha256"]
              and sha(labels) == task["input"]["hashes"][labels.name], "CSV or label drift")
        with path.open(encoding="utf-8", newline="") as raw:
            rows = csv.reader(raw)
            check(next(rows) == ["user", "item", "target"], "column order")
            ratings = [tuple(map(int, row)) for row in rows]
        check(len(ratings) == n and all(1 <= y <= 5 for _, _, y in ratings)
              and labels.read_bytes() == b"".join(struct.pack("<f", y) for _, _, y in ratings), "ratings")
        splits.append(ratings)
    check(len({(u, i) for part in splits for u, i, _ in part}) == 100_000, "duplicate pair")
    fit, valid, test = splits
    users = {u: j for j, u in enumerate(sorted({u for u, _, _ in fit}))}
    items = {i: j for j, i in enumerate(sorted({i for _, i, _ in fit}))}
    check(len(users) == 943 and len(items) == 1622, "training dimensions")
    check(all(u in users for u, _, _ in valid + test)
          and [sum(i not in items for _, i, _ in rows) for rows in (valid, test)] == [29, 36],
          "cold-start population")
    check(len({u for u, _, _ in test}) == 459 and len({u for u, _, y in test if y >= 4}) == 456,
          "test user population")
    return splits, users, items


def inputs(source, root, task):
    splits, users, items = partitions(source, task)
    mapped = [[(users[u], items.get(i, COLD), y) for u, i, y in part] for part in splits]
    for name, part in zip(("fit", "valid"), mapped[:2], strict=True):
        with (root / (name + ".bin")).open("xb") as out:
            for row in part:
                out.write(struct.pack("<IId", *row))
    with (root / "queries.bin").open("xb") as out:
        for u, i, _ in mapped[1] + mapped[2]:
            out.write(struct.pack("<II", u, i))
    return splits[2], mapped, set(items)


def scores(path, count):
    values = [v for v, in struct.iter_unpack("<d", path.read_bytes())]
    check(len(values) == count and all(map(math.isfinite, values)), "invalid prediction file")
    return values


def evaluate(test, values, known):
    groups = defaultdict(list)
    cold, warm, errors = [], [], []
    for (u, item, y), value in zip(test, values, strict=True):
        error = value - y
        errors.append(error)
        (warm if item in known else cold).append(error)
        groups[u].append((-value, item, y >= 4, error**2))

    def rmse(sample):
        return math.sqrt(math.fsum(v*v for v in sample) / len(sample))

    weights = [1 / math.log2(i + 2) for i in range(10)]
    ndcg, mse = [], {}
    for u, group in groups.items():
        ideal = math.fsum(weights[:sum(row[2] for row in group)])
        dcg = math.fsum(w * row[2] for w, row in zip(weights, sorted(group)))
        ndcg.append(dcg / ideal if ideal else 0.)
        mse[u] = math.fsum(row[3] for row in group) / len(group)
    metrics = dict(rmse=rmse(errors), mae=math.fsum(map(abs, errors))/len(errors),
                   known_rmse=rmse(warm), cold_rmse=rmse(cold), ndcg=math.fsum(ndcg)/len(ndcg))
    return metrics, mse


def archived(source, task, test, known):
    records, users = {}, {}
    for row in task["runs"]:
        name = row["engine"] if row["seed"] is None else f'{row["engine"]}-{row["seed"]}'
        path = source / name / "score.bin"
        check(sha(path) == row["answers_sha256"], "archived scores")
        metrics, users[name] = evaluate(test, scores(path, 20_000), known)
        check(all(abs(metrics[k] - row["metrics"][k]) <= 1e-10 for k in ("mae", "rmse")), "control errors")
        records[name] = dict(answers=sha(path), metrics=metrics)
    return records, users


def reconstruct(path, mapped, factors):
    mean, k, users, items = read(path)
    width = 1 + factors
    train, valid, test = mapped
    check(k == factors and mean == sum(y for _, _, y in train) / len(train)
          and len(users) == 943 * width and len(items) == 1622 * width
          and all(map(math.isfinite, users + items)), "rating parameters")
    guesses = []
    for u, i, _ in valid + test:
        a, b = width*u, width*i
        base = mean + users[a]
        if i != COLD:
            base += items[b] + math.fsum(users[a+j] * items[b+j] for j in range(1, width))
        guesses.append(base)
    check(all(map(math.isfinite, guesses)), "independent reconstruction overflow")
    return guesses


def timing(raw, n):
    check(len(raw) == n and all(type(v) is int and v >= 0 for v in raw), "clock samples")
    ordered = sorted(raw)
    return dict(ns=[ordered[(n * q + 99)//100 - 1] for q in (50, 95, 99)],
                zeros=raw.count(0), total=sum(raw))


def trial(worker, root, name, seed, mapped, test, known):
    factors = METHODS[name]
    dest = root / f"{name}-{seed}"
    dest.mkdir()

    def invoke(action):
        start = perf_counter()
        output = subprocess.check_output([worker, action, root, dest, str(factors), str(seed)], timeout=90)
        wall = perf_counter() - start
        record = dict(wall_s=wall, **json.loads(output))
        write(dest / (action + ".json"), record)
        return record

    fit = invoke("fit")
    model = dest / "model.json"
    pin = sha(model)
    export = invoke("score")
    serving = invoke("serve")
    check(pin == sha(model) and export["rows"] == 32_000, "restored model or export")
    path = dest / "score.bin"
    values = scores(path, 32_000)
    rebuilt = reconstruct(model, mapped, factors)
    diff = max(abs(a - b) for a, b in zip(values, rebuilt, strict=True))
    valid = mapped[1]
    loss = math.sqrt(math.fsum((rebuilt[j] - y)**2 for j, (_, _, y) in enumerate(valid))/len(valid))
    check(diff <= 1e-10 and abs(loss - min(fit["curve"])) <= 1e-10, "restored predictions or loss")
    answers = path.read_bytes()[12_000*8:]
    probe = dest / "serve.bin"
    check(probe.read_bytes() == answers[:8] + answers[:64*8] * 2, "cold or batch probes")
    metrics, users = evaluate(test, values[12_000:], known)
    single, batch = serving.pop("single"), serving.pop("batch")
    serving.update(single=timing(single, 512), batch=timing(batch, 128), clocks=fingerprint([single, batch]))
    return dict(fit=fit, model=pin, model_bytes=model.stat().st_size, validation=loss,
                max_abs=diff, export_s=export["wall_s"], scores=sha(path), probe=sha(probe),
                metrics=metrics, serving=serving), users


def measure(args):
    study = read(STUDY)["main"]["movies"]
    source, root = args.study / "movies", args.measure
    test, mapped, known = inputs(source, root, study)

    def pins():
        return dict(worker=sha(args.worker), inputs={k: sha(root / (k + ".bin"))
                                                   for k in ("fit", "valid", "queries")})

    original = pins()
    controls, mse = archived(source, study, test, known)
    check(original["inputs"] == INPUTS and archive_digest(controls) == ARCHIVE, "fit inputs or controls")
    pairs = []
    for i, seed in enumerate(SEEDS):
        pair = {}
        for key in tuple(METHODS)[::(-1 if i % 2 else 1)]:
            pair[key], mse[key] = trial(args.worker, root, key, seed, mapped, test, known)
        counts = {}
        for key in ("bias", "native"):
            reference = mse["bias" if key == "bias" else f"native-{seed}"]
            changes = [value - reference[u] for u, value in mse["factors"].items()]
            counts[key] = [sum(x < 0 for x in changes), sum(x == 0 for x in changes), sum(x > 0 for x in changes)]
        pairs.append(dict(seed=seed, runs=pair, user_counts=counts))
    check(original == pins(), "worker or inputs changed")
    write(root / "pairs.json", dict(protocol=sha(HERE / "protocol.md"), study=sha(STUDY), **original,
                                    python=platform.python_version(), system=[platform.system(), platform.machine()],
                                    archived=controls, pairs=pairs))


def collect(args):
    check(not any(k.startswith("Malloc") for k in os.environ), "use the standard allocator")
    root = args.collect
    root.mkdir(mode=0o700)
    check(not pressure() and shutil.disk_usage(root).free > 1280*MIB, "insufficient headroom")
    command = [sys.executable, "-B", __file__, "--measure", root, "--worker", args.worker, "--study", args.study]
    stats = run(command, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                timeout_s=900, rss_mib=768, reserve_mib=1024)
    write(root / "process.json", stats)
    check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
    evidence = dict(process=stats, **read(root / "pairs.json"))
    validate(evidence)
    write(root / "ratings.json", evidence)
    print("Verified six fresh fits, seven archived predictions and all 20,000 ratings")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect", type=resolve)
    group.add_argument("--measure", type=resolve)
    cli.add_argument("--study", type=resolve, required=True)
    cli.add_argument("--worker", type=resolve, required=True)
    args = cli.parse_args()
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        collect(args)
