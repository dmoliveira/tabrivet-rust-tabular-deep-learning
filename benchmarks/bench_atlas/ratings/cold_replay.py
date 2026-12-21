"""Rebuild cold-movie folds, run isolated Rust workers and check their predictions."""
import argparse
from collections import defaultdict
import hashlib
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
from zipfile import ZipFile

from replay import COLD, partitions, scores, timing
from summary import HERE, PUBLISHED, SEEDS, STUDY, check, fingerprint, read, sha
from cold_summary import BLOCKS, IDS, LABELS, METADATA, PROTOCOL, schedule, validate
from atlas_paths import resolve
from cycle import THREADS, write
from cycle_guard import MIB, pressure, run


def genres(archive, task):
    check(archive.stat().st_size == 4_924_029 and [sha(archive)] == task["source_sha256"], "MovieLens archive")
    with ZipFile(archive) as src:
        files = {name: src.read("ml-100k/" + name) for name in METADATA}
    check({k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == METADATA, "genre source files")
    ids = [int(line.split(b"|")[1]) for line in files["u.genre"].splitlines() if line]
    check(ids == list(range(19)), "genre order")
    result = {}
    for movie, row in enumerate(files["u.item"].splitlines(), 1):
        fields = row.split(b"|")
        check(len(fields) == 24 and int(fields[0]) == movie and set(fields[5:]) <= {b"0", b"1"},
              "genre vector")
        result[movie] = tuple(j for j, flag in enumerate(fields[5:]) if flag == b"1")
        check(1 <= len(result[movie]) <= 6, "genre count")
    check(len(result) == 1682 and sum(map(len, result.values())) == 2893, "catalogue size")
    return result


def inputs(folder):
    return fingerprint([sha(folder / (k + ".bin")) for k in ("fit", "valid", "tags", "queries")])


def prepare(folder, splits, tags, block):
    def reserve(movie):
        return movie % 5 == block

    fit, valid = [[r for r in rows if not reserve(r[1])] for rows in splits[:2]]
    test = [(j, r) for j, r in enumerate(splits[2]) if block == 5 or reserve(r[1])]
    users = {u: j for j, u in enumerate(sorted({u for u, _, _ in fit}))}
    items = {i: j for j, i in enumerate(sorted({i for _, i, _ in fit}))}
    held = {i for _, (_, i, _) in test}
    check((len(fit), len(valid), len(test), len(items), len(held)) == BLOCKS[block]
          and len(users) == 943 and (block == 5 or not held.intersection(items.keys() | {i for _, i, _ in valid})),
          "cold fold shape or leakage")

    def mask(movie):
        return sum(1 << j for j in tags[movie])

    folder.mkdir()
    for name, rows in (("fit", fit), ("valid", valid)):
        with (folder / (name + ".bin")).open("xb") as out:
            for u, i, y in rows:
                out.write(struct.pack("<IId", users[u], items.get(i, COLD), y))
    with (folder / "tags.bin").open("xb") as out:
        for i in items:
            out.write(struct.pack("<I", mask(i)))
    with (folder / "queries.bin").open("xb") as out:
        for u, i, _ in valid:
            out.write(struct.pack("<III", users[u], items.get(i, COLD), 0))
        for _, (u, i, _) in test:
            out.write(struct.pack("<III", users[u], items.get(i, COLD), mask(i)))
    check(inputs(folder) == IDS[block], "ordered fold inputs")
    return fit, valid, test, users, items


def rebuild(folder, split, tags):
    fit, valid, test, users, items = split
    mean, k, user, movie = read(folder / "model.json")
    n, table = read(folder / "tags.json")
    check(k == 24 and n == 19 and len(user) == 25*len(users) and len(movie) == 25*len(items)
          and len(table) == 20*(len(users)+1) and all(map(math.isfinite, user + movie + table))
          and mean == sum(y for _, _, y in fit)/len(fit), "saved dimensions, parameters or mean")
    base = {u: mean + user[j*25] for u, j in users.items()}

    def original(u, i):
        if i not in items:
            return base[u]
        a, b = 25*users[u], 25*items[i]
        return base[u] + movie[b] + math.fsum(user[a+j]*movie[b+j] for j in range(1, 25))

    # Reconstruct from observations in original ID space, without the worker's genre table.
    cells = defaultdict(list)
    for u, i, y in fit:
        for tag in tags[i]:
            cells[None, tag].append(y - base[u])
            cells[u, tag].append(y - base[u])
    global_ = [math.fsum(cells[None, j])/max(1, len(cells[None, j])) for j in range(19)]
    personal = {}
    for u in users:
        personal[u] = [(math.fsum(cells[u, j]) + 10*g)/(len(cells[u, j])+10) for j, g in enumerate(global_)]
    rows = [mean, *global_]
    for u in users:
        rows.extend([base[u], *personal[u]])
    error = max(abs(a-b) for a, b in zip(rows, table, strict=True))
    expected = [original(u, i) for u, i, _ in valid]
    for _, (u, i, _) in test:
        score = original(u, i)
        expected.append(score)
        for offsets in (global_, personal[u]):
            expected.append(score if i in items else score + math.fsum(offsets[j] for j in tags[i])/len(tags[i]))
    return expected, error


def metrics(rows):
    squared, absolute = [], []
    movies, users = defaultdict(list), defaultdict(list)
    for u, i, error in rows:
        squared.append(error**2)
        absolute.append(abs(error))
        movies[i].append(error**2)
        users[u].append(error**2)

    def avg(values):
        return math.fsum(values)/len(values)

    return (dict(rmse=math.sqrt(avg(squared)), mae=avg(absolute), movie_mse=avg([avg(x) for x in movies.values()])),
            {u: avg(x) for u, x in users.items()})


def trial(worker, folder, block, index, split, tags):
    seed = SEEDS[index]
    dest = folder / str(seed)
    dest.mkdir()

    def invoke(action):
        start = perf_counter()
        raw = subprocess.check_output([worker, action, folder, dest, "24", str(seed), "--cold-block", str(block)],
                                      timeout=90)
        result = dict(wall_s=perf_counter()-start, **json.loads(raw))
        write(dest / (action + ".json"), result)
        return result

    def saved():
        return {k: [sha(dest / (k+".json")), (dest / (k+".json")).stat().st_size] for k in ("model", "tags")}

    fit = invoke("fit")
    files = saved()
    export = invoke("score")
    _, valid, test, _, items = split
    n = len(valid)
    check(export["rows"] == n+len(test) and export["unknown"] == (36 if block == 5 else len(test)),
          "export sizes")
    path = dest / "score.bin"
    actual = scores(path, n+3*len(test))
    expected, table_error = rebuild(dest, split, tags)
    delta = max(abs(a-b) for a, b in zip(actual, expected, strict=True))
    loss = math.sqrt(math.fsum((expected[j]-y)**2 for j, (_, _, y) in enumerate(valid))/n)
    check(delta <= 1e-10 and table_error <= 1e-10 and abs(loss - min(fit["curve"])) <= 1e-10,
          "genre offsets, restored predictions or factor checkpoint")
    columns = {k: actual[n+j::3] for j, k in enumerate(LABELS)}
    baseline = b"".join(struct.pack("<d", v) for v in actual[:n] + columns["user"])
    row = dict(fit=fit, saved=files, export_s=export["wall_s"], validation=loss, max_abs=delta, tag_abs=table_error,
               scores=sha(path), original=hashlib.sha256(baseline).hexdigest(), serving={})
    if block == 5:
        for j, (_, (_, i, _)) in enumerate(test):
            if i in items:
                check(len({struct.pack("<d", v[j]) for v in columns.values()}) == 1, "changed known item")
    for key in schedule(block, index):
        action = "serve" if key == "user" else "serve-tags"
        record = invoke(action)
        probe = dest / (action + ".bin")
        first = b"".join(struct.pack("<d", v) for v in columns[key][:64])
        check(probe.read_bytes() == first[:8] + first*2, "probe drift")
        one, many = record.pop("single"), record.pop("batch")
        record.update(single=timing(one, 512), batch=timing(many, 128), clocks=fingerprint([one, many]))
        row["serving"][key] = dict(probe=sha(probe), series=[fingerprint(one), fingerprint(many)], cost=record)
    check(files == saved(), "saved model changed")
    errors = {k: [(j, (u, i, v-y)) for (j, (u, i, y)), v in zip(test, values, strict=True) if i not in items]
              for k, values in columns.items()}
    row["metrics"] = {k: metrics([r for _, r in part])[0] for k, part in errors.items()}
    return row, errors


def pooled(parts):
    result, people = {}, {}
    for key, values in parts.items():
        ordered = sorted(values)
        check([i for i, _ in ordered] == list(range(20_000)), "incomplete or duplicated test ratings")
        result[key], people[key] = metrics([r for _, r in ordered])
    changes = {}
    for k in ("user", "global"):
        diff = [v - people[k][u] for u, v in people["personal"].items()]
        changes[k] = [sum(x < 0 for x in diff), sum(x == 0 for x in diff), sum(x > 0 for x in diff)]
    return dict(metrics=result, users=changes)


def measure(args):
    task = read(STUDY)["main"]["movies"]
    root = args.measure
    tags = genres(args.archive, task)
    splits, _, _ = partitions(args.study / "movies", task)
    worker = sha(args.worker)
    parts = [{k: [] for k in LABELS} for _ in SEEDS]
    blocks = []
    for block in range(6):
        folder = root / str(block)
        split = prepare(folder, splits, tags, block)
        runs = []
        for j, _ in enumerate(SEEDS):
            row, errors = trial(args.worker, folder, block, j, split, tags)
            if block < 5:
                for k, values in errors.items():
                    parts[j][k].extend(values)
            runs.append(row)
        check(inputs(folder) == IDS[block], "fold inputs changed")
        blocks.append(dict(inputs=IDS[block], runs=runs))
        print("block", block, "three restored fits and test exports checked", flush=True)
    check(worker == sha(args.worker) and sha(HERE / "ratings.json") == PUBLISHED, "worker or original record")
    write(root / "blocks.json", dict(protocol=sha(PROTOCOL), study=sha(STUDY), original=PUBLISHED,
                                     metadata=METADATA, worker=worker, system=[platform.system(), platform.machine()],
                                     python=platform.python_version(), blocks=blocks, pooled=list(map(pooled, parts))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=resolve)
    mode.add_argument("--measure", type=resolve)
    for flag in ("study", "archive", "worker"):
        cli.add_argument("--" + flag, type=resolve, required=True)
    args = cli.parse_args()
    if args.measure:
        measure(args)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        root = args.collect
        root.mkdir(mode=0o700)
        check(not any(k.startswith("Malloc") for k in os.environ) and not pressure()
              and shutil.disk_usage(root).free > 1280*MIB, "allocator or headroom")
        cmd = [sys.executable, "-B", __file__, "--measure", root, "--study", args.study,
               "--archive", args.archive, "--worker", args.worker]
        stats = run(cmd, root, dict(os.environ, **dict.fromkeys(THREADS, "1")),
                    timeout_s=900, rss_mib=768, reserve_mib=1024)
        write(root / "process.json", stats)
        check(stats["exit"] == 0 and stats["stop"] is None, str(stats))
        data = dict(process=stats, **read(root / "blocks.json"))
        validate(data)
        write(root / "cold-items.json", data)
        print("Verified 18 selected fits, 30 serving processes and 20,000 out-of-block ratings per seed")
