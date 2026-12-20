"""Shared fit, prediction and order checks for paired native training replays."""
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from cycle import write
from cycle_records import fingerprint, positive
from evidence import SEEDS, check, read, sha, valid_sha
from ieee_report import minimum_elapsed_ns


def alternating(builds, tags, blocks):
    for block in range(blocks):
        for i, tag in enumerate(tags):
            yield block, tag, builds if (block + i) % 2 == 0 else builds[::-1]


def schedule(builds, recipes):
    # Keep alternating at seed boundaries, even with an odd number of recipes.
    tags = [f"{recipe}-{seed}" for seed, recipe in product(SEEDS, recipes)]
    return alternating(builds, tags, 4)


def binaries(paths):
    return {k: [sha(p / "tabrivet"), sha(p / "examples/atlas_native")] for k, p in paths.items()}


def train(source, dest, tag, build, base, task):
    import resource
    from collect import run
    from compact import identity
    from refit_compare import trace

    def cpu():
        t = resource.getrusage(resource.RUSAGE_CHILDREN)
        return t.ru_utime + t.ru_stime

    recipe = source / (tag + ".yaml")
    check(sha(recipe) == base["fit"]["recipe_sha256"], "recipe changed")
    start = cpu()
    raw = run(build / "tabrivet", "train", recipe, "--run", dest)
    elapsed = cpu() - start
    write(dest / "fit.json", dict(**raw, cpu_s=elapsed))
    check(raw["status"] in ("completed", "early_stopped"), "incomplete fit")
    for key, part in (("train", "fit"), ("validation", "valid")):
        check(raw["inputs"][key]["sha256"] == task["partitions"][part]["csv_sha256"], "input drift")
    fit = dict(selected=raw["best"]["epoch"], epochs=raw["completed_epochs"],
               validation=raw["best"]["metrics"])
    check(all(v == base["fit"][k] for k, v in fit.items()) and
          raw["rows_this_invocation"] == fit["epochs"] * task["partitions"]["fit"]["rows"],
          "checkpoint or training rows changed")
    curve = trace(dest, fit, "log_loss" if task["classes"] else "rmse")
    model = identity(dest / "best.safetensors")
    check(model == base["fit"]["content_sha256"], "model changed")
    record = dict(wall_s=raw["wall_s"], cpu_s=elapsed, peak_bytes=raw["peak_rss_bytes"],
                  model=model, selected=fit["selected"], trace=fingerprint(curve))
    return record, curve, raw["elapsed_seconds"]


def score(data, dest, build, base, task):
    from collect import run
    from verify import clock_summary

    width = task["ramp_input" if base["engine"] == "ramps" else "input"]["width"]
    classes = task["classes"]
    for action in ("score", "serve"):
        result = run(build / "examples/atlas_native", action, data, dest / "best.safetensors",
                     str(width), str(classes), "--output", dest / f"{action}.bin")
        write(dest / f"{action}.json", result)
    size = 8 * max(1, classes)
    scores = (dest / "score.bin").read_bytes()
    check(len(scores) == size * task["partitions"]["test"]["rows"] and
          (dest / "serve.bin").read_bytes() == scores[:size] + scores[:64*size] * 2, "serving probe")
    answers = sha(dest / "score.bin")
    check(answers == base["answers_sha256"], "prediction changed")
    times = [result["first_ns"], result["load_ns"], *result["single"], *result["batch"]]
    check(all(type(t) is int and t > 0 for t in times) and sum(times) <= result["wall_s"] * 1e9,
          "impossible raw request times")
    return dict(answers=answers, serving=clock_summary(result), serve_s=result["wall_s"])


def dense_trial(source, dest, tag, build, task, base):
    """Encode the test rows with this fit's checkpoint, then check the full export and probe."""
    import numpy as np
    from collect import run
    from splits import digest
    from verify import quality

    record, curve, loop = train(source, dest, tag, build, base, task)
    encoded = task["ramp_input" if base["engine"] == "ramps" else "input"]
    with TemporaryDirectory(dir=dest) as tmp:
        data = Path(tmp)
        result = run(build / "examples/atlas_native", "encode", source / "test.csv",
                     dest / "best.safetensors", "0", "0", "--output", data / "test")
        check(result["width"] == encoded["width"] and result["rows"] == task["partitions"]["test"]["rows"],
              "test dimensions")
        with (data / "test.f32").open("rb") as f:
            (data / "probe.f32").write_bytes(f.read(64 * encoded["width"] * 4))
        hashes = {k: digest(data / k) for k in ("test.f32", "probe.f32")}
        check(all(v == encoded["hashes"][k] for k, v in hashes.items()), "encoded matrix or probe drift")
        write(dest / "encoded.json", dict(**result, hashes=hashes))
        record.update(score(data, dest, build, base, task))
    predictions = np.fromfile(dest / "score.bin", "<f8").reshape(-1, max(1, task["classes"]))
    metrics = quality(source, task, base["engine"], predictions)
    check(metrics == base["metrics"], "quality drift")
    raw = read(dest / "serve.json")
    record.update(loop_s=loop, primary=metrics[task["primary"]], clocks=fingerprint([raw["single"], raw["batch"]]))
    return record, curve


def verify(data, builds, recipes, base, traces, *, shared_scorer=False):
    verify_ordered(data, builds, schedule(builds, recipes), base, traces, shared_scorer=shared_scorer)


def verify_ordered(data, builds, plan, base, traces, *, shared_scorer=False):
    pins = data["workers"]
    check(tuple(pins) == builds and all(len(v) == 2 and all(map(valid_sha, v)) for v in pins.values()),
          "release identities")
    trainers = {v[0] for v in pins.values()}
    scorers = {v[1] for v in pins.values()}
    check(len(trainers) == 2 and trainers.isdisjoint(scorers) and (shared_scorer or len(scorers) == 2),
          "need distinct release workers")
    check(traces.keys() == base.keys() and all(map(valid_sha, traces.values())), "traces")
    for row, (block, name, order) in zip(data["pairs"], plan, strict=True):
        check((row["block"], row["tag"], tuple(row["pair"])) == (block, name, order), "pair order")
        ref = base[name]
        for r in row["pair"].values():
            check(r["trace"] == traces[name] and r["model"] == ref["fit"]["content_sha256"]
                  and r["selected"] == ref["fit"]["selected"] and r["answers"] == ref["answers_sha256"],
                  "validation, model or prediction drift")
            s = r["serving"]
            check(all(positive(r[k]) for k in ("wall_s", "cpu_s", "serve_s"))
                  and type(r["peak_bytes"]) is int and r["peak_bytes"] > 0
                  and all(type(s[k]) is int and s[k] > 0 for k in
                          ("first_ns", "load_ns", "peak_rss_bytes")), "cost")
            minimum = s["load_ns"] + s["first_ns"]
            for key, n in (("single_ns", 512), ("batch_ns", 128)):
                a, b, c = s[key]
                check(all(type(v) is int for v in s[key]) and 0 < a <= b <= c, "request times")
                minimum += minimum_elapsed_ns(n, s[key])
            check(minimum <= r["serve_s"] * 1e9, "impossible request times")


def verify_dense(data, builds, plan, refs):
    verify_ordered(data, builds, plan, {k: row for k, (_, row) in refs.items()},
                   {k: fingerprint(v) for k, v in data["curves"].items()})
    for tag, curve in data["curves"].items():
        task, row = refs[tag]
        fit = row["fit"]
        metric = "log_loss" if task["classes"] else "rmse"
        check(len(curve) == fit["epochs"] and all(map(positive, curve))
              and curve.index(min(curve)) + 1 == fit["selected"]
              and min(curve) == fit["validation"][metric], "validation selection")
    seen = set()
    for pair in data["pairs"]:
        task, row = refs[pair["tag"]]
        check(pair.keys() == {"tag", "block", "pair"}, "unexpected pair fields")
        for r in pair["pair"].values():
            check(r.keys() == {"wall_s", "cpu_s", "loop_s", "peak_bytes", "model", "selected", "trace",
                               "answers", "serving", "serve_s", "primary", "clocks"}
                  and r["serving"].keys() == row["serving"].keys() and r["primary"] == row["metrics"][task["primary"]]
                  and positive(r["loop_s"]) and r["loop_s"] <= r["wall_s"]
                  and valid_sha(r["clocks"]) and r["clocks"] not in seen, "quality, fit loop or clocks")
            seen.add(r["clocks"])


def crosses(pair):
    before, after = pair
    return after - before >= max(1., .25 * before)


def decision(rows, builds, recipe):
    """Four blocks per seed: demand a majority at each level and in each order."""
    samples = {}
    flags = dict.fromkeys(builds, 0)
    for seed in SEEDS:
        pairs = [r["pair"] for r in rows if r["tag"] == f"{recipe}-{seed}"]
        samples[seed] = [[p[k] for p in pairs] for k in builds]
        for pair in pairs:
            flags[next(iter(pair))] += int(crosses([pair[k]["wall_s"] for k in builds]))
    times = [[median(r["wall_s"] for r in v) for v in group] for group in samples.values()]
    center = list(map(median, zip(*times)))
    count = sum(map(crosses, times))
    found = crosses(center) and count >= 2 and min(flags.values()) >= 4
    text = (f'Median fit {center[0]:.3f} → {center[1]:.3f} s. Both thresholds crossed on {count}/3 '
            f'seeds, {flags[builds[0]]}/6 pairs with the original first and '
            f'{flags[builds[1]]}/6 with the newer build first.')
    return found, text, samples


def costs(samples, *, loop=False):
    extra = " Loop s |" if loop else ""
    yield f"| Seed | Fit s |{extra} CPU s | Fit MiB | Single p95 µs | Batch-64 p95 µs | Serve MiB |"
    yield "|---|" + "---:|" * (6 + int(loop))
    for seed, group in samples.items():
        def cell(fn, span=False):
            def show(runs):
                values = list(map(fn, runs))
                limits = f" ({min(values):.3f}–{max(values):.3f})" if span else ""
                return f"{median(values):.3f}{limits}"
            return " → ".join(map(show, group))

        timing = cell(lambda r: r["wall_s"], span=loop)
        if loop:
            timing += " | " + cell(lambda r: r["loop_s"])
        yield (f'| {seed} | {timing} | {cell(lambda r: r["cpu_s"])} '
               f'| {cell(lambda r: r["peak_bytes"]/2**20)} '
               f'| {cell(lambda r: r["serving"]["single_ns"][1]/1000)} '
               f'| {cell(lambda r: r["serving"]["batch_ns"][1]/1000)} '
               f'| {cell(lambda r: r["serving"]["peak_rss_bytes"]/2**20)} |')
