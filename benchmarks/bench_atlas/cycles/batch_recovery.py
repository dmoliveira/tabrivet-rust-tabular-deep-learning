"""Recover whole Home Credit pairs when pressure stops the first fit of the next pair."""
import hashlib
import json
import shutil

import native_004 as replay
from cycle_clocks import fingerprint, positive
from evidence import check, read

TABLE = {"split.json", "native-42.yaml", *(p + ext for p in ("fit", "valid", "test") for ext in (".csv", ".y"))}
FIT = {"fit.json", "best.safetensors", "metrics.jsonl"}
STATE = {"previous.safetensors", "latest.safetensors", "config.toml", "run.lock"}


def inventory(source):
    """Hash relative names and their bytes, including the incomplete run and the guard logs."""
    check(source.is_dir() and not source.is_symlink(), "expected the stopped collection directory")
    files = {}
    for path in source.rglob("*"):
        check(not path.is_symlink() and (path.is_dir() or path.is_file()), "linked or special file")
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(source).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def epochs(folder, complete):
    events = [json.loads(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
    start, *steps = events
    check(start["event"] == "start" and start["seed"] == 42 and start["warm_start"] is False, "unexpected start")
    stop = steps.pop() if complete else None
    check(steps and all(e["event"] == "epoch" and e["epoch"] == i and positive(e["elapsed_seconds"])
                        for i, e in enumerate(steps, 1)), "incomplete epoch history")
    return steps, stop


def completed(folder, task, ref):
    from compact import identity

    steps, stop = epochs(folder, True)
    raw = read(folder / "fit.json")
    curve = [e["validation"]["log_loss"] for e in steps]
    fit = ref["fit"]
    check(all(positive(v) for v in curve) and len(steps) == raw["completed_epochs"] == fit["epochs"]
          and raw["best"]["epoch"] == fit["selected"] == curve.index(min(curve)) + 1
          and steps[fit["selected"] - 1]["validation"] == raw["best"]["metrics"] == fit["validation"]
          and steps[-1]["validation"] == raw["last"], "recovered validation or checkpoint")
    check(stop["event"] == "stop" and stop["status"] == raw["status"] in ("completed", "early_stopped")
          and stop["epoch"] == len(steps) and stop["updates"] == raw["updates"] == steps[-1]["updates"]
          and stop["rows_processed"] == raw["rows_this_invocation"] == len(steps) * task["partitions"]["fit"]["rows"]
          and stop["rows_in_epoch"] == raw["rows_in_epoch"] == 0 and raw["recovered_previous"] is False
          and stop["elapsed_seconds"] == raw["elapsed_seconds"] and stop["peak_rss_bytes"] == raw["peak_rss_bytes"],
          "incomplete fit or mismatched stop event")
    for key, part in (("train", "fit"), ("validation", "valid")):
        check(raw["inputs"][key]["sha256"] == task["partitions"][part]["csv_sha256"], "fit input changed")
    row = dict(wall_s=raw["wall_s"], loop_s=raw["elapsed_seconds"], cpu_s=raw["cpu_s"],
               peak_bytes=raw["peak_rss_bytes"], model=identity(folder / "best.safetensors"),
               selected=raw["best"]["epoch"], trace=fingerprint(curve))
    return row, curve


def recover(source, reviewed, root, refs, cpus):
    files = inventory(source)
    check(fingerprint(files) == reviewed, "stopped files differ from review")
    proc = read(source / "process.json")
    log = (source / "stdout").read_text().splitlines()
    order = list(replay.fit_order())
    n = len(log)
    check(0 < n < len(order) and log == [f"Home Credit {b} verified" for b, _ in order[:n]],
          "expected consecutive whole pairs")
    plan = [replay.fit_location(b, a) for b, arms in order[:n] for a in arms]
    block, arms = order[n]
    partial = replay.fit_location(block, arms[0])
    keep = {**dict.fromkeys(replay.TREES, TABLE), **dict.fromkeys(plan, FIT)}
    expected = {"stdout", "stderr", "process.json"}
    for directory, names in keep.items():
        expected.update(f"{directory}/{k}" for k in names)
    for directory in [*plan, partial]:
        expected.update(f"{directory}/{k}" for k in STATE)
    expected.update(f"{partial}/{k}" for k in FIT - {"fit.json"})
    check(files.keys() == expected, "unexpected fits, exports or missing files")
    task, ref, _ = refs["credit-42"]
    saved, curve = {}, None
    for key in plan:
        row, values = completed(source / key, task, ref)
        check(curve is None or curve == values, "recovered losses differ")
        curve = values
        replay.check_fit_record(row, ref, curve, cpus)
        saved[key] = row
    steps, _ = epochs(source / partial, False)
    check(len(steps) < len(curve) and [e["validation"]["log_loss"] for e in steps] == curve[:len(steps)],
          "expected a partial loss prefix")
    note = dict(source=reviewed, process=proc, pairs=n, fits=fingerprint(saved),
                preparation_s={k: read(source / k / "split.json")["preparation_s"] for k in replay.TREES},
                epochs=len(steps), loop_s=steps[-1]["elapsed_seconds"])
    replay.check_recovery(note, saved, len(curve))
    for directory, names in keep.items():
        dest = root / directory
        dest.mkdir(parents=True)
        for key in names:
            path = dest / key
            shutil.copyfile(source / directory / key, path)
            with path.open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == files[f"{directory}/{key}"],
                      "recovered copy changed")
    return saved, curve, note


if __name__ == "__main__":
    import argparse
    from atlas_paths import resolve

    cli = argparse.ArgumentParser(description="Fingerprint a stopped pass 004 replay for review.")
    cli.add_argument("source", type=resolve)
    print(fingerprint(inventory(cli.parse_args().source)))
