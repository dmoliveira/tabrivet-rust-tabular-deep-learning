"""Verify a stopped native fit against its original inputs and validation trace."""
import hashlib
import json
import shutil

from cycle_clocks import fingerprint, positive
from evidence import check, read

TABLE = {"split.json", "native-42.yaml", *(p + ext for p in ("fit", "valid", "test") for ext in (".csv", ".y"))}
FIT = {"fit.json", "best.safetensors", "metrics.jsonl"}
STATE = {"previous.safetensors", "latest.safetensors", "config.toml", "run.lock"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(source):
    """Hash relative names and their bytes, including the incomplete run and the guard logs."""
    check(source.is_dir() and not source.is_symlink(), "expected the stopped collection directory")
    files = {}
    for path in source.rglob("*"):
        check(not path.is_symlink() and (path.is_dir() or path.is_file()), "linked or special file")
        if path.is_file():
            files[path.relative_to(source).as_posix()] = digest(path)
    return files


def stage(source, root, files, keep):
    for directory, names in keep.items():
        dest = root / directory
        dest.mkdir(parents=True)
        for key in names:
            path = dest / key
            shutil.copyfile(source / directory / key, path)
            check(digest(path) == files[f"{directory}/{key}"], "recovered copy changed")


def epochs(folder, complete, seed=42):
    events = [json.loads(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
    check(len(events) >= 2 + int(complete), "missing training events")
    start, *steps = events
    check(start["event"] == "start" and start["seed"] == seed and start["warm_start"] is False, "unexpected start")
    stop = steps.pop() if complete else None
    check(all(e["event"] == "epoch" and e["epoch"] == i and positive(e["elapsed_seconds"])
              for i, e in enumerate(steps, 1)), "incomplete epoch history")
    return steps, stop


def completed(folder, task, ref):
    from compact import identity

    steps, stop = epochs(folder, True, ref["seed"])
    raw = read(folder / "fit.json")
    metric = "log_loss" if task["classes"] else "rmse"
    curve = [e["validation"][metric] for e in steps]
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
    check(row["model"] == fit["content_sha256"], "selected weights changed")
    return row, curve
