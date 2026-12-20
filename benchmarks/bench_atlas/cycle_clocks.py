"""Bind a supervised worker's fit, export and ordered requests to its job receipt."""
import hashlib
import json
import math

from evidence import check, read, sha, valid_sha
from request_clocks import SCHEDULE, request_clocks

REQUEST_HASHES = "sha256-json-v1"


def fingerprint(item):
    raw = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def check_requests(records, workers, seen):
    """Reject reuse of either request size, even with different fit and load times."""
    check(isinstance(records, list) and len(records) == workers, "missing worker request hashes")
    for row in records:
        check(isinstance(row, list) and len(row) == len(SCHEDULE), "request hash count")
        for digest in row:
            check(isinstance(digest, str) and valid_sha(digest) and digest not in seen,
                  "invalid or reused request clocks")
            seen.add(digest)


def clocks(folder, task, *, requests=False):
    hashes, walls, series = [], [], []
    for row in task["runs"]:
        seed = row["seed"]
        check(row["engine"] in ("native", "ramps", "tree", "linear")
              and (seed is None or type(seed) is int), "unknown clock source")
        path = folder / (row["engine"] + (f"-{seed}" if seed else ""))
        raw = read(path / "serve.json")
        # Full passes use the original strictly positive clock protocol.
        saved = dict(row["serving"], single_zeros=0, batch_zeros=0)
        check(request_clocks(raw) == saved, "serving identity or quantiles")
        if requests:
            series.append([fingerprint(raw[key]) for key, _ in SCHEDULE])
        fit = read(path / "fit.json")
        if "validation_loss" in fit:
            curve = fit.pop("validation_loss")
            check(len(curve) == fit["epochs"] and fit["selected"] == 1 + curve.index(min(curve)),
                  "checkpoint drift")
            fit["minimum"] = min(curve)
        check(("cpu_s" in fit) == ("cpu_s" in row["fit"])
              and all(row["fit"][key] == val for key, val in fit.items()), "fit record mismatch")
        scores = read(path / "score.json")
        check(scores["rows"] == task["partitions"]["test"]["rows"] and positive(scores["wall_s"]),
              "wrong test export length or wall time")
        hashes.append([sha(path / f"{k}.json") for k in ("fit", "score", "serve")])
        walls.append([scores["wall_s"], raw["wall_s"]])
    result = dict(sha256=fingerprint(hashes), score_serve_s=walls)
    if requests:
        result["requests"] = series
    return result
