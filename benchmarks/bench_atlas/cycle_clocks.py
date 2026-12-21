"""Bind a supervised worker's fit, export and ordered requests to its job receipt."""
import hashlib
import json
import math

from evidence import FOLLOW, check, read, sha, valid_sha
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


def check_fit(raw, row):
    """Match the complete worker record, excluding only hashes added during export."""
    expected = row["fit"].copy()
    if row["engine"] in ("tree", "linear"):
        expected.pop("model_sha256")
    elif "recipe_sha256" in expected:
        # The sparse trainer already writes its own content hash.
        expected.pop("content_sha256")
    if "minimum" in expected:
        raw = raw.copy()
        curve = raw.pop("validation_loss", None)
        check(isinstance(curve, list) and curve and "minimum" not in raw
              and type(raw.get("epochs")) is int and len(curve) == raw["epochs"]
              and type(raw.get("selected")) is int
              and all(type(v) in (float, int) and 0 <= v < math.inf for v in curve)
              and raw.get("selected") == 1 + curve.index(min(curve)), "checkpoint drift")
        raw["minimum"] = min(curve)
    check(positive(raw.get("wall_s")) and type(raw.get("peak_rss_bytes")) is int
          and raw["peak_rss_bytes"] > 0 and raw == expected, "fit record mismatch")


def check_export(folder, task, row):
    """Match the score worker to its test split and any retained Float64 outputs."""
    record = read(folder / "score.json")
    fields = {"rows", "wall_s"}
    if row["engine"] == "linear":
        fields.add("peak_rss_bytes")
        check(type(record.get("peak_rss_bytes")) is int and record["peak_rss_bytes"] > 0,
              "missing sklearn export peak")
    check(record.keys() == fields and type(record["rows"]) is int
          and record["rows"] == task["partitions"]["test"]["rows"] > 0 and positive(record["wall_s"]),
          "wrong test export length or wall time")
    # Only the five inputs needed for follow-up jobs escape compact scratch.
    scores = folder / "score.bin"
    if task["id"] in FOLLOW or scores.exists() or scores.is_symlink():
        size = 8 * record["rows"] * max(1, task["classes"])
        check(not scores.is_symlink() and scores.is_file() and scores.stat().st_size == size,
              "missing or incomplete test export")
        with scores.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == row["answers_sha256"],
                  "test export digest mismatch")
    return record["wall_s"]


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
        check_fit(read(path / "fit.json"), row)
        export_s = check_export(path, task, row)
        hashes.append([sha(path / f"{k}.json") for k in ("fit", "score", "serve")])
        walls.append([export_s, raw["wall_s"]])
    result = dict(sha256=fingerprint(hashes), score_serve_s=walls)
    if requests:
        result["requests"] = series
    return result
