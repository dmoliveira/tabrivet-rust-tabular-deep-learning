"""Order jobs on the UTC clock without rewriting monotonic elapsed times."""
from datetime import datetime, timedelta, timezone
import hashlib
import json

from evidence import COMPACT_JOBS, check, sha, valid_sha

PROCESS_CLOCK = "utc-bounds-v1"


def utc(value):
    check(isinstance(value, str), "invalid UTC timestamp")
    stamp = datetime.fromisoformat(value)
    check(stamp.utcoffset() == timedelta(), "expected a UTC timestamp")
    return stamp


def finish(record):
    if "finished" in record:
        return utc(record["finished"])
    if "handoff" in record:
        # Written by the supervisor after it waited for the process to exit.
        check(isinstance(record["handoff"], dict) and "process_written" in record["handoff"],
              "missing handoff timestamp")
        return utc(record["handoff"]["process_written"])
    return utc(record["started"]) + timedelta(seconds=record["wall_s"])


def file_hash(value):
    """Reproduce the original compact JSON files, including their trailing newline."""
    text = json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def check_result_receipt(manifest, job, record, result_hash):
    """Check a companion or legacy handoff seal. Neither includes private fit clocks."""
    process = {k: v for k, v in record.items() if k not in ("receipt", "allocator", "handoff")}
    seal = {"job": job, "pass": file_hash(manifest)}
    # The request-hash protocol changed the order of these two fields.
    if "request_hashes" in manifest:
        seal.update(process=file_hash(process), result=result_hash)
    else:
        seal.update(result=result_hash, process=file_hash(process))
    check(isinstance(result_hash, str) and valid_sha(result_hash) and record.get("receipt") == file_hash(seal),
          f"{job}: receipt mismatch")


def observe_handoff(folder, following):
    """Only available on the original volume, before copying the private files."""
    def stamp(seconds):
        return datetime.fromtimestamp(seconds, timezone.utc).isoformat()

    def written(name):
        return stamp((folder / (name + ".json")).stat().st_mtime)

    return dict(process_written=written("process"), result_written=written("result"),
                receipt_written=written("receipt"), next_created=stamp(following.stat().st_birthtime),
                result_sha256=sha(folder / "result.json"), next_result_sha256=sha(following / "result.json"))


def check_handoff(manifest, job, record, following):
    """Require both original seals and an independently observed legacy handoff."""
    note = record["handoff"]
    check("process_clock" not in manifest and "request_hashes" not in manifest
          and following is not None and isinstance(note, dict)
          and note.keys() == {"process_written", "result_written", "receipt_written",
                              "next_created", "result_sha256", "next_result_sha256"},
          "unexpected handoff evidence")
    next_job, other = following
    for key, row, digest in ((job, record, note["result_sha256"]),
                             (next_job, other, note["next_result_sha256"])):
        check_result_receipt(manifest, key, row, digest)
    start = utc(record["started"])
    projected = start + timedelta(seconds=record["wall_s"])
    check(job != next_job and start < finish(record) < utc(note["result_written"])
          < utc(note["receipt_written"]) < utc(note["next_created"])
          <= utc(other["started"]) < projected, "unverified handoff order")


def check_order(manifest, attempts):
    attempts.sort(key=lambda pair: utc(pair[1]["started"]))
    for i, (job, record) in enumerate(attempts):
        following = attempts[i + 1] if i + 1 < len(attempts) else None
        if "handoff" in record:
            check_handoff(manifest, job, record, following)
        start, end = utc(record["started"]), finish(record)
        check(start < end, "nonpositive process interval")
        wall = record["wall_s"]
        difference = (end - start).total_seconds() - wall
        tolerance = .05 + .001 * wall
        # Removing a stopped job's scratch can extend its UTC interval
        # beyond the measured wall. The next job must still wait for it.
        cleanup = job in COMPACT_JOBS and record.get("stop") is not None
        check(difference >= -tolerance and (difference <= tolerance or cleanup),
              "UTC interval inconsistent with elapsed time")
        if following:
            check(end <= utc(following[1]["started"]), "overlapping jobs")
