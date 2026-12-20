"""Verify the original ZIP, then pipe only the labelled member to the Rust worker."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from zipfile import ZipFile


def replay(data, binary, fill, shared=None):
    source = data / "raw/otto/kaggle/otto-recommender-system.zip"
    with source.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if digest != "fb88d6b02968abef8a62d2f895c9beb3fc14c4a378066aed63914c0b1242fed1":
        raise ValueError("OTTO archive changed")
    start = perf_counter()
    args = ["--shared", str(shared)] if shared else ["--fill"] if fill else []
    with ZipFile(source) as z, z.open("train.jsonl") as stream, subprocess.Popen(
            [binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            shutil.copyfileobj(stream, child.stdin, 1 << 20)
            child.stdin.close()
            report = json.load(child.stdout)
            if child.wait(timeout=60) != 0:
                raise RuntimeError("session replay failed")
        except BaseException:
            child.kill()
            raise
    report.update(wall_s=perf_counter() - start, sha256=digest)
    control = json.loads(Path(__file__).with_name("otto.json").read_bytes())
    for key in ("events", "sessions", "fit_events", "equal_time_boundaries"):
        if report[key] != control[key]:
            raise ValueError(key)
    for key, row in report["per_type"].items():
        ref = control["per_type"][key]
        if (row["targets"], row["pop_hits"]) != (ref["targets"], ref["hits"]):
            raise ValueError("popularity mismatch")
    if fill:
        prior = json.loads(Path(__file__).with_name("session.json").read_bytes())
        for key, row in report["per_type"].items():
            if row["recent_hits"] != prior["per_type"][key]["recent_hits"] or row["mix_repeat_hits"] != row["recent_hits"]:
                raise ValueError("recent-item hit mismatch")
            for column in ("hits", "repeat_hits", "new_hits"):
                row["fill_" + column] = row.pop("mix_" + column)
        report["fill_sessions_s"] = report.pop("mix_sessions_s")
        scores = report["weighted_recall20"]
        scores["fill"] = scores.pop("mix")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("atlas", type=Path)
    cli.add_argument("worker", type=Path)
    cli.add_argument("--data", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fill", action="store_true", help="fill unused slots only")
    mode.add_argument("--shared", type=int, choices=range(1, 5), help="paired successor prefix trial")
    args = cli.parse_args()
    print(json.dumps(replay(args.data or args.atlas / "data", args.worker, args.fill, args.shared),
                     indent=2, allow_nan=False))
