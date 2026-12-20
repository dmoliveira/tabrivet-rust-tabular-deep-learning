"""After the decision, replay every retained 64-wide test matrix without fitting or timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from build import HERE, check, sha
from replay import read

MAIN = "cancer bank fraud cover fashion har bike housing concrete mixtures adult ecg energy_heat energy_cool ames mol olist"
HIGGS = "a02a631e245a74bb1c3b3464ac3cabea3f7b640ab892a50d7b51ffdfdc9498b6"


def fixtures():
    records = read(HERE.parent / "results.json")
    for group, names in (("main", MAIN.split()), ("followup", records["followup"])):
        for name in names:
            task = records[group][name]
            for row in task["runs"]:
                if row["engine"] in ("native", "ramps"):
                    matrix = task["ramp_input" if row["engine"] == "ramps" else "input"]
                    yield group, name, task, row, matrix["width"], matrix["hashes"]["test.f32"]
    task = read(HERE.parents[1] / "atlas_higgs/dense.json")
    yield "dense", "higgs", task, task["run"], task["encoding"]["width"], HIGGS


def replay(roots, worker, scratch):
    with TemporaryDirectory(dir=scratch) as tmp:
        matched = {}
        for group, name, task, row, width, inputs in fixtures():
            key = f'{group}/{name}/{row["engine"]}-{row["seed"]}'
            folder = roots[group] / name
            matrix = folder / "ramps" if row["engine"] == "ramps" else folder
            expected = folder / key.split("/")[-1]
            model = expected / "best.safetensors"
            with model.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                check(0 < size < 1 << 24, key)
                meta = json.loads(f.read(size))["__metadata__"]
            check(meta["sha256"] == row["fit"]["content_sha256"] and
                  json.loads(meta["tabrivet"])["profile"]["model"]["width"] == 64, key)
            n = task["partitions"]["test"]["rows"]
            check(sha(matrix / "test.f32") == inputs and not (matrix / "test.ptr").exists()
                  and sha(expected / "score.bin") == row["answers_sha256"], key)
            scores = Path(tmp) / "score.bin"
            rec = json.loads(subprocess.check_output(
                [worker, "score", matrix, model, str(width), str(task["classes"]), "--output", scores],
                timeout=90, env=dict(os.environ, RAYON_NUM_THREADS="1")))
            check(rec["rows"] == n and scores.stat().st_size == n * 8 * max(1, task["classes"])
                  and scores.read_bytes() == (expected / "score.bin").read_bytes(), key)
            matched[key] = [n, inputs, meta["sha256"], sha(scores)]
            scores.unlink()
        return matched


def receipt(records):
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return dict(models=len(records), rows=sum(r[0] for r in records.values()),
                digest=hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("main", type=Path)
    parser.add_argument("followup", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    worker = sha(args.worker)
    records = replay(vars(args), args.worker, args.scratch)
    check(worker == sha(args.worker), "serving binary changed")
    print(json.dumps(dict(worker=worker, **receipt(records)), indent=2))
