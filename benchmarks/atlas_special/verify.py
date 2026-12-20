"""Audit saved aggregates, provider checksums and published Digits winners."""
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

if not __debug__:
    sys.exit("run with assertions enabled")
root = Path(sys.argv[1] if len(sys.argv) > 1 else "../BenchAtlas")
report = json.loads(Path(__file__).with_name("results.json").read_bytes())
counts = dict(thyroid=3, shuttle=3, electricity=2, veterans=5, digits=60, mnist=6)
assert not report["failures"] and report["tasks"].keys() == counts.keys()
for task, record in report["tasks"].items():
    meta = json.loads((root / "docs/datasets" / task / "metadata.json").read_bytes())
    (name, pin), = meta["native"]["files"].items()
    path = root / "data/raw" / task / record["revision"] / name
    assert record["bytes"] == path.stat().st_size == pin["bytes"]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"] == pin["sha256"]
        if task in ("electricity", "mnist"):
            f.seek(0)
            assert hashlib.file_digest(f, "md5").hexdigest() in meta["native"]["verification"]["note"]
    rows = record["trials"]
    assert len(rows) == counts[task] and record["verified"] and 0 < record["peak_mib"] < 4096
    assert {r["method"] for r in rows} == record["mean_sd"].keys()
    for method, metrics in record["mean_sd"].items():
        for key, (mean, sd) in metrics.items():
            values = [r[key] for r in rows if r["method"] == method]
            assert abs(statistics.mean(values)-mean) < 1e-8
            assert abs(statistics.pstdev(values)-sd) < 1e-8
    if task == "digits":
        with gzip.open(path) as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == (
                "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8")
        atlas = json.loads((root / "docs/digits-crosscheck.json").read_bytes())
        actual = {(r["method"], r["seed"]): r for r in rows}
        for group in atlas["results"]:
            for run in group["runs"]:
                row = actual.pop((group["init"], run["seed"]))
                i = run["winner"] - 1
                assert abs(row["quality"]-run["ari"][i]) < 1e-12
                assert abs(row["inertia"]-run["inertia"][i]) < 1e-7
                assert row["iterations"] == run["iterations"][i]
        assert not actual
    print(task, len(rows), "passed")
