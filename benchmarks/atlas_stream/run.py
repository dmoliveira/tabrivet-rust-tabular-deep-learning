"""Verify local Atlas inputs and run one reference in a fresh process."""
import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import hashlib
import importlib
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

PINS = {
    "higgs": "a0331ea5c7c1d8a33ef352da3a6b9d9100767fa3660b3741d0661b4d8e320947",
    "uplift": "112e939e2191734591033cd1a17cf8632ae41872bc9ee62b492147d9ae371df7",
    "rcv1": "c7441834ecc360df1d0c6ffc270f2dd9404bc236ef974e630bf0dca36af0c929",
}


def verify(root, task):
    meta = (root / "docs/datasets" / task / "metadata.json").read_bytes()
    if hashlib.sha256(meta).hexdigest() != PINS[task]:
        raise ValueError("metadata pin mismatch")
    native = json.loads(meta)["native"]
    files, checks = {}, []
    for name, pin in sorted(native["files"].items()):
        path = root / "data/raw" / task / native["revision"] / name
        with path.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        size = path.stat().st_size
        if (size, digest) != (pin["bytes"], pin["sha256"]):
            raise ValueError("compressed source mismatch")
        files[name] = path
        checks.append(dict(bytes=size, sha256=digest))
    return files, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=PINS)
    parser.add_argument("atlas", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    task = args.task
    track = importlib.import_module(task)
    start = perf_counter()
    load = os.getloadavg()[0]
    files, checks = verify(args.atlas, task)
    verified = perf_counter()
    with threadpool_limits(limits=1):
        results = track.measure(files)
    end = perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(task=task, metadata_sha256=PINS[task], compressed=checks,
                  system=[platform.system(), platform.machine(), os.cpu_count()],
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, sklearn=sklearn.__version__,
                                pandas=pd.__version__),
                  load_1m_start_end=[load, os.getloadavg()[0]],
                  verify_s=verified-start, workload_s=end-verified,
                  process_peak_bytes=rss if sys.platform == "darwin" else 1024*rss,
                  direction="higher", results=results)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
