"""Verify local pins, pipe matrices, score transient predictions and retain aggregates."""
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

import h5py
import numpy as np
import scipy
from scipy.spatial.distance import cdist


def check(base, queries, ids, distances, predictions, metric):
    matches = 0
    errors = []
    for i in range(0, len(queries), 1000):
        # Chunk to bound SciPy's conversion to doubles.
        scores = np.concatenate([
            cdist(queries[i:i + 1], base[j:j + 32768], metric)[0]
            for j in range(0, len(base), 32768)
        ])
        reference = np.argsort(scores, kind="stable")[:10]
        matches += int(np.array_equal(reference, predictions[i]))
        errors.append(np.abs(scores[ids[i]] - distances[i]).max())
    assert matches == 10
    assert max(errors) < (0.001 if metric == "euclidean" else 0.00001)
    return dict(ordered_matches_of_10=matches, max_distance_error=float(max(errors)))


def evaluate(root, worker, name):
    n, d, metric = {
        "sift": (1_000_000, 128, "euclidean"),
        "glove": (1_183_514, 100, "cosine"),
    }[name]
    meta = json.loads((root / "docs/datasets" / name / "metadata.json").read_text())["native"]
    filename, = meta["files"]
    pin = meta["files"][filename]
    archive = root / "data/raw" / name / meta["revision"] / filename
    assert archive.stat().st_size == pin["bytes"]
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == pin["sha256"]
    with h5py.File(archive, "r") as f:
        base, queries = f["train"][:], f["test"][:]
        ids, distances = f["neighbors"][:, :11], f["distances"][:, :11]
    assert base.shape == (n, d) and queries.shape == (10000, d)
    assert base.dtype == queries.dtype == np.dtype("<f4")
    assert ids.shape == distances.shape == (10000, 11)
    assert ids.min() >= 0 and ids.max() < n
    assert (np.diff(np.sort(ids, axis=1)) > 0).all()
    assert np.isfinite(distances).all() and (np.diff(distances) >= 0).all()

    load = os.getloadavg()[0]
    with subprocess.Popen([worker, name], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            for matrix in (base, queries):
                for block in range(0, len(matrix), 8192):
                    p.stdin.write(memoryview(matrix[block:block + 8192]).cast("B"))
            p.stdin.close()
            p.stdin = None
            payload, _ = p.communicate(timeout=750)
        except BaseException:
            p.kill()
            raise
        assert p.returncode == 0
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    load_end = os.getloadavg()[0]
    header, ranks = payload.split(b"\n", 1)
    build, storage, wall = header.split()
    batches = np.loadtxt(io.BytesIO(ranks), dtype=np.int64)
    assert batches.shape == (1250, 81)
    latency = np.sort(batches[:, 0]) / 1e6
    pred = batches[:, 1:].reshape(10000, 10)
    assert pred.min() >= 0 and pred.max() < n
    assert (np.diff(np.sort(pred, axis=1)) > 0).all()
    hits = (pred[:, :, None] == ids[:, None, :10]).any(axis=2).sum(axis=1)
    tied = distances[:, 9] == distances[:, 10]
    misses = np.flatnonzero(hits < 10)
    equal = 0
    for i in misses:
        union = np.union1d(pred[i], ids[i, :10])
        delta = cdist(queries[i:i + 1], base[union], metric)[0]
        def profile(rows):
            return np.sort(delta[np.searchsorted(union, rows)])
        equal += int(np.array_equal(profile(pred[i]), profile(ids[i, :10])))
    return dict(
        revision=meta["revision"], sha256=digest, base=n, dimensions=d, queries=len(pred),
        recall_at_10=float(hits.mean() / 10), total_hits=int(hits.sum()),
        queries_with_misses=len(misses), stored_cutoff_ties=int(tied.sum()),
        misses_on_tied_queries=int(tied[misses].sum()), misses_equal_distance_profile=equal,
        scipy=check(base, queries, ids, distances, pred, metric),
        build_s=float(build), index_bytes=int(storage),
        worker_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        wall_s=float(wall), qps=round(len(pred) / float(wall), 3),
        batch_ms={f"p{k}": float(latency[(1250*k + 99)//100 - 1]) for k in (50, 95, 99)},
        host_load_1m_before_after=[round(load, 2), round(load_end, 2)],
    )


if __name__ == "__main__":
    if not __debug__ or h5py.__version__ != "3.15.1":
        sys.exit("use h5py 3.15.1 with assertions enabled")
    root, worker, name = sys.argv[1:]
    result = evaluate(Path(root), worker, name)
    result.update(callers=2, batch=8, numpy=np.__version__, scipy_version=scipy.__version__,
                  h5py=h5py.__version__, python=sys.version.split()[0])
    print(json.dumps(result, indent=2, allow_nan=False))
