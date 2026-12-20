"""Decode once in bounded blocks, run isolated HIGGS workers, verify their scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryFile
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

FIT, VALID, TOTAL = 10_000_000, 10_500_000, 11_000_000
TEST = TOTAL - VALID
BLOCK = 100_000


def decode(atlas):
    import pandas as pd

    pin = json.loads((atlas / "docs/datasets/higgs/metadata.json").read_text())["native"]
    name = "HIGGS.csv.gz"
    source = atlas / "data/raw/higgs/uci-280-csv-gz" / name
    expected = pin["files"][name]
    assert pin["revision"] == "uci-280-csv-gz"
    assert source.stat().st_size == expected["bytes"]
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == expected["sha256"]

    def blocks():
        with pd.read_csv(source, header=None, dtype=np.float32, chunksize=BLOCK) as chunks:
            for _, frame in zip(range(0, TOTAL, BLOCK), chunks, strict=True):
                a = frame.to_numpy()
                assert a.shape == (BLOCK, 29) and np.isfinite(a).all()
                assert np.isin(a[:, 0], [0, 1]).all()
                rows = np.empty((BLOCK, 29), dtype=np.float32)
                rows[:, 0] = a[:, 0]
                np.clip(a[:, 1:], -8, 8, out=rows[:, 1:])
                yield rows

    return blocks(), digest, pd.__version__


def stage(blocks, scratch):
    """Only the test labels and counts have to outlive the decoder."""
    assert all(boundary % BLOCK == 0 for boundary in (FIT, VALID, TOTAL))
    positives = [0, 0, 0]
    test = np.empty(TEST, dtype=np.float32)
    for i, rows in zip(range(0, TOTAL, BLOCK), blocks, strict=True):
        labels = rows[:, 0]
        positives[int(i >= FIT) + int(i >= VALID)] += int(labels.sum(dtype=np.int64))
        if i >= VALID:
            test[i-VALID:i-VALID+BLOCK] = labels
        written = scratch.write(memoryview(rows).cast("B"))
        assert written == rows.nbytes
    assert scratch.tell() == TOTAL * 29 * 4
    return positives, test


def inputs(source):
    x = np.empty((TOTAL, 28), dtype=np.float32)
    y = np.empty(TOTAL, dtype=np.float32)
    rows = np.empty((BLOCK, 29), dtype=np.float32)
    for i in range(0, TOTAL, BLOCK):
        length = source.readinto(rows)
        assert length == rows.nbytes
        x[i:i+BLOCK] = rows[:, 1:]
        y[i:i+BLOCK] = rows[:, 0]
    assert not source.read(1)
    return x, y


def worker(engine):
    x, y = inputs(sys.stdin.buffer)
    test = x[VALID:]
    stats = {}
    if engine == "xgboost":
        import xgboost as xgb

        assert xgb.__version__ == "3.4.1"
        train = xgb.QuantileDMatrix(x[:FIT], label=y[:FIT], nthread=1)
        valid = xgb.QuantileDMatrix(x[FIT:VALID], label=y[FIT:VALID], ref=train, nthread=1)
        params = dict(objective="binary:logistic", tree_method="hist", device="cpu",
                      seed=42, nthread=1, max_depth=6, eta=0.1, eval_metric="logloss")
        start = perf_counter()
        model = xgb.train(params, train, num_boost_round=60, evals=[(valid, "valid")],
                          early_stopping_rounds=20, verbose_eval=False)
        stats.update(fit_s=perf_counter()-start, version=xgb.__version__,
                     trained_rounds=model.num_boosted_rounds(), best_round=model.best_iteration+1)
        rounds = (0, stats["best_round"])
        start = perf_counter()
        p = model.inplace_predict(test, iteration_range=rounds)
        stats["infer_s"] = perf_counter()-start
    else:
        import sklearn
        from sklearn.neural_network import MLPClassifier

        assert engine == "sklearn"
        model = MLPClassifier((64, 32), activation="relu", batch_size=512, random_state=42)
        start = perf_counter()
        for i in range(0, FIT, BLOCK):
            model.partial_fit(x[i:i+BLOCK], y[i:i+BLOCK], classes=[0, 1])
        stats.update(fit_s=perf_counter()-start, version=sklearn.__version__)
        assert np.array_equal(model.classes_, [0, 1]) and model.t_ == FIT
        start = perf_counter()
        probs = model.predict_proba(test)
        stats["infer_s"] = perf_counter()-start
        p = probs[:, 1]
    assert p.shape == (TEST,) and p.dtype == np.float32
    sys.stdout.buffer.write(p.tobytes())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    print(json.dumps(stats, allow_nan=False))


def verify(y, p):
    from scipy.stats import rankdata
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    assert p.shape == y.shape and np.all((p >= 0) & (p <= 1))
    positive = y == 1
    n = int(positive.sum())
    ranks = rankdata(p, method="average")
    auc = (ranks[positive].sum() - n*(n+1)/2) / (n*(len(y)-n))
    accuracy = (np.count_nonzero(p[positive] >= .5) + np.count_nonzero(p[~positive] < .5)) / len(y)
    eps = np.finfo(np.float64).eps
    q = np.clip(p, eps, 1-eps)
    loss = -(np.log(q[positive]).sum() + np.log1p(-q[~positive]).sum()) / len(y)
    scores = dict(roc_auc=roc_auc_score(y, p), accuracy=accuracy_score(y, p >= .5),
                  logloss=log_loss(y, p, labels=[0, 1]))
    np.testing.assert_allclose(list(scores.values()), [auc, accuracy, loss], atol=1e-12, rtol=0)
    return scores


def evaluate(atlas, binary, scratch):
    import scipy
    import sklearn

    verify(np.array([0, 1, 0, 1]), np.array([0., .5, .5, 1.]))
    blocks, digest, pandas_version = decode(Path(atlas))
    positives, y = stage(blocks, scratch)
    results = {}
    for engine in ("tabrivet", "xgboost", "sklearn"):
        print(f"Running {engine}", file=sys.stderr, flush=True)
        cmd = [binary] if engine == "tabrivet" else [sys.executable, "-B", __file__, engine]
        scratch.seek(0)
        out = subprocess.run(cmd, stdin=scratch, stdout=subprocess.PIPE, check=True, timeout=420).stdout
        assert scratch.tell() == TOTAL * 29 * 4
        p = np.frombuffer(out, dtype=np.float32, count=TEST).astype(np.float64)
        stats = json.loads(out[TEST*4:])
        assert 0 < stats["peak_rss_bytes"] < 10 * 2**30
        assert stats["fit_s"] > 0 and stats["infer_s"] > 0
        stats.update(verify(y, p), test_rows_s=TEST/stats["infer_s"])
        results[engine] = stats
    return dict(dataset="HIGGS", sha256=digest, seed=42, threads=1,
                split=["fit", "validation", "test"], rows=[FIT, VALID-FIT, TEST],
                positives=positives,
                platform=platform.system(), arch=platform.machine(), python=platform.python_version(),
                numpy=np.__version__, pandas=pandas_version, scipy=scipy.__version__,
                sklearn=sklearn.__version__, engines=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if len(sys.argv) == 2 and sys.argv[1] in ("xgboost", "sklearn"):
        worker(sys.argv[1])
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("atlas", type=Path)
        cli.add_argument("binary", type=Path)
        cli.add_argument("--scratch-parent", type=Path)
        args = cli.parse_args()
        with TemporaryFile(dir=args.scratch_parent, buffering=0) as scratch:
            print(json.dumps(evaluate(args.atlas, args.binary, scratch), indent=2, allow_nan=False))
