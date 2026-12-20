"""Offline reference study. Run with python -B replay.py [BenchAtlas root]."""
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter as clock

for key in "OMP OPENBLAS MKL NUMEXPR BLIS".split():
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

PINS = {
    "thyroid": "8aae113293cd19ee5ac59b2dcb8083740aae13ab6ce04fc14fe8bb96c2c1cc0f",
    "shuttle": "841466c68c901042b18ec9b7e63f5667c6ca220190dde0362261b13f4872d35f",
    "electricity": "554a5768189ebfae95b28bf99dc1188d42803c8b45bbd69d25abb46c9a8b7a29",
    "veterans": "0b713017e15fcce0194498fee36be6570a67dfc4aefac97c79b1fa7243f8b6c8",
    "digits": "11091130f0427400dce9bbacc61844c4540d9ce5927b8137e0968dae56630656",
    "mnist": "36e9d09052263225a80551694355ec7cfd3bfe15f735b4f93e2963adfbfda5a2",
}
SEEDS = (42, 7, 123)


def check(ok):
    if not ok:
        raise ValueError("study invariant failed")


def source(root, task):
    data = (root / "docs/datasets" / task / "metadata.json").read_bytes()
    check(hashlib.sha256(data).hexdigest() == PINS[task])
    native = json.loads(data)["native"]
    folder = root / "data/raw" / task / native["revision"]
    receipt = json.loads((folder / "receipt.json").read_bytes())
    (name, pin), = native["files"].items()
    check(receipt["id"] == task and receipt["revision"] == native["revision"])
    check(receipt["files"][0].items() >= pin.items())
    path = folder / name
    check(path.stat().st_size == pin["bytes"])
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == pin["sha256"])
    return path, dict(revision=native["revision"], sha256=pin["sha256"], bytes=pin["bytes"])


def inputs(x, shape):
    check(x.shape == shape and np.isfinite(x).all())


def trial(method, fit, start, n, **details):
    elapsed = clock() - start
    return dict(method=method, fit_s=fit, rows_s=n / elapsed, **details)


def detect(path, task):
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupShuffleSplit

    with np.load(path) as data:
        x = data["X"]
        inputs(x, (7200, 6) if task == "thyroid" else (49097, 9))
        _, groups = np.unique(x, axis=0, return_inverse=True)
        groups = groups.ravel()
        repeats = len(x) - len(np.unique(groups))
        for seed in SEEDS:
            a, b = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(x, groups=groups))
            check(not np.intersect1d(groups[a], groups[b]).size)
            train, test = x[a], x[b]
            t = clock()
            model = IsolationForest(random_state=seed, n_jobs=1, max_samples=256).fit(train)
            fit = clock() - t
            t = clock()
            scores = -model.score_samples(test)
            row = trial("isolation", fit, t, len(b), seed=seed, train=len(a), test=len(b),
                        repeated_rows=repeats, overlap=0)
            labels = data["y"].ravel()
            check(len(labels) == len(x) and set(labels) == {0, 1})
            check(labels.sum() == (534 if task == "thyroid" else 3511))
            y = labels[b]
            ap = average_precision_score(y, scores)
            # Sum precision at the end of each tied block for every positive.
            order = np.argsort(-scores)
            ends = np.searchsorted(-scores[order], -scores[y == 1], side="right")
            check(np.isclose(ap, (y[order].cumsum()[ends-1] / ends).mean(), atol=1e-12, rtol=0))
            yield dict(row, quality=ap, positives=int(y.sum()), prevalence=y.mean(),
                       full_prevalence=labels.mean())


def arff(path):
    with path.open() as f:
        next(line for line in f if line.strip().lower() == "@data")
        return pd.read_csv(f, header=None)


def electricity(path):
    from scipy.special import expit

    frame = arff(path)
    x = np.column_stack([frame.iloc[:, :8].to_numpy(float), np.ones(len(frame))])
    inputs(x, (45312, 9))
    x[:, 1] /= 7
    check(set(frame[8]) == {"UP", "DOWN"})
    y = (frame[8] == "UP").to_numpy(int)
    for method in ("persistence", "sgd"):
        pred = np.empty(len(y), dtype=bool)
        w = np.zeros(9)
        last = 0
        t = clock()
        for i, features in enumerate(x):
            if i == 1000:
                fit = clock() - t
                t = clock()
            if method == "persistence":
                pred[i] = last
                last = y[i]
            else:
                z = w @ features
                pred[i] = z >= 0
                w += .1 * (y[i] - expit(z)) * features
        row = trial(method, fit, t, len(y)-1000, warmup=1000, streamed=len(y)-1000)
        if method == "persistence":
            check(np.array_equal(pred[1:], y[:-1]))
        correct = pred[1000:] == y[1000:]
        totals = np.r_[0, correct.cumsum()]
        wins = totals[1000:] - totals[:-1000]
        check(np.array_equal(wins, np.convolve(correct, np.ones(1000, int), "valid")))
        check(correct.sum() == len(correct) - np.count_nonzero(pred[1000:] ^ y[1000:]))
        after = np.flatnonzero(wins[wins.argmin():] >= wins[0])
        yield dict(row, quality=wins.mean()/1000, overall=correct.mean(), first=wins[0]/1000,
                   worst=wins.min()/1000, final=wins[-1]/1000, window_sd=wins.std()/1000,
                   recovery_steps=int(after[0]) if after.size else None)


def veterans(path):
    from scipy.optimize import minimize
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    frame = arff(path)
    check(frame.shape == (137, 8) and not frame.isna().any().any())
    times = frame.pop(2).to_numpy(float)
    status = frame.pop(3)
    event = (status == "dead").to_numpy()
    check(set(status) == {"dead", "censored"} and event.sum() == 128 and (times > 0).all())
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(frame, event)):
        t = clock()
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), [2, 3, 4]),
            ("category", OneHotEncoder(drop="first", handle_unknown="ignore"), [0, 1, 5]),
        ])
        x = encoder.fit_transform(frame.iloc[a])
        inputs(x, (len(a), 8))
        observed = event[a]
        risk_sets = times[a][None, :] >= times[a][observed, None]

        def objective(beta):
            z = x @ beta
            masses = risk_sets * np.exp(z)
            denom = masses.sum(axis=1)
            loss = np.log(denom).sum() - z[observed].sum() + .5 * (beta @ beta)
            gradient = x.T @ ((masses / denom[:, None]).sum(axis=0) - observed) + beta
            return loss, gradient

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-12})
        check(result.success and abs(result.jac).max() < .001)
        fit = clock() - t
        t = clock()
        risk = encoder.transform(frame.iloc[b]) @ result.x
        row = trial("cox", fit, t, len(b), fold=fold+1, train=len(a), test=len(b))
        d, e = times[b], event[b]
        valid = e[:, None] & ((d[:, None] < d) | ((d[:, None] == d) & ~e))
        diff = (risk[:, None] - risk)[valid]
        credit = (diff > 1e-8).sum() + .5 * (abs(diff) <= 1e-8).sum()
        pairs = points = 0
        for i in range(len(b)):
            for j in range(i):
                u, v = sorted((i, j), key=lambda k: (d[k], not e[k]))
                if e[u] and (d[u] != d[v] or not e[v]):
                    pairs += 1
                    points += .5 if abs(risk[u]-risk[v]) <= 1e-8 else int(risk[u] > risk[v])
        check(pairs == len(diff) and points == credit)
        yield dict(row, quality=points/pairs, comparable=pairs, events=int(e.sum()))


def cluster(path, mnist):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, mean_squared_error
    from sklearn.preprocessing import StandardScaler

    if mnist:
        with path.open() as f:
            next(line for line in f if line.strip().upper() == "@DATA")
            matrix = np.loadtxt(f, delimiter=",", dtype=np.uint8)
        inputs(matrix, (70000, 785))
        x = matrix[:, :-1].astype(np.float32) / 255
        train, test = x[:60000], x[60000:]
        seeds, methods = SEEDS, ("raw", "pca50")
    else:
        matrix = np.loadtxt(path, delimiter=",")
        inputs(matrix, (1797, 65))
        train = test = np.ascontiguousarray(matrix[:, :-1])
        seeds, methods = range(30), ("k-means++", "random")
    for index, seed in enumerate(seeds):
        for method in (methods[::-1] if index % 2 else methods):
            t = clock()
            transform = (PCA(50, svd_solver="randomized", iterated_power=4, random_state=seed)
                         if method == "pca50" else StandardScaler() if not mnist else None)
            features = transform.fit_transform(train) if transform else train
            model = KMeans(10, init="k-means++" if mnist else method, n_init=1 if mnist else 4,
                           max_iter=100 if mnist else 300, algorithm="lloyd", random_state=seed)
            model.fit(features)
            fit = clock() - t
            t = clock()
            query = transform.transform(test) if transform else test
            pred = model.predict(query)
            row = trial(method, fit, t, len(test), seed=seed, iterations=int(model.n_iter_),
                        train=len(train), scored=len(test), inertia=float(model.inertia_))
            y = matrix[-len(test):, -1].astype(int)
            check(set(y) == set(range(10)) and len(np.unique(pred)) == 10)
            ari = adjusted_rand_score(y, pred)
            counts = np.bincount(10*y + pred, minlength=100).reshape(10, 10)

            def pairs(n):
                return np.sum(n * (n-1)) // 2

            a, b = pairs(counts.sum(0)), pairs(counts.sum(1))
            expected = a * b / pairs(len(y))
            check(abs(ari - (pairs(counts)-expected) / (.5*(a+b)-expected)) < 1e-12)
            if method == "pca50":
                restored = transform.inverse_transform(query)
                mse = float(mean_squared_error(test, restored))
                check(abs(mse - np.mean((test-restored)**2, dtype=float)) < 1e-7)
                row["mse"] = mse
            yield dict(row, quality=ari)


def worker(root, task):
    path, record = source(root, task)
    if task in ("thyroid", "shuttle"):
        trials = detect(path, task)
    elif task in ("digits", "mnist"):
        trials = cluster(path, task == "mnist")
    else:
        trials = electricity(path) if task == "electricity" else veterans(path)
    rows = list(trials)
    summary = {}
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        stats = {}
        for key in ("quality", "fit_s", "rows_s", "mse"):
            if key in group[0]:
                values = [r[key] for r in group]
                stats[key] = [float(np.mean(values)), float(np.std(values))]
        summary[method] = stats
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss / (2**20 if sys.platform == "darwin" else 1024)
    check(peak < 4096)
    return dict(**record, peak_mib=round(peak, 2), trials=rows, mean_sd=summary, verified=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        import numpy as np
        import pandas as pd
        print(json.dumps(worker(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
    else:
        from importlib.metadata import version
        root = sys.argv[1] if len(sys.argv) > 1 else "../BenchAtlas"
        report = dict(system=[platform.system(), platform.machine()], python=platform.python_version(),
                      packages={p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")},
                      tasks={}, failures=[])
        for task in PINS:
            run = subprocess.run([sys.executable, "-B", __file__, root, task], stdout=subprocess.PIPE)
            if run.returncode:
                report["failures"].append(task)
            else:
                report["tasks"][task] = json.loads(run.stdout)
        print(json.dumps(report, indent=2, allow_nan=False))
        sys.exit(bool(report["failures"]))
