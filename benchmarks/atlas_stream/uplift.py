from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [f"f{i}" for i in range(12)]
LABELS = ["treatment", "conversion"]


def blocks(path, labels_only=False):
    columns = LABELS if labels_only else FEATURES + LABELS
    with pd.read_csv(path, usecols=columns, chunksize=100_000, dtype=np.float64) as stream:
        for block in stream:
            assert list(block.columns) == columns
            a = block.to_numpy()
            assert np.isfinite(a).all() and np.isin(a[:, -2:], [0, 1]).all()
            yield a[:, :-2], (2*a[:, -2] + a[:, -1]).astype(np.uint8)


def assign(strata):
    rng = np.random.default_rng(42)
    split = np.empty_like(strata)
    for group in range(4):
        idx = np.flatnonzero(strata == group)
        rng.shuffle(idx)
        n = len(idx)
        train, valid = 8*n//10, 9*n//10
        split[idx[:train]] = 0
        split[idx[train:valid]] = 1
        split[idx[valid:]] = 2
    return split


def auuc(strata, score):
    assert np.isfinite(score).all() and score.shape == strata.shape
    order = np.argsort(-score)
    # Measure only at complete tie boundaries, including the last row.
    ends = np.r_[np.flatnonzero(np.diff(score[order])) + 1, len(order)]
    counts = np.bincount(strata, minlength=4)
    assert counts.min() > 0
    ranked = strata[order]
    treated = np.cumsum(ranked == 3)[ends-1] / counts[2:].sum()
    control = np.cumsum(ranked == 1)[ends-1] / counts[:2].sum()
    gain = np.r_[0., treated-control]
    return dict(auuc=float(np.trapezoid(gain, np.r_[0, ends]/len(order))),
                random_auuc=float(gain[-1]/2))


def measure(files):
    path = next(iter(files.values()))
    strata = np.concatenate([s for _, s in blocks(path, labels_only=True)])
    assert len(strata) == 13_979_592
    split = assign(strata)
    counts = np.bincount(4*split + strata, minlength=12).reshape(3, 4)
    scaler = StandardScaler()
    models = [SGDClassifier(loss="log_loss", alpha=1e-5, learning_rate="constant",
                            eta0=.01, average=True, random_state=42) for _ in range(2)]
    fit = 0.
    held = {1: [], 2: []}
    for scaling in (True, False):
        offset = 0
        for x, s in blocks(path):
            sl = slice(offset, offset+len(s))
            assert np.array_equal(s, strata[sl])
            part = split[sl]
            offset += len(s)
            if scaling:
                for k in held:
                    held[k].append(x[part == k])
            start = perf_counter()
            mask = part == 0
            if scaling:
                scaler.partial_fit(x[mask])
            else:
                z = np.clip(scaler.transform(x[mask]), -8, 8)
                labels = s[mask]
                for arm, model in enumerate(models):
                    selected = labels//2 == arm
                    if selected.any():  # Some source blocks contain only one arm.
                        model.partial_fit(z[selected], labels[selected] % 2, classes=[0, 1])
            fit += perf_counter() - start
        assert offset == len(split)
    assert scaler.n_samples_seen_ == counts[0].sum()
    assert [int(m.t_-1) for m in models] == counts[0].reshape(2, 2).sum(axis=1).tolist()
    results = dict(fit_s=fit, strata=counts.tolist(), rows=counts.sum(axis=1).tolist(),
                   treatment_fraction=float((strata >= 2).mean()),
                   conversion_fraction=float((strata % 2).mean()))
    for k, name in ((1, "validation"), (2, "test")):
        x = np.concatenate(held.pop(k))
        start = perf_counter()
        z = np.clip(scaler.transform(x), -8, 8)
        score = models[1].predict_proba(z)[:, 1] - models[0].predict_proba(z)[:, 1]
        elapsed = perf_counter() - start
        results[name] = dict(rows_s=len(x)/elapsed, **auuc(strata[split == k], score))
    return results
