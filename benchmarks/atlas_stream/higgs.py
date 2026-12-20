from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier


def measure(files):
    variants = {"combined": slice(None), "low": slice(21), "derived": slice(21, None)}
    models = {key: MLPClassifier((64, 32), batch_size=512, random_state=42)
              for key in variants}
    fit = dict.fromkeys(variants, 0.)
    infer = fit.copy()
    scores = {key: [] for key in variants}
    truth = []
    rows = positives = 0
    with pd.read_csv(next(iter(files.values())), header=None, dtype=np.float32,
                     chunksize=100_000) as stream:
        for block in stream:
            a = block.to_numpy()
            assert a.shape == (100_000, 29) and np.isfinite(a).all()
            y = a[:, 0]
            assert np.isin(y, [0, 1]).all()
            training = rows < 10_500_000
            if training:
                positives += int(y.sum())
            else:
                truth.append(y.copy())
            for key, columns in variants.items():
                start = perf_counter()
                x = np.ascontiguousarray(np.clip(a[:, 1:][:, columns], -8, 8))
                if training:
                    models[key].partial_fit(x, y, classes=[0, 1])
                    fit[key] += perf_counter() - start
                else:
                    scores[key].append(models[key].predict_proba(x)[:, 1])
                    infer[key] += perf_counter() - start
            rows += len(a)
    test = np.concatenate(truth)
    assert rows == 11_000_000 and len(test) == 500_000
    return dict(train=rows-len(test), test=len(test), train_positive=positives,
                test_positive=int(test.sum()), variants={
                    k: dict(roc_auc=roc_auc_score(test, np.concatenate(scores[k])),
                            fit_s=fit[k], test_rows_s=len(test)/infer[k])
                    for k in variants})
