import gzip
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize

GRID = np.arange(1, 51) / 100
TOPICS = 103


def targets(path):
    q = pd.read_csv(path, sep=r"\s+", header=None, names=["topic", "doc", "value"],
                    dtype={"topic": "category", "doc": np.int32, "value": np.int8})
    assert (q.value == 1).all() and q.topic.nunique() == TOPICS
    docs, index = np.unique(q.doc.to_numpy(), return_inverse=True)
    assert len(docs) == 804_414
    y = csr_matrix((q.value.to_numpy(), (index, q.topic.cat.codes.to_numpy())),
                   shape=(len(docs), TOPICS))
    assert y.nnz == len(q)
    return docs, y


def vectors(path, docs, y, seen):
    with gzip.open(path) as src:
        x, keys = load_svmlight_file(src, n_features=47_236, zero_based=False)
    idx = np.searchsorted(docs, keys)
    assert np.array_equal(docs[idx], keys) and len(np.unique(idx)) == len(idx)
    assert not seen[idx].any() and np.isfinite(x.data).all() and x.data.min() >= 0
    seen[idx] = True
    return x, y[idx]


def fit(x, y):
    centers = (y.T.tocsr() @ x).tocsr()
    centers.sort_indices()
    for a, b in zip(centers.indptr[:-1], centers.indptr[1:]):
        weights = centers.data[a:b]
        if len(weights) > 512:
            weights[np.argsort(-weights, kind="stable")[512:]] = 0
    centers.eliminate_zeros()
    return normalize(centers).T.tocsr()


def select(x, y):
    def above(data):
        bins = np.searchsorted(GRID, data, side="right")
        counts = np.bincount(bins, minlength=len(GRID)+1)
        return counts[:0:-1].cumsum()[::-1]

    predicted = np.zeros(len(GRID), dtype=np.int64)
    correct = np.zeros_like(predicted)
    for train, val in KFold(3, shuffle=True, random_state=42).split(x):
        scores = normalize(x[val]) @ fit(x[train], y[train])
        predicted += above(scores.data)
        correct += above(scores.multiply(y[val]).data)
    return float(GRID[np.argmax(2*correct/(y.nnz+predicted))])


def measure(files):
    docs, y = targets(files["rcv1v2.topics.qrels.gz"])
    seen = np.zeros(len(docs), dtype=bool)
    x, train = vectors(files["lyrl2004_vectors_train.dat.gz"], docs, y, seen)
    assert x.shape[0] == 23_149
    start = perf_counter()
    threshold = select(x, train)
    selected = perf_counter()
    model = fit(x, train)
    fitted = perf_counter()
    elapsed = rows = 0
    actual, predicted, correct = np.zeros((3, TOPICS), dtype=np.int64)
    for part in range(4):
        x, test = vectors(files[f"lyrl2004_vectors_test_pt{part}.dat.gz"], docs, y, seen)
        rows += x.shape[0]
        for i in range(0, x.shape[0], 8192):
            batch = slice(i, i+8192)
            start_batch = perf_counter()
            scores = normalize(x[batch]) @ model
            scores.data = (scores.data >= threshold).astype(np.int8)
            scores.eliminate_zeros()
            elapsed += perf_counter()-start_batch
            truth = test[batch]
            actual += np.bincount(truth.indices, minlength=TOPICS)
            predicted += np.bincount(scores.indices, minlength=TOPICS)
            correct += np.bincount(scores.multiply(truth).indices, minlength=TOPICS)
    assert seen.all() and rows == 781_265 and actual.sum()+train.nnz == y.nnz
    denom = predicted + actual
    return dict(train=train.shape[0], test=rows, threshold=threshold,
                fit_s=fitted-start, selection_s=selected-start, test_rows_s=rows/elapsed,
                actual=int(actual.sum()), predicted=int(predicted.sum()),
                correct=int(correct.sum()), micro_f1=2*correct.sum()/denom.sum(),
                macro_f1=float(np.mean(2*correct/np.maximum(denom, 1))))
