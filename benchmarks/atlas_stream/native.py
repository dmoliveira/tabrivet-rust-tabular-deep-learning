"""Replay the existing RCV1 threshold using native multi-label retrieval."""
import json
from pathlib import Path
import subprocess
import sys

from run import np, verify
from rcv1 import TOPICS, fit, normalize, targets, vectors


def send(pipe, x):
    x.sort_indices()
    x.eliminate_zeros()
    assert x.shape[1] == 47236 and x.nnz <= 8_000_000
    data = np.empty(x.nnz, dtype=[("index", "<u4"), ("value", "<f4")])
    data["index"], data["value"] = x.indices, x.data
    pipe.write(x.indptr.astype("<u4").tobytes())
    pipe.write(data.tobytes())


def replay(atlas, worker):
    files, _ = verify(Path(atlas), "rcv1")
    docs, y = targets(files["rcv1v2.topics.qrels.gz"])
    seen = np.zeros(len(docs), dtype=bool)
    x, labels = vectors(files["lyrl2004_vectors_train.dat.gz"], docs, y, seen)
    reference = json.loads(Path(__file__).with_name("rcv1.json").read_bytes())["results"]
    assert len(docs) == 804414 and x.shape[0] == 23149 and reference["threshold"] == .18
    model = fit(x, labels)
    actual, predicted, correct = np.zeros((3, TOPICS), dtype=np.int64)
    times = []
    different = rows = expected_total = expected_hits = 0
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            send(p.stdin, model.T.tocsr())
            for part in range(4):
                x, test = vectors(files[f"lyrl2004_vectors_test_pt{part}.dat.gz"], docs, y, seen)
                for i in range(0, x.shape[0], 8192):
                    batch = x[i:i+8192]
                    n = batch.shape[0]
                    p.stdin.write(n.to_bytes(4, "little"))
                    send(p.stdin, batch)
                    p.stdin.flush()
                    times.append(int.from_bytes(p.stdout.read(8), "little"))
                    raw = np.frombuffer(p.stdout.read(n * TOPICS), dtype=np.uint8).reshape(n, TOPICS)
                    assert raw.max() <= 1 and times[-1] > 0
                    expected = (normalize(batch) @ model).toarray() >= .18
                    truth = test[i:i+n].toarray().astype(bool)
                    actual += truth.sum(axis=0)
                    predicted += raw.sum(axis=0, dtype=np.int64)
                    correct += (truth & (raw == 1)).sum(axis=0)
                    expected_total += int(expected.sum())
                    expected_hits += int((expected & truth).sum())
                    different += int(np.count_nonzero(raw != expected))
                    rows += n
            p.stdin.write(bytes(4))
            p.stdin.close()
            cost = json.loads(p.stdout.readline())
            assert p.wait(timeout=15) == 0
        except BaseException:
            p.kill()
            raise
    assert rows == reference["test"] and seen.all()
    assert (expected_total, expected_hits, int(actual.sum())) == tuple(
        reference[key] for key in ("predicted", "correct", "actual"))
    denom = actual + predicted
    return dict(rows=rows, topics=TOPICS, different=different, threshold=.18,
                predicted=int(predicted.sum()), correct=int(correct.sum()), actual=int(actual.sum()),
                micro_f1=2*correct.sum()/denom.sum(), macro_f1=float((2*correct/np.maximum(denom, 1)).mean()),
                rows_s=rows*1e9/sum(times), blocks=len(times),
                block_ns=np.quantile(times, [.5, .95, .99], method="inverted_cdf").tolist(), **cost)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("run with assertions enabled")
    print(json.dumps(replay(*sys.argv[1:]), indent=2, allow_nan=False))
