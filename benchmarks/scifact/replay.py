"""Run from the repository root with a release scifact binary as argv[1]."""

import hashlib
import itertools
import json
import math
import platform
import re
import resource
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ATLAS = Path("../BenchAtlas")
META = ATLAS / "docs/datasets/beir/metadata.json"
ZIP = ATLAS / "data/raw/beir/scifact/scifact.zip"
PIN = "4a55dbf17b553531cb71ef1c05b368ee838c844c9de8ad22ca54f4753c2c5cf8"
OUT = Path("runs/tr7ed8b30-beir/v1.json")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load():
    meta = META.read_bytes()
    check(digest(meta) == PIN, "metadata changed")
    pin = json.loads(meta)["native"]["files"][ZIP.name]
    check(ZIP.stat().st_size == pin["bytes"] and digest(ZIP.read_bytes()) == pin["sha256"],
          "archive changed")
    with ZipFile(ZIP) as z:
        def rows(name):
            return map(json.loads, z.open(f"scifact/{name}.jsonl"))

        docs = {r["_id"]: r["title"] + " " + r["text"] for r in rows("corpus")}
        queries = {r["_id"]: r["text"] for r in rows("queries")}

        def qrels(split):
            return z.read(f"scifact/qrels/{split}.tsv").decode().splitlines()[1:]

        train = {line.split("\t")[0] for line in qrels("train")}
        test = defaultdict(set)
        for line in qrels("test"):
            q, d, grade = line.split("\t")
            check(grade == "1" and d in docs and d not in test[q], "invalid judgment")
            test[q].add(d)
    check(len(docs) == 5183 and len(train) == 809 and len(test) == 300
          and train.isdisjoint(test) and train | test.keys() == queries.keys()
          and sum(map(len, test.values())) == 339, "invalid split")
    return dict(sorted(docs.items())), {q: queries[q] for q in sorted(test)}, test, pin["sha256"]


def tokens(text):
    return [w.lower() for w in re.findall(r"[^\W_]+", text)]


def codebook(docs):
    vocab = set()
    longest = []
    for text in docs.values():
        words = tokens(text)
        vocab.update(words)
        longest = sorted(longest + [words], key=len, reverse=True)[:2]
    priority = Counter(itertools.chain.from_iterable(longest))
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    codes = ("".join(c) for n in itertools.count(1) for c in itertools.product(alphabet, repeat=n))
    return dict(zip(sorted(vocab, key=lambda w: (-priority[w], w)), codes))


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def verify(docs, queries, labels, codes, rankings):
    # Direct scan over original word counts; no native postings or candidate pool.
    counts = [Counter(tokens(text)) for text in docs.values()]
    lengths = [sum(row.values()) for row in counts]
    mean = sum(lengths) / len(counts)
    df = Counter(w for row in counts for w in row)
    idf = {w: math.log((len(docs) + 1) / (freq + .5)) for w, freq in df.items()}
    ids = list(docs)
    trace, metrics = [], []
    for (qid, text), hits in zip(queries.items(), rankings, strict=True):
        terms = sorted(set(tokens(text)).intersection(df), key=codes.__getitem__)
        scores = []
        for i, row in enumerate(counts):
            norm = .3 + .9 * lengths[i] / mean
            score = 0.
            for w in terms:
                if tf := row.get(w):
                    score = f32(score + f32(idf[w] * 2.2 * tf / (tf + norm)))
            if score:
                scores.append((i, score))
        top = sorted(scores, key=lambda pair: -pair[1])[:100]
        expected = [[i, struct.unpack("I", struct.pack("f", s))[0]] for i, s in top]
        check(hits == expected, f"oracle mismatch at query {qid}")
        trace.append([qid, [[ids[i], bits] for i, bits in hits]])
        relevant = labels[qid]
        ranks = [r for r, (i, _) in enumerate(hits, 1) if ids[i] in relevant]
        first = [r for r in ranks if r <= 10]
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(10, len(relevant)) + 1))
        metrics.append((sum(1 / math.log2(r + 1) for r in first) / ideal,
                        1 / first[0] if first else 0, len(first) / len(relevant),
                        len(ranks) / len(relevant)))
    names = ["ndcg@10", "mrr@10", "recall@10", "recall@100"]
    quality = {k: math.fsum(v) / len(v) for k, v in zip(names, zip(*metrics))}
    return quality, digest(json.dumps(trace, separators=(",", ":")).encode())


def main(binary):
    docs, queries, labels, archive = load()
    codes = codebook(docs)
    # This is the only child before getrusage.
    payload = json.dumps([codes, list(docs.values()), list(queries.values())]).encode()
    run = json.loads(subprocess.check_output([binary], input=payload))
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(sys.platform in ("darwin", "linux") and rss > 0, "unsupported RSS measurement")
    quality, trace = verify(docs, queries, labels, codes, run.pop("rankings"))
    times = sorted(run.pop("query_ns"))
    check(len(times) == 900, "unexpected timing count")
    source = Path(__file__).parent
    report = {
        "track": "scifact-zero-shot-bm25-v1", "documents": len(docs),
        "queries": len(queries), "terms": len(codes), "quality": quality,
        "oracle_exact_top100_queries": len(queries),
        "sha256": {"metadata": PIN, "zip": archive, "ranking": trace,
                   "worker": digest(Path(binary).read_bytes()),
                   **{p: digest((source / p).read_bytes()) for p in ("main.rs", "replay.py", "README.md")}},
        "sample": {**run, "worker_peak_rss_bytes": rss * (1024 if sys.platform == "linux" else 1),
                   "calls": len(times),
                   "query_ns": {f"p{p}": times[9 * p - 1] for p in (50, 95, 99)},
                   "platform": [platform.system(), platform.release(), platform.machine()],
                   "python": platform.python_version()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(OUT, quality)


if __name__ == "__main__":
    main(sys.argv[1])
