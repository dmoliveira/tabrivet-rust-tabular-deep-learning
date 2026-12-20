"""Check raw SciFact documents against a direct lexical-order BM25 scan."""
import argparse
import json
import platform
from pathlib import Path
import resource
import subprocess
import sys

import replay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--atlas", type=Path, default=Path("../BenchAtlas"))
    cli.add_argument("--data", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/scifact-direct.json"))
    args = cli.parse_args()
    replay.META = args.atlas / "docs/datasets/beir/metadata.json"
    replay.ZIP = (args.data or args.atlas / "data") / "raw/beir/scifact/scifact.zip"
    docs, queries, labels, archive = replay.load()
    sizes = [len(doc.encode()) for doc in docs.values()]
    payload = json.dumps([list(docs.values()), list(queries.values())]).encode()
    run = json.loads(subprocess.check_output([args.binary], input=payload, timeout=180))
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    replay.check(sys.platform in ("darwin", "linux") and rss > 0, "RSS not available")
    words = {w for text in docs.values() for w in replay.tokens(text)}
    replay.check(len(words) == run["terms"], "term count")
    quality, trace = replay.verify(docs, queries, labels, {w: w for w in words}, run.pop("rankings"))
    times = sorted(run.pop("query_ns"))
    replay.check(len(times) == 900, "unexpected timing count")
    source = Path(__file__).parent
    report = {
        "track": "scifact-direct-16KiB", "documents": len(docs), "queries": len(queries),
        "over_default_limit": sum(n > 4096 for n in sizes), "largest_document_bytes": max(sizes),
        "oracle_exact_top100_queries": len(queries), "quality": quality,
        "sha256": {"metadata": replay.PIN, "zip": archive, "ranking": trace,
                   "worker": replay.digest(args.binary.read_bytes()),
                   **{p: replay.digest((source / p).read_bytes()) for p in
                      ("direct.rs", "direct.py", "direct.md", "replay.py")}},
        "sample": {**run, "worker_peak_rss_bytes": rss * (1024 if sys.platform == "linux" else 1),
                   "calls": len(times), "query_ns": {f"p{p}": times[9 * p - 1] for p in (50, 95, 99)},
                   "platform": [platform.system(), platform.release(), platform.machine()],
                   "python": platform.python_version()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
