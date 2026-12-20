"""Compare two builds using exactly the same chronological event replay."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import evaluate


def compare(args, name):
    source = Path(__file__).parent
    frozen = json.loads((source / f"{name}.json").read_bytes())
    data, pairs, seeds, labels = evaluate.prepare(args.atlas, name)
    n, width, k = data["catalogue"], data["fit_users"], frozen["k"]
    initial = None
    trials = []
    for i in range(3):
        pair = {}
        for tag in ("before", "after")[::1 if i % 2 == 0 else -1]:
            ranks, pop, report = evaluate.run(getattr(args, tag), width, n, k, pairs, seeds)
            if initial is None:
                initial = ranks, pop
            if initial != (ranks, pop):
                raise ValueError("rank or fallback changed")
            for key in ("index_bytes", "csr_bytes", "session_bytes", "distinct_pairs"):
                if report[key] != frozen["performance"][key]:
                    raise ValueError(key)
            ns = report["known_seed_request_ns"]
            if ns["n"] != frozen["quality"]["known_seed"]["requests"]:
                raise ValueError("request count")
            pair[tag] = dict(known_ns=ns, peak_bytes=report["worker_peak_rss_bytes"])
            print(name, i + 1, tag, ns, flush=True)
        trials.append(pair)
    ranks, pop = initial
    seen, _ = evaluate.oracle(pairs, seeds, n, k, pop, ranks)
    quality = evaluate.score(data, k, seeds, labels, pop, ranks, seen)
    if quality != frozen["quality"] or data != frozen["data"]:
        raise ValueError("event replay changed")
    wins = sum(all(t["after"]["known_ns"][key] < t["before"]["known_ns"][key]
                   for key in ("sum", "p50")) for t in trials)
    p95 = [median(t[tag]["known_ns"]["p95"] for t in trials) for tag in ("before", "after")]
    return dict(requests=len(seeds), ids=len(ranks), ordered_ids_sha256=hashlib.sha256(ranks).hexdigest(),
                paired_wins=wins, qualified=wins >= 2 and p95[1] <= p95[0], trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--atlas", type=Path, default=Path("../BenchAtlas"))
    cli.add_argument("--out", type=Path, default=Path("runs/atlas-events-paired.json"))
    args = cli.parse_args()
    if not __debug__ or args.out.exists():
        cli.error("require assertions and a fresh output file")
    for worker in (args.before, args.after):
        evaluate.check(worker)
    result = dict(before_sha256=evaluate.digest(args.before), after_sha256=evaluate.digest(args.after),
                  protocol_sha256=evaluate.digest(Path(__file__).with_suffix(".md")))
    for name in ("amazon", "rocket"):
        result[name] = compare(args, name)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
