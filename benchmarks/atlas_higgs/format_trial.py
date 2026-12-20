"""One fresh HIGGS preparation. Keep phase clocks outside the compact scratch tree."""
import argparse
import resource
import sys
from time import perf_counter_ns

from dense import HERE, digest, prepare, read, require, resolve, train, write


def measure(args):
    reference = read(HERE / "memory.json")
    work = args.scratch / "higgs"
    work.mkdir()
    blocks = []
    start = perf_counter_ns()
    info = prepare(args.atlas, work, formatter=args.worker, clocks=blocks)
    labels = digest(work / "test.y")
    elapsed = perf_counter_ns() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    sizes = {k: (work / f"{k}.csv").stat().st_size for k in info["partitions"]}
    require(sizes == {k: v[1] for k, v in reference["csv"].items()}
            and info["partitions"] == reference["dense"]["partitions"]
            and (work / "test.y").stat().st_size == 2_000_000, "CSV or label drift")
    require(not args.labels or args.labels == labels, "different test labels")
    write(args.output / "blocks.json", blocks)
    write(args.output / "prep.json", dict(method="rust" if args.worker else "pandas",
          prep_ns=elapsed, parent_bytes=peak, csv_bytes=sizes, labels=labels,
          partitions=info["partitions"], source=info["sha256"]))
    if args.previous:
        require(args.worker and args.labels, "expected a checked candidate split")
        dense = train(info, work, args.previous, args.output, compact=True)
        write(args.output / "dense.json", dense)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("atlas", type=resolve)
    cli.add_argument("output", type=resolve)
    cli.add_argument("scratch", type=resolve)
    cli.add_argument("--worker", type=resolve)
    cli.add_argument("--labels")
    cli.add_argument("--previous", type=resolve, help="also train and score this candidate once")
    measure(cli.parse_args())
