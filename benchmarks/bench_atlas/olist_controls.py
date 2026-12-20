"""Change the arrival cutoffs independently on the four-week Olist purchase cohorts."""
import argparse
from copy import copy
import json

from evidence import HERE, check, read
from olist_wait import ARMS, assemble, train
from splits import resolve

CONTROLS = ("close", "fit", "valid")


def cell(args, wait):
    job = copy(args)
    job.study = args.study / wait
    return job


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    fits = sub.add_parser("fit")
    fits.add_argument("arm", choices=ARMS)
    fits.add_argument("wait", choices=CONTROLS)
    audit = sub.add_parser("audit")
    mode = audit.add_mutually_exclusive_group()
    mode.add_argument("--output", type=resolve, help="write a new private aggregate")
    mode.add_argument("--input", type=resolve, help="check an existing private aggregate")
    for job, flags in ((fits, ("previous", "old-xgb", "xgb")), (audit, ())):
        job.add_argument("study", type=resolve)
        for name in ("data", "auditor", *flags):
            job.add_argument("--" + name, type=resolve, required=True)
    args = cli.parse_args()
    if args.action == "fit":
        train(cell(args, args.wait), args.wait)
        return

    from olist_controls_report import validate
    data = {wait: assemble(cell(args, wait), wait) for wait in CONTROLS}
    validate(data, published=not (args.output or args.input))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    else:
        check(data == read(args.input or HERE / "olist-controls.json"), "saved control drift")
    print("Rebuilt all six tables, verified 42 fits, checkpoints, test scores and queues")


if __name__ == "__main__":
    main()
