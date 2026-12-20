"""Recover whole Home Credit pairs when pressure stops the first fit of the next pair."""
import native_004 as replay
from cycle_clocks import fingerprint
from evidence import check, read
from stopped_fits import FIT, STATE, TABLE, completed, epochs, inventory, stage


def recover(source, reviewed, root, refs, cpus):
    files = inventory(source)
    check(fingerprint(files) == reviewed, "stopped files differ from review")
    proc = read(source / "process.json")
    log = (source / "stdout").read_text().splitlines()
    order = list(replay.fit_order())
    n = len(log)
    check(0 < n < len(order) and log == [f"Home Credit {b} verified" for b, _ in order[:n]],
          "expected consecutive whole pairs")
    plan = [replay.fit_location(b, a) for b, arms in order[:n] for a in arms]
    block, arms = order[n]
    partial = replay.fit_location(block, arms[0])
    keep = {**dict.fromkeys(replay.TREES, TABLE), **dict.fromkeys(plan, FIT)}
    expected = {"stdout", "stderr", "process.json"}
    for directory, names in keep.items():
        expected.update(f"{directory}/{k}" for k in names)
    for directory in [*plan, partial]:
        expected.update(f"{directory}/{k}" for k in STATE)
    expected.update(f"{partial}/{k}" for k in FIT - {"fit.json"})
    check(files.keys() == expected, "unexpected fits, exports or missing files")
    task, ref, _ = refs["credit-42"]
    saved, curve = {}, None
    for key in plan:
        row, values = completed(source / key, task, ref)
        check(curve is None or curve == values, "recovered losses differ")
        curve = values
        replay.check_fit_record(row, ref, curve, cpus)
        saved[key] = row
    steps, _ = epochs(source / partial, False)
    check(len(steps) < len(curve) and [e["validation"]["log_loss"] for e in steps] == curve[:len(steps)],
          "expected a partial loss prefix")
    note = dict(source=reviewed, process=proc, pairs=n, fits=fingerprint(saved),
                preparation_s={k: read(source / k / "split.json")["preparation_s"] for k in replay.TREES},
                epochs=len(steps), loop_s=steps[-1]["elapsed_seconds"])
    replay.check_recovery(note, saved, len(curve))
    stage(source, root, files, keep)
    return saved, curve, note


if __name__ == "__main__":
    import argparse
    from atlas_paths import resolve

    cli = argparse.ArgumentParser(description="Fingerprint a stopped pass 004 replay for review.")
    cli.add_argument("source", type=resolve)
    print(fingerprint(inventory(cli.parse_args().source)))
