"""Resume a serving replay at the first incomplete pair or triple."""
from pathlib import Path

from cycle_clocks import check_requests, fingerprint
from evidence import check, read, valid_sha
from stopped_fits import inventory, stage


def check_recovery(note, pairs):
    check(isinstance(note, dict) and note.keys() == {"source", "groups", "retained", "unpaired"}
          and type(note["groups"]) is int and 0 < note["groups"] <= len(pairs)
          and all(isinstance(note[k], str) and valid_sha(note[k]) for k in ("source", "retained"))
          and note["retained"] == fingerprint(pairs[:note["groups"]]),
          "invalid serving prefix")
    skipped = note["unpaired"]
    check(isinstance(skipped, list) and len(skipped) < len(pairs[0]["pair"])
          and (not skipped or note["groups"] < len(pairs))
          and all(isinstance(value, str) and valid_sha(value) for value in skipped)
          and len(set(skipped)) == len(skipped)
          and all(r["clocks"] not in skipped for p in pairs for r in p["pair"].values()),
          "reused incomplete serving order")


def recover(source, reviewed, root, plan, expected, reduce_clocks):
    """Verify all of the stopped output; stage only complete consecutive groups."""
    check(not source.is_symlink() and not root.is_symlink()
          and not root.resolve().is_relative_to(source.resolve()), "choose a destination outside the stopped run")
    source, root = source.resolve(), root.resolve()
    files = inventory(source)
    check(valid_sha(reviewed) and fingerprint(files) == reviewed, "stopped serving files differ from review")
    children = {p.name for p in source.iterdir()}
    check(all("/" in path for path in files), "unexpected file outside a serving process")
    by_worker = {}
    for path, digest in files.items():
        directory, key = path.split("/", 1)
        by_worker.setdefault(directory, {})[key] = digest
    groups, keep, seen = [], {}, set()
    skipped = []
    for block, case, order in plan:
        check(case in expected and len(order) > 1 and len(set(order)) == len(order),
              "invalid serving order")
        group = {}
        copies = {}
        for build in order:
            directory = f"{block}-{case}-{build}"
            if directory not in children:
                break
            children.remove(directory)
            entry = by_worker.get(directory, {})
            clocks = entry.pop("clocks.json", None)
            check(entry.items() <= expected[case].items(), "changed model, probe or served output")
            if clocks is None:
                break
            check(entry == expected[case], "missing model, probe or served output")
            raw = read(source / directory / "clocks.json")
            row = reduce_clocks(raw)
            check_requests([[fingerprint(raw[k]) for k in ("single", "batch")]], 1, seen)
            served, = [v for k, v in entry.items() if Path(k).name == "serve.bin"]
            group[build] = dict(**row, served=served)
            copies[directory] = ["clocks.json"]
            for key in expected[case]:
                path = Path(directory) / key
                copies.setdefault(path.parent.as_posix(), []).append(path.name)
        if len(group) != len(order):
            skipped = [r["clocks"] for r in group.values()]
            break
        groups.append(dict(block=block, case=case, pair=group))
        keep.update(copies)
    check(groups and not children, "expected an uninterrupted prefix of whole serving orders")
    note = dict(source=reviewed, groups=len(groups), retained=fingerprint(groups), unpaired=skipped)
    stage(source, root, files, keep)
    check(inventory(source) == files, "stopped collection changed during recovery")
    return groups, note
