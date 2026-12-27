"""Offline BenchAtlas inventory. JSON array on stdout, aggregate counts on stderr."""
import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

from atlas_paths import dataset_dir


def load(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def measure(path):
    h = hashlib.sha256()
    size = 0
    block = memoryview(bytearray(256 << 10))
    with path.open("rb") as f:
        while n := f.readinto(block):
            size += n
            h.update(block[:n])
    return {"name": path.name, "bytes": size, "sha256": h.hexdigest()}


def matches(file, pin):
    return all(file[k] == pin.get(k) for k in ("bytes", "sha256"))


def hashed_blocks(stream, digest):
    """Hash the original bytes in blocks, then split on LF as in binary iteration."""
    while block := stream.read(64 << 10):
        # Finish the current record, including a CRLF straddling the boundary.
        if not block.endswith(b"\n"):
            block += stream.readline()
        digest.update(block)
        lines = block.split(b"\n")
        if not lines[-1]:
            lines.pop()  # The last LF terminates a row, not an extra empty row.
        yield lines


def check_ids(lines, expected, marks, overflow, split):
    """Read train then test. Count a shared ID only on its first test occurrence."""
    count = shared = 0
    duplicate = False
    for count, key in enumerate(map(int, lines), 1):
        if 0 <= key < len(marks):
            previous = marks[key]
            marks[key] = split
        else:
            # Preserve exact integer identity for sparse or signed IDs.
            previous = overflow.get(key, 0)
            overflow[key] = split
        if previous == split:
            duplicate = True
        elif previous:
            shared += 1
    return count == expected and not duplicate, shared


def check_prepared(folder, profile, files, issues):
    checked = Counter()
    if not profile:
        return {}, checked
    if (profile["revision"] != folder.name or
            Counter((f["bytes"], f["sha256"]) for f in files) !=
            Counter((f["bytes"], f["sha256"]) for f in profile["inputs"])):
        issues.append("profile revision or inputs differ")
    # Use one byte of split membership per row in the pinned profiles.
    # Never size a buffer from an ID in an unverified file.
    rows = sum(profile[k]["target"]["rows"] for k in ("train", "test"))
    marks = bytearray(rows)
    overflow, groups = {}, {}
    shared_ids = 0
    for number, split in enumerate(("train", "test"), 1):
        spec = profile[split]
        for kind in ("csv", "ids", "groups"):
            path = folder / (split + "." + kind)
            key = kind + "_sha256"
            if kind == "groups" and key not in spec and not path.exists():
                continue
            if not path.is_file():
                issues.append("missing " + path.name)
                continue
            checked[kind] += 1
            if kind == "csv":
                f = measure(path)
                if f["sha256"] != spec.get(key) or f["bytes"] != spec["csv_bytes"]:
                    issues.append("profile mismatch: " + path.name)
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                lines = chain.from_iterable(hashed_blocks(stream, digest))
                if kind == "ids":
                    valid, shared_ids = check_ids(lines, spec["target"]["rows"], marks, overflow, number)
                else:
                    seen = set()
                    count = 0
                    for count, line in enumerate(lines, 1):
                        seen.add(line.strip())
                    valid = count == spec["target"]["rows"]
                    groups[split] = seen
            if digest.hexdigest() != spec.get(key):
                issues.append("profile mismatch: " + path.name)
            if not valid:
                issues.append("count or uniqueness mismatch: " + path.name)
    result = {"split": profile["split"],
              "reported_test_rows_matching_training": profile.get("test_rows_matching_training")}
    if checked["ids"] == 2:
        result["shared_ids"] = shared_ids
        if shared_ids:
            issues.append("shared ids")
    if len(groups) == 2:
        result["shared_groups"] = len(groups["train"] & groups["test"])
        if result["shared_groups"]:
            issues.append("shared groups")
    return result, checked


def frozen_digits(docs, path, archive):
    """Compare saved fits; no fitting or prediction."""
    rust = next(x for x in load(docs / "rust-results.json") if x["id"] == "digits")
    ref = load(docs / "digits-crosscheck.json")
    pixels, labels = hashlib.sha256(), hashlib.sha256()
    rows = 0
    with gzip.open(path) as f:
        for line in f:
            row = bytes(map(int, line.split(b",")))
            if len(row) != 65:
                raise ValueError("Digits width")
            pixels.update(row[:-1])
            labels.update(row[-1:])
            rows += 1
    keys = {"archive_sha256": archive, "pixels_sha256": pixels.hexdigest(),
            "labels_sha256": labels.hexdigest(), "rows": rows, "features": 64,
            "seeds": 30, "restarts": 4, "clusters": 10}
    ok = rows == 1797 and all(rust[k] == ref[k] == v for k, v in keys.items())
    scores = {}
    for model in rust["models"]:
        name = model["model"]
        runs = next(x["runs"] for x in ref["results"] if x["init"] == name)
        ok &= len(model["runs"]) == len(runs) == 30
        winners = []
        for seed, (a, b) in enumerate(zip(model["runs"], runs)):
            fits = a["restarts"]
            digest = hashlib.sha256(b"".join(bytes.fromhex(x["cluster_ids_sha256"]) for x in fits))
            best = min(range(len(fits)), key=lambda i: fits[i]["inertia"])
            ok &= (a["seed"] == b["seed"] == seed and len(fits) == 4
                   and a["winner"] == b["winner"] == best + 1
                   and digest.hexdigest() == b["partitions_sha256"])
            for i, fit in enumerate(fits):
                ok &= (fit["iterations"] == b["iterations"][i]
                       and abs(fit["ari"] - b["ari"][i]) <= 1e-12
                       and abs(fit["inertia"] - b["inertia"][i]) <= 1e-7)
            winners.append(fits[best]["ari"])
        scores[name] = sum(winners) / len(winners)
        ok &= abs(scores[name] - model["score"]) <= 1e-12
    return {"verified": ok and set(scores) == {"k-means++", "random"},
            "rows": rows, "seeds": 30, "restarts": 4, "frozen_mean_ari": scores}


def prepared_counts(folder):
    counts = Counter()
    for path in folder.rglob("*"):
        _, dot, kind = path.name.rpartition(".")
        if dot and kind in ("csv", "ids", "groups"):
            # Some network volumes expose macOS resource forks beside the data.
            # A filename alone isn't sufficient to exempt an unaccounted file.
            if (path.name.startswith("._") and not path.is_symlink() and path.is_file()
                    and path.with_name(path.name[2:]).is_file()):
                with path.open("rb") as stream:
                    if stream.read(8) == b"\x00\x05\x16\x07\x00\x02\x00\x00":  # AppleDouble v2
                        continue
            counts[kind] += 1
    return counts


def audit(root, data=None):
    docs, data = root / "docs", dataset_dir(root, data)
    if measure(docs / "profiles.json")["sha256"] != "260d2698139324537d4cf7d5b81667c1847413270818a87bd769d3d1d4609398":
        raise ValueError("expected Bench Atlas 0b742aa")
    profiles = {p["id"]: p for p in load(docs / "profiles.json")}
    catalogue = sorted((load(p) for p in docs.glob("datasets/*/metadata.json")),
                       key=lambda m: m["download"]["rank"])
    if ([m["download"]["rank"] for m in catalogue] != list(range(1, 51))
            or len({m["id"] for m in catalogue}) != 50):
        raise ValueError("expected 50 distinct ranked entries")
    rows, totals = [], Counter()
    raw_files, receipts = set(), set()
    for m in catalogue:
        ident, dl, native = m["id"], m["download"], m["native"]
        if native:
            rev, pins = native["revision"], native["files"]
        elif ident == "mslr":
            rev, pins = "web10k", {"MSLR-WEB10K.zip": None}
        else:
            rev, pins = "kaggle", {dl["competition"] + ".zip": None}
        if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", s) for s in (ident, rev, *pins)):
            raise ValueError("unexpected catalogue name")
        raw = data / "raw" / ident / rev
        receipt = raw / "receipt.json"
        issues, files, records = [], [], {}
        if receipt.is_file():
            receipts.add(receipt)
            r = load(receipt)
            records = {Path(f["path"]).name: f for f in r["files"]}
            if (r["id"], r["revision"]) != (ident, rev) or set(records) != set(pins):
                issues.append("receipt identity or file list mismatch")
        for name, pin in sorted(pins.items()):
            path = raw / name
            if not path.is_file():
                continue
            raw_files.add(path)
            f = measure(path)
            files.append(f)
            if pin and not matches(f, pin):
                issues.append("public pin mismatch: " + name)
            if not matches(f, records.get(name, {})):
                issues.append("receipt missing or mismatched: " + name)
        if (files or records) and len(files) != len(pins):
            issues.append("incomplete raw cache")
        samples = 0
        for p in sorted((data / "samples" / ident / rev).glob("*/receipt.json")):
            sample = load(p)
            for name, spec in sample["outputs"].items():
                if Path(name).name != name or name.startswith("."):
                    raise ValueError("unexpected sample name")
                path = p.parent / name
                if not path.is_file() or not matches(measure(path), spec):
                    issues.append("sample receipt mismatch")
                else:
                    samples += 1
        profile = profiles.get(ident)
        prepared, checked = check_prepared(data / "prepared" / ident / rev, profile, files, issues)
        status = "sample_only" if samples else "absent"
        if files:
            status = "prepared" if profile else "cache_only"
        row = {"rank": dl["rank"], "id": ident, "name": m["name"], "metric": m["metric"],
               "source": m["source"], "revision": rev, "split": dl["split"], "protocol": m["protocol"]}
        if ident == "digits" and files and not issues:
            status = "frozen_ari"
            row["benchmark"] = frozen_digits(docs, raw / files[0]["name"], files[0]["sha256"])
            if not row["benchmark"]["verified"]:
                issues.append("frozen Digits crosscheck failed")
        provenance = ("public_pin_and_receipt" if native else "receipt_only") if files else "none"
        size = sum(f["bytes"] for f in files)
        status = "discrepancy" if issues else status
        row.update(status=status, source_bytes=size, source_files_checked=len(files),
                   hash_provenance=provenance, files=files, sample_files_receipt_verified=samples,
                   prepared_files_checked=dict(checked), prepared=prepared or None, issues=issues)
        rows.append(row)
        totals.update(checked)
        totals.update([status])
        totals["source_bytes"] += size
        totals["source_files"] += len(files)
        totals["sample_files"] += samples
        if files and not issues:
            totals[provenance + "_files"] += len(files)
            totals[provenance + "_entries"] += 1
    actual = {p for p in data.glob("raw/*/*/*") if p.is_file() and not p.name.startswith(".")}
    if actual != raw_files | receipts:
        raise ValueError("unaccounted raw files or revisions")
    if prepared_counts(data / "prepared") != Counter({k: totals[k] for k in ("csv", "ids", "groups")}):
        raise ValueError("unaccounted prepared files")
    print(json.dumps(dict(entries=len(rows), **totals), sort_keys=True), file=sys.stderr)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--data", help="existing cache; defaults to TABRIVET_DATA_ROOT or <repo>/data")
    args = parser.parse_args()
    rows = audit(args.repo, args.data)
    json.dump(rows, sys.stdout, indent=2, ensure_ascii=False)
    print()
    sys.exit(int(any(row["issues"] for row in rows)))
