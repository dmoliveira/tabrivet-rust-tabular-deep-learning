"""Compare the same two Parquet shards with cold and warm OS file pages.

Usage: python3 benchmarks/parquet_projection.py target/release/examples/parquet_projection
Only private temporary files are affected. No system-wide cache purge.
"""

import csv
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def residency(path):
    """Check every file page without touching its contents."""
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    mincore.restype = ctypes.c_int
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        address = ctypes.addressof(ctypes.c_char.from_buffer(data))
        pages = (len(data) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        bits = (ctypes.c_ubyte * pages)()
        if mincore(address, len(data), bits):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(value & 1 for value in bits), pages


def stage(path, contents, warm):
    # New inode each time. Keep preparation outside the timed child.
    with path.open("xb") as f:
        if sys.platform == "darwin":
            fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        f.write(contents)
        f.flush()
        os.fsync(f.fileno())
        if sys.platform == "linux":
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if warm and path.read_bytes() != contents:
        raise ValueError("warm-up read differs from the fixture")


def measure(binary, root):
    source = root / "source"
    subprocess.run([binary, "study", source], check=True, timeout=120)
    shards = {p.name: p.read_bytes() for p in sorted(source.glob("train-*.parquet"))}
    if len(shards) != 2:
        raise ValueError("expected two training shards")
    digest = hashlib.sha256()
    for data in shards.values():
        digest.update(hashlib.sha256(data).digest())
    print("Ordered SHA-256 of shard digests:", digest.hexdigest(), file=sys.stderr)
    modes = [(width, warm) for width in (4, 36) for warm in (False, True)]
    fetched = {}
    for trial in range(1, 7):
        for width, warm in (modes if trial % 2 else modes[::-1]):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                name = ("wide-" if width == 36 else "") + "train.parquet.toml"
                manifest = Path(tmp) / name
                manifest.write_bytes((source / name).read_bytes())
                for key, data in shards.items():
                    stage(Path(tmp) / key, data, warm)
                counts = [residency(Path(tmp) / key) for key in shards]
                present, total = map(sum, zip(*counts))
                if present != (total if warm else 0):
                    raise RuntimeError(f"cannot establish cache state: {present}/{total} pages")
                raw = subprocess.check_output([binary, "scan", manifest], timeout=60)
                result = json.loads(raw)
                if (result["columns"], result["rows"], result["label_sum"]) != (width, 65536, 26215):
                    raise ValueError("incorrect projection, row count or labels")
                size = result["bytes_fetched"]
                if size != fetched.setdefault(width, size) or not result["peak_rss_bytes"]:
                    raise ValueError("inconsistent ranges or missing RSS")
                if any((Path(tmp) / k).read_bytes() != data for k, data in shards.items()):
                    raise ValueError("staged data differs from the fixture")
                yield dict(trial=trial, cache="warm" if warm else "cold",
                           resident_pages=present, file_pages=total, **result)
    if not 0 < fetched[4] < fetched[36] <= sum(map(len, shards.values())):
        raise ValueError("unexpected projection sizes")


if __name__ == "__main__":
    if sys.platform not in ("darwin", "linux"):
        sys.exit("Cache verification requires macOS or Linux")
    with tempfile.TemporaryDirectory() as scratch:
        results = list(measure(Path(sys.argv[1]).resolve(), Path(scratch)))
    out = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(results)
