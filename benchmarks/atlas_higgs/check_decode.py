"""Compare every decoded HIGGS block with the original in-memory pilot."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from evaluate import BLOCK, TOTAL, decode

ORIGINAL = "b5172f1a13940b4b26d4eb8a1a9ad16554e7a3cf9797dd20d409dc5c7d7c23b5"


def compare(atlas, original):
    if hashlib.sha256(original.read_bytes()).hexdigest() != ORIGINAL:
        raise ValueError("expected the original pilot from 81a7af8")
    spec = importlib.util.spec_from_file_location("original", original)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    rows, digest, version = driver.decode(atlas)
    blocks, source, pandas = decode(atlas)
    if (source, pandas) != (digest, version):
        raise ValueError("different source or parser")
    result = hashlib.sha256()
    for i, block in zip(range(0, TOTAL, BLOCK), blocks, strict=True):
        current = memoryview(block).cast("B")
        if current != memoryview(rows[i:i+BLOCK]).cast("B"):
            raise ValueError(f"float32 mismatch in block starting at row {i}")
        result.update(current)
    return dict(source=digest, pandas=pandas, rows=TOTAL, bytes=rows.nbytes,
                decoded_sha256=result.hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("original", type=Path)
    options = parser.parse_args()
    print(json.dumps(compare(options.atlas, options.original)))
