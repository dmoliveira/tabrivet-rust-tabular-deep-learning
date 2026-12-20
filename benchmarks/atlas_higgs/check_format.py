"""Compare a generated float32 block with pandas before timing the Rust writer."""
import argparse
import hashlib
from io import BytesIO
import subprocess

from dense import csv_block, np, require, resolve


def fixture():
    rng = np.random.default_rng(42)
    # Include both neighbors of every decimal transition in the clipped range,
    # subnormals, exact binary fractions and values with many decimal digits.
    powers = np.asarray([10.0**p for p in range(-45, 1)], dtype=np.float32)
    edges = np.concatenate((powers, np.nextafter(powers, 0), np.nextafter(powers, np.inf),
                            np.array([0, 8, 7.9999995, 1.2345678, 0.00001234], dtype=np.float32),
                            np.arange(1, 8192, 2, dtype=np.float32) / 1024))
    random = rng.integers(0, 0x41000001, 4096 * 28, dtype=np.uint32).view(np.float32)
    random[1::2] *= -1
    random[:2*len(edges)] = np.concatenate((edges, -edges))
    rows = np.empty((4096, 29), dtype=np.float32)
    rows[:, 0] = np.arange(len(rows)) % 2
    rows[:, 1:] = random.reshape(-1, 28)
    return rows


def compare(worker):
    import pandas as pd

    rows = fixture()
    result = hashlib.sha256()
    for header in (True, False):
        expected, _ = csv_block(rows, header)
        actual, _ = csv_block(rows, header, worker)
        if expected != actual:
            for i, (a, b) in enumerate(zip(expected.splitlines(), actual.splitlines(), strict=True)):
                if a != b:
                    raise ValueError(f"generated line {i}: {a!r} != {b!r}")
            raise ValueError("different CSV line endings")
        parsed = pd.read_csv(BytesIO(actual), header=0 if header else None, dtype=np.float32)
        require(np.array_equal(rows, parsed.to_numpy()), "generated CSV did not round-trip")
        result.update(actual)

    def reject(body, n=1):
        run = subprocess.run([worker, "--csv", str(n), "false"], input=body,
                             capture_output=True, timeout=10)
        require(run.returncode == 1 and b"panicked" not in run.stderr, "expected a clean input error")

    good = rows[0].tobytes()
    reject(good[:-1])
    reject(good + b"\0")
    reject(b"", 0)
    reject(b"", 100_001)
    for j, value in ((0, .5), (0, np.nan), (1, np.inf), (2, np.nan), (28, -8.1), (1, 8.1)):
        case = rows[0].copy()
        case[j] = value
        reject(case.tobytes())
    return result.hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", type=resolve)
    print(compare(cli.parse_args().worker))
