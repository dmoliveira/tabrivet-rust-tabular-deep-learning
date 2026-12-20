"""Reproduce a single-row vs batched ridge margin discrepancy without printing inputs."""
import argparse
import json
from pathlib import Path

import numpy as np


def diagnose(folder):
    width = json.loads((folder / "encoded.json").read_bytes())["width"]
    x = np.fromfile(folder / "probe.f32", "<f4").reshape(64, width)
    with np.load(folder / "linear/model.npz", allow_pickle=False) as model:
        w, b = model["coef"].T, model["intercept"]
    single = np.vstack([row[None] @ w + b for row in x])
    batch = x @ w + b
    saved = np.fromfile(folder / "linear/serve.bin", "<f8").reshape(129, -1)
    outside = ~np.isclose(single, batch, atol=1e-6, rtol=1e-5)
    result = dict(outside=int(outside.sum()), changed=int((single.argmax(1) != batch.argmax(1)).sum()),
                  max_abs=float(np.abs(single - batch).max()),
                  reproduces_saved=bool(np.array_equal(saved[1:65], single) and np.array_equal(saved[65:], batch)))
    if outside.any():
        i, j = np.argwhere(outside)[0]
        row = x[i:i + 1]
        oracle = (row.astype(float) @ w.astype(float) + b)[0, j]
        result["abs_error_vs_float64"] = [float(abs(z[i, j] - oracle)) for z in (single, batch)]
        result["repeated_row_abs_delta"] = {
            n: float(abs((np.repeat(row, n, axis=0) @ w + b)[0, j] - single[i, j]))
            for n in (1, 2, 4, 8, 16, 32, 64)}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cover", type=Path)
    print(json.dumps(diagnose(cli.parse_args().cover), indent=2, allow_nan=False))
