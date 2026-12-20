"""One dense HIGGS follow-up. Preserve the original pilot and its test set."""
import argparse
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

from evaluate import BLOCK, FIT, TEST, VALID, decode, np, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_atlas"))
from collect import CLI, NATIVE, digest, read, require, run, worker, write
from splits import resolve
from verify import record


def csv_block(block, header, formatter=None):
    import pandas as pd

    if formatter is not None:
        require(block.flags.c_contiguous and block.dtype == np.float32
                and block.shape == (len(block), 29), "expected contiguous native float32 rows")
        child = subprocess.run([formatter, "--csv", str(len(block)), str(header).lower()],
                               input=memoryview(block).cast("B"), capture_output=True, timeout=120, check=True)
        peak = int(child.stderr)
        require(peak > 0, "missing formatter peak")
        return child.stdout, peak
    frame = pd.DataFrame(block, columns=["target", *(f"x{i}" for i in range(28))])
    frame["target"] = frame.target.astype(int)
    return frame.to_csv(index=False, header=header, lineterminator="\n").encode(), 0


def prepare(atlas, folder, *, formatter=None, clocks=None):
    import pandas as pd

    reference = read(HERE / "results.json")
    require(reference["rows"] == [FIT, VALID-FIT, TEST]
            and reference["split"] == ["fit", "validation", "test"], "HIGGS split")
    start = perf_counter()
    blocks, sha, _ = decode(atlas)
    require(reference["sha256"] == sha, "HIGGS source changed")
    parts = {}
    test = np.empty(TEST, dtype="<f4")
    for key, count in zip(reference["split"], reference["rows"], strict=True):
        name = "valid" if key == "validation" else key
        path = folder / f"{name}.csv"
        require(count % BLOCK == 0, "unaligned partition")
        positive = 0
        with path.open("xb") as out:
            for offset in range(0, count, BLOCK):
                require(shutil.disk_usage(folder).free >= 768 * 2**20, "low scratch space")
                block = next(blocks)
                positive += int(block[:, 0].sum(dtype=np.int64))
                if name == "test":
                    test[offset:offset+BLOCK] = block[:, 0]
                before = perf_counter_ns()
                buf, peak = csv_block(block, offset == 0, formatter)
                if clocks is not None:
                    clocks.append((perf_counter_ns() - before, peak))
                check = pd.read_csv(BytesIO(buf), header=0 if offset == 0 else None, dtype=np.float32)
                require(np.array_equal(block, check.to_numpy()), "float32 CSV round-trip")
                out.write(buf)
        parts[name] = dict(rows=count, counts=[count-positive, positive], csv_sha256=digest(path))
        print(name, count, path.stat().st_size, flush=True)
    require(next(blocks, None) is None, "unexpected extra HIGGS rows")
    require([v["rows"] for v in parts.values()] == reference["rows"] and
            [v["counts"][1] for v in parts.values()] == reference["positives"], "HIGGS partition")
    test.tofile(folder / "test.y")
    return dict(id="higgs", classes=2, partitions=parts, sha256=sha, preparation_s=perf_counter()-start)


def replay(atlas, folder, previous, results, compact):
    info = prepare(atlas, folder)
    return train(info, folder, previous, results, compact)


def train(info, folder, previous, results, compact):
    write(folder / "split.json", info)
    recipe = folder / "dense.yaml"
    shutil.copyfile(HERE / recipe.name, recipe)
    model_dir = folder / "native-42"
    report = run(CLI, "train", recipe, "--run", model_dir)
    for key, split in (("fit", "train"), ("valid", "validation")):
        require(report["inputs"][split]["sha256"] == info["partitions"][key]["csv_sha256"], "input drift")
        if compact:
            (folder / f"{key}.csv").unlink()
    require(report["completed_epochs"] == 4 and report["updates"] == 78128, "incomplete fit")
    fit = dict(wall_s=report["wall_s"], epochs=report["completed_epochs"], selected=report["best"]["epoch"],
               validation=report["best"]["metrics"], peak_rss_bytes=report["peak_rss_bytes"],
               recipe_sha256=digest(recipe))
    write(model_dir / "fit.json", fit)
    write(results / "fit.json", fit)
    print("fit", fit, flush=True)
    model = model_dir / "best.safetensors"
    encoded = run(NATIVE, "encode", folder / "test.csv", model, "0", "0", "--output", folder / "test")
    require(encoded["rows"] == info["partitions"]["test"]["rows"] and encoded["width"] == 56, "test shape")
    write(folder / "encoded.json", encoded)
    np.fromfile(folder / "test.f32", "<f4", count=64 * encoded["width"]).tofile(folder / "probe.f32")
    entry = ("native", 42)
    _, _, execute = worker(folder, entry)
    for action in ("score", "serve"):
        write(model_dir / f"{action}.json", execute(action))
    trial = record(folder, info, entry, previous)
    y = np.fromfile(folder / "test.y", "<f4")
    p = np.fromfile(model_dir / "score.bin", "<f8").reshape(-1, 2)[:, 1]
    scores = verify(y, p)
    for key, field in (("roc_auc", "auc"), ("accuracy", "accuracy"), ("logloss", "log_loss")):
        require(abs(scores[key] - trial["metrics"][field]) < 1e-12, key)
    epochs = [e["validation"]["log_loss"] for e in
              map(json.loads, (model_dir / "metrics.jsonl").read_bytes().splitlines())
              if e["event"] == "epoch"]
    return dict(**info, run=trial, validation_losses=epochs, encoding=encoded,
                protocol_sha256=digest(HERE / "dense.md"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=resolve)
    parser.add_argument("output", type=resolve)
    parser.add_argument("--previous", type=resolve, required=True)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--scratch-parent", type=resolve, help="parent for temporary compact inputs")
    args = parser.parse_args()
    if args.scratch_parent and not args.compact:
        parser.error("--scratch-parent requires --compact")
    args.output.mkdir(parents=True)
    scratch = TemporaryDirectory(dir=args.scratch_parent or args.output) if args.compact else nullcontext(args.output)
    with scratch as path:
        folder = Path(path) / "higgs"
        folder.mkdir()
        result = replay(args.atlas, folder, args.previous, args.output, args.compact)
        write(args.output / "dense.json", result)
        print(result["run"]["metrics"])
