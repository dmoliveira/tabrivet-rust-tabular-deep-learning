"""Run the pinned CPU C APIs in fresh processes; use only local selected trees."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from collect import ENV, digest, write
from evidence import BASE, HERE, SEEDS, VERSIONS, check, read, sha
from splits import resolve


def build(root, header, wheel, version):
    directory = root / version
    directory.mkdir()
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib = wheel / f"xgboost/lib/libxgboost.{ext}"
    check(lib.is_file(), "missing XGBoost library")
    for name in (f"libxgboost.{ext}", "libxgboost.3.dylib" if ext == "dylib" else "libxgboost.so.3"):
        (directory / name).symlink_to(lib)
    app = directory / "worker"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-I", header.parent, HERE / "direct.cpp", lib, f"-Wl,-rpath,{directory}", "-o", app],
                   check=True, timeout=90)
    return app, digest(lib)


def replay(args):
    check(sys.byteorder == "little" and args.header.name == "c_api.h", "expected LE host and c_api.h")
    args.output.mkdir(parents=True)
    workers = {ver: build(args.output, args.header, wheel, ver)
               for ver, wheel in zip(VERSIONS, (args.old_xgb, args.xgb), strict=True)}
    runs = {}
    for i, key in enumerate(BASE):
        folder = args.study / key
        info = read(folder / "split.json")
        matrix = read(folder / "encoded.json")
        probes = {k: v for k, v in matrix["hashes"].items() if k.startswith("probe.")}
        for name, value in probes.items():
            check(digest(folder / name) == value, "probe drift")
        kind = "csr" if "probe.ptr" in probes else "dense"
        trees = [r for r in read(folder / "results.json") if r["engine"] == "tree"]
        runs[key] = []
        for j, (tree, seed) in enumerate(zip(trees, SEEDS, strict=True)):
            dest = folder / f"tree-{seed}"
            model_hash = digest(dest / "trees.ubj")
            check(tree["seed"] == seed and tree["fit"]["model_sha256"] == model_hash, "tree drift")
            with (dest / "score.bin").open("rb") as f:
                rows = f.read(64 * max(1, info["classes"]) * 8)
            check(tree["answers_sha256"] == digest(dest / "score.bin")
                  and rows[:len(rows)//64] + rows + rows == (dest / "serve.bin").read_bytes(), "oracle drift")
            versions = VERSIONS if (i+j) % 2 == 0 else VERSIONS[::-1]
            for version in versions:
                raw = subprocess.check_output([workers[version][0], dest.name, str(matrix["width"]),
                    str(info["classes"]), kind, version], cwd=folder, env=ENV, timeout=90)
                rec = dict(seed=seed, model_sha256=model_hash, runtime=version, **json.loads(raw))
                write(args.output / f"{key}-{seed}-{version}.json", rec)
                runs[key].append(rec)
        print(key, kind, len(runs[key]), "passed", flush=True)
    write(args.output / "direct.json", dict(protocol_sha256=sha(HERE / "direct.md"),
          header_sha256=sha(args.header), libraries={v: lib for v, (_, lib) in workers.items()}, runs=runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=resolve)
    parser.add_argument("output", type=resolve)
    for key in ("old-xgb", "xgb", "header"):
        parser.add_argument("--" + key, type=resolve, required=True)
    replay(parser.parse_args())
