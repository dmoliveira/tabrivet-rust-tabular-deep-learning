"""Rebuild two isolated workers from a pinned Git tree. Never patch the checkout."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
BASE = "5b3449caaf23ebaa325606e1ec9b20d2cccb39e5"
SIDES = ("generic", "fixed")
TOOLS = ("row_alloc", "row_calls")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, record):
    with path.open("x", encoding="utf-8") as out:
        json.dump(record, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def replace(path, before, after, count=1):
    text = path.read_text(encoding="utf-8")
    check(text.count(before) == count, f"unexpected source: {path.name}")
    path.write_text(text.replace(before, after), encoding="utf-8")


def prepare(root, side):
    dest = root / side
    dest.mkdir()
    archive = subprocess.check_output(
        ["git", "--no-pager", "archive", BASE, "--", "Cargo.toml", "Cargo.lock", "build.rs",
         "src", "xtask", "examples", "notebooks/lab", "benchmarks/native"],
        cwd=HERE.parents[2], timeout=60)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(dest, filter="data")
    guard = dest / "benchmarks/native/row_files.rs"
    replace(guard, "p.model.width == 32", "p.model.width == 64")
    replace(guard, "1..=68", "1..=416")
    tests = dest / "src/model/row/tests.rs"
    replace(tests, "[47, 48, 49]", "[47, 48, 49, 63, 64, 65]")
    replace(tests, "31, 32, 33]", "31, 32, 33, 63, 64, 65]", 2)
    replace(tests, "[16, 32]", "[16, 32, 64]")
    kernel = dest / "src/model/row.rs"
    if side == "fixed":
        for call in ("dense_fixed::<32>(input, levels, out)", "sparse_fixed::<32>(input, out)"):
            arm = f"            32 => return self.{call},"
            replace(kernel, arm, arm + '\n            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]\n'
                    + arm.replace("32", "64"))
    return dict(kernel=sha(kernel), guard=sha(guard), tests=sha(tests))


def build(root, side):
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / side / "target"), RAYON_NUM_THREADS="1")
    args = ["--release", "--locked", "--no-default-features"]
    for command in (["test", *args, "--lib", "model::row::tests"],
                    ["build", *args, "--example", "row_alloc", "--example", "row_calls"]):
        subprocess.run(["cargo", *command], cwd=root / side, check=True, timeout=900, env=env)
    return {name: sha(root / side / "target/release/examples" / name) for name in TOOLS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("side", choices=SIDES)
    args = cli.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    rust = subprocess.check_output(["rustc", "-vV"], text=True, timeout=15)
    check("host: aarch64-apple-darwin" in rust and "release: 1.100.1" in rust, "wrong host/compiler")
    info = prepare(root, args.side)
    info.update(rust=rust, revision=BASE, protocol=sha(HERE / "protocol.md"), tools=build(root, args.side))
    save(root / f"{args.side}.json", info)
    print(args.side, info)
