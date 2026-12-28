"""One-off Ubuntu diagnosis for #43. The first build uses the original sources."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import tempfile


def compile_test(root):
    data = subprocess.check_output(
        ["cargo", "test", "--locked", "--features", "torch", "--test", "offsets",
         "--no-run", "--message-format=json-render-diagnostics"], cwd=root, timeout=1000, text=True
    )
    binary, = (obj["executable"] for line in data.splitlines()
               if (obj := json.loads(line)).get("executable") and obj["target"]["name"] == "offsets")
    return binary


def exercise(binary, traced, count):
    failures = Counter()
    fingerprints = Counter()
    for n in range(count):
        for mode in (["default", "serial"] if n % 2 == 0 else ["serial", "default"]):
            command = [binary, "--quiet"]
            if mode == "serial":
                command.append("--test-threads=1")
            if traced:
                command.append("--nocapture")
            result = subprocess.run(command, text=True, capture_output=True, timeout=45)
            log = result.stdout + result.stderr
            if result.returncode:
                failures[mode] += 1
                if failures[mode] <= 2:
                    print("failure", mode, n, "\n".join(line for line in log.splitlines()
                          if not line.startswith("STEP "))[-1100:])
            if traced:
                groups = {}
                for line in log.splitlines():
                    if "STEP " in line:
                        key, update, *values = line.split("STEP ")[1].split()
                        groups.setdefault(key, {})[int(update)] = values
                assert set(groups) == {"direct", "aligned", "continuous"}, groups
                direct = groups["direct"]
                assert len(direct) >= 6 and all(g.keys() == direct.keys() for g in groups.values())
                for label, other in groups.items():
                    fingerprints[(mode, label, other[len(direct)][-3])] += 1
                    first = next((j for j in direct if direct[j] != other[j]), None)
                    if first is not None:
                        name = f"{mode} {label} differs at {first}"
                        failures[name] += 1
                        if failures[name] <= 2:
                            print(name, "batch loss weights moment1 moment2:", direct[first], other[first])
                if n == 0:
                    print("first trace", mode, direct)
    print("instrumented" if traced else "original", count, "fresh processes per mode;",
          "failures:", failures, "final parameter fingerprints:", fingerprints)
    return sum(failures.values())


def trace_copy(temp):
    import shutil
    root = Path(temp)
    for name in ["src", "tests", ".cargo", "xtask", "benchmarks", "examples", "scripts", "notebooks",
                 "Cargo.toml", "Cargo.lock", "build.rs", "README.md"]:
        if Path(name).is_dir():
            shutil.copytree(name, root / name)
        elif Path(name).is_file():
            shutil.copyfile(name, root / name)
    def inject(path, line, code):
        data = path.read_text()
        assert data.count(line) == 1
        path.write_text(data.replace(line, line + "\n" + code))
    inject(root / "src/train.rs", "self.p.updates += 1;", """
                    if let Some(name) = run.path.file_name().and_then(|s| s.to_str())
                        && matches!(name, "aligned" | "continuous" | "direct") {
                        use sha2::{Digest, Sha256};
                        let digest = |tensors: &[tch::Tensor]| -> Result<String> {
                            let mut hash = Sha256::new();
                            for tensor in tensors {
                                let mut data = vec![0; 4 * tensor.numel()];
                                tensor.f_copy_data_u8(&mut data, tensor.numel())?;
                                hash.update(data);
                            }
                            Ok(hex::encode(hash.finalize())[..16].to_owned())
                        };
                        let fingerprint = Sha256::digest(format!("{:?}{:?}{:?}", batch.x, batch.y, batch.weights));
                        eprintln!("STEP {name} {} {} {loss} {} {} {}", self.p.updates,
                            &hex::encode(fingerprint)[..16], digest(&self.net.weights)?,
                            digest(&self.opt.first)?, digest(&self.opt.second)?);
                    }
""")
    inject(root / "tests/offsets.rs", "let report = train::resume(&dir, None, Options::default())?;", """
    let control = train::train(&c, &p.join("continuous"), None, Options::default())?;
    eprintln!("epochs: direct {:?}, resumed {:?}, continuous {:?}, threads {}",
        baseline.best, report.best, control.best, tch::get_num_threads());
    assert_eq!(report.best, control.best);
""")
    return root


if __name__ == "__main__":
    os.environ["LIBTORCH"] = str(Path(".deps/libtorch").resolve())
    os.environ["LD_LIBRARY_PATH"] = os.environ["LIBTORCH"] + "/lib"
    os.environ["CARGO_TARGET_DIR"] = str(Path("target").resolve())
    failed = exercise(compile_test("."), False, 40)
    with tempfile.TemporaryDirectory() as folder:
        failed += exercise(compile_test(trace_copy(folder)), True, 40)
    assert not failed, "Observed differences; inspect the trace"
