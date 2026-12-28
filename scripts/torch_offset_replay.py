"""One-off Ubuntu diagnosis for #43. The first build uses the original sources."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import tempfile


def compile_test(root, name="offsets"):
    data = subprocess.check_output(
        ["cargo", "test", "--locked", "--features", "torch", "--test", name,
         "--no-run", "--message-format=json-render-diagnostics"], cwd=root, timeout=1000, text=True
    )
    binary, = (obj["executable"] for line in data.splitlines()
               if (obj := json.loads(line)).get("executable") and obj["target"]["name"] == name)
    return binary


def exercise(binary, count):
    failures = Counter()
    for n in range(count):
        for mode in (["default", "serial"] if n % 2 == 0 else ["serial", "default"]):
            command = [binary, "--quiet"]
            if mode == "serial":
                command.append("--test-threads=1")
            result = subprocess.run(command, text=True, capture_output=True, timeout=45)
            log = result.stdout + result.stderr
            if result.returncode:
                failures[mode] += 1
                if failures[mode] <= 2:
                    print("failure", mode, n, log[-1100:])
    print("original nested_folds", count, "fresh processes per mode; failures:", failures)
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
                    let current = std::thread::current();
                    let thread = current.name().unwrap_or("");
                    let name = run.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if thread.starts_with("real_refits_") || thread.starts_with("shuffled_training_") {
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
                        eprintln!("STEP {name} {} {} {loss} {} {} {} {}", self.p.updates,
                            &hex::encode(fingerprint)[..16], digest(&self.net.weights)?,
                            digest(&self.opt.first)?, digest(&self.opt.second)?, tch::get_num_threads());
                    }
""")
    inject(root / "tests/offsets.rs", "let report = train::resume(&dir, None, Options::default())?;", """
    let control = train::train(&c, &p.join("continuous"), None, Options::default())?;
    eprintln!("epochs: direct {:?}, resumed {:?}, continuous {:?}, threads {}",
        baseline.best, report.best, control.best, tch::get_num_threads());
    assert_eq!(report.best, control.best);
""")
    for source, test in [
        ("offsets", "shuffled_training_and_streaming_reconstruct_the_original_target"),
        ("nested_folds", "real_refits_ignore_outer_labels_and_match_the_single_stage_outer_fit"),
    ]:
        # Only the original test emits per-update traces. Each replica has
        # its own temp directory, uses one compute thread and keeps all assertions.
        with (root / "tests" / (source + ".rs")).open("a") as f:
            for i in range(3):
                f.write(f"\n#[test]\nfn replica_{i}() -> Result<()> {{ {test}() }}\n")
    return root


def paired(binary, name, count):
    failures = Counter()
    fingerprints = Counter()
    for i in range(count):
        for n in ([4, 1] if i % 2 == 0 else [1, 4]):
            command = [binary, "--quiet", "--nocapture", f"--test-threads={n}"]
            result = subprocess.run(command, text=True, capture_output=True, timeout=45)
            groups = {}
            trace = []
            lines = result.stderr.splitlines()
            for line in lines:
                if "STEP " in line:
                    run, *data = line.split("STEP ")[1].split()
                    assert len(data) == 7, line
                    groups.setdefault(run, []).append(data)
                    trace.append(data)
            if result.returncode:
                failures[n, "test"] += 1
                if failures[n, "test"] <= 3:
                    print("failed", name, n, i, "\n".join(x for x in lines if not x.startswith(("STEP ", "epochs:")))[:1700])
            if name == "offsets":
                comparisons = [("resumed", groups.get("direct"), groups.get("aligned")),
                               ("continuous", groups.get("direct"), groups.get("continuous"))]
                length = 9
            else:
                # Four updates each on four inner splits and one outer refit.
                # The comparison against ordinary CV occurs between the two panels.
                length = 20
                comparisons = [("perturbed", trace[:length], trace[-length:])]
                if len(trace) < 2 * length:
                    assert result.returncode, (groups.keys(), len(trace))
                    continue
            for label, before, after in comparisons:
                if not before or not after or len(before) != length or len(after) != length:
                    assert result.returncode, (label, groups.keys(), len(trace))
                    continue
                if i == 0:
                    print("layout", name, n, label, len(trace), "updates", [row[0] for row in before])
                fingerprints[n, label, after[-1][3]] += 1
                for step, (a, b) in enumerate(zip(before, after), 1):
                    if a != b:
                        failures[n, label, step] += 1
                        if failures[n, label, step] <= 2:
                            print("first difference", name, n, i, label, step,
                                  "update batch loss network first second threads", a, b)
                        break
    print("paired", name, count, "fresh processes per mode", failures, fingerprints.most_common(10))
    return sum(failures.values())


if __name__ == "__main__":
    os.environ["LIBTORCH"] = str(Path(".deps/libtorch").resolve())
    os.environ["LD_LIBRARY_PATH"] = os.environ["LIBTORCH"] + "/lib"
    os.environ["CARGO_TARGET_DIR"] = str(Path("target").resolve())
    failed = exercise(compile_test(".", "nested_folds"), 64)
    with tempfile.TemporaryDirectory() as folder:
        root = trace_copy(folder)
        for name in ["offsets", "nested_folds"]:
            failed += paired(compile_test(root, name), name, 160)
    assert not failed, "Observed differences; inspect the trace"
