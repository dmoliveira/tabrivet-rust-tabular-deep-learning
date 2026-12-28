"""Compare fresh LibTorch CPU executions to the exact values reported in #43."""
from pathlib import Path
from collections import Counter
import os
import subprocess
import tempfile

from torch_offset_replay import compile_test, trace_copy


FIXTURES = {
    "offsets": (
        "shuffled_training_and_streaming_reconstruct_the_original_target",
        (11.958408204051064,), (11.958405935492156,),
    ),
    "nested_folds": (
        "real_refits_ignore_outer_labels_and_match_the_single_stage_outer_fit",
        (1.1617557477393587, 1.2983672334477685),
        (1.1617554070704381, 1.2983668441118592),
    ),
}


def instrument(path):
    root = trace_copy(path)

    def change(file, old, new):
        p = root / file
        source = p.read_text()
        assert source.count(old) == 1, old
        p.write_text(source.replace(old, new))

    change("tests/offsets.rs", "let corrections = d.predict_batch(&x)?;", """
    let corrections = d.predict_batch(&x)?;
    eprintln!("OBS {} {}", value(&result[0]), offsets[0] + value(&corrections[0]));
    """)
    change("tests/nested_folds.rs", "assert_eq!(record.fits, after.fits);", """
    let other_csv = fs::read_to_string(other.join("out-of-fold.csv"))?;
    let pred = |csv: &str, i: usize| {
        csv.lines().nth(i).unwrap().split(',').nth(2).unwrap().parse::<f64>().unwrap()
    };
    eprintln!("OBS {} {} {} {}", pred(&predictions, 4), pred(&predictions, 10),
              pred(&other_csv, 4), pred(&other_csv, 10));
    assert_eq!(record.fits, after.fits);
    """)
    for source in ["config.training.threads", "p.settings.threads"]:
        change("src/train.rs", f"tch::set_num_threads({source} as i32);",
               'tch::set_num_threads(std::env::var("PROBE_THREADS").ok()'
               f'.map_or({source} as i32, |s| s.parse().unwrap()));')
    for name, (test, _, _) in FIXTURES.items():
        sig = f"fn {test}() -> Result<()> {{"
        change(f"tests/{name}.rs", sig, sig + """
    // Exercise the same thread reconfiguration that another case can do.
    // Keep the recipe, caller's thread count and all exact assertions.
    struct Guard(std::sync::mpsc::Sender<()>, Option<std::thread::JoinHandle<()>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.0.send(());
            self.1.take().unwrap().join().unwrap();
        }
    }
    let _sibling = if let Ok(mode) = std::env::var("PROBE_NEIGHBOR") {
        let (tx, rx) = std::sync::mpsc::channel();
        let (ready, started) = std::sync::mpsc::sync_channel(0);
        let handle = std::thread::spawn(move || {
            tch::set_num_threads(1);
            ready.send(()).unwrap();
            while rx.try_recv() == Err(std::sync::mpsc::TryRecvError::Empty) {
                if mode == "reset" { tch::set_num_threads(1); }
                if mode == "busy" {
                    let a = tch::Tensor::ones([32, 32], (tch::Kind::Float, tch::Device::Cpu));
                    let _y = a.matmul(&a);
                }
                std::thread::yield_now();
            }
        });
        started.recv().unwrap();
        Some(Guard(tx, Some(handle)))
    } else { None };
        """)
    return root


def profiles():
    yield "baseline", {}, []
    for count in [2, 4]:
        yield f"threads-{count}", {"PROBE_THREADS": str(count)}, []
    if hasattr(os, "sched_getaffinity"):
        for cpu in sorted(os.sched_getaffinity(0))[:4]:
            yield f"cpu-{cpu}", {}, ["taskset", "-c", str(cpu)]
        for isa in ["default", "avx2"]:
            yield f"aten-{isa}", {"ATEN_CPU_CAPABILITY": isa}, []
        for path in ["COMPATIBLE", "SSE4_2", "AVX2", "AVX2,STRICT"]:
            yield f"mkl-{path}", {"MKL_CBWR": path}, []
        yield "blas-avx2", {"MKL_ENABLE_INSTRUCTIONS": "AVX2"}, []
        yield "omp-one", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, []
        yield "single-arena", {"MALLOC_ARENA_MAX": "1"}, []
    for neighbor in ["idle", "busy", "reset"]:
        yield neighbor, {"PROBE_NEIGHBOR": neighbor}, []


def run(binary, name, repeat):
    test, left, right = FIXTURES[name]
    findings = Counter()
    failures = 0
    for label, overrides, prefix in profiles():
        for attempt in range(repeat if "PROBE_NEIGHBOR" in overrides else 2):
            p = subprocess.run([*prefix, binary, test, "--exact", "--nocapture", "--test-threads=1"],
                               env={**os.environ, **overrides}, text=True, capture_output=True, timeout=25)
            lines = p.stderr.splitlines()
            steps = [line.split("STEP ")[1].split()[1:] for line in lines if "STEP " in line]
            observations = [line.split("OBS ")[1] for line in lines if "OBS " in line]
            if p.returncode:
                print("failure", name, label, attempt, p.stderr[-1300:])
                failures += 1
                if not observations or len(steps) < (27 if name == "offsets" else 52):
                    continue
            assert len(observations) == 1 and len(steps) == (27 if name == "offsets" else 52)
            width = len(left)
            values = tuple(map(float, observations[0].split()))
            before, after = values[:width], values[width:]
            assert len(values) == 2 * width
            threads = overrides.get("PROBE_THREADS", "1")
            assert all(x[-1] == threads for x in steps)
            if name == "offsets":
                a, b, c = steps[:9], steps[9:18], steps[18:]
            else:
                a, b, c = steps[:20], steps[-20:], steps[-20:]
            if a != b or a != c:
                failures += 1
                first = next(i for i, (x, y, z) in enumerate(zip(a, b, c)) if x != y or x != z)
                print("within-process divergence", name, label, attempt, first + 1,
                      a[first], b[first], c[first])
            if label == "baseline" and not attempt:
                baseline = a
                print("baseline", name, "ordered trace:", a)
            first = next((i+1 for i, (x, y) in enumerate(zip(baseline, a)) if x[:-1] != y[:-1]), 0)
            key = (label, before, after, a[-1][3], first)
            findings[key] += 1
            if findings[key] == 1:
                print("profile", name, label, "observed", before, after, "match",
                      ["left" if x == left else "right" if x == right else "neither"
                       for x in [before, after]], "first change vs baseline", first,
                      "last network", a[-1][3])
                if first:
                    print("changed step", a[first-1])
    print("summary", name, sum(findings.values()), "processes", len(findings), "profiles/outputs",
          failures, "failures")
    return failures


def main():
    os.environ["LIBTORCH"] = str(Path(".deps/libtorch").resolve())
    os.environ["LD_LIBRARY_PATH"] = os.environ["LIBTORCH"] + "/lib"
    os.environ["CARGO_TARGET_DIR"] = str(Path("target").resolve())
    with tempfile.TemporaryDirectory() as folder:
        root = instrument(folder)
        failed = sum(run(compile_test(root, name), name, 20) for name in FIXTURES)
        assert failed == 0, "check first divergence in the trace"


if __name__ == "__main__":
    main()
