"""Score v1 models from the pinned alpha.2 writer with today's inference-only CLI."""

import csv
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITER = "e292d73bce64352b92e3075601353f9adc6ab9a8"
TOLERANCE = 1e-6


def unpack_writer(destination):
    # Keep the caller's index and checkout untouched. Cargo also needs the
    # workspace manifests and the examples it locates by name.
    destination.mkdir()
    files = [
        ".gitattributes",
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "src",
        "xtask",
        "notebooks/lab",
        "examples/*.rs",
        "examples/maintenance",
        "examples/reviews",
    ]
    result = subprocess.run(
        [
            "git",
            "--no-replace-objects",
            f"--work-tree={destination}",
            "restore",
            f"--source={WRITER}",
            "--worktree",
            "--overlay",
            "--",
            *files,
        ],
        cwd=ROOT,
        check=False,
        env={**os.environ, "GIT_INDEX_FILE": str(destination.parent / "writer.index")},
    )
    if result.returncode:
        raise RuntimeError(
            f"Cannot export {WRITER}. In a shallow clone, run "
            "git fetch --no-tags --depth=1 origin refs/tags/v0.1.0-alpha.2"
        )


def build(source, target, *flags):
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--quiet",
            "--bin",
            "tabrivet",
            "--target-dir",
            target,
            *flags,
        ],
        cwd=source,
        check=True,
        env={**os.environ, "CARGO_PROFILE_DEV_DEBUG": "0", "CARGO_INCREMENTAL": "0"},
    )
    return target / "debug" / ("tabrivet.exe" if os.name == "nt" else "tabrivet")


class ModelUpgrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name).resolve()
        old = cls.work / "alpha2"
        unpack_writer(old)
        cls.examples = old / "examples"
        target = cls.work / "target"
        # The two Cargo invocations publish to the same path. Keep the producer
        # separate and use it for both training and the reference predictions.
        binary = build(old, target)
        cls.writer = shutil.copy2(binary, cls.work / ("writer" + binary.suffix))
        cls.reader = build(ROOT, target, "--no-default-features")
        help_result = subprocess.run(
            [cls.reader, "train", "--help"], check=False, capture_output=True
        )
        if help_result.returncode == 0:
            raise RuntimeError("Expected an inference-only reader; training is enabled")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        print(
            json.dumps(
                {"writer": WRITER, "reader_head": head.strip(), "absolute_tolerance": TOLERANCE}
            ),
            flush=True,
        )

    def check_model(self, model, inputs, header, prefix, error):
        folder = model.parent
        probe = folder / "probe.csv"
        probe.write_text(inputs, encoding="utf-8")
        rows = list(csv.reader(inputs.splitlines()))

        def predict(exe, name):
            output = folder / name
            subprocess.run(
                [exe, *prefix, "predict", model, probe, "-o", output],
                cwd=self.work,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            with output.open(encoding="utf-8", newline="") as f:
                columns, *values = csv.reader(f)
            self.assertEqual(columns, header)
            self.assertEqual(len(values), len(rows) - 1)
            for value in values:
                self.assertEqual(len(value), len(header))
                for score in value[1:]:
                    self.assertTrue(0 <= float(score) <= 1, value)
            return values

        reference = predict(self.writer, "reference.csv")
        print(json.dumps({"input": rows, "reference": [header, *reference]}), flush=True)
        actual = predict(self.reader, "actual.csv")
        for row, expected, got in zip(rows[1:], reference, actual, strict=True):
            with self.subTest(row=row):
                self.assertEqual(expected[0], got[0])
                for column, a, b in zip(header[1:], expected[1:], got[1:], strict=True):
                    self.assertAlmostEqual(float(a), float(b), delta=TOLERANCE, msg=column)

        # Change one digit in the inner header. The version diagnostic must
        # precede checksum verification. Leave the working model untouched.
        data = model.read_bytes()
        end = 8 + int.from_bytes(data[:8], "little")
        marker = b'{\\"version\\":1,'
        self.assertEqual(data[8:end].count(marker), 1)
        future = folder / "future.safetensors"
        future.write_bytes(data.replace(marker, b'{\\"version\\":2,', 1))
        output = folder / "future.csv"
        result = subprocess.run(
            [self.reader, *prefix, "predict", future, probe, "-o", output],
            cwd=self.work,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(error, result.stderr)
        self.assertFalse(output.exists())

    def test_tabular(self):
        config = self.examples / "maintenance" / "small.yaml"
        config.write_text(
            """version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: binary, target: failure, features: [air_k, process_k, rpm, torque_nm, wear_min], categorical: [type]}
model: {width: 16, blocks: 1}
training: {batch_size: 128, epochs: 4, threads: 1, seed: 42}
""",
            encoding="utf-8",
        )
        run = self.work / "maintenance"
        subprocess.run(
            [self.writer, "train", config, "--run", run, "--quiet"],
            cwd=self.work,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.check_model(
            run / "best.safetensors",
            """type,air_k,process_k,rpm,torque_nm,wear_min
M,298.1,308.6,1551,42.8,0
M,,308.6,1551,42.8,0
Z,298.1,308.6,1551,42.8,0
H,305.5,312.8,1150,71,247
""",
            ["prediction", "probability_0", "probability_1"],
            [],
            "unsupported model format 2",
        )

    def test_sparse(self):
        config = self.examples / "reviews" / "words.yaml"
        model = self.work / "reviews.safetensors"
        subprocess.run(
            [self.writer, "text", "train", config, "-o", model],
            cwd=self.work,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.check_model(
            model,
            """text
excellent grip
terrible grip
neverlistedtoken
excellent grip neverlistedtoken
""",
            ["prediction", "p_negative", "p_positive"],
            ["text"],
            "unsupported classifier version",
        )


if __name__ == "__main__":
    unittest.main()
