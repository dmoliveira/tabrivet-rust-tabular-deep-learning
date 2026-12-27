"""Offline inventory tests. The fixtures contain no downloaded rows."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import inventory
import samples
from atlas_paths import dataset_dir


class InventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "prepared" / "fixture" / "v1"
        self.folder.mkdir(parents=True)
        self.profile = {"revision": "v1", "inputs": [], "split": "fixture"}
        self.write("train", b"-1\r\n0\r\n7000\r\n", b"red\nred\nblue\n")
        self.write("test", b"1\n2\n", b"green\norange")

    def write(self, split, ids, groups):
        spec = {"target": {"rows": len(ids.splitlines())}}
        for kind, payload in (("csv", b"a,b\n"), ("ids", ids), ("groups", groups)):
            (self.folder / f"{split}.{kind}").write_bytes(payload)
            spec[kind + "_sha256"] = hashlib.sha256(payload).hexdigest()
        self.profile[split] = dict(**spec, csv_bytes=4)

    def audit(self):
        issues = []
        result, counts = inventory.check_prepared(self.folder, self.profile, [], issues)
        return result, counts, issues

    def test_one_open_per_prepared_file(self):
        opens = Counter()
        original = Path.open

        def count(path, *args, **kwargs):
            opens[path.name] += 1
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", count):
            result, counts, issues = self.audit()
        self.assertEqual(issues, [])
        self.assertEqual(result["shared_ids"], 0)
        self.assertEqual(result["shared_groups"], 0)
        self.assertEqual(counts, Counter(csv=2, ids=2, groups=2))
        self.assertEqual(opens, Counter(p.name for p in self.folder.iterdir()))
        self.assertEqual(inventory.prepared_counts(self.root / "prepared"), counts)
        (self.folder / "extra.ids").touch()
        self.assertNotEqual(inventory.prepared_counts(self.root / "prepared"), counts)

    def test_shared_and_duplicate_ids_and_groups(self):
        self.write("test", b"-1\n-1\n7000\n0\n", b"blue\nred\nred\nblue\n")
        result, _, issues = self.audit()
        self.assertEqual(result["shared_ids"], 3)
        self.assertEqual(result["shared_groups"], 2)
        self.assertCountEqual(issues, ["shared ids", "shared groups",
                                      "count or uniqueness mismatch: test.ids"])

    def test_count_only_recognizes_paired_appledouble_metadata(self):
        header = bytes.fromhex("0005160700020000")
        (self.folder / "._train.csv").write_bytes(header + bytes(4088))
        (self.folder / "._train.ids").write_bytes(b"1\n")
        (self.folder / "._unpaired.groups").write_bytes(header)
        self.assertEqual(inventory.prepared_counts(self.folder), Counter(csv=2, ids=3, groups=3))

    def test_speech_reads_the_pinned_archive(self):
        folder = self.root / "samples/speech/v1/subset"
        folder.mkdir(parents=True)
        (folder / "._data.tar.gz").touch()
        (folder / "unexpected.tar.gz").touch()
        archive = folder / "data.tar.gz"
        archive.write_bytes(b"verified")
        spec = {"revision": "v1", "files": {archive.name: inventory.measure(archive)},
                "sample": {"name": "subset", "files": [archive.name]}}
        metadata = self.root / "docs/datasets/speech/metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({"native": spec}))
        with patch.dict(samples.READERS, speech=lambda path: {"source": path}):
            result = samples.measure(self.root, self.root, "speech")
        self.assertEqual(result["source"], archive)

    def test_hash_exact_bytes_and_check_line_counts(self):
        (self.folder / "test.ids").write_bytes(b"1\r\n2\r\n")
        (self.folder / "test.groups").write_bytes(b"green\n")
        _, _, issues = self.audit()
        self.assertCountEqual(issues, ["profile mismatch: test.ids", "profile mismatch: test.groups",
                                      "count or uniqueness mismatch: test.groups"])

    def test_hash_blocks_preserve_binary_record_boundaries(self):
        size = 64 << 10
        for payload in (b"", b"\n", b"a\n\nb\r\n", b"a\rb\n", b"x" * (size + 1),
                        b"a\n" * size, b"x" * (size - 1) + b"\r\nlast",
                        b"x" * (size - 2) + b"\n\nlast\n"):
            with self.subTest(size=len(payload)):
                digest = hashlib.sha256()
                blocks = inventory.hashed_blocks(io.BytesIO(payload), digest)
                rows = [line for block in blocks for line in block]
                self.assertEqual(rows, [row.removesuffix(b"\n") for row in io.BytesIO(payload)])
                self.assertEqual(digest.digest(), hashlib.sha256(payload).digest())

    def test_missing_configured_drive_never_falls_back_to_checkout(self):
        (self.root / "data").mkdir()
        for invalid in ("", "relative", str(self.root / "missing")):
            with patch.dict(os.environ, TABRIVET_DATA_ROOT=invalid):
                with self.assertRaisesRegex(ValueError, "TABRIVET_DATA_ROOT"):
                    dataset_dir(self.root, None)
                self.assertEqual(dataset_dir(self.root, self.folder), self.folder.resolve())
        self.assertFalse((self.root / "missing").exists())
        with patch.dict(os.environ, TABRIVET_DATA_ROOT=str(self.root)):
            self.assertEqual(dataset_dir(self.root, None), self.root)
            self.assertEqual(dataset_dir(self.root, "@data/prepared"), self.root / "prepared")
            with self.assertRaises(ValueError):
                dataset_dir(self.root, "@data/..")
        with patch.dict(os.environ, clear=True):
            self.assertEqual(dataset_dir(self.root, None), self.root / "data")
