"""Public result checks run offline using synthetic files only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.hanguard.verify_results import verify, verify_bundle


class VerifyResultsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.name = "20261025_paper_ready"
        self.bundle = self.root / "experiment_results" / self.name
        self.bundle.mkdir(parents=True)
        self.digest = hashlib.sha256(b"result").hexdigest()

    def write_manifest(self, files, **extra):
        (self.bundle / "manifest.json").write_text(
            json.dumps(dict(files=files, **extra)), encoding="utf-8")

    def test_list_uses_output_digest_without_reading_source(self):
        (self.bundle / "summary.csv").write_bytes(b"result")
        self.write_manifest([dict(path="summary.csv", sha256=self.digest,
                                  source="outputs/local.parquet", source_sha256="0" * 64)])
        self.assertTrue(verify_bundle(self.root, self.name)["valid"])

    def test_missing_changed_and_unlisted_files_are_distinct(self):
        self.write_manifest({"missing.csv": self.digest}, documents={"docs/paper.md": self.digest})
        (self.bundle / "extra.csv").touch()
        (self.root / "docs").mkdir()
        (self.root / "docs/paper.md").write_bytes(b"edited")
        report = verify(self.root)
        self.assertFalse(report["valid"])
        self.assertIn("error", report["bundles"]["20261022_clean_ablation"])
        result = report["bundles"][self.name]
        self.assertEqual(result["missing"], ["missing.csv"])
        self.assertEqual(result["mismatched"], ["docs/paper.md"])
        self.assertEqual(result["unlisted"], ["extra.csv"])

    def test_duplicate_unsafe_or_invalid_records_fail(self):
        item = dict(path="result.csv", sha256=self.digest)
        for files in ([item, item], {"../other": self.digest}, {"a": "invalid"}, {}):
            with self.subTest(files=files), self.assertRaises(ValueError):
                self.write_manifest(files)
                verify_bundle(self.root, self.name)

    def test_nested_manifest_must_match_outer_file_hashes(self):
        name = "20261025_paper_followups"
        self.bundle = self.bundle.rename(self.bundle.parent / name)
        (self.bundle / "external").mkdir()
        (self.bundle / "external/results.csv").write_bytes(b"result")
        self.write_manifest({"external/results.csv": self.digest})
        nested = self.bundle / "external/manifest.json"
        nested.write_text(json.dumps({"files": {"results.csv": self.digest}}), encoding="utf-8")
        self.assertTrue(verify_bundle(self.root, name)["valid"])
        nested.write_text(json.dumps({"files": {"results.csv": "0" * 64}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify_bundle(self.root, name)
