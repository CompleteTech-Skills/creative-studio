"""Check the provenance of the retained #1158 evidence copies."""

import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = "tests/results/"
RECEIPT = RESULTS + "local-path-scrub-20261225/receipt.json"


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def record(path):
    return json.loads(read(path))


class EvidenceScrub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        receipt = record(RECEIPT)
        cls.changes = {item["path"]: item for item in receipt["changed_files"]}
        cls.history = receipt["records_with_earlier_checksums"]

    def test_retained_evidence_matches_receipt(self):
        for path, entry in self.changes.items():
            if path.startswith(RESULTS):
                with self.subTest(path=path):
                    data = (ROOT / path).read_bytes()
                    self.assertEqual(entry["after"], {
                        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    })

    def test_scene_review_and_relocation_keep_original_digest(self):
        folder = RESULTS + "scene3d-service-20261024/final-integration-823/"
        review = folder + "astra-verification.json"
        self.assertNotIn(review, self.changes)
        stored = record(folder + "receipt.json")["stored_evidence"]
        self.assertEqual(stored["astra-verification.json"]["sha256"],
                         hashlib.sha256((ROOT / review).read_bytes()).hexdigest())
        moves = record(folder + "independent/native-evidence-relocation.json")["files"]
        move = next(m for m in moves if m["relocated"].endswith("/blender.json"))
        entry = self.changes[move["relocated"]]
        self.assertIn(move["relocated"], self.history["files"][review])
        current = stored[move["original"].removeprefix(folder)]
        self.assertEqual(record(review)["evidence_sha256"][current["original_path"]], entry["before"]["sha256"])
        self.assertEqual(move["original_evidence"], current["original_evidence"])
        self.assertEqual(move["original_evidence"]["sha256"], entry["before"]["sha256"])
        self.assertEqual(move["sha256"], entry["after"]["sha256"])
        self.assertIn(RECEIPT, move["path_scrub"])
        self.assertEqual(current["sha256"], entry["after"]["sha256"])
        self.assertEqual(current["bytes"], entry["after"]["bytes"])

    def test_preservation_summaries(self):
        folder = RESULTS + "asset-library-baseline-20261022/"
        index = record(folder + "evidence-index.json")["preservation"]
        self.assertEqual(index["indexed_total_bytes"], sum(f["bytes"] for f in index["files"]))
        self.assertFalse(index["raw_reports_and_logs_preserved_byte_for_byte"])
        self.assertIn(RECEIPT, index["path_scrub"])
        for item in index["files"]:
            path = folder + item["retained_relative_path"]
            self.assertEqual(item["preserved_byte_for_byte"], path not in self.changes)
        self.assertIn("cache paths redacted", read("references/asset-library-audit.md"))
        physics = RESULTS + "physics-backends-20261024/"
        archive = record(physics + "historical-index.json")
        self.assertFalse(archive["original_bytes_unchanged"])
        self.assertIn(RECEIPT, archive["path_scrub"])
        self.assertIn("local-path-scrub-20261225/receipt.json", read(physics + "README.md"))

    def test_windows_artifacts_and_older_audit(self):
        folder = RESULTS + "continuity-contracts/windows-constructor-close/"
        verification = record(folder + "verification.json")
        self.assertFalse(verification["native_failure"]["logs_original_bytes"])
        self.assertIn(RECEIPT, verification["native_failure"]["path_scrub"])
        note = read(folder + "README.md")
        self.assertIn("2026-12-25", note)
        self.assertIn("local-path-scrub-20261225/receipt.json", note)
        for name in ("native-windows-report.json", "native-windows-tests.log"):
            self.assertIn(name, note)
            self.assertEqual(verification["evidence"][name]["sha256"], self.changes[folder + name]["after"]["sha256"])
        self.assertNotIn(RECEIPT, self.history["files"])
        report = folder + "native-windows-report.json"
        audit = "references/asset-library-audit.md"
        digest = record(report)["checkout_files_sha256"][audit]
        self.assertNotEqual(digest, self.changes[audit]["before"]["sha256"])
        self.assertEqual(self.history["older_than_base"][report][audit], digest)

    def test_media_receipts_at_tested_merge(self):
        folder = RESULTS + "media-core-release-20261114/"
        inventory = record(folder + "integration.json")
        claim = record(folder + "receipt.json")["preservation"]["legacy_evidence"]
        for note in (claim, read(folder + "README.md")):
            self.assertIn(inventory["candidate"][:8], note)
            self.assertIn("2026-12-25", note)
            self.assertIn("local-path-scrub-20261225/receipt.json", note)
        for path in self.history["files"][folder + "integration.json"]:
            self.assertEqual(inventory["files"][path]["sha256"], self.changes[path]["before"]["sha256"])

    def test_ci_report_hashes_describe_retained_copies(self):
        ci = record(RESULTS + "public-delivery-ci.json")
        self.assertIn(RECEIPT, ci["path_scrub"])
        self.assertIn("before", ci["path_scrub"])
        for job in ci["platforms"]:
            if job["platform"] in ("linux", "macos"):
                self.assertIn(job["report"], ci["path_scrub"])
                self.assertEqual(job["report_sha256"], self.changes[RESULTS + job["report"]]["after"]["sha256"])
