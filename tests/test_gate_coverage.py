"""Regression tests for the offline rig gate coverage audit."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "scripts" / "audit_rig_gate_coverage.py"


class RigGateCoverageAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        (self.root / "tests" / "optional").mkdir(parents=True)
        (self.root / ".github" / "workflows").mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def put(self, relative, content="# test module\n"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def gate_source(self, groups):
        self.put("scripts/test_rig_gate.py", "GROUPS = " + repr(groups) + "\n")

    def workflow(self, name, content):
        self.put(f".github/workflows/{name}", content)

    def run_audit(self):
        result = subprocess.run(
            [sys.executable, str(AUDIT), "--root", str(self.root)],
            cwd=REPO,
            text=True,
            capture_output=True,
            check=False,
        )
        try:
            report = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"audit did not emit JSON: {exc}; stdout={result.stdout!r}; stderr={result.stderr!r}")
        return result.returncode, report

    def test_detects_missing_renamed_and_unassigned_files_without_importing_tests(self):
        self.gate_source({"schema-math": ["test_rig_renamed.py", "test_rig_explodes.py"]})
        self.put("tests/test_rig_explodes.py", "raise RuntimeError('audit imported test module')\n")
        self.put("tests/test_rig_unlisted.py")
        code, report = self.run_audit()
        self.assertEqual(code, 1)
        self.assertIn("test_rig_renamed.py", report["missing_listed_files"])
        self.assertIn("test_rig_unlisted.py", report["unassigned_prefixed_tests"])
        self.assertNotIn("test_rig_explodes.py", report["unassigned_prefixed_tests"])

    def test_explicit_workflow_and_model3d_patterns_cover_tests_and_ambiguous_selection_is_separate(self):
        self.gate_source({"schema-math": []})
        for filename in ("test_model3d_mesh.py", "test_model3d_import.py", "test_rig_workflow_only.py"):
            self.put("tests/" + filename)
        self.put("tests/optional/test_rig_optional_workflow.py")
        self.workflow(
            "model3d-contracts.yml",
            "steps:\n  - run: python -m unittest discover -s tests -p 'test_model3d_*.py' -v\n",
        )
        self.workflow(
            "dedicated.yml",
            "steps:\n  - run: python -m unittest discover -s tests -p test_rig_workflow_only.py -v\n"
            "  - run: python -m unittest discover -s tests/optional -p test_rig_optional_workflow.py -v\n"
            "  - run: python -m unittest discover -s tests -p 'test_rig_*' -v\n"
            "  - run: python -m unittest discover -s tests -p=runtime_pattern -v\n",
        )
        code, report = self.run_audit()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["workflow_files"]["test_model3d_mesh.py"], ["model3d-contracts.yml"])
        self.assertEqual(report["workflow_files"]["test_model3d_import.py"], ["model3d-contracts.yml"])
        self.assertEqual(report["workflow_files"]["test_rig_workflow_only.py"], ["dedicated.yml"])
        # Optional tests are a separate inventory from top-level files.
        self.assertNotIn("test_rig_optional_workflow.py", report["workflow_files"])
        self.assertTrue(report["ambiguous_workflow_selections"])

    def test_reports_duplicate_entries_but_allows_compatibility_and_operations_archive_membership(self):
        self.gate_source(
            {
                "operations-archive": [
                    "test_receipt_paths.py",
                    "test_rig_operations.py",
                    "test_rig_operations.py",
                ],
            }
        )
        self.put("tests/test_receipt_paths.py")
        self.put("tests/test_rig_operations.py")
        code, report = self.run_audit()
        self.assertEqual(code, 1)
        self.assertEqual(report["duplicate_entries_within_gate"]["operations-archive"], ["test_rig_operations.py"])
        # This ordinary top-level file remains discovered by compatibility and may also
        # be intentionally named by operations-archive without an inter-gate duplicate.
        self.assertNotIn("test_receipt_paths.py", report["missing_listed_files"])
        self.assertNotIn("test_rig_operations.py", report["unassigned_prefixed_tests"])


if __name__ == "__main__":
    unittest.main()
