"""Read-only status reporting for Director projects."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "director_status.py"
V1 = REPO / "examples" / "director-contracts" / "project-fixture.json"
V2 = REPO / "examples" / "director-contracts" / "project-v2-fixture.json"
NAMES = ["planning", "assets", "scene", "motion", "rendering", "video",
         "native_editability", "visual_qa", "delivery"]


def invoke(project, *args):
    return subprocess.run([sys.executable, str(SCRIPT), str(project), *args],
                          cwd=REPO, capture_output=True, text=True)


def read_project(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_project(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


class DirectorStatusTests(unittest.TestCase):
    def status_json(self, path, *args):
        result = invoke(path, "--json", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def milestones(self, report):
        milestones = report["milestones"]
        if isinstance(milestones, dict):
            self.assertEqual(set(milestones), set(NAMES))
            return milestones
        self.assertEqual([item["name"] for item in milestones], NAMES)
        return {item["name"]: item for item in milestones}

    def test_both_documented_versions_report_nine_independent_milestones(self):
        for project in (V1, V2):
            with self.subTest(version=project.name):
                report = self.status_json(project, "--root", REPO)
                self.assertEqual(report["schema_version"], 1 if project == V1 else 2)
                self.assertEqual(report["project_id"], read_project(project)["id"])
                self.assertEqual(set(self.milestones(report)), set(NAMES))
                result = invoke(project, "--root", REPO)
                self.assertEqual(result.returncode, 0, result.stderr)
                for name in NAMES:
                    self.assertIn(name, result.stdout)

    def test_mixed_blocked_and_failed_statuses_keep_scope_authority_and_diagnostics(self):
        project = read_project(V2)
        project["milestones"][0].update(
            status="blocked", scope="layout only", authority="human",
            diagnostics=[{"code": "WAITING", "severity": "warning", "stage": "planning",
                          "entity_id": None, "field_path": "layout", "expected": "layout input",
                          "observed": None, "retryable": False,
                          "recommended_action": "Supply the layout input.", "evidence": []}],
            remaining_work=["Supply the layout input."])
        project["milestones"][1].update(
            status="failed", scope="asset import", authority="external",
            diagnostics=[{"code": "IMPORT", "severity": "error", "stage": "assets",
                          "entity_id": None, "field_path": "import", "expected": "valid import",
                          "observed": "Import did not validate.", "retryable": False,
                          "recommended_action": "Repair the import.", "evidence": []}],
            failure_reason="The native import failed.", remaining_work=["Repair the import."])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.json"
            write_project(path, project)
            milestones = self.milestones(self.status_json(path, "--root", REPO))
        self.assertEqual(milestones["planning"]["status"], "blocked")
        self.assertEqual(milestones["planning"]["scope"], "layout only")
        self.assertEqual(milestones["planning"]["authority"], "human")
        self.assertTrue(milestones["planning"]["remaining_work"])
        self.assertEqual(milestones["assets"]["status"], "failed")
        self.assertIn("native import failed", json.dumps(milestones["assets"]))
        self.assertIn("IMPORT", json.dumps(milestones["assets"]))

    def test_v1_absent_report_fields_remain_unknown(self):
        report = self.status_json(V1, "--root", REPO)
        planning = self.milestones(report)["planning"]
        self.assertIn("remaining_work", planning)
        self.assertIsNone(planning["remaining_work"])
        self.assertIn("failure_reason", planning)
        self.assertIsNone(planning["failure_reason"])
        self.assertIn("validation_results", planning)
        self.assertIsNone(planning["validation_results"])
        text_report = invoke(V1, "--root", REPO)
        self.assertEqual(text_report.returncode, 0, text_report.stderr)
        planning_text = text_report.stdout.split("\nassets:", 1)[0]
        self.assertIn("failure_reason: unknown", planning_text)
        self.assertIn("remaining_work: unknown", planning_text)

    def test_passed_claim_and_current_artifact_verification_are_separate(self):
        project = read_project(V2)
        artifact = project["brief"]
        project["milestones"][0].update(
            status="passed", scope="brief validation", authority="automated",
            evidence=[artifact], evidence_refs=[artifact], required_inputs=[artifact],
            artifact_refs=[artifact], remaining_work=[], failure_reason=None,
            validation_results=[{"check": "brief-bytes", "status": "passed",
                                 "evidence": [artifact], "diagnostics": []}])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / artifact["path"]
            target.parent.mkdir(parents=True)
            target.write_bytes((REPO / artifact["path"]).read_bytes())
            path = root / "project.json"
            write_project(path, project)
            before = self.milestones(self.status_json(path, "--root", root))["planning"]
            self.assertEqual(before["status"], "passed")
            self.assertTrue(before["evidence"])
            target.write_bytes(target.read_bytes() + b"changed")
            after = self.milestones(self.status_json(path, "--root", root))["planning"]
        self.assertEqual(after["status"], "passed", "file drift must not erase the recorded claim")
        self.assertFalse(after["evidence_verified"])
        self.assertIn(artifact["path"], json.dumps(after))

    def test_missing_receipt_is_locatable_and_does_not_change_claim(self):
        project = read_project(V2)
        artifact = project["brief"]
        project["milestones"][0].update(
            status="passed", evidence=[artifact], evidence_refs=[artifact],
            required_inputs=[artifact], artifact_refs=[artifact], remaining_work=[],
            failure_reason=None,
            validation_results=[{"check": "brief-bytes", "status": "passed",
                                 "evidence": [artifact], "diagnostics": []}])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "project.json"
            write_project(path, project)
            result = self.status_json(path, "--root", root)
        planning = self.milestones(result)["planning"]
        self.assertEqual(planning["status"], "passed")
        self.assertFalse(planning["evidence_verified"])
        self.assertIn(artifact["path"], json.dumps(planning))

    def test_json_and_text_output_are_deterministic_and_status_does_not_mutate_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.json"
            original = V2.read_bytes()
            path.write_bytes(original)
            first = invoke(path, "--json", "--root", REPO)
            second = invoke(path, "--json", "--root", REPO)
            text_first = invoke(path, "--root", REPO)
            text_second = invoke(path, "--root", REPO)
            self.assertEqual(first.returncode, 0)
            self.assertEqual(first.stdout, second.stdout)
            self.assertEqual(text_first.returncode, 0)
            self.assertEqual(text_first.stdout, text_second.stdout)
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_project_has_stable_nonzero_exit_and_safe_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            path.write_text("{}\n", encoding="utf-8")
            first = invoke(path)
            second = invoke(path)
        self.assertNotEqual(first.returncode, 0)
        self.assertEqual((first.returncode, first.stdout, first.stderr),
                         (second.returncode, second.stdout, second.stderr))
        self.assertTrue(first.stdout or first.stderr)
        self.assertNotIn(tmp, first.stdout + first.stderr)


if __name__ == "__main__":
    unittest.main()
