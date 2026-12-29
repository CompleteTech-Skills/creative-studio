"""Path-free invocation errors at the Krita handoff boundary."""
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

import production_adapter as adapter
from production_render import render_shot
from test_production_render import fixture_project


class KritaPathErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="krita-path-fixture-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        render_shot(fixture_project(root/"project"), "first", root/"render")
        adapter.export_editor_handoff(root/"render", root/"handoff", selected_frames=[0])
        cls.handoff_source = root/"handoff"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="distinctive-krita-parent-")
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name).resolve()
        self.handoff = Path(shutil.copytree(self.handoff_source, self.parent/"handoff"))
        self.executable = str(self.parent/"missing-krita")

    def assert_report_path_free(self, report):
        saved = (self.handoff/"consumer-integration.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(saved), report)
        self.assertNotIn(str(self.parent), json.dumps(report))
        self.assertNotIn(str(self.parent), saved)
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["consumer"], "Krita")
        self.assertEqual(report["timeline_integration"], "not-performed")

    def test_missing_executable_reports_system_reason_without_parent_path(self):
        report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertIn(os.strerror(errno.ENOENT), report["reason"])

    def test_permission_failure_is_path_free_and_preserves_status(self):
        failure = PermissionError(errno.EACCES, os.strerror(errno.EACCES), self.executable,
                                  None, str(self.parent/"other-path"))
        with patch.object(adapter.subprocess, "run", side_effect=failure):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assertIsNone(failure.__traceback__)
        self.assertNotIn(str(self.parent), "".join(traceback.format_exception(failure)))
        self.assertIsNone(failure.filename)
        self.assertIsNone(failure.filename2)
        self.assertEqual(failure.errno, errno.EACCES)
        self.assertEqual(failure.strerror, os.strerror(errno.EACCES))
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertIn(os.strerror(errno.EACCES), report["reason"])

    def test_later_invocation_failure_discards_previous_output(self):
        for failure_call in (1, 2):
            with self.subTest(failure_call=failure_call):
                failure = PermissionError(errno.EACCES, os.strerror(errno.EACCES), self.executable)
                def run(command, **kwargs):
                    if run.calls == failure_call:
                        raise failure
                    run.calls += 1
                    if "--export-filename" in command:
                        Path(command[-1]).touch()
                    return CompletedProcess(command, 0, stdout="", stderr=str(self.parent))
                run.calls = 0
                with patch.object(adapter.subprocess, "run", side_effect=run):
                    report = adapter.exercise_krita(self.handoff, executable=self.executable)
                self.assert_report_path_free(report)
                self.assertEqual(report["application_integration"], "failed")
                self.assertIn(os.strerror(errno.EACCES), report["reason"])
                self.assertNotIn("version", report)
                self.assertEqual(len(report["commands"]), failure_call - 1)
                for command in report["commands"]:
                    self.assertEqual(command["returncode"], 0)
                    self.assertEqual(command["diagnostics"], "")

    def test_unavailable_executable_keeps_existing_status(self):
        with patch.object(adapter.shutil, "which", return_value=None), patch.object(adapter.subprocess, "run") as run:
            report = adapter.exercise_krita(self.handoff, executable=None)
        run.assert_not_called()
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "not-performed")
        self.assertIn("unavailable", report["reason"])


if __name__ == "__main__":
    unittest.main()
