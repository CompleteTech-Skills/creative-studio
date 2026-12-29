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
from subprocess import CompletedProcess, TimeoutExpired

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

import production_adapter as adapter
from production_render import render_shot
from test_production_render import fixture_project


class FailingCleanup(tempfile.TemporaryDirectory):
    def cleanup(self):
        super().cleanup()
        raise PermissionError(errno.EACCES, "denied", self.name)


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
        self.assertNotIn(self.parent.name, json.dumps(report))
        self.assertNotIn(self.parent.name, saved)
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
        self.assertNotIn(self.parent.name, "".join(traceback.format_exception(failure)))
        self.assertIsNone(failure.filename)
        self.assertIsNone(failure.filename2)
        self.assertEqual(failure.errno, errno.EACCES)
        self.assertEqual(failure.strerror, os.strerror(errno.EACCES))
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertIn(os.strerror(errno.EACCES), report["reason"])

    def assert_detached(self, failure):
        self.assertNotIn(self.parent.name, "".join(traceback.format_exception(failure)))
        self.assertIsNone(failure.__traceback__)
        self.assertIsNone(failure.__context__)
        self.assertIsNone(failure.__cause__)

    def test_permission_failure_detaches_active_caller_error(self):
        failure = PermissionError(errno.EACCES, "denied", self.executable)
        try:
            raise FileNotFoundError(errno.ENOENT, "missing", str(self.parent/"caller"))
        except FileNotFoundError as caller:
            with patch.object(adapter.subprocess, "run", side_effect=failure):
                report = adapter.exercise_krita(self.handoff, executable=self.executable)
            self.assertEqual(caller.filename, str(self.parent/"caller"))
        self.assert_detached(failure)
        self.assert_report_path_free(report)

    def test_permission_failure_detaches_explicit_cause(self):
        failure = PermissionError(errno.EACCES, "denied", self.executable)
        cause = FileNotFoundError(errno.ENOENT, "missing", str(self.parent/"cause"))

        def run(*args, **kwargs):
            raise failure from cause

        with patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_detached(failure)
        self.assert_report_path_free(report)

    def test_permission_failure_discards_path_in_exception_note(self):
        failure = PermissionError(errno.EACCES, "denied", self.executable)
        failure.add_note(self.executable)
        with patch.object(adapter.subprocess, "run", side_effect=failure):
            adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_detached(failure)

    def test_timeout_after_png_discards_command_and_process_output(self):
        failure = TimeoutExpired([self.executable], 1, output=b"private", stderr=b"private")

        def run(command, **kwargs):
            if "--export-filename" in command:
                output = Path(command[-1])
                if output.suffix == ".ora":
                    raise failure
                output.touch()
            return CompletedProcess(command, 0, stdout=self.executable, stderr="")

        with patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertEqual(report["reason"], "Krita invocation timed out.")
        self.assertNotIn("version", report)
        self.assertEqual(report["commands"][0]["diagnostics"], "")
        self.assert_detached(failure)
        self.assertIsNone(failure.output)
        self.assertIsNone(failure.stderr)
        self.assertNotIn(self.parent.name, repr(failure.args))

    def test_timeout_before_cleanup_failure_keeps_both_reasons(self):
        failure = TimeoutExpired([self.executable], 1, output=b"private", stderr=b"private")

        def run(command, **kwargs):
            if "--export-filename" in command:
                output = Path(command[-1])
                if output.suffix == ".ora":
                    raise failure
                output.touch()
            return CompletedProcess(command, 0, str(self.handoff), "")

        with patch.object(adapter.tempfile, "TemporaryDirectory", FailingCleanup), \
             patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertIn("Krita invocation timed out.", report["reason"])
        self.assertIn("temporary cleanup failed: " + os.strerror(errno.EACCES), report["reason"])
        self.assertEqual(report["commands"][0]["diagnostics"], "")
        self.assert_detached(failure)
        self.assertEqual(failure.cmd, ["krita"])
        self.assertIsNone(failure.output)
        self.assertIsNone(failure.stderr)

    def test_decode_failure_after_png_discards_previous_and_invalid_output(self):
        data = b"\xff" + os.fsencode(self.executable)
        failure = UnicodeDecodeError("utf-8", data, 0, 1, "invalid start byte")

        def run(command, **kwargs):
            if "--export-filename" in command:
                output = Path(command[-1])
                if output.suffix == ".ora":
                    raise failure
                output.touch()
            return CompletedProcess(command, 0, "", self.executable)

        with patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertIn("could not decode", report["reason"])
        self.assertNotIn("version", report)
        self.assertEqual(report["commands"][0]["diagnostics"], "")
        self.assert_detached(failure)
        self.assertNotIn(self.parent.name, repr(failure.args))
        self.assertNotIn(os.fsencode(self.parent.name), failure.object)

    def test_argument_encoding_failure_discards_path(self):
        failure = UnicodeEncodeError("ascii", self.executable, 0, 1, "invalid character")
        with patch.object(adapter.subprocess, "run", side_effect=failure):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertIn("could not encode", report["reason"])
        self.assert_detached(failure)
        self.assertNotIn(self.parent.name, repr(failure.args))
        self.assertEqual(failure.object, "")

    def test_failed_export_and_cleanup_keep_both_reasons(self):
        with patch.object(adapter.tempfile, "TemporaryDirectory", FailingCleanup), \
             patch.object(adapter.subprocess, "run", return_value=CompletedProcess(
                 ["krita"], 1, "", self.executable)):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertIn("could not import and export", report["reason"])
        self.assertIn("temporary cleanup failed", report["reason"])

    def test_failed_export_discards_process_output(self):
        with patch.object(adapter.subprocess, "run", return_value=CompletedProcess(
                ["krita"], 1, "", self.executable)):
            report = adapter.exercise_krita(self.handoff, executable=self.executable)
        self.assert_report_path_free(report)
        self.assertEqual(report["application_integration"], "failed")
        self.assertEqual(report["commands"][0]["returncode"], 1)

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
