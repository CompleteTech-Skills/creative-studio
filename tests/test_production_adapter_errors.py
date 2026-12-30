"""Path-free failures at the OpenRaster and consumer boundaries."""
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

import production_adapter as adapter
from production_render import render_shot
from test_production_render import fixture_project


class AdapterPathErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="adapter-errors-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name).resolve()
        render_shot(fixture_project(cls.root/"project"), "first", cls.root/"render")
        adapter.export_editor_handoff(cls.root/"render", cls.root/"handoff", selected_frames=[0])

    def setUp(self):
        self.temp_case = tempfile.TemporaryDirectory(prefix="adapter-case-")
        self.addCleanup(self.temp_case.cleanup)
        self.root_case = Path(self.temp_case.name).resolve()
        self.render = Path(shutil.copytree(self.root/"render", self.root_case/"render"))
        self.handoff = Path(shutil.copytree(self.root/"handoff", self.root_case/"handoff"))

    def assert_safe_error(self, operation, *expected):
        try:
            operation()
        except ValueError as error:
            formatted = traceback.format_exc()
            links, pending, seen = [], [error], set()
            while pending:
                link = pending.pop()
                if link is None or id(link) in seen:
                    continue
                seen.add(id(link))
                links.append(link)
                pending.extend((link.__cause__, link.__context__))
            for text in [formatted, *(str(link) for link in links)]:
                self.assertNotIn(str(self.root_case), text)
            for text in expected:
                self.assertIn(text, str(error))
        else:
            self.fail("expected ValueError")

    def test_manifest_missing_nonregular_and_permission_denied(self):
        manifest = self.render/"render-manifest.json"
        saved = manifest.read_bytes()
        manifest.unlink()
        operation = lambda: adapter.export_openraster(self.render, 0, self.root_case/"out.ora")
        self.assert_safe_error(operation, "render-manifest.json", os.strerror(errno.ENOENT))
        manifest.mkdir()
        self.assert_safe_error(operation, "render-manifest.json", "not a regular file")
        manifest.rmdir()
        manifest.write_bytes(saved)
        original = os.open
        def denied(path, flags, *args, **kwargs):
            if Path(path) == manifest:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return original(path, flags, *args, **kwargs)
        with patch.object(os, "open", denied):
            self.assert_safe_error(operation, "render-manifest.json", os.strerror(errno.EACCES))

    def test_destination_permission_denied(self):
        target = self.root_case/"denied"/"out.ora"
        original = Path.mkdir
        def denied(path, *args, **kwargs):
            if path == target.parent:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return original(path, *args, **kwargs)
        with patch.object(Path, "mkdir", denied):
            self.assert_safe_error(lambda: adapter.export_openraster(self.render, 0, target),
                                   os.strerror(errno.EACCES))

    def test_missing_executable_and_timeout_reports_are_path_free(self):
        executable = str(self.root_case/"missing-krita")
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                if timeout:
                    failure = subprocess.TimeoutExpired([executable, str(self.handoff)], 1)
                    with patch.object(adapter.subprocess, "run", side_effect=failure):
                        report = adapter.exercise_krita(self.handoff, executable=executable, timeout=1)
                else:
                    report = adapter.exercise_krita(self.handoff, executable=executable)
                persisted = (self.handoff/"consumer-integration.json").read_text(encoding="utf-8")
                self.assertEqual(json.loads(persisted), report)
                self.assertEqual(report["application_integration"], "failed")
                self.assertEqual(report["timeline_integration"], "not-performed")
                self.assertTrue(report["reason"])
                self.assertNotIn(str(self.root_case), json.dumps(report))
                self.assertNotIn(str(self.root_case), persisted)
                if not timeout:
                    self.assertIn(os.strerror(errno.ENOENT), report["reason"])

    def test_successful_exports_with_unreadable_png(self):
        def run(command, **kwargs):
            if "--export-filename" in command:
                output = Path(command[-1])
                if output.suffix == ".png":
                    output.write_bytes(b"")
                else:
                    shutil.copyfile(command[1], output)
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable="krita")
        self.assertEqual(report["application_integration"], "failed")
        self.assertEqual(len(report["commands"]), 2)
        self.assertIn("PNG verification failed: unreadable PNG output", report["reason"])
        persisted = (self.handoff/"consumer-integration.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(persisted), report)
        self.assertNotIn(str(self.root_case), persisted)

    def test_temporary_cleanup_error_is_not_an_invocation_error(self):
        original_tempdir = tempfile.TemporaryDirectory
        class FailingCleanup(original_tempdir):
            def cleanup(self):
                super().cleanup()
                raise OSError(errno.EACCES, "private detail", str(self.name))

        def run(command, **kwargs):
            if "--export-filename" in command:
                output = Path(command[-1])
                if output.suffix == ".png":
                    shutil.copyfile(self.handoff/"animation"/"000000.png", output)
                else:
                    shutil.copyfile(command[1], output)
            return subprocess.CompletedProcess(command, 0, str(self.handoff), "")

        with patch.object(adapter.tempfile, "TemporaryDirectory", FailingCleanup), \
             patch.object(adapter.subprocess, "run", side_effect=run):
            report = adapter.exercise_krita(self.handoff, executable="krita")
        self.assertEqual(report["application_integration"], "failed")
        self.assertEqual(len(report["commands"]), 2)
        self.assertNotIn("version", report)
        self.assertEqual([item["diagnostics"] for item in report["commands"]], ["", ""])
        self.assertIn("temporary cleanup failed", report["reason"])
        persisted = (self.handoff/"consumer-integration.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(persisted), report)
        self.assertNotIn(str(self.root_case), persisted)


if __name__ == "__main__":
    unittest.main()
