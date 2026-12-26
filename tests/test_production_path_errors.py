"""Bad production locations fail as typed errors that never show a local path."""
import argparse
import contextlib
import errno
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"tests"))
import hatch
import production
import production_adapter as adapter
import production_render as render
import production_workflow as workflow
from fixture_workflow import small_profile
from test_production_render import fixture_project


class ProductionPathErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shared = tempfile.TemporaryDirectory(prefix="hatch-path-errors-shared-")
        cls.addClassCleanup(shared.cleanup)
        home = Path(shared.name)
        bundle = fixture_project(home/"project")
        render.render_shot(bundle, "first", home/"render")
        adapter.export_editor_handoff(home/"render", home/"handoff", selected_frames=[0])
        cls.shared = home

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hatch-path-errors-")
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.private = self.home/"private-marker"
        self.private.mkdir()

    def copy(self, name):
        return Path(shutil.copytree(self.shared/name, self.private/name))

    def assert_path_free(self, operation, *expected):
        """Check the message, every chained error and the printed traceback."""
        try:
            operation()
        except ValueError as error:
            message, shown = str(error), traceback.format_exc()
            chain = []
            link = error.__cause__ or error.__context__
            while link is not None:
                chain.append(link)
                link = link.__cause__ or link.__context__
        else:
            self.fail("The operation must fail")
        self.assertFalse([link for link in chain if isinstance(link, (OSError, RuntimeError))])
        for text in (message, shown, *map(str, chain)):
            self.assertNotIn("private-marker", text)
            self.assertNotIn(self.home.name, text)
        for text in expected:
            self.assertIn(text, message)
        return message

    def entrypoints(self, path):
        """Every public reader, given the same bad location."""
        return ((render.file_hash, path), (adapter.read_openraster, path),
                (adapter.validate_handoff, path), (workflow.generation_status, path))

    def failing(self, method, name, failure):
        """Fail one Path method as the host would, for paths with this name."""
        original = getattr(Path, method)

        def fail(path, *args, **kwargs):
            if path.name == name:
                raise failure(path)
            return original(path, *args, **kwargs)
        return patch.object(Path, method, fail)

    @staticmethod
    def host_error(number):
        return lambda path: OSError(number, os.strerror(number), str(path))

    def acquisition(self):
        """A project with one bound acquisition; returns its root and run."""
        root = self.copy("project")
        run = root/"acquisition/a"
        run.parent.mkdir(parents=True)
        hatch.atomic(self.home/"profile.json", small_profile())
        hatch.prepare(run, argparse.Namespace(
            replace_inputs=False, fixture_mode=True, profile=str(self.home/"profile.json"),
            pet_name="Path fixture", pet_notes="Explicit synthetic acquisition.",
            reference=[str(next((root/"assets").glob("*.png")))], avoid=["glitter"],
            require=["preserve fixture proportions"], brand_source=[], style_preset="clay",
            style_notes="Synthetic controller gate."))
        character = next(iter(workflow._bundle(root)["characters"]))
        workflow.bind_generation_run(root, "a", run, [
            {"character": character, "dimension": "viewpoint", "value": "front"}])
        return root, run

    def test_missing_locations_are_typed_and_keep_the_reason(self):
        plain = self.private/"plain"
        plain.write_bytes(b"owner data")
        before = sorted(self.home.rglob("*"))
        for path in (self.private/"absent", self.private/"absent/deeper"):
            for operation, location in self.entrypoints(path):
                for value in (location, str(location)):
                    with self.subTest(operation=operation.__name__, path=path.name):
                        self.assert_path_free(lambda: operation(value), os.strerror(errno.ENOENT))
        for operation, location in self.entrypoints(plain/"child"):
            with self.subTest(operation=operation.__name__, path="below a file"):
                self.assert_path_free(lambda: operation(location))
        self.assertEqual(sorted(self.home.rglob("*")), before)

    def test_folders_in_place_of_files_and_the_reverse_are_rejected(self):
        plain = self.private/"plain"
        plain.write_bytes(b"owner data")
        for operation in (render.file_hash, adapter.read_openraster):
            with self.subTest(operation=operation.__name__):
                self.assert_path_free(lambda: operation(self.private), "not a regular file")
        for operation, name in ((adapter.validate_handoff, "handoff.json"),
                                (workflow.generation_status, "project.json")):
            with self.subTest(operation=operation.__name__):
                self.assert_path_free(lambda: operation(plain), name)
                (self.private/name).mkdir()
                self.assert_path_free(lambda: operation(self.private), name, "not a regular file")

    def test_unreadable_files_keep_the_reason(self):
        drawing = self.copy("handoff")/"drawings/frame-000000.ora"
        project = self.copy("project")
        cases = ((lambda: render.file_hash(drawing), "open", drawing.name),
                 (lambda: adapter.validate_handoff(drawing.parents[1]), "read_text", "handoff.json"),
                 (lambda: adapter.validate_handoff(drawing.parents[1]), "open", drawing.name),
                 (lambda: workflow.generation_status(project), "read_text", "project.json"))
        for number in (errno.EACCES, errno.EIO, errno.EMFILE):
            for operation, method, name in cases:
                with self.subTest(number=number, name=name, method=method), \
                        self.failing(method, name, self.host_error(number)):
                    self.assert_path_free(operation, os.strerror(number))
            for operation, location in self.entrypoints(drawing):
                with self.subTest(number=number, operation=operation.__name__), \
                        patch.object(Path, "stat", side_effect=self.host_error(number)(drawing)):
                    self.assert_path_free(lambda: operation(location), os.strerror(number))
            with patch("production_adapter.zipfile.ZipFile", side_effect=self.host_error(number)(drawing)):
                self.assert_path_free(lambda: adapter.read_openraster(drawing), os.strerror(number))

    def test_files_that_disappear_after_the_check_are_typed(self):
        original = render.require_regular_file

        def vanish(path, label):
            original(path, label)
            Path(path).unlink()
        drawing = self.copy("handoff")/"drawings/frame-000000.ora"
        with patch.object(render, "require_regular_file", vanish):
            self.assert_path_free(lambda: render.file_hash(drawing), os.strerror(errno.ENOENT))
        drawing = shutil.copyfile(self.shared/"handoff/drawings/frame-000000.ora", self.private/"copy.ora")
        with patch.object(adapter, "require_regular_file", vanish):
            self.assert_path_free(lambda: adapter.read_openraster(drawing), os.strerror(errno.ENOENT))
            self.assert_path_free(lambda: adapter.validate_handoff(self.private/"handoff"), os.strerror(errno.ENOENT))
        project = self.copy("project")
        with patch.object(workflow, "require_regular_file", vanish):
            self.assert_path_free(lambda: workflow.generation_status(project), os.strerror(errno.ENOENT))

    def test_symlink_loops_reported_as_runtime_errors_are_typed(self):
        # Python before 3.13 reports a loop this way; other runtime errors stay visible.
        project = self.copy("project")
        loop = RuntimeError("Symlink loop from " + repr(str(project)))
        for operation in (adapter.validate_handoff, workflow.generation_status):
            with self.subTest(operation=operation.__name__), patch.object(Path, "resolve", side_effect=loop):
                self.assert_path_free(lambda: operation(project), os.strerror(errno.ELOOP))
            with patch.object(Path, "resolve", side_effect=RuntimeError("defect")), \
                    self.assertRaisesRegex(RuntimeError, "defect"):
                operation(project)

    def test_undecodable_raster_is_typed(self):
        source, damaged = self.shared/"handoff/drawings/frame-000000.ora", self.private/"damaged.ora"
        with zipfile.ZipFile(source) as archive, zipfile.ZipFile(damaged, "w") as output:
            for info in archive.infolist():
                output.writestr(info, b"not an image" if info.filename.startswith("data/") else archive.read(info))
        self.assert_path_free(lambda: adapter.read_openraster(damaged), "UnidentifiedImageError")

    def test_damaged_project_manifests_name_only_their_portable_path(self):
        project = self.copy("project")
        original = (project/"project.json").read_bytes()
        for data in (b"{", b"\xff", b'{"x":1e999}', b"[" * 100 + b"]" * 100):
            (project/"project.json").write_bytes(data)
            with self.subTest(data=data[:12]):
                self.assert_path_free(lambda: workflow.generation_status(project), "project.json")
        with patch("production_contracts.MAX_MANIFEST_BYTES", 4):
            self.assert_path_free(lambda: workflow.generation_status(project), "manifest exceeds", "project.json")
        (project/"project.json").write_bytes(original)
        cast = json.loads(original)["cast"]["path"]
        (project/cast).write_bytes(b"{")
        self.assert_path_free(lambda: workflow.generation_status(project), cast)

    def test_acquisition_failures_are_typed_and_keep_the_reason(self):
        root, run = self.acquisition()
        self.assertEqual(workflow.generation_status(root)["calls_used"], 0)
        with patch("hatch.reconcile", side_effect=self.host_error(errno.ENOSPC)(run)):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOSPC))
        with self.failing("open", ".a.hatch.lock", self.host_error(errno.EACCES)):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.EACCES))
        with self.failing("read_text", workflow.WORKFLOW_FILE, self.host_error(errno.EACCES)):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.EACCES))
        for name in ("pet_request.json", "imagegen-jobs.json"):
            (run/name).unlink()
            with self.subTest(name=name):
                self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))
        shutil.rmtree(run)
        self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))

    def test_failed_cleanup_does_not_hide_the_first_failure(self):
        root, run = self.acquisition()
        full, denied = self.host_error(errno.ENOSPC), self.host_error(errno.EACCES)

        def save(run, data):
            with patch("hatch.os.replace", side_effect=full(run)), \
                    patch.object(Path, "unlink", side_effect=denied(run)):
                hatch.save(run, data)
        with patch("hatch.reconcile", save):
            message = self.assert_path_free(lambda: workflow.generation_status(root))
        self.assertTrue(message.endswith(": " + os.strerror(errno.ENOSPC) + "; then " + os.strerror(errno.EACCES)))

        @contextlib.contextmanager
        def ownership(run):
            try:
                yield
            finally:
                raise denied(run)
        with patch("hatch.ownership", ownership), patch("hatch.reconcile", side_effect=ValueError("inputs changed")):
            message = self.assert_path_free(lambda: workflow.generation_status(root))
        self.assertEqual(message, "inputs changed: " + os.strerror(errno.EACCES))

        class Stream(io.BytesIO):
            def read(self, size=-1):
                raise full("private-marker")

            def close(self):
                super().close()
                raise denied("private-marker")
        project = root/"project.json"
        with patch.object(Path, "open", return_value=Stream()):
            message = self.assert_path_free(lambda: render.file_hash(project))
        self.assertEqual(message, "file cannot be read: " + os.strerror(errno.ENOSPC)
                         + "; then " + os.strerror(errno.EACCES))

    def test_network_share_names_are_not_shown(self):
        # The last part of a share can be its server, so no part of it may appear.
        share = "\\\\private-marker\\private-marker"
        failures = (OSError(share), OSError("cannot open " + share), OSError("//private-marker"),
                    PermissionError(errno.EACCES, os.strerror(errno.EACCES), share))
        for failure in failures:
            for operation, location in self.entrypoints(self.private):
                with self.subTest(failure=repr(failure), operation=operation.__name__), \
                        patch.object(Path, "stat", side_effect=failure):
                    self.assert_path_free(lambda: operation(location))

    def test_validated_bundle_does_not_hide_a_missing_project(self):
        project = self.copy("project")
        bundle = workflow._bundle(project)
        self.assertEqual(workflow.generation_status(project, project=bundle)["calls_used"], 0)
        shutil.rmtree(project)
        self.assert_path_free(lambda: workflow.generation_status(project, project=bundle), "project.json")

    def test_unrelated_errors_and_their_causes_are_unchanged(self):
        source = self.private/"wrapper.ora"
        source.write_bytes(b"not a ZIP")
        with self.assertRaisesRegex(ValueError, "invalid OpenRaster ZIP wrapper$") as raised:
            adapter.read_openraster(source)
        self.assertIsInstance(raised.exception.__cause__, zipfile.BadZipFile)
        try:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), "earlier")
        except FileNotFoundError as earlier:
            with self.assertRaises(ValueError) as raised:
                render.file_hash(self.private)
            self.assertEqual(str(raised.exception), "file cannot be read: not a regular file")
            self.assertIs(raised.exception.__context__, earlier)
        with self.assertRaises(TypeError):
            render.file_hash(None)

    def test_generation_status_command_reports_no_local_path(self):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = production.main(["generation-status", "--project", str(self.private)])
        self.assertEqual((status, output.getvalue()), (2, ""))
        self.assertEqual(json.loads(errors.getvalue())["error"],
                         "project.json cannot be read: " + os.strerror(errno.ENOENT))

    # Public delivery treats unexpected skips as failures, so define these
    # controls only where the host can create links and named pipes.
    if os.name == "posix":
        def test_self_referencing_links_are_typed(self):
            loop = self.private/"loop"
            loop.symlink_to(loop)
            for path in (loop, loop/"child"):
                for operation, location in self.entrypoints(path):
                    with self.subTest(operation=operation.__name__, path=path.name):
                        self.assert_path_free(lambda: operation(location))
            for name in ("handoff.json", "project.json"):
                (self.private/name).symlink_to(self.private/name)
            self.assert_path_free(lambda: adapter.validate_handoff(self.private), "handoff.json")
            self.assert_path_free(lambda: workflow.generation_status(self.private), "project.json")

        def test_named_pipes_are_refused_without_waiting(self):
            for name in ("pipe", "handoff.json", "project.json"):
                os.mkfifo(self.private/name)
            for operation, location in ((render.file_hash, self.private/"pipe"),
                                        (adapter.read_openraster, self.private/"pipe"),
                                        (adapter.validate_handoff, self.private),
                                        (workflow.generation_status, self.private)):
                with self.subTest(operation=operation.__name__):
                    self.assert_path_free(lambda: operation(location), "not a regular file")

        def test_links_to_regular_files_still_work(self):
            drawing, link = self.shared/"handoff/drawings/frame-000000.ora", self.private/"link.ora"
            link.symlink_to(drawing)
            self.assertEqual(render.file_hash(link), render.file_hash(drawing))
            adapter.read_openraster(link)[0].close()


if __name__ == "__main__":
    unittest.main()
