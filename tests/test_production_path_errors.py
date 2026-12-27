"""Bad production locations fail as typed errors that never show a local path."""
import argparse
import builtins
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
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"tests"))
import asset_library
import hatch
import production
import production_adapter as adapter
import production_audio_dsp as audio
import production_render as render
import production_workflow as workflow
import rig_errors
from director_budget import BudgetLedger, METRICS, bind_native_budget
from fixture_workflow import small_profile
from rig_errors import RigError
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
        self.home = Path(temporary.name).resolve()
        self.private = self.home/"private-marker"
        self.private.mkdir()

    def copy(self, name):
        return Path(shutil.copytree(self.shared/name, self.private/name))

    def assert_path_free(self, operation, *expected, rig_code=None):
        """Check the message, every chained error and the printed traceback."""
        try:
            operation()
        except ValueError as error:
            message, shown = str(error), traceback.format_exc()
            chain = []
            pending = [error]
            seen = set()
            while pending:
                link = pending.pop()
                if link is None or id(link) in seen:
                    continue
                seen.add(id(link))
                chain.append(link)
                pending.extend((link.__context__, link.__cause__))
        else:
            self.fail("The operation must fail")
        self.assertFalse([link for link in chain if isinstance(link, (OSError, RuntimeError))])
        reports = [str(link.report) for link in chain if isinstance(link, RigError)]
        for text in (shown, *map(str, chain), *reports):
            self.assertNotIn("private-marker", text)
            self.assertNotIn(self.home.name, text)
        if rig_code is not None:
            self.assertIsInstance(chain[0], RigError)
            self.assertEqual(chain[0].report["code"], rig_code)
            self.assertEqual(chain[0].report["message"], message)
            self.assertIsNone(chain[0].report["asset"])
            if rig_code.startswith("AUDIO_"):
                self.assertIsNone(chain[0].__cause__)
                self.assertIsNone(chain[0].__context__)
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

    def failing_file_open(self, name, failure):
        original = os.open

        def fail(path, flags, *args, **kwargs):
            if Path(path).name == name:
                raise failure(path)
            return original(path, flags, *args, **kwargs)
        return patch.object(os, "open", fail)

    def acquisition(self):
        """A project with one bound acquisition; returns its root and run."""
        root = self.copy("project")
        project = hatch.read(root/"project.json")
        project["limits"]["max_generation_calls"] = 1
        hatch.atomic(root/"project.json", project)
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
        cases = ((lambda: render.file_hash(drawing), drawing.name),
                 (lambda: adapter.validate_handoff(drawing.parents[1]), "handoff.json"),
                 (lambda: adapter.validate_handoff(drawing.parents[1]), drawing.name),
                 (lambda: workflow.generation_status(project), "project.json"))
        for number in (errno.EACCES, errno.EIO, errno.EMFILE):
            for operation, name in cases:
                with self.subTest(number=number, name=name), \
                        self.failing_file_open(name, self.host_error(number)):
                    self.assert_path_free(operation, os.strerror(number))
            for operation, location in self.entrypoints(drawing):
                if operation is workflow.generation_status:
                    location = project
                with self.subTest(number=number, operation=operation.__name__), \
                        patch.object(Path, "stat", side_effect=self.host_error(number)(drawing)):
                    self.assert_path_free(lambda: operation(location), os.strerror(number))
            with patch("production_adapter.zipfile.ZipFile", side_effect=self.host_error(number)(drawing)):
                self.assert_path_free(lambda: adapter.read_openraster(drawing), os.strerror(number))

    def test_files_that_disappear_after_the_check_are_typed(self):
        def vanish(path):
            Path(path).unlink()
            return self.host_error(errno.ENOENT)(path)

        drawing = self.copy("handoff")/"drawings/frame-000000.ora"
        with self.failing_file_open(drawing.name, vanish):
            self.assert_path_free(lambda: render.file_hash(drawing), os.strerror(errno.ENOENT))
        drawing = self.private/"copy.ora"
        shutil.copyfile(self.shared/"handoff/drawings/frame-000000.ora", drawing)
        with self.failing_file_open(drawing.name, vanish):
            self.assert_path_free(lambda: adapter.read_openraster(drawing), os.strerror(errno.ENOENT))
        with self.failing_file_open("handoff.json", vanish):
            self.assert_path_free(lambda: adapter.validate_handoff(self.private/"handoff"), os.strerror(errno.ENOENT))
        project = self.copy("project")
        with self.failing_file_open("project.json", vanish):
            self.assert_path_free(lambda: workflow.generation_status(project), os.strerror(errno.ENOENT))

    def test_handoff_directory_scan_failures_keep_the_reason(self):
        handoff = self.copy("handoff")
        animation = handoff/"animation"
        original = os.scandir
        for directory, number in ((handoff, errno.EIO), (animation, errno.EACCES)):
            def scan(path):
                if Path(path) == directory:
                    raise self.host_error(number)(path)
                return original(path)

            with self.subTest(directory=directory.name), patch.object(os, "scandir", scan):
                self.assert_path_free(lambda: adapter.validate_handoff(handoff), os.strerror(number))
        self.assertTrue(adapter.validate_handoff(handoff)["ok"])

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

    def test_zip_end_record_seek_failure_keeps_the_system_reason(self):
        drawing = self.copy("handoff")/"drawings/frame-000000.ora"
        original_open = os.fdopen
        seek_attempts = []
        failure = self.host_error(errno.EIO)(drawing)

        class UnreadableEndRecord(contextlib.AbstractContextManager):
            def __init__(self, stream):
                self.stream = stream

            def __getattr__(self, name):
                return getattr(self.stream, name)

            def seek(self, offset, whence=os.SEEK_SET):
                if offset == -22 and whence == os.SEEK_END:
                    seek_attempts.append(offset)
                    raise failure
                return self.stream.seek(offset, whence)

            def __exit__(self, *exc):
                self.stream.close()

        def fault_fdopen(descriptor, *args, **kwargs):
            return UnreadableEndRecord(original_open(descriptor, *args, **kwargs))

        # Patch the underlying stream used by both path- and descriptor-based
        # ZIP readers, and let the real parser attempt to read the archive.
        original_io_open = io.open

        def fault_io_open(file, *args, **kwargs):
            stream = original_io_open(file, *args, **kwargs)
            return UnreadableEndRecord(stream) if file == drawing or file == str(drawing) else stream

        with patch.object(os, "fdopen", fault_fdopen), patch.object(io, "open", fault_io_open):
            message = self.assert_path_free(lambda: adapter.read_openraster(drawing), os.strerror(errno.EIO))
        self.assertEqual(seek_attempts, [-22])
        self.assertNotIn("invalid OpenRaster ZIP wrapper", message)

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
        with self.failing_file_open(workflow.WORKFLOW_FILE, self.host_error(errno.EACCES)):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.EACCES))
        for name in ("pet_request.json", "imagegen-jobs.json"):
            (run/name).unlink()
            with self.subTest(name=name):
                self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))
        shutil.rmtree(run)
        self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))

    def test_empty_budget_owner_hides_native_asset_path(self):
        root, run = self.acquisition()
        limits = {key: int(key == "provider_calls") for key in METRICS}
        ledger = BudgetLedger.create(root/"ledger", limits, provider_limits={"imagegen": limits})
        bind_native_budget(run, ledger.root, owner_root=root, provider="imagegen",
                           estimate=limits, retry_allowance=0, evidence=[])
        (root/"director-budget-owner.json").write_bytes(b"")
        self.assert_path_free(lambda: workflow.generation_status(root), "bounded regular file",
                              rig_code="DIRECTOR_BUDGET_STORAGE")

    def test_budgeted_status_uses_the_genesis_from_the_validated_ledger_scan(self):
        root, run = self.acquisition()
        limits = {key: int(key == "provider_calls") for key in METRICS}
        ledger = BudgetLedger.create(root/"ledger", limits, provider_limits={"imagegen": limits})
        bind_native_budget(run, ledger.root, owner_root=root, provider="imagegen",
                           estimate=limits, retry_allowance=0, evidence=[])

        expected = workflow.generation_status(root, reconcile=False)
        glob = Path.glob

        def hide_scan_failure(path, pattern):
            # Recursive and wildcard glob can hide permission errors as an empty scan.
            return iter(()) if path == ledger.root else glob(path, pattern)

        with patch.object(Path, "glob", hide_scan_failure):
            self.assertEqual(workflow.generation_status(root, reconcile=False), expected)
        with self.failing("iterdir", ledger.root.name, self.host_error(errno.EACCES)):
            self.assert_path_free(lambda: workflow.generation_status(root, reconcile=False),
                                  os.strerror(errno.EACCES), rig_code="DIRECTOR_BUDGET_STORAGE")

    def test_budget_cannot_skip_invalid_workflow_on_recheck(self):
        root, run = self.acquisition()
        limits = {key: int(key == "provider_calls") for key in METRICS}
        ledger = BudgetLedger.create(root/"ledger", limits, provider_limits={"imagegen": limits})
        bind_native_budget(run, ledger.root, owner_root=root, provider="imagegen",
                           estimate=limits, retry_allowance=0, evidence=[])
        bound_runs = workflow._bound_runs

        def replace_state(path, state):
            target = path/workflow.WORKFLOW_FILE
            target.unlink()
            target.mkdir()
            return bound_runs(path, state)

        with patch.object(workflow, "_bound_runs", replace_state), patch("hatch.reconcile") as reconcile:
            self.assert_path_free(lambda: workflow.generation_status(root), "regular file")
            reconcile.assert_not_called()

    def test_budget_replay_lock_failure_keeps_rig_diagnostic(self):
        root, run = self.acquisition()
        limits = {key: int(key == "provider_calls") for key in METRICS}
        ledger = BudgetLedger.create(root/"ledger", limits, provider_limits={"imagegen": limits})
        evidence = self.private/"usage.json"
        evidence.write_text('{"fixture": true}', encoding="utf-8")
        bind_native_budget(run, ledger.root, owner_root=root, provider="imagegen",
                           estimate=limits, retry_allowance=0, evidence=[])
        token = workflow.claim_generation(root, "a", "base")["token"]
        observation = dict(id="known-failure", outcome="failed", usage=limits,
                           evidence=[ledger.retain_evidence(evidence)],
                           measurement_source="Synthetic usage", resolves=[])
        with patch.object(BudgetLedger, "settle", side_effect=RuntimeError("interrupted settlement")):
            with self.assertRaisesRegex(RuntimeError, "interrupted settlement"):
                workflow.fail_generation(root, "a", "base", token, "Synthetic failure",
                                         budget_usage=observation)
        before = ledger.snapshot()

        settle = BudgetLedger.settle
        crt = SimpleNamespace(LK_NBLCK=2, locking=Mock(side_effect=self.host_error(errno.EIO)(ledger.root)))
        windows_os = Mock(wraps=os)
        windows_os.name = "nt"

        def settle_with_windows_lock_failure(ledger, *args, **kwargs):
            # Only the ledger settlement uses the simulated Windows lock.
            with patch.object(rig_errors, "os", windows_os), patch.dict(sys.modules, msvcrt=crt):
                return settle(ledger, *args, **kwargs)

        def status():
            try:
                workflow.generation_status(root)
            except RigError as error:
                self.assertEqual(error.report, expected.report)
                self.assertIsNone(error.__cause__)
                self.assertIsNone(error.__context__)
                raise

        reason = os.strerror(errno.EIO)
        message = "Another writer owns this rig: " + reason
        expected = RigError("RIG_BUSY", message, retryable=True)
        with patch.object(BudgetLedger, "settle", settle_with_windows_lock_failure):
            self.assertEqual(self.assert_path_free(status, reason), message)
            self.assertEqual(self.cli_error(root), message)
        self.assertEqual(crt.locking.call_count, 2)
        self.assertEqual(ledger.snapshot(), before)
        workflow.generation_status(root)
        first_replay = ledger.snapshot()
        workflow.generation_status(root)
        self.assertEqual(first_replay["state"]["revision"], before["state"]["revision"] + 1)
        self.assertEqual(ledger.snapshot(), first_replay)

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

        def reconcile(run, data):
            try:
                raise self.host_error(errno.EIO)(run)
            except OSError as error:
                raise RigError("RIG_BUSY", "Another writer owns this rig.", retryable=True) from error

        with patch("hatch.ownership", ownership), patch("hatch.reconcile", reconcile):
            with self.assertRaises(RigError) as raised:
                workflow.generation_status(root)
        error = raised.exception
        self.assertEqual(str(error), "Another writer owns this rig: " + os.strerror(errno.EIO)
                         + "; then " + os.strerror(errno.EACCES))
        self.assertEqual(error.report["message"], str(error))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)

        class Stream(io.BytesIO):
            def __init__(self, descriptor):
                super().__init__()
                self.descriptor = descriptor

            def read(self, size=-1):
                raise full("private-marker")

            def close(self):
                if not self.closed:
                    super().close()
                    os.close(self.descriptor)
                    raise denied("private-marker")
        project = root/"project.json"
        with patch.object(os, "fdopen", side_effect=lambda descriptor, mode: Stream(descriptor)):
            message = self.assert_path_free(lambda: render.file_hash(project))
        self.assertEqual(message, "file cannot be read: " + os.strerror(errno.ENOSPC)
                         + "; then " + os.strerror(errno.EACCES))

    def test_cleanup_failure_preserves_parser_errors_and_safe_causes(self):
        source = self.private/"wrapper.ora"
        fdopen = os.fdopen
        failure = self.host_error(errno.EIO)

        class FailingClose(io.BufferedReader):
            def close(self):
                if not self.closed:
                    super().close()
                    raise failure(source)

        def failing_close(descriptor, mode):
            return FailingClose(fdopen(descriptor, mode, buffering=0))

        for operation, location, expected, data in (
                (adapter.validate_handoff, self.private, json.JSONDecodeError, b"{"),
                (adapter.validate_handoff, self.private, UnicodeDecodeError, b"\xff"),
                (adapter.read_openraster, source, ValueError, b"not a ZIP")):
            target = location/"handoff.json" if location == self.private else location
            target.write_bytes(data)
            with self.subTest(error=expected.__name__), patch.object(os, "fdopen", failing_close):
                try:
                    raise self.host_error(errno.EACCES)(self.private)
                except PermissionError:
                    with self.assertRaises(expected) as raised:
                        operation(location)
                error = raised.exception
                self.assertIn(os.strerror(errno.EIO), str(error))
                self.assertNotIn(os.strerror(errno.EACCES), str(error))
                self.assertIsNone(error.__context__)
                if expected is json.JSONDecodeError:
                    self.assertEqual((error.doc, error.pos), ("{", 1))
                    self.assertIsNone(error.__cause__)
                elif expected is UnicodeDecodeError:
                    self.assertEqual((error.object, error.start), (data, 0))
                    self.assertIsNone(error.__cause__)
                else:
                    self.assertIn("invalid OpenRaster ZIP wrapper", str(error))
                    self.assertIsInstance(error.__cause__, zipfile.BadZipFile)
                    self.assertIsNone(error.__cause__.__context__)
                    self.assertIsNone(error.__cause__.__cause__)

    def test_path_provider_errors_without_errno_hide_filenames(self):
        for name in ("private-marker.ora", "C:private-marker.ora"):
            class Location:
                def __fspath__(self):
                    raise OSError("cannot open " + name)

            for operation, location in self.entrypoints(Location()):
                with self.subTest(reader=operation.__name__, name=name):
                    self.assert_path_free(lambda: operation(location), "OSError")

    def test_path_provider_wrapping_host_failure_uses_reader_label(self):
        private = self.private/"secret"

        class Location:
            def __fspath__(self):
                try:
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(private))
                except PermissionError as error:
                    raise ValueError(str(error)) from error

        labels = ("file", "OpenRaster file", "editor handoff", "production generation status")
        for (operation, location), label in zip(self.entrypoints(Location()), labels):
            with self.subTest(reader=operation.__name__):
                message = self.assert_path_free(lambda: operation(location))
                self.assertEqual(message, label + " cannot be read: " + os.strerror(errno.EACCES))

    def test_library_path_provider_hides_source_and_uses_reader_label(self):
        private = self.private/"secret"

        class Location:
            def __fspath__(self):
                return asset_library.read_source_bytes(private)

        labels = ("file", "OpenRaster file", "editor handoff", "production generation status")
        for (operation, location), label in zip(self.entrypoints(Location()), labels):
            with self.subTest(reader=operation.__name__):
                message = self.assert_path_free(lambda: operation(location), rig_code="LIBRARY_SOURCE")
                self.assertEqual(message, label + " cannot be read: " + os.strerror(errno.ENOENT))

    def test_native_validation_without_errno_drops_private_asset(self):
        private = self.private/"private-marker.ora"
        private.touch()

        class Location:
            def __fspath__(self):
                return asset_library.read_source_bytes(private)

        for operation, location in self.entrypoints(Location()):
            with self.subTest(reader=operation.__name__):
                self.assert_path_free(lambda: operation(location), "bounded regular file",
                                      rig_code="LIBRARY_PAYLOAD")

    def test_explicit_cause_cannot_hide_a_host_context(self):
        private = self.private/"secret"
        cause = LookupError("unavailable")
        cause.__cause__ = cause

        class Location:
            def __fspath__(self):
                try:
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(private))
                except PermissionError as error:
                    raise wrapper(str(error)) from cause

        for wrapper in (ValueError, RuntimeError, LookupError, render.LocationError):
            for operation, location in self.entrypoints(Location()):
                with self.subTest(reader=operation.__name__, wrapper=wrapper):
                    self.assert_path_free(lambda: operation(location), os.strerror(errno.EACCES))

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

    def test_caller_wrapping_host_error_does_not_taint_parser_failure(self):
        source = self.private/"bad.ora"
        source.write_bytes(b"not a ZIP")
        try:
            try:
                (self.private/"primary").read_bytes()
            except FileNotFoundError as error:
                raise ValueError(str(error)) from error
        except ValueError:
            self.assert_path_free(lambda: adapter.read_openraster(source), "invalid OpenRaster ZIP wrapper")

    def test_openraster_xml_errors_drop_caller_host_context(self):
        base = self.shared/"handoff/drawings/frame-000000.ora"
        with zipfile.ZipFile(base) as archive:
            stack = archive.read("stack.xml").decode("utf-8").split("?>", 1)[1]
        cases = (
            ("doctype", f"<?xml version='1.0' encoding='utf-8'?><!DOCTYPE image>{stack}".encode("utf-8"),
             adapter.DefusedXmlException),
            ("malformed", f"<?xml version='1.0' encoding='utf-8'?>{stack}"[:-1].encode("utf-8"),
             adapter.DefusedET.ParseError),
        )
        for label, xml, cause in cases:
            source = self.private/f"{label}.ora"
            with zipfile.ZipFile(base) as archive, zipfile.ZipFile(source, "w") as edited:
                for info in archive.infolist():
                    edited.writestr(info, xml if info.filename == "stack.xml" else archive.read(info.filename))
            with self.subTest(case=label):
                try:
                    (self.private/"primary").read_bytes()
                except FileNotFoundError:
                    self.assert_path_free(lambda: adapter.read_openraster(source),
                                          "OpenRaster stack XML or dimensions are invalid")
                    with self.assertRaises(ValueError) as raised:
                        adapter.read_openraster(source)
                    self.assertIsInstance(raised.exception.__cause__, cause)
                    self.assertIsNone(raised.exception.__context__)

    def test_unsafe_archive_paths_are_not_echoed(self):
        source = self.private/"unsafe.ora"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("../private-marker/drawing.png", b"invalid")
        self.assert_path_free(lambda: adapter.read_openraster(source), "unsafe")

    def test_invalid_recorded_paths_are_not_echoed(self):
        root, run = self.acquisition()
        manifest = root/"project.json"
        state = root/workflow.WORKFLOW_FILE
        handoff = self.copy("handoff")
        private = str(self.private/"outside")
        for file, keys, operation in (
                (manifest, ("cast", "path"), lambda: workflow.generation_status(root)),
                (state, ("generation_bindings", "a", "run_path"), lambda: workflow.generation_status(root)),
                (run/"pet_request.json", ("references", 0, "copied_path"), lambda: workflow.generation_status(root)),
                (run/"imagegen-jobs.json", ("jobs", 0, "input_images", 0, "path"), lambda: workflow.generation_status(root)),
                (handoff/"handoff.json", ("drawings", 0, "path"), lambda: adapter.validate_handoff(handoff))):
            saved = file.read_bytes()
            value = entry = json.loads(saved)
            for key in keys[:-1]:
                entry = entry[key]
            entry[keys[-1]] = private
            hatch.atomic(file, value)
            with self.subTest(file=file.name):
                self.assert_path_free(operation)
            file.write_bytes(saved)

    def test_non_object_workflow_is_not_empty_history(self):
        root, _ = self.acquisition()
        state = root/workflow.WORKFLOW_FILE
        state.write_bytes(b"null")
        with patch("hatch.reconcile") as reconcile:
            self.assert_path_free(lambda: workflow.generation_status(root), state.name)
            self.assertIn(state.name, self.cli_error(root))
            reconcile.assert_not_called()
        with self.assertRaisesRegex(ValueError, state.name):
            workflow.migrate_project(root)
        self.assertEqual(state.read_bytes(), b"null")

    def test_missing_handoff_members_keep_the_system_reason(self):
        root = self.copy("handoff")
        for relative in ("animation/000000.png", "source-render-manifest.json", "audio.wav"):
            target = root/relative
            saved = target.read_bytes()
            target.unlink()
            with self.subTest(member=relative):
                self.assert_path_free(lambda: adapter.validate_handoff(root), os.strerror(errno.ENOENT))
            target.write_bytes(saved)

    def test_handoff_audio_lost_after_inventory_keeps_reason(self):
        root = self.copy("handoff")
        def lose_audio(*args):
            (root/"audio.wav").unlink()
            return render._wave_info(*args)

        with patch.object(adapter, "_wave_info", lose_audio):
            self.assert_path_free(lambda: adapter.validate_handoff(root), os.strerror(errno.ENOENT))

    def test_wav_fallback_errors_drop_the_callers_private_filename(self):
        source = self.private/"cue.wav"
        render.audio_fixture(source, duration_frames=1, sample_rate=8000)
        missing = self.private/"fallback.wav"
        output = self.private/"out.wav"

        def master(path, destination=output):
            return audio.master_wav(path, destination, ceiling_dbfs=-1)

        try:
            (self.private/"primary.wav").read_bytes()
        except FileNotFoundError:
            for operation in (audio.measure_wav, master):
                with self.subTest(reader=operation.__name__):
                    self.assert_path_free(lambda: operation(missing), rig_code="AUDIO_INPUT")
            with self.subTest(step="existing destination"):
                self.assert_path_free(lambda: master(source, source), rig_code="AUDIO_DESTINATION")
            with self.subTest(step="staging"):
                self.assert_path_free(lambda: master(source, source/"out.wav"), rig_code="AUDIO_OUTPUT")
            with self.subTest(step="publication"), patch(
                    "atomic_publish._rename_no_replace", side_effect=self.host_error(errno.EACCES)(output)):
                self.assert_path_free(lambda: master(source), rig_code="AUDIO_OUTPUT")
        self.assertEqual(list(self.private.iterdir()), [source])

    def test_wav_fallback_path_provider_errors_are_path_free(self):
        failure = self.host_error(errno.EIO)
        path = self.private/"fallback.wav"

        class Location:
            def __fspath__(self):
                raise failure(path)

        class WrappedLocation:
            def __fspath__(self):
                try:
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
                except PermissionError as error:
                    raise LookupError(str(error)) from error

        fps = {"numerator": 12, "denominator": 1}
        try:
            (self.private/"primary.wav").read_bytes()
        except FileNotFoundError:
            for location in (Location(), WrappedLocation()):
                with self.subTest(provider=type(location).__name__, step="measure input"):
                    self.assert_path_free(lambda: audio.measure_wav(location), rig_code="AUDIO_INPUT")
                with self.subTest(provider=type(location).__name__, step="master input"):
                    self.assert_path_free(lambda: audio.master_wav(location, path, ceiling_dbfs=-1),
                                          rig_code="AUDIO_INPUT")
                with self.subTest(provider=type(location).__name__, step="master destination"):
                    self.assert_path_free(lambda: audio.master_wav(path, location, ceiling_dbfs=-1),
                                          rig_code="AUDIO_DESTINATION")
                with self.subTest(provider=type(location).__name__, step="mix destination"):
                    self.assert_path_free(lambda: render.mix_audio(self.private, [], location, 1, fps),
                                          rig_code="AUDIO_DESTINATION")

    def test_processor_read_error_without_errno_drops_the_filename(self):
        failure = OSError("cannot read " + str(self.private/"processor.py"))
        with patch.object(audio, "sha256", side_effect=failure):
            self.assert_path_free(audio.processor_sha256, "mastering processor", "OSError")

    def test_mix_missing_source_keeps_reason_and_previous_output(self):
        source = self.private/"cue.wav"
        output = self.private/"mix.wav"
        output.write_bytes(b"previous")
        fps = {"numerator": 12, "denominator": 1}
        track = {"file": {"path": source.name}}

        def mix():
            render.mix_audio(self.private, [track], output, 1, fps, mastering={"ceiling_dbfs": -1})

        self.assert_path_free(mix, os.strerror(errno.ENOENT))
        track["file"] = render.audio_fixture(source, duration_frames=1)
        file_hash = render.file_hash

        def lose_source_after_mix(path):
            digest = file_hash(path)
            if path.name == "mix.wav":
                source.unlink()
            return digest

        with patch.object(render, "file_hash", lose_source_after_mix):
            self.assert_path_free(mix, os.strerror(errno.ENOENT))
        self.assertEqual(output.read_bytes(), b"previous")
        self.assertFalse(list(self.private.glob(".audio-*")))

    def test_lost_project_is_not_an_absent_workflow(self):
        root, _ = self.acquisition()
        read_workflow = workflow._read_workflow

        def lost_project(path):
            path.rename(self.private/"moved")
            return read_workflow(path)

        with patch.object(workflow, "_read_workflow", lost_project):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))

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
        (self.private/"handoff.json").write_text("{}", encoding="utf-8")
        try:
            raise ValueError("earlier")
        except ValueError as earlier:
            with self.assertRaisesRegex(ValueError, "unsupported editor handoff") as raised:
                adapter.validate_handoff(self.private)
            self.assertIs(raised.exception.__context__, earlier)
        with self.assertRaises(TypeError):
            render.file_hash(None)

    def test_regular_file_rejection_inside_a_host_exception_handler_is_path_free(self):
        (self.private/"handoff.json").mkdir()
        (self.private/"project.json").mkdir()
        cases = ((render.file_hash, "file"), (adapter.read_openraster, "OpenRaster file"),
                 (adapter.validate_handoff, "handoff.json"), (workflow.generation_status, "project.json"))
        try:
            (self.private/"primary").read_bytes()
        except FileNotFoundError:
            for operation, label in cases:
                with self.subTest(operation=operation.__name__):
                    self.assertEqual(self.assert_path_free(lambda: operation(self.private)),
                                     label + " cannot be read: not a regular file")

    def test_host_failure_inside_an_exception_handler_has_no_caller_context(self):
        try:
            (self.private/"primary").read_bytes()
        except FileNotFoundError:
            for operation, path in self.entrypoints(self.private/"fallback"):
                with self.subTest(operation=operation.__name__):
                    self.assert_path_free(lambda: operation(path), os.strerror(errno.ENOENT))

    def cli_error(self, project):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = production.main(["generation-status", "--project", str(project)])
        self.assertEqual((status, output.getvalue()), (2, ""))
        self.assertNotIn("private-marker", errors.getvalue())
        self.assertNotIn(self.home.name, errors.getvalue())
        return json.loads(errors.getvalue())["error"]

    def test_required_manifest_failures_inside_a_host_handler(self):
        root = self.copy("project")
        relative = hatch.read(root/"project.json")["cast"]["path"]
        cast = root/relative
        cast.unlink()
        try:
            (self.private/"primary").read_bytes()
        except FileNotFoundError:
            for reason in (os.strerror(errno.ENOENT), "not a regular file"):
                with self.subTest(reason=reason):
                    message = self.assert_path_free(lambda: workflow.generation_status(root), relative, reason)
                    self.assertEqual(self.cli_error(root), message)
                cast.mkdir(exist_ok=True)

    def test_unreadable_dependency_does_not_blame_project_manifest(self):
        project = self.copy("project")
        cast = json.loads((project/"project.json").read_bytes())["cast"]["path"]
        with self.failing_file_open(Path(cast).name, self.host_error(errno.EACCES)):
            message = self.assert_path_free(lambda: workflow.generation_status(project), os.strerror(errno.EACCES))
            self.assertEqual(self.cli_error(project), message)
            self.assertNotIn("project.json", message)

    def test_generation_status_command_reports_no_local_path(self):
        self.assertEqual(self.cli_error(self.private),
                         "project.json cannot be read: " + os.strerror(errno.ENOENT))

    def test_generation_status_command_sanitizes_project_argument_errors(self):
        project = self.copy("project")
        with self.subTest(reason="permission"), self.failing("stat", project.name, self.host_error(errno.EACCES)):
            self.assertIn(os.strerror(errno.EACCES), self.cli_error(project))
        loop = RuntimeError("Symlink loop from " + repr(str(project)))
        with self.subTest(reason="symlink loop"), patch.object(Path, "resolve", side_effect=loop):
            self.assertIn(os.strerror(errno.ELOOP), self.cli_error(project))

    def test_generation_status_command_accepts_project_directory_and_manifest(self):
        project = self.copy("project")
        for location in (project, project/"project.json"):
            with self.subTest(location=location.name):
                output, errors = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    status = production.main(["generation-status", "--project", str(location)])
                self.assertEqual((status, errors.getvalue()), (0, ""))
                self.assertEqual(json.loads(output.getvalue()), workflow.generation_status(project))

    def test_workflow_directory_does_not_erase_recorded_generation_claims(self):
        root, _ = self.acquisition()
        workflow.claim_generation(root, "a", "base")
        status = workflow.generation_status(root, reconcile=False)
        self.assertEqual(status["calls_used"], 1)
        self.assertIn("a", status["bindings"])
        state = root/workflow.WORKFLOW_FILE
        saved = state.read_bytes()
        state.unlink()
        state.mkdir()
        self.assert_path_free(lambda: workflow.generation_status(root), state.name, "not a regular file")
        state.rmdir()
        state.write_bytes(saved)
        self.assertEqual(workflow.generation_status(root, reconcile=False), status)

    def test_workflow_state_that_disappears_at_open_is_an_error(self):
        root, _ = self.acquisition()

        def vanish(path):
            Path(path).unlink()
            return self.host_error(errno.ENOENT)(path)

        with self.failing_file_open(workflow.WORKFLOW_FILE, vanish):
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))

    # Public delivery treats unexpected skips as failures, so define these
    # controls only where the host can create links and named pipes.
    if os.name == "posix":
        if os.geteuid() != 0:
            def test_generation_status_command_rejects_unsearchable_ancestors(self):
                project = self.copy("project")
                self.private.chmod(0o600)
                try:
                    for location in (project, project/"project.json"):
                        with self.subTest(location=location.name):
                            self.assertIn(os.strerror(errno.EACCES), self.cli_error(location))
                finally:
                    self.private.chmod(0o700)

            def test_unsearchable_component_before_parent_prevents_reconciliation(self):
                root, _ = self.acquisition()
                bundle = workflow._bundle(root)
                handoff = self.copy("handoff")
                for parent in (root, handoff):
                    locked = parent/"locked"
                    locked.mkdir()
                    self.addCleanup(locked.chmod, 0o700)
                    locked.chmod(0o600)
                denied = os.strerror(errno.EACCES)
                with patch("hatch.reconcile") as reconcile:
                    with self.subTest(location="handoff"):
                        self.assert_path_free(lambda: adapter.validate_handoff(handoff/"locked/.."), denied)
                    for location in (root/"locked/..", root):
                        if location == root:
                            (root/"project.json").rename(root/"real.json")
                            (root/"project.json").symlink_to("locked/../real.json")
                        for project in (None, bundle):
                            with self.subTest(location=location.name, supplied=project is not None):
                                self.assert_path_free(lambda: workflow.generation_status(location, project), denied)
                        for argument in (location, location/"project.json"):
                            with self.subTest(argument=argument):
                                self.assertIn(denied, self.cli_error(argument))
                    reconcile.assert_not_called()

        def test_raw_paths_are_checked_before_pathlib_drops_trailing_components(self):
            root, _ = self.acquisition()
            drawing = self.copy("handoff")/"drawings/frame-000000.ora"
            for suffix in ("/", "/."):
                with self.subTest(suffix=suffix), patch("hatch.reconcile") as reconcile:
                    self.assertIn(os.strerror(errno.ENOTDIR), self.cli_error(str(root/"project.json") + suffix))
                    reconcile.assert_not_called()
                    for operation in (render.file_hash, adapter.read_openraster):
                        self.assert_path_free(lambda: operation(str(drawing) + suffix), os.strerror(errno.ENOTDIR))

        def test_bound_pipe_drops_native_report_and_caller_context(self):
            root, run = self.acquisition()
            jobs = run/"imagegen-jobs.json"
            jobs.unlink()
            os.mkfifo(jobs)
            try:
                (self.private/"primary").read_bytes()
            except FileNotFoundError:
                self.assert_path_free(lambda: workflow.generation_status(root), "LIBRARY_PAYLOAD")

        def test_symlink_rejections_drop_caller_host_context(self):
            root, run = self.acquisition()
            cast = root/json.loads((root/"project.json").read_bytes())["cast"]["path"]
            (self.private/"handoff.json").symlink_to("missing")
            try:
                (self.private/"primary").read_bytes()
            except FileNotFoundError:
                self.assert_path_free(lambda: adapter.validate_handoff(self.private), "symlink")
                for path in (cast, run):
                    with self.subTest(path=path.name):
                        original = path.rename(path.with_name("original"))
                        path.symlink_to(original)
                        self.assert_path_free(lambda: workflow.generation_status(root), "symlink")
                        path.unlink()
                        original.rename(path)
                run.rename(self.home/"outside")
                run.symlink_to(self.home/"outside")
                self.assert_path_free(lambda: workflow.generation_status(root), "outside project")

        def test_missing_component_before_parent_prevents_reconciliation(self):
            root, _ = self.acquisition()
            bundle = workflow._bundle(root)
            handoff = self.copy("handoff")
            reason = os.strerror(errno.ENOENT)
            with self.subTest(location="handoff"):
                self.assert_path_free(lambda: adapter.validate_handoff(handoff/"missing/.."), reason)
            for location in (root/"missing/..", root):
                if location == root:
                    (root/"project.json").rename(root/"real.json")
                    (root/"project.json").symlink_to("missing/../real.json")
                for project in (None, bundle):
                    with self.subTest(root=location.name, supplied=project is not None), \
                            patch("hatch.reconcile") as reconcile:
                        self.assert_path_free(lambda: workflow.generation_status(location, project), reason)
                        reconcile.assert_not_called()

        def test_self_referencing_links_are_typed(self):
            loop = self.private/"loop"
            loop.symlink_to(loop)
            self.assertIn(os.strerror(errno.ELOOP), self.cli_error(loop))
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

        def test_handoff_inventory_rejects_special_files_without_caller_paths(self):
            handoff = self.copy("handoff")
            os.mkfifo(handoff/"consumer-integration.json")
            try:
                (self.private/"primary").read_bytes()
            except FileNotFoundError:
                self.assert_path_free(lambda: adapter.validate_handoff(handoff),
                                      "handoff contains an unsupported special file")

        def test_workflow_pipe_and_dangling_link_are_not_absent_state(self):
            root, _ = self.acquisition()
            state = root/workflow.WORKFLOW_FILE
            state.unlink()
            os.mkfifo(state)
            self.assert_path_free(lambda: workflow.generation_status(root), state.name, "not a regular file")
            state.unlink()
            state.symlink_to(root/"unavailable-workflow")
            self.assert_path_free(lambda: workflow.generation_status(root), os.strerror(errno.ENOENT))

        def test_migrate_leaves_a_workflow_pipe_and_dangling_link_in_place(self):
            root, _ = self.acquisition()
            state = root/workflow.WORKFLOW_FILE
            saved = state.rename(root/"unavailable-workflow")
            raw = saved.read_bytes()
            saved.unlink()
            os.mkfifo(state)
            with self.subTest(entry="named pipe"):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    workflow.migrate_project(root)
                self.assertTrue(state.is_fifo())
            state.unlink()
            state.symlink_to(saved.name)
            with self.subTest(entry="dangling link"):
                with self.assertRaises(FileNotFoundError):
                    workflow.migrate_project(root)
                self.assertEqual(state.readlink(), Path(saved.name))
            saved.write_bytes(raw)
            self.assertFalse(workflow.migrate_project(root)["migrated"])
            self.assertEqual(state.read_bytes(), raw)

        def test_readers_refuse_pipes_substituted_at_open(self):
            handoff = self.copy("handoff")
            project, _ = self.acquisition()
            bundle = workflow._bundle(project)
            drawing = handoff/"drawings/frame-000000.ora"
            cast = project/hatch.read(project/"project.json")["cast"]["path"]
            cue = self.private/"cue.wav"
            track = {"file": render.audio_fixture(cue, duration_frames=1)}

            def mix():
                render.mix_audio(self.private, [track], self.private/"mix.wav", 1,
                                 {"numerator": 12, "denominator": 1}, mastering={"ceiling_dbfs": -1})

            cases = (
                (mix, cue, 1),
                (mix, cue, 2),
                (lambda: render.file_hash(drawing), drawing, 1),
                (lambda: adapter.read_openraster(drawing), drawing, 1),
                (lambda: adapter.validate_handoff(handoff), handoff/"handoff.json", 1),
                (lambda: adapter.validate_handoff(handoff), handoff/"source-render-manifest.json", 3),
                (lambda: adapter.validate_handoff(handoff), handoff/"animation/000000.png", 3),
                (lambda: adapter.validate_handoff(handoff), handoff/"audio.wav", 2),
                (lambda: workflow.generation_status(project), project/"project.json", 1),
                (lambda: workflow.generation_status(project, project=bundle), project/"project.json", 1),
                (lambda: workflow.generation_status(project), project/workflow.WORKFLOW_FILE, 1),
                (lambda: workflow.generation_status(project), cast, 2),
            )
            original_open, original_io, original_builtin = os.open, io.open, builtins.open
            for operation, target, occurrence in cases:
                saved = target.read_bytes()
                attempts = 0

                def replace_at_open(file):
                    nonlocal attempts
                    if not isinstance(file, int) and Path(file) == target:
                        attempts += 1
                        if attempts == occurrence:
                            target.unlink()
                            os.mkfifo(target)
                            return True
                    return False

                def descriptor_open(file, flags, *args, **kwargs):
                    if replace_at_open(file):
                        self.assertTrue(flags & os.O_NONBLOCK, "opening a replacement pipe must not block")
                    return original_open(file, flags, *args, **kwargs)

                def checked_open(original):
                    def open_stream(file, *args, **kwargs):
                        self.assertFalse(replace_at_open(file), "opening a replacement pipe must not block")
                        return original(file, *args, **kwargs)
                    return open_stream

                with self.subTest(target=target.name, occurrence=occurrence):
                    try:
                        with patch.object(os, "open", descriptor_open), \
                                patch.object(io, "open", checked_open(original_io)), \
                                patch.object(builtins, "open", checked_open(original_builtin)):
                            try:
                                (self.private/"primary").read_bytes()
                            except FileNotFoundError:
                                self.assert_path_free(operation, "not a regular file")
                        self.assertEqual(attempts, occurrence)
                    finally:
                        target.unlink()
                        target.write_bytes(saved)

        def test_links_to_regular_files_still_work(self):
            drawing, link = self.shared/"handoff/drawings/frame-000000.ora", self.private/"link.ora"
            link.symlink_to(drawing)
            self.assertEqual(render.file_hash(link), render.file_hash(drawing))
            adapter.read_openraster(link)[0].close()

        def test_linked_project_manifest_uses_its_portable_name_in_errors(self):
            project = self.copy("project")
            manifest = project/"project.json"
            target = manifest.rename(project/"private-marker.json")
            manifest.symlink_to(target)
            self.assertEqual(workflow.generation_status(project)["calls_used"], 0)
            target.write_bytes(b"{")
            self.assert_path_free(lambda: workflow.generation_status(project), "project.json")


if __name__ == "__main__":
    unittest.main()
