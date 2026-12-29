"""Refused payload reads name the file and the reason, never the local folder (#1227)."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from rig_errors import RigError, directory_capability, open_local_file, open_payload, open_payload_at, safe_path
from scene3d_contracts import load_project

NAME = 'models/hero.bin'
OPEN = os.open
# Windows has no folder descriptors, so it always reads by path. The other
# systems run every case both ways, and so cover what Windows does.
READERS = (True, False) if OPEN in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW') else (False,)


def failing(method, number, chosen=lambda path: True):
    """Make one pathlib method fail as the system does, with the full path in the error."""
    original = getattr(Path, method)

    def call(path, *arguments, **options):
        if chosen(path):
            raise OSError(number, os.strerror(number), str(path))
        return original(path, *arguments, **options)
    return patch.object(Path, method, call)


def refuse_open(leaf, descriptors):
    """Let the system refuse to open one file."""
    def call(path, *arguments, **options):
        if Path(path).name == leaf:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return OPEN(path, *arguments, **options)
    return patch.multiple(os, open=call, supports_dir_fd={*os.supports_dir_fd, call} if descriptors else set())


class PayloadLocalPathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.root = self.home/'project'
        (self.root/'models').mkdir(parents=True)
        (self.root/NAME).write_bytes(b'payload')

    def each_reader(self, case):
        for descriptors in READERS:
            with self.subTest(descriptors=descriptors), \
                    patch.object(os, 'supports_dir_fd', os.supports_dir_fd if descriptors else set()):
                case(descriptors)

    def refused(self, action, name=NAME, *, codes=('RIG_PAYLOAD_IO',), reason=None):
        """Run action and check all that a person, a log or a JSON report can show of its error."""
        with self.assertRaises(RigError) as caught:
            action()
        error = caught.exception
        self.assertIn(error.report['code'], codes)
        self.assertEqual(error.report['asset'], name)
        if reason is not None:
            self.assertIn(': ' + name + ': ' + os.strerror(reason), str(error))
        shown, pending, seen = [json.dumps(error.report), *traceback.format_exception(error)], [error], set()
        while pending:
            link = pending.pop()
            if link is None or id(link) in seen:
                continue
            seen.add(id(link))
            shown += [str(link), repr(link), str(getattr(link, 'filename', None))]
            pending.extend((link.__cause__, link.__context__))
        for text in shown:
            self.assertNotIn(self.home.name, text)
        return error

    def read(self, name=NAME, root=None):
        with open_payload(self.root if root is None else root, name) as (stream, _):
            return stream.read()

    def during_fallback(self, action):
        try:
            (self.home/'missing-fallback').stat()
        except FileNotFoundError:
            return action()

    def test_macos_system_alias_for_payload_and_local_file(self):
        alias = self.home/'alias'
        for reader in (open_payload, open_local_file):
            with self.subTest(reader=reader.__name__), \
                    patch('atomic_publish.macos_system_path', return_value=self.root/'models') as canonical, \
                    patch.object(sys, 'platform', 'darwin'):
                with reader(alias, 'hero.bin') as (stream, _):
                    self.assertEqual(stream.read(), b'payload')
                canonical.assert_called_once_with(alias)

    def test_local_file_refusals_hide_paths_and_caller_context(self):
        def read(root, name):
            with open_local_file(root, name) as (stream, _):
                return stream.read()

        def case(_):
            missing = self.refused(lambda: self.during_fallback(lambda: read(self.root, 'absent.wav')),
                                   'absent.wav', reason=errno.ENOENT)
            self.assertIsNone(missing.__context__)
            self.assertIn('read the payload', str(missing))
            folder = self.refused(lambda: read(self.home/'absent-folder', 'absent.wav'),
                                  'absent.wav', reason=errno.ENOENT)
            self.assertIn('open the folder', str(folder))
            with failing('lstat', errno.EACCES, lambda path: path.name == 'hero.bin'):
                denied = self.refused(lambda: read(self.root/'models', 'hero.bin'),
                                      'hero.bin', reason=errno.EACCES)
            self.assertIn('read the payload', str(denied))
            error = self.refused(lambda: self.during_fallback(lambda: read(self.root, 'models')),
                                 'models', codes=('RIG_PAYLOAD_TYPE',))
            self.assertIsNone(error.__context__)
        self.each_reader(case)
        try:
            (self.root/'linked.wav').symlink_to('models/hero.bin')
        except OSError:
            return
        self.each_reader(lambda _: self.assertIsNone(self.refused(
            lambda: self.during_fallback(lambda: read(self.root, 'linked.wav')),
            'linked.wav', codes=('RIG_PAYLOAD_TYPE',)).__context__))

    def test_refused_open_gives_the_name_the_reason_and_a_clean_cause(self):
        def case(descriptors):
            self.assertEqual(self.read(), b'payload')
            with refuse_open('hero.bin', descriptors):
                error = self.refused(self.read, reason=errno.EACCES)
            # Programs can still tell the reasons apart, and people learn what to do.
            self.assertIsInstance(error.__cause__, PermissionError)
            self.assertEqual((error.__cause__.errno, error.__cause__.filename), (errno.EACCES, None))
            self.assertIsNone(error.__context__)
            self.assertIn('permission', error.report['correction'])
        self.each_reader(case)

    def test_name_that_is_too_long(self):
        # Windows only says that the file is missing. Most others give the reason.
        self.each_reader(lambda _: self.refused(lambda: self.read('n'*300), 'n'*300,
                                                codes=('RIG_PAYLOAD_IO', 'RIG_MISSING_ASSET')))
        for number in (errno.ENAMETOOLONG, errno.EACCES):
            with failing('is_symlink', number):
                self.each_reader(lambda _: self.refused(self.read, reason=number))
                self.assertIsNone(self.refused(lambda: safe_path(self.root, NAME), reason=number).__context__)

    def test_link_to_itself_is_refused_as_a_link(self):
        resolve = Path.resolve

        def loop(path, *arguments, **options):  # What Python before 3.13 does.
            if path.name == 'loop':
                raise RuntimeError('Symlink loop from ' + repr(str(path)))
            return resolve(path, *arguments, **options)

        def case(_):
            self.refused(lambda: self.during_fallback(lambda: self.read('loop')),
                         'loop', codes=('RIG_SYMLINK',))

        with patch.object(Path, 'resolve', loop):
            self.each_reader(case)
            self.assertIn('open the folder', str(self.refused(lambda: self.read(root=self.home/'loop'))))
        try:
            (self.root/'loop').symlink_to('loop')
        except OSError:
            return  # Windows accounts may not make links. The part above ran.
        self.each_reader(case)

    def test_refused_folder_is_told_apart_from_a_refused_file(self):
        def case(_):
            with failing('stat', errno.EACCES, lambda path: path == self.root):
                error = self.refused(self.read, reason=errno.EACCES)
            self.assertIn('open the folder', str(error))
            self.assertIn('real path of the folder', error.report['correction'])
        self.each_reader(case)
        for invalid in ('\0', '\ud800') if os.name == 'posix' else ('\0',):
            with self.subTest(invalid=ascii(invalid)):
                self.refused(lambda: self.read(root=str(self.root) + invalid),
                             codes=('RIG_PAYLOAD_IO', 'RIG_MISSING_ASSET'))

    def test_unavailable_payload_checks_do_not_skip_delivery(self):
        # Delivery rejects skips even when a platform lacks the feature.
        def run_check(check):
            with self.subTest(check=check.__name__):
                try:
                    check()
                except unittest.SkipTest as error:
                    self.fail(str(error))

        permissions = (self.test_unsearchable_project_is_reported_as_folder,
                       self.test_project_below_unsearchable_ancestor_is_reported_as_folder)
        capability = self.test_missing_capability_descendant_has_no_directory_name_in_chain
        with patch.object(os, 'name', 'nt'):
            for check in (*permissions, capability):
                run_check(check)
        if os.name == 'posix':
            with patch.object(os, 'access', return_value=True):
                for check in permissions:
                    run_check(check)
            with patch.object(Path, 'is_dir', return_value=False):
                run_check(capability)

    def test_unsearchable_project_is_reported_as_folder(self):
        if os.name != 'posix':
            return
        self.root.chmod(0o600)
        try:
            if os.access(self.root, os.X_OK):
                return
            self.assertTrue(self.root.is_dir())
            def case(_):
                error = self.refused(self.read, reason=errno.EACCES)
                self.assertIn('open the folder', str(error))
                self.assertIn('real path of the folder', error.report['correction'])
            self.each_reader(case)
        finally:
            self.root.chmod(0o700)

    def test_project_below_unsearchable_ancestor_is_reported_as_folder(self):
        if os.name != 'posix':
            return
        self.home.chmod(0o600)
        try:
            if os.access(self.home, os.X_OK):
                return
            with self.assertRaises(PermissionError):
                self.root.stat()

            def case(_):
                error = self.refused(self.read, reason=errno.EACCES)
                self.assertIn('open the folder', str(error))
                self.assertIn('real path of the folder', error.report['correction'])

            self.each_reader(case)
        finally:
            self.home.chmod(0o700)

    def test_missing_capability_descendant_has_no_directory_name_in_chain(self):
        if not (os.name == 'posix' and Path('/proc/self/fd').is_dir()
                and OPEN in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW')):
            return
        descriptor = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, descriptor)
        with directory_capability(descriptor) as cap:
            error = self.refused(lambda: safe_path(cap.path/'private-project-name', 'hero.bin'),
                                 'hero.bin', codes=('RIG_DIRECTORY_PATH',))
        self.assertEqual(error.__cause__.errno, errno.ENOENT)
        self.assertIsNone(error.__cause__.filename)
        self.assertIsNone(error.__context__)
        self.assertNotIn('private-project-name', ''.join(traceback.format_exception(error)))

    def test_error_of_the_callers_block_shows_no_path_either(self):
        def copy(opened):
            with opened as (stream, _), (self.home/'missing'/'copy.bin').open('xb') as output:
                shutil.copyfileobj(stream, output)

        def unnumbered():
            with open_payload(self.root, NAME):
                raise OSError('cannot use ' + str(self.root))
        self.each_reader(lambda _: self.refused(lambda: copy(open_payload(self.root, NAME)), reason=errno.ENOENT))
        self.refused(unnumbered)
        def admission_during_exception():
            try:
                (self.home/'missing'/'copy.bin').open('rb')
            except OSError:
                with failing('is_symlink', errno.EACCES):
                    safe_path(self.root, NAME)
        self.refused(admission_during_exception, reason=errno.EACCES)
        if True in READERS:
            folder = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            self.addCleanup(os.close, folder)
            self.refused(lambda: copy(open_payload_at(folder, NAME)), reason=errno.ENOENT)

    def test_scene3d_project_shows_no_path(self):
        project = self.home/'scene'
        shutil.copytree(ROOT/'examples/scene3d-contracts', project)

        def case(descriptors):
            self.assertEqual(load_project(project)['project']['kind'], 'scene3d-project')
            with refuse_open('project.json', descriptors):
                self.refused(lambda: load_project(project), 'project.json', reason=errno.EACCES)
            with failing('is_symlink', errno.EACCES):
                self.refused(lambda: load_project(project), 'project.json', reason=errno.EACCES)
            with failing('stat', errno.EACCES, lambda path: path == project/'project.json'):
                error = self.refused(lambda: self.during_fallback(lambda: load_project(project)),
                                     'project.json', reason=errno.EACCES)
            self.assertEqual(error.__cause__.errno, errno.EACCES)
            self.assertIsNone(error.__context__)
        self.each_reader(case)


if __name__ == '__main__':
    unittest.main()
