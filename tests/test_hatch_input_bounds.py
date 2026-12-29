"""Files named on the hatch.py command line are read through one bounded, strict JSON loader."""
import contextlib
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture
from fixture_workflow import build_run, fixture_strip, hatch, record_fixture_review, small_profile
from in_process_tools import in_process_scripts
import asset_contracts
from asset_contracts import InputFileError, MAX_SOURCE_BYTES, parse_input_json, read_input_json
from profile_spec import load_profile

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
NONFINITE = {'NaN': '{"schema_version": NaN}', 'Infinity': '{"schema_version": Infinity}',
             'negative Infinity': '[-Infinity]', 'number that overflows': '{"schema_version": 1e999}'}


def snapshot(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(Path(root).rglob('*')) if path.is_file()}


_POSIX_ACL_ACCESS = 'system.posix_acl_access'
_POSIX_ACL_VERSION = 2
_ACL_USER_OBJ = 0x01
_ACL_USER = 0x02
_ACL_GROUP_OBJ = 0x04
_ACL_MASK = 0x10
_ACL_OTHER = 0x20
_ACL_UNDEFINED_ID = 0xFFFFFFFF


def _encode_posix_acl(entries):
    payload = [struct.pack('<I', _POSIX_ACL_VERSION)]
    for tag, perm, ident in entries:
        payload.append(struct.pack('<HHI', tag, perm, ident))
    return b''.join(payload)


def _decode_posix_acl(raw):
    version, = struct.unpack_from('<I', raw, 0)
    entries = [struct.unpack_from('<HHI', raw, offset) for offset in range(4, len(raw), 8)]
    return version, entries


def _effective_owning_group_perm(path):
    """Return effective owning-group rwx bits, accounting for Linux POSIX ACLs."""
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    group_bits = (mode >> 3) & 0o7
    if sys.platform.startswith('linux') and hasattr(os, 'getxattr'):
        try:
            raw = os.getxattr(path, _POSIX_ACL_ACCESS)
        except OSError as exc:
            if exc.errno not in (errno.ENODATA, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                raise
        else:
            _, entries = _decode_posix_acl(raw)
            by_tag = {tag: perm for tag, perm, _ in entries if tag in (_ACL_GROUP_OBJ, _ACL_MASK)}
            if _ACL_GROUP_OBJ in by_tag:
                mask = by_tag.get(_ACL_MASK, 0o7)
                return by_tag[_ACL_GROUP_OBJ] & mask
    return group_bits


class SharedDecoderTests(unittest.TestCase):
    def test_strict_depth_with_custom_float_parser(self):
        from rig_errors import RigError, decode_json

        parse = Mock(side_effect=float)
        value = decode_json('[1.250]', parse_float=parse, strict_container_depth=True)
        parse.assert_called_once_with('1.250')
        self.assertEqual(value, [1.25])

        # An empty innermost array has no scalar child to trip the default limit.
        nested = '[' * 65 + ']' * 65
        decode_json(nested, parse_float=parse)
        with self.assertRaises(RigError) as caught:
            decode_json(nested, parse_float=parse, strict_container_depth=True)
        self.assertEqual(caught.exception.report['code'], 'RIG_JSON_DEPTH')


class HatchInputBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-input-bounds-')
        cls.addClassCleanup(temporary.cleanup)
        cls.home = Path(temporary.name).resolve()
        with in_process_scripts():
            cls.build_runs()
        # Every size bound in use is at most this large. One shared file, never parsed.
        cls.oversized = cls.home / 'oversized.json'
        with cls.oversized.open('wb') as stream:
            stream.truncate(MAX_SOURCE_BYTES + 1)
        cls.linked = cls.home / 'linked.json'
        cls.regular = cls.home / 'regular.json'
        cls.regular.write_text('{}', encoding='utf-8')
        cls.linked.symlink_to(cls.regular)  # Required link fixture; failure is not a skip.
        cls.nonfinite = cls.home / 'nonfinite.json'
        cls.nonfinite.write_text(NONFINITE['NaN'], encoding='utf-8')

    @classmethod
    def build_runs(cls):
        """One validated run, one with a claimed base, and one decomposition."""
        cls.done = cls.home / 'done' / 'run'
        cls.done.parent.mkdir()
        build_run(cls.done)
        cls.open = cls.home / 'open'
        cls.profile = cls.home / 'profile.json'
        hatch.atomic(cls.profile, small_profile())
        code, _, errors = cls.cli('prepare', '--run-dir', cls.open, '--fixture-mode', '--profile', cls.profile,
                                  '--pet-name', 'Fixture', '--style-preset', 'clay')
        assert code == 0, errors
        cls.handoff = hatch.claim(cls.open, hatch.manifest(cls.open), 'base')
        cls.token = cls.handoff['token']
        cls.image = cls.home / 'base.png'
        fixture_strip({'frames': 1, 'motion': 'quiet'}, (96, 96)).save(cls.image)
        cls.character = make_fixture(cls.home / 'character', 'overlap')
        cls.parts = cls.home / 'parts'
        code, _, errors = cls.cli('decompose', '--run-dir', cls.parts, '--source', cls.character.source,
                                  '--annotations', cls.character.annotation, '--fixture-mode',
                                  '--origin', FIXTURE_ORIGIN, '--decomposition-mode', 'assisted')
        assert code == 0, errors
        import decomposition_analysis
        cls.analysis_job = decomposition_analysis.prepare(cls.parts, 'external', enabled=True)['job']

    @staticmethod
    def cli(*arguments):
        output, errors = io.StringIO(), io.StringIO()
        code = 0
        with patch.object(sys, 'argv', ['hatch.py', *map(str, arguments)]), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                hatch.main()
            except SystemExit as exc:
                code = exc.code or 0
        return code, output.getvalue(), errors.getvalue()

    def commands(self):
        """Every hatch.py flag that names a JSON file: label, arguments before the file."""
        new = self.home / 'never-created'
        prepare = ('prepare', '--run-dir', new, '--fixture-mode', '--pet-name', 'Fixture')
        reuse = ('decompose-prepare', '--run-dir', self.parts, '--destination', new)
        return [
            ('profile', (*prepare, '--profile')),
            ('state selection', (*prepare, '--state-selection')),
            ('constraints', (*prepare, '--constraints')),
            ('identity', (*prepare, '--identity')),
            ('reference roles', (*prepare, '--reference-roles')),
            ('brand discovery', (*prepare, '--brand-discovery-file')),
            ('profile', ('styles', '--profile')),
            ('profile', ('doctor', '--profile')),
            ('profile', ('revise-profile', '--run-dir', self.done, '--profile')),
            ('generation receipt', ('ingest', '--run-dir', self.open, '--job', 'base', '--source', self.image,
                                    '--token', self.token, '--fixture', '--note', 'Fixture', '--receipt')),
            ('source descriptor', ('import-source', '--run-dir', self.open, '--job', 'rest',
                                   '--note', 'Fixture', '--receipt')),
            ('extraction annotation', ('annotate', '--run-dir', self.done, '--job', 'rest', '--receipt')),
            ('calibration file', ('calibrate', '--run-dir', self.done, '--receipt')),
            ('review receipt', ('review', '--run-dir', self.done, '--receipt')),
            ('state selection', ('states', 'compile', '--selection')),
            ('custom pack file', ('states', 'validate', '--pack-file')),
            ('catalog extension file', ('states', 'validate', '--catalog-file')),
            ('decomposition annotation', ('decompose', '--run-dir', new, '--source', self.character.source,
                                          '--annotations')),
            ('decomposition annotation', ('decompose-annotate', '--run-dir', self.parts, '--author', 'Fixture',
                                          '--note', 'Fixture', '--annotations')),
            ('decomposition review', ('decompose-review', '--run-dir', self.parts, '--receipt')),
            ('analysis response', ('decompose-analysis-ingest', '--run-dir', self.parts,
                                   '--job', self.analysis_job, '--receipt')),
            ('reconstruction receipt', ('decompose-reconstruction-ingest', '--run-dir', self.parts,
                                        '--component', 'torso', '--source', self.image,
                                        '--allow-reconstruction', '--receipt')),
            ('profile', (*reuse, '--profile')),
            ('identity', (*reuse, '--identity')),
            ('reference roles', (*reuse, '--reference-roles')),
        ]

    def assert_refused(self, path, expected, *, analysis_expected=None):
        for label, arguments in self.commands():
            with self.subTest(command=arguments[0], flag=arguments[-1]), in_process_scripts():
                before = [snapshot(root) for root in (self.done, self.open, self.parts)]
                code, output, errors = self.cli(*arguments, path)
                self.assertNotEqual(code, 0, output)
                # Doctor also reports the probed destination in its result.
                message = errors + ('\n'.join(json.loads(output)['errors']) if arguments[0] == 'doctor' else output)
                reasons = analysis_expected if label == 'analysis response' and analysis_expected else expected
                if isinstance(reasons, str):
                    reasons = (reasons,)
                self.assertTrue(any(label + ' ' + reason in message for reason in reasons), message)
                for secret in {str(folder) for local in (self.home, ROOT)
                               for folder in (local, local.resolve(), json.dumps(str(local))[1:-1])}:
                    self.assertNotIn(secret, message)
                self.assertNotIn('Traceback', message)
                self.assertEqual(before, [snapshot(root) for root in (self.done, self.open, self.parts)])
                self.assertFalse((self.home / 'never-created').exists())

    def test_symlinked_files_are_refused_by_every_flag(self):
        self_link = self.home / 'self-link.json'
        self_link.symlink_to(self_link.name)
        loop = self.home / 'loop-dir'
        loop.symlink_to(loop.name, target_is_directory=True)
        for path in (self.linked, self_link):
            self.assert_refused(path, 'must be a regular file, not a symbolic link',
                                analysis_expected='must be a bounded regular JSON file')
        self.assert_refused(loop / 'input.json', ('folder cannot be resolved safely', 'cannot be read safely'),
                            analysis_expected=('folder cannot be resolved safely', 'must be a bounded regular JSON file'))

    def test_oversized_files_are_refused_by_every_flag_before_parsing(self):
        with patch('rig_errors.json.loads', side_effect=AssertionError('parsed an oversized file')):
            self.assertRaises(AssertionError, read_input_json, self.regular, 'control')
        self.assert_refused(self.oversized, 'must be a regular file of at most',
                            analysis_expected='must be a bounded regular JSON file')

    def test_nonfinite_numbers_are_refused_by_every_flag(self):
        self.assert_refused(self.nonfinite, 'is not acceptable JSON: JSON numbers must be finite')
        for name, payload in NONFINITE.items():
            path = self.home / 'number.json'
            path.write_text(payload, encoding='utf-8')
            with self.subTest(number=name), self.assertRaisesRegex(InputFileError, 'finite'):
                read_input_json(path, 'sample')

    def test_failed_input_stream_closes_descriptor_and_hides_path(self):
        failure = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self.regular))
        with patch('os.fdopen', side_effect=failure) as stream, self.assertRaises(InputFileError) as caught:
            read_input_json(self.regular, 'sample')
        stream.assert_called_once()
        with self.assertRaises(OSError):
            os.fstat(stream.call_args.args[0])
        self.assertEqual(str(caught.exception), f'sample cannot be read safely: {failure.strerror} (LIBRARY_SOURCE)')

    def test_missing_files_folders_and_broken_json_are_refused_without_local_paths(self):
        broken = {'missing.json': None, 'folder.json': None, 'empty.json': b'', 'latin.json': b'{"a": "\xff"}',
                  'nested.json': b'[' * 100_000, 'repeated.json': b'{"a": 1, "a": 2}'}
        (self.home / 'folder.json').mkdir()
        for name, payload in broken.items():
            path = self.home / name
            if payload is not None:
                path.write_bytes(payload)
            with self.subTest(file=name):
                with self.assertRaises(InputFileError) as caught:
                    read_input_json(path, 'sample')
                self.assertTrue(str(caught.exception).startswith('sample '), str(caught.exception))
                self.assertNotIn(name, str(caught.exception))

    def test_each_format_keeps_its_own_smaller_size_bound(self):
        limits = [('state selection', 8 * MIB, ('prepare', '--run-dir', self.home / 'never-created',
                                                '--pet-name', 'Fixture', '--state-selection')),
                  ('custom pack file', 16 * MIB, ('states', 'validate', '--pack-file')),
                  ('catalog extension file', 16 * MIB, ('states', 'validate', '--catalog-file')),
                  ('state selection', 16 * MIB, ('states', 'compile', '--selection')),
                  ('decomposition review', 32 * MIB, ('decompose-review', '--run-dir', self.parts, '--receipt'))]
        for label, limit, arguments in limits:
            path = self.home / 'bound.json'
            for size, refused in ((limit, False), (limit + 1, True)):
                with path.open('wb') as stream:
                    stream.truncate(size)
                with self.subTest(label=label, size=size), in_process_scripts():
                    code, _, errors = self.cli(*arguments, path)
                    self.assertNotEqual(code, 0)
                    self.assertEqual(f'{label} must be a regular file of at most {limit} bytes' in errors, refused, errors)

    def test_package_and_installed_metadata_are_bounded(self):
        for name, folder, check in (('receipt.json', 'package', hatch.verify_package),
                                    ('pet.json', 'installed', hatch._existing_install)):
            directory = self.home / folder
            directory.mkdir()
            for problem, expected in (('link', 'symbolic link'), ('size', 'at most'), ('number', 'finite')):
                path = directory / name
                path.unlink(missing_ok=True)
                if problem == 'link':
                    path.symlink_to(self.regular)
                elif problem == 'size':
                    with path.open('wb') as stream:
                        stream.truncate(MAX_SOURCE_BYTES + 1)
                else:
                    path.write_text(NONFINITE['NaN'], encoding='utf-8')
                with self.subTest(file=name, problem=problem), self.assertRaisesRegex(InputFileError, expected):
                    check(directory)

    def test_companion_state_selection_beside_the_profile_is_bounded(self):
        profile = self.home / 'companion.json'
        hatch.atomic(profile, small_profile())
        companion = profile.with_suffix('.selection.json')
        run = self.home / 'never-created'
        for target in (self.regular, self.home / 'absent-companion-target'):
            companion.symlink_to(target)
            with self.subTest(target=target.name), in_process_scripts():
                code, _, errors = self.cli('prepare', '--run-dir', run, '--pet-name', 'Fixture', '--profile', profile)
                self.assertEqual(code, 1)
                self.assertIn('state selection must be a regular file, not a symbolic link', errors)
                self.assertFalse(run.exists())
            companion.unlink()
        companion.mkdir()
        with in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', run, '--pet-name', 'Fixture', '--profile', profile)
        self.assertEqual(code, 1)
        self.assertIn('state selection must be a regular file of at most', errors)
        self.assertFalse(run.exists())

    def test_brand_discovery_text_that_is_not_utf8_is_refused_without_a_traceback(self):
        path = self.home / 'brand.md'
        path.write_bytes(b'Avoid: caf\xe9')
        with in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', self.home / 'never-created', '--pet-name', 'Fixture',
                                       '--brand-discovery-file', path)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(errors)['error'], 'prepare_pet_run.py: brand discovery is not UTF-8 text\n')

    def test_real_helper_process_reports_the_refusal_as_plain_cli_json(self):
        code, output, errors = self.cli('prepare', '--run-dir', self.home / 'never-created', '--pet-name', 'Fixture',
                                        '--constraints', self.linked)
        self.assertEqual((code, output), (1, ''))
        self.assertEqual(json.loads(errors), {'ok': False, 'error':
            'prepare_pet_run.py: constraints must be a regular file, not a symbolic link or reparse point '
            '(LIBRARY_SYMLINK)\n'})

    def test_regular_files_in_a_linked_folder_still_prepare_a_run(self):
        real = self.home / 'inputs'
        real.mkdir()
        folder = self.home / 'inputs-link'
        folder.symlink_to(real, target_is_directory=True)
        for name, value in (('profile', small_profile()), ('constraints', {'require': ['red body']}),
                            ('identity', {'schema_version': 1, 'markings': ['round ear']}), ('roles', [])):
            hatch.atomic(real / (name + '.json'), value)
        (real / 'brand.md').write_bytes(b'Brief\r\n- Avoid: glitter, neon\r\n')
        run = self.home / 'linked-folder-run'
        with in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', run, '--fixture-mode', '--pet-name', 'Fixture',
                                       '--profile', folder / 'profile.json', '--constraints', folder / 'constraints.json',
                                       '--identity', folder / 'identity.json', '--reference-roles', folder / 'roles.json',
                                       '--brand-discovery-file', folder / 'brand.md')
        self.assertEqual(code, 0, errors)
        request = hatch.read(run / 'pet_request.json')
        self.assertEqual(request['constraints']['require'], ['red body'])
        self.assertEqual(request['constraints']['brand_avoid'], ['glitter', 'neon'])
        self.assertEqual(request['identity']['markings'], ['round ear'])
        self.assertEqual(hatch.load_profile(run / 'profile.json'), small_profile())

    def test_files_are_read_through_the_shared_bounded_reader(self):
        with patch('asset_library.read_source_at', return_value=(self.regular, b'{"a": 1}')) as reader:
            self.assertEqual(read_input_json(self.regular, 'sample', 64), {'a': 1})
        reader.assert_called_once_with(self.regular.resolve(), 64, allow_empty=True,
                                       allow_windows_leaf_alias=True)
        self.assertEqual(asset_contracts.read_input_bytes(self.regular, 'sample'), b'{}')
        self.assertEqual(load_profile()['id'], load_profile(ROOT / 'profiles/codex-v1.json')['id'])

    def test_missing_profile_diagnostics_keep_os_reason_without_paths(self):
        missing = self.home / 'missing-helper-profile.json'
        out = self.home / 'helper-output'
        helpers = {'profile_spec.py': [],
                   'extract_strip_frames.py': ['--decoded-dir', self.home, '--output-dir', out],
                   'inspect_frames.py': ['--frames-root', self.home, '--json-out', out],
                   'compose_atlas.py': ['--frames-root', self.home, '--output', out],
                   'export_assets.py': ['--frames-root', self.done / 'frames', '--output-dir', out],
                   'validate_atlas.py': [self.image],
                   'make_contact_sheet.py': [self.image, '--output', out],
                   'render_animation_previews.py': ['--frames-root', self.home, '--output-dir', out]}
        for script, args in helpers.items():
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args),
                                         '--profile', missing.name], cwd=self.home, capture_output=True,
                                        encoding='utf-8', timeout=15)
                self.assertEqual((result.returncode, result.stdout), (1, ''))
                self.assertRegex(result.stderr, r'^profile cannot be read safely: .+ \(LIBRARY_SOURCE\)\n$')
                self.assertNotIn(missing.name, result.stderr)
                self.assertNotIn(str(self.home), result.stderr)
                self.assertFalse(out.exists())
        from rig_errors import RigError
        refusal = RigError('LIBRARY_SOURCE', str(missing), observed=os.strerror(2))
        with patch('asset_library.read_source_at', side_effect=refusal):
            with self.assertRaisesRegex(InputFileError, os.strerror(2)) as caught:
                read_input_json(missing, 'profile')
        self.assertIsNone(caught.exception.__cause__)

    def test_duplicate_profile_key_has_one_plain_stderr_line(self):
        profile = self.home / 'duplicate-helper-profile.json'
        key = 'first line\nsecond line\r\x1b' + 'x' * 1024
        encoded = json.dumps(key)
        profile.write_text(f'{{{encoded}: 1, {encoded}: 2}}', encoding='utf-8')
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/profile_spec.py'),
                                 '--profile', str(profile)], capture_output=True, encoding='utf-8', timeout=15)
        self.assertEqual((result.returncode, result.stdout), (1, ''))
        self.assertEqual(result.stderr, 'profile is not acceptable JSON: duplicate JSON object key\n')

    def test_analysis_receipt_refuses_long_filename_without_path(self):
        path = self.home / ('long-' + 'x' * 260 + '.json')
        before = snapshot(self.parts)
        code, _, errors = self.cli('decompose-analysis-ingest', '--run-dir', self.parts,
                                   '--job', self.analysis_job, '--receipt', path)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(errors)['error'], 'analysis response must be a bounded regular JSON file')
        self.assertEqual(before, snapshot(self.parts))

    def test_json_size_and_container_depth_boundaries(self):
        above_decoder_default = self.home / 'over-decoder-default.json'
        with above_decoder_default.open('wb') as stream:
            stream.write(b'{}')
            for _ in range(32):
                stream.write(b' ' * MIB)
        self.assertEqual(read_input_json(above_decoder_default, 'sample'), {})
        path = self.home / 'depth.json'
        for levels in (64, 65):
            path.write_bytes(b'{"extension":' + b'[' * (levels - 1) + b']' * (levels - 1) + b'}')
            run = self.home / ('depth-' + str(levels))
            with self.subTest(levels=levels), in_process_scripts():
                code, _, errors = self.cli('prepare', '--run-dir', run, '--profile', self.profile,
                                           '--pet-name', 'Fixture', '--constraints', path)
                if levels == 64:
                    self.assertEqual(code, 0, errors)
                    self.assertTrue((run / 'pet_request.json').is_file())
                else:
                    self.assertEqual(code, 1)
                    self.assertIn('JSON nesting exceeds 64 levels', errors)
                    self.assertFalse(run.exists())

    def test_bad_identity_ratios_and_roles_do_not_raise_helper_tracebacks(self):
        path = self.home / 'malformed-field.json'
        run = self.home / 'malformed-run'
        for flag, value, message in (
                ('--identity', {'schema_version': 1, 'proportions': {'width': 10 ** 400}}, 'identity proportions'),
                ('--reference-roles', [{'role': [], 'note': 'Fixture'}], 'reference role')):
            hatch.atomic(path, value)
            with self.subTest(flag=flag), in_process_scripts():
                code, _, errors = self.cli('prepare', '--run-dir', run, '--pet-name', 'Fixture',
                                           '--reference', self.image, flag, path)
                self.assertEqual(code, 1)
                self.assertIn(message, errors)
                self.assertNotIn('Traceback', errors)
                self.assertFalse(run.exists())

    def test_input_path_errors_redact_host_details(self):
        from asset_library import read_source_at
        from rig_errors import RigError
        with self.assertRaisesRegex(InputFileError, 'folder cannot be resolved safely'):
            read_input_json(self.home / 'bad\0folder' / 'file.json', 'sample')
        for path, reason in ((self.home, 'directory'), (self.home / 'missing-source', os.strerror(errno.ENOENT))):
            with self.subTest(reason=reason), self.assertRaises(RigError) as caught:
                read_source_at(path)
            error = caught.exception
            self.assertEqual(error.report['asset'], path.name)
            self.assertEqual(error.report['observed'], reason)
            self.assertNotIn(str(self.home.parent), json.dumps(error.report))
            self.assertIsNone(error.__cause__)

    def test_unsafe_profile_fields_have_one_short_diagnostic(self):
        profile = self.home / 'invalid-fields.json'
        invalid_number = small_profile()
        invalid_number['states'][0]['alignment']['anchor'] = [10 ** 400, 0]
        for value in ({'unknown\nfield\x1b' + 'z' * 2048: 1}, invalid_number):
            hatch.atomic(profile, value)
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/profile_spec.py'),
                                     '--profile', str(profile)], capture_output=True, encoding='utf-8')
            self.assertEqual((result.returncode, result.stdout), (1, ''))
            self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)
            self.assertIn('invalid profile', result.stderr)
            self.assertLess(len(result.stderr), 512)
            self.assertNotIn('\x1b', result.stderr)

    def test_implicit_profile_cannot_silently_fall_back(self):
        from profile_spec import profile_for_run
        folder = self.home / 'implicit'
        folder.mkdir()
        profile = folder / 'profile.json'
        profile.symlink_to('missing.json')
        with self.assertRaisesRegex(InputFileError, 'symbolic link'):
            profile_for_run(folder)
        for script, args in (('extract_strip_frames.py', ('--decoded-dir', folder / 'decoded', '--output-dir')),
                             ('inspect_frames.py', ('--frames-root', folder / 'frames', '--json-out'))):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, ROOT / 'scripts' / script, *args, folder / 'output'],
                                        capture_output=True, encoding='utf-8')
                self.assertEqual(result.returncode, 1)
                self.assertIn('symbolic link', result.stderr)
                self.assertFalse((folder / 'output').exists())

    def test_profile_hash_uses_the_bytes_checked_by_manifest(self):
        from asset_library import read_source_at
        run = self.home / 'profile-inventory'
        shutil.copytree(self.done, run)
        profile = run / 'profile.json'
        admitted = profile.read_bytes()
        calls = []

        def substitute(source, *args, **kwargs):
            if source == profile:
                calls.append(source)
                profile.write_bytes(admitted + b' ')
            return read_source_at(source, *args, **kwargs)

        with patch('asset_library.read_source_at', side_effect=substitute):
            hashes = hatch.artifact_hashes(run)
        self.assertEqual(hashes['profile.json'], hashlib.sha256(admitted + b' ').hexdigest())
        self.assertEqual(calls, [profile])

    def test_reconciliation_uses_the_admitted_claim_profile(self):
        data = hatch.manifest(self.done)
        with patch.object(hatch, 'load_profile', side_effect=AssertionError('reopened profile')):
            self.assertFalse(hatch.reconcile(self.done, data, profile=small_profile()))

    def test_analysis_input_closes_descriptor_on_stream_setup_failure(self):
        from decomposition_analysis import _record_bytes
        failure = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self.regular))
        with patch('os.fdopen', side_effect=failure) as stream, self.assertRaises(PermissionError):
            _record_bytes(self.regular)
        descriptor = stream.call_args.args[0]
        with self.assertRaises(OSError):
            os.fstat(descriptor)

    def test_generation_receipt_accepts_utf8_bom_within_raw_byte_limit(self):
        from codecs import BOM_UTF8
        import argparse

        run = self.home / 'bom-run'
        path = self.home / 'bom-receipt.json'
        with in_process_scripts():
            hatch.prepare(run, argparse.Namespace(replace_inputs=False, pet_name='Fixture', pet_notes='',
                                                   fixture_mode=True, profile=str(self.profile)))
        handoff = hatch.claim(run, hatch.manifest(run), 'base')
        receipt_text = json.dumps(handoff['receipt_template'])
        args = ('ingest', '--run-dir', run, '--job', 'base', '--source', self.image, '--token', handoff['token'],
                '--fixture', '--note', 'Fixture', '--receipt', path)
        path.write_bytes(receipt_text.encode('utf-16'))
        code, _, errors = self.cli(*args)
        self.assertEqual(code, 1)
        self.assertIn('generation receipt is not acceptable JSON', errors)
        path.write_bytes(BOM_UTF8 + receipt_text.encode('utf-8'))
        code, _, errors = self.cli(*args)
        self.assertEqual(code, 0, errors)
        self.assertEqual(hatch.job_for(hatch.manifest(run), 'base')['status'], 'generated')
        self.assertEqual(parse_input_json(BOM_UTF8 + b'{}', 'sample', 5), {})
        with self.assertRaisesRegex(InputFileError, '4-byte bound'):
            parse_input_json(BOM_UTF8 + b'{}', 'sample', 4)

    def test_wrong_json_shape_is_refused_without_changing_runs(self):
        selected = {'ingest', 'review', 'decompose', 'decompose-annotate', 'annotate'}
        path = self.home / 'wrong-shape.json'
        for value in (None, [], [1], 'text', 42):
            hatch.atomic(path, value)
            for label, args in self.commands():
                if (args[0] not in selected and args[-1] != '--constraints'
                        and (args[0], args[-1]) != ('decompose-prepare', '--identity')):
                    continue
                with self.subTest(value=value, command=args[0], flag=args[-1]), in_process_scripts():
                    before = [snapshot(root) for root in (self.open, self.done, self.parts)]
                    code, output, errors = self.cli(*args, path)
                    self.assertEqual((code, output), (1, ''))
                    self.assertIn(label, errors)
                    self.assertIn('object', errors)
                    self.assertNotIn('Traceback', errors)
                    self.assertEqual(before, [snapshot(root) for root in (self.open, self.done, self.parts)])
                    self.assertFalse((self.home / 'never-created').exists())

    def test_generation_receipt_template_and_review_evidence_require_objects(self):
        path = self.home / 'nested-wrong-shape.json'
        for name, key, receipt in (('ingest', 'receipt_template', {}),
                                   ('review', 'evidence', hatch.review_template(self.done, hatch.manifest(self.done)))):
            if name == 'review':
                receipt['reviewer'] = 'Fixture'
            receipt[key] = None
            hatch.atomic(path, receipt)
            arguments = next(args for _, args in self.commands() if args[0] == name)
            code, _, errors = self.cli(*arguments, path)
            self.assertEqual(code, 1)
            self.assertIn('expected object', json.loads(errors)['error'])

    def test_search_only_parent_allows_a_known_profile(self):
        folder = self.home / 'search-only'
        folder.mkdir()
        profile = folder / 'profile.json'
        hatch.atomic(profile, small_profile())
        self.assertEqual(load_profile(profile), small_profile())
        if not (hasattr(os, 'O_PATH') or hasattr(os, 'O_SEARCH')) or os.geteuid() == 0:
            return
        # As the owner, remove read for all classes to exercise the same
        # permission check as a non-owner traversing a mode 0711 directory.
        folder.chmod(0o111)
        try:
            with self.assertRaises(PermissionError):
                list(folder.iterdir())
            self.assertEqual(load_profile(profile), small_profile())
        finally:
            folder.chmod(0o700)

    def test_styles_accepts_a_profile_with_a_windows_extended_path(self):
        from asset_library import _windows_source_path

        for ordinary, extended in ((r'C:\Temp\profile.json', r'\\?\c:\temp\profile.json'),
                                   (r'\\server\share\profile.json', r'\\?\UNC\Server\Share\profile.json')):
            with self.subTest(path=ordinary):
                self.assertEqual(_windows_source_path(ordinary), _windows_source_path(extended))
        ordinary = str(self.profile)
        requested = ordinary
        if os.name == 'nt':
            requested = '\\\\?\\UNC\\' + ordinary[2:] if ordinary.startswith('\\\\') else '\\\\?\\' + ordinary
        code, output, errors = self.cli('styles', '--profile', ordinary)
        self.assertEqual(code, 0, errors)
        self.assertEqual(self.cli('styles', '--profile', requested), (0, output, ''))

    @contextlib.contextmanager
    def windows_alias(self, alias, long_name, redirected=None):
        final_path = None

        def expand(path, buffer, size):
            nonlocal final_path
            is_alias = Path(path) == alias
            buffer.value = str(long_name) if is_alias else path
            final_path = str(redirected) if is_alias and redirected else buffer.value
            return len(buffer.value)

        def opened(handle, buffer, size, flags):
            buffer.value = final_path
            return len(buffer.value)

        kernel = SimpleNamespace(GetLongPathNameW=Mock(side_effect=expand),
                                 GetFinalPathNameByHandleW=Mock(side_effect=opened))
        with (patch('asset_library.sys', SimpleNamespace(platform='win32')),
              patch('ctypes.WinDLL', return_value=kernel, create=True),
              patch.dict(sys.modules, {'msvcrt': SimpleNamespace(get_osfhandle=lambda fd: fd)})):
            yield

    def test_windows_leaf_alias_still_requires_the_expected_handle_path(self):
        folder = self.home / 'mock-alias'
        folder.mkdir()
        alias = folder / 'PROFIL~1.JSO'
        self.assertFalse(alias.with_name(self.profile.name).exists())
        self.assertFalse(alias.exists())
        shutil.copyfile(self.profile, alias)
        long_name = folder / 'long-profile-name.json'
        with self.windows_alias(alias, long_name):
            code, _, errors = self.cli('styles', '--profile', alias)
            self.assertEqual(code, 0, errors)
        with self.windows_alias(alias, long_name, self.home / 'elsewhere' / long_name.name):
            code, _, errors = self.cli('styles', '--profile', alias)
            self.assertEqual(code, 2)
            self.assertIn('LIBRARY_PATH', errors)

    def test_prepare_uses_verified_windows_leaf_for_companion_selection(self):
        import prepare_pet_run
        from state_catalog import compile_profile

        folder = self.home / 'alias-selection'
        folder.mkdir()
        alias = folder / 'CAT-PR~1.JSO'
        long_name = folder / 'cat-profile.json'
        props = ['writing-tool', 'writing-surface']
        compiled = compile_profile(states=['writing'], archetype='humanoid', approved_props=props,
                                   cell_width=96, cell_height=96)
        hatch.atomic(alias, compiled['profile'])
        hatch.atomic(long_name.with_suffix('.selection.json'), compiled['manifest'])
        identity = folder / 'identity.json'
        run = folder / 'run'
        args = ['prepare_pet_run.py', '--output-dir', str(run), '--pet-name', 'Fixture',
                '--profile', str(alias), '--identity', str(identity)]
        with (patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()),
              self.windows_alias(alias, long_name)):
            hatch.atomic(identity, {'schema_version': 1})
            with self.assertRaisesRegex(ValueError, 'identity.approved_props'):
                prepare_pet_run.main()
            self.assertFalse(run.exists())
            hatch.atomic(identity, {'schema_version': 1, 'approved_props': props})
            prepare_pet_run.main()
        self.assertEqual(hatch.read(run / 'state-selection.json'), compiled['manifest'])

    if os.name == 'nt':
        def test_styles_accepts_a_native_windows_short_leaf_name(self):
            import ctypes
            from ctypes import wintypes

            path = self.home / 'profile with a long filename.json'
            shutil.copyfile(self.profile, path)
            code, output, errors = self.cli('styles', '--profile', path)
            self.assertEqual(code, 0, errors)
            get_short_path = ctypes.WinDLL('kernel32', use_last_error=True).GetShortPathNameW
            get_short_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
            get_short_path.restype = wintypes.DWORD
            buffer = ctypes.create_unicode_buffer(32768)
            length = get_short_path(str(path), buffer, len(buffer))
            self.assertTrue(0 < length < len(buffer), ctypes.get_last_error())
            alias = path.with_name(Path(buffer.value).name)
            # Volumes without short-name support return the original leaf name.
            if alias != path:
                self.assertTrue(alias.samefile(path))
                self.assertEqual(self.cli('styles', '--profile', alias), (0, output, ''))

    def test_duplicate_run_profile_cannot_consume_a_claim_or_budget(self):
        run = self.home / 'unclaimed-run'
        code, _, errors = self.cli('prepare', '--run-dir', run, '--fixture-mode', '--pet-name',
                                   'Fixture', '--profile', self.profile)
        self.assertEqual(code, 0, errors)
        data = hatch.manifest(run)
        profile = run / 'profile.json'
        original = profile.read_text(encoding='utf-8')
        profile.write_text('{"schema_version": 1,' + original[1:], encoding='utf-8')
        before = snapshot(run)

        with patch.object(hatch, '_native_budget', wraps=hatch._native_budget) as budget:
            code, output, errors = self.cli('claim', '--run-dir', run, '--job', 'base')
            self.assertEqual((code, output), (1, ''))
            self.assertIn('duplicate JSON object key', errors)
            self.assertEqual(snapshot(run), before)
            # Native callers may have loaded the run before the profile changed.
            with self.assertRaisesRegex(InputFileError, 'duplicate JSON object key'):
                hatch.claim(run, data, 'base')
            budget.assert_not_called()
        self.assertEqual(snapshot(run), before)
        job = hatch.job_for(hatch.read(run / 'imagegen-jobs.json'), 'base')
        self.assertEqual((job['status'], job['attempts']), ('pending', 0))
        self.assertNotIn('token', job)

        profile.write_text(original, encoding='utf-8')
        with patch.object(hatch, 'load_profile', wraps=load_profile) as reader:
            handoff = hatch.claim(run, data, 'base')
        reader.assert_called_once_with(profile)
        self.assertEqual(handoff['attempt'], 1)
        self.assertEqual(handoff['style_warnings'], hatch.style_warnings(run))
        self.assertEqual(handoff['receipt_template']['input_hashes'], hatch.inputs(run, job))

    def test_brand_discovery_uses_verified_extension_and_bounds_inline_json(self):
        import prepare_pet_run
        alias = self.home / 'GUIDAN~1.JSO'
        alias.write_bytes(b'null')
        with self.windows_alias(alias, self.home / 'guidance.json'):
            with self.assertRaisesRegex(ValueError, 'must be an object'):
                prepare_pet_run.discovery_guidance(alias)
        brief = self.home / 'nested.md'
        brief.write_bytes(b'Avoid: ' + b'[' * 10000)
        with self.assertRaisesRegex(InputFileError, 'brand discovery'):
            prepare_pet_run.discovery_guidance(brief)

    def test_unavailable_home_is_a_path_free_input_error(self):
        expand = Path.expanduser

        def unavailable(path):
            if path.parts[0] == '~unavailable-user':
                raise RuntimeError('Cannot determine home directory for unavailable-user')
            return expand(path)

        for label, args in self.commands():
            if args[-1] not in ('--brand-discovery-file', '--state-selection') and not (
                    args[0] == 'decompose-prepare' and args[-1] == '--identity'):
                continue
            with self.subTest(label=label), patch.object(Path, 'expanduser', unavailable), in_process_scripts():
                code, _, errors = self.cli(*args, '~unavailable-user/input.json')
                self.assertEqual(code, 1)
                self.assertIn(label, errors)
                self.assertNotIn('Traceback', errors)
                self.assertNotIn('unavailable-user', errors)

    def test_guidance_and_preserved_brief_use_the_same_bytes(self):
        import prepare_pet_run
        path = self.home / 'mutable-brand.json'
        original = b'{"avoid": ["glitter"]}\r\n'
        path.write_bytes(original)
        run = self.home / 'brand-snapshot'
        actual_read = prepare_pet_run.read_input_at

        def replace_after_read(source, label, *args):
            value = actual_read(source, label, *args)
            if Path(source) == path:
                path.write_bytes(b'{"avoid": ["neon"]}')
            return value

        args = ['prepare_pet_run.py', '--output-dir', str(run), '--pet-name', 'Fixture',
                '--profile', str(self.profile), '--brand-discovery-file', str(path)]
        with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(prepare_pet_run, 'read_input_at', side_effect=replace_after_read):
            prepare_pet_run.main()
        self.assertEqual(path.read_bytes(), b'{"avoid": ["neon"]}')
        self.assertEqual((run / 'references/brand-discovery.json').read_bytes(), original)
        self.assertEqual(hatch.read(run / 'pet_request.json')['constraints']['brand_avoid'], ['glitter'])

    def test_catalog_provenance_keeps_exact_bytes_for_each_source(self):
        import state_catalog

        library = self.home / 'mutable-library'
        shutil.copytree(state_catalog.DEFAULT_LIBRARY, library)
        pack = self.home / 'ext-pack.json'
        pack.write_bytes((ROOT / 'examples/state-packs/quiet-companion.json').read_bytes())
        catalog = self.home / 'ext-catalog.json'
        duplicate = self.home / 'duplicate-catalog.json'
        version = hatch.read(library / 'catalog.json')['catalog_version']
        extension = json.dumps({'schema_version': 1, 'catalog_version': version, 'states': [], 'categories': []})
        catalog.write_bytes(extension.encode())
        duplicate.write_bytes((extension + '\r\n').encode())
        originals = {path: path.read_bytes() for path in (library / 'packs.json', pack, catalog, duplicate)}
        from asset_library import read_source_at

        def replace_after_read(path, *args, **kwargs):
            value = read_source_at(path, *args, **kwargs)
            if path in originals:
                path.write_bytes(b'{}')
            return value

        with patch('asset_library.read_source_at', side_effect=replace_after_read):
            loaded = state_catalog.load_library(library, pack_files=[pack], catalog_files=[catalog, duplicate])
        self.assertIn('quiet-companion', loaded.packs)
        recorded = {entry['name']: entry['sha256'] for entry in loaded.source_files}
        for path, payload in originals.items():
            self.assertEqual(recorded[path.name], hashlib.sha256(payload).hexdigest())
        self.assertNotEqual(recorded[catalog.name], recorded[duplicate.name])

    def test_import_binds_relative_artwork_and_hash_to_admitted_descriptor(self):
        from asset_library import read_source_at

        run = self.home / 'import-bound-run'
        with in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', run, '--fixture-mode', '--pet-name', 'Fixture',
                                       '--profile', self.profile)
        self.assertEqual(code, 0, errors)
        admitted = self.home / 'admitted-artwork'
        replaced = self.home / 'replaced-artwork'
        alias = self.home / 'artwork-link'
        for directory in (admitted, replaced):
            directory.mkdir()
        primary = admitted / 'descriptor.json'
        hatch.atomic(primary, {'schema_version': 1, 'kind': 'import', 'layout': 'image', 'files': ['art.png'],
                               'origin': 'Synthetic fixture', 'fixture': True})
        original = primary.read_bytes()
        (replaced / primary.name).write_bytes(b'{}')
        shutil.copyfile(self.image, admitted / 'art.png')
        Image.new('RGBA', (96, 96), 'blue').save(replaced / 'art.png')
        alias.symlink_to(admitted, target_is_directory=True)

        def replace_after_read(path, *args, **kwargs):
            value = read_source_at(path, *args, **kwargs)
            if path == primary:
                alias.unlink()
                alias.symlink_to(replaced, target_is_directory=True)
            return value

        with patch('asset_library.read_source_at', side_effect=replace_after_read):
            code, _, errors = self.cli('import-source', '--run-dir', run, '--job', 'base', '--note', 'Fixture',
                                       '--receipt', alias / primary.name)
        self.assertEqual(code, 0, errors)
        receipt = hatch.job_for(hatch.manifest(run), 'base')['import_receipt']
        self.assertEqual(receipt['descriptor_sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(Path(receipt['files'][0]['origin_path']), admitted / 'art.png')
        self.assertEqual(receipt['files'][0]['sha256'], hatch.digest(admitted / 'art.png'))

    def test_bad_import_and_review_inputs_do_not_reconcile_stale_jobs(self):
        root = self.home / 'stale-run'
        with in_process_scripts():
            data = build_run(root, validate=False)
        (root / 'prompts/base-pet.md').write_text('changed prompt', encoding='utf-8')
        wrong_shape = self.home / 'stale-run-wrong-shape.json'
        hatch.atomic(wrong_shape, [])
        before = snapshot(root)
        for command, expected, options in (('import-source', 'source descriptor', ['--job', 'rest', '--note', 'Fixture']),
                                           ('review', 'review receipt', [])):
            for path, reason in ((self.oversized, ' must be a regular file of at most'),
                                 (wrong_shape, ': expected object')):
                with self.subTest(command=command, receipt=path.name):
                    code, _, errors = self.cli(command, '--run-dir', root, '--receipt', path, *options)
                    self.assertEqual(code, 1)
                    self.assertIn(expected + reason, errors)
                    self.assertEqual(snapshot(root), before)
        hatch.reconcile(root, data)
        self.assertEqual(hatch.job_for(data, 'base')['status'], 'pending')

    def test_pending_prepare_recovery_is_independent_of_new_input_refusal(self):
        root = self.home / 'pending-prepare'
        stage = self.home / '.pending-prepare-prepare-fixture'
        backup = self.home / 'pending-prepare.previous-fixture'
        journal = self.home / '.pending-prepare.prepare.json'
        with in_process_scripts():
            staged = build_run(stage, validate=False)
        hatch.atomic(journal, {'stage': str(stage), 'backup': str(backup), 'run_id': staged['run_id'],
                               'previous_manifest_hash': None})
        code, _, errors = self.cli('review', '--run-dir', root, '--receipt', self.oversized)
        self.assertEqual(code, 1)
        self.assertIn('review receipt must be a regular file of at most', errors)
        self.assertFalse(journal.exists())
        recovered = hatch.manifest(root)
        self.assertEqual(recovered['run_id'], staged['run_id'])
        self.assertEqual(recovered['history'][-1]['event'], 'prepare-recovered')

    def test_tilde_paths_for_prepare_and_decomposition_reuse(self):
        from state_catalog import compile_profile

        # The real home and the temporary directory can be on different Windows drives.
        tilde_base = Path('~')
        compiled = compile_profile(states=['idle'], archetype='humanoid', cell_width=96, cell_height=96)
        profile = self.home / 'tilde-profile.json'
        selection = self.home / 'tilde-selection.json'
        hatch.atomic(profile, compiled['profile'])
        hatch.atomic(selection, compiled['manifest'])
        discovery = self.home / 'tilde-brand.md'
        discovery.write_bytes(b'Avoid: glitter\n')
        prepared = self.home / 'tilde-prepared'
        reuse = self.home / 'tilde-reuse'
        identity = self.home / 'tilde-identity.json'
        hatch.atomic(identity, {'schema_version': 1, 'markings': ['test marking']})
        with patch.dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home)), in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', prepared, '--pet-name', 'Fixture', '--profile', profile,
                                       '--state-selection', tilde_base / selection.name,
                                       '--brand-discovery-file', tilde_base / discovery.name)
            self.assertEqual(code, 0, errors)
            code, _, errors = self.cli('decompose-prepare', '--run-dir', self.parts, '--destination', reuse,
                                       '--identity', tilde_base / identity.name)
            self.assertEqual(code, 0, errors)
        self.assertEqual(hatch.read(prepared / 'state-selection.json'), compiled['manifest'])
        self.assertEqual((prepared / 'references/brand-discovery.md').read_bytes(), discovery.read_bytes())
        self.assertEqual(hatch.read(reuse / 'pet_request.json')['identity']['markings'], ['test marking'])

    def test_install_bounds_receipt_before_hash_and_copies_checked_bytes(self):
        from asset_library import read_source_at

        run = self.home / 'install-run'
        package = self.home / 'install-source'
        target = self.home / 'install-target'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        path = package / 'receipt.json'
        payload = path.read_bytes()
        args = ('install', '--run-dir', run, '--package-path', package, '--destination', target, '--test-destination')
        before = snapshot(run)
        with path.open('wb') as stream:
            stream.truncate(MAX_SOURCE_BYTES + 1)
        code, _, errors = self.cli(*args)
        self.assertEqual(code, 1)
        self.assertIn('package receipt must be a regular file of at most', errors)
        self.assertFalse(target.exists())
        self.assertEqual(snapshot(run), before)
        path.write_bytes(payload)
        source_reads = []

        def replace_after_read(source, *args, **kwargs):
            value = read_source_at(source, *args, **kwargs)
            if source == path:
                source_reads.append(source)
                path.write_bytes(b'{}')
            return value

        with patch('asset_library.read_source_at', side_effect=replace_after_read):
            code, output, errors = self.cli(*args)
        self.assertEqual(code, 0, errors)
        self.assertEqual(source_reads, [path])
        self.assertEqual((target / 'receipt.json').read_bytes(), payload)
        self.assertEqual(json.loads(output)['receipt_hash'], hashlib.sha256(payload).hexdigest())

    def test_install_checks_the_admitted_legacy_manifest_before_replacing_it(self):
        run = self.home / 'legacy-install-run'
        package = self.home / 'legacy-install-source'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        target = self.home / 'legacy-install-target'
        target.mkdir()
        Image.new('RGBA', (10, 10), 'blue').save(target / 'spritesheet.png')
        manifest = target / 'pet.json'
        original = b'{"id":"old","spritesheetPath":"spritesheet.png"}'
        replacement = b'{"id":"changed","spritesheetPath":"spritesheet.png"}'
        before = snapshot(run)
        copytree = shutil.copytree

        for oversized in (False, True):
            with self.subTest(oversized=oversized):
                manifest.write_bytes(original)

                def change_manifest_after_admission(source, *args, **kwargs):
                    if source == package:
                        if oversized:
                            with manifest.open('wb') as stream:
                                stream.truncate(MAX_SOURCE_BYTES + 1)
                        else:
                            manifest.write_bytes(replacement)
                    return copytree(source, *args, **kwargs)

                with patch.object(shutil, 'copytree', side_effect=change_manifest_after_admission):
                    code, output, errors = self.cli('install', '--run-dir', run, '--package-path', package,
                                                     '--destination', target, '--test-destination')
                self.assertEqual((code, output), (1, ''))
                self.assertIn('installed pet.json must be a regular file of at most' if oversized
                              else 'installation destination changed', errors)
                self.assertEqual(snapshot(run), before)
                self.assertFalse((target / 'receipt.json').exists())
                self.assertFalse(list(self.home.glob(target.name + '.previous-*')))
                if oversized:
                    self.assertEqual(manifest.stat().st_size, MAX_SOURCE_BYTES + 1)
                else:
                    self.assertEqual(manifest.read_bytes(), replacement)

        manifest.write_bytes(original)
        code, output, errors = self.cli('install', '--run-dir', run, '--package-path', package,
                                         '--destination', target, '--test-destination')
        self.assertEqual(code, 0, errors)
        record = json.loads(output)
        self.assertEqual(record['backup_hashes']['pet.json'], hashlib.sha256(original).hexdigest())
        self.assertEqual((Path(record['backup']) / 'pet.json').read_bytes(), original)

    def test_install_strictly_parses_the_manifest_in_an_existing_package(self):
        from asset_library import read_source_at

        run = self.home / 'existing-package-run'
        package = self.home / 'existing-package-source'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        target = self.home / 'existing-package-target'
        target.mkdir()
        manifest = target / 'pet.json'
        receipt = target / 'receipt.json'
        sprite = target / 'spritesheet.png'
        Image.new('RGBA', (10, 10), 'blue').save(sprite)
        args = ('install', '--run-dir', run, '--package-path', package, '--destination', target, '--test-destination')
        before = snapshot(run)

        def write_receipt(pet_payload):
            hatch.atomic(receipt, {'schema_version': 2, 'files': {
                manifest.name: hashlib.sha256(pet_payload).hexdigest(), sprite.name: hatch.digest(sprite)}})

        valid = b'{"id":"old","spritesheetPath":"spritesheet.png"}'
        duplicate = b'{"id":"old","id":"duplicate","spritesheetPath":"spritesheet.png"}'
        for payload, reason in ((duplicate, 'duplicate JSON object key'), (b'null', 'expected object')):
            with self.subTest(reason=reason):
                manifest.write_bytes(payload)
                write_receipt(payload)
                previous = snapshot(target)
                code, output, errors = self.cli(*args)
                self.assertEqual((code, output), (1, ''))
                self.assertIn(reason, errors)
                self.assertEqual(snapshot(target), previous)
                self.assertEqual(snapshot(run), before)
                self.assertFalse(list(self.home.glob(target.name + '.previous-*')))

        manifest.write_bytes(b'{"id":"different","spritesheetPath":"spritesheet.png"}')
        write_receipt(valid)

        def replace_after_read(path, *args, **kwargs):
            payload = read_source_at(path, *args, **kwargs)
            if path == manifest:
                manifest.write_bytes(valid)
            return payload

        with patch('asset_library.read_source_at', side_effect=replace_after_read):
            code, output, errors = self.cli(*args)
        self.assertEqual((code, output), (1, ''))
        self.assertIn('file hashes/contents differ', errors)
        self.assertEqual(snapshot(run), before)
        self.assertFalse(list(self.home.glob(target.name + '.previous-*')))

        manifest.write_bytes(valid)
        code, output, errors = self.cli(*args)
        self.assertEqual(code, 0, errors)
        record = json.loads(output)
        self.assertEqual(record['backup_hashes']['pet.json'], hashlib.sha256(valid).hexdigest())
        self.assertEqual((Path(record['backup']) / 'pet.json').read_bytes(), valid)

    def test_install_recovery_bounds_the_legacy_inventory_before_moving_it(self):
        for phase in ('prior-destination', 'prior-backup', 'missing-stage', 'promoted'):
            with self.subTest(phase=phase):
                destination = self.home / phase
                stage = self.home / ('.' + phase + '-stage-fixture')
                backup = self.home / (phase + '.previous-fixture')
                journal = self.home / ('.' + phase + '.install.json')
                legacy = destination if phase == 'prior-destination' else backup
                legacy.mkdir()
                manifest = legacy / 'pet.json'
                manifest.write_bytes(b'{"spritesheetPath":"spritesheet.png"}')
                previous = hatch.tree_hashes(legacy)
                with manifest.open('wb') as stream:
                    stream.truncate(MAX_SOURCE_BYTES + 1)
                receipt = b'{}'
                if phase != 'missing-stage':
                    package = destination if phase == 'promoted' else stage
                    package.mkdir()
                    art = b'fixture artifact'
                    (package / 'asset').write_bytes(art)
                    receipt = json.dumps({'schema_version': 2, 'files': {
                        'asset': hashlib.sha256(art).hexdigest()}}).encode()
                    (package / 'receipt.json').write_bytes(receipt)
                hatch.atomic(journal, {'stage': str(stage), 'backup': str(backup), 'previous_hashes': previous,
                                       'receipt_hash': hashlib.sha256(receipt).hexdigest()})
                with self.assertRaisesRegex(InputFileError, 'installed pet.json must be a regular file of at most'):
                    hatch.recover_install(destination)
                self.assertTrue(journal.is_file())
                self.assertEqual(manifest.stat().st_size, MAX_SOURCE_BYTES + 1)
                self.assertEqual(destination.exists(), phase in ('prior-destination', 'promoted'))
                self.assertEqual(stage.exists(), phase in ('prior-destination', 'prior-backup'))

    def test_install_recovery_checks_destination_and_both_stage_paths(self):
        import argparse

        root = self.home / 'install-recovery-run'
        with in_process_scripts():
            hatch.prepare(root, argparse.Namespace(replace_inputs=False, pet_name='Fixture', pet_notes='',
                                                    fixture_mode=True, profile=str(self.profile)))
        data = hatch.manifest(root)
        for phase in ('oversized-destination', 'unpromoted-stage', 'residual-stage'):
            with self.subTest(phase=phase):
                destination = self.home / phase
                stage = self.home / ('.' + phase + '-stage-fixture')
                backup = self.home / (phase + '.previous-fixture')
                journal = self.home / ('.' + phase + '.install.json')
                if phase != 'unpromoted-stage':
                    destination.mkdir()
                if phase != 'oversized-destination':
                    stage.mkdir()
                fixture = b'fixture artifact'
                receipt = json.dumps({'schema_version': 2, 'files': {'asset': hashlib.sha256(fixture).hexdigest()}}).encode()
                if phase == 'residual-stage':
                    (destination / 'asset').write_bytes(fixture)
                    (destination / 'receipt.json').write_bytes(receipt)
                oversize_path = (destination if phase == 'oversized-destination' else stage) / 'receipt.json'
                with oversize_path.open('wb') as stream:
                    stream.truncate(MAX_SOURCE_BYTES + 1)
                journal_data = {'stage': str(stage), 'backup': str(backup), 'previous_hashes': None,
                                'receipt_hash': hashlib.sha256(receipt).hexdigest()}
                hatch.atomic(journal, journal_data)
                data['pending_install'] = {'destination': str(destination)}
                hatch.save(root, data)
                before = snapshot(root)
                code, _, errors = self.cli('resume', '--run-dir', root)
                self.assertEqual(code, 1)
                self.assertIn('package receipt must be a regular file of at most', errors)
                self.assertEqual(snapshot(root), before)
                self.assertEqual(hatch.read(journal), journal_data)
                self.assertEqual(oversize_path.stat().st_size, MAX_SOURCE_BYTES + 1)
                self.assertFalse(backup.exists())

    def test_install_bounds_package_profile_once_without_digest(self):
        from asset_library import read_source_at

        run = self.home / 'profile-install-run'
        package = self.home / 'profile-install-source'
        target = self.home / 'profile-install-target'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        profile_path = package / 'profile.json'
        profile_bytes = profile_path.read_bytes()
        args = ('install', '--run-dir', run, '--package-path', package, '--destination', target, '--test-destination')
        before = snapshot(run)
        actual_digest = hatch.digest

        def forbid_profile_digest(path):
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(run.resolve()) and resolved.name.lower() == 'profile.json':
                raise AssertionError(f'digest saw profile: {path}')
            return actual_digest(path)

        with profile_path.open('wb') as stream:
            stream.truncate(MAX_SOURCE_BYTES + 1)
        with patch.object(hatch, 'digest', side_effect=forbid_profile_digest):
            code, output, errors = self.cli(*args)
        self.assertEqual((code, output), (1, ''))
        self.assertIn('profile must be a regular file of at most', errors)
        self.assertFalse(target.exists())
        self.assertEqual(snapshot(run), before)

        profile_path.write_bytes(profile_bytes)
        source_reads = []

        def replace_after_read(source, *read_args, **read_kwargs):
            value = read_source_at(source, *read_args, **read_kwargs)
            if source == profile_path:
                source_reads.append(source)
                profile_path.write_bytes(b'{}')
            return value

        with (patch.object(hatch, 'digest', side_effect=forbid_profile_digest),
              patch('asset_library.read_source_at', side_effect=replace_after_read)):
            code, output, errors = self.cli(*args)
        self.assertEqual(code, 0, errors)
        self.assertEqual(source_reads, [profile_path])
        self.assertEqual((target / 'profile.json').read_bytes(), profile_bytes)
        self.assertEqual(json.loads(output)['receipt_hash'], hashlib.sha256((package / 'receipt.json').read_bytes()).hexdigest())

    def test_install_validates_mixed_case_metadata_aliases_with_matching_receipt(self):
        run = self.home / 'mixed-case-run'
        package = self.home / 'mixed-case-source'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        target = self.home / 'mixed-case-target'
        target.mkdir()
        manifest = target / 'PET.JSON'
        receipt = target / 'receipt.json'
        sprite = target / 'spritesheet.png'
        Image.new('RGBA', (10, 10), 'blue').save(sprite)
        args = ('install', '--run-dir', run, '--package-path', package, '--destination', target, '--test-destination')
        before = snapshot(run)
        actual_digest = hatch.digest

        def forbid_metadata_digest(path):
            resolved = Path(path).resolve()
            if (not resolved.is_relative_to(run.resolve())
                    and resolved.name.lower() in ('pet.json', 'profile.json', 'receipt.json')):
                raise AssertionError(f'digest saw metadata: {path}')
            return actual_digest(path)

        def write_receipt(entries):
            hatch.atomic(receipt, {'schema_version': 2, 'files': {
                **entries, sprite.name: actual_digest(sprite)}})

        valid = b'{"id":"old","spritesheetPath":"spritesheet.png"}'
        duplicate = b'{"id":"old","id":"duplicate","spritesheetPath":"spritesheet.png"}'
        for payload, reason in ((duplicate, 'duplicate JSON object key'), (b'null', 'expected object')):
            with self.subTest(case=reason):
                manifest.write_bytes(payload)
                write_receipt({manifest.name: hashlib.sha256(payload).hexdigest()})
                previous = snapshot(target)
                with patch.object(hatch, 'digest', side_effect=forbid_metadata_digest):
                    code, output, errors = self.cli(*args)
                self.assertEqual((code, output), (1, ''))
                self.assertIn(reason, errors)
                self.assertEqual(snapshot(target), previous)
                self.assertEqual(snapshot(run), before)
                self.assertFalse(list(self.home.glob(target.name + '.previous-*')))

        with self.subTest(case='oversized-mixed-case-manifest'):
            with manifest.open('wb') as stream:
                stream.truncate(MAX_SOURCE_BYTES + 1)
            write_receipt({manifest.name: '0' * 64})
            with patch.object(hatch, 'digest', side_effect=forbid_metadata_digest):
                code, output, errors = self.cli(*args)
            self.assertEqual((code, output), (1, ''))
            self.assertIn('installed pet.json must be a regular file of at most', errors)
            self.assertEqual(snapshot(run), before)

        with self.subTest(case='duplicate-mixed-case-profile'):
            manifest.write_bytes(valid)
            profile_alias = target / 'PROFILE.JSON'
            original_profile = (package / 'profile.json').read_bytes()
            duplicate_profile = b'{"schema_version": 1,' + original_profile[1:]
            profile_alias.write_bytes(duplicate_profile)
            write_receipt({manifest.name: hashlib.sha256(valid).hexdigest(),
                           profile_alias.name: hashlib.sha256(duplicate_profile).hexdigest()})
            with patch.object(hatch, 'digest', side_effect=forbid_metadata_digest):
                code, output, errors = self.cli(*args)
            self.assertEqual((code, output), (1, ''))
            self.assertIn('duplicate JSON object key', errors)
            self.assertEqual(snapshot(run), before)
            profile_alias.unlink()

        manifest.write_bytes(valid)
        write_receipt({manifest.name: hashlib.sha256(valid).hexdigest()})
        with patch.object(hatch, 'digest', side_effect=forbid_metadata_digest):
            code, output, errors = self.cli(*args)
        self.assertEqual(code, 0, errors)
        record = json.loads(output)
        self.assertEqual(record['backup_hashes'][manifest.name], hashlib.sha256(valid).hexdigest())
        self.assertEqual((Path(record['backup']) / manifest.name).read_bytes(), valid)

    def test_package_inventory_refuses_ambiguous_metadata_and_unlisted_profile(self):
        package = self.home / 'ambiguous-metadata'
        package.mkdir()
        pet = package / 'pet.json'
        pet.write_bytes(b'{}')
        alias = package / 'PET.JSON'
        if not alias.exists():
            alias.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'ambiguous metadata'):
                hatch.tree_hashes(package)
            alias.unlink()
        receipt = package / 'RECEIPT.JSON'
        receipt.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'must be named receipt.json'):
            hatch.tree_hashes(package)
        receipt.unlink()
        receipt = package / 'receipt.json'
        hatch.atomic(receipt, {'schema_version': 2, 'files': hatch.tree_hashes(package),
                               'artifacts': {}, 'fixture': True})
        data = {'gates': {'packaged': {'path': str(package), 'receipt_hash': hatch.digest(receipt)}}}
        target = self.home / 'missing-profile-target'
        with (patch.object(hatch, 'require_review'), patch.object(hatch, 'artifact_hashes', return_value={}),
              self.assertRaisesRegex(ValueError, 'receipt must include a profile')):
            hatch.install(self.done, data, package, target, allow_fixture=True)
        self.assertFalse(target.exists())

    def test_install_stages_only_the_verified_metadata_snapshots(self):
        from asset_library import read_source_at
        run = self.home / 'stage-run'
        run.mkdir()
        for profile_name, pet_name in (('profile.json', 'pet.json'), ('PROFILE.JSON', 'PET.JSON')):
            with self.subTest(profile=profile_name), tempfile.TemporaryDirectory(dir=self.home) as temporary:
                package = Path(temporary) / 'source'
                target = package.with_name('target')
                package.mkdir()
                profile = package / profile_name
                pet = package / pet_name
                hatch.atomic(profile, small_profile())
                hatch.atomic(pet, {'id': 'reviewed'})
                original = snapshot(package)
                receipt = package / 'receipt.json'
                hatch.atomic(receipt, {'schema_version': 2, 'files': hatch.tree_hashes(package),
                                       'artifacts': {}, 'fixture': True})
                data = {'gates': {'packaged': {'path': str(package), 'receipt_hash': hatch.digest(receipt)}}}
                reads = []

                def replace_after_read(source, *args, **kwargs):
                    value = read_source_at(source, *args, **kwargs)
                    if source in (profile, pet):
                        reads.append(source)
                        source.write_bytes(b'{}')
                    return value

                with (patch.object(hatch, 'require_review'), patch.object(hatch, 'artifact_hashes', return_value={}),
                      patch('asset_library.read_source_at', side_effect=replace_after_read)):
                    hatch.install(run, data, package, target, allow_fixture=True)
                self.assertCountEqual(reads, [profile, pet])
                self.assertEqual(snapshot(target), {**original, 'receipt.json': receipt.read_bytes()})

    def test_install_succeeds_from_read_only_package_directory(self):
        run = self.home / 'readonly-install-run'
        package = self.home / 'readonly-install-source'
        target = self.home / 'readonly-install-target'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        expected_receipt = (package / 'receipt.json').read_bytes()
        expected_profile = (package / 'profile.json').read_bytes()
        directories = sorted((p for p in (package, *package.rglob('*')) if p.is_dir()), reverse=True)
        for directory in directories:
            directory.chmod(0o555)
        try:
            if os.name == 'posix' and os.geteuid() != 0:
                with self.assertRaises(PermissionError):
                    (package / 'probe').write_bytes(b'x')
            code, output, errors = self.cli('install', '--run-dir', run, '--package-path', package,
                                            '--destination', target, '--test-destination')
            self.assertEqual(code, 0, errors)
            self.assertEqual((target / 'receipt.json').read_bytes(), expected_receipt)
            self.assertEqual((target / 'profile.json').read_bytes(), expected_profile)
            self.assertEqual(hatch.verify_package(target)['run_id'], data['run_id'])
            self.assertEqual(json.loads(output)['receipt_hash'], hashlib.sha256(expected_receipt).hexdigest())
        finally:
            for root in (package, target):
                if root.exists():
                    for directory in sorted((p for p in (root, *root.rglob('*')) if p.is_dir())):
                        directory.chmod(0o755)

    def test_prepare_preserves_discovery_brief_permissions(self):
        import prepare_pet_run

        workspace = self.home / 'private-brief-workspace'
        workspace.mkdir()
        md_brief = workspace / 'private-brief.md'
        md_original = b'Private founder notes: unpublished launch plan.\nAvoid: glitter\n'
        md_brief.write_bytes(md_original)
        json_brief = workspace / 'private-brief.json'
        json_original = b'{"avoid": ["neon"], "brief": "Confidential brand summary"}\n'
        json_brief.write_bytes(json_original)
        md_run = workspace / 'md-run'
        json_run = workspace / 'json-run'
        old_umask = os.umask(0o022) if os.name == 'posix' else None
        try:
            if os.name == 'posix':
                workspace.chmod(0o755)
                md_brief.chmod(0o600)
                json_brief.chmod(0o400)
            actual_read = prepare_pet_run.read_input_at

            def widen_after_read(source, label, *args):
                value = actual_read(source, label, *args)
                if Path(source) == md_brief:
                    if os.name == 'posix':
                        md_brief.chmod(0o644)
                    md_brief.write_bytes(b'Avoid: neon\n')
                return value

            args = ['prepare_pet_run.py', '--output-dir', str(md_run), '--pet-name', 'Fixture',
                    '--profile', str(self.profile), '--brand-discovery-file', str(md_brief)]
            with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(prepare_pet_run, 'read_input_at', side_effect=widen_after_read):
                prepare_pet_run.main()
            copied_md = md_run / 'references/brand-discovery.md'
            self.assertEqual(md_brief.read_bytes(), b'Avoid: neon\n')
            self.assertEqual(copied_md.read_bytes(), md_original)
            self.assertEqual(hatch.read(md_run / 'pet_request.json')['constraints']['brand_avoid'], ['glitter'])

            args = ['prepare_pet_run.py', '--output-dir', str(json_run), '--pet-name', 'Fixture',
                    '--profile', str(self.profile), '--brand-discovery-file', str(json_brief)]
            with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
                prepare_pet_run.main()
            copied_json = json_run / 'references/brand-discovery.json'
            self.assertEqual(copied_json.read_bytes(), json_original)
            self.assertEqual(hatch.read(json_run / 'pet_request.json')['constraints']['brand_avoid'], ['neon'])

            if os.name == 'posix':
                self.assertEqual(stat.S_IMODE(md_run.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE((md_run / 'references').stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(copied_md.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(copied_json.stat().st_mode), 0o400)
        finally:
            if old_umask is not None:
                os.umask(old_umask)
            for path in (md_brief, json_brief, md_run / 'references/brand-discovery.md',
                         json_run / 'references/brand-discovery.json'):
                if path.exists():
                    path.chmod(0o600)

    def test_install_preserves_verified_metadata_permissions(self):
        from asset_library import read_source_at

        run = self.home / 'private-install-run'
        package = self.home / 'private-install-source'
        target = self.home / 'private-install-target'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        pet_bytes = b'{"id": "fixture", "spritesheetPath": "spritesheet.webp"}\n'
        (package / 'pet.json').write_bytes(pet_bytes)
        receipt_doc = hatch.read(package / 'receipt.json')
        receipt_doc['files'] = hatch.tree_hashes(package, ('receipt.json',))
        hatch.atomic(package / 'receipt.json', receipt_doc)
        receipt_bytes = (package / 'receipt.json').read_bytes()
        profile_bytes = (package / 'profile.json').read_bytes()
        data['gates']['packaged']['receipt_hash'] = hashlib.sha256(receipt_bytes).hexdigest()
        hatch.save(run, data)

        expected_modes = {'receipt.json': 0o640, 'profile.json': 0o600, 'pet.json': 0o400, 'metrics.json': 0o600}
        old_umask = os.umask(0o022) if os.name == 'posix' else None
        staged_modes_before_copytree = {}
        real_copytree = shutil.copytree
        try:
            if os.name == 'posix':
                package.chmod(0o755)
                for name, mode in expected_modes.items():
                    (package / name).chmod(mode)

            def widen_profile_after_read(source, *args, **kwargs):
                value = read_source_at(source, *args, **kwargs)
                if source == package / 'profile.json':
                    if os.name == 'posix':
                        source.chmod(0o644)
                    source.write_bytes(b'{}')
                return value

            def inspect_stage_before_copytree(src, dst, *args, **kwargs):
                if Path(src) == package and os.name == 'posix':
                    for name in ('receipt.json', 'profile.json', 'pet.json'):
                        staged_modes_before_copytree[name] = stat.S_IMODE((Path(dst) / name).stat().st_mode)
                return real_copytree(src, dst, *args, **kwargs)

            with (patch('asset_library.read_source_at', side_effect=widen_profile_after_read),
                  patch.object(shutil, 'copytree', side_effect=inspect_stage_before_copytree)):
                code, output, errors = self.cli('install', '--run-dir', run, '--package-path', package,
                                                '--destination', target, '--test-destination')
            self.assertEqual(code, 0, errors)
            self.assertEqual((package / 'profile.json').read_bytes(), b'{}')
            self.assertEqual((target / 'receipt.json').read_bytes(), receipt_bytes)
            self.assertEqual((target / 'profile.json').read_bytes(), profile_bytes)
            self.assertEqual((target / 'pet.json').read_bytes(), pet_bytes)
            self.assertEqual(hatch.verify_package(target)['files'], receipt_doc['files'])
            self.assertEqual(json.loads(output)['receipt_hash'], hashlib.sha256(receipt_bytes).hexdigest())
            if os.name == 'posix':
                self.assertEqual(stat.S_IMODE((package / 'profile.json').stat().st_mode), 0o644)
                self.assertEqual(staged_modes_before_copytree,
                                 {'receipt.json': 0o640, 'profile.json': 0o600, 'pet.json': 0o400})
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
                for name, mode in expected_modes.items():
                    self.assertEqual(stat.S_IMODE((target / name).stat().st_mode), mode, name)
        finally:
            if old_umask is not None:
                os.umask(old_umask)
            for root in (package, target):
                if root.exists():
                    for path in (root / 'pet.json', root / 'profile.json', root / 'receipt.json', root / 'metrics.json'):
                        if path.exists():
                            path.chmod(0o600)

    def test_prepare_preserves_discovery_brief_posix_acl(self):
        import prepare_pet_run

        workspace = self.home / 'acl-brief-workspace'
        workspace.mkdir()
        md_brief = workspace / 'acl-brief.md'
        md_original = b'Private founder notes with named-user ACL.\nAvoid: glitter\n'
        md_brief.write_bytes(md_original)
        json_brief = workspace / 'acl-brief.json'
        json_original = b'{"avoid": ["neon"], "brief": "Confidential ACL brand summary"}\n'
        json_brief.write_bytes(json_original)
        md_run = workspace / 'md-run'
        json_run = workspace / 'json-run'
        fallback_run = workspace / 'fallback-run'
        unreadable_acl_run = workspace / 'unreadable-acl-run'
        old_umask = os.umask(0o022) if os.name == 'posix' else None
        try:
            if os.name == 'posix':
                workspace.chmod(0o755)
            acl_supported = False
            named_uid = 65534 if os.name == 'posix' and os.geteuid() != 65534 else 65533
            md_acl = _encode_posix_acl([
                (_ACL_USER_OBJ, 6, _ACL_UNDEFINED_ID),
                (_ACL_USER, 4, named_uid),
                (_ACL_GROUP_OBJ, 0, _ACL_UNDEFINED_ID),
                (_ACL_MASK, 4, _ACL_UNDEFINED_ID),
                (_ACL_OTHER, 0, _ACL_UNDEFINED_ID),
            ])
            json_acl = _encode_posix_acl([
                (_ACL_USER_OBJ, 4, _ACL_UNDEFINED_ID),
                (_ACL_USER, 4, named_uid),
                (_ACL_GROUP_OBJ, 0, _ACL_UNDEFINED_ID),
                (_ACL_MASK, 4, _ACL_UNDEFINED_ID),
                (_ACL_OTHER, 0, _ACL_UNDEFINED_ID),
            ])
            if sys.platform.startswith('linux') and hasattr(os, 'setxattr') and hasattr(os, 'getxattr'):
                try:
                    os.setxattr(md_brief, _POSIX_ACL_ACCESS, md_acl)
                    os.setxattr(json_brief, _POSIX_ACL_ACCESS, json_acl)
                    acl_supported = True
                except OSError as exc:
                    if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                        raise

            actual_read = prepare_pet_run.read_input_at

            def widen_after_read(source, label, *args):
                value = actual_read(source, label, *args)
                if Path(source) == md_brief:
                    if acl_supported and hasattr(os, 'removexattr'):
                        os.removexattr(md_brief, _POSIX_ACL_ACCESS)
                    if os.name == 'posix':
                        md_brief.chmod(0o644)
                    md_brief.write_bytes(b'Avoid: neon\n')
                return value

            args = ['prepare_pet_run.py', '--output-dir', str(md_run), '--pet-name', 'Fixture',
                    '--profile', str(self.profile), '--brand-discovery-file', str(md_brief)]
            with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(prepare_pet_run, 'read_input_at', side_effect=widen_after_read):
                prepare_pet_run.main()
            copied_md = md_run / 'references/brand-discovery.md'
            self.assertEqual(copied_md.read_bytes(), md_original)
            self.assertEqual(hatch.read(md_run / 'pet_request.json')['constraints']['brand_avoid'], ['glitter'])

            args = ['prepare_pet_run.py', '--output-dir', str(json_run), '--pet-name', 'Fixture',
                    '--profile', str(self.profile), '--brand-discovery-file', str(json_brief)]
            with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
                prepare_pet_run.main()
            copied_json = json_run / 'references/brand-discovery.json'
            self.assertEqual(copied_json.read_bytes(), json_original)
            self.assertEqual(hatch.read(json_run / 'pet_request.json')['constraints']['brand_avoid'], ['neon'])

            if acl_supported:
                self.assertEqual(stat.S_IMODE(md_run.stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE((md_run / 'references').stat().st_mode), 0o755)
                self.assertEqual(stat.S_IMODE(copied_md.stat().st_mode), 0o640)
                self.assertEqual(_effective_owning_group_perm(copied_md), 0)
                self.assertEqual(os.getxattr(copied_md, _POSIX_ACL_ACCESS), md_acl)
                self.assertEqual(stat.S_IMODE(copied_json.stat().st_mode), 0o440)
                self.assertEqual(_effective_owning_group_perm(copied_json), 0)
                self.assertEqual(os.getxattr(copied_json, _POSIX_ACL_ACCESS), json_acl)

                # If the destination cannot store the access ACL, keep the copy owner-only.
                args = ['prepare_pet_run.py', '--output-dir', str(fallback_run), '--pet-name', 'Fixture',
                        '--profile', str(self.profile), '--brand-discovery-file', str(json_brief)]
                with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                        patch.object(os, 'setxattr', side_effect=OSError(errno.EOPNOTSUPP, 'Operation not supported')):
                    prepare_pet_run.main()
                copied_fallback = fallback_run / 'references/brand-discovery.json'
                self.assertEqual(copied_fallback.read_bytes(), json_original)
                self.assertEqual(stat.S_IMODE(copied_fallback.stat().st_mode), 0o400)
                self.assertEqual(_effective_owning_group_perm(copied_fallback), 0)

                # If reading the source ACL fails with EPERM, keep the copy owner-only rather than widening.
                args = ['prepare_pet_run.py', '--output-dir', str(unreadable_acl_run), '--pet-name', 'Fixture',
                        '--profile', str(self.profile), '--brand-discovery-file', str(json_brief)]
                with patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                        patch.object(os, 'getxattr', side_effect=OSError(errno.EPERM, 'Operation not permitted')):
                    prepare_pet_run.main()
                copied_unreadable = unreadable_acl_run / 'references/brand-discovery.json'
                self.assertEqual(copied_unreadable.read_bytes(), json_original)
                self.assertEqual(stat.S_IMODE(copied_unreadable.stat().st_mode), 0o400)
                self.assertEqual(_effective_owning_group_perm(copied_unreadable), 0)

                # Changing the access ACL during a read is rejected as LIBRARY_CHANGED.
                widened_acl = _encode_posix_acl([
                    (_ACL_USER_OBJ, 4, _ACL_UNDEFINED_ID),
                    (_ACL_USER, 4, named_uid),
                    (_ACL_GROUP_OBJ, 4, _ACL_UNDEFINED_ID),
                    (_ACL_MASK, 4, _ACL_UNDEFINED_ID),
                    (_ACL_OTHER, 0, _ACL_UNDEFINED_ID),
                ])
                reads = iter((json_acl, widened_acl))
                with patch.object(os, 'getxattr', side_effect=lambda *_: next(reads)), \
                        self.assertRaisesRegex(InputFileError, r'LIBRARY_CHANGED'):
                    asset_contracts.read_input_at(json_brief, 'brand discovery')
        finally:
            if old_umask is not None:
                os.umask(old_umask)
            for path in (md_brief, json_brief, md_run / 'references/brand-discovery.md',
                         json_run / 'references/brand-discovery.json',
                         fallback_run / 'references/brand-discovery.json',
                         unreadable_acl_run / 'references/brand-discovery.json'):
                if path.exists():
                    path.chmod(0o600)

    def test_install_preserves_verified_metadata_posix_acl(self):
        from asset_library import read_source_at

        run = self.home / 'acl-install-run'
        package = self.home / 'acl-install-source'
        target = self.home / 'acl-install-target'
        fallback_package = self.home / 'acl-install-fallback-source'
        fallback_target = self.home / 'acl-install-fallback-target'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
        pet_bytes = b'{"id": "fixture", "spritesheetPath": "spritesheet.webp"}\n'
        (package / 'pet.json').write_bytes(pet_bytes)
        receipt_doc = hatch.read(package / 'receipt.json')
        receipt_doc['files'] = hatch.tree_hashes(package, ('receipt.json',))
        hatch.atomic(package / 'receipt.json', receipt_doc)
        receipt_bytes = (package / 'receipt.json').read_bytes()
        profile_bytes = (package / 'profile.json').read_bytes()
        data['gates']['packaged']['receipt_hash'] = hashlib.sha256(receipt_bytes).hexdigest()
        hatch.save(run, data)
        shutil.copytree(package, fallback_package)

        old_umask = os.umask(0o022) if os.name == 'posix' else None
        staged_acls_before_copytree = {}
        real_copytree = shutil.copytree
        try:
            if os.name == 'posix':
                package.chmod(0o755)
                fallback_package.chmod(0o755)
            acl_supported = False
            named_uid = 65534 if os.name == 'posix' and os.geteuid() != 65534 else 65533
            rw_acl = _encode_posix_acl([
                (_ACL_USER_OBJ, 6, _ACL_UNDEFINED_ID),
                (_ACL_USER, 4, named_uid),
                (_ACL_GROUP_OBJ, 0, _ACL_UNDEFINED_ID),
                (_ACL_MASK, 4, _ACL_UNDEFINED_ID),
                (_ACL_OTHER, 0, _ACL_UNDEFINED_ID),
            ])
            ro_acl = _encode_posix_acl([
                (_ACL_USER_OBJ, 4, _ACL_UNDEFINED_ID),
                (_ACL_USER, 4, named_uid),
                (_ACL_GROUP_OBJ, 0, _ACL_UNDEFINED_ID),
                (_ACL_MASK, 4, _ACL_UNDEFINED_ID),
                (_ACL_OTHER, 0, _ACL_UNDEFINED_ID),
            ])
            expected_acls = {'receipt.json': rw_acl, 'profile.json': rw_acl, 'pet.json': ro_acl, 'metrics.json': rw_acl}
            expected_modes = {'receipt.json': 0o640, 'profile.json': 0o640, 'pet.json': 0o440, 'metrics.json': 0o640}
            if sys.platform.startswith('linux') and hasattr(os, 'setxattr') and hasattr(os, 'getxattr'):
                try:
                    for root in (package, fallback_package):
                        for name, acl in expected_acls.items():
                            os.setxattr(root / name, _POSIX_ACL_ACCESS, acl)
                    acl_supported = True
                except OSError as exc:
                    if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                        raise

            def widen_profile_after_read(source, *args, **kwargs):
                value = read_source_at(source, *args, **kwargs)
                if source == package / 'profile.json':
                    if acl_supported and hasattr(os, 'removexattr'):
                        os.removexattr(source, _POSIX_ACL_ACCESS)
                    if os.name == 'posix':
                        source.chmod(0o644)
                    source.write_bytes(b'{}')
                return value

            def inspect_stage_before_copytree(src, dst, *args, **kwargs):
                if Path(src) == package and acl_supported:
                    for name in ('receipt.json', 'profile.json', 'pet.json'):
                        try:
                            staged_acls_before_copytree[name] = os.getxattr(Path(dst) / name, _POSIX_ACL_ACCESS)
                        except OSError as exc:
                            if exc.errno != errno.ENODATA:
                                raise
                            staged_acls_before_copytree[name] = None
                return real_copytree(src, dst, *args, **kwargs)

            with (patch('asset_library.read_source_at', side_effect=widen_profile_after_read),
                  patch.object(shutil, 'copytree', side_effect=inspect_stage_before_copytree)):
                code, output, errors = self.cli('install', '--run-dir', run, '--package-path', package,
                                                '--destination', target, '--test-destination')
            self.assertEqual(code, 0, errors)
            self.assertEqual((target / 'receipt.json').read_bytes(), receipt_bytes)
            self.assertEqual((target / 'profile.json').read_bytes(), profile_bytes)
            self.assertEqual((target / 'pet.json').read_bytes(), pet_bytes)
            self.assertEqual(hatch.verify_package(target)['files'], receipt_doc['files'])
            self.assertEqual(json.loads(output)['receipt_hash'], hashlib.sha256(receipt_bytes).hexdigest())

            if acl_supported:
                self.assertEqual(staged_acls_before_copytree,
                                 {'receipt.json': rw_acl, 'profile.json': rw_acl, 'pet.json': ro_acl})
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o755)
                for name, expected_acl in expected_acls.items():
                    installed = target / name
                    self.assertEqual(stat.S_IMODE(installed.stat().st_mode), expected_modes[name], name)
                    self.assertEqual(os.getxattr(installed, _POSIX_ACL_ACCESS), expected_acl, name)
                    self.assertEqual(_effective_owning_group_perm(installed), 0, name)

                # When the destination cannot store the access ACL, staged metadata stays owner-only.
                data['gates']['packaged']['path'] = str(fallback_package)
                hatch.save(run, data)
                with patch.object(os, 'setxattr', side_effect=OSError(errno.EOPNOTSUPP, 'Operation not supported')):
                    code, _, errors = self.cli('install', '--run-dir', run, '--package-path', fallback_package,
                                               '--destination', fallback_target, '--test-destination')
                self.assertEqual(code, 0, errors)
                self.assertEqual(hatch.verify_package(fallback_target)['files'], receipt_doc['files'])
                for name, fallback_mode in (('receipt.json', 0o600), ('profile.json', 0o600), ('pet.json', 0o400)):
                    installed = fallback_target / name
                    self.assertEqual(stat.S_IMODE(installed.stat().st_mode), fallback_mode, name)
                    self.assertEqual(_effective_owning_group_perm(installed), 0, name)
        finally:
            if old_umask is not None:
                os.umask(old_umask)
            for root in (package, target, fallback_package, fallback_target):
                if root.exists():
                    for path in (root / 'pet.json', root / 'profile.json', root / 'receipt.json', root / 'metrics.json'):
                        if path.exists():
                            path.chmod(0o600)

    def test_parent_resolution_refuses_missing_or_inaccessible_dotdot_components(self):
        work = self.home / 'dotdot-parent'
        work.mkdir()
        constraints = work / 'constraints.json'
        hatch.atomic(constraints, {'require': ['red body']})
        notadir = work / 'notadir.txt'
        notadir.write_text('not a folder', encoding='utf-8')
        dangling = work / 'dangling-dir'
        dangling.symlink_to(work / 'absent-target', target_is_directory=True)
        cases = [('missing', work / 'missing' / '..' / constraints.name),
                 ('notadir', notadir / '..' / constraints.name),
                 ('dangling', dangling / '..' / constraints.name)]
        noaccess = work / 'noaccess'
        if os.name == 'posix' and os.geteuid() != 0:
            noaccess.mkdir()
            noaccess.chmod(0o000)
            cases.append(('noaccess', noaccess / '..' / constraints.name))
        try:
            for name, supplied in cases:
                run = self.home / f'never-created-dotdot-{name}'
                with self.subTest(case=name), in_process_scripts():
                    code, output, errors = self.cli('prepare', '--run-dir', run, '--fixture-mode',
                                                    '--pet-name', 'Fixture', '--profile', self.profile,
                                                    '--constraints', supplied)
                    self.assertEqual((code, output), (1, ''))
                    self.assertIn('constraints folder cannot be resolved safely', errors)
                    self.assertNotIn(str(work), errors)
                    self.assertNotIn(constraints.name, errors)
                    self.assertNotIn('Traceback', errors)
                    self.assertFalse(run.exists())
            previous_cwd = Path.cwd()
            os.chdir(work)
            try:
                run = self.home / 'never-created-dotdot-relative'
                with self.subTest(case='relative-missing'), in_process_scripts():
                    code, output, errors = self.cli('prepare', '--run-dir', run, '--fixture-mode',
                                                    '--pet-name', 'Fixture', '--profile', self.profile,
                                                    '--constraints', os.path.join('missing', '..', constraints.name))
                    self.assertEqual((code, output), (1, ''))
                    self.assertIn('constraints folder cannot be resolved safely', errors)
                    self.assertNotIn(str(work), errors)
                    self.assertNotIn(constraints.name, errors)
                    self.assertFalse(run.exists())
            finally:
                os.chdir(previous_cwd)
            with self.subTest(case='analysis-missing-dotdot'), in_process_scripts():
                before = snapshot(self.parts)
                code, output, errors = self.cli('decompose-analysis-ingest', '--run-dir', self.parts,
                                                '--job', self.analysis_job,
                                                '--receipt', work / 'missing' / '..' / constraints.name)
                self.assertEqual((code, output), (1, ''))
                self.assertIn('analysis response folder cannot be resolved safely', errors)
                self.assertNotIn(str(work), errors)
                self.assertEqual(snapshot(self.parts), before)
            linked = self.home / 'dotdot-linked'
            linked.symlink_to(work, target_is_directory=True)
            sub = work / 'existing-sub'
            sub.mkdir()
            valid_run = self.home / 'dotdot-linked-run'
            with self.subTest(case='valid-linked-parent-dotdot'), in_process_scripts():
                code, _, errors = self.cli('prepare', '--run-dir', valid_run, '--fixture-mode',
                                           '--pet-name', 'Fixture', '--profile', self.profile,
                                           '--constraints', linked / sub.name / '..' / constraints.name)
                self.assertEqual(code, 0, errors)
                self.assertEqual(hatch.read(valid_run / 'pet_request.json')['constraints']['require'], ['red body'])
        finally:
            if noaccess.exists():
                noaccess.chmod(0o700)

    def test_status_and_resume_handle_symlink_loops_at_package_and_install_paths(self):
        run = self.home / 'loop-status-run'
        package = self.home / 'loop-status-package'
        target = self.home / 'loop-status-install'
        with in_process_scripts():
            data = build_run(run)
            record_fixture_review(run, data)
            hatch.package(run, data, package)
            hatch.install(run, data, package, target, allow_fixture=True)

        for command in ('status', 'resume'):
            code, output, errors = self.cli(command, '--run-dir', run)
            self.assertEqual(code, 0, errors)
            self.assertEqual(errors, '')
            result = json.loads(output)
            self.assertTrue(result['packaged'])
            self.assertTrue(result['installed'])

        saved_target = self.home / 'loop-status-install-saved'
        saved_package = self.home / 'loop-status-package-saved'

        target.rename(saved_target)
        try:
            target.symlink_to(target.name, target_is_directory=True)
            with self.assertRaises(InputFileError) as caught:
                hatch.verify_package(target)
            self.assertEqual(str(caught.exception), 'package receipt folder cannot be resolved safely')
            self.assertIsNone(caught.exception.__cause__)
            self.assertNotIn(str(self.home), str(caught.exception))
            for command in ('status', 'resume'):
                with self.subTest(location='installed', command=command):
                    code, output, errors = self.cli(command, '--run-dir', run)
                    self.assertEqual(code, 0, errors)
                    self.assertEqual(errors, '')
                    self.assertNotIn('Traceback', output + errors)
                    self.assertNotIn(str(self.home), errors)
                    result = json.loads(output)
                    self.assertTrue(result['packaged'])
                    self.assertFalse(result['installed'])
        finally:
            if target.is_symlink():
                try:
                    target.unlink()
                except PermissionError:
                    target.rmdir()
            if saved_target.exists() and not target.exists():
                saved_target.rename(target)

        package.rename(saved_package)
        try:
            package.symlink_to(package.name, target_is_directory=True)
            with self.assertRaises(InputFileError) as caught:
                hatch.verify_package(package)
            self.assertEqual(str(caught.exception), 'package receipt folder cannot be resolved safely')
            self.assertIsNone(caught.exception.__cause__)
            self.assertNotIn(str(self.home), str(caught.exception))
            for command in ('status', 'resume'):
                with self.subTest(location='packaged', command=command):
                    code, output, errors = self.cli(command, '--run-dir', run)
                    self.assertEqual(code, 0, errors)
                    self.assertEqual(errors, '')
                    self.assertNotIn('Traceback', output + errors)
                    self.assertNotIn(str(self.home), errors)
                    result = json.loads(output)
                    self.assertFalse(result['packaged'])
                    self.assertFalse(result['installed'])
        finally:
            if package.is_symlink():
                try:
                    package.unlink()
                except PermissionError:
                    package.rmdir()
            if saved_package.exists() and not package.exists():
                saved_package.rename(package)

    def test_guide_declares_reader_and_recovery_scope(self):
        guide = (ROOT / 'references/portability-and-operations.md').read_text(encoding='utf-8')
        scope = next(paragraph for paragraph in guide.split('\n\n') if 'nonfinite numbers' in paragraph)
        self.assertIn('JSON files supplied to `hatch.py`', scope)
        self.assertIn('`--profile` files supplied to helper scripts', scope)
        self.assertIn('These checks do not apply to `hatch.py rig` or `scripts/production.py`.', scope)
        self.assertIn('Save generation receipts previously written in UTF-16 as UTF-8.', guide)
        self.assertIn('recover an earlier interrupted prepare or decomposition transaction before validating', guide)


if __name__ == '__main__':
    unittest.main()
