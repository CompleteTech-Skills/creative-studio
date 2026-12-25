"""Files named on the hatch.py command line are read through one bounded, strict JSON loader."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture
from fixture_workflow import build_run, fixture_strip, hatch, small_profile
from in_process_tools import in_process_scripts
import asset_contracts
from asset_contracts import InputFileError, MAX_SOURCE_BYTES, read_input_json
from profile_spec import load_profile

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
NONFINITE = {'NaN': '{"schema_version": NaN}', 'Infinity': '{"schema_version": Infinity}',
             'negative Infinity': '[-Infinity]', 'number that overflows': '{"schema_version": 1e999}'}


def snapshot(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(Path(root).rglob('*')) if path.is_file()}


class HatchInputBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-input-bounds-')
        cls.addClassCleanup(temporary.cleanup)
        cls.home = Path(temporary.name)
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
        cls.token = hatch.claim(cls.open, hatch.manifest(cls.open), 'base')['token']
        cls.image = cls.home / 'base.png'
        fixture_strip({'frames': 1, 'motion': 'quiet'}, (96, 96)).save(cls.image)
        cls.character = make_fixture(cls.home / 'character', 'overlap')
        cls.parts = cls.home / 'parts'
        code, _, errors = cls.cli('decompose', '--run-dir', cls.parts, '--source', cls.character.source,
                                  '--annotations', cls.character.annotation, '--fixture-mode',
                                  '--origin', FIXTURE_ORIGIN, '--decomposition-mode', 'assisted')
        assert code == 0, errors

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
            ('reconstruction receipt', ('decompose-reconstruction-ingest', '--run-dir', self.parts,
                                        '--component', 'torso', '--source', self.image,
                                        '--allow-reconstruction', '--receipt')),
            ('profile', (*reuse, '--profile')),
            ('identity', (*reuse, '--identity')),
            ('reference roles', (*reuse, '--reference-roles')),
        ]

    def assert_refused(self, path, expected):
        for label, arguments in self.commands():
            with self.subTest(command=arguments[0], flag=arguments[-1]), in_process_scripts():
                before = [snapshot(root) for root in (self.done, self.open, self.parts)]
                code, output, errors = self.cli(*arguments, path)
                self.assertNotEqual(code, 0, output)
                message = errors + output
                self.assertIn(label + ' ' + expected, message)
                for secret in {str(folder) for local in (self.home, ROOT)
                               for folder in (local, local.resolve(), json.dumps(str(local))[1:-1])}:
                    self.assertNotIn(secret, errors)
                self.assertNotIn('Traceback', message)
                self.assertEqual(before, [snapshot(root) for root in (self.done, self.open, self.parts)])
                self.assertFalse((self.home / 'never-created').exists())

    def test_symlinked_files_are_refused_by_every_flag(self):
        self.assert_refused(self.linked, 'must be a regular file, not a symbolic link')

    def test_oversized_files_are_refused_by_every_flag_before_parsing(self):
        with patch('rig_errors.json.loads', side_effect=AssertionError('parsed an oversized file')):
            self.assertRaises(AssertionError, read_input_json, self.regular, 'control')
        self.assert_refused(self.oversized, 'must be a regular file of at most')

    def test_nonfinite_numbers_are_refused_by_every_flag(self):
        self.assert_refused(self.nonfinite, 'is not acceptable JSON: JSON numbers must be finite')
        for name, payload in NONFINITE.items():
            path = self.home / 'number.json'
            path.write_text(payload, encoding='utf-8')
            with self.subTest(number=name), self.assertRaisesRegex(InputFileError, 'finite'):
                read_input_json(path, 'sample')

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
        limits = {'state selection': (8 * MIB, ('prepare', '--run-dir', self.home / 'never-created',
                                                '--pet-name', 'Fixture', '--state-selection')),
                  'custom pack file': (16 * MIB, ('states', 'validate', '--pack-file')),
                  'decomposition review': (32 * MIB, ('decompose-review', '--run-dir', self.parts, '--receipt'))}
        for label, (limit, arguments) in limits.items():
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
        (self.home / 'companion.selection.json').symlink_to(self.regular)
        with in_process_scripts():
            code, _, errors = self.cli('prepare', '--run-dir', self.home / 'never-created', '--pet-name', 'Fixture',
                                       '--profile', profile)
        self.assertEqual(code, 1)
        self.assertIn('state selection must be a regular file, not a symbolic link', errors)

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
        with patch('asset_library.read_source_bytes', return_value=b'{"a": 1}') as reader:
            self.assertEqual(read_input_json(self.regular, 'sample', 64), {'a': 1})
        reader.assert_called_once_with(self.regular.resolve(), 64, allow_empty=True)
        self.assertEqual(asset_contracts.read_input_bytes(self.regular, 'sample'), b'{}')
        self.assertEqual(load_profile()['id'], load_profile(ROOT / 'profiles/codex-v1.json')['id'])


if __name__ == '__main__':
    unittest.main()
