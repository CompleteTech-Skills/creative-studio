import hashlib
from copy import deepcopy
import json
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from rig_test_helpers import fixture
import rig_package
import rig_api
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, atomic_json, sha256, timestamp
from rig_load_limits import LoadBudget
from rig_models import rig_signature, save_geometry
from rig_review import apply_review
from rig_validation import REVIEW_DIMENSIONS


class PackagePortabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root)

    def archive_with(self, files):
        base = self.root / 'base.zip'
        rig_package.package_rig(self.rig.root, base)
        result = self.root / 'legacy.zip'
        with zipfile.ZipFile(base) as src, zipfile.ZipFile(result, 'w') as dst:
            inventory = json.loads(src.read('inventory.json'))
            inventory['files'] = [item for item in inventory['files'] if item['path'] not in files]
            for info in src.infolist():
                if info.filename != 'inventory.json' and info.filename not in files:
                    dst.writestr(info, src.read(info))
            for name, data in files.items():
                dst.writestr(name, data)
                inventory['files'].append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
            dst.writestr('inventory.json', json.dumps(inventory))
        return result

    def test_pack_reports_invalid_sampler(self):
        rig = self.rig
        rig.geometry.samplers.append(None)
        # Write a hash-matched bundle with invalid metadata.
        with patch('rig_models.validate_geometry'):
            rig.manifest['geometry'] = save_geometry(rig.root, rig.geometry)
        atomic_json(rig.root / 'rig.json', rig.manifest)
        dest = self.root / 'invalid.zip'
        with self.assertRaises(RigError) as caught:
            rig_api.package_rig(rig.root, dest)
        self.assertEqual(caught.exception.report['code'], 'RIG_TEXTURE_SAMPLER')
        self.assertFalse(dest.exists())

    def test_pack_reports_receipt_replaced_after_inventory(self):
        rig = self.rig
        evidence = 'validation/evidence.json'
        atomic_json(rig.root / evidence, {'rendered': False})
        apply_review(rig, dict(
            schema_version=1, kind='hatch-3d-rig-review', rig_id=rig.manifest['id'],
            rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
            author='synthetic fixture', reviewer_kind='synthetic-test', created_at=timestamp(),
            fixture=True, evidence=[dict(path=evidence, sha256=sha256(rig.root / evidence))],
            dimensions={key: dict(verdict='unreviewed', note='Pending human inspection.')
                        for key in REVIEW_DIMENSIONS}))
        receipt = rig.manifest['review']['receipts'][0]['path']
        inventory = rig_package._package_entries

        def replace_receipt(root, limits):
            result = inventory(root, limits)
            atomic_json(root / receipt, {})
            return result

        dest = self.root / 'changed.zip'
        with patch.object(rig_package, '_package_entries', side_effect=replace_receipt):
            with self.assertRaises(RigError) as caught:
                rig_api.package_rig(rig.root, dest)
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_CHANGED')
        self.assertFalse(dest.exists())

    def test_pack_rejects_component_aliases(self):
        probe = self.root / 'probe'
        probe.mkdir()
        (probe / 'A').write_bytes(b'a')
        (probe / 'a').write_bytes(b'b')
        (probe / 'é').write_bytes(b'a')
        (probe / 'e\u0301').write_bytes(b'b')
        if (probe / 'A').samefile(probe / 'a') or (probe / 'é').samefile(probe / 'e\u0301'):
            self.skipTest('Destination cannot hold distinct case and Unicode names')
        for first, second in [('Dir/a', 'dir/b'), ('A', 'a/b'), ('é/a', 'e\u0301/b'), ('Foo', 'foo')]:
            with self.subTest(first=first, second=second):
                source = self.root / ('names-' + str(len(list(self.root.glob('names-*')))))
                source.mkdir()
                for name in (first, second):
                    p = source / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'x')
                with self.assertRaises(RigError) as caught:
                    rig_package._package_entries(source, self.rig.manifest['limits'])
                report = str(caught.exception.report)
                self.assertIn(first.split('/')[0], report)
                self.assertIn(second.split('/')[0], report)
                shutil.rmtree(source)

    def test_pack_rejects_direct_casefold_collision(self):
        source = self.root / 'fold-probe'
        source.mkdir()
        first, second = '\u1fb3\u0301', '\u03b1\u03b9\u0301'
        (source / first).write_bytes(b'a')
        (source / second).write_bytes(b'b')
        if (source / first).samefile(source / second):
            self.skipTest('Destination cannot hold distinct spellings')
        with self.assertRaises(RigError) as caught:
            rig_package._package_entries(source, self.rig.manifest['limits'])
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_COLLISION')
        self.assertEqual({caught.exception.report['expected'], caught.exception.report['observed']},
                         {first, second})

    def test_pack_rejects_nfc_casefold_collision_in_both_forms(self):
        second = 'reports/\u03b1\u03b9\u030c'
        for first in ('reports/\u03b1\u030c\u0345', 'reports/\u1fb3\u030c'):
            with self.subTest(first=first):
                names = rig_package._Names()
                names.add(first + '/a', strict=True)
                with self.assertRaises(RigError) as caught:
                    names.add(second + '/b', strict=True)
                report = caught.exception.report
                self.assertEqual(report['code'], 'RIG_ARCHIVE_COLLISION')
                self.assertEqual(report['expected'], first)
                self.assertEqual(report['observed'], second)

    def test_composed_aliases_after_casefold(self):
        for first, second in [('\u1fb3\u0301', '\u03b1\u03af'),
                              ('\u03b1\u0308\u0345', '\u03b1\u03ca')]:
            reference = f'reports/{first}/data'
            actual = f'reports/{second}/data'
            with self.subTest(reference=reference, check='packing'):
                names = rig_package._Names()
                names.add(reference, strict=True)
                with self.assertRaises(RigError) as caught:
                    names.add(actual, strict=True)
                report = caught.exception.report
                self.assertEqual(report['code'], 'RIG_ARCHIVE_COLLISION')
                self.assertEqual(report['expected'], f'reports/{first}')
                self.assertEqual(report['observed'], f'reports/{second}')
            with self.subTest(reference=reference, check='reference'):
                with self.assertRaises(RigError) as caught:
                    rig_package._check_references({reference}, [{'path': actual}])
                report = caught.exception.report
                self.assertEqual(report['code'], 'RIG_ARCHIVE_REFERENCE')
                self.assertEqual(report['expected'], reference)
                self.assertEqual(report['observed'], actual)

    def test_reference_reports_nfc_casefold_alias(self):
        reference = 'reports/\u03b1\u030c\u0345'
        actual = 'reports/\u03b1\u03b9\u030c'
        with self.assertRaises(RigError) as caught:
            rig_package._check_references({reference}, [{'path': actual}])
        report = caught.exception.report
        self.assertEqual(report['code'], 'RIG_ARCHIVE_REFERENCE')
        self.assertEqual(report['expected'], reference)
        self.assertEqual(report['observed'], actual)

    def test_deep_single_branch_rejected_before_extraction(self):
        archive = self.archive_with({'x/' * 1100 + 'file': b'bad'})
        with patch.object(rig_package, '_restore_parent', side_effect=AssertionError('extraction started')) as extract:
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'out')
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_LIMIT')
        extract.assert_not_called()
        self.assertFalse((self.root / 'out').exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_pack_rejects_over_depth_path(self):
        path = self.root.joinpath(*(['x'] * 128), 'file')
        with patch.object(rig_package, '_package_paths', return_value=iter([path])):
            with self.assertRaises(RigError) as caught:
                rig_package._package_entries(self.root, self.rig.manifest['limits'])
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_LIMIT')

    def test_reference_spelling_must_match_inventory(self):
        original = rig_package.load_rig
        def load(root, *args, **kwargs):
            callback = kwargs.get('inspect_paths')
            if callback:
                def altered(paths):
                    name = next(p for p in paths if p.startswith('source/'))
                    callback((paths - {name}) | {'SOURCE/' + name.split('/', 1)[1]})
                kwargs['inspect_paths'] = altered
            return original(root, *args, **kwargs)
        dest = self.root / 'bad.zip'
        with patch.object(rig_package, 'load_rig', side_effect=load):
            with self.assertRaises(RigError) as caught:
                rig_package.package_rig(self.rig.root, dest)
        self.assertIn('SOURCE/', str(caught.exception.report))
        self.assertIn('source/', str(caught.exception.report))
        self.assertFalse(dest.exists())

    def test_manifest_spelling_is_checked_even_if_load_accounting_folds_case(self):
        original = rig_package.load_rig
        def load(root, *args, **kwargs):
            rig = original(root, *args, **kwargs)
            rig.manifest = deepcopy(rig.manifest)
            name = rig.manifest['source']['dependencies'][0]['path']
            rig.manifest['source']['dependencies'][0]['path'] = name.replace('source/', 'SOURCE/')
            return rig
        dest = self.root / 'bad-manifest.zip'
        with patch.object(rig_package, 'load_rig', side_effect=load):
            with self.assertRaises(RigError) as caught:
                rig_package.package_rig(self.rig.root, dest)
        self.assertIn('SOURCE/', str(caught.exception.report))
        self.assertIn('source/', str(caught.exception.report))
        self.assertFalse(dest.exists())

    def test_pack_checks_references_from_captured_manifest(self):
        evidence = self.rig.root / 'reports' / 'a'
        evidence.parent.mkdir()
        evidence.write_bytes(b'evidence')
        original = rig_package.load_rig

        def load(root, *args, **kwargs):
            manifest_path = Path(root) / 'rig.json'
            if Path(root) == self.rig.root:
                rig = original(root, *args, **kwargs)
                manifest = json.loads(manifest_path.read_text())
                manifest['validation'].append({'path': 'Reports/a', 'sha256': hashlib.sha256(b'evidence').hexdigest()})
                manifest_path.write_text(json.dumps(manifest))
                return rig
            # Simulate a case-insensitive filesystem for the verification load.
            captured = manifest_path.read_bytes()
            manifest = json.loads(captured)
            manifest['validation'][0]['path'] = 'reports/a'
            manifest_path.write_text(json.dumps(manifest))
            try:
                rig = original(root, *args, **kwargs)
            finally:
                manifest_path.write_bytes(captured)
            rig.manifest['validation'][0]['path'] = 'Reports/a'
            return rig

        dest = self.root / 'stale.zip'
        with patch.object(rig_package, 'load_rig', side_effect=load):
            with self.assertRaises(RigError) as caught:
                rig_package.package_rig(self.rig.root, dest)
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_REFERENCE')
        self.assertEqual(caught.exception.report['expected'], 'Reports/a')
        self.assertEqual(caught.exception.report['observed'], 'reports/a')
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob('.rig-package-*')))

    def test_package_does_not_publish_aliases(self):
        for name in ('Dir/a', 'dir/b'):
            path = self.rig.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b'x')
        if (self.rig.root / 'Dir').samefile(self.rig.root / 'dir'):
            self.skipTest('Destination cannot hold distinct case names')
        dest = self.root / 'bad.zip'
        with self.assertRaises(RigError) as caught:
            rig_package.package_rig(self.rig.root, dest)
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_COLLISION')
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob('.rig-package-*')))

    def test_legacy_aliases_restore_when_disk_can_hold_them(self):
        probe = self.root / 'probe'
        probe.mkdir()
        (probe / 'A').write_bytes(b'a')
        (probe / 'a').write_bytes(b'b')
        (probe / 'é').write_bytes(b'a')
        (probe / 'e\u0301').write_bytes(b'b')
        if (probe / 'A').samefile(probe / 'a') or (probe / 'é').samefile(probe / 'e\u0301'):
            self.skipTest('Destination cannot hold distinct case and Unicode names')
        archive = self.archive_with({'A': b'one', 'a/b': b'two', 'é': b'x', 'e\u0301': b'y'})
        dest = self.root / 'out'
        rig_package.restore_rig(archive, dest, limits={'fps': 24})
        self.assertEqual((dest / 'A').read_bytes(), b'one')
        self.assertEqual((dest / 'a/b').read_bytes(), b'two')
        self.assertEqual((dest / 'é').read_bytes(), b'x')
        self.assertEqual((dest / 'e\u0301').read_bytes(), b'y')

    def test_restore_counts_referenced_case_variants_with_windows_path_equality(self):
        (self.root / 'A').write_bytes(b'x')
        if (self.root / 'a').exists():
            self.skipTest('Destination cannot hold distinct case names')

        reports = {'reports/A': b'x', 'reports/a': b'yz'}
        manifest = deepcopy(self.rig.manifest)
        manifest['validation'].extend(dict(path=name, sha256=hashlib.sha256(data).hexdigest())
                                      for name, data in reports.items())
        archive = self.archive_with({**reports, 'rig.json': json.dumps(manifest).encode()})
        expected_paths = rig_package._manifest_references(manifest)
        with zipfile.ZipFile(archive) as source:
            total = sum(source.getinfo(name).file_size for name in expected_paths)

        class WindowsBudget(LoadBudget):
            # Keep native disk I/O, but use Windows equality for every recorded path.
            def _record_file_size(self, path, size, **kwargs):
                return super()._record_file_size(PureWindowsPath(path), size, **kwargs)

        admitted, consumed = [], []

        def inspect_admission(paths, counts, usage, limits):
            admitted.append((paths, usage['input_bytes']))

        dest = self.root / 'out'
        with patch('rig_load_limits.LoadBudget', WindowsBudget):
            rig_package.restore_rig(archive, dest, limits={'dependency_bytes': total})
            rig = rig_package.load_rig(dest, inspect_paths=consumed.append,
                                       inspect_admission=inspect_admission)
            self.assertEqual(admitted, [(expected_paths, total)])
            self.assertEqual(consumed, [expected_paths])
            self.assertEqual(rig.resource_usage['input_bytes'], total)
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'limited',
                                        limits={'dependency_bytes': total - 1})
            self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_BINARY')
            self.assertEqual(caught.exception.report['observed'], total)
            self.assertFalse((self.root / 'limited').exists())
            self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def assert_member_conflict(self, first, second):
        archive = self.archive_with({first: b'one', second: b'two'})
        dest = self.root / 'out'
        with patch.object(rig_package, '_restore_parent', wraps=rig_package._restore_parent) as extract:
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, dest)
        report = caught.exception.report
        self.assertEqual(report['code'], 'RIG_ARCHIVE_COLLISION')
        self.assertEqual(report['expected'], first)
        self.assertEqual(report['observed'], second)
        self.assertIn(f'{first} and {second}', report['message'])
        extract.assert_not_called()
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_file_precedes_implicit_directory(self):
        self.assert_member_conflict('reports/a', 'reports/a/detail.json')

    def test_implicit_directory_precedes_file(self):
        self.assert_member_conflict('reports/a/detail.json', 'reports/a')

    def test_simulated_filesystem_collision_cleans_up(self):
        archive = self.archive_with({'A': b'one', 'a/b': b'two'})
        original = Path.mkdir
        def mkdir(path, *args, **kwargs):
            if path.name == 'a' and path.parent.name.startswith('.rig-restore-'):
                raise FileExistsError(17, 'exists', str(path))
            return original(path, *args, **kwargs)
        dest = self.root / 'out'
        with patch.object(Path, 'mkdir', mkdir), patch.object(Path, 'samefile', lambda path, other: other.name == 'A'):
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, dest)
        report = str(caught.exception.report)
        self.assertEqual(caught.exception.report['expected'], 'A')
        self.assertEqual(caught.exception.report['observed'], 'a/b')
        self.assertNotIn(str(self.root), report)
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_unidentified_collision_does_not_repeat_member(self):
        archive = self.archive_with({'reports/a': b'one'})
        original = Path.open

        def open_file(path, mode='r', *args, **kwargs):
            if path.name == 'a' and mode == 'xb':
                raise FileExistsError(17, 'exists', str(path))
            return original(path, mode, *args, **kwargs)

        with patch.object(Path, 'open', open_file):
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'out')
        report = caught.exception.report
        self.assertEqual(report['code'], 'RIG_ARCHIVE_COLLISION')
        self.assertIsNone(report['expected'])
        self.assertEqual(report['observed'], 'reports/a')
        self.assertEqual(report['message'].count('reports/a'), 1)

    def test_simulated_file_alias_collision_cleans_up(self):
        self.assert_file_alias_collision('Same')

    def test_simulated_directory_alias_reports_full_member(self):
        self.assert_file_alias_collision('Same/detail.json')

    def assert_file_alias_collision(self, first):
        archive = self.archive_with({first: b'one', 'same': b'two'})
        original = Path.open
        def open_file(path, mode='r', *args, **kwargs):
            if path.name == 'same' and mode == 'xb':
                raise FileExistsError(17, 'exists', str(path))
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', open_file), patch.object(Path, 'samefile', lambda path, other: other.name == 'Same'):
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'out')
        report = str(caught.exception.report)
        self.assertEqual(caught.exception.report['expected'], first)
        self.assertEqual(caught.exception.report['observed'], 'same')
        self.assertNotIn(str(self.root), report)
        self.assertFalse((self.root / 'out').exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_collision_reports_the_actual_filesystem_entry(self):
        probe = self.root / 'unicode-probe'
        probe.mkdir()
        (probe / 'e\u0301').write_bytes(b'one')
        (probe / 'é').write_bytes(b'two')
        if (probe / 'e\u0301').samefile(probe / 'é'):
            self.skipTest('Destination cannot hold distinct Unicode names')
        archive = self.archive_with({'e\u0301': b'one', 'é': b'two', 'É': b'three'})
        original_open = Path.open
        original_samefile = Path.samefile
        def open_file(path, mode='r', *args, **kwargs):
            if path.name == 'É' and mode == 'xb':
                raise FileExistsError(17, 'exists')
            return original_open(path, mode, *args, **kwargs)
        def samefile(path, other):
            if path.name == 'É':
                return other.name == 'é'
            return original_samefile(path, other)
        with patch.object(Path, 'open', open_file), patch.object(Path, 'samefile', samefile):
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'out')
        self.assertEqual(caught.exception.report['expected'], 'é')
        self.assertEqual(caught.exception.report['observed'], 'É')
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_deep_branches_are_bounded_before_extraction(self):
        files = {('branch%d/' % i) + 'x/' * 100 + 'file': b'' for i in range(200)}
        archive = self.archive_with(files)
        with patch.object(rig_package, '_restore_parent', side_effect=AssertionError('extraction started')) as extract:
            with self.assertRaises(RigError) as caught:
                rig_package.restore_rig(archive, self.root / 'out')
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_LIMIT')
        extract.assert_not_called()
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_damaged_legacy_member_header_reports_relative_name(self):
        archive = self.archive_with({'Old/a': b'one', 'old/b': b'two'})
        with zipfile.ZipFile(archive) as source:
            offset = source.getinfo('Old/a').header_offset
        with archive.open('r+b') as stream:
            stream.seek(offset)
            stream.write(b'BAD!')
        dest = self.root / 'out'
        with self.assertRaises(RigError) as caught:
            rig_package.restore_rig(archive, dest, limits={'fps': 24})
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_FORMAT')
        self.assertEqual(caught.exception.report['asset'], 'Old/a')
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_restore_accepts_above_default_archive_allowances(self):
        archive = self.archive_with({})
        for key, limits in (
            ('archive_files', {'archive_files': 10001}),
            ('archive_bytes', dict(DEFAULT_LIMITS, archive_bytes=DEFAULT_LIMITS['archive_bytes'] + 1,
                                   archive_files=100)),
        ):
            with self.subTest(key=key):
                dest = self.root / key
                expected = dict(limits)
                expected[key] = DEFAULT_LIMITS[key]
                with patch.object(rig_package, 'load_rig', wraps=rig_package.load_rig) as load:
                    result = rig_package.restore_rig(archive, dest, limits=limits)
                self.assertTrue(result['verified'])
                self.assertTrue((dest / 'rig.json').is_file())
                self.assertEqual(load.call_args.kwargs['limits'], expected)
                self.assertEqual(limits[key], DEFAULT_LIMITS[key] + 1)

    def test_restore_enforces_partial_animation_limit_before_publication(self):
        class FalseDict(dict):
            def __bool__(self):
                return False

        archive = self.archive_with({})
        for kind in (dict, FalseDict):
            with self.subTest(kind=kind.__name__):
                dest = self.root / kind.__name__
                with self.assertRaises(RigError) as caught:
                    rig_package.restore_rig(archive, dest, limits=kind(fps=10))
                self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_ANIMATION')
                self.assertFalse(dest.exists())
                self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_restore_snapshots_only_supplied_limits(self):
        archive = self.archive_with({})
        requested = {'fps': 24}
        merge = rig_package.merge_limits

        def change_after_validation(overrides):
            result = merge(overrides)
            requested['fps'] = 10
            return result

        with (patch.object(rig_package, 'merge_limits', side_effect=change_after_validation),
              patch.object(rig_package, 'load_rig', wraps=rig_package.load_rig) as load):
            rig_package.restore_rig(archive, self.root / 'out', limits=requested)
        self.assertEqual(load.call_args.kwargs['limits'], {'fps': 24})

    def test_partial_and_unknown_limits(self):
        archive = self.archive_with({})
        rig_package.restore_rig(archive, self.root / 'out', limits={'fps': 24})
        for limits in ({'archve_bytes': 123}, [('fps', 24)]):
            with self.subTest(limits=limits):
                with self.assertRaises(RigError) as caught:
                    rig_package.restore_rig(archive, self.root / 'other', limits=limits)
                self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT')

    def test_ordinary_archive_bytes_stable(self):
        a, b = self.root / 'a.zip', self.root / 'b.zip'
        rig_package.package_rig(self.rig.root, a)
        rig_package.package_rig(self.rig.root, b)
        self.assertEqual(a.read_bytes(), b.read_bytes())
