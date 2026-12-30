"""Read-only planning for declared Studio build outputs."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_clean
from studio_project_contracts import validate_project


def project(outputs=('build/derived.bin',)):
    return {
        'schema_version': 1,
        'kind': 'studio-project',
        'project_id': 'clean-test',
        'targets': [{
            'id': 'build', 'stage': 'production2d', 'depends_on': [],
            'inputs': ['source/original.bin'], 'outputs': list(outputs),
            'resources': {'max_memory_bytes': 1024, 'max_seconds': 60},
        }],
    }


def snapshot(root):
    """Capture names, identity, metadata and bytes without following links."""
    result = {}
    for path in sorted(Path(root).rglob('*')):
        rel = path.relative_to(root).as_posix()
        stat = path.lstat()
        if path.is_symlink():
            value = ('link', os.readlink(path), stat.st_mode, stat.st_ino, stat.st_nlink)
        elif path.is_file():
            value = ('file', path.read_bytes(), stat.st_mode, stat.st_ino, stat.st_nlink)
        else:
            value = ('dir', stat.st_mode, stat.st_ino, stat.st_nlink)
        result[rel] = value
    return result


class StudioCleanPlanningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, relative, contents=b'x'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def plan(self, value):
        return studio_clean.plan_clean(value, self.root)

    def test_only_declared_outputs_count_and_tree_is_unchanged(self):
        self.write('source/original.bin', b'original')
        self.write('build/derived.bin', b'12345')
        self.write('build/other.cache', b'guessing is not allowed')
        self.write('unlisted.bin', b'not declared')
        value = project()
        before = snapshot(self.root)

        result = self.plan(value)

        self.assertEqual(result['files'], ['build/derived.bin'])
        self.assertEqual(result['bytes'], 5)
        self.assertEqual(result['excluded'], [])
        self.assertEqual(value, project())
        self.assertEqual(snapshot(self.root), before)

    def test_protects_inputs_metadata_provenance_and_reviews_even_when_outputs(self):
        self.write('source/original.bin', b'original')
        self.write('studio-project.json', b'project')
        self.write('provenance.json', b'provenance')
        self.write('review/receipt.json', b'review')
        self.write('build/ok.bin', b'ok')
        before = snapshot(self.root)
        value = project(('source/original.bin', 'studio-project.json', 'provenance.json',
                         'review/receipt.json', 'build/ok.bin'))

        result = self.plan(value)

        self.assertEqual(result['files'], ['build/ok.bin'])
        self.assertEqual(result['bytes'], 2)
        excluded = {entry['path']: entry['reason'] for entry in result['excluded']}
        for path in ('source/original.bin', 'studio-project.json', 'provenance.json', 'review/receipt.json'):
            self.assertIn(path, excluded)
            self.assertTrue(excluded[path])
        self.assertEqual(snapshot(self.root), before)

    def test_protects_portable_alias_of_declared_input(self):
        self.write('source/original.bin', b'original')
        before = snapshot(self.root)
        result = self.plan(project(('SOURCE/ORIGINAL.BIN',)))
        self.assertEqual(result['files'], [])
        self.assertEqual(result['bytes'], 0)
        self.assertIn('input', result['excluded'][0]['reason'])
        self.assertEqual(snapshot(self.root), before)

    def test_reports_missing_declared_output(self):
        before = snapshot(self.root)
        result = self.plan(project(('missing.bin',)))
        self.assertEqual(result['files'], [])
        self.assertEqual(result['bytes'], 0)
        self.assertEqual(result['excluded'][0]['path'], 'missing.bin')
        self.assertIn('missing', result['excluded'][0]['reason'].lower())
        self.assertEqual(snapshot(self.root), before)

    def test_rejects_duplicate_output_ownership_without_tree_changes(self):
        self.write('build/derived.bin', b'x')
        value = project(('build/derived.bin', 'build/derived.bin'))
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            self.plan(value)
        self.assertEqual(snapshot(self.root), before)

    def test_symlinked_parent_is_excluded_without_following_outside_project(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        outside_file = Path(outside.name) / 'item.bin'
        outside_file.write_bytes(b'outside')
        (self.root / 'linked').symlink_to(outside.name, target_is_directory=True)
        before = snapshot(self.root)
        outside_before = outside_file.read_bytes()

        result = self.plan(project(('linked/item.bin',)))

        self.assertEqual(result['files'], [])
        self.assertIn('symlink', result['excluded'][0]['reason'].lower())
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(outside_file.read_bytes(), outside_before)

    def test_hard_linked_candidate_is_excluded_as_ambiguous_source(self):
        source = self.write('source/original.bin', b'shared')
        candidate = self.root / 'build' / 'linked.bin'
        candidate.parent.mkdir()
        os.link(source, candidate)
        before = snapshot(self.root)

        result = self.plan(project(('build/linked.bin',)))

        self.assertEqual(result['files'], [])
        self.assertIn('link', result['excluded'][0]['reason'].lower())
        self.assertEqual(snapshot(self.root), before)

    def test_escaping_output_is_rejected_before_planning(self):
        before = snapshot(self.root)
        value = project(('../outside.bin',))
        with self.assertRaises(ValueError):
            validate_project(value)
            self.plan(value)
        self.assertEqual(snapshot(self.root), before)

    def test_validation_failure_does_not_mutate_project_or_tree(self):
        self.write('build/derived.bin', b'123')
        value = project()
        value['targets'][0]['depends_on'] = ['absent']
        original = deepcopy(value)
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            self.plan(value)
        self.assertEqual(value, original)
        self.assertEqual(snapshot(self.root), before)


if __name__ == '__main__':
    unittest.main()
