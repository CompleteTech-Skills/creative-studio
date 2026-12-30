"""Semantic, read-only comparisons of studio-project files."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'studio_diff.py'


def project(targets):
    return dict(schema_version=1, kind='studio-project', project_id='demo', targets=targets)


def target(identifier, *, stage='opencad', depends=(), inputs=(), outputs=()):
    return dict(id=identifier, stage=stage, depends_on=list(depends), inputs=list(inputs),
                outputs=list(outputs) or ['out/' + identifier],
                resources=dict(max_memory_bytes=1024, max_seconds=60))


class StudioDiffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def tree(self, folder, targets, files=None):
        root = self.root / folder
        root.mkdir(parents=True)
        for name, content in (files or {}).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (root / 'studio-project.json').write_text(json.dumps(project(targets)), encoding='utf-8')
        return root / 'studio-project.json'

    def compare(self, old, new, *options):
        return subprocess.run([sys.executable, str(SCRIPT), '--old', str(old), '--new', str(new), *options],
                              cwd=ROOT, text=True, capture_output=True, check=False)

    def report(self, old, new):
        result = self.compare(old, new, '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @staticmethod
    def rows(report):
        rows = report['targets']
        return {row['id']: row for row in rows}

    def test_relocated_identical_trees_are_clean(self):
        specs = [target('source', inputs=['src/model.step'])]
        old = self.tree('old', specs, {'src/model.step': b'same'})
        new = self.tree('new', specs, {'src/model.step': b'same'})
        rows = self.rows(self.report(old, new))
        self.assertEqual(rows['source']['status'], 'clean')
        self.assertEqual(rows['source'].get('direct_causes', []), [])

    def test_reordered_target_lists_produce_identical_json(self):
        specs = [target('a'), target('b', depends=['a'])]
        old = self.tree('old', specs)
        new = self.tree('new', list(reversed(specs)))
        self.assertEqual(self.compare(old, new, '--json').stdout, self.compare(new, old, '--json').stdout)

    def test_reordered_dependencies_and_outputs_remain_clean(self):
        before = [target('left'), target('right'),
                  target('join', depends=['left', 'right'], outputs=['out/first', 'out/second']),
                  target('downstream', depends=['join'])]
        after = [target('left'), target('right'),
                 target('join', depends=['right', 'left'], outputs=['out/second', 'out/first']),
                 target('downstream', depends=['join'])]
        old = self.tree('old', before)
        new = self.tree('new', after)
        rows = self.rows(self.report(old, new))
        self.assertEqual(rows['join']['change'], 'unchanged')
        self.assertEqual(rows['join']['status'], 'clean')
        self.assertEqual(rows['join']['changed_fields'], [])
        self.assertEqual(rows['downstream']['status'], 'clean')

    def test_changed_source_marks_diamond_direct_cause_and_downstream_only(self):
        specs = [target('root', inputs=['src/input']), target('left', depends=['root']),
                 target('right', depends=['root']), target('join', depends=['left', 'right']),
                 target('sibling', inputs=['src/other'])]
        old = self.tree('old', specs, {'src/input': b'before', 'src/other': b'stable'})
        new = self.tree('new', specs, {'src/input': b'after', 'src/other': b'stable'})
        rows = self.rows(self.report(old, new))
        self.assertEqual([key for key, row in rows.items() if row['status'] == 'stale'],
                         ['join', 'left', 'right', 'root'])
        self.assertEqual(rows['root']['direct_causes'], ['input_hash_changed:src/input'])
        for name in ('left', 'right', 'join'):
            self.assertFalse(rows[name]['direct_causes'])
            self.assertTrue(rows[name].get('downstream_causes'))
        self.assertEqual(rows['sibling']['status'], 'clean')

    def test_added_removed_and_modified_targets_are_distinguished(self):
        old = self.tree('old', [target('same', stage='rig'), target('removed')])
        new = self.tree('new', [target('same', stage='lookdev'), target('added')])
        rows = self.rows(self.report(old, new))
        self.assertEqual(rows['added']['change'], 'added')
        self.assertEqual(rows['removed']['change'], 'removed')
        self.assertEqual(rows['same']['change'], 'modified')

    def test_resources_outputs_and_dependencies_are_compared(self):
        before = [target('base'), target('child', depends=['base'])]
        after = [target('base', outputs=['out/revised']), target('child')]
        after[0]['resources']['max_seconds'] = 120
        old = self.tree('old-spec', before)
        new = self.tree('new-spec', after)
        rows = self.rows(self.report(old, new))
        self.assertEqual(rows['base']['changed_fields'], ['resources', 'outputs'])
        self.assertEqual(rows['child']['changed_fields'], ['depends_on'])

    def test_removed_dependency_is_reported_and_cycle_is_a_clear_failure(self):
        old = self.tree('old', [target('base'), target('child', depends=['base'])])
        new = self.tree('new', [target('child')])
        rows = self.rows(self.report(old, new))
        self.assertEqual(rows['base']['change'], 'removed')
        self.assertEqual(rows['child']['change'], 'modified')
        self.assertEqual(rows['child']['direct_causes'], ['depends_on_changed'])
        cyclic = self.tree('cycle', [target('a', depends=['b']), target('b', depends=['a'])])
        result = self.compare(cyclic, old, '--json')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('cyclic', (result.stderr + result.stdout).lower())

    def test_missing_and_unsafe_project_inputs_fail_without_traceback(self):
        good = self.tree('good', [target('x')])
        missing = self.root / 'missing.json'
        result = self.compare(missing, good, '--json')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr + result.stdout)
        missing_input = self.tree('missing-input', [target('x', inputs=['src/missing'])])
        result = self.compare(missing_input, good, '--json')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('src/missing', result.stderr + result.stdout)
        outside = self.root / 'outside'
        outside.write_bytes(b'payload')
        unsafe = self.tree('unsafe', [target('x', inputs=['../outside'])])
        result = self.compare(unsafe, good, '--json')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr + result.stdout)

    def test_text_output_is_readable(self):
        old = self.tree('old', [target('x', stage='rig')])
        new = self.tree('new', [target('x', stage='lookdev')])
        result = self.compare(old, new)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('x', result.stdout)
        self.assertIn('modified', result.stdout.lower())


if __name__ == '__main__':
    unittest.main()
