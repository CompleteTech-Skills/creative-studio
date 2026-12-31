"""Content and tool bound stage keys in read-only studio build previews."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_build


def target(identifier, stage, *, deps=(), inputs=(), outputs=()):
    return dict(id=identifier, stage=stage, depends_on=list(deps), inputs=list(inputs),
                outputs=list(outputs), resources=dict(max_memory_bytes=1024, max_seconds=60))


def project():
    return dict(schema_version=1, kind='studio-project', project_id='keys', targets=[
        target('root', 'opencad', inputs=['source/model.step'], outputs=['out/root.step']),
        target('left', 'rig', deps=['root'], inputs=['out/root.step'], outputs=['out/left.glb']),
        target('right', 'lookdev', inputs=['source/look.json'], outputs=['out/right.glb']),
        target('finish', 'export_bundle', deps=['left'], inputs=['source/manifest.json'],
               outputs=['out/finish.zip']),
    ])


def keys(plan):
    return {stage['target']: stage.get('key') for stage in plan['stages']}


class StudioBuildKeyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'source').mkdir()
        (self.root / 'out').mkdir()
        for name, content in (('model.step', b'model-v1'), ('look.json', b'look'),
                              ('manifest.json', b'manifest')):
            (self.root / 'source' / name).write_bytes(content)
        (self.root / 'out/root.step').write_bytes(b'root-output-v1')
        (self.root / 'out/left.glb').write_bytes(b'left-output-v1')

    def plan(self, root=None, versions=None):
        return studio_build.plan_build(project(), root or self.root, tool_versions=versions or {
            'opencad': 'cad-1', 'rig': 'rig-1', 'lookdev': 'look-1', 'export_bundle': 'zip-1'})

    def test_identical_projects_at_different_roots_have_same_keys(self):
        other = Path(self.temp.name) / 'copy'
        for relative in ('source/model.step', 'source/look.json', 'source/manifest.json',
                         'out/root.step', 'out/left.glb'):
            destination = other / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((self.root / relative).read_bytes())
        self.assertEqual(keys(self.plan()), keys(self.plan(other)))

    def test_explicit_tool_version_changes_own_key_only_until_output_bytes_change(self):
        before = keys(self.plan())
        after = keys(self.plan(versions={'opencad': 'cad-2', 'rig': 'rig-1',
                                         'lookdev': 'look-1', 'export_bundle': 'zip-1'}))
        self.assertNotEqual(before['root'], after['root'])
        self.assertEqual(before['left'], after['left'])
        self.assertEqual(before['right'], after['right'])

    def test_same_size_input_edit_changes_key(self):
        before = keys(self.plan())
        (self.root / 'source/model.step').write_bytes(b'model-v2')
        after = keys(self.plan())
        self.assertNotEqual(before['root'], after['root'])

    def test_verified_prerequisite_bytes_bind_downstream_key(self):
        (self.root / 'out/root.step').write_bytes(b'fresh-a')
        before = keys(self.plan())
        (self.root / 'out/root.step').write_bytes(b'fresh-b')
        after = keys(self.plan())
        self.assertNotEqual(before['left'], after['left'])
        self.assertEqual(before['right'], after['right'])

    def test_pending_upstream_rebuild_leaves_downstream_key_unresolved(self):
        output = self.root / 'out/root.step'
        before = keys(self.plan())
        self.assertTrue(before['left'])
        self.assertTrue(before['finish'])
        (self.root / 'source/model.step').write_bytes(b'model-v2')
        output.unlink()  # The rebuild is pending; no fresh prerequisite bytes exist.
        pending = keys(self.plan())
        self.assertIsNone(pending['left'])
        self.assertIsNone(pending['finish'])
        self.assertEqual(before['right'], pending['right'])
        output.write_bytes(b'root-output-v2')
        fresh = keys(self.plan())
        self.assertTrue(fresh['left'])
        self.assertTrue(fresh['finish'])
        self.assertNotEqual(before['left'], fresh['left'])


    def test_roles_and_dependency_owners_are_distinct_for_matching_basenames(self):
        root = self.root / 'collision'
        (root / 'external').mkdir(parents=True)
        (root / 'a').mkdir()
        (root / 'b').mkdir()
        (root / 'external/shared.dat').write_bytes(b'same-bytes')
        (root / 'a/shared.dat').write_bytes(b'same-bytes')
        (root / 'b/shared.dat').write_bytes(b'same-bytes')
        (root / 'out').mkdir()

        def graph(alpha_path):
            beta_path = 'b/shared.dat' if alpha_path == 'a/shared.dat' else 'a/shared.dat'
            return dict(schema_version=1, kind='studio-project', project_id='collision', targets=[
                target('alpha', 'opencad', outputs=[alpha_path]),
                target('beta', 'lookdev', outputs=[beta_path]),
                target('join', 'export_bundle', deps=['alpha', 'beta'],
                       inputs=['external/shared.dat'], outputs=['out/result.zip']),
            ])

        versions = {'opencad': 'cad-1', 'lookdev': 'look-1', 'export_bundle': 'zip-1'}
        first = studio_build.plan_build(graph('a/shared.dat'), root, tool_versions=versions)
        second = studio_build.plan_build(graph('b/shared.dat'), root, tool_versions=versions)
        first_key = next(stage['key'] for stage in first['stages'] if stage['target'] == 'join')
        second_key = next(stage['key'] for stage in second['stages'] if stage['target'] == 'join')
        self.assertNotEqual(first_key, second_key)


if __name__ == '__main__':
    unittest.main()
