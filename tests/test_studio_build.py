"""Dry-run planning for studio-project build graphs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import studio_build


def target(name, stage, deps=(), inputs=(), outputs=(), resources=None):
    return dict(id=name, stage=stage, depends_on=list(deps), inputs=list(inputs),
                outputs=list(outputs), resources=resources or
                dict(max_memory_bytes=1024, max_seconds=60))


def project():
    return dict(schema_version=1, kind='studio-project', project_id='sample', targets=[
        target('pack', 'export_bundle', ('paint', 'rig'), ('external/manifest.json',),
               ('out/pack.zip',), dict(max_memory_bytes=4096, max_seconds=90)),
        target('rig', 'rig', ('base',), ('external/rig.json',), ('out/rig.glb',)),
        target('paint', 'production2d', ('base',), ('external/paint.json',), ('out/paint.png',)),
        target('base', 'opencad', (), ('external/base.json',), ('out/base.step',)),
        target('unused', 'lookdev', (), ('external/unused.json',), ('out/unused.glb',)),
    ])


class StudioBuildDryRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'external').mkdir()
        for name in ('base', 'rig', 'paint', 'manifest'):
            (self.root / f'external/{name}.json').write_text('{}', encoding='utf-8')
        (self.root / 'out').mkdir()
        (self.root / 'out/base.step').write_bytes(b'previous stage output')

    def test_branched_plan_uses_lexical_topology_and_target_prerequisites(self):
        plan = studio_build.plan_build(project(), self.root, target='pack')
        self.assertEqual(plan['order'], ['base', 'paint', 'rig', 'pack'])
        self.assertEqual([stage['target'] for stage in plan['stages']], plan['order'])
        self.assertNotIn('unused', plan['order'])
        self.assertEqual(plan['jobs'], 4)

    def test_stage_details_include_inputs_outputs_resources_and_unresolved_bytes(self):
        plan = studio_build.plan_build(project(), self.root, target='pack')
        by_id = {stage['target']: stage for stage in plan['stages']}
        pack = by_id['pack']
        self.assertEqual(pack['stage'], 'export_bundle')
        self.assertEqual(pack['depends_on'], ['paint', 'rig'])
        self.assertEqual(pack['resources'], dict(max_memory_bytes=4096, max_seconds=90))
        self.assertEqual(pack['inputs'][0]['path'], 'external/manifest.json')
        self.assertEqual(pack['inputs'][0]['status'], 'existing')
        self.assertEqual(pack['outputs'][0]['path'], 'out/pack.zip')
        self.assertEqual({item['path'] for item in pack['dependency_outputs']},
                         {'out/paint.png', 'out/rig.glb'})
        self.assertIn('unresolved', plan['dependency_bytes'])
        base = next(stage for stage in plan['stages'] if stage['target'] == 'paint')
        self.assertEqual(base['dependency_outputs'][0]['status'], 'existing')

    def test_missing_external_input_is_separate_from_expected_dependency_output(self):
        value = project()
        pack = next(item for item in value['targets'] if item['id'] == 'pack')
        pack['inputs'].append('external/not-yet-provided.json')
        plan = studio_build.plan_build(value, self.root, target='pack')
        by_id = {stage['target']: stage for stage in plan['stages']}
        pack_plan = by_id['pack']
        missing = [item for item in pack_plan['inputs'] if item['path'] == 'external/not-yet-provided.json']
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]['status'], 'missing')
        expected = [item for item in pack_plan['dependency_outputs'] if item['path'] == 'out/rig.glb']
        self.assertEqual(len(expected), 1)
        self.assertEqual(expected[0]['status'], 'missing')
        self.assertEqual(expected[0]['bytes'], 'unresolved')

    def test_default_plans_whole_graph_and_invalid_target_is_rejected(self):
        self.assertEqual(studio_build.plan_build(project(), self.root)['order'],
                         ['base', 'paint', 'rig', 'pack', 'unused'])
        with self.assertRaisesRegex(ValueError, 'target'):
            studio_build.plan_build(project(), self.root, target='absent')

    def test_cycle_is_rejected(self):
        value = project()
        base = next(item for item in value['targets'] if item['id'] == 'base')
        base['depends_on'] = ['pack']
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            studio_build.plan_build(value, self.root)

    def test_jobs_must_be_positive_and_bounded(self):
        for jobs in (0, -1, 65):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                studio_build.plan_build(project(), self.root, jobs=jobs)
        self.assertEqual(studio_build.plan_build(project(), self.root, jobs=1)['jobs'], 1)
        self.assertEqual(studio_build.plan_build(project(), self.root, jobs=64)['jobs'], 64)

    def test_dry_run_cli_does_not_change_files_or_cache_metadata(self):
        source = self.root / 'studio-project.json'
        source.write_text(json.dumps(project()), encoding='utf-8')
        cache = self.root / '.studio-artifact-cache.json'
        cache.write_text('{"sentinel": true}\n', encoding='utf-8')
        before = {path.relative_to(self.root): (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in self.root.rglob('*') if path.is_file()}
        result = studio_build.build_main(['--file', str(source), '--target', 'pack',
                                          '--jobs', '2', '--dry-run'])
        after = {path.relative_to(self.root): (path.read_bytes(), path.stat().st_mtime_ns)
                 for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(result, 0)
        self.assertEqual(after, before)


if __name__ == '__main__':
    unittest.main()
