"""Lighting continuity compares exact Scene3D evaluator boundary states."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from continuity_lighting import compare_lighting
from scene3d_evaluate import evaluate_scene
from scene3d_example import build_example, node


class ContinuityLightingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.bundle = build_example(self.root)
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']
        parent = node('lamp-parent', 'group', 'root')
        parent['transform']['translation'] = [0, 0, 0]
        lamp = node('key', 'light', 'lamp-parent')
        lamp['light'] = dict(type='point', color=[1, 1, 1], intensity=10)
        self.scene['nodes'].extend([parent, lamp])
        self.scene['lights'] = ['key']

    def state(self, frame=0):
        return evaluate_scene(self.bundle, 'example-scene', 'example-shot', frame)

    @staticmethod
    def compare(before, after, exceptions=()):
        link = dict(link_id='cut-1', outgoing_shot_id='shot-a', incoming_shot_id='shot-b',
                    entity_mapping={})
        rule = dict(rule_id='lighting-continuity', semantic_version='1.0.0', aspect='lighting',
                    severity='warning', tolerance=0)
        return compare_lighting(before, after, link, rule, exceptions), link, rule

    def test_evaluated_animated_intensity_reset_is_bound_to_boundary_and_hashes(self):
        self.shot['tracks'] = [dict(target='key', property='light_intensity', interpolation='step',
                                    keys=[dict(frame=0, value=10), dict(frame=12, value=0)])]
        before, after = self.state(11), self.state(12)
        result, _, _ = self.compare(before, after)
        self.assertEqual(result['status'], 'inconsistent')
        finding = result['findings'][0]
        self.assertEqual(finding['continuity_link'], 'cut-1')
        self.assertEqual(finding['rule'], 'lighting-continuity')
        self.assertEqual(finding['frame'], after['frame'])
        self.assertEqual(set(finding['source_hashes']), {'before', 'after'})

    def test_parent_motion_and_environment_digest_are_world_lighting_changes(self):
        self.shot['tracks'] = [dict(target='lamp-parent', property='translation', interpolation='step',
                                    keys=[dict(frame=0, value=[0, 0, 0]),
                                          dict(frame=12, value=[3, 0, 0])])]
        before = self.state(11)
        moved = self.state(12)
        result, _, _ = self.compare(before, moved)
        self.assertEqual(result['status'], 'inconsistent')
        self.bundle['documents']['example-scene.json']['world']['environment'] = deepcopy(
            self.scene['dependencies'][0])
        env_a = self.state(0)
        self.bundle['documents']['example-scene.json']['world']['environment']['sha256'] = 'b' * 64
        env_b = self.state(0)
        env_result, _, _ = self.compare(env_a, env_b)
        self.assertEqual(env_result['status'], 'inconsistent')

    def test_reordered_nodes_and_exposure_only_do_not_reset_world_lighting(self):
        before = self.state(0)
        self.scene['nodes'] = list(reversed(self.scene['nodes']))
        self.shot['tracks'] = [dict(target='world', property='world_exposure', interpolation='step',
                                    keys=[dict(frame=0, value=0), dict(frame=12, value=2)])]
        after = self.state(12)
        result, _, _ = self.compare(before, after)
        self.assertEqual(result['status'], 'consistent')
        self.assertTrue(result['exposure']['changed'])

    def test_exception_applies_only_to_authorized_cut_scope(self):
        self.shot['tracks'] = [dict(target='key', property='light_intensity', interpolation='step',
                                    keys=[dict(frame=0, value=10), dict(frame=12, value=0)])]
        before, after = self.state(11), self.state(12)
        _, link, rule = self.compare(before, after)
        exception = dict(exception_id='approved-cut-change',
                         rule=dict(id='lighting-continuity', version='1.0.0',
                                   path='rules/lighting.json', sha256='a' * 64,
                                   kind='continuity-rule'),
                         scope=dict(shot_ids=['shot-a', 'shot-b'],
                                    start=dict(numerator=12, denominator=1),
                                    end=dict(numerator=13, denominator=1)))
        result, _, _ = self.compare(before, after, [exception])
        self.assertEqual(result['status'], 'consistent')
        out_of_scope = deepcopy(exception)
        out_of_scope['scope']['shot_ids'] = ['shot-a']
        result, _, _ = self.compare(before, after, [out_of_scope])
        self.assertEqual(result['status'], 'inconsistent')
        self.assertEqual(link['link_id'], 'cut-1')


if __name__ == '__main__':
    unittest.main()
