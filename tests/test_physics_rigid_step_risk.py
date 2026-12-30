"""Offline rigid-step risk advisory tests; no solver behavior is claimed."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from physics_backend_example import build_inputs
from physics_rigid_step_risk import analyze_step


def scene(*, rotation=(0, 0, 0, 1), fixed_step=(1, 10)):
    world, _ = build_inputs(backend='pybullet', frames=25)
    world['solver']['fixed_step'] = dict(numerator=fixed_step[0], denominator=fixed_step[1])
    sphere, box = world['bodies']
    sphere['transform']['translation'] = [-2, 0, 0]
    sphere['linear_velocity'] = [0, 0, 0]
    box['transform']['translation'] = [0, 0, 0]
    box['transform']['rotation'] = list(rotation)
    box['colliders'][0]['shape'] = dict(type='box', size=[.1, 2, 2])
    return world


def state(x, y=0, z=0):
    return {'translation': [x, y, z], 'rotation': [0, 0, 0, 1]}


class RigidStepRiskTests(unittest.TestCase):
    def analyze(self, world, before, after, **kwargs):
        return analyze_step(world, before, after, **kwargs)

    def test_crossing_thin_rotated_slab_reports_geometry_clock_and_motion(self):
        # A quarter turn makes the thin local X dimension run along world Y.
        world = scene(rotation=(0, 0, 2**-.5, 2**-.5))
        result = self.analyze(world, {'ball': state(-2)}, {'ball': state(2)})
        self.assertEqual(len(result['findings']), 1)
        finding = result['findings'][0]
        self.assertEqual(finding['body_id'], 'ball')
        self.assertEqual(finding['sphere_collider_id'], 'ball-collider')
        self.assertEqual(finding['box_body_id'], 'floor')
        self.assertEqual(finding['box_collider_id'], 'floor-collider')
        self.assertEqual(finding['step_duration'], {'numerator': 1, 'denominator': 10})
        self.assertEqual(finding['displacement'], [4, 0, 0])
        self.assertAlmostEqual(finding['thickness'], .1)
        self.assertIn('constant-velocity', result['assumptions'])
        self.assertIn('rotation', ' '.join(result['limitations']).lower())
        self.assertIn('filter', ' '.join(result['limitations']).lower())

    def test_grazing_contact_is_flagged_conservatively(self):
        world = scene()
        # Expanded sphere versus box grazes at y=1.5 (half depth plus radius).
        result = self.analyze(world, {'ball': state(-2, 1.5)}, {'ball': state(2, 1.5)})
        self.assertTrue(result['findings'])

    def test_motion_away_from_surface_is_not_reported(self):
        world = scene()
        result = self.analyze(world, {'ball': state(-2)}, {'ball': state(-1)})
        self.assertEqual(result['findings'], [])

    def test_initial_overlap_is_not_a_tunneling_warning(self):
        world = scene()
        result = self.analyze(world, {'ball': state(0)}, {'ball': state(2)})
        self.assertEqual(result['findings'], [])

    def test_smaller_step_with_sampled_encounter_does_not_warn(self):
        world = scene(fixed_step=(1, 20))
        result = self.analyze(world, {'ball': state(-2)}, {'ball': state(0)})
        self.assertEqual(result['findings'], [])

    def test_candidate_work_is_bounded(self):
        world = scene()
        # Add another fixed box to exceed an explicit candidate budget.
        extra = deepcopy(world['bodies'][1])
        extra.update(id='wall-2')
        extra['colliders'][0]['id'] = 'wall-2-collider'
        world['bodies'].append(extra)
        result = self.analyze(world, {'ball': state(-2)}, {'ball': state(2)}, candidate_limit=1)
        self.assertLessEqual(result['candidates_examined'], 1)
        self.assertTrue(result['truncated'])


if __name__ == '__main__':
    unittest.main()
