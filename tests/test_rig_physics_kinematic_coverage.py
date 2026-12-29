"""Offline coverage of the Scene3D kinematic translation boundary."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_backend_example import build_inputs
from physics_contracts import validate_contract
from physics_rigid import compile_motion, sample_translation
from scene3d_contracts import validate_document
from scene3d_example import PROVENANCE


class KinematicCoverageTests(unittest.TestCase):
    def setUp(self):
        self.world, _ = build_inputs(backend='pybullet')
        self.world['frame_range']['end'] = 4
        self.world['fps'] = dict(numerator=30000, denominator=1001)
        self.world['solver']['fixed_step'] = dict(numerator=1, denominator=20)
        self.world['solver']['substeps'] = 2
        self.body = self.world['bodies'][1]
        self.body.update(mode='kinematic', authority='animation', animation='floor-motion')
        self.world['assets'].append(dict(id='floor-motion', version='1.0.0', kind='animation',
                                         path='floor-motion.json', sha256='0' * 64))
        validate_contract(self.world)
        self.clip = dict(schema_version=1, kind='scene3d-animation', id='floor-motion',
                         version='1.0.0', duration_frames=100,
                         fps=dict(numerator=240, denominator=1),
                         tracks=[dict(target=self.body['id'], property='translation',
                                      interpolation='linear', keys=[
                                          dict(frame=0, value=[0, -.1, 0]),
                                          dict(frame=12, value=[.1, -.1, 0]),
                                          dict(frame=30, value=[.2, -.1, 0])])],
                         bindings=[], dependencies=[], provenance=deepcopy(PROVENANCE))
        validate_document(self.clip, 'animation')

    def compile(self):
        return compile_motion(self.body, self.clip, self.world,
                              lambda condition, message: self.assertTrue(condition, message))

    def test_last_solver_substep_requires_track_coverage(self):
        fps = Fraction(self.world['fps']['numerator'], self.world['fps']['denominator'])
        step = Fraction(self.world['solver']['fixed_step']['numerator'],
                        self.world['solver']['fixed_step']['denominator']) / self.world['solver']['substeps']
        presentation = Fraction(self.world['frame_range']['end'] - 1, 1) / fps
        quotient = presentation / step
        count = (quotient.numerator + quotient.denominator - 1) // quotient.denominator
        required = count * step
        self.assertEqual(presentation, Fraction(1001, 10000))
        self.assertEqual(required, Fraction(1, 8))
        self.assertLess((count - 1) * step, presentation)
        self.assertLess(presentation, required)
        motion = self.compile()
        self.assertEqual(sample_translation(motion, required), [.2, -.1, 0])

        # Frame 29 covers the final presentation but falls short of the required step,
        # despite the much longer declared clip duration.
        self.clip['tracks'][0]['keys'][-1]['frame'] = 29
        validate_document(self.clip, 'animation')
        self.assertLess(presentation, Fraction(29, 240))
        self.assertLess(Fraction(29, 240), required)
        with self.assertRaisesRegex(AssertionError, 'cover the complete requested time range'):
            self.compile()

    def test_step_linear_and_source_independence(self):
        self.clip['tracks'][0]['interpolation'] = 'step'
        step_motion = self.compile()
        self.assertEqual(sample_translation(step_motion, Fraction(12, 240) - Fraction(1, 10000)), [0, -.1, 0])
        self.assertEqual(sample_translation(step_motion, Fraction(12, 240)), [.1, -.1, 0])
        self.clip['tracks'][0]['interpolation'] = 'linear'
        linear_motion = self.compile()
        self.assertEqual(sample_translation(linear_motion, Fraction(6, 240)), [.05, -.1, 0])
        self.clip['fps']['numerator'] = 1
        self.clip['tracks'][0]['keys'][1]['value'][0] = 9
        self.clip['tracks'][0]['keys'].clear()
        self.body['transform']['translation'][0] = 10
        self.assertEqual(sample_translation(step_motion, Fraction(12, 240)), [.1, -.1, 0])
        self.assertEqual(sample_translation(linear_motion, Fraction(6, 240)), [.05, -.1, 0])

    def test_initial_translation_must_match(self):
        self.body['transform']['translation'] = [1, -.1, 0]
        with self.assertRaisesRegex(AssertionError, 'initial pose differs'):
            self.compile()


if __name__ == '__main__':
    unittest.main()
