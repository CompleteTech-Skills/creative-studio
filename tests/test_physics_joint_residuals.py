"""Sampled canonical PhysicsJoint anchor residuals; no solver is exercised."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from physics_joint_residuals import measure_joint_residuals


def transform(translation=(0, 0, 0), rotation=(0, 0, 0, 1)):
    return {'translation': list(translation), 'rotation': list(rotation)}


def z_rotation(angle):
    return (0, 0, math.sin(angle / 2), math.cos(angle / 2))


def sample(frame, a, b):
    return {'frame': frame, 'bodies': {'a': a, 'b': b}}


def joint(kind='hinge', anchor_a=None, anchor_b=None, axis=(0, 0, 1)):
    return {'id': 'joint-1', 'type': kind, 'body_a': 'a', 'body_b': 'b',
            'anchor_a': anchor_a or transform(), 'anchor_b': anchor_b or transform(),
            'axis': list(axis)}


class PhysicsJointResidualTests(unittest.TestCase):
    def test_analytically_swinging_pendulum_keeps_hinge_anchor_and_axis(self):
        poses = []
        for frame, angle in enumerate((0.0, .35, -.8, 1.2)):
            poses.append(sample(frame, transform(),
                                transform((-math.sin(angle), math.cos(angle), 0), z_rotation(angle))))
        result = measure_joint_residuals(
            {'joints': [joint(anchor_b=transform((0, -1, 0)))]}, poses)
        row = result['joints'][0]
        self.assertEqual(row['id'], 'joint-1')
        self.assertEqual(row['type'], 'hinge')
        self.assertAlmostEqual(row['worst']['anchor_separation_m']['value'], 0, places=12)
        self.assertAlmostEqual(row['worst']['hinge_axis_misalignment_rad']['value'], 0, places=12)

    def test_offset_hinge_door_and_fixed_ball_metrics(self):
        door = sample(3, transform(), transform((2, -1, 0), z_rotation(math.pi / 2)))
        hinge = joint(anchor_a=transform((2, 0, 0)), anchor_b=transform((1, 0, 0)))
        result = measure_joint_residuals({'joints': [hinge]}, [door])
        self.assertAlmostEqual(result['joints'][0]['samples'][0]['anchor_separation_m'], 0, places=12)

        fixed = joint('fixed', transform((1, 0, 0)), transform())
        fixed['id'] = 'fixed-1'
        ball = joint('ball', transform((1, 0, 0)), transform())
        ball['id'] = 'ball-1'
        posed = sample(0, transform(), transform((1, 0, 0), z_rotation(.4)))
        result = measure_joint_residuals({'joints': [fixed, ball]}, [posed])
        self.assertAlmostEqual(result['joints'][0]['samples'][0]['anchor_separation_m'], 0, places=12)
        self.assertAlmostEqual(result['joints'][0]['samples'][0]['rotation_error_rad'], .4, places=12)
        self.assertNotIn('rotation_error_rad', result['joints'][1]['samples'][0])

    def test_rigid_comotion_and_global_rigid_transform_invariance(self):
        j = joint('fixed', transform((1, 0, 0)), transform())
        base = sample(8, transform(), transform((1, 0, 0)))
        moved = sample(8, transform((5, -2, 3), z_rotation(.7)),
                       transform((5 + math.cos(.7), -2 + math.sin(.7), 3), z_rotation(.7)))
        first = measure_joint_residuals({'joints': [j]}, [base])['joints'][0]['samples'][0]
        second = measure_joint_residuals({'joints': [j]}, [moved])['joints'][0]['samples'][0]
        self.assertAlmostEqual(first['anchor_separation_m'], 0, places=12)
        self.assertAlmostEqual(second['anchor_separation_m'], first['anchor_separation_m'], places=12)
        self.assertAlmostEqual(second['rotation_error_rad'], first['rotation_error_rad'], places=12)

    def test_translation_and_axis_errors_report_worst_sample_and_ids(self):
        j = joint(axis=(1, 0, 0), anchor_b=transform())
        poses = [sample(0, transform(), transform()),
                 sample(1, transform(), transform((.03, 0, 0))),
                 sample(2, transform(), transform(rotation=z_rotation(.2)))]
        row = measure_joint_residuals({'joints': [j]}, poses)['joints'][0]
        self.assertEqual(row['id'], 'joint-1')
        self.assertEqual(row['worst']['anchor_separation_m']['frame'], 1)
        self.assertAlmostEqual(row['worst']['anchor_separation_m']['value'], .03)
        self.assertEqual(row['worst']['hinge_axis_misalignment_rad']['frame'], 2)
        self.assertAlmostEqual(row['worst']['hinge_axis_misalignment_rad']['value'], .2)

    def test_rejects_missing_bodies_bad_axes_unsupported_joints_and_sample_bounds(self):
        good = [sample(0, transform(), transform())]
        malformed = [
            (joint(), [{'frame': 0, 'bodies': {'a': transform()}}]),
            (joint('fixed', axis=(0, 0, 0)), good),
            (joint('ball', axis=(0, 0, 0)), good),
            (joint('hinge', axis=(0, 0, 0)), good),
            ({**joint(), 'type': 'prismatic'}, good),
        ]
        for bad_joint, bad_samples in malformed:
            with self.subTest(joint=bad_joint):
                with self.assertRaises(ValueError):
                    measure_joint_residuals({'joints': [bad_joint]}, bad_samples)
        with self.assertRaises(ValueError):
            measure_joint_residuals({'joints': [joint()]}, good * 2, max_samples=1)
        with self.assertRaises(ValueError):
            measure_joint_residuals({'joints': [joint()]}, [])

    def test_preserves_joint_and_body_identifiers(self):
        j = joint('ball')
        j.update(id='door-hinge', body_a='a', body_b='b')
        row = measure_joint_residuals({'joints': [j]}, [sample(7, transform(), transform())])['joints'][0]
        self.assertEqual((row['id'], row['body_a'], row['body_b']), ('door-hinge', 'a', 'b'))


if __name__ == '__main__':
    unittest.main()
