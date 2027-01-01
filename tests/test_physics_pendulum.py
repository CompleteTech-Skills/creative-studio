from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_pendulum import simulate_pendulum


def transform(translation=(0, 0, 0), rotation=(0, 0, 0, 1)):
    return {'translation': list(translation), 'rotation': list(rotation)}


def inputs(*, pivot=(0, 0, 0), axis=(0, 0, 1), length=1.0, angle=0.12):
    # Axis Z gives the XY plane; axis X gives its rotated YZ plane.
    if axis == (1, 0, 0):
        offset = (0, -length * math.cos(angle), -length * math.sin(angle))
        rotation = (math.sin(angle / 2), 0, 0, math.cos(angle / 2))
    else:
        offset = (length * math.sin(angle), -length * math.cos(angle), 0)
        rotation = (0, 0, math.sin(angle / 2), math.cos(angle / 2))
    bodies = [
        {'id': 'pivot', 'category': 'rigid-body', 'mode': 'static', 'authority': 'static',
         'parent': None, 'asset': None, 'transform': transform(pivot), 'mass': {'kilograms': 0},
         'linear_velocity': [0, 0, 0], 'angular_velocity': [0, 0, 0], 'colliders': []},
        {'id': 'bob', 'category': 'rigid-body', 'mode': 'dynamic', 'authority': 'physics',
         'parent': None, 'asset': None, 'transform': transform(tuple(pivot[i] + offset[i] for i in range(3)), rotation),
         'mass': {'kilograms': 2}, 'linear_velocity': [0, 0, 0], 'angular_velocity': [0, 0, 0], 'colliders': []},
    ]
    joints = [{
        'id': 'hinge', 'type': 'hinge', 'body_a': 'pivot', 'body_b': 'bob',
        'anchor_a': transform(), 'anchor_b': transform((0, length, 0)),
        'axis': list(axis), 'limits': [-math.pi, math.pi], 'stiffness': 0,
        'damping': 0, 'motor_velocity': 0, 'motor_max_force': 0,
        'collide_connected': False,
    }]
    return bodies, joints


def run(*, pivot=(0, 0, 0), axis=(0, 0, 1), length=1.0, angle=0.12,
        fixed_step=Fraction(1, 120), output_rate=Fraction(30), duration=Fraction(2)):
    bodies, joints = inputs(pivot=pivot, axis=axis, length=length, angle=angle)
    return simulate_pendulum(bodies=bodies, joints=joints, gravity=[0, -9.81, 0],
                             fixed_step=fixed_step, output_rate=output_rate, duration=duration)


def rotate(q, v):
    x, y, z, w = q
    # q * (v, 0) * conjugate(q), in scalar-last convention.
    uv = (y*v[2]-z*v[1], z*v[0]-x*v[2], x*v[1]-y*v[0])
    uuv = (y*uv[2]-z*uv[1], z*uv[0]-x*uv[2], x*uv[1]-y*uv[0])
    return [v[i] + 2*(w*uv[i] + uuv[i]) for i in range(3)]

def seconds(sample):
    return Fraction(sample['time']['numerator'], sample['time']['denominator'])


class PhysicsPendulumTests(unittest.TestCase):
    def test_translated_pivot_and_rotated_hinge_plane_keep_anchors_coincident(self):
        result = run(pivot=(3.5, -2.0, 4.25), axis=(1, 0, 0))
        self.assertEqual(result['body_ids'], ['pivot', 'bob'])
        self.assertEqual(result['solver']['integrator'], 'semi-implicit-euler')
        self.assertEqual(result['solver']['fixed_step'], {'numerator': 1, 'denominator': 120})
        self.assertGreater(len(result['samples']), 2)
        for sample in result['samples']:
            self.assertIsInstance(sample['time']['numerator'], int)
            self.assertIsInstance(sample['time']['denominator'], int)
            pivot, bob = sample['bodies']
            self.assertEqual((pivot['id'], bob['id']), ('pivot', 'bob'))
            self.assertAlmostEqual(pivot['translation'][0], 3.5, places=10)
            self.assertAlmostEqual(pivot['translation'][1], -2.0, places=10)
            self.assertAlmostEqual(pivot['translation'][2], 4.25, places=10)
            local_b = rotate(bob['rotation'], [0, 1, 0])
            anchor_b = [bob['translation'][i] + local_b[i] for i in range(3)]
            self.assertLess(math.dist(pivot['translation'], anchor_b), 1e-9)
            self.assertAlmostEqual(math.dist(pivot['translation'], bob['translation']), 1.0, places=9)

    def test_small_angle_period_matches_analytic_pendulum(self):
        length, gravity = 1.4, 9.81
        expected = 2 * math.pi * math.sqrt(length / gravity)
        result = run(length=length, angle=0.025, fixed_step=Fraction(1, 600),
                     output_rate=Fraction(600), duration=Fraction(5))
        samples = result['samples']
        xs = [s['bodies'][1]['translation'][0] for s in samples]
        times = [float(seconds(s)) for s in samples]
        peaks = [times[i] for i in range(1, len(xs) - 1)
                 if xs[i] > 0 and xs[i] > xs[i-1] and xs[i] >= xs[i+1]]
        measured = peaks[1] - peaks[0]
        self.assertLess(abs(measured - expected) / expected, 0.015)

    def test_energy_drift_is_bounded_and_refines_with_step(self):
        coarse = run(fixed_step=Fraction(1, 60), output_rate=Fraction(60), duration=Fraction(8))
        fine = run(fixed_step=Fraction(1, 240), output_rate=Fraction(60), duration=Fraction(8))
        def energy_range(result):
            energy = []
            for sample in result['samples']:
                pivot, bob = sample['bodies']
                dy = bob['translation'][1] - pivot['translation'][1]
                speed = math.hypot(*bob['linear_velocity'])
                energy.append(0.5 * 2 * speed * speed + 2 * 9.81 * dy)
            return max(energy) - min(energy)
        coarse_drift, fine_drift = energy_range(coarse), energy_range(fine)
        self.assertLess(coarse_drift, 0.15)
        self.assertLess(fine_drift, coarse_drift * 0.4)

    def test_output_rate_preserves_common_exact_sample_times_and_states(self):
        slow = run(fixed_step=Fraction(1, 120), output_rate=Fraction(30), duration=Fraction(1))
        fast = run(fixed_step=Fraction(1, 120), output_rate=Fraction(60), duration=Fraction(1))
        a = {seconds(s): s['bodies'] for s in slow['samples']}
        b = {seconds(s): s['bodies'] for s in fast['samples']}
        for time in sorted(set(a) & set(b)):
            self.assertEqual(a[time], b[time])
        self.assertEqual(slow['solver']['fixed_step'], fast['solver']['fixed_step'])

    def test_rejects_misaligned_initial_anchor_and_axis_parallel_to_arm(self):
        cases = []
        bodies, joints = inputs()
        bodies[1]['transform']['translation'][0] += 0.1
        cases.append((bodies, joints))
        bodies, joints = inputs()
        joints[0]['axis'] = [0, 1, 0]
        cases.append((bodies, joints))
        for bodies, joints in cases:
            with self.subTest(joint=joints[0]):
                with self.assertRaises(ValueError):
                    simulate_pendulum(bodies=bodies, joints=joints, gravity=[0, -9.81, 0],
                                      fixed_step=Fraction(1, 120), output_rate=Fraction(30),
                                      duration=Fraction(1))

    def test_rejects_unsupported_joint_and_body_settings(self):
        changes = [
            lambda bodies, joints: joints[0].update(motor_velocity=0.5),
            lambda bodies, joints: joints[0].update(break_force=100),
            lambda bodies, joints: joints[0].update(collide_connected=True),
            lambda bodies, joints: joints[0].update(axis=[0, 0, 0]),
            lambda bodies, joints: bodies[0].update(mode='dynamic'),
            lambda bodies, joints: bodies[1].update(mode='static'),
        ]
        for change in changes:
            bodies, joints = inputs()
            change(bodies, joints)
            with self.subTest(change=change), self.assertRaises(ValueError):
                simulate_pendulum(bodies=bodies, joints=joints, gravity=[0, -9.81, 0],
                                  fixed_step=Fraction(1, 120), output_rate=Fraction(30), duration=Fraction(1))


if __name__ == '__main__':
    unittest.main()
