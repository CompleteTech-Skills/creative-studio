import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import robotics_sim_validate as validation


def link(name, mass, com):
    return dict(link_id=name, mass_kg=mass, com_m=com, principal_inertia_kg_m2=[1, 1, 1])


def hinge(name, parent, child, capacity=20, origin=(0, 0, 0), axis=(0, 1, 0)):
    return dict(joint_id=name, parent_link=parent, child_link=child, origin_m=origin,
                axis=axis, limits_rad=[-1, 1], max_torque_nm=capacity)


class GravityTest(unittest.TestCase):
    def test_mixed_inertia_shortfall(self):
        n = 2**53
        body = link('base', 1, [0, 0, 0])
        body['principal_inertia_kg_m2'] = [0.5, n + 3, n + 4]
        with self.assertRaisesRegex(ValueError, 'impossible principal inertia'):
            validation.gravity_loads([body], [])

    def test_mixed_inertia_equality(self):
        n = 2**53
        body = link('base', 1, [0, 0, 0])
        body['principal_inertia_kg_m2'] = [n + 2, 1.0, n + 1]
        self.assertEqual(validation.gravity_loads([body], []), {})

    def test_margin_before_rounding_capacity_or_demand(self):
        n = 2**53
        for demand, capacity in ((n, n + 1), (n + 1, n + 2), (n + 9, n), (n + 11, n)):
            with self.subTest(demand=demand, capacity=capacity):
                links = [link('base', 1, [0, 0, 0]), link('arm', 1, [demand, 0, 0])]
                joint = hinge('shoulder', 'base', 'arm', capacity)
                result = validation.gravity_loads(links, [joint], (0, 0, -1))['shoulder']
                self.assertEqual(result, dict(demand_nm=float(demand), margin_nm=capacity - demand,
                                              underpowered=demand > capacity))

    def test_one_metre_lever_at_large_integer_coordinates(self):
        x = 2**53
        for origin, center in ((x, x + 1), (x + 1, x)):
            with self.subTest(origin=origin):
                links = [link('base', 1, [x, 0, 0]), link('arm', 1, [center, 0, 0])]
                joint = hinge('shoulder', 'base', 'arm', 0, origin=(origin, 0, 0))
                result = validation.gravity_loads(links, [joint])['shoulder']
                self.assertEqual(result, dict(demand_nm=9.81, margin_nm=-9.81, underpowered=True))

    def test_large_integer_counterweights(self):
        mass = 2**53
        links = [link('base', 1, [0, 0, 0]), link('left', mass, [-1, 0, 0]),
                 link('right', mass + 1, [1, 0, 0])]
        joints = [hinge('first', 'base', 'left', 0), hinge('second', 'left', 'right')]
        result = validation.gravity_loads(links, joints)['first']
        self.assertEqual(result['demand_nm'], 9.81)
        self.assertTrue(result['underpowered'])

    def test_displaced_hinge_between_opposing_loads(self):
        links = [link('base', 1, [0, 0, 0]), link('a', 1, [-1, 0, 0]),
                 link('b', 1, [1, 0, 0])]
        joints = [hinge('first', 'base', 'a', 0, origin=(1e-17, 0, 0)),
                  hinge('second', 'a', 'b')]
        result = validation.gravity_loads(links, joints)['first']
        self.assertAlmostEqual(result['demand_nm'] / 1.962e-16, 1)
        self.assertTrue(result['underpowered'])

    def test_oblique_axis_and_one_step_offset(self):
        for axis in ((.6, .8, 0), (.6, .8000000005, 0)):
            with self.subTest(axis=axis):
                links = [link('base', 1, [0, 0, 0]), link('arm', 3, list(axis))]
                joint = hinge('first', 'base', 'arm', 0, axis=axis)
                result = validation.gravity_loads(links, [joint])['first']
                self.assertEqual(result['demand_nm'], 0)
                self.assertFalse(result['underpowered'])

                links[1]['com_m'][0] = math.nextafter(axis[0], math.inf)
                result = validation.gravity_loads(links, [joint])['first']
                expected = 3 * 9.81 * math.ulp(axis[0]) * axis[1] / math.hypot(*axis)
                self.assertTrue(math.isclose(result['demand_nm'], expected, rel_tol=1e-14))
                self.assertTrue(result['underpowered'])

    def test_near_unit_axis_at_capacity(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [1, 0, 0])]
        for length in (1.0000000005, .9999999995):
            with self.subTest(length=length):
                joint = hinge('first', 'base', 'arm', 1, axis=(0, length, 0))
                result = validation.gravity_loads(links, [joint], (0, 0, -1))['first']
                self.assertEqual(result, dict(demand_nm=1, margin_nm=0, underpowered=False))

    def test_normalized_load_at_four_step_limit(self):
        # The fourth float above capacity is 1. All three demands round to 1.
        capacity = 1 - 2**-51
        axis = (1, 2**-27, 0)
        for direction, x, margin in (
                (axis, 2**-29, 0),
                # (1 + 2**-55)**2 exceeds the squared axis length by 2**-110.
                (axis, 2**-28, -2**-51),
                # Here the axis length rounds up, hiding a real overload.
                ((1, 2**-26, 2**-27), 3 * 2**-28, -(2**-51 + 2**-55))):
            with self.subTest(axis=direction, x=x):
                links = [link('base', 1, [0, 0, 0]), link('arm', 1, [x, -1, 0])]
                joint = hinge('first', 'base', 'arm', capacity, axis=direction)
                result = validation.gravity_loads(links, [joint], (0, 0, -1))['first']
                self.assertEqual(result, dict(demand_nm=1, margin_nm=margin,
                                              underpowered=margin < 0))

    def test_normalized_margin_when_demand_rounds_to_capacity(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [0, -1, 0])]
        for tilt in (2**-27, 2**-500):
            with self.subTest(tilt=tilt):
                joint = hinge('first', 'base', 'arm', 1, axis=(1, tilt, 0))
                result = validation.gravity_loads(links, [joint], (0, 0, -1))['first']
                # 1 - 1/sqrt(1 + tilt**2) rounds to tilt**2 / 2 for these tilts.
                self.assertEqual(result, dict(demand_nm=1, margin_nm=tilt**2 / 2,
                                              underpowered=False))

    def test_normalized_demand_across_float_range(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [-2**-27, -1, 0])]
        joint = hinge('first', 'base', 'arm', 0, axis=(1, 2**-27, 0))
        for scale in (2**-600, 1, 2**600):
            with self.subTest(scale=scale):
                result = validation.gravity_loads(links, [joint], (0, 0, -scale))['first']
                expected = math.nextafter(scale, 0)
                self.assertEqual(result, dict(demand_nm=expected, margin_nm=-expected,
                                              underpowered=True))

    def test_shifted_hinge_cancellation_and_real_offset(self):
        links = [link('base', 1, [0, 0, 0])] + [
            link(name, 1, [0, 0, 0]) for name in ('a', 'b', 'c')]
        joints = [hinge('first', 'base', 'a', 0),
                  hinge('middle', 'a', 'b', origin=(.1, 0, 0)),
                  hinge('last', 'b', 'c', origin=(.4, 0, 0))]
        first = validation.gravity_loads(links, joints)['first']
        self.assertEqual(first['demand_nm'], 0)
        self.assertFalse(first['underpowered'])
        links[-1]['com_m'][0] = 1e-17
        first = validation.gravity_loads(links, joints)['first']
        self.assertAlmostEqual(first['demand_nm'] / 9.81e-17, 1)
        self.assertTrue(first['underpowered'])

    def test_capacity_tolerance_from_inexact_integer(self):
        n = 2**53
        # Floats are two apart here. The ratings round up and down respectively.
        for capacity, fourth in ((n + 3, n + 10), (n + 1, n + 8)):
            joint = hinge('shoulder', 'base', 'arm', capacity)
            for demand, margin in ((fourth, 0), (fourth + 2, -9)):
                with self.subTest(capacity=capacity, demand=demand):
                    links = [link('base', 1, [0, 0, 0]), link('arm', 1, [demand, 0, 0])]
                    result = validation.gravity_loads(links, [joint], (0, 0, -1))['shoulder']
                    self.assertEqual(result['demand_nm'], demand)
                    self.assertEqual(result['margin_nm'], margin)
                    self.assertEqual(result['underpowered'], margin < 0)

    def test_capacity_tolerance_counts_float_steps(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [1, 0, 0])]
        capacity = 1.0
        for steps in range(1, 7):
            capacity = math.nextafter(capacity, -math.inf)
            with self.subTest(steps=steps):
                joint = hinge('shoulder', 'base', 'arm', capacity)
                result = validation.gravity_loads(links, [joint], (0, 0, -1))['shoulder']
                self.assertEqual(result['demand_nm'], 1)
                self.assertEqual(result['underpowered'], steps > 4)
                if steps <= 4:
                    self.assertEqual(result['margin_nm'], 0)
                else:
                    self.assertLess(result['margin_nm'], 0)

    def test_limits_must_include_zero(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [1, 0, 0])]
        joint = hinge('shoulder', 'base', 'arm')
        for limits in ([0.5, 1], [-1, -0.5]):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                validation.gravity_loads(links, [dict(joint, limits_rad=limits)])
        for limits in ([0, 1], [-1, 0], [0, 0]):
            with self.subTest(limits=limits):
                self.assertIn('shoulder', validation.gravity_loads(
                    links, [dict(joint, limits_rad=limits)]))

    def test_rounding_at_capacity_and_relative_moments(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [.1, 0, 1]),
                 link('tip', 5, [.1, 0, 2])]
        joints = [hinge('shoulder', 'base', 'arm', 0, origin=(.1, 0, 0)),
                  hinge('elbow', 'arm', 'tip', 0, origin=(.1, 0, 1))]
        result = validation.gravity_loads(links, joints)
        for joint in result.values():
            self.assertEqual(joint['demand_nm'], 0)
            self.assertEqual(joint['margin_nm'], 0)
            self.assertFalse(joint['underpowered'])

        joints[1]['origin_m'] = (.2, 0, 1)
        result = validation.gravity_loads(links, joints)
        self.assertEqual(result['shoulder']['demand_nm'], 0)
        self.assertAlmostEqual(result['elbow']['demand_nm'], 4.905)

        links = links[:2]
        links[1]['com_m'] = [.1, 0, 0]
        joint = hinge('shoulder', 'base', 'arm', .981)
        result = validation.gravity_loads(links, [joint])['shoulder']
        self.assertEqual(result['margin_nm'], 0)
        self.assertFalse(result['underpowered'])
        joint['max_torque_nm'] = .98
        result = validation.gravity_loads(links, [joint])['shoulder']
        self.assertLess(result['margin_nm'], 0)
        self.assertTrue(result['underpowered'])

    def test_arm_and_capacity(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 2, [1, 0, 0]),
                 link('tip', 3, [2, 0, 0])]
        joints = [hinge('shoulder', 'base', 'arm', 79),
                  hinge('elbow', 'arm', 'tip', 29.43, origin=(1, 0, 0))]
        result = validation.gravity_loads(links, joints)
        self.assertAlmostEqual(result['shoulder']['demand_nm'], 78.48)
        self.assertAlmostEqual(result['shoulder']['margin_nm'], .52)
        self.assertFalse(result['shoulder']['underpowered'])
        self.assertAlmostEqual(result['elbow']['demand_nm'], 29.43)
        self.assertFalse(result['elbow']['underpowered'])
        joints[0]['max_torque_nm'] = 70
        self.assertTrue(validation.gravity_loads(links, joints)['shoulder']['underpowered'])

    def test_vertical_and_counterbalanced_branches(self):
        links = [link('base', 1, [0, 0, 0]), link('hub', 1, [0, 0, 1]),
                 link('left', 2, [-1, 0, 0]), link('right', 2, [1, 0, 0])]
        joints = [hinge('root', 'base', 'hub', 0), hinge('left', 'hub', 'left'),
                  hinge('right', 'hub', 'right')]
        result = validation.gravity_loads(links, joints)
        self.assertEqual(result['root']['demand_nm'], 0)
        self.assertFalse(result['root']['underpowered'])
        self.assertAlmostEqual(result['left']['demand_nm'], 19.62)
        self.assertAlmostEqual(result['right']['demand_nm'], 19.62)

    def test_invalid_inputs(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [1, 0, 0])]
        joints = [hinge('shoulder', 'base', 'arm')]
        cases = []
        for key, value in [('mass_kg', 0), ('mass_kg', math.inf),
                           ('principal_inertia_kg_m2', [1, 1, 3]),
                           ('principal_inertia_kg_m2', [-1, 1, 1]), ('com_m', [0, math.nan, 0])]:
            ls = copy.deepcopy(links); ls[1][key] = value; cases.append((ls, joints))
        for key, value in [('axis', [0, 2, 0]), ('axis', [0, 0, 0]),
                           ('limits_rad', [1, -1]), ('max_torque_nm', -1),
                           ('child_link', 'missing'), ('parent_link', 'arm')]:
            js = copy.deepcopy(joints); js[0][key] = value; cases.append((links, js))
        cases.extend([(links, joints + [hinge('other', 'base', 'arm')]),
                      (links + [link('orphan', 1, [0, 0, 0])], joints)])
        for ls, js in cases:
            with self.subTest(links=ls, joints=js), self.assertRaises(ValueError):
                validation.gravity_loads(ls, js)

    def test_order_and_non_origin_axis(self):
        links = [link('base', 1, [0, 0, 0]), link('arm', 1, [3, 1, 0]), link('tip', 2, [4, 1, 0])]
        joints = [hinge('tip', 'arm', 'tip', origin=(3, 1, 0)),
                  hinge('base', 'base', 'arm', origin=(2, 1, 0))]
        result = validation.gravity_loads(links, joints, gravity_m_s2=(0, 0, -10))
        self.assertEqual(result['base']['demand_nm'], 50)
        self.assertEqual(result['tip']['demand_nm'], 20)


if __name__ == '__main__':
    unittest.main()
