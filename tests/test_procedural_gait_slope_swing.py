import math
import unittest

from rig_procedural_gait import sample_gait


class ProceduralGaitSlopeSwingTests(unittest.TestCase):
    def test_slope_swing_oracle_bump_clamp_and_flat_control(self):
        legs = {'FL': (-.4, .7), 'FR': (.4, .7),
                'HL': (-.4, -.7), 'HR': (.4, -.7)}
        path = lambda t: (2.0 * t, -.5 * t)
        plane = lambda x, z: .2 * x - .1 * z + .3
        times = [.2, .65, .7, .8, .9, 1.0, 1.1]

        def run(ground):
            return sample_gait(path=path, legs=legs, pattern='trot', times=times,
                               stride_duration=1.0, duty_factor=.6,
                               swing_height=.4, ground_height=ground)

        planar = run(plane)
        self.assertEqual(planar, run(plane))
        samples = {sample['time']: sample for sample in planar['samples']}

        # FL touches down at t=0 and t=1. Its anchors follow the path and plane.
        start_x, start_z = -.4, .7
        end_root_x, end_root_z = path(1.0)
        end_x, end_z = end_root_x + legs['FL'][0], end_root_z + legs['FL'][1]
        start_y, end_y = plane(start_x, start_z), plane(end_x, end_z)
        self.assertEqual(samples[.2]['stance']['FL'], True)
        for actual, expected in zip(samples[.2]['targets']['FL'], (start_x, start_y, start_z)):
            self.assertAlmostEqual(actual, expected)
        for t, u in ((.7, .25), (.8, .5), (.9, .75)):
            sample = samples[t]
            self.assertFalse(sample['stance']['FL'])
            self.assertTrue(sample['stance']['FR'])
            self.assertTrue(sample['stance']['HL'])
            self.assertFalse(sample['stance']['HR'])
            progress = u - math.sin(2 * math.pi * u) / (2 * math.pi)
            x = start_x + (end_x - start_x) * progress
            z = start_z + (end_z - start_z) * progress
            y = start_y + (end_y - start_y) * progress + .4 * (1 - math.cos(2 * math.pi * u)) / 2
            self.assertAlmostEqual(sample['targets']['FL'][0], x)
            self.assertAlmostEqual(sample['targets']['FL'][1], y)
            self.assertAlmostEqual(sample['targets']['FL'][2], z)
        self.assertEqual(samples[1.0]['stance']['FL'], True)
        for actual, expected in zip(samples[1.0]['targets']['FL'], (end_x, end_y, end_z)):
            self.assertAlmostEqual(actual, expected)

        # A deterministic bump at the midpoint target raises the swing floor.
        def bumped(x, z):
            base = plane(x, z)
            if abs(x - 0.6) < 1e-12 and abs(z - .45) < 1e-12:
                return base + .8
            return base

        raised = run(bumped)
        self.assertEqual(raised, run(bumped))
        midpoint = {s['time']: s for s in raised['samples']}[.8]
        expected_midpoint = (.6, bumped(.6, .45), .45)
        for actual, expected in zip(midpoint['targets']['FL'], expected_midpoint):
            self.assertAlmostEqual(actual, expected)
        self.assertFalse(midpoint['stance']['FL'])
        for t in (.2, 1.0):
            for actual, expected in zip(
                    {s['time']: s for s in raised['samples']}[t]['targets']['FL'],
                    (start_x, start_y, start_z) if t == .2 else (end_x, end_y, end_z)):
                self.assertAlmostEqual(actual, expected)
        contacts = [c for c in raised['contacts'] if c['leg'] == 'FL']
        self.assertEqual([(c['start'], c['end']) for c in contacts], [(.2, .6), (1.0, 1.1)])
        for contact, expected in zip(contacts, ((start_x, start_y, start_z),
                                                (end_x, end_y, end_z))):
            for actual, value in zip(contact['target'], expected):
                self.assertAlmostEqual(actual, value)

        flat = run(lambda x, z: 0.0)
        flat_mid = {s['time']: s for s in flat['samples']}[.8]
        self.assertAlmostEqual(flat_mid['targets']['FL'][1], .4)
        self.assertAlmostEqual(flat_mid['targets']['FL'][0], .6)
        self.assertAlmostEqual(flat_mid['targets']['FL'][2], .45)


if __name__ == '__main__':
    unittest.main()
