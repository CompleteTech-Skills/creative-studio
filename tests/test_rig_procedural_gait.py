import math
import unittest

from rig_procedural_gait import sample_gait


class ProceduralGaitTests(unittest.TestCase):
    def setUp(self):
        self.legs = {'FL': (-.5, .8), 'FR': (.5, .8),
                     'HL': (-.5, -.8), 'HR': (.5, -.8)}
        self.path = lambda t: (t, .2 * t * t)

    def sample(self, **overrides):
        args = dict(path=self.path, legs=self.legs, pattern='trot',
                    times=[i / 100 for i in range(201)], stride_duration=1.,
                    duty_factor=.6, swing_height=.2)
        args.update(overrides)
        return sample_gait(**args)

    def test_trot_synchrony_and_stationary_contacts(self):
        result = self.sample()
        for sample in result['samples']:
            self.assertEqual(sample['stance']['FL'], sample['stance']['HR'])
            self.assertEqual(sample['stance']['FR'], sample['stance']['HL'])
        for contact in result['contacts']:
            points = [s['targets'][contact['leg']] for s in result['samples']
                      if contact['start'] <= s['time'] < contact['end']]
            for point in points:
                self.assertEqual(point, contact['target'])

    def test_tripod_and_walk_phases(self):
        legs = dict(self.legs, ML=(-.5, 0), MR=(.5, 0))
        result = self.sample(legs=legs, pattern='tripod', times=[.1, .6], duty_factor=.5)
        for sample in result['samples']:
            stance = sample['stance']
            self.assertEqual(stance['FL'], stance['MR'])
            self.assertEqual(stance['FL'], stance['HL'])
            self.assertEqual(stance['FR'], stance['ML'])
            self.assertEqual(stance['FR'], stance['HR'])
            self.assertNotEqual(stance['FL'], stance['FR'])
        walk = self.sample(pattern='walk', times=[.01], duty_factor=.25)
        self.assertEqual(sum(walk['samples'][0]['stance'].values()), 1)

    def test_ramp_landings_across_cycle_boundary(self):
        ground = lambda x, z: .3 * x + .1 * z
        result = self.sample(ground_height=ground, times=[.99, 1., 1.01, 1.59, 1.8, 2.])
        for sample in result['samples']:
            for leg, (x, y, z) in sample['targets'].items():
                self.assertGreaterEqual(y + 1e-12, ground(x, z))
                if sample['stance'][leg]:
                    self.assertAlmostEqual(y, ground(x, z))
        for contact in result['contacts']:
            x, y, z = contact['target']
            self.assertAlmostEqual(y, ground(x, z))

    def test_fractional_stride_handoffs_keep_contacts(self):
        tripod_legs = dict(self.legs, ML=(-.5, 0), MR=(.5, 0))
        for pattern, legs, duty, expected in (
                ('tripod', tripod_legs, .5, 3),
                ('trot', self.legs, .5, 2),
                ('walk', self.legs, .25, 1),
                ('walk', self.legs, .5, 2),
                ('walk', self.legs, .75, 3)):
            for stride in (.3, .4, .7):
                boundaries = [(cycle + quarter / 4) * stride
                              for cycle in range(-3, 5) for quarter in range(4)]
                times = sorted({t for boundary in boundaries
                                for t in (math.nextafter(boundary, -math.inf),
                                          boundary,
                                          math.nextafter(boundary, math.inf))}
                               | ({1.19, 1.2, 1.21} if stride == .4 else set()))
                result = self.sample(pattern=pattern, legs=legs, duty_factor=duty,
                                     stride_duration=stride, times=times)
                for sample in result['samples'][1:-1]:
                    with self.subTest(pattern=pattern, duty=duty, stride=stride,
                                      time=sample['time']):
                        self.assertEqual(sum(sample['stance'].values()), expected)
                        for leg, planted in sample['stance'].items():
                            matching = [c for c in result['contacts']
                                        if c['leg'] == leg and
                                        c['start'] <= sample['time'] < c['end']]
                            self.assertEqual(planted, bool(matching))

    def test_stance_matches_contacts_at_cycle_boundaries(self):
        for pattern, stride, duty in [('trot', 1., .6), ('walk', .3, .6)]:
            phases = {'FL': 0., 'HR': .25 if pattern == 'walk' else 0.,
                      'FR': .5, 'HL': .75 if pattern == 'walk' else .5}
            boundaries = []
            for offset in phases.values():
                for cycle in range(-3, 8):
                    start = (cycle - offset) * stride
                    for boundary in (start, start + duty * stride):
                        boundaries.extend((math.nextafter(boundary, -math.inf),
                                           boundary,
                                           math.nextafter(boundary, math.inf)))
            times = sorted(set(boundaries))
            result = self.sample(pattern=pattern, stride_duration=stride,
                                 duty_factor=duty, times=times)
            for sample in result['samples'][1:-1]:
                for leg, planted in sample['stance'].items():
                    matching = [c for c in result['contacts']
                                if c['leg'] == leg and c['start'] <= sample['time'] < c['end']]
                    with self.subTest(pattern=pattern, time=sample['time'], leg=leg):
                        self.assertEqual(planted, bool(matching))
                        if matching:
                            self.assertEqual(sample['targets'][leg], matching[0]['target'])

    def test_swing_endpoints_midpoint_and_clipped_contacts(self):
        result = self.sample(path=lambda t: (t, 0),
                             times=[.2, .6, .8, 1., 1.2])
        samples = result['samples']
        self.assertEqual(samples[1]['targets']['FL'], (-.5, 0., .8))
        x, y, z = samples[2]['targets']['FL']
        self.assertAlmostEqual(x, 0.)
        self.assertAlmostEqual(y, .2)
        self.assertAlmostEqual(z, .8)
        self.assertEqual(samples[3]['targets']['FL'], (.5, 0., .8))
        contacts = [c for c in result['contacts'] if c['leg'] == 'FL']
        self.assertEqual([(c['start'], c['end']) for c in contacts],
                         [(.2, .6), (1., 1.2)])
        self.assertEqual(contacts[0]['target'], samples[0]['targets']['FL'])

    def test_invalid_leg_sets_and_timing(self):
        for changes in (dict(legs={'FL': (0, 0)}), dict(pattern='tripod'),
                        dict(stride_duration=0), dict(duty_factor=1),
                        dict(duty_factor=0), dict(times=[0, 0]),
                        dict(times=[0, math.nan]), dict(swing_height=-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.sample(**changes)


if __name__ == '__main__':
    unittest.main()
