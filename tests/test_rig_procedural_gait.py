import math
from pathlib import Path
import unittest

from rig_procedural_gait import sample_gait, bake_gait_clip
from rig_animation import evaluate_animation, validate_animation
from rig_models import load_rig
from rig_skeleton import evaluate_fk, neutral_pose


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


class BakedProceduralGaitTests(unittest.TestCase):
    """Exercise gait output through native clip validation and playback."""

    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.rig = load_rig(root / 'examples/rig-3d/quadruped')

    def test_trot_bakes_explicit_chains_and_keeps_playback_contacts(self):
        # Start each target at its actual neutral foot position. A short root
        # travel makes the contact solver do real work while remaining within
        # the leg reach. The terrain tilts gently under the feet.
        feet = evaluate_fk(self.rig.skeleton, neutral_pose(self.rig.skeleton))
        mapping = {
            'FL': ('leg.front.left', feet['paw.front.left']),
            'FR': ('leg.front.right', feet['paw.front.right']),
            'HL': ('leg.rear.left', feet['paw.rear.left']),
            'HR': ('leg.rear.right', feet['paw.rear.right']),
        }
        offsets = {leg: (float(point[0, 3]), float(point[2, 3]))
                   for leg, (_, point) in mapping.items()}
        root_path = lambda t: (0.04 * t, 0., 0.)
        ground = lambda x, z: 0.1 + 0.002 * x - 0.001 * z
        times = [i / 40 for i in range(17)]
        gait = sample_gait(path=lambda t: root_path(t)[::2], legs=offsets,
                           pattern='trot', times=times, stride_duration=.4,
                           duty_factor=.6, swing_height=.025,
                           ground_height=ground)

        clip = bake_gait_clip(self.rig, gait,
                              {leg: chain for leg, (chain, _) in mapping.items()},
                              identifier='test-trot', root_path=root_path, fps=40)
        validate_animation(self.rig, clip)
        self.assertTrue(clip['contacts'])
        self.assertEqual({contact['kind'] for contact in clip['contacts']}, {'foot'})
        for contact in clip['contacts']:
            self.assertIn(contact['chain'], {chain for chain, _ in mapping.values()})
            self.assertEqual(len(contact['target']), 3)

        # Evaluate just inside each half-open contact, including starts and
        # releases. Native playback must solve the bound chain and keep the
        # actual effector on its declared world target within 2 mm.
        sample_times = sorted({t for c in clip['contacts']
                               for t in (c['start'],
                                         math.nextafter(c['start'], c['end']),
                                         math.nextafter(c['end'], c['start']))})
        for time in sample_times:
            played = evaluate_animation(self.rig, clip, time)
            world = evaluate_fk(self.rig.skeleton, played['pose'])
            for contact in played['contacts']:
                chain = next(c for c in self.rig.manifest['controllers']['ik']
                             if c['id'] == contact['chain'])
                effector = chain['bones'][-1]
                target = next(c['target'] for c in clip['contacts']
                              if c['chain'] == contact['chain']
                              and c['start'] <= time < c['end'])
                error = math.dist(world[effector][:3, 3], target)
                self.assertLessEqual(error, .002)
                x, y, z = world[effector][:3, 3]
                self.assertGreaterEqual(y + 1e-9, ground(x, z))

    def test_baker_reports_missing_chain_with_leg_label(self):
        # The explicit mapping is the contract: templates may carry additional
        # controllers, and the baker must not infer or require extra legs.
        gait = self.sample_gait_for_mapping()
        mapping = {'FL': 'leg.front.left', 'FR': 'leg.front.right',
                   'HL': 'leg.rear.left', 'HR': 'missing-chain'}
        with self.assertRaisesRegex(ValueError, r'HR.*missing-chain|missing-chain.*HR'):
            bake_gait_clip(self.rig, gait, mapping, identifier='bad-binding',
                           root_path=lambda t: (0., 0., 0.))

    def test_baker_reports_unreachable_plant_with_leg_and_time(self):
        bindings = {'FL': 'leg.front.left', 'FR': 'leg.front.right',
                    'HL': 'leg.rear.left', 'HR': 'leg.rear.right'}
        targets = {leg: [100., 100., 100.] for leg in bindings}
        gait = {'samples': [{'time': 0., 'targets': targets,
                             'stance': {leg: True for leg in bindings}},
                            {'time': .1, 'targets': targets,
                             'stance': {leg: True for leg in bindings}}],
                'contacts': []}
        with self.assertRaisesRegex(ValueError, r'unreachable plant for leg FL at time 0s'):
            bake_gait_clip(self.rig, gait, bindings, identifier='unreachable',
                           root_path=lambda t: (0., 0., 0.))

    def test_walk_and_trot_clips_play_on_flat_and_sloped_ground(self):
        feet = evaluate_fk(self.rig.skeleton, neutral_pose(self.rig.skeleton))
        mapping = {'FL': ('leg.front.left', 'paw.front.left'),
                   'FR': ('leg.front.right', 'paw.front.right'),
                   'HL': ('leg.rear.left', 'paw.rear.left'),
                   'HR': ('leg.rear.right', 'paw.rear.right')}
        offsets = {leg: (feet[bone][0, 3], feet[bone][2, 3])
                   for leg, (_, bone) in mapping.items()}
        bindings = {leg: chain for leg, (chain, _) in mapping.items()}
        root_path = lambda t: (0.01 * t, 0., 0.)
        for pattern, ground in (('walk', lambda x, z: 0.1),
                                ('trot', lambda x, z: 0.1 + 0.001*x - 0.001*z)):
            gait = sample_gait(path=lambda t: root_path(t)[::2], legs=offsets,
                               pattern=pattern, times=[i/20 for i in range(9)],
                               stride_duration=.4, duty_factor=.6, swing_height=.02,
                               ground_height=ground)
            clip = bake_gait_clip(self.rig, gait, bindings,
                                  identifier='test-'+pattern, root_path=root_path, fps=20)
            validate_animation(self.rig, clip)
            for contact in clip['contacts']:
                time = (contact['start'] + contact['end']) / 2
                played = evaluate_animation(self.rig, clip, time)
                world = evaluate_fk(self.rig.skeleton, played['pose'])
                chain = next(c for c in self.rig.manifest['controllers']['ik']
                             if c['id'] == contact['chain'])
                position = world[chain['bones'][-1]][:3, 3]
                self.assertLessEqual(math.dist(position, contact['target']), .002)
                self.assertGreaterEqual(position[1] + 1e-9,
                                        ground(float(position[0]), float(position[2])))

    def test_winged_creature_tripod_uses_only_explicit_six_leg_bindings(self):
        root = Path(__file__).resolve().parents[1]
        rig = load_rig(root / 'examples/rig-3d/winged-creature')
        feet = evaluate_fk(rig.skeleton, neutral_pose(rig.skeleton))
        mapping = {'FL': ('leg.front.left', 'paw.front.left'),
                   'FR': ('leg.front.right', 'paw.front.right'),
                   'HL': ('leg.rear.left', 'paw.rear.left'),
                   'HR': ('leg.rear.right', 'paw.rear.right'),
                   'ML': ('leg.middle.left', 'paw.middle.left'),
                   'MR': ('leg.middle.right', 'paw.middle.right')}
        offsets = {leg: (feet[bone][0, 3], feet[bone][2, 3])
                   for leg, (_, bone) in mapping.items()}
        gait = sample_gait(path=lambda t: (0.005*t, 0.), legs=offsets,
                           pattern='tripod', times=[0., .1, .2, .3, .4],
                           stride_duration=.4, duty_factor=.5, swing_height=.015,
                           ground_height=lambda x, z: 0.1)
        clip = bake_gait_clip(rig, gait,
                              {leg: chain for leg, (chain, _) in mapping.items()},
                              identifier='test-winged-tripod',
                              root_path=lambda t: (0.005*t, 0., 0.), fps=20)
        self.assertEqual(validate_animation(rig, clip)['contacts'], len(clip['contacts']))

    def sample_gait_for_mapping(self):
        return sample_gait(path=lambda t: (0., 0.),
                           legs={'FL': (-.2, .5), 'FR': (.2, .5),
                                 'HL': (-.2, -.2), 'HR': (.2, -.2)},
                           pattern='trot', times=[0., .1, .2],
                           stride_duration=.4, duty_factor=.5, swing_height=.02)


if __name__ == '__main__':
    unittest.main()
