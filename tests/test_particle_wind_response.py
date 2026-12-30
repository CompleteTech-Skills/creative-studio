"""Native subprocess coverage for bounded, emitter-targeted particle wind."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_backends as core
from physics_backend_example import build_inputs
from physics_particles import ParticleBackend, admit, verify


def wind_fixture():
    # The shared native source fixture enforces a 25-frame minimum.
    world, payloads = build_inputs(frames=25)
    world['bodies'] = []
    world['fps'] = dict(numerator=5, denominator=1)
    world['gravity'] = [0., 0., 0.]
    world['solver'].update(backend='particles-native', required_categories=['particles'], substeps=2,
                           fixed_step=dict(numerator=1, denominator=7))
    world['components'] = [
        dict(id='ball', category='particles', geometry='ball-asset', count=2,
             lifetime_seconds=3., seed=41, mass=2., radius=.05, initial_velocity=[0., 0., 0.], colliders=[]),
        dict(id='floor', category='particles', geometry='floor-asset', count=2,
             lifetime_seconds=3., seed=41, mass=2., radius=.05, initial_velocity=[0., 0., 0.], colliders=[]),
    ]
    world['budgets']['particles'] = 4
    emitters = [dict(component=identifier, shape='point', rate=dict(numerator=2, denominator=1), burst=1,
                     start=dict(numerator=0, denominator=1), end=dict(numerator=2, denominator=1),
                     spread=0., drag=0., restitution=0., collision='none')
                for identifier in ('ball', 'floor')]
    settings = dict(schema_version=1, kind='hatch-physics-particle-settings',
                    world_sha256=core.digest(core.canonical(world)), emitters=emitters)
    return world, settings, payloads


class ParticleWindResponseTests(unittest.TestCase):
    def test_bounded_wind_targets_emitter_and_matches_overlap_kinematics(self):
        world, settings, payloads = wind_fixture()
        windy_world = deepcopy(world)
        windy_world['forces'] = [dict(id='bounded-wind', type='wind', vector=[1., 0., 0.], point=[0., 0., 0.],
                                      application='center', strength=6., seed=0,
                                      bodies=['ball'], categories=['particles'],
                                      frame_range=dict(start=2, end=6))]
        windy_settings = deepcopy(settings)
        windy_settings['world_sha256'] = core.digest(core.canonical(windy_world))

        backend = ParticleBackend()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            samples = {}
            for label, input_world, input_settings in (
                    ('still', world, settings), ('windy', windy_world, windy_settings)):
                prepared = backend.prepare(input_world, input_settings, payloads)
                self.addCleanup(backend.cleanup, prepared)
                result = backend.simulate(prepared)  # native package-owned subprocess
                cache = root / (label + '-cache')
                report = backend.bake(result, cache)
                self.assertEqual(report['status'], 'hash-and-state-verified')
                self.assertEqual(verify(cache)['status'], 'hash-and-state-verified')
                self.assertEqual(report['sample_count'], 25)
                self.assertTrue((cache / 'geometry/frame-0008.obj').is_file())
                states = core.parse((cache / 'particles.json').read_bytes())
                self.assertEqual(len(states['samples']), 25)
                samples[label] = states['samples']

            # Output samples are every 0.2 s, the fixed maximum step is 1/14 s,
            # and the force boundaries at 0.4 and 1.2 s split the fixed grid.
            # Compare retained particles by stable IDs at t=1.6 s.
            still = {p['id']: p for p in samples['still'][8]['particles']}
            windy = {p['id']: p for p in samples['windy'][8]['particles']}
            self.assertEqual(set(still), set(windy))
            acceleration = 6. / 2.
            wind_start, wind_end, output_time = .4, 1.2, 1.6
            for particle_id in sorted(still):
                target = particle_id.startswith('ball:')
                birth = 0. if particle_id.endswith(':0') else .5
                overlap = max(0., wind_end - max(wind_start, birth)) if target else 0.
                post_wind = max(0., output_time - wind_end) if target else 0.
                expected_dv = acceleration * overlap
                expected_dx = acceleration * (.5 * overlap * overlap + overlap * post_wind)
                actual_dv = windy[particle_id]['velocity'][0] - still[particle_id]['velocity'][0]
                actual_dx = windy[particle_id]['position'][0] - still[particle_id]['position'][0]
                self.assertAlmostEqual(actual_dv, expected_dv, places=10, msg=particle_id)
                self.assertAlmostEqual(actual_dx, expected_dx, places=10, msg=particle_id)
            self.assertGreater(windy['ball:0']['position'][0],
                               still['ball:0']['position'][0] + .5 * acceleration * .8 ** 2)
            # The second birth occurs at 0.5 s, partway through the wind interval.
            self.assertEqual(windy['ball:1']['birth_time'], dict(numerator=1, denominator=2))
            self.assertEqual(windy['floor:0']['position'], still['floor:0']['position'])
            self.assertEqual(windy['floor:1']['velocity'], still['floor:1']['velocity'])

    def test_force_category_declaration_must_match_particle_solver(self):
        world, settings, _ = wind_fixture()
        world['forces'] = [dict(id='bad-category', type='wind', vector=[1., 0., 0.], point=[0., 0., 0.],
                                application='center', strength=1., seed=0,
                                bodies=['ball'], categories=['rigid-body'],
                                frame_range=dict(start=0, end=4))]
        settings['world_sha256'] = core.digest(core.canonical(world))
        with self.assertRaises(core.BackendError):
            admit(world, settings)


if __name__ == '__main__':
    unittest.main()
