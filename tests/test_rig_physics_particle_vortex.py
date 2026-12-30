"""Native particle vortex force behavior and cache replay."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_backends as core
from physics_backend_example import build_inputs
from physics_particles import ParticleBackend, admit, verify
from physics_particle_worker import _acceleration, run as run_worker


def fixture(*, step=(1, 30), mass=2., target=('ball',), force_start=0):
    world, payloads = build_inputs(frames=49)
    world['bodies'] = [world['bodies'][1]]
    world['solver'].update(backend='particles-native', required_categories=['particles', 'rigid-body'],
                           fixed_step=dict(numerator=step[0], denominator=step[1]), substeps=1)
    world['gravity'] = [0., 0., 0.]
    world['components'] = [dict(id='ball', category='particles', geometry='ball-asset', count=1,
        lifetime_seconds=3., seed=91, mass=mass, radius=.05, initial_velocity=[0., 0., 0.], colliders=[])]
    world['budgets']['particles'] = 1
    world['forces'] = [dict(id='swirl', type='vortex', vector=[0., 0., 1.], point=[0., 0., 0.],
        strength=8., bodies=list(target), categories=['particles'], frame_range=dict(start=force_start, end=49),
        seed=1, application='world-point')]
    settings = dict(schema_version=1, kind='hatch-physics-particle-settings',
        world_sha256=core.digest(core.canonical(world)),
        emitters=[dict(component='ball', shape='point', rate=dict(numerator=0, denominator=1), burst=1,
            start=dict(numerator=0, denominator=1), end=dict(numerator=1, denominator=1), spread=0., drag=0.,
            restitution=.5, collision='none')])
    return world, settings, payloads


class ParticleVortexTests(unittest.TestCase):
    def test_actual_worker_opposite_sides_reversed_axis_and_excluded_target(self):
        components = [dict(id=name, category='particles', count=1, seed=1, mass=1., radius=.05,
            initial_velocity=[0., 0., 0.], lifetime_seconds=1., colliders=[])
            for name in ('positive', 'negative')]

        def simulate(axis, targets):
            world = dict(components=deepcopy(components), gravity=[0., 0., 0.],
                fps=dict(numerator=30, denominator=1), frame_range=dict(start=0, end=3),
                solver=dict(fixed_step=dict(numerator=1, denominator=30), substeps=1),
                budgets=dict(steps=10, particles=2, timeout_seconds=10., cache_bytes=1000000,
                             temporary_bytes=1000000), forces=[dict(id='swirl', type='vortex',
                    vector=list(axis), point=[0., 0., 0.], strength=1., bodies=list(targets),
                    categories=['particles'], frame_range=dict(start=0, end=3), seed=0)])
            settings = dict(emitters=[dict(component=name, shape='point', rate=dict(numerator=0, denominator=1),
                burst=1, start=dict(numerator=0, denominator=1), end=dict(numerator=1, denominator=1),
                spread=0., drag=0., restitution=0., collision='none') for name in ('positive', 'negative')])
            emitters = {name: dict(origin=origin, vertices=[origin], triangles=[])
                for name, origin in (('positive', [1., 0., 0.]), ('negative', [-1., 0., 0.]))}
            return run_worker(dict(world=world, settings=settings, emitters=emitters))['particles']['samples'][1]['particles']

        by_id = {p['component']: p for p in simulate([0., 0., 1.], ('positive', 'negative'))}
        self.assertGreater(by_id['positive']['velocity'][1], 0.)
        self.assertLess(by_id['negative']['velocity'][1], 0.)
        reversed_axis = {p['component']: p for p in simulate([0., 0., -1.], ('positive', 'negative'))}
        self.assertAlmostEqual(by_id['positive']['velocity'][1], -reversed_axis['positive']['velocity'][1])
        excluded = {p['component']: p for p in simulate([0., 0., 1.], ('positive',))}
        self.assertNotEqual(excluded['positive']['velocity'], [0., 0., 0.])
        self.assertEqual(excluded['negative']['velocity'], [0., 0., 0.])

    def test_tangent_sides_axis_and_reversed_axis(self):
        world, settings, _ = fixture()
        component = world['components'][0]
        acceleration, _ = _acceleration(world, component, settings['emitters'][0], Fraction(0),
                                        Fraction(1, 30), [1., 0., 0.])
        opposite, _ = _acceleration(world, component, settings['emitters'][0], Fraction(0),
                                    Fraction(1, 30), [-1., 0., 0.])
        on_axis, _ = _acceleration(world, component, settings['emitters'][0], Fraction(0),
                                   Fraction(1, 30), [0., 0., 3.])
        self.assertEqual(acceleration, [0., 4., 0.])
        self.assertEqual(opposite, [0., -4., 0.])
        self.assertEqual(on_axis, [0., 0., 0.])
        world['forces'][0]['vector'] = [0., 0., -1.]
        reversed_axis, _ = _acceleration(world, component, settings['emitters'][0], Fraction(0),
                                         Fraction(1, 30), [1., 0., 0.])
        self.assertEqual(reversed_axis, [0., -4., 0.])

    def test_real_worker_mass_onset_refinement_and_reopened_bake(self):
        outputs = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, step, mass, force_start in (
                    ('coarse', (1, 30), 2., 0), ('fine', (1, 60), 2., 0),
                    ('heavy', (1, 30), 4., 0), ('delayed', (1, 30), 2., 1)):
                world, settings, payloads = fixture(step=step, mass=mass, force_start=force_start)
                backend = ParticleBackend()
                prepared = backend.prepare(world, settings, payloads)
                try:
                    result = backend.simulate(prepared)
                    samples = core.parse((prepared.root / 'particles.json').read_bytes())['samples']
                    outputs.append((label, samples))
                    if label == 'coarse':
                        cache = root / 'bake'
                        backend.bake(result, cache)
                        self.assertEqual(verify(cache)['status'], 'hash-and-state-verified')
                finally:
                    backend.cleanup(prepared)
        samples = dict(outputs)
        # At the first output boundary, trajectories have had little time to
        # diverge from the position-dependent direction; compare force/mass
        # response there rather than expecting inverse mass over a long orbit.
        coarse = samples['coarse'][1]['particles'][0]['velocity']
        heavy = samples['heavy'][1]['particles'][0]['velocity']
        self.assertAlmostEqual(coarse[0] / (2 * heavy[0]), 1., places=5)
        delayed = samples['delayed']
        self.assertEqual(delayed[1]['particles'][0]['velocity'], [0., 0., 0.])
        self.assertGreater(math.dist(delayed[-1]['particles'][0]['velocity'], [0., 0., 0.]), 0.)
        coarse_later = samples['coarse'][12]['particles'][0]['velocity']
        refined_later = samples['fine'][12]['particles'][0]['velocity']
        self.assertLess(math.dist(coarse_later, refined_later), .2)

    def test_zero_axis_and_excluded_component_are_rejected(self):
        world, settings, _ = fixture()
        world['forces'][0]['vector'] = [0., 0., 0.]
        settings['world_sha256'] = core.digest(core.canonical(world))
        with self.assertRaises(core.BackendError):
            admit(world, settings)
        with self.assertRaises(ValueError):
            _acceleration(world, world['components'][0], settings['emitters'][0], Fraction(0),
                          Fraction(1, 30), [1., 0., 0.])
        world, settings, _ = fixture()
        world['forces'][0]['bodies'] = []
        excluded, _ = _acceleration(world, world['components'][0], settings['emitters'][0], Fraction(0),
                                    Fraction(1, 30), [1., 0., 0.])
        self.assertEqual(excluded, [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
