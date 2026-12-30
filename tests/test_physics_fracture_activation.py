"""Fracture activation tests use admitted PhysicsWorld values, not a solver."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from physics_contracts import COORDINATES, DEFAULT_GRAVITY, PHYSICAL_UNITS, PhysicsError, validate_contract
from physics_fracture_activation import MAX_LOADS, activate_fractures


def transform():
    return dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1])


def body(identifier, fracture=None):
    item = dict(id=identifier, category='rigid-body', mode='dynamic', authority='physics', parent=None,
                asset=None, transform=transform(),
                mass=dict(kilograms=1, center_of_mass=[0, 0, 0],
                          inertia=[[.1, 0, 0], [0, .1, 0], [0, 0, .1]]),
                linear_velocity=[0, 0, 0], angular_velocity=[0, 0, 0],
                colliders=[dict(id=identifier + '-collider', transform=transform(),
                                shape=dict(type='sphere', radius=.5), material='rubber',
                                group=1, mask=4294967295, sensor=False)], animation=None)
    if fracture is not None:
        item['mode'] = 'static'
        item['authority'] = 'static'
        item['mass'] = dict(kilograms=0, center_of_mass=[0, 0, 0], inertia=[[0, 0, 0]]*3)
        item['category'] = 'fracture'
        item['fracture'] = dict(source='mesh', fragments=fracture, break_force=10, break_torque=20)
    return item


def world(two=False):
    parents = ['parent-a', 'parent-b'] if two else ['parent-a']
    bodies = [body(parent, [f'{parent}-piece-1', f'{parent}-piece-2']) for parent in parents]
    bodies += [body(f'{parent}-piece-{i}') for parent in parents for i in (1, 2)]
    return dict(schema_version=1, kind='hatch-3d-physics-world', id='activation-fixture', version='1.0.0',
                coordinate_system=copy.deepcopy(COORDINATES), physical_units=copy.deepcopy(PHYSICAL_UNITS),
                scene=dict(id='scene', version='1.0.0', path='scene.json', sha256='0'*64, kind='scene'),
                fps=dict(numerator=24, denominator=1), frame_range=dict(start=0, end=24), gravity=list(DEFAULT_GRAVITY),
                solver=dict(backend='blender', adapter_version='1.0.0', fixed_step=dict(numerator=1, denominator=240),
                            substeps=1, iterations=20, seed=1, quality='preview', required_categories=['fracture', 'rigid-body'],
                            reproducibility='not-guaranteed'),
                budgets=dict(bodies=100, dynamic_bodies=100, colliders=100, constraints=10000, triangles=100000,
                             vertices=100000, cloth_vertices=100000, soft_body_vertices=100000, hair_strands=100000,
                             particles=100000, fluid_secondary_particles=100000, volume_cells=1000000, gas_cells=1000000,
                             liquid_cells=1000000, output_frames=10000, steps=10000, duration_seconds=120,
                             memory_bytes=1073741824, vram_bytes=0, cache_bytes=1073741824, bake_file_bytes=1073741824,
                             temporary_bytes=1073741824, cpu_workers=1, concurrent_jobs=1, restart_attempts=0, timeout_seconds=120),
                assets=[dict(id='mesh', version='1.0.0', path='mesh.obj', sha256='1'*64, kind='geometry')],
                materials=[dict(id='rubber', density=1000, static_friction=.5, dynamic_friction=.5, restitution=0,
                                linear_damping=0, angular_damping=0, collision_margin=0, pbr_material=None,
                                combination='bullet-product')], bodies=bodies, components=[], joints=[], forces=[], events=[])


def sample(frame, force=0, torque=0, sequence=0, body_id='parent-a'):
    return dict(frame=frame, sequence=sequence, body=body_id, force=force, torque=torque,
                force_unit='newton', torque_unit='newton-meter')


class FractureActivationTests(unittest.TestCase):
    def admitted(self, value=None):
        value = world() if value is None else value
        self.assertIs(validate_contract(value), value)
        return value

    def test_force_and_torque_thresholds_are_inclusive_and_independent(self):
        w = self.admitted()
        self.assertEqual(activate_fractures(w, [sample(1, force=9.999)]), [])
        self.assertEqual(activate_fractures(w, [sample(1, force=10)])[0]['cause'], 'measured-force')
        self.assertEqual(activate_fractures(w, [sample(1, torque=20)])[0]['cause'], 'measured-torque')
        self.assertEqual(activate_fractures(w, [sample(1, force=10.001)])[0]['cause'], 'measured-force')

    def test_first_trigger_and_simultaneous_causes_are_retained_once(self):
        w = self.admitted()
        change, = activate_fractures(w, [sample(1, force=10, torque=20), sample(2, force=99)])
        self.assertEqual(change['cause'], 'measured-force+torque')
        self.assertEqual((change['frame'], change['sequence']), (1, 0))
        self.assertEqual(change['fragments'], ['parent-a-piece-1', 'parent-a-piece-2'])

    def test_authored_event_is_distinguished_and_repeated_triggers_do_not_repeat_change(self):
        w = self.admitted()
        w['events'] = [dict(id='break-1', type='break', frame=3, sequence=0, target='parent-a', actor=None, vector=[0, 0, 0]),
                       dict(id='break-2', type='break', frame=4, sequence=0, target='parent-a', actor=None, vector=[0, 0, 0])]
        self.admitted(w)
        change, = activate_fractures(w)
        self.assertEqual(change['cause'], 'authored-break')
        self.assertEqual((change['frame'], change['sequence']), (3, 0))
        self.assertEqual(len(activate_fractures(w)), 1)
        self.assertEqual(change['fragments'], ['parent-a-piece-1', 'parent-a-piece-2'])

    def test_no_break_and_two_independent_parents(self):
        w = self.admitted(world(two=True))
        self.assertEqual(activate_fractures(w, [sample(0, force=9.9)]), [])
        changes = activate_fractures(w, [sample(2, force=10, body_id='parent-b'), sample(3, torque=20)])
        self.assertEqual([change['body'] for change in changes], ['parent-b', 'parent-a'])

    def test_malformed_samples_units_and_order_are_rejected(self):
        w = self.admitted()
        for loads in ([sample(0, force=-1)], [dict(sample(0), force_unit='kilogram')],
                      [sample(24, force=10)], [sample(2), sample(1)], [sample(1, force=float('nan'))]):
            with self.subTest(loads=loads), self.assertRaises((ValueError, PhysicsError)):
                activate_fractures(w, loads)

    def test_measured_stream_stops_at_first_over_limit_sample(self):
        w = self.admitted()
        consumed = []

        def loads():
            for sequence in range(MAX_LOADS + 50):
                consumed.append(sequence)
                yield sample(0, sequence=sequence)

        with self.assertRaises(ValueError):
            activate_fractures(w, loads())
        self.assertEqual(len(consumed), MAX_LOADS + 1)

    def test_ambiguous_nested_ownership_and_fragment_mode_are_rejected(self):
        w = self.admitted()
        w['bodies'][1]['parent'] = 'parent-a'
        with self.assertRaises((ValueError, PhysicsError)):
            activate_fractures(w, [])
        w = self.admitted()
        fragment = w['bodies'][1]
        fragment['mode'] = 'static'; fragment['authority'] = 'static'
        fragment['mass'] = dict(kilograms=0, center_of_mass=[0, 0, 0], inertia=[[0, 0, 0]]*3)
        with self.assertRaises((ValueError, PhysicsError)):
            activate_fractures(w, [])

    def test_authored_event_outside_range_is_rejected(self):
        w = world()
        w['events'] = [dict(id='late', type='break', frame=24, sequence=0, target='parent-a', actor=None, vector=[0, 0, 0])]
        with self.assertRaises(PhysicsError):
            validate_contract(w)


if __name__ == '__main__':
    unittest.main()
