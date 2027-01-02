from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_penetration import inspect
from physics_timing import clock


def body(identifier, shape, position, rotation=(0, 0, 0, 1), mode='static'):
    return dict(id=identifier, category='rigid-body', mode=mode, parent=None,
                transform=dict(translation=list(position), rotation=list(rotation)),
                colliders=[dict(shape=shape, sensor=False, group=1, mask=2**32-1,
                               transform=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1]))])


def world(*bodies):
    return dict(bodies=list(bodies), solver=dict(backend='pybullet', fixed_step=dict(numerator=1, denominator=120), substeps=1),
                fps=dict(numerator=24, denominator=1), frame_range=dict(start=0, end=3))


def pose(identifier, position, rotation=(0, 0, 0, 1)):
    return dict(id=identifier, translation=list(position), rotation=list(rotation))


def sequence(scene, pose_sets):
    schedule = clock(scene)
    count = schedule['solver_steps'] + 1
    if len(pose_sets) != count:
        raise AssertionError(f'Expected {count} solver samples, got {len(pose_sets)}')
    world_hash = hashlib.sha256(json.dumps(scene, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return dict(schema_version=1, kind='hatch-physics-solver-states', world_sha256=world_hash,
                effective_step=schedule['effective_solver_step'],
                samples=[dict(step=index, bodies=poses) for index, poses in enumerate(pose_sets)])


class PenetrationDiagnosticTests(unittest.TestCase):
    def test_rotated_box_overlap_reports_first_bad_step_and_exact_clock(self):
        q = (0, 0, 2 ** -0.5, 2 ** -0.5)
        scene = world(body('beam', dict(type='box', size=[2, .2, .2]), [0, 0, 0]),
                      body('block', dict(type='box', size=[.5, .5, .5]), [0, 2, 0]))
        samples = [[pose('beam', [0, 0, 0], q), pose('block', [0, 2 if step != 3 else .1, 0])]
                   for step in range(11)]
        result = inspect(scene, sequence(scene, samples), penetration_tolerance=.02)
        self.assertEqual(result['label'], 'sampled geometry only')
        self.assertEqual(result['status'], 'penetration')
        self.assertEqual(result['pair'], ['beam', 'block'])
        self.assertEqual(result['first_failing_step'], 3)
        self.assertEqual(result['last_valid_time'], dict(numerator=1, denominator=60))
        self.assertGreater(result['depth'], .02)

    def test_sphere_box_contact_at_tolerance_is_not_a_failure(self):
        scene = world(body('sphere', dict(type='sphere', radius=.5), [0, 1, 0]),
                      body('floor', dict(type='box', size=[4, 1, 4]), [0, 0, 0]))
        samples = [[pose('sphere', [0, .875, 0]), pose('floor', [0, 0, 0])] for _ in range(11)]
        result = inspect(scene, sequence(scene, samples), penetration_tolerance=.125)
        self.assertEqual(result['status'], 'clear')
        self.assertEqual(result['label'], 'sampled geometry only')

    def test_between_clean_output_frames_is_found_in_solver_clock(self):
        scene = world(body('ball', dict(type='sphere', radius=.5), [0, 2, 0]),
                      body('wall', dict(type='box', size=[.2, 4, 4]), [0, 0, 0]))
        samples = []
        for step in range(11):
            x = .55 if step == 5 else 1
            samples.append([pose('ball', [x, 0, 0]), pose('wall', [0, 0, 0])])
        result = inspect(scene, sequence(scene, samples), penetration_tolerance=.001)
        self.assertEqual(result['first_failing_step'], 5)
        self.assertEqual(result['pair'], ['ball', 'wall'])
        self.assertEqual(result['last_valid_time'], dict(numerator=1, denominator=30))
        self.assertEqual(result['failing_time'], dict(numerator=1, denominator=24))

    def test_first_step_penetration_has_no_last_valid_time(self):
        scene = world(body('ball', dict(type='sphere', radius=.5), [0, 0, 0]),
                      body('wall', dict(type='box', size=[.2, 4, 4]), [0, 0, 0]))
        samples = [[pose('ball', [.55, 0, 0]), pose('wall', [0, 0, 0])] for _ in range(11)]
        result = inspect(scene, sequence(scene, samples), penetration_tolerance=.001)
        self.assertEqual(result['first_failing_step'], 0)
        self.assertIsNone(result['last_valid_time'])

    def test_malformed_later_sample_is_rejected_before_any_measurement(self):
        scene = world(body('ball', dict(type='sphere', radius=.5), [0, 0, 0]),
                      body('wall', dict(type='box', size=[.2, 4, 4]), [0, 0, 0]))
        samples = [[pose('ball', [.55, 0, 0]), pose('wall', [0, 0, 0])] for _ in range(11)]
        states = sequence(scene, samples)
        states['samples'][-1]['bodies'][0]['rotation'][3] = float('nan')
        with self.assertRaises(ValueError):
            inspect(scene, states, penetration_tolerance=.001)

    def test_invalid_identity_order_count_hash_clock_and_nonfinite_pose_rejected(self):
        scene = world(body('a', dict(type='sphere', radius=.5), [0, 0, 0]),
                      body('b', dict(type='sphere', radius=.5), [3, 0, 0]))
        valid_samples = [[pose('a', [0, 0, 0]), pose('b', [3, 0, 0])] for _ in range(11)]
        valid = sequence(scene, valid_samples)
        mutations = []
        bad = deepcopy(valid); bad['world_sha256'] = 'b' * 64; mutations.append(bad)
        bad = deepcopy(valid); bad['samples'][0]['step'] = 2; mutations.append(bad)
        bad = deepcopy(valid); bad['samples'][0]['bodies'].reverse(); mutations.append(bad)
        bad = deepcopy(valid); bad['samples'][0]['bodies'].pop(); mutations.append(bad)
        bad = deepcopy(valid); bad['samples'][-1]['bodies'][0]['translation'][0] = float('nan'); mutations.append(bad)
        bad = deepcopy(valid); bad['effective_step'] = dict(numerator=1, denominator=60); mutations.append(bad)
        for states in mutations:
            with self.subTest(states=states):
                with self.assertRaises((ValueError, TypeError)):
                    inspect(scene, states)

    def test_unsupported_shape_and_nondefault_filtering_rejected(self):
        scene = world(body('mesh', dict(type='mesh', vertices=[]), [0, 0, 0]),
                      body('ball', dict(type='sphere', radius=.5), [0, 0, 0]))
        samples = [[pose('mesh', [0, 0, 0]), pose('ball', [0, 0, 0])] for _ in range(11)]
        with self.assertRaises((ValueError, TypeError)):
            inspect(scene, sequence(scene, samples))
        scene['bodies'][0] = body('mesh', dict(type='box', size=[1, 1, 1]), [0, 0, 0])
        scene['bodies'][0]['colliders'][0]['filter'] = {'group': 2}
        with self.assertRaises((ValueError, TypeError)):
            inspect(scene, sequence(scene, samples))

    def test_input_documents_are_unchanged(self):
        scene = world(body('one', dict(type='sphere', radius=.5), [0, 0, 0]),
                      body('two', dict(type='sphere', radius=.5), [3, 0, 0]))
        samples = [[pose('one', [0, 0, 0]), pose('two', [3, 0, 0])] for _ in range(11)]
        states = sequence(scene, samples)
        before_scene, before_states = deepcopy(scene), deepcopy(states)
        inspect(scene, states)
        self.assertEqual(scene, before_scene)
        self.assertEqual(states, before_states)

    def test_body_and_pair_step_work_are_bounded(self):
        many = [body(f'b{index}', dict(type='sphere', radius=.1), [index * 2, 0, 0])
                for index in range(129)]
        too_many = world(*many)
        with self.assertRaises(ValueError):
            inspect(too_many, {})

        scene = world(*many[:128])
        scene['frame_range']['end'] = 125
        scene['solver']['fixed_step'] = dict(numerator=1, denominator=24)
        poses = [pose(item['id'], item['transform']['translation']) for item in scene['bodies']]
        states = sequence(scene, [poses for _ in range(125)])
        with self.assertRaisesRegex(ValueError, 'Pair-step work'):
            inspect(scene, states)


if __name__ == '__main__':
    unittest.main()
