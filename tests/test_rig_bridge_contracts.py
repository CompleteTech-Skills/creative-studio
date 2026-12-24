"""3D-to-2D bridge contracts, shared framing math and the planning command."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import bridge_2d3d
import bridge_2d3d_contracts as bridge
from rig_errors import RigError, object_hash, read_json

EXAMPLE = ROOT / 'examples/bridge-2d3d/humanoid-game-npc.json'
CODEX = ROOT / 'profiles/codex-v1.json'
FRONT = dict(azimuth_deg=0, elevation_deg=0)
RIGHT = dict(azimuth_deg=270, elevation_deg=0)
LEFT = dict(azimuth_deg=90, elevation_deg=0)
ISOMETRIC = dict(azimuth_deg=45, elevation_deg=30)
IDLE = [[-.3, 0., -.9], [.3, 1.2, 1.]]
JUMPING = [[-.3, 0., -.9], [.3, 1.9, 1.]]
RUNNING = [[-.35, 0., -1.1], [.35, 1.1, 1.3]]


def codex_spec(clips=None):
    """Map every codex-v1 state; only idle, jumping and running need their own clip."""
    profile = read_json(CODEX)
    states = {}
    for state in profile['states']:
        name = state['id']
        view = {'running-right': RIGHT, 'running-left': LEFT}.get(name, FRONT)
        states[name] = dict(clip=(clips or {}).get(name, 'neutral'), view=dict(view), root_motion='in-place')
    return dict(schema_version=1, kind='bridge-3d-to-2d-spec', id='test', version='1.0.0',
                source=dict(kind='rig', path='rig', sha256='a' * 64),
                profile=dict(id='codex-v1', path=None, sha256=object_hash(profile)), states=states,
                framing=dict(margin_px=5, review=dict(status='pending', framing_sha256=None, reviewer=None,
                                                      reviewer_kind=None, note='Not reviewed.')),
                output=dict(supersample=2, resampling='lanczos'), provenance='3d-rendered')


def measured(profile):
    boxes = {'jumping': JUMPING, 'running-right': RUNNING, 'running-left': RUNNING, 'running': RUNNING}
    return {state['id']: dict(bounds=boxes.get(state['id'], IDLE),
                              frames=[dict(time=.1 * i, root_offset_m=[0., 0., 0.]) for i in range(state['frames'])])
            for state in profile['states']}


def approve(spec, profile, samples):
    """Follow the documented review: read the proposal, then sign its hash."""
    try:
        bridge.build_plan(spec, profile, samples, fixture=True)
    except RigError as exc:
        proposal = exc.report['observed']['proposal']
    spec['framing']['review'] = dict(status='approved', framing_sha256=proposal['framing_sha256'],
                                     reviewer='Test', reviewer_kind='synthetic-test', note='Fixture.')
    return spec


def reviewed():
    profile = read_json(CODEX)
    samples = measured(profile)
    spec = approve(codex_spec(), profile, samples)
    return spec, profile, bridge.build_plan(spec, profile, samples, fixture=True)


class BridgeTestCase(unittest.TestCase):
    def rejects(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report


class ContractTests(BridgeTestCase):
    def test_published_schemas_match_and_describe_the_example(self):
        from jsonschema import Draft202012Validator
        for name, schema in bridge.schemas().items():
            Draft202012Validator.check_schema(schema)
            self.assertEqual(read_json(ROOT / 'profiles' / name), schema)
        published = Draft202012Validator(bridge.schemas()['bridge-3d-to-2d-spec.schema.json'])
        self.assertEqual(list(published.iter_errors(read_json(EXAMPLE))), [])

    def test_malformed_specs_are_rejected(self):
        payload = dict(path='notes/lines.json', sha256='a' * 64, bytes=1)
        bridge.validate(codex_spec())
        bridge.validate(dict(codex_spec(), extensions=[dict(namespace='outline', payload=payload)]))
        changes = [('BRIDGE_SCHEMA', lambda s: s.update(schema_version=True)),
                   ('BRIDGE_SCHEMA', lambda s: s.update(extra=1)),
                   ('BRIDGE_SCHEMA', lambda s: s.update(version='1.0')),
                   ('BRIDGE_SCHEMA', lambda s: s.update(extensions=[dict(namespace='x')])),
                   ('RIG_PATH', lambda s: s.update(extensions=[dict(namespace='x', payload=dict(
                       path='../x', sha256='a' * 64, bytes=1))])),
                   ('BRIDGE_SCHEMA', lambda s: s.update(provenance='imagegen')),
                   ('BRIDGE_SCHEMA', lambda s: s.pop('provenance')),
                   ('BRIDGE_SCHEMA', lambda s: s['output'].update(supersample=5)),
                   ('BRIDGE_SCHEMA', lambda s: s['output'].update(supersample=2.)),
                   ('BRIDGE_SCHEMA', lambda s: s['output'].update(resampling='box')),
                   ('BRIDGE_SCHEMA', lambda s: s['framing'].update(margin_px=-1)),
                   ('BRIDGE_SCHEMA', lambda s: s['framing']['review'].update(status='approved')),
                   ('BRIDGE_SCHEMA', lambda s: s['states']['idle']['view'].update(azimuth_deg=360)),
                   ('BRIDGE_SCHEMA', lambda s: s['states']['idle']['view'].update(elevation_deg=91)),
                   ('BRIDGE_SCHEMA', lambda s: s['source'].update(sha256='A' * 64)),
                   ('RIG_NONFINITE', lambda s: s['states']['idle']['view'].update(azimuth_deg=math.nan)),
                   ('RIG_PATH', lambda s: s['source'].update(path='../rig')),
                   ('BRIDGE_PROFILE', lambda s: s['profile'].update(id='other')),
                   ('BRIDGE_CLIP', lambda s: s['source'].update(kind='model3d')),
                   ('BRIDGE_KIND', lambda s: s.update(kind='hatch-3d-rig'))]
        for index, (code, change) in enumerate(changes):
            with self.subTest(index=index):
                spec = codex_spec()
                change(spec)
                self.rejects(code, bridge.validate, spec)

    def test_state_mapping_must_match_the_exact_profile(self):
        profile = read_json(CODEX)
        for change in (lambda s: s.pop('waving'), lambda s: s.update(walking=s.pop('waving')),
                       lambda s: s.update(walking=deepcopy(s['idle']))):
            spec = codex_spec()
            change(spec['states'])
            self.rejects('BRIDGE_STATE_MISMATCH', bridge.check_profile, spec, profile)
        edited = deepcopy(profile)
        edited['states'][0]['durations'][0] += 10
        self.rejects('BRIDGE_PROFILE_STALE', bridge.check_profile, codex_spec(), edited)
        edited['states'][1]['id'] = 'idle'
        self.rejects('BRIDGE_PROFILE', bridge.check_profile, codex_spec(), edited)
        spec = codex_spec()
        spec['framing']['margin_px'] = 96
        self.rejects('BRIDGE_MARGIN', bridge.check_profile, spec, profile)

    def test_directional_states_must_face_their_own_way(self):
        profile = read_json(CODEX)
        for name, view in (('running-right', LEFT), ('running-left', RIGHT), ('running-right', FRONT)):
            spec = codex_spec()
            spec['states'][name]['view'] = dict(view)
            self.assertEqual(self.rejects('BRIDGE_FACING', bridge.check_profile, spec, profile)['asset'], name)
        spec = codex_spec()
        spec['states']['running-right']['view'] = dict(azimuth_deg=315, elevation_deg=20)
        bridge.check_profile(spec, profile)


class FramingTests(BridgeTestCase):
    def test_named_views_follow_the_z_forward_rig(self):
        self.assertEqual({name: bridge.view_basis(dict(azimuth_deg=a, elevation_deg=e))[2]
                          for name, (a, e) in bridge.VIEWS.items()},
                         dict(front=[0, 0, 1], left_profile=[1, 0, 0], back=[0, 0, -1], right_profile=[-1, 0, 0]))
        viewport = bridge.shared_viewport(IDLE, [RIGHT, LEFT], [192, 208])
        nose = [0., .5, 1.]
        self.assertGreater(bridge.project(nose, RIGHT, viewport)[0], viewport['pivot_px'][0])
        self.assertLess(bridge.project(nose, LEFT, viewport)[0], viewport['pivot_px'][0])
        for view in (ISOMETRIC, dict(azimuth_deg=0, elevation_deg=90), dict(azimuth_deg=200, elevation_deg=-35)):
            axes = bridge.view_basis(view)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(sum(a * b for a, b in zip(axes[i], axes[j])), float(i == j))
            right, up, camera = axes
            self.assertAlmostEqual(right[1] * up[2] - right[2] * up[1], camera[0])

    def test_one_camera_serves_idle_jumping_and_running(self):
        for cell in ([192, 208], [128, 128], [320, 96]):
            views = [FRONT, RIGHT, LEFT]
            clips = [(IDLE, FRONT), (JUMPING, FRONT), (RUNNING, RIGHT), (RUNNING, LEFT)]
            shared = bridge.merge_bounds(bounds for bounds, _ in clips)
            viewport = bridge.shared_viewport(shared, views, cell, margin_px=5)
            self.assertAlmostEqual(viewport['ortho_width_m'] / viewport['ortho_height_m'], cell[0] / cell[1])
            # The order of clips and views cannot change the frustum.
            self.assertEqual(viewport, bridge.shared_viewport(
                bridge.merge_bounds(bounds for bounds, _ in reversed(clips)), views[::-1], cell, margin_px=5))
            boxes = [bridge.pixel_bounds(bounds, view, viewport) for bounds, view in clips]
            whole = [bridge.pixel_bounds(shared, view, viewport) for view in views]
            for box in boxes + whole:
                self.assertGreaterEqual(min(box[0], box[1]), 5 - 1e-9)
                self.assertLessEqual(box[2], cell[0] - 5 + 1e-9)
                self.assertLessEqual(box[3], cell[1] - 5 + 1e-9)
            used = (max(b[2] for b in whole) - min(b[0] for b in whole), max(b[3] for b in whole) - min(b[1] for b in whole))
            self.assertAlmostEqual(max(used[0] / (cell[0] - 10), used[1] / (cell[1] - 10)), 1)
            # Same meter, same pixels; same ground, same row.
            for view in views:
                foot, head = bridge.project([0, 0, 0], view, viewport), bridge.project([0, 1, 0], view, viewport)
                self.assertEqual(foot, viewport['pivot_px'])
                self.assertAlmostEqual(foot[1] - head[1], viewport['pixels_per_meter'])
            self.assertAlmostEqual(viewport['pivot_px'][1], cell[1] - 5)

    def test_scale_follows_the_content_size(self):
        small = [[value * .1 for value in point] for point in IDLE]
        large = bridge.shared_viewport(IDLE, [FRONT, RIGHT], [192, 208], margin_px=5)
        tiny = bridge.shared_viewport(small, [FRONT, RIGHT], [192, 208], margin_px=5)
        self.assertAlmostEqual(tiny['ortho_height_m'], large['ortho_height_m'] * .1)
        self.assertAlmostEqual(tiny['pivot_px'][1], large['pivot_px'][1])

    def test_frustum_matches_the_camera3d_reference(self):
        import numpy as np
        from camera3d_math import project, projection_matrix
        optics = read_json(ROOT / 'examples/camera3d/optics.json')
        render = read_json(ROOT / 'examples/camera3d/render.json')
        render.update(width=192, height=208, overscan=1)
        # Content below the ground also moves the camera center off the pivot.
        bounds = [[-.2, -.3, -.8], [.5, 1.4, 1.1]]
        for view in (FRONT, RIGHT, ISOMETRIC, dict(azimuth_deg=0, elevation_deg=90)):
            viewport = bridge.shared_viewport(bounds, [FRONT, view], [192, 208], margin_px=7)
            optics['projection'] = dict(type='orthographic', orthographic_height_m=viewport['ortho_height_m'],
                                        shift_x=0, shift_y=0, near_clip_m=viewport['near_m'], far_clip_m=viewport['far_m'])
            world = np.linalg.inv(bridge.view_matrix(view, viewport))
            matrix = projection_matrix(optics, render)
            for point in bridge._corners(bounds) + [[0, 0, 0]]:
                expected = project(point, world, matrix, 192, 208)
                self.assertTrue(expected['inside'], (view, point, expected))
                for left, right in zip(expected['pixel'], bridge.project(point, view, viewport)):
                    self.assertAlmostEqual(left, right, places=7)

    def test_unusable_bounds_are_rejected(self):
        frame = lambda bounds, margin=5: bridge.shared_viewport(bounds, [FRONT], [192, 208], margin_px=margin)
        for bounds in ([[0, 0, 0], [0, 0, 0]], [[0, 1, 0], [1, 0, 1]], [[0, 0, 0], [math.inf, 1, 1]],
                       [[0, 0, 0], [math.nan, 1, 1]], [[0, 0, 0], [0, 0, 5]]):
            self.rejects('BRIDGE_BOUNDS', frame, bounds)
        self.rejects('BRIDGE_MARGIN', frame, IDLE, 96)
        frame([[0, 0, 0], [0, 1, 0]])  # A flat card is still visible.

    def test_sample_times_do_not_repeat_the_loop_seam(self):
        self.assertEqual(bridge.sample_times(2., 4, True), [0., .5, 1., 1.5])
        self.assertEqual(bridge.sample_times(2., 5, False), [0., .5, 1., 1.5, 2.])
        self.assertEqual(bridge.sample_times(2., 1, False), [0.])


class ReviewTests(BridgeTestCase):
    def test_only_the_exact_reviewed_framing_is_planned(self):
        profile = read_json(CODEX)
        samples = measured(profile)
        report = self.rejects('BRIDGE_FRAMING_UNREVIEWED', bridge.build_plan, codex_spec(), profile, samples, fixture=True)
        spec, _, plan = reviewed()
        self.assertEqual(plan['viewport'], report['observed']['proposal']['viewport'])
        self.assertFalse(plan['rendered'])
        self.assertEqual([row['state'] for row in plan['states']], [state['id'] for state in profile['states']])
        rejected = deepcopy(spec)
        rejected['framing']['review']['status'] = 'rejected'
        self.rejects('BRIDGE_FRAMING_UNREVIEWED', bridge.build_plan, rejected, profile, samples, fixture=True)
        for change in (lambda s: s['framing'].update(margin_px=6), lambda s: s['output'].update(supersample=3),
                       lambda s: s['states']['idle']['view'].update(azimuth_deg=10),
                       lambda s: s['source'].update(sha256='b' * 64)):
            edited = deepcopy(spec)
            change(edited)
            self.rejects('BRIDGE_FRAMING_STALE', bridge.build_plan, edited, profile, samples, fixture=True)
        taller = deepcopy(samples)
        taller['jumping']['bounds'] = [JUMPING[0], [.3, 2.1, 1.]]
        self.rejects('BRIDGE_FRAMING_STALE', bridge.build_plan, spec, profile, taller, fixture=True)
        taller['jumping']['frames'].pop()
        self.rejects('BRIDGE_FRAMES', bridge.build_plan, spec, profile, taller, fixture=True)

    def test_floating_point_noise_does_not_void_a_review(self):
        noisy = [[math.nextafter(value, 9) for value in IDLE[0]], [math.nextafter(value, -9) for value in IDLE[1]]]
        self.assertNotEqual(noisy, IDLE)
        self.assertEqual(json.dumps(bridge.rounded_bounds(*noisy)), json.dumps(bridge.rounded_bounds(*IDLE)))
        self.assertEqual(json.dumps(bridge.rounded_bounds([-1e-12] * 3, [1.] * 3)[0]), '[0.0, 0.0, 0.0]')

    def test_receipt_binds_every_frame_to_its_plan(self):
        spec, profile, plan = reviewed()
        hashes = {row['state']: [f'{index:064x}' for index in range(len(row['frames']))] for row in plan['states']}
        receipt = bridge.build_receipt(plan, hashes)
        self.assertIs(bridge.validate_receipt(receipt, spec, profile), receipt)
        self.assertEqual((receipt['provenance'], receipt['review_status']), ('3d-rendered', 'pending'))
        self.rejects('BRIDGE_FRAMES', bridge.build_receipt, plan, {**hashes, 'idle': hashes['idle'][:-1]})
        self.rejects('BRIDGE_SCHEMA', bridge.build_receipt, plan, {**hashes, 'idle': ['x'] * 6})
        changes = [('BRIDGE_SCHEMA', lambda r: r.update(review_status='approved')),
                   ('BRIDGE_VIEWPORT', lambda r: r['viewport'].update(ortho_width_m=9)),
                   ('BRIDGE_VIEW_MATRIX', lambda r: r['states'][0]['view_matrix'][1].__setitem__(3, 4.)),
                   ('BRIDGE_VIEW_MATRIX', lambda r: r['states'][0]['view'].update(azimuth_deg=180)),
                   ('BRIDGE_PIXEL_BOUNDS', lambda r: r['states'][0]['pixel_bounds'].__setitem__(0, 0.)),
                   ('BRIDGE_FRAMES', lambda r: r['states'][0]['frames'].reverse()),
                   ('BRIDGE_STATE_MISMATCH', lambda r: r['states'].append(r['states'][0])),
                   ('BRIDGE_STATE_MISMATCH', lambda r: r['states'].reverse()),
                   ('BRIDGE_STATE_MISMATCH', lambda r: r['states'][0]['frames'].pop()),
                   ('BRIDGE_RECEIPT_STALE', lambda r: r.update(spec_sha256='c' * 64)),
                   ('BRIDGE_RECEIPT_STALE', lambda r: r.update(version='2.0.0')),
                   ('BRIDGE_RECEIPT_STALE', lambda r: r['source'].update(sha256='c' * 64))]
        for index, (code, change) in enumerate(changes):
            with self.subTest(index=index):
                edited = deepcopy(receipt)
                change(edited)
                self.rejects(code, bridge.validate_receipt, edited, spec, profile)
        repeated = deepcopy(receipt)
        repeated['states'].append(repeated['states'][0])
        self.rejects('BRIDGE_STATE_MISMATCH', bridge.validate, repeated)


class SourceTests(BridgeTestCase):
    @classmethod
    def setUpClass(cls):
        from rig_animation import clip_from_poses
        from rig_models import load_rig
        from rig_skeleton import neutral_pose
        cls.rig = load_rig(ROOT / 'examples/rig-3d/quadruped')
        root = cls.rig.skeleton['root']
        rest = next(b['rest']['translation'] for b in cls.rig.skeleton['bones'] if b['id'] == root)
        poses = [neutral_pose(cls.rig.skeleton) for _ in range(3)]
        poses[1]['bones'][root] = dict(translation=[rest[0], rest[1] + .8, rest[2]])
        cls.rig.clips['jump'] = clip_from_poses(cls.rig, 'jump', [0., .5, 1.], poses)
        cls.profile = read_json(CODEX)
        cls.spec = codex_spec({'jumping': 'jump', 'running-right': 'trot', 'running-left': 'trot', 'running': 'trot'})
        cls.counts = {state['id']: state['frames'] for state in cls.profile['states']}

    def test_every_deformed_vertex_stays_inside_the_shared_cell(self):
        from rig_animation import evaluate_animation
        from rig_skinning import evaluate_deformation
        samples = bridge_2d3d.measure_rig(self.rig, self.spec['states'], self.counts)
        spec = approve(deepcopy(self.spec), self.profile, samples)
        plan = bridge.build_plan(spec, self.profile, samples, fixture=True)
        rows = {row['state']: row for row in plan['states']}
        self.assertLess(rows['jumping']['pixel_bounds'][1], rows['idle']['pixel_bounds'][1] - 20)
        for name in ('idle', 'jumping', 'running-right'):
            for frame in rows[name]['frames']:
                pose = evaluate_animation(self.rig, rows[name]['clip'], frame['time'])['pose']
                for mesh in evaluate_deformation(self.rig, pose).values():
                    for vertex in (mesh['positions'] + frame['root_offset_m'])[::7]:
                        x, y = bridge.project(vertex, rows[name]['view'], plan['viewport'])
                        self.assertTrue(5 - 1e-3 <= x <= 187 + 1e-3 and 5 - 1e-3 <= y <= 203 + 1e-3, (name, x, y))

    def test_in_place_removes_travel_but_keeps_height(self):
        states = {'running-right': self.spec['states']['running-right'], 'jumping': self.spec['states']['jumping']}
        counts = {name: self.counts[name] for name in states}
        locked = bridge_2d3d.measure_rig(self.rig, states, counts)
        moving = bridge_2d3d.measure_rig(self.rig, {name: {**binding, 'root_motion': 'embedded'}
                                                    for name, binding in states.items()}, counts)
        self.assertLess(locked['running-right']['bounds'][1][2], moving['running-right']['bounds'][1][2] - .3)
        self.assertLess(locked['running-right']['frames'][-1]['root_offset_m'][2], -.3)
        self.assertEqual(locked['jumping']['bounds'], moving['jumping']['bounds'])
        self.assertGreater(locked['jumping']['bounds'][1][1], 1.9)
        states['jumping'] = {**states['jumping'], 'clip': 'missing'}
        self.assertEqual(self.rejects('BRIDGE_CLIP', bridge_2d3d.measure_rig, self.rig, states, counts)['observed'], ['missing'])


class CommandTests(BridgeTestCase):
    def run_command(self, *arguments, blocked=()):
        code = """import sys,importlib.abc
sys.path.insert(0,'scripts')
blocked=set(sys.argv.pop(1).split(','))
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in blocked:raise ImportError('Import forbidden: '+fullname)
sys.meta_path.insert(0,Block())
import bridge_2d3d
raise SystemExit(bridge_2d3d.main())
"""
        process = subprocess.run([sys.executable, '-c', code, ','.join(blocked), *arguments], cwd=ROOT,
                                 capture_output=True, text=True)
        output, other = (process.stderr, process.stdout) if process.returncode else (process.stdout, process.stderr)
        self.assertEqual(other, '', output)
        return process.returncode, json.loads(output)

    def plan_edited(self, change, blocked=()):
        spec = read_json(EXAMPLE)
        change(spec)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'spec.json'
            path.write_text(json.dumps(spec), encoding='utf-8')
            return self.run_command('plan', '--spec', str(path), '--root', '.', blocked=blocked)

    def test_capabilities_need_no_optional_package(self):
        status, result = self.run_command('capabilities', blocked=('numpy', 'jsonschema', 'PIL', 'bpy', 'hatch'))
        self.assertEqual(status, 0, result)
        self.assertFalse(result['renders'])
        self.assertEqual(result['builtin_profile']['sha256'], object_hash(read_json(CODEX)))
        self.assertEqual(result['views']['right_profile']['camera_direction'], [-1, 0, 0])

    def test_planning_and_rejection_never_import_the_2d_engine(self):
        engine = ('PIL', 'hatch', 'profile_spec', 'asset_contracts', 'compose_atlas', 'playwright', 'bpy')
        status, plan = self.run_command('plan', '--spec', str(EXAMPLE), '--root', '.', blocked=engine)
        self.assertEqual(status, 0, plan)
        self.assertEqual((plan['source']['fixture'], plan['rendered'], len(plan['states'])), (True, False, 3))

        def rename(spec):
            spec['states']['jogging'] = spec['states'].pop('walk')

        def unreview(spec):
            spec['framing']['review'].update(status='pending', framing_sha256=None)
        # A wrong mapping stops before any 3D data is loaded.
        for code, change, blocked in (('BRIDGE_STATE_MISMATCH', rename, (*engine, 'numpy')),
                                      ('BRIDGE_FRAMING_UNREVIEWED', unreview, engine),
                                      ('BRIDGE_SOURCE_STALE', lambda s: s['source'].update(sha256='d' * 64), engine)):
            status, result = self.plan_edited(change, blocked)
            self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        self.assertEqual(plan['viewport'], self.plan_edited(unreview, engine)[1]['error']['observed']['proposal']['viewport'])

    def test_static_model3d_source_shares_the_same_path(self):
        document = read_json(ROOT / 'examples/model3d-contracts/robotic.json')

        def prop(spec):
            spec['source'] = dict(kind='model3d', path='examples/model3d-contracts/robotic.json', sha256=object_hash(document))
            for binding in spec['states'].values():
                binding['clip'] = None
        status, result = self.plan_edited(prop)
        self.assertEqual((status, result['error']['code']), (2, 'BRIDGE_FRAMING_STALE'), result)
        proposal = result['error']['observed']['proposal']
        self.assertEqual(proposal['bounds_m'], bridge.rounded_bounds(
            document['measurements']['bounds']['minimum'], document['measurements']['bounds']['maximum']))

        def approved(spec):
            prop(spec)
            spec['framing']['review']['framing_sha256'] = proposal['framing_sha256']
        status, plan = self.plan_edited(approved)
        self.assertEqual(status, 0, plan)
        self.assertEqual({frame['time'] for row in plan['states'] for frame in row['frames']}, {0})

    def test_missing_input_is_a_structured_failure(self):
        status, result = self.run_command('plan', '--spec', 'examples/bridge-2d3d/absent.json')
        self.assertEqual((status, result['error']['code']), (2, 'BRIDGE_INPUT_OR_DEPENDENCY'))


if __name__ == '__main__':
    unittest.main()
