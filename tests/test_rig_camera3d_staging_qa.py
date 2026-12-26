"""Staging checks: independent sight-line geometry, axis rules, tested suggestions and hostile input."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import camera3d_staging_qa
from camera3d_math import look_at
from camera3d_staging_qa import check_staging, scene_shot
from rig_errors import RigError
from rig_math import axis_angle, compose
from scene3d_contracts import canonical_bytes
from scene3d_example import build_example, node
from scene3d_geometry import Mesh, box as box_mesh, wall
from test_rig_camera3d_contracts import fixtures

A, B = (-1., 1.6, 0.), (1., 1.6, 0.)


def view(position, target):
    return compose(position, look_at(position, target), (1, 1, 1)).tolist()


def sample(frame, camera, subject=A, line=(A, B), obstacles=(), projection='perspective', target=None):
    return dict(frame=frame, world_matrix=view(camera, subject if target is None else target), projection=projection,
                subject_m=list(subject), line_m=None if line is None else [list(p) for p in line], obstacles=list(obstacles))


def shot(name, camera, line=('ann', 'bob'), frames=3, **fields):
    if line is None:
        fields['line'] = None
        return dict(id=name, line=None, samples=[sample(k, camera, **fields) for k in range(frames)])
    return dict(id=name, line=list(line), samples=[sample(k, camera, **fields) for k in range(frames)])


def box(name, minimum, maximum):
    return dict(id=name, minimum=list(minimum), maximum=list(maximum))


def moved(shots, report):
    """The sequence with every suggested offset applied to its camera."""
    offsets = {item['shot']: item['nudge_m'] for item in report['warnings']}
    result = []
    for value in shots:
        samples = [dict(item, world_matrix=[list(row) for row in item['world_matrix']]) for item in value['samples']]
        for item in samples:
            for axis in range(3):
                item['world_matrix'][axis][3] += offsets.get(value['id'], (0, 0, 0))[axis]
        result.append(dict(value, samples=samples))
    return result


def least(function):
    """Minimum of a convex function on [0, 1]."""
    low, high = 0., 1.
    for _ in range(80):
        one, two = low+(high-low)/3, high-(high-low)/3
        low, high = (low, two) if function(one) < function(two) else (one, high)
    return min(function(low), function(0.), function(1.))


WALL = box('wall', (-1.2, 0, 1), (-.8, 3, 1.2))


class StagingTests(unittest.TestCase):
    def codes(self, shots, **options):
        return [item['code'] for item in check_staging(shots, **options)['warnings']]

    def axis(self, *shots):
        return [cut['axis'] for cut in check_staging(list(shots))['cuts']]

    def test_reports_an_injected_wall_and_a_reverse_angle_cut(self):
        shots = [shot('wide', (0, 1.6, 6)), shot('on-ann', (-1, 1.6, 4), obstacles=[WALL]),
                 shot('reverse', (1, 1.6, -4), subject=B)]
        report = check_staging(shots)
        self.assertFalse(report['ok'])
        hidden, crossed = report['warnings']
        self.assertEqual((hidden['code'], hidden['shot'], hidden['frame'], hidden['last_frame'], hidden['obstacles']),
                         ('CAM_OCCLUDED', 'on-ann', 0, 2, ['wall']))
        self.assertEqual((crossed['code'], crossed['shot'], crossed['frame'], crossed['previous_shot'], crossed['previous_frame']),
                         ('CAM_AXIS_CROSS', 'reverse', 0, 'on-ann', 2))
        self.assertEqual(crossed['line'], ['ann', 'bob'])
        self.assertEqual([cut['axis'] for cut in report['cuts']], ['kept', 'crossed'])
        self.assertEqual([row['occluded_samples'] for row in report['shots']], [0, 3, 0])
        # The reverse is mirrored to the same distance on the other side of the line.
        self.assertEqual(crossed['nudge_m'], [0, 0, 8])
        self.assertTrue(check_staging(moved(shots, report))['ok'])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_passes_a_properly_staged_dialogue(self):
        beside = box('lamp', (-2.5, 0, 1), (-2, 2, 1.5))
        report = check_staging([shot('wide', (0, 1.6, 6), obstacles=[beside]), shot('on-ann', (.8, 1.7, 1.2), obstacles=[beside]),
                                shot('on-bob', (-.8, 1.7, 1.2), subject=B, obstacles=[beside])])
        self.assertTrue(report['ok'])
        self.assertEqual(report['warnings'], [])
        self.assertEqual([cut['axis'] for cut in report['cuts']], ['kept', 'kept'])

    def test_names_the_exact_frames_of_every_blocked_run(self):
        # A post slides across the sight line at x=-1, away, and back.
        path = [0, -.4, -.9, -1, -1.1, -1.6, -1.05, 0]
        samples = [sample(10+k, (-1, 1.6, 4), obstacles=[box('post', (x-.02, 0, 2), (x+.02, 3, 2.04)), box('floor', (-9, -1, -9), (9, 0, 9))])
                   for k, x in enumerate(path)]
        report = check_staging([dict(id='s', line=None, samples=[dict(item, line_m=None) for item in samples])])
        self.assertEqual([(w['frame'], w['last_frame'], w['obstacles']) for w in report['warnings']],
                         [(13, 13, ['post']), (16, 16, ['post'])])
        wide = check_staging([dict(id='s', line=['ann', 'bob'], samples=samples)], sight_radius_m=.09)
        self.assertEqual([(w['frame'], w['last_frame']) for w in wide['warnings']], [(12, 14), (16, 16)])

    def test_sight_radius_measures_the_gap_beside_the_line(self):
        for gap, radius, hit in ((.2, .19, False), (.2, .21, True), (.001, 0, False), (0, 0, True)):
            with self.subTest(gap=gap, radius=radius):
                obstacle = box('edge', (-1+gap, 0, 2), (0, 3, 3))
                self.assertEqual(bool(self.codes([shot('s', (-1, 1.6, 4), obstacles=[obstacle])], sight_radius_m=radius)), hit)

    def test_both_ends_keep_the_sight_radius(self):
        # A surface just behind the camera or the subject counts, although it never crosses the line between them.
        for z in (4.03, -.03):
            with self.subTest(z=z):
                self.assertEqual(self.codes([shot('s', (-1, 1.6, 4), obstacles=[box('b', (-3, 0, z), (3, 3, z))])]), ['CAM_OCCLUDED'])
                self.assertEqual(self.codes([shot('s', (-1, 1.6, 4), obstacles=[box('b', (-3, 0, z), (3, 3, z))])], sight_radius_m=.02), [])

    def test_boxes_match_an_independent_distance_search(self):
        rng, counts = random.Random(791), [0, 0]
        for _ in range(500):
            low = np.array([rng.uniform(-1.5, .5) for _ in range(3)])
            high = low+[rng.choice((0, rng.uniform(.01, 2))) for _ in range(3)]
            start, end = (np.array([rng.uniform(-2, 2) for _ in range(3)]) for _ in range(2))
            if rng.random() < .2:
                start[1] = end[1]           # level sight lines are the common case
            gap = least(lambda t: float(np.linalg.norm(np.maximum(np.maximum(low-(start+t*(end-start)), start+t*(end-start)-high), 0))))
            radius = rng.uniform(0, .5)
            if abs(gap-radius) < 1e-6 or any(np.all((p > low) & (p < high)) for p in (start, end)):
                continue
            item = dict(sample(0, (0, 0, 1), subject=(0, 0, 0), line=None, obstacles=[box('b', low.tolist(), high.tolist())]),
                        world_matrix=compose(start, (0, 0, 0, 1), (1, 1, 1)).tolist(), subject_m=end.tolist())
            found = bool(self.codes([dict(id='s', line=None, samples=[item])], sight_radius_m=radius, max_nudge_m=0))
            self.assertEqual(found, gap < radius, (low, high, start, end, radius, gap))
            counts[found] += 1
        self.assertGreater(min(counts), 40)

    def test_triangles_match_an_independent_distance_search(self):
        rng, counts = random.Random(792), [0, 0]
        shares = np.array([(i/60, j/60) for i in range(61) for j in range(61-i)])
        for trial in range(400):
            corners = np.array([[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)])
            start, end = (np.array([rng.uniform(-2, 2) for _ in range(3)]) for _ in range(2))
            if trial % 4 == 0:              # all in one plane
                corners[:, 1] = start[1] = end[1] = 0
            u, v = corners[1]-corners[0], corners[2]-corners[0]
            # Dense points on the triangle can only overestimate the gap, by less than their spacing.
            points = corners[0]+shares[:, :1]*u+shares[:, 1:]*v
            along = np.clip((points-start) @ (end-start)/((end-start) @ (end-start)), 0, 1)
            gap = float(np.linalg.norm(points-start-along[:, None]*(end-start), axis=1).min())
            margin = 2*max(np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(u-v))/60
            radius = rng.uniform(0, .5)
            if radius <= gap <= radius+margin:
                continue
            item = dict(sample(0, (0, 0, 1), subject=(0, 0, 0), line=None,
                               obstacles=[dict(id='t', vertices_m=corners.tolist(), triangles=[[0, 1, 2]])]),
                        world_matrix=compose(start, (0, 0, 0, 1), (1, 1, 1)).tolist(), subject_m=end.tolist())
            found = bool(self.codes([dict(id='s', line=None, samples=[item])], sight_radius_m=radius, max_nudge_m=0))
            self.assertEqual(found, gap < radius, (corners, start, end, radius, gap))
            counts[found] += 1
        self.assertGreater(min(counts), 40)

    def test_a_shell_around_both_does_not_hide_the_subject(self):
        room = box('room', (-5, -1, -5), (5, 4, 5))
        self.assertEqual(self.codes([shot('inside', (0, 1.6, 4), obstacles=[room])]), [])
        self.assertEqual(self.codes([shot('outside', (0, 1.6, 6), obstacles=[room])]), ['CAM_OCCLUDED'])

    def test_axis_needs_consecutive_shots_of_the_same_two_actors(self):
        front, back = shot('front', (0, 1.6, 5)), shot('back', (0, 1.6, -5))
        self.assertEqual(self.axis(front, back), ['crossed'])
        # Naming the actors in the other order is the same line.
        turned = shot('back', (0, 1.6, -5), line=('bob', 'ann'))
        for item in turned['samples']:
            item['line_m'].reverse()
        self.assertEqual(self.axis(front, turned), ['crossed'])
        self.assertEqual(self.axis(front, shot('insert', (0, 1.6, 3), line=None), back), ['not-compared']*2)
        self.assertEqual(self.axis(front, shot('other', (0, 1.6, -5), line=('ann', 'cat'))), ['not-compared'])
        stacked = ((0, 0, 0), (0, 2, 0))
        above = dict(back, samples=[dict(item, line_m=[list(p) for p in stacked]) for item in back['samples']])
        self.assertEqual(self.axis(front, above), ['not-compared'])
        self.assertIsNone(check_staging([above])['shots'][0]['entry_axis_angle_rad'])

    def test_a_camera_on_the_line_is_neutral(self):
        front, back = shot('front', (0, 1.6, 5)), shot('back', (0, 1.6, -5))
        self.assertEqual(self.axis(front, shot('on-line', (5, 1.6, .05)), back), ['neutral', 'neutral'])
        self.assertEqual(self.axis(front, shot('overhead', (0, 9, .05), subject=(0, 1.6, 0))), ['neutral'])
        self.assertEqual(self.axis(front, shot('off-line', (5, 1.6, -.5))), ['crossed'])
        self.assertAlmostEqual(check_staging([front])['shots'][0]['entry_axis_angle_rad'], -math.pi/2)

    def test_a_visible_move_across_the_line_sets_the_new_side(self):
        move = dict(id='move', line=['ann', 'bob'], samples=[sample(k, (5*math.sin(a), 1.6, 5*math.cos(a)), subject=(0, 1.6, 0))
                                                            for k, a in enumerate(np.linspace(0, math.pi, 9))])
        self.assertEqual(self.axis(shot('front', (0, 1.6, 5)), move, shot('back', (0, 1.6, -5))), ['kept', 'kept'])
        self.assertEqual(self.axis(move, shot('front', (0, 1.6, 5))), ['crossed'])

    def test_actors_who_swap_places_turn_the_axis(self):
        front = shot('front', (0, 1.6, 5))
        self.assertEqual(self.axis(front, dict(id='swapped', line=['ann', 'bob'], samples=[sample(0, (0, 1.6, 5), line=(B, A))])), ['crossed'])

    def test_one_misplaced_shot_needs_one_move(self):
        shots = [shot('a', (0, 1.6, 5)), shot('b', (.5, 1.6, -5)), shot('c', (0, 1.6, 4))]
        first, second = check_staging(shots)['warnings']
        self.assertEqual((first['shot'], first['nudge_m']), ('b', [0, 0, 10]))
        self.assertEqual((second['shot'], second['nudge_m']), ('c', [0, 0, 0]))

    def test_applied_suggestions_always_pass_a_new_check(self):
        rng, repaired, both = random.Random(7), 0, 0
        for _ in range(120):
            obstacles = []
            for k in range(rng.randint(0, 5)):
                low = [rng.uniform(-4, 4), 0, rng.uniform(-4, 4)]
                if abs(low[2]) > .6:
                    obstacles.append(box(str(k), low, [low[0]+rng.uniform(.1, 1.5), rng.uniform(1, 3), low[2]+rng.uniform(.1, .4)]))
            shots = []
            for index in range(rng.randint(2, 5)):
                angle, turn, away = rng.uniform(0, math.tau), rng.uniform(-1, 1), rng.uniform(2, 6)
                shots.append(dict(id=str(index), line=['ann', 'bob'], samples=[
                    sample(k, (away*math.cos(angle+turn*k/4), 1.6, away*math.sin(angle+turn*k/4)), obstacles=obstacles) for k in range(5)]))
            report = check_staging(shots)
            if report['ok'] or any(item['nudge_m'] is None for item in report['warnings']):
                continue
            again = check_staging(moved(shots, report))
            self.assertEqual(again['warnings'], [])
            repaired += 1
            both += len({item['code'] for item in report['warnings']}) == 2
        self.assertGreater(repaired, 40)
        self.assertGreater(both, 15)

    def test_no_suggestion_when_nothing_tested_helps(self):
        shell = box('crate', (-1.4, 1.2, -.4), (-.6, 2, .4))
        warning = check_staging([shot('s', (-1, 1.6, 4), obstacles=[shell])])['warnings'][0]
        self.assertIsNone(warning['nudge_m'])
        self.assertIsNone(check_staging([shot('s', (-1, 1.6, 4), obstacles=[WALL])], max_nudge_m=0)['warnings'][0]['nudge_m'])
        # Passing a wide wall would take the camera closer than half its distance.
        screen = box('screen', (-90, -90, 1), (90, 90, 1.1))
        self.assertIsNone(check_staging([shot('s', (-1, 1.6, 4), obstacles=[screen])], max_nudge_m=4)['warnings'][0]['nudge_m'])
        with patch.object(camera3d_staging_qa, 'MAX_WORK', 60):
            self.assertIsNone(check_staging([shot('s', (-1, 1.6, 4), obstacles=[WALL])])['warnings'][0]['nudge_m'])

    def test_parallel_projection_looks_along_its_own_direction(self):
        # The camera position itself has a clear line, but the parallel ray to the subject meets the wall.
        aside = [sample(0, (3, 1.6, 4), target=(3, 1.6, 0), projection=kind, line=None, obstacles=[WALL]) for kind in
                 ('perspective', 'orthographic')]
        self.assertEqual([self.codes([dict(id='s', line=None, samples=[item])]) for item in aside], [[], ['CAM_OCCLUDED']])
        front, back = (shot(name, (0, 1.6, z), projection='orthographic') for name, z in (('front', 5), ('back', -5)))
        warning = check_staging([front, back])['warnings'][0]
        self.assertEqual((warning['code'], warning['nudge_m']), ('CAM_AXIS_CROSS', None))

    def test_hostile_values_give_structured_errors_without_echoes(self):
        good = [shot('s', (-1, 1.6, 4), frames=1, obstacles=[WALL, dict(id='m', vertices_m=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles=[[0, 1, 2]])]),
                shot('t', (1, 1.6, 4), frames=1)]
        secret = 'PRIVATE-MARKER'
        hostile = [None, True, secret, {secret: 1}, [], [secret], math.nan, math.inf, -1, 10**400, 1.5, 1e300, [[1, 2], [3]],
                   {'id': secret}, b'x', object()]
        paths = []

        def walk(value, path):
            paths.append(path)
            for key, child in (value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()):
                walk(child, (*path, key))
        walk(good, ())
        accepted = 0
        for path in paths:
            for bad in hostile:
                value = deepcopy(good)
                if path:
                    target = value
                    for key in path[:-1]:
                        target = target[key]
                    target[path[-1]] = bad
                else:
                    value = bad
                try:
                    json.dumps(check_staging(value, max_nudge_m=0), allow_nan=False)
                    accepted += 1
                except RigError as error:
                    self.assertTrue(error.report['code'].startswith('CAMERA_STAGING_'), path)
                    self.assertNotIn(secret, json.dumps(error.report))
        self.assertLess(accepted, len(paths)*len(hostile)/4)
        for change in (lambda item: item.update({secret: 1}), lambda item: item.pop('obstacles')):
            value = deepcopy(good)
            change(value[0]['samples'][0])
            with self.assertRaises(RigError) as caught:
                check_staging(value)
            self.assertNotIn(secret, json.dumps(caught.exception.report))
        for options in (dict(sight_radius_m=-1), dict(neutral_angle_rad=2), dict(max_nudge_m=math.nan), dict(sight_radius_m=True)):
            with self.subTest(options=options), self.assertRaises(RigError):
                check_staging(good, **options)

    def test_impossible_staging_is_refused(self):
        base = shot('s', (-1, 1.6, 4))
        scaled = deepcopy(base)
        scaled['samples'][0]['world_matrix'][0][0] *= 2
        mirrored = deepcopy(base)
        for row in mirrored['samples'][0]['world_matrix'][:3]:
            row[0] *= -1
        inside = deepcopy(base)
        inside['samples'][0]['subject_m'] = [-1, 1.6, 4]
        for name, value in dict(scaled=[scaled], mirrored=[mirrored], inside=[inside], repeated=[base, base],
                                frames=[dict(base, samples=base['samples'][::-1])], line=[dict(base, line=['ann', 'ann'])],
                                twice=[shot('s', (-1, 1.6, 4), obstacles=[WALL, WALL])],
                                inverted=[shot('s', (-1, 1.6, 4), obstacles=[box('b', (1, 0, 0), (0, 1, 1))])]).items():
            with self.subTest(name), self.assertRaises(RigError) as caught:
                check_staging(value)
            self.assertEqual(caught.exception.report['code'], 'CAMERA_STAGING_INPUT')

    def test_work_and_size_limits(self):
        blocked = [shot('s', (-1, 1.6, 4), obstacles=[WALL])]
        for name, value in (('MAX_WORK', 5), ('MAX_TRIANGLES', 11), ('MAX_SAMPLES', 2)):
            with self.subTest(name), patch.object(camera3d_staging_qa, name, value), self.assertRaises(RigError) as caught:
                check_staging(blocked)
            self.assertEqual(caught.exception.report['code'], 'CAMERA_STAGING_LIMIT')
        # One obstacle shared by many samples is converted and counted once.
        with patch.object(camera3d_staging_qa, 'MAX_TRIANGLES', 12):
            self.assertEqual(self.codes(blocked), ['CAM_OCCLUDED'])


class SceneStagingTests(unittest.TestCase):
    """The same checks over evaluated Scene3D shots."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'project'
        self.bundle = build_example(self.root)
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']
        self.add('ann', 'group', (-1, 0, 0))
        self.add('bob', 'group', (1, 0, 0))
        self.place((-1, 1.6, 4), (-1, 1.6, 0))

    def add(self, name, kind, translation, bounds=None, parent='root', rotation=(0, 0, 0, 1)):
        value = node(name, kind, parent)
        value['transform'].update(translation=list(translation), rotation=list(rotation))
        value['bounds'] = None if bounds is None else dict(minimum=list(bounds[0]), maximum=list(bounds[1]))
        self.scene['nodes'].append(value)
        return value

    def place(self, position, target, name='example-shot'):
        self.bundle['documents'][name+'.json']['camera_overrides'] = dict(transform=dict(
            translation=list(position), rotation=[float(x) for x in look_at(position, target)], scale=[1, 1, 1]))

    def read(self, name='example-shot', **options):
        options = dict(dict(subject='ann', subject_offset_m=[0, 1.6, 0], line=['ann', 'bob'], frame_step=23), **options)
        return scene_shot(self.bundle, 'example-scene', name, **options)

    def obstacles(self, **options):
        return check_staging([self.read(**options)])['warnings']

    def test_wall_and_reverse_angle_in_a_real_scene(self):
        self.add('wall', 'procedural_geometry', (-1, 1.5, 2), ((-.5, -1.5, -.1), (.5, 1.5, .1)))
        reverse = deepcopy(self.shot)
        reverse['id'] = 'reverse'
        self.bundle['documents']['reverse.json'] = reverse
        self.place((1, 1.6, -4), (1, 1.6, 0), 'reverse')
        before = deepcopy(self.bundle)
        report = check_staging([self.read(), self.read('reverse', subject='bob')])
        self.assertEqual([(w['code'], w['shot'], w['frame']) for w in report['warnings']],
                         [('CAM_OCCLUDED', 'example-shot', 0), ('CAM_AXIS_CROSS', 'reverse', 0)])
        self.assertEqual(report['warnings'][0]['obstacles'], ['wall'])
        self.assertEqual(self.bundle, before)
        # Moving both cameras by their suggestions in the documents themselves clears the report.
        for name, item in zip(('example-shot', 'reverse'), report['warnings']):
            place = self.bundle['documents'][name+'.json']['camera_overrides']['transform']['translation']
            place[:] = [a+b for a, b in zip(place, item['nudge_m'])]
        self.assertTrue(check_staging([self.read(), self.read('reverse', subject='bob')])['ok'])

    def test_project_directory_gives_the_same_record_as_its_bundle(self):
        bundle = build_example(Path(self.temp.name)/'other')
        options = dict(subject='mesh', subject_offset_m=[.5, 1, 0], frame_step=5)
        one = scene_shot(Path(self.temp.name)/'other', 'example-scene', 'example-shot', **options)
        two = scene_shot(bundle, 'example-scene', 'example-shot', **options)
        self.assertEqual([item['frame'] for item in one['samples']], [0, 5, 10, 15, 20, 23])
        self.assertEqual([item['subject_m'] for item in one['samples']], [item['subject_m'] for item in two['samples']])
        self.assertEqual(check_staging([one]), check_staging([two]))

    def test_a_turned_wall_counts_with_its_own_box(self):
        # Its world box covers the sight line at x=-1; the wall itself passes well beside it.
        long = ((-2, 0, -.05), (2, 3, .05))
        self.add('wall', 'procedural_geometry', (.6, 0, 2), long, rotation=axis_angle((0, 1, 0), math.pi/4).tolist())
        self.assertEqual(self.obstacles(), [])
        self.scene['nodes'][-1]['transform']['translation'][0] = -1
        self.assertEqual([w['obstacles'] for w in self.obstacles()], [['wall']])

    def test_a_mesh_lets_the_camera_look_through_a_doorway(self):
        mesh = wall(4, 3, .1, [dict(x=1.5, y=0, width=1, height=2.2)])
        self.add('door-wall', 'procedural_geometry', (-1, 1.5, 2), (mesh.bounds['minimum'], mesh.bounds['maximum']))
        self.assertEqual([w['obstacles'] for w in self.obstacles()], [['door-wall']])
        self.assertEqual(self.obstacles(meshes={'door-wall': mesh}), [])
        self.assertEqual([w['code'] for w in self.obstacles(meshes={'door-wall': box_mesh(4, 3, .1)})], ['CAM_OCCLUDED'])

    def test_only_what_the_camera_sees_counts(self):
        bounds = ((-.5, 0, -.1), (.5, 3, .1))
        value = self.add('panel', 'procedural_geometry', (-1, 0, 2), bounds)
        self.assertEqual(len(self.obstacles()), 1)
        self.assertEqual(self.obstacles(ignore=['panel']), [])
        value['render']['camera_visible'] = False
        self.assertEqual(self.obstacles(), [])
        value['render'].update(camera_visible=True, visible=False)
        self.assertEqual(self.obstacles(), [])
        value['render']['visible'] = True
        value['type'] = 'environment_volume'
        self.assertEqual(self.obstacles(), [])

    def test_the_subject_and_its_children_never_hide_it(self):
        self.add('hat', 'procedural_geometry', (0, 1.5, .2), ((-.2, 0, -.2), (.2, .3, .2)), parent='ann')
        self.assertEqual(self.obstacles(), [])
        # Another subject at the same place does not carry the hat.
        self.assertEqual([w['obstacles'] for w in self.obstacles(subject='root', subject_offset_m=[-1, 1.6, 0], ignore=['bob'])], [])
        self.add('eyes', 'locator', (0, 1.6, 0), parent='ann')
        self.assertEqual([w['obstacles'] for w in self.obstacles(subject='eyes', subject_offset_m=[0, 0, 0])], [['hat']])
        self.assertEqual(self.obstacles(subject='eyes', subject_offset_m=[0, 0, 0], ignore=['ann']), [])

    def test_unknown_bounds_are_refused_not_skipped(self):
        self.add('thing', 'procedural_geometry', (5, 0, 5))
        with self.assertRaises(RigError) as caught:
            self.read()
        self.assertEqual((caught.exception.report['code'], caught.exception.report['asset']), ('CAMERA_STAGING_BOUNDS', 'thing'))
        self.assertEqual(self.obstacles(ignore=['thing']), [])
        self.assertEqual(self.obstacles(meshes={'thing': box_mesh()}), [])

    def test_a_moving_obstacle_blocks_only_its_own_frames(self):
        self.add('cart', 'procedural_geometry', (0, 0, 2), ((-.1, 0, -.1), (.1, 3, .1)))
        self.shot['tracks'] = [dict(target='cart', property='translation', interpolation='linear',
                                    keys=[dict(frame=0, value=[-3, 0, 2]), dict(frame=20, value=[1, 0, 2])])]
        record = self.read(frame_step=1)
        self.assertEqual([item['frame'] for item in record['samples']], list(range(24)))
        self.assertEqual([(w['frame'], w['last_frame'], w['obstacles']) for w in check_staging([record])['warnings']], [(10, 10, ['cart'])])

    def test_prefab_nodes_keep_their_own_turned_boxes(self):
        instance = self.add('set', 'prefab_instance', (0, 0, 0))
        instance['prefab'] = self.bundle['project']['prefabs'][0]
        instance['prefab_overrides'] = dict(parameters={}, materials={}, nodes=[])
        self.scene['dependencies'].append(instance['prefab'])
        record = scene_shot(self.bundle, 'example-scene', 'example-shot', subject='ann', source_root=self.root, frame_step=23)
        names = {item['id'] for item in record['samples'][0]['obstacles']}
        self.assertEqual(len(names), 2)         # the example mesh and the one inside the instance
        ignored = scene_shot(self.bundle, 'example-scene', 'example-shot', subject='ann', ignore=['set'], source_root=self.root,
                             frame_step=23)
        self.assertEqual({item['id'] for item in ignored['samples'][0]['obstacles']}, {'mesh'})

    def test_animated_characters_need_their_deformed_geometry(self):
        from rig_test_helpers import fixture
        rig = fixture(self.root, name='actor')
        for path in (p for p in (self.root/'actor').rglob('*') if p.is_file()):
            payload = path.read_bytes()
            self.bundle['inventory'][path.relative_to(self.root).as_posix()] = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

        def file(path):
            return dict(path=path, sha256=hashlib.sha256((self.root/path).read_bytes()).hexdigest())
        clip = next(entry for entry in rig.manifest['animations'] if entry['id'] == 'bend')
        clip = dict(kind='hatch-3d-animation', id='bend', version=clip['version'], **file('actor/'+clip['path']))
        asset = deepcopy(self.bundle['documents']['triangle.json'])
        asset.update(id='actor-asset', asset_type='character', animations=[clip],
                     skeleton=dict(kind='hatch-3d-rig', id=rig.manifest['id'], version=rig.manifest['version'], **file('actor/rig.json')))
        self.bundle['documents']['actor-asset.json'] = asset
        actor = self.add('actor', 'skinned_character', (-1, 0, 2))
        actor['asset'] = dict(kind='scene3d-asset', id=asset['id'], version=asset['version'], path='actor-asset.json',
                              sha256=hashlib.sha256(canonical_bytes(asset)).hexdigest())
        self.shot['bindings'].append(dict(target='actor', clip=clip, start_frame=0, end_frame=24, speed=1, loop=False))
        with self.assertRaises(RigError) as caught:
            self.read(source_root=self.root)
        self.assertEqual(caught.exception.report['code'], 'CAMERA_STAGING_GEOMETRY')
        record = self.read(source_root=self.root, sample_geometry=True)
        boxes = [next(item for item in value['obstacles'] if item['id'] == 'actor') for value in record['samples']]
        self.assertEqual(set(boxes[0]), {'id', 'minimum', 'maximum'})
        self.assertNotEqual(boxes[0], boxes[1])
        self.assertEqual({w['code'] for w in check_staging([record])['warnings']}, {'CAM_OCCLUDED'})

    def test_evaluated_camera3d_states_replace_the_scene_camera(self):
        self.add('wall', 'procedural_geometry', (-1, 1.5, 2), ((-.5, -1.5, -.1), (.5, 1.5, .1)))
        states = []
        for frame, x in ((0, 3.), (12, -1.)):
            state = deepcopy(fixtures()['evaluated'])
            matrix = view((x, 1.6, 4), A)
            state.update(world_matrix=matrix, view_matrix=np.linalg.inv(matrix).tolist())
            state['time']['frame'] = frame
            state['scene'].update(id=self.scene['id'], path='example-scene.json')
            states.append(state)
        record = self.read(cameras=states)
        self.assertEqual([item['frame'] for item in record['samples']], [0, 12])
        self.assertEqual([w['frame'] for w in check_staging([record])['warnings']], [12])
        for name, change in dict(scene=lambda s: s['scene'].update(id='elsewhere'), rate=lambda s: s['fps'].update(numerator=25),
                                 length=lambda s: s.update(duration_frames=48), part=lambda s: s['time'].update(subframe_ticks=5),
                                 extra=lambda s: s.update({'PRIVATE-MARKER': 1})).items():
            changed = deepcopy(states)
            change(changed[1])
            with self.subTest(name), self.assertRaises(RigError) as caught:
                self.read(cameras=changed)
            self.assertNotIn('PRIVATE-MARKER', json.dumps(caught.exception.report))

    def test_bad_scene_choices_are_refused_without_echoes(self):
        for options in (dict(subject='PRIVATE-MARKER'), dict(subject=[]), dict(line=['ann']), dict(line=['ann', 'PRIVATE-MARKER']),
                        dict(ignore='ann'), dict(ignore=['PRIVATE-MARKER']), dict(meshes=[1]), dict(meshes={'ann': 1}),
                        dict(meshes={'PRIVATE-MARKER': box_mesh()}), dict(meshes={'ann': Mesh([[0, 0, 0]], [[0, 0, 0]])}),
                        dict(frame_step=0), dict(frame_step=True), dict(subject_offset_m=[0, math.nan, 0]), dict(cameras=[]),
                        dict(cameras=[None])):
            with self.subTest(options=options), self.assertRaises(RigError) as caught:
                self.read(**options)
            self.assertNotIn('PRIVATE-MARKER', json.dumps(caught.exception.report))


if __name__ == '__main__':
    unittest.main()
