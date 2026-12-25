"""BVH import/export checked against forward kinematics written here from the format's definition."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from rig_test_helpers import fixture
import rig
import rig_bvh
from rig_animation import clip_from_poses, evaluate_animation
from rig_bvh import (AXES, MAX_BYTES, MAX_DEPTH, MAX_JOINTS, MAX_LINE, MAX_VALUES, ORDERS, export_bvh, import_bvh,
                     load_motion, motion_rig, parse_bvh, save_motion)
from rig_errors import RigError
from rig_math import axis_angle, qangle, qmatrix
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone

HIERARCHY = '''HIERARCHY
ROOT Hips
{
\tOFFSET 0.0 0.0 0.0
\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
\tJOINT Spine
\t{
\t\tOFFSET 0.0 12.5 -1.5
\t\tCHANNELS 3 Zrotation Xrotation Yrotation
\t\tJOINT Head
\t\t{
\t\t\tOFFSET 0.5 30.0 2.0
\t\t\tCHANNELS 3 Xrotation Yrotation Zrotation
\t\t\tEnd Site
\t\t\t{
\t\t\t\tOFFSET 0.0 18.0 0.0
\t\t\t}
\t\t}
\t}
\tJOINT LeftUpLeg
\t{
\t\tOFFSET 9.0 -4.0 0.0
\t\tCHANNELS 3 Yrotation Xrotation Zrotation
\t\tEnd Site
\t\t{
\t\t\tOFFSET 0.0 -42.0 1.0
\t\t}
\t}
}
'''
# Rows cross +/-180 degrees and put a middle rotation at exactly +/-90 degrees.
ROWS = [
    [0, 92, 0, 178, 5, -30, 10, 20, 30, 15, -25, 35, 0, 0, 0],
    [1.5, 92.4, 3, -179, 6, -28, -12, 90, 41, -60, 90, 20, 175, 10, -5],
    [3, 91.7, 6.2, -176, 7.5, -26, -30, -90, 12, 33, -90, 170, -178, 12, -9],
    [4.5, 92.1, 9.1, -170, 9, -22, 70, 45, -170, 120, 60, -95, -168, 15, -14],
]
SINGLE = 'HIERARCHY\nROOT A\n{{\nOFFSET {offset}\nCHANNELS {channels}\n}}\nMOTION\nFrames: {frames}\nFrame Time: {time}\n{rows}\n'


def text(rows=ROWS, hierarchy=HIERARCHY, frame_time=1/120, frames=None):
    body = ''.join(' '.join(map(str, row)) + '\n' for row in rows)
    return f'{hierarchy}MOTION\nFrames: {len(rows) if frames is None else frames}\nFrame Time: {frame_time!r}\n{body}'


def single(rows='0', *, channels='1 Xrotation', offset='0 0 0', frames=None, time='0.1'):
    return SINGLE.format(offset=offset, channels=channels, rows=rows, time=time,
                         frames=len(rows.splitlines()) if frames is None else frames)


def world(source):
    """World matrices per frame and joint of BVH text whose ROOT OFFSET is zero, in file units."""
    tokens = iter(source.split('MOTION')[0].split())
    joints, stack = [], []
    for token in tokens:
        if token in ('ROOT', 'JOINT'):
            joints.append(dict(name=next(tokens), parent=stack[-1] if stack else None, channels=[]))
            stack.append(len(joints) - 1)
        elif token == 'End':
            stack.append(None)
        elif token == 'OFFSET':
            offset = [float(next(tokens)) for _ in range(3)]
            if stack[-1] is not None:
                joints[stack[-1]]['offset'] = offset
        elif token == 'CHANNELS':
            joints[stack[-1]]['channels'] = [next(tokens) for _ in range(int(next(tokens)))]
        elif token == '}':
            stack.pop()
    result = []
    for line in source.split('Frame Time:')[1].splitlines()[1:]:
        numbers, frame = iter(map(float, line.split())), {}
        for joint in joints:
            local = np.eye(4)
            local[:3, 3] = joint['offset']
            for channel in joint['channels']:
                value, axis = next(numbers), 'XYZ'.index(channel[0])
                if channel.endswith('position'):
                    local[axis, 3] = value
                else:
                    a, b = (axis + 1) % 3, (axis + 2) % 3
                    turn = np.eye(4)
                    turn[a, a] = turn[b, b] = math.cos(math.radians(value))
                    turn[b, a] = math.sin(math.radians(value))
                    turn[a, b] = -turn[b, a]
                    local = local @ turn
            frame[joint['name']] = local if joint['parent'] is None else frame[joints[joint['parent']]['name']] @ local
        result.append(frame)
    return result


class RigBvhTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def load(self, source, **options):
        path = self.root / 'walk.bvh'
        path.write_bytes(source.encode())
        return import_bvh(path, **{'units': 'cm', **options})

    def poses(self, document):
        asset = motion_rig(document)
        clip = document['clip']
        return [evaluate_fk(asset.skeleton, evaluate_animation(asset, clip, t)['pose']) for t in clip['tracks'][0]['times']]

    def assert_refused(self, code, call, *args, **options):
        with self.assertRaises(RigError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        self.assertNotIn(str(self.root), json.dumps(caught.exception.report))
        self.assertNotIn(self.root.name, json.dumps(caught.exception.report))
        return caught.exception.report

    def test_import_matches_the_formats_own_kinematics(self):
        document = self.load(text())
        self.assertEqual([b['id'] for b in document['skeleton']['bones']], ['Hips', 'Spine', 'Head', 'LeftUpLeg'])
        for ours, theirs in zip(self.poses(document), world(text()), strict=True):
            for name, expected in theirs.items():
                np.testing.assert_allclose(ours[name][:3, :3], expected[:3, :3], atol=1e-9)
                np.testing.assert_allclose(ours[name][:3, 3], expected[:3, 3] * .01, atol=1e-9)

    def test_every_rotation_order_round_trips(self):
        first = self.load(text())
        rig_asset, before = motion_rig(first), self.poses(first)
        for order in ORDERS:
            with self.subTest(order=order):
                path = self.root / f'{order}.bvh'
                receipt = export_bvh(rig_asset, 'walk', path, units='cm', order=order)
                self.assertEqual((receipt['frames'], receipt['channels'], receipt['omitted']), (4, 15, []))
                second = import_bvh(path, units='cm')
                np.testing.assert_allclose(second['clip']['tracks'][0]['times'], first['clip']['tracks'][0]['times'], atol=1e-9)
                for a, b, raw in zip(before, self.poses(second), world(path.read_text()), strict=True):
                    np.testing.assert_allclose(a['Hips'][:3, 3], b['Hips'][:3, 3], atol=1e-6)
                    for name in a:
                        np.testing.assert_allclose(a[name], b[name], atol=1e-6)
                        np.testing.assert_allclose(raw[name][:3, :3], a[name][:3, :3], atol=1e-6)
                for x, y in zip(first['clip']['tracks'], second['clip']['tracks'], strict=True):
                    self.assertEqual((x['target'], x['path']), (y['target'], y['path']))
                    if x['path'] == 'rotation':
                        self.assertLess(max(map(qangle, x['values'], y['values'])), 1e-6)
                for x, y in zip(first['skeleton']['bones'], second['skeleton']['bones'], strict=True):
                    np.testing.assert_allclose(x['tail'], y['tail'], atol=1e-6)

    def test_rotation_keys_stay_in_one_hemisphere_and_fast_captures_keep_their_times(self):
        clip = self.load(text())['clip']
        self.assertEqual(clip['fps'], 60)
        self.assertEqual(clip['tracks'][0]['times'], [0, 1/120, 2/120, 3 * (1/120)])
        for track in clip['tracks']:
            if track['path'] == 'rotation':
                values = np.array(track['values'])
                self.assertTrue(np.all(np.sum(values[1:] * values[:-1], axis=1) >= 0), track['target'])
        halfway = self.load(single('179\n-179', channels='1 Zrotation'))
        pose = evaluate_animation(motion_rig(halfway), 'walk', .05)['pose']
        self.assertLess(qangle(pose['bones']['A']['rotation'], axis_angle([0, 0, 1], math.pi)), 1e-9)

    def test_nominal_frame_rate(self):
        for frame_time, fps in ((1/24, 24), (.033333, 30), (1/60, 60), (.001, 60), (30, 1)):
            with self.subTest(frame_time=frame_time):
                self.assertEqual(self.load(single('0\n1', time=repr(frame_time)))['clip']['fps'], fps)

    def test_units_and_axes_are_converted_both_ways(self):
        for units, meters in (('cm', .01), ('m', 1.), ('inch', .0254)):
            hips = self.load(single('100 0 0', channels='3 Xposition Yposition Zposition'), units=units)
            np.testing.assert_allclose(hips['clip']['tracks'][0]['values'][0], [100 * meters, 0, 0])
        expected = world(text())
        for up, forward in (('+Z', '-Y'), ('+Z', '+X'), ('-Y', '+Z'), ('+Y', '-Z')):
            with self.subTest(up=up, forward=forward):
                document = self.load(text(), up=up, forward=forward)
                # Rows are the file's right, up and forward axes, so this maps file to canonical.
                turn = np.array([np.cross(AXES[up], AXES[forward]), AXES[up], AXES[forward]])
                np.testing.assert_allclose(turn @ AXES[up], [0, 1, 0])
                np.testing.assert_allclose(turn @ AXES[forward], [0, 0, 1])
                for ours, theirs in zip(self.poses(document), expected, strict=True):
                    for name, value in theirs.items():
                        np.testing.assert_allclose(ours[name][:3, :3], turn @ value[:3, :3] @ turn.T, atol=1e-9)
                        np.testing.assert_allclose(ours[name][:3, 3], turn @ value[:3, 3] * .01, atol=1e-9)
                export_bvh(motion_rig(document), 'walk', self.root / 'back.bvh', units='inch', up=up, forward=forward)
                for back, theirs in zip(world((self.root / 'back.bvh').read_text()), expected, strict=True):
                    for name, value in theirs.items():
                        np.testing.assert_allclose(back[name][:3, :3], value[:3, :3], atol=1e-6)
                        np.testing.assert_allclose(back[name][:3, 3] * 2.54, value[:3, 3], atol=1e-4)
        self.assert_refused('RIG_BVH_AXES', self.load, text(), up='+Y', forward='-Y')
        self.assert_refused('RIG_BVH_AXES', self.load, text(), up='Y')
        self.assert_refused('RIG_BVH_UNITS', self.load, text(), units='mm')
        self.assert_refused('RIG_SCHEMA', self.load, text(), identifier='not an id')

    def test_a_root_offset_that_programs_read_differently_must_be_declared(self):
        source = single('1 2 3', channels='3 Xposition Yposition Zposition', offset='0 90 0')
        report = self.assert_refused('RIG_BVH_ROOT_OFFSET', self.load, source)
        self.assertIn('replace', report['message'])
        for choice, expected in (('replace', [.01, .02, .03]), ('add', [.01, .92, .03])):
            document = self.load(source, root_offset=choice)
            np.testing.assert_allclose(document['clip']['tracks'][0]['values'], [expected])
            np.testing.assert_allclose(document['skeleton']['bones'][0]['head'], [0, .9, 0])
            # The exported ROOT has a zero OFFSET, so it reads the same everywhere.
            export_bvh(motion_rig(document), 'walk', self.root / 'clear.bvh', units='m')
            clear = (self.root / 'clear.bvh').read_text()
            self.assertIn('OFFSET 0.000000 0.000000 0.000000', clear)
            np.testing.assert_allclose(world(clear)[0]['A'][:3, 3], expected)
        # So does a ROOT without position channels, which keeps its OFFSET both ways.
        document = self.load(single(offset='0 90 0'))
        receipt = export_bvh(motion_rig(document), 'walk', self.root / 'still.bvh', units='cm')
        self.assertEqual(receipt['channels'], 3)
        self.assertIn('OFFSET 0.000000 90.000000 0.000000', (self.root / 'still.bvh').read_text())
        # "add" is about the ROOT only.
        both = text([[0, 1, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0] + [0] * 6],
                    HIERARCHY.replace('OFFSET 0.0 0.0 0.0', 'OFFSET 0.0 90.0 0.0').replace(
                        'CHANNELS 3 Zrotation Xrotation Yrotation',
                        'CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation'))
        np.testing.assert_allclose(self.poses(self.load(both, root_offset='add'))[0]['Spine'][:3, 3], [.04, .96, .06])
        partial = self.load(single('5', channels='1 Yposition', offset='7 0 0'), root_offset='replace')
        np.testing.assert_allclose(partial['clip']['tracks'][0]['values'], [[.07, .05, 0]])

    def test_position_channels_of_other_joints_replace_their_offset(self):
        source = text([[0] * 6 + [1, 2, 3, 0, 0, 0] + [0] * 6],
                      HIERARCHY.replace('CHANNELS 3 Zrotation Xrotation Yrotation',
                                        'CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation'))
        document = self.load(source)
        np.testing.assert_allclose(self.poses(document)[0]['Spine'][:3, 3], [.01, .02, .03])
        export_bvh(motion_rig(document), 'walk', self.root / 'moving.bvh', units='cm')
        self.assertEqual((self.root / 'moving.bvh').read_text().count('CHANNELS 6'), 2)
        np.testing.assert_allclose(world((self.root / 'moving.bvh').read_text())[0]['Head'], world(source)[0]['Head'], atol=1e-6)

    def test_one_frame_and_leaves_without_an_end_site(self):
        document = self.load(single('90', time='0.5'))
        self.assertEqual((document['clip']['duration'], document['clip']['tracks'][0]['times']), (.5, [0]))
        bone = document['skeleton']['bones'][0]
        self.assertEqual((bone['length'], bone['evidence']['confidence']), (.05, 0))
        flat = self.load(text().replace('OFFSET 0.0 18.0 0.0', 'OFFSET 0 0 0'))['skeleton']['bones']
        self.assertEqual([bone['evidence']['confidence'] for bone in flat], [1, 1, 0, 1])
        receipt = export_bvh(motion_rig(document), 'walk', self.root / 'one.bvh', units='cm')
        self.assertEqual((receipt['frames'], receipt['frame_time']), (1, .5))

    def test_malformed_files_are_refused(self):
        good = text()
        cases = {
            'empty': ('', 'SYNTAX'), 'no hierarchy': (good[10:], 'SYNTAX'),
            'cut in hierarchy': (good[:150], 'SYNTAX'), 'no motion': (HIERARCHY, 'SYNTAX'),
            'two roots': (good.replace('MOTION', 'ROOT B\n{\nOFFSET 0 0 0\nCHANNELS 0\n}\nMOTION'), 'SYNTAX'),
            'repeated name': (good.replace('JOINT Head', 'JOINT Spine'), 'SYNTAX'),
            'name with a space': (good.replace('JOINT Head', 'JOINT Head Top'), 'SYNTAX'),
            'unsafe name': (good.replace('JOINT Head', 'JOINT ../Head'), 'SYNTAX'),
            'non-ASCII': (good.replace('Head', 'T\u00eate'), 'SYNTAX'),
            'no brace': (good.replace('ROOT Hips\n{', 'ROOT Hips'), 'SYNTAX'),
            'extra brace': (good.replace('MOTION', '}\nMOTION'), 'SYNTAX'),
            'short offset': (good.replace('OFFSET 0.0 12.5 -1.5', 'OFFSET 0.0 12.5'), 'SYNTAX'),
            'channel count too low': (good.replace('CHANNELS 6', 'CHANNELS 5'), 'SYNTAX'),
            'channel count too high': (good.replace('CHANNELS 6', 'CHANNELS 7'), 'SYNTAX'),
            'channel count sign': (good.replace('CHANNELS 6', 'CHANNELS -6'), 'SYNTAX'),
            'repeated channel': (good.replace('Xposition Yposition', 'Xposition Xposition'), 'SYNTAX'),
            'unknown channel': (good.replace('Xposition', 'Xscale'), 'SYNTAX'),
            'two end sites': (good.replace('End Site', 'End Site\n{\nOFFSET 0 1 0\n}\nEnd Site', 1), 'SYNTAX'),
            'no channels at all': (single('', channels='0', frames=1), 'SYNTAX'),
            'no frames': (text([]), 'SYNTAX'), 'fraction of a frame': (text(frames=4.5), 'SYNTAX'),
            'negative frames': (text(frames=-4), 'SYNTAX'), 'no frame count': (good.replace('Frames: 4\n', ''), 'SYNTAX'),
            'zero frame time': (single(time='0'), 'SYNTAX'), 'negative frame time': (single(time='-0.1'), 'SYNTAX'),
            'missing row': (text(frames=5), 'MOTION'), 'extra row': (text(frames=3), 'MOTION'),
            'cut row': (good.rstrip()[:-6], 'MOTION'), 'long row': (good.rstrip() + ' 7', 'MOTION'),
            **{f'number {bad}': (single(bad), 'SYNTAX') for bad in ('nan', 'inf', '1e999', '2e9', '1_0', '0x10', '1,5', '1e')},
        }
        for label, (source, code) in cases.items():
            with self.subTest(label):
                self.assert_refused('RIG_BVH_' + code, self.load, source)
        self.assertEqual(self.assert_refused('RIG_BVH_MOTION', self.load, text(frames=5))['message'],
                         'BVH line 36: the file ends after 4 of 5 frames.')

    def test_layout_differences_that_carry_no_meaning_are_accepted(self):
        expected = self.load(text())
        for label, source in {'windows line ends': text().replace('\n', '\r\n'),
                              'old mac line ends': text().replace('\n', '\r'),
                              'braces on the name line': text().replace('\n{', ' {').replace('Hips\n{', 'Hips {'),
                              'blank lines': text().replace('\n', '\n\n') + '\n \n',
                              'no space after Frames': text().replace('Frames: ', 'Frames:')}.items():
            with self.subTest(label):
                document = self.load(source)
                self.assertEqual(document['skeleton'], expected['skeleton'])
                self.assertEqual(document['clip']['tracks'], expected['clip']['tracks'])

    def test_ceilings_hold_exactly_and_before_allocation(self):
        def chain(count):
            head = ''.join(f"{'JOINT' if i else 'ROOT'} J{i} {{ OFFSET 0 1 0 CHANNELS 1 Xrotation\n" for i in range(count))
            return parse_bvh(text([[0] * count], 'HIERARCHY\n' + head + '}\n' * count).encode())

        def fan(count):
            joints = ''.join(f'JOINT J{i} {{ OFFSET 0 1 0 CHANNELS 0 }}\n' for i in range(count - 1))
            return parse_bvh(text([[0]], 'HIERARCHY\nROOT R { OFFSET 0 0 0 CHANNELS 1 Xrotation\n' + joints + '}\n').encode())

        self.assertEqual(len(chain(MAX_DEPTH).joints), 32)
        self.assert_refused('RIG_LIMIT_BVH', chain, MAX_DEPTH + 1)
        self.assertEqual(len(fan(MAX_JOINTS).joints), 256)
        self.assert_refused('RIG_LIMIT_BVH', fan, MAX_JOINTS + 1)
        self.assert_refused('RIG_LIMIT_BVH', parse_bvh, b' ' * (MAX_BYTES + 1))
        self.assert_refused('RIG_LIMIT_BVH', parse_bvh, b' ' * (MAX_LINE + 1))
        self.assertEqual(parse_bvh(single('0\n' * MAX_VALUES).encode()).values.size, MAX_VALUES)
        with mock.patch.object(rig_bvh.np, 'empty', side_effect=AssertionError('allocated')):
            self.assert_refused('RIG_LIMIT_BVH', parse_bvh,
                                single('0', frames=MAX_VALUES + 1).encode())
        self.load(single('0\n1', time='120'))
        self.assert_refused('RIG_LIMIT_ANIMATION', self.load, single('0\n1', time='120.1'))
        with mock.patch.object(rig_bvh, 'parse_bvh', side_effect=AssertionError('parsed')) as parser:
            with self.assertRaises(AssertionError):
                self.load(' ' * (MAX_BYTES + 5))
        self.assertEqual(len(parser.call_args.args[0]), MAX_BYTES + 1)

    def test_a_rigs_own_clip_exports_with_its_rest_rotations_and_contacts(self):
        asset = fixture(self.root)
        rest = neutral_pose(asset.skeleton)
        bent = rotate_bone(asset.skeleton, rotate_bone(asset.skeleton, rest, 'b1', axis_angle([1, 2, .5], 1.1)),
                           'b0', axis_angle([0, 1, 1], -.7))
        bent['bones']['b0']['translation'] = [.1, .2, .3]
        # Tilt the rest pose so that the conversion between rest frames matters.
        tilt = axis_angle([1, 1, 0], .9)
        asset.manifest['skeleton'] = skeleton = tilted(asset.skeleton, tilt)
        clip = clip_from_poses(asset, 'bent', [0., .5, 1.], [rest, bent, rest], fps=10)
        receipt = export_bvh(asset, clip, self.root / 'bent.bvh', units='cm', order='XYZ')
        self.assertEqual((receipt['frames'], receipt['frame_time'], receipt['omitted']), (3, .5, []))
        rest_world = evaluate_fk(skeleton)
        for time, frame in zip((0, .5, 1), world((self.root / 'bent.bvh').read_text()), strict=True):
            pose = evaluate_fk(skeleton, evaluate_animation(asset, clip, time)['pose'])
            for name in pose:
                np.testing.assert_allclose(frame[name][:3, 3] * .01, pose[name][:3, 3], atol=1e-6)
                np.testing.assert_allclose(frame[name][:3, :3] @ rest_world[name][:3, :3], pose[name][:3, :3], atol=1e-6)

    def test_contacts_are_solved_into_the_exported_frames(self):
        asset = fixture(self.root)
        goal = (evaluate_fk(asset.skeleton)['b2'][:3, 3] + [.2, -.3, .1]).tolist()
        contact = dict(schema_version=1, id='hold', chain='arm', start=0., end=1., target=goal, kind='hand')
        clip = {**deepcopy(asset.clips['bend']), 'contacts': [contact],
                'events': [dict(schema_version=1, time=.5, type='marker', target='b0')]}
        receipt = export_bvh(asset, clip, self.root / 'hold.bvh', units='m')
        self.assertEqual((receipt['frames'], receipt['omitted']), (13, ['events']))
        for frame in world((self.root / 'hold.bvh').read_text()):
            np.testing.assert_allclose(frame['b2'][:3, 3], goal, atol=1e-5)

    def test_export_says_or_refuses_what_bvh_cannot_hold(self):
        asset = fixture(self.root)
        clip = deepcopy(asset.clips['bend'])
        clip['tracks'].append(dict(schema_version=1, target='strip', path='weights', interpolation='LINEAR',
                                   times=[0., 1.], values=[[0.], [1.]]))
        # The keys differ between tracks now, so the clip's 12 frames per second decide.
        receipt = export_bvh(asset, clip, self.root / 'morph.bvh', units='m')
        self.assertEqual((receipt['frames'], receipt['omitted']), (13, ['morph weights']))
        clip['tracks'][-1] = dict(schema_version=1, target='b1', path='scale', interpolation='LINEAR',
                                  times=[0., 1.], values=[[1, 1, 1], [1, 2, 1]])
        self.assert_refused('RIG_BVH_SCALE', export_bvh, asset, clip, self.root / 'scale.bvh', units='m')
        self.assertFalse((self.root / 'scale.bvh').exists())
        scaled = deepcopy(asset)
        scaled.skeleton['bones'][-1]['rest']['scale'] = [2., 2., 2.]
        self.assert_refused('RIG_BVH_SCALE', export_bvh, scaled, 'bend', self.root / 'scale.bvh', units='m')
        self.assert_refused('RIG_BVH_ORDER', export_bvh, asset, 'bend', self.root / 'order.bvh', units='m', order='XYX')
        self.assert_refused('RIG_CLIP', export_bvh, asset, 'absent', self.root / 'absent.bvh', units='m')
        long = deepcopy(asset.clips['bend'])
        long.update(duration=120., fps=60)  # 7201 frames of 9 channels fit; a lower ceiling must refuse them.
        self.assertEqual(export_bvh(asset, long, self.root / 'long.bvh', units='m')['frames'], 7201)
        with mock.patch.object(rig_bvh, 'MAX_VALUES', 7201 * 9 - 1):
            self.assert_refused('RIG_LIMIT_BVH', export_bvh, asset, long, self.root / 'long.bvh', units='m')

    def test_saved_documents_are_checked_when_read(self):
        document = self.load(text())
        path = self.root / 'walk.json'
        save_motion(document, path)
        self.assertEqual(load_motion(path).clips['walk'], document['clip'])
        for label, change in {'kind': lambda d: d.update(kind='other'), 'extra': lambda d: d.update(more=1),
                              'version': lambda d: d.update(schema_version=True)}.items():
            with self.subTest(label):
                broken = deepcopy(document)
                change(broken)
                self.assert_refused('RIG_BVH_DOCUMENT', motion_rig, broken)
        self.assert_refused('RIG_BVH_DOCUMENT', motion_rig, [])
        broken = deepcopy(document)
        broken['clip']['tracks'][0]['target'] = 'absent'
        self.assert_refused('RIG_ANIMATION_REFERENCE', motion_rig, broken)

    def command(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            status = rig.main(list(map(str, args)))
        self.assertNotIn(self.root.name, output.getvalue())
        return status, json.loads(output.getvalue())

    def test_command_line_round_trip(self):
        source, motion, back = (self.root / name for name in ('walk.bvh', 'walk.json', 'back.bvh'))
        source.write_text(text())
        status, saved = self.command('import-bvh', '--file', source, '--units', 'cm', '--destination', motion)
        self.assertEqual((status, saved['path'], saved['clip'], saved['source']['frames']), (0, 'walk.json', 'walk', 4))
        status, receipt = self.command('export-bvh', '--file', motion, '--units', 'cm', '--order', 'XYZ', '--destination', back)
        self.assertEqual((status, receipt['frames'], receipt['order']), (0, 4, 'XYZ'))
        for ours, theirs in zip(world(back.read_text()), world(text()), strict=True):
            for name in theirs:
                np.testing.assert_allclose(ours[name], theirs[name], atol=1e-4)
        fixture(self.root)
        status, receipt = self.command('export-bvh', '--run-dir', self.root / 'fixture', '--clip', 'bend',
                                       '--units', 'm', '--up', '+Z', '--forward=-Y', '--destination', back)
        self.assertEqual((status, receipt['clip'], receipt['forward']), (0, 'bend', '-Y'))

    def test_command_line_failures_leave_files_alone_and_show_no_local_path(self):
        source, kept = self.root / 'walk.bvh', self.root / 'kept.json'
        source.write_text(text(frames=5))
        kept.write_text('kept')
        common = ('--units', 'cm', '--destination', kept)
        for code, args in {
                'RIG_BVH_MOTION': ('import-bvh', '--file', source, *common),
                'RIG_BVH_SOURCE': ('import-bvh', '--file', self.root / 'absent.bvh', *common),
                'RIG_BVH_IO': ('export-bvh', '--file', self.root / 'absent.json', *common),
                'RIG_ARGUMENT': ('export-bvh', '--run-dir', self.root, *common),
                'RIG_JSON': ('export-bvh', '--file', source, *common)}.items():
            with self.subTest(code):
                status, result = self.command(*args)
                self.assertEqual((status, result['error']['code']), (1, code))
                self.assertEqual(kept.read_text(), 'kept')
        source.write_text(text())
        status, result = self.command('import-bvh', '--file', source, '--units', 'cm', '--destination', source)
        self.assertEqual((status, result['error']['code']), (1, 'RIG_BVH_DESTINATION'))
        self.assertEqual(source.read_text(), text())
        (self.root / 'folder').mkdir()
        status, result = self.command('import-bvh', '--file', source, '--units', 'cm', '--destination', self.root / 'folder')
        self.assertEqual((status, result['error']['code']), (1, 'RIG_BVH_IO'))


def tilted(skeleton, turn):
    """Turn the whole rest pose about the origin, keeping it a valid skeleton."""
    result, matrix = deepcopy(skeleton), qmatrix(turn)
    for bone in result['bones']:
        bone['head'], bone['tail'] = (matrix @ bone['head']).tolist(), (matrix @ bone['tail']).tolist()
        if bone['parent'] is None:
            bone['rest']['translation'] = (matrix @ bone['rest']['translation']).tolist()
            bone['rest']['rotation'] = rig_bvh.qmul(turn, bone['rest']['rotation']).tolist()
    return result


if __name__ == '__main__':
    unittest.main()
