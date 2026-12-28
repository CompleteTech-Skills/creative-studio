"""2D vector puppet clip contract: keys, easing, poses, the rig it names, hostile documents and the command."""
import contextlib
from copy import deepcopy
import errno
import io
import json
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from animation3d_time import TICKS_PER_FRAME
from generate_schemas import build as generated_schemas
from rig_errors import RigError
import vector_clip2d
from vector_clip2d_contracts import (EASING_MODES, LIMITS, PROPERTIES, frame_ticks, pose_matrix, schemas,
                                     validate_against_rig, validate_contract)

EXAMPLE = ROOT / 'examples/vector-rig2d/mascot-wave.clip.json'
SCHEMA = 'vector-puppet-clip.schema.json'
TICK = 1 / TICKS_PER_FRAME
# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + 'alice'
OPTIONAL = ('numpy', 'PIL', 'jsonschema', 'pygltflib', 'trimesh', 'bpy', 'cadquery', 'OCP')


def clip():
    return json.loads(EXAMPLE.read_text(encoding='utf-8'))


def rig():
    """The bones and shape keys of the rig that the example names, without its artwork."""
    bones = (('body', None, [1, 0, 0, 1, 0, 0], [100, 200]), ('head', 'body', [1, 0, 0, 1, 0, 0], [100, 100]),
             ('arm', 'body', [.866025, .5, -.5, .866025, 140, 120], [3.3, -7.1]))
    return dict(schema_version=1, kind='vector-puppet-rig', id='mascot', version='1.0.0',
                bones=[dict(id=name, parent=parent, matrix=matrix, pivot=pivot)
                       for name, parent, matrix, pivot in bones],
                shape_keys=[dict(id='smile')])


def key(frame, value, easing=None, out=None, into=None):
    handle = lambda point: None if point is None else dict(zip(('time', 'value'), point))
    return dict(frame=frame, value=value, easing=easing, handle_out=handle(out), handle_in=handle(into))


def single(*keys, target='arm', name='rotation', **fields):
    return dict(clip(), tracks=[dict(target=target, property=name, keyframes=list(keys))], **fields)


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(item) if item.isdigit() else item for item in path.split('/')]
    target = value
    for item in parents:
        target = target[item]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def objects(value, path=''):
    """Yield the path and value of every nested object."""
    if isinstance(value, dict):
        yield path, value
    if isinstance(value, (dict, list)):
        for name, child in value.items() if isinstance(value, dict) else enumerate(value):
            yield from objects(child, f'{path}/{name}' if path else str(name))


def multiply(first, second):
    a, b, c, d, e, f = first
    g, h, i, j, k, m = second
    return [a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * m + e, b * k + d * m + f]


def apply(matrix, point):
    return [matrix[0] * point[0] + matrix[2] * point[1] + matrix[4],
            matrix[1] * point[0] + matrix[3] * point[1] + matrix[5]]


class ClipCase(unittest.TestCase):
    def rejects(self, value, code, asset=None, rig=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value) if rig is None else validate_against_rig(value, rig)
        report = caught.exception.report
        expected = code if code.startswith(('RIG_N', 'ANIM')) else 'VECTOR_CLIP2D_' + code
        self.assertEqual(report['code'], expected, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        return report


class ShapeTests(ClipCase):
    def test_example_is_valid_and_uses_every_property_and_easing(self):
        value = clip()
        self.assertIs(validate_contract(value), value)
        self.assertIs(validate_against_rig(value, rig()), value)
        self.assertEqual({track['property'] for track in value['tracks']}, set(PROPERTIES))
        self.assertEqual({item['easing'] for track in value['tracks'] for item in track['keyframes']},
                         {*EASING_MODES, None})

    def test_skill_links_to_clip_validation(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        reference_map = skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        for kind in ('rig', 'clip'):
            link = f'](references/vector-{kind}2d-contracts.md)'
            entries = [line for line in reference_map.splitlines() if link in line]
            self.assertEqual(len(entries), 1, link)
            self.assertIn(f'scripts/vector_{kind}2d.py validate --file', entries[0])

    def test_capabilities_list_clip_validation_once(self):
        guide = (ROOT / 'docs' / 'capabilities.md').read_text(encoding='utf-8')
        rows = [line for line in guide.splitlines() if '](../references/vector-clip2d-contracts.md)' in line]
        self.assertEqual(len(rows), 1)
        self.assertIn('| Contract only |', rows[0])
        self.assertIn('vector_clip2d.py validate --file', rows[0])

    def test_generated_schema_matches_the_contract(self):
        path = ROOT / 'profiles' / SCHEMA
        self.assertEqual(list(schemas()), [SCHEMA])
        self.assertEqual(generated_schemas()[path], schemas()[SCHEMA])
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), schemas()[SCHEMA])
        schemas()[SCHEMA]['properties'].clear()
        self.assertTrue(schemas()[SCHEMA]['properties'])

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        self.rejects(edit(clip(), 'id', KeyError), 'SCHEMA', '')
        self.rejects(clip(), 'RIG', '', edit(rig(), 'id', KeyError))
        for path, item in objects(clip()):
            prefix = path + '/' if path else ''
            report = self.rejects(edit(clip(), prefix + HOME.replace('/', '\\'), 1), 'SCHEMA', '/' + path if path else '')
            self.assertNotIn('alice', json.dumps(report))
            for name in item:
                with self.subTest(missing=prefix + name):
                    self.rejects(edit(clip(), prefix + name, KeyError), 'KIND' if prefix + name == 'kind' else 'SCHEMA')
        for version in (2, True, 1.0, '1', None):
            self.rejects(edit(clip(), 'schema_version', version), 'SCHEMA')
        for value in (None, [], {}, dict(kind='vector-puppet-rig'), dict(kind=['vector-puppet-clip']), dict(kind={})):
            self.rejects(value, 'KIND')

    def test_values_outside_the_contract_are_rejected_without_repeating_them(self):
        for path in ('id', 'rig', 'tracks/0/target', 'tracks/0/property', 'tracks/0/keyframes/0/easing',
                     'tracks/0/keyframes/0/value', 'tracks/0/keyframes/0/handle_in/time'):
            with self.subTest(path=path):
                report = self.rejects(edit(clip(), path, HOME + '/art\n'), 'SCHEMA', '/' + path)
                self.assertNotIn('alice', json.dumps(report))
        first = 'tracks/0/keyframes/0/'
        for path, items in (
                ('duration_frames', (0, -1, 60.0, 59.5, True, '60', 10_000_001, 10**400)),
                ('tracks', (None, {}, [None])),
                ('fps/numerator', (0, 30.0, 29.97)), ('fps', (30, 29.97, '30000/1001')),
                ('tracks/0/keyframes', ([], None, {}, [None])),
                # The last one would fail to print.
                (first + 'frame', (-1, -TICK, True, '0', None, 10**400, 10**5000)),
                (first + 'handle_out/time', (-1e-9, 1 + 1e-9, None)), (first + 'handle_out/value', (1001, None)),
                (first + 'handle_out', ([.3, 0], .3)), (first + 'easing', ('ease-out', 'HOLD', 0))):
            for item in items:
                with self.subTest(path=path, item=str(item)[:40] if item != 10**5000 else 'huge'):
                    self.rejects(edit(clip(), path, item), 'SCHEMA')
        for token in (float('nan'), float('inf'), -float('inf')):
            for path in (first + 'frame', first + 'value/0', first + 'handle_in/value'):
                self.rejects(edit(clip(), path, token), 'RIG_NONFINITE')

    def test_values_fit_their_property(self):
        for name, rule in PROPERTIES.items():
            target = 'smile' if rule['target'] == 'shape_keys' else 'arm'
            pair, low, high = isinstance(rule['rest'], list), rule['minimum'], rule['maximum']
            good = [rule['rest']] + ([[low, high]] if pair else [low, high])
            bad = [None, True, '0', [], [0, 0, 0]] + ([0, [0], [low - 1, 0], [0, high + 1], [0, None], [0, [0]]] if pair
                                                      else [[0, 0], low - 1e-6, high + 1e-6])
            for value in good:
                validate_contract(single(key(0, value), target=target, name=name))
            for value in bad:
                with self.subTest(name=name, value=value):
                    self.rejects(single(key(0, value), target=target, name=name), 'SCHEMA')

    def test_frame_rates_are_exact_and_bounded(self):
        for numerator, denominator in ((24, 1), (30000, 1001), (24000, 1001), (1, 1000), (1000, 1)):
            validate_contract(edit(clip(), 'fps', dict(numerator=numerator, denominator=denominator)))
        for numerator, denominator in ((1001, 1), (1, 1001)):
            value = edit(clip(), 'fps', dict(numerator=numerator, denominator=denominator))
            report = self.rejects(value, 'ANIMATION_RATE', '/fps')
            self.assertEqual(report['stage'], 'vector-clip2d')
            self.assertEqual(report['message'], 'Frame rate outside [0.001,1000].')

    def test_declared_files_need_portable_unambiguous_paths(self):
        payload = dict(path='notes.json', sha256='a' * 64, bytes=1)
        extended = lambda *files: dict(clip(), extensions=[dict(namespace='studio', payload=file) for file in files])
        validate_contract(extended(payload, payload))
        for path in ('/a.json', '../a.json', 'a/../b.json', 'a\\b.json', 'C:/a.json', 'https://host/a.json', '~/a', ''):
            with self.subTest(path=path):
                self.rejects(extended(dict(payload, path=path)), 'SCHEMA', '/extensions/0/payload/path')
        for path in ('con.json', 'art/NUL', 'art/COM¹.json', 'art/LPT².json', 'com³/notes.json', 'cafe\u0301.json'):
            with self.subTest(path=path):
                report = self.rejects(extended(dict(payload, path=path)), 'PATH', '/extensions/0/payload')
                self.assertNotIn(Path(path).name, json.dumps(report, ensure_ascii=False))
        for other, code in ((dict(payload, path='Notes.json'), 'PATH'), (dict(payload, bytes=2), 'HASH_CONFLICT')):
            self.rejects(extended(payload, other), code, '/extensions/1/payload')


class KeyTests(ClipCase):
    def test_keys_are_in_increasing_order_on_the_animation_clock(self):
        pair = lambda first, second: single(key(first, 0, 'linear'), key(second, 1))
        for first, second in ((0, TICK), (.1 + .2, .3 + TICK), (9.5, 10), (59, 60)):
            validate_contract(pair(first, second))
        for first, second in ((0, 0), (10, 10.0), (10, 5), (.3, .1 + .2), (.1 + .2, .3), (0, TICK / 4),
                              (10, 10 - TICK)):
            with self.subTest(first=first, second=second):
                self.rejects(pair(first, second), 'KEY_ORDER', '/tracks/0/keyframes/1/frame')

    def test_half_ticks_round_to_even_before_ordering(self):
        guide = (ROOT / 'references/vector-clip2d-contracts.md').read_text(encoding='utf-8')
        self.assertIn('binary64', guide)
        self.assertIn('ties to even', guide)
        self.assertEqual(frame_ticks(0.0000005), 0)
        self.assertEqual(frame_ticks(0.0000015), 2)
        validate_contract(single(key(0.0000005, 0, 'linear'), key(TICK, 1, 'linear'), key(0.0000015, 2)))
        for first, second in ((0, 0.0000005), (0.0000015, 2 * TICK)):
            self.rejects(single(key(first, 0, 'linear'), key(second, 1)),
                         'KEY_ORDER', '/tracks/0/keyframes/1/frame')

    def test_keys_end_with_the_clip(self):
        # The end frame is never shown, but a key on it shapes the last segment.
        for frame in (60, 60 + TICK / 4):
            validate_contract(single(key(frame, 0)))
        for frame in (60 + TICK, 61, 10_000_000):
            with self.subTest(frame=frame):
                self.rejects(single(key(0, 0, 'linear'), key(frame, 0)), 'KEY_RANGE', '/tracks/0/keyframes/1/frame')

    def test_a_change_of_rate_keeps_touching_handles_valid(self):
        generator, rounded = random.Random(954), 0
        for ratio in (1000 / 1001, 1001 / 1000, .3, 1 / 3):
            for _ in range(100):
                frames = sorted(generator.sample(range(500), 3))
                keys = [key(frame * ratio, value, 'cubic-bezier', (0, 0), (1, 1))
                        for frame, value in zip(frames, (0, 40, -10))]
                # Handles that touch both keys stay where they are; only the keys move.
                keys[-1] = key(frames[-1] * ratio, -10)
                validate_contract(single(*keys, duration_frames=501))
                rounded += frames[0] * ratio + (frames[1] - frames[0]) * ratio != frames[1] * ratio
        self.assertGreater(rounded, 20)  # The sample does contain frames that absolute handles would miss.

    def test_easing_leads_to_the_next_key(self):
        curve = (.3, 0), (.7, 1)
        for easing, handles in (('hold', ()), ('linear', ()), ('cubic-bezier', curve)):
            validate_contract(single(key(0, 0, easing, *handles), key(60, 1)))
            self.rejects(single(key(0, 0, easing, *handles)), 'EASING', '/tracks/0/keyframes/0/easing')
        self.rejects(single(key(0, 0), key(60, 1)), 'EASING', '/tracks/0/keyframes/0/easing')
        for easing, handles, name in (('linear', curve, 'handle_out'), ('hold', (None, (.7, 1)), 'handle_in'),
                                      ('cubic-bezier', (), 'handle_out'), ('cubic-bezier', ((.3, 0),), 'handle_in')):
            with self.subTest(easing=easing, name=name):
                self.rejects(single(key(0, 0, easing, *handles), key(60, 1)), 'HANDLES',
                             '/tracks/0/keyframes/0/' + name)
        self.rejects(single(key(0, 0, None, (.3, 0)), target='arm'), 'HANDLES', '/tracks/0/keyframes/0/handle_out')

    def test_easing_cannot_leave_the_range_of_its_property(self):
        def eased(name, start, end, out, into, target='arm'):
            return single(key(0, start, 'cubic-bezier', (.3, out), (.7, into)), key(60, end), target=target, name=name)

        # Overshoot is fine while there is room for it.
        for value in (eased('opacity', .2, .6, -.5, 2), eased('weight', 0, .5, 0, 2, 'smile'),
                      eased('rotation', 0, 90, -3, 4), eased('scale', [1, 1], [0, 2], -1, 1.5),
                      eased('opacity', .1, .8, 0, 9 / 7), eased('opacity', .9, .3, 0, 1.5),
                      eased('opacity', 1, 1, -1000, 1000)):
            validate_contract(value)
        validate_contract(eased('opacity', .2, .6, -.51, 1))
        for value in (eased('opacity', 0, 1, 0, 1.01), eased('opacity', 1, 0, 0, 1.01),
                      eased('weight', 0, 1, -.1, 1, 'smile'), eased('weight', 0, 1, 1.56, 1, 'smile'),
                      eased('scale', [1, 0], [1, 1000], 0, 1.01),
                      eased('translation', [0, 0], [1e6, 0], 0, 1000),
                      eased('rotation', 0, 360000, -.6, 1.6)):
            with self.subTest(track=value['tracks'][0]):
                self.rejects(value, 'EASED_RANGE', '/tracks/0/keyframes/0')

    def test_bounded_overshoot(self):
        for name, start, end, out, into in (
                ('weight', 0, .8, (.34, 1.56), (.64, 1)),
                ('weight', .15, .85, (.68, -.6), (.32, 1.6)),
                ('opacity', .9, .2, (.36, 0), (.66, -.56))):
            target = 'smile' if name == 'weight' else 'arm'
            validate_contract(single(key(0, start, 'cubic-bezier', out, into), key(60, end),
                                     target=target, name=name))

    def test_quadratic_easing_at_the_range_limit(self):
        # y = 2u² - u reaches -1/8 at u = 1/4. Starting at 1/9 just touches zero.
        for into in (0, 1e-15):  # Linear and nearly linear derivatives.
            def curve(start):
                return single(key(0, start, 'cubic-bezier', (.3, -1 / 3), (.7, into)),
                              key(60, 1), name='opacity')

            validate_contract(curve(1 / 9))
            validate_contract(curve(1 / 9 - 8e-10))
            self.rejects(curve(1 / 9 - 1e-9), 'EASED_RANGE', '/tracks/0/keyframes/0')

    def test_guide_converts_both_handles_of_one_segment(self):
        guide = (ROOT / 'references/vector-clip2d-contracts.md').read_text(encoding='utf-8')
        section = guide.split('## Converting an `nla-fcurve`')[-1]
        first = json.loads(section.split('```json')[-1].split('```')[0])
        validate_contract(single(first, key(30, 10)))
        # Recover the absolute right handle at frame 10 and left handle at frame 30.
        for name, point in [('handle_out', (15, 25)), ('handle_in', (26, 12))]:
            handle = first[name]
            self.assertEqual((first['frame'] + handle['time'] * (30 - first['frame']),
                              first['value'] + handle['value'] * (10 - first['value'])), point)

    def test_one_track_drives_one_property(self):
        value = clip()
        value['tracks'].append(deepcopy(value['tracks'][1]))
        self.rejects(value, 'DUPLICATE', '/tracks/5')
        # A bone and a shape key may share an ID, and one bone may have every property.
        value = dict(clip(), tracks=[dict(target='arm', property=name, keyframes=[key(0, rule['rest'])])
                                     for name, rule in PROPERTIES.items()])
        validate_contract(value)
        validate_against_rig(value, edit(rig(), 'shape_keys/0/id', 'arm'))

    def test_huge_clips_are_refused_before_the_slow_checks(self):
        huge = single(*[key(0, 0)] * (LIMITS['keyframes'] + 1))
        with mock.patch('vector_clip2d_contracts._structure', side_effect=AssertionError('checked every key')):
            self.assertEqual(self.rejects(huge, 'LIMIT', '/tracks')['observed'], LIMITS['keyframes'] + 1)
        with mock.patch.dict(LIMITS, keyframes=16):
            validate_contract(clip())  # Counted across all tracks.
        with mock.patch.dict(LIMITS, keyframes=15):
            self.rejects(clip(), 'LIMIT', '/tracks')
        track = clip()['tracks'][3]
        self.rejects(dict(clip(), tracks=[track] * (LIMITS['tracks'] + 1)), 'SCHEMA', '/tracks')
        self.rejects(edit(clip(), 'rig', 'x' * 10_000_000), 'SCHEMA', '/rig')


class RigTests(ClipCase):
    def test_targets_exist_in_the_rig(self):
        for index, name in ((0, 'tail'), (0, 'smile'), (4, 'arm'), (1, 'Arm')):
            with self.subTest(index=index, name=name):
                value = edit(clip(), f'tracks/{index}/target', name)
                validate_contract(value)
                report = self.rejects(value, 'REFERENCE', f'/tracks/{index}/target', rig())
                self.assertNotIn(name, report['message'].split())
        self.rejects(clip(), 'RIG_ID', '/rig', dict(rig(), id='robot'))

    def test_the_rig_is_a_rig(self):
        for value in ('rig', [], {}, clip(), dict(rig(), kind='nine-slice-ui-pack'), dict(rig(), schema_version=2),
                      edit(rig(), 'shape_keys', KeyError), edit(rig(), 'bones', None), edit(rig(), 'bones/0', 'body'),
                      edit(rig(), 'bones/0/id', KeyError), edit(rig(), 'bones/0/id', ['body'])):
            with self.subTest(value=str(value)[:60]):
                self.rejects(clip(), 'RIG', rig=value)
        self.rejects(clip(), 'RIG_NONFINITE', rig=edit(rig(), 'bones/0/pivot', [0, float('nan')]))
        # An invalid clip is reported before the rig is looked at.
        self.rejects(edit(clip(), 'duration_frames', 0), 'SCHEMA', rig={})


class PoseTests(ClipCase):
    def worlds(self, poses):
        """World matrix of each bone, as the rig guide composes them; bones without a pose are left out of it."""
        result = {}
        for bone in rig()['bones']:
            local = bone['matrix']
            if bone['id'] in poses:
                local = multiply(local, pose_matrix(bone['pivot'], **poses[bone['id']]))
            result[bone['id']] = multiply(result[bone['parent']], local) if bone['parent'] else local
        return result

    def test_the_rest_pose_keeps_every_world_matrix(self):
        value = dict(clip(), tracks=[
            dict(target=bone['id'], property=name, keyframes=[key(0, PROPERTIES[name]['rest'])])
            for bone in rig()['bones'] for name in ('translation', 'rotation', 'scale')])
        validate_against_rig(value, rig())
        poses = {}
        for track in value['tracks']:
            poses.setdefault(track['target'], {})[track['property']] = track['keyframes'][0]['value']
        self.assertEqual(self.worlds(poses), self.worlds({}))  # Exactly, not nearly.
        self.assertEqual(self.worlds({name: {} for name in poses}), self.worlds({}))
        validate_against_rig(dict(clip(), tracks=[]), rig())

    def test_a_pose_scales_then_turns_then_moves_about_the_pivot(self):
        pivot = [10, 20]

        def close(matrix, point, expected):
            for actual, wanted in zip(apply(matrix, point), expected):
                self.assertAlmostEqual(actual, wanted)

        # A quarter turn takes X to Y, and Y points down: clockwise on screen.
        close(pose_matrix(pivot, rotation=90), [11, 20], [10, 21])
        close(pose_matrix(pivot, scale=[2, 3]), [11, 21], [12, 23])
        # Scale runs along the unturned axes, and the pivot itself only moves.
        combined = pose_matrix(pivot, [5, 7], 90, [2, 3])
        close(combined, [11, 20], [15, 29])
        close(combined, [10, 21], [12, 27])
        close(combined, pivot, [15, 27])
        self.assertEqual(pose_matrix(pivot, rotation=-720), pose_matrix(pivot))
        self.assertEqual(pose_matrix(pivot, scale=[0, 0])[:4], [0, 0, 0, 0])

    def test_children_follow_their_parent(self):
        worlds = self.worlds(dict(body=dict(translation=[3, 4])))
        self.assertEqual(worlds['head'], [1, 0, 0, 1, 3, 4])

    def test_frames_round_to_whole_ticks(self):
        for frame, ticks in ((0, 0), (12.5, 12_500_000), (.1 + .2, 300_000), (10_000_000, 10**13)):
            self.assertEqual(frame_ticks(frame), ticks)


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.document, self.rig = self.root / 'clip.json', self.root / 'rig.json'
        self.write(clip())
        self.rig.write_text(json.dumps(rig()), encoding='utf-8')

    def write(self, value):
        data = value if isinstance(value, bytes) else (value if isinstance(value, str) else json.dumps(value)).encode()
        self.document.write_bytes(data)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = vector_clip2d.main(arguments)
        self.assertEqual(bool(status), bool(err.getvalue()))
        self.assertNotIn(self.root.name, out.getvalue() + err.getvalue())
        return status, json.loads(err.getvalue() if status else out.getvalue())

    def rejects(self, code, path=None, *arguments):
        status, value = self.run_cli('validate', '--file', str(path or self.document), *arguments)
        self.assertEqual((status, value['ok'], value['error']['code']), (2, False, code), value)
        return value['error']

    def test_invalid_arguments_return_json_without_echoing_inputs(self):
        for arguments in (('validate', '--file', str(self.document), '--rigg', str(self.rig)),
                          ('validate', '--rig', str(self.rig)),
                          ('validate', '--file', str(self.document), '--rig'),
                          ('capabilities', str(self.document)), (str(self.rig),), ()):
            with self.subTest(arguments=arguments):
                status, result = self.run_cli(*arguments)
                self.assertEqual((status, result['ok']), (2, False))
                error = result['error']
                self.assertEqual((error['code'], error['stage']), ('VECTOR_CLIP2D_ARGUMENT', 'vector-clip2d'))
                self.assertEqual(error['message'], 'Invalid command arguments.')
                self.assertNotIn('--rigg', json.dumps(result))

    def test_validate_says_what_was_checked(self):
        for arguments, checked in (((), False), (('--rig', str(self.rig)), True)):
            status, result = self.run_cli('validate', '--file', str(self.document), *arguments)
            self.assertEqual((status, result), (0, dict(
                ok=True, schema_version=1, kind='vector-puppet-clip', id='mascot-wave', version='1.0.0',
                contract_valid=True, tracks=5, keyframes=16, easing_modes=list(EASING_MODES), files=0,
                rig_references_checked=checked, rig_contract_valid=None, payloads_verified=False,
                network_calls=False)))
        self.write(single(key(0, 0, 'linear'), key(1, 1)))
        self.assertEqual(self.run_cli('validate', '--file', str(self.document))[1]['easing_modes'], ['linear'])
        self.rig.write_text(json.dumps(edit(rig(), 'bones/2/id', 'leg')), encoding='utf-8')
        report = self.rejects('VECTOR_CLIP2D_REFERENCE', None, '--rig', str(self.rig))
        self.assertEqual(report['asset'], '/tracks/0/target')

    def test_invalid_rate_identifies_the_clip_with_a_rig(self):
        self.write(edit(clip(), 'fps', dict(numerator=1001, denominator=1)))
        report = self.rejects('ANIMATION_RATE', None, '--rig', str(self.rig))
        self.assertEqual((report['stage'], report['asset']), ('vector-clip2d', '/fps'))

    def test_hostile_json(self):
        text = json.dumps(clip())
        for token in ('NaN', 'Infinity', '-Infinity', '1e999'):
            self.write(text.replace('"frame": 12.5', '"frame": ' + token))
            self.rejects('RIG_NONFINITE')
        self.write('{"%s": 1, "%s": 2}' % (HOME, HOME))
        self.assertNotIn('alice', json.dumps(self.rejects('RIG_JSON_DUPLICATE')))
        for data in ('{', '', '[' * 100_000, text.replace('12.5', '1' + '0' * 5000), b'\xff\xfe{}', b'\x00'):
            self.write(data)
            self.rejects('RIG_JSON')
        self.write('[' * 80 + ']' * 80)
        self.rejects('RIG_JSON_DEPTH')
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(vector_clip2d, 'MAX_JSON_BYTES', 100):
            self.write(clip())
            self.rejects('RIG_LIMIT_JSON')

    def test_damaged_document_identifies_the_option(self):
        for option, path in (('--file', self.document), ('--rig', self.rig)):
            original = path.read_bytes()
            for data, code in ((b'{', 'RIG_JSON'), (b'NaN', 'RIG_NONFINITE'),
                               (b'{"private":1,"private":2}', 'RIG_JSON_DUPLICATE'),
                               (b'[' * 80 + b']' * 80, 'RIG_JSON_DEPTH')):
                with self.subTest(option=option, code=code):
                    path.write_bytes(data)
                    report = self.rejects(code, None, '--rig', str(self.rig))
                    self.assertTrue(report['message'].startswith(option + ': '), report)
                    self.assertNotIn('private', json.dumps(report))
            path.write_bytes(original)

    def test_unreadable_files_are_reported_without_the_local_path(self):
        for path in (self.root / 'none.json', self.root / 'none/clip.json', self.root, self.document / 'x.json',
                     'C:\\Users\\' + 'alice\\nul.json', '..', '/', 'a\x00.json'):
            with self.subTest(path=str(path)):
                self.assertIn('--file', self.rejects('VECTOR_CLIP2D_FILE', path)['message'])
                report = self.rejects('VECTOR_CLIP2D_FILE', None, '--rig', str(path))
                self.assertIn('--rig', report['message'])
                self.assertNotIn('alice', json.dumps(report))
        for error in (PermissionError(13, 'Permission denied', str(self.document)), RuntimeError(str(self.document))):
            with mock.patch.object(vector_clip2d, 'open_payload', side_effect=error):
                report = self.rejects('VECTOR_CLIP2D_FILE')
                self.assertEqual('Permission denied' in report['message'], isinstance(error, OSError))

    def test_input_paths_must_resolve_as_written(self):
        present = self.root / 'present'
        present.mkdir()
        status, result = self.run_cli('validate', '--file', str(present / '..' / self.document.name),
                                      '--rig', str(present / '..' / self.rig.name))
        self.assertEqual((status, result['ok']), (0, True))
        if os.name == 'posix':
            for option, path in (('--file', self.document), ('--rig', self.rig)):
                for bad in (self.root / 'absent' / '..' / path.name, path / '..' / path.name,
                            str(path) + '/', str(path) + '/.'):
                    with self.subTest(option=option, path=str(bad)):
                        document = bad if option == '--file' else self.document
                        rig_path = bad if option == '--rig' else self.rig
                        report = self.rejects('VECTOR_CLIP2D_FILE', document, '--rig', str(rig_path))
                        self.assertIn(option, report['message'])
                        self.assertNotIn('absent', json.dumps(report))

    def test_cli_refuses_symbolic_links_before_opening(self):
        for option, linked in (('--file', self.document), ('--rig', self.rig)):
            with self.subTest(option=option), \
                    mock.patch.object(vector_clip2d, 'os', wraps=os) as filesystem, \
                    mock.patch.object(vector_clip2d, 'open_payload', wraps=vector_clip2d.open_payload) as opened:
                filesystem.lstat.side_effect = lambda path: (
                    mock.Mock(st_mode=stat.S_IFLNK) if Path(path) == linked else os.lstat(path))
                filesystem.path = os.path
                report = self.rejects('VECTOR_CLIP2D_FILE', None, '--rig', str(self.rig))
                self.assertIn(option, report['message'])
                self.assertEqual(opened.call_args_list, [] if option == '--file' else [
                    mock.call(self.root, self.document.name)])

    def test_symlink_setup_reports_unsupported_links_and_propagates_io_errors(self):
        privilege = OSError()
        privilege.winerror = 1314
        for error in (privilege, OSError(errno.ENOTSUP, 'unsupported'), NotImplementedError()):
            with mock.patch.object(Path, 'symlink_to', side_effect=error), self.assertRaises(unittest.SkipTest):
                self.test_symbolic_links_and_link_loops_are_refused()
        with mock.patch.object(Path, 'symlink_to', side_effect=PermissionError()), self.assertRaises(PermissionError):
            self.test_symbolic_links_and_link_loops_are_refused()

    def test_symbolic_links_and_link_loops_are_refused(self):
        for name, target in (('linked.json', 'clip.json'), ('loop', 'loop')):
            try:
                (self.root / name).symlink_to(target)
            except NotImplementedError:
                self.skipTest('Symbolic links are unavailable on this platform.')
            except OSError as exc:
                # Windows may lack symlink privileges (1314) or filesystem support (1, 50).
                if exc.errno in (errno.ENOSYS, errno.ENOTSUP) or getattr(exc, 'winerror', None) in (1, 50, 1314):
                    self.skipTest('Creating symbolic links is unsupported or requires a Windows privilege.')
                raise
            self.rejects('VECTOR_CLIP2D_FILE', self.root / name)
        self.rejects('VECTOR_CLIP2D_FILE', self.root / 'loop/clip.json')

    def isolated(self, body, packages, *arguments):
        """Run the command with stand-ins for the named packages that execute body."""
        stand_ins = self.root / 'packages'
        stand_ins.mkdir()
        for name in packages:
            (stand_ins / (name + '.py')).write_text(body, encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:3]\nimport vector_clip2d\n'
                'raise SystemExit(vector_clip2d.main(sys.argv[3:]))\n')
        return subprocess.run([sys.executable, '-c', code, str(stand_ins), str(ROOT / 'scripts'), *arguments],
                              capture_output=True, text=True, timeout=60)

    def test_capabilities_need_only_the_standard_library(self):
        result = self.isolated('raise SystemExit("imported " + __name__)\n', OPTIONAL, 'capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual((0, value), self.run_cli('capabilities'))
        self.assertFalse(set(value['implemented']) & set(value['not_implemented']))

    def test_validation_needs_jsonschema_and_nothing_else(self):
        missing = 'raise ModuleNotFoundError("No module named " + repr(__name__), name=__name__)\n'
        arguments = ('validate', '--file', str(self.document), '--rig', str(self.rig))
        result = self.isolated(missing, [name for name in OPTIONAL if name != 'jsonschema'], *arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.root / 'packages').rename(self.root / 'used')
        result = self.isolated(missing, ['jsonschema'], *arguments)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'VECTOR_CLIP2D_DEPENDENCY')


if __name__ == '__main__':
    unittest.main()
