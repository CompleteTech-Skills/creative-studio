"""Transform-only timeline sampling for vector puppet clips."""
import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from vector_clip2d_pose import evaluate_pose
from vector_rig2d_bind import evaluate_outlines

RIG_FILE = ROOT / 'examples/vector-rig2d/mascot.rig.json'
CLIP_FILE = ROOT / 'examples/vector-rig2d/mascot-wave.clip.json'


def assets():
    return (json.loads(RIG_FILE.read_text(encoding='utf-8')),
            json.loads(CLIP_FILE.read_text(encoding='utf-8')))


def key(frame, value, easing=None, out=None, into=None):
    handle = lambda point: None if point is None else dict(time=point[0], value=point[1])
    return dict(frame=frame, value=value, easing=easing, handle_out=handle(out), handle_in=handle(into))


def clip_with(*tracks):
    _, clip = assets()
    clip['tracks'] = list(tracks)
    return clip


def track(target, prop, first, last=None):
    keys = [first] if last is None else [first, last]
    return dict(target=target, property=prop, keyframes=keys)


class PoseTests(unittest.TestCase):
    def test_asymmetric_bezier_solves_time_before_interpolating_value(self):
        rig, _ = assets()
        # At Bezier parameter u=.25, x=.184375 and y=.38125. Using normalized
        # frame time as u directly would produce a different value.
        clip = clip_with(track('arm', 'translation',
                               key(0, [0, 0], 'cubic-bezier', (.1, .8), (.9, .2)),
                               key(10, [80, -40])))
        pose = evaluate_pose(rig, clip, 1.84375)['arm']
        self.assertAlmostEqual(pose['translation'][0], 80 * .38125, places=7)
        self.assertAlmostEqual(pose['translation'][1], -40 * .38125, places=7)

    def test_boundaries_hold_subframes_and_per_bone_defaults(self):
        rig, _ = assets()
        clip = clip_with(track('arm', 'rotation', key(2, 10, 'hold'), key(5, 70)))
        start = evaluate_pose(rig, clip, 0)
        at_start = evaluate_pose(rig, clip, 2)
        before_end = evaluate_pose(rig, clip, 4.999)
        at_end = evaluate_pose(rig, clip, 5)
        subframe = evaluate_pose(rig, clip, {'frame': 3, 'subframe_ticks': 500_000})
        self.assertEqual(start['arm']['rotation'], 10)
        self.assertEqual(at_start['arm']['rotation'], 10)
        self.assertEqual(before_end['arm']['rotation'], 10)
        self.assertEqual(at_end['arm']['rotation'], 70)
        self.assertEqual(subframe['arm']['rotation'], 10)
        for bone in ('body', 'head'):
            self.assertEqual(start[bone], dict(translation=[0, 0], rotation=0, scale=[1, 1]))

    def test_nested_pivots_and_reflected_bone_match_independent_control_points(self):
        rig, _ = assets()
        arm = next(item for item in rig['bones'] if item['id'] == 'arm')
        arm['matrix'] = [-1, 0, 0, 1, 140, 120]
        clip = clip_with(track('body', 'translation', key(0, [3, -2])),
                         track('arm', 'translation', key(0, [4, 5])),
                         track('arm', 'scale', key(0, [2, .5])))
        poses = evaluate_pose(rig, clip, 0)
        outline = evaluate_outlines(rig, poses)
        vertex = outline['sleeve'][0]['vertices'][0]['point']
        # Sleeve starts at [0,-8], both pivots are [0,0]. Apply arm scale
        # and translation, its reflected rest matrix, then body translation.
        expected = [3 + 140 - 4, -2 + 120 + 1]
        self.assertAlmostEqual(vertex[0], expected[0], places=7)
        self.assertAlmostEqual(vertex[1], expected[1], places=7)

    def test_shuffled_repeated_requests_are_independent(self):
        rig, _ = assets()
        clip = clip_with(track('arm', 'rotation', key(0, -30, 'linear'), key(12, 150)))
        frames = [0, 1.25, 4, 7.5, 11.999, 12]
        baseline = {frame: evaluate_pose(rig, clip, frame) for frame in frames}
        shuffled = frames[:]
        random.Random(481).shuffle(shuffled)
        for frame in shuffled:
            self.assertEqual(evaluate_pose(rig, clip, frame), baseline[frame])

    def test_transform_only_path_rejects_opacity_and_shape_tracks(self):
        rig, _ = assets()
        for target, prop, value in (('arm', 'opacity', 1), ('smile', 'weight', 0)):
            with self.subTest(target=target, prop=prop):
                clip = clip_with(track(target, prop, key(0, value)))
                with self.assertRaises(RigError):
                    evaluate_pose(rig, clip, 0)


if __name__ == '__main__':
    unittest.main()
