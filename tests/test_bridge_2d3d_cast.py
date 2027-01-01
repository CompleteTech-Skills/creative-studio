"""Production cast and clip assembly from aligned RGBA frames and socket tracks."""
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_cast import build_cast_clip_records
from production_contracts import asset_key, validate_cast, validate_clip


class CastClipAssemblyTests(unittest.TestCase):
    def make_frames(self):
        images = [Image.new('RGBA', (24, 20), (20 + frame, 40, 80, 255)) for frame in range(3)]
        self.addCleanup(lambda: [image.close() for image in images])
        return [{'frame': frame, 'path': f'art/frame-{frame:03d}.png', 'image': image,
                 'pivot': [7, 9]}
                for frame, image in enumerate(images)]

    def make_socket_result(self, fixture=True):
        def track(values):
            return {'interpolation': 'step', 'keys': [
                {'frame': frame, 'value': list(value)} for frame, value in enumerate(values)]}
        return {'fps': {'numerator': 24, 'denominator': 1}, 'fixture': fixture,
                'tracks': {'hand': track([(8, 10), (10, 9), (13, 8)]),
                           'grip': track([(4, 6), (5, 6), (6, 7)]),
                           'head': track([(12, 4), (12, 3), (11, 2)])},
                'out_of_frame': []}

    def build(self, frames=None, sockets=None):
        return build_cast_clip_records(self.make_frames() if frames is None else frames,
                                       self.make_socket_result() if sockets is None else sockets)

    def test_builds_valid_cast_and_full_frame_clip_with_independent_socket_motion(self):
        result = self.build()
        cast, clip = result['cast'], result['clip']
        self.assertEqual(result['fps'], {'numerator': 24, 'denominator': 1})
        validate_cast(cast, fixture=True)
        character = cast['characters'][0]
        characters = {asset_key(character): character}
        validate_clip(clip, characters)

        self.assertEqual(cast['fixture'], True)
        self.assertEqual(character['provenance']['fixture'], True)
        self.assertEqual(clip['character'], asset_key(character))
        self.assertEqual(clip['duration_frames'], 3)
        self.assertEqual([frame['start_frame'] for frame in clip['full_frames']], [0, 1, 2])
        self.assertEqual([frame['end_frame'] for frame in clip['full_frames']], [1, 2, 3])
        self.assertEqual([image['path'] for image in result['images']],
                         [f'art/frame-{frame:03d}.png' for frame in range(3)])

        components = {component['id']: component for component in character['components']}
        self.assertEqual(set(components), {'body', 'grip', 'hand', 'head'})
        self.assertEqual(components['hand']['anchors']['grip'], [0, 0])
        self.assertEqual(components['head']['anchors']['head'], [0, 0])
        hand_track = clip['tracks']['body']['hand']['offset']
        head_track = clip['tracks']['body']['head']['offset']
        self.assertEqual([key['frame'] for key in hand_track['keys']], [0, 1, 2])
        self.assertEqual([key['frame'] for key in head_track['keys']], [0, 1, 2])
        self.assertEqual([key['value'] for key in hand_track['keys']],
                         [[8, 10], [10, 9], [13, 8]])
        self.assertEqual([key['value'] for key in head_track['keys']],
                         [[12, 4], [12, 3], [11, 2]])
        self.assertEqual(components['body']['pivot'], [7, 9])
        self.assertEqual([frame['pivot'] for frame in clip['full_frames']], [[7, 9]] * 3)
        self.assertEqual(character['dimensions'], {'width': 24, 'height': 20})

    def test_preserves_nonfixture_source_flag(self):
        result = self.build(sockets=self.make_socket_result(fixture=False))
        self.assertFalse(result['cast']['fixture'])
        self.assertFalse(result['cast']['characters'][0]['provenance']['fixture'])
        validate_cast(result['cast'], fixture=False)

    def test_rejects_missing_frame_images(self):
        frames = self.make_frames()
        frames[1]['image'] = None
        with self.assertRaises(ValueError):
            self.build(frames=frames)

    def test_rejects_inconsistent_frame_and_socket_sample_counts(self):
        frames = self.make_frames()
        with self.assertRaises(ValueError):
            self.build(frames=frames[:2])
        sockets = self.make_socket_result()
        sockets['tracks']['head']['keys'].pop()
        with self.assertRaises(ValueError):
            self.build(sockets=sockets)

    def test_rejects_noninteger_or_invalid_frame_cadence(self):
        for fps in ({'numerator': 24.0, 'denominator': 1},
                    {'numerator': True, 'denominator': 1},
                    {'numerator': 0, 'denominator': 1}):
            sockets = self.make_socket_result()
            sockets['fps'] = fps
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                self.build(sockets=sockets)

    def test_rejects_non_rgba_or_inconsistent_dimensions(self):
        frames = self.make_frames()
        gray = Image.new('RGB', (24, 20))
        self.addCleanup(gray.close)
        frames[0]['image'] = gray
        with self.assertRaises(ValueError):
            self.build(frames=frames)
        frames = self.make_frames()
        different = Image.new('RGBA', (25, 20))
        self.addCleanup(different.close)
        frames[2]['image'] = different
        with self.assertRaises(ValueError):
            self.build(frames=frames)


if __name__ == '__main__':
    unittest.main()
