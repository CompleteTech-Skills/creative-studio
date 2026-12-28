import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bridge_2d3d_turntable import frame_turntable
from bridge_2d3d_production import project_socket_tracks


class SocketProjectionTests(unittest.TestCase):
    def setUp(self):
        self.framing = frame_turntable([[(-2, -2, -2), (2, 2, 2)]], directions=4,
                                       elevation_deg=0, width=120, height=100)
        self.samples = [{'frame': 0, 'anchors': {'hand': (0, 0, 0), 'grip': (.25, .5, 0), 'head': (0, 1, 0)}},
                        {'frame': 1, 'anchors': {'hand': (.1, .2, .3), 'grip': (0, 0, 0), 'head': (0, 1, 0)}}]
        self.fps = {'numerator': 24, 'denominator': 1}

    def project(self, view=0, **kwargs):
        return project_socket_tracks(self.samples, self.framing, self.framing['views'][view],
                                     frame_count=2, fps=self.fps, fixture=True, **kwargs)

    def test_origin_offsets_and_fractional_tracks(self):
        result = self.project()
        self.assertTrue(result['fixture'])
        self.assertEqual(result['fps'], self.fps)
        self.assertEqual(result['out_of_frame'], [])
        hand = result['tracks']['hand']
        self.assertEqual(hand['interpolation'], 'step')
        self.assertEqual([key['frame'] for key in hand['keys']], [0, 1])
        self.assertEqual(hand['keys'][0]['value'], list(self.framing['views'][0]['anchor_px']))
        scale = self.framing['pixels_per_unit']
        x, y = result['tracks']['grip']['keys'][0]['value']
        self.assertAlmostEqual(x, self.framing['views'][0]['anchor_px'][0] + .25 * scale)
        self.assertAlmostEqual(y, self.framing['views'][0]['anchor_px'][1] - .5 * scale)
        self.assertNotEqual(hand['keys'][1]['value'][0] % 1, 0)

    def test_side_and_elevated_views(self):
        for elevation, view, offset in [(0, 1, (-.3, .2)), (30, 0, (.1, .2 * math.cos(math.pi/6) - .3 * .5))]:
            framing = frame_turntable([[(-2, -2, -2), (2, 2, 2)]], directions=4,
                                      elevation_deg=elevation, width=120, height=100)
            result = project_socket_tracks(self.samples, framing, framing['views'][view],
                                           frame_count=2, fps=self.fps, fixture=False)
            self.assertFalse(result['fixture'])
            anchor = framing['views'][view]['anchor_px']
            point = result['tracks']['hand']['keys'][1]['value']
            self.assertAlmostEqual(point[0], anchor[0] + offset[0] * framing['pixels_per_unit'])
            self.assertAlmostEqual(point[1], anchor[1] - offset[1] * framing['pixels_per_unit'])

    def test_outside_and_edge(self):
        self.samples[0]['anchors']['hand'] = (100, 0, 0)
        result = self.project()
        self.assertEqual(result['out_of_frame'], [{'frame': 0, 'anchor': 'hand'}])
        self.assertGreater(result['tracks']['hand']['keys'][0]['value'][0], 120)
        anchor = self.framing['views'][0]['anchor_px']
        scale = self.framing['pixels_per_unit']
        self.samples[0]['anchors']['hand'] = ((120 - anchor[0]) / scale, 0, 0)
        self.assertEqual(self.project()['out_of_frame'], [])

    def test_bad_samples_rates_and_frames(self):
        for fps in ({'numerator': 0, 'denominator': 1}, {'numerator': 61, 'denominator': 1},
                    {'numerator': True, 'denominator': 1}, {'numerator': 1, 'denominator': 0}):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                project_socket_tracks(self.samples, self.framing, self.framing['views'][0], frame_count=2, fps=fps, fixture=True)
        for mutation in ('missing', 'duplicate', 'missing_anchor', 'nan', 'inf', 'bool'):
            samples = copy.deepcopy(self.samples)
            if mutation == 'missing': samples.pop()
            elif mutation == 'duplicate': samples[1]['frame'] = 0
            elif mutation == 'missing_anchor': del samples[1]['anchors']['hand']
            else: samples[1]['anchors']['hand'] = (0, {'nan': float('nan'), 'inf': float('inf'), 'bool': True}[mutation], 0)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                project_socket_tracks(samples, self.framing, self.framing['views'][0], frame_count=2, fps=self.fps, fixture=True)


if __name__ == '__main__':
    unittest.main()
