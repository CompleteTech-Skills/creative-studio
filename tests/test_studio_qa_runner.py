import copy
import subprocess
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from studio_qa_runner import measure_atlas


def profile():
    return {'schema_version': 1, 'id': 'tiny',
            'layout': {'columns': 4, 'cell_width': 12, 'cell_height': 12},
            'states': [
                {'id': 'looping', 'frames': 3, 'durations': [100]*3, 'purpose': 'loop'},
                {'id': 'ending', 'frames': 3, 'durations': [100]*3, 'purpose': 'end',
                 'playback': {'mode': 'once'}}]}


class AtlasMeasurements(unittest.TestCase):
    def test_cells_temporal_and_unused_are_separate(self):
        p = profile()
        image = Image.new('RGBA', (48, 24))
        draw = ImageDraw.Draw(image)
        for row in range(2):
            for col in range(3):
                draw.rectangle((col*12+3, row*12+3, col*12+5, row*12+5), fill='red')
        image.putpixel((1, 1), (12, 1, 0, 0))
        image.putpixel((12, 3), (255, 0, 0, 255))
        image.putpixel((12+9, 9), (255, 0, 0, 255))
        image.putpixel((36+2, 2), (3, 0, 0, 0))
        image.putpixel((36+3, 3), (0, 255, 0, 255))
        draw.rectangle((24+7, 12+7, 24+9, 12+9), fill='blue')
        before = image.tobytes()
        original_profile = copy.deepcopy(p)
        result = measure_atlas(image, p)
        self.assertEqual(image.tobytes(), before)
        self.assertEqual(p, original_profile)
        loop, end = result['states']
        self.assertEqual(loop['frames'][0]['transparent_rgb_residue_pixels'], 1)
        self.assertEqual(loop['frames'][1]['edge_contact_pixels'], 1)
        self.assertEqual(loop['frames'][1]['opaque_core_count'], 3)
        self.assertEqual(loop['frames'][1]['atlas_box'], [12, 0, 24, 12])
        self.assertEqual(loop['unused_cells'][0]['nontransparent_pixels'], 1)
        self.assertEqual(loop['unused_cells'][0]['transparent_rgb_residue_pixels'], 1)
        self.assertEqual(end['unused_cells'][0]['nontransparent_pixels'], 0)
        self.assertEqual(end['unused_cells'][0]['transparent_rgb_residue_pixels'], 0)
        self.assertTrue(end['temporal']['pairwise'][0]['exact'])
        self.assertIsNone(end['temporal']['loop_delta'])
        self.assertFalse(any('loop discontinuity' in w for w in end['temporal_warnings']))
        self.assertEqual(len(end['temporal']['adjacent_delta']), 2)
        self.assertIn('visual', result['evidence_scope'].lower())

    def test_transparent_rgb_counts_as_residue_only(self):
        p = profile()
        p['states'][0].update(frames=4, durations=[100] * 4)
        image = Image.new('RGBA', (48, 24))
        for column in range(4):
            image.putpixel((column * 12 + 5, 5), (255, 0, 0, 255))
        image.putpixel((37, 1), (255, 255, 255, 0))

        loop = measure_atlas(image, p)['states'][0]
        last = loop['frames'][-1]
        self.assertEqual(last['transparent_rgb_residue_pixels'], 1)
        self.assertEqual(last['transparent_rgb_residue_bounds'], [1, 1, 2, 2])
        temporal = loop['temporal']
        self.assertEqual(temporal['adjacent_delta'], [0, 0, 0])
        self.assertEqual(temporal['loop_delta'], 0)
        self.assertTrue(all(pair['exact'] for pair in temporal['pairwise']))
        self.assertFalse(any('loop discontinuity' in w for w in loop['temporal_warnings']))

    def test_loop_seam_and_single_frame(self):
        p = profile()
        p['states'][1]['frames'] = 1
        p['states'][1]['durations'] = [100]
        image = Image.new('RGBA', (48, 24))
        for column in (0, 1):
            ImageDraw.Draw(image).rectangle((column*12+2, 2, column*12+8, 8), fill='red')
        ImageDraw.Draw(image).rectangle((26, 2, 32, 8), fill='blue')
        loop, once = measure_atlas(image, p)['states']
        self.assertGreater(loop['temporal']['loop_delta'], 0)
        self.assertEqual(loop['temporal']['adjacent_delta'][0], 0)
        self.assertEqual(loop['temporal']['pairwise'][0]['from'], 0)
        self.assertEqual(loop['temporal']['pairwise'][0]['to'], 1)
        self.assertEqual(once['temporal']['adjacent_delta'], [])
        self.assertIsNone(once['temporal']['loop_delta'])
        self.assertEqual(len(once['unused_cells']), 3)

    def test_size_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            measure_atlas(Image.new('RGBA', (47, 24)), profile())

    def test_import_isolated_from_3d_and_numpy(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        code = "import sys; sys.path.insert(0, sys.argv[1]); import studio_qa_runner; assert 'numpy' not in sys.modules; assert not any(x.startswith(('model3d_', 'rig_')) for x in sys.modules)"
        subprocess.run([sys.executable, '-c', code, str(scripts)], check=True)


if __name__ == '__main__':
    unittest.main()
