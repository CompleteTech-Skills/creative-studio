import copy
import hashlib
import io
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_contracts import hash_object
from bridge_2d3d_atlas import assemble_atlas
from bridge_2d3d_npr_cells import process_cell
from profile_spec import validate_profile


def png(size, pixels):
    image = Image.new('RGBA', size)
    image.putdata(pixels)
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


def decoded(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.convert('RGBA').copy()


class NprCellProcessing(unittest.TestCase):
    def setUp(self):
        self.profile = {
            'schema_version': 1,
            'id': 'tiny-bridge',
            'layout': {'columns': 2, 'cell_width': 3, 'cell_height': 2},
            'states': [{
                'id': 'idle', 'frames': 2, 'durations': [20, 30],
                'purpose': 'test cell processing', 'alignment': {'padding': 0},
            }],
        }
        self.profile = validate_profile(self.profile)
        self.clips = {'idle': 'idle-clip'}
        self.request = {
            'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile), 'clips': self.clips,
            'camera': {'azimuth_degrees': 0, 'elevation_degrees': 0},
            'margin': 0, 'supersample': 2, 'resampling': 'bilinear',
        }

    def process(self, data, *, supersample=None, resampling=None):
        request = copy.deepcopy(self.request)
        if supersample is not None:
            request['supersample'] = supersample
        if resampling is not None:
            request['resampling'] = resampling
        return process_cell(request, self.profile, set(self.clips.values()), data)

    def test_all_filters_accept_supersampling_factors_one_through_four(self):
        # A non-square output cell catches width/height swaps in the resize path.
        for factor in range(1, 5):
            source = png((3 * factor, 2 * factor), [
                (255, 0, 0, 255) if (x // factor + y // factor) % 2 else (0, 0, 255, 255)
                for y in range(2 * factor) for x in range(3 * factor)
            ])
            for method in ('nearest', 'bilinear', 'bicubic', 'lanczos'):
                with self.subTest(factor=factor, method=method):
                    result, digest = self.process(source, supersample=factor, resampling=method)
                    self.assertEqual(decoded(result).size, (3, 2))
                    self.assertEqual(digest, hashlib.sha256(result).hexdigest())
                    self.assertEqual(self.process(source, supersample=factor, resampling=method), (result, digest))

    def test_factor_one_nearest_preserves_pixels_including_transparent_rgb(self):
        expected = [(230, 17, 9, 0), (250, 10, 20, 255), (0, 0, 0, 0),
                    (8, 220, 30, 128), (0, 0, 0, 0), (30, 40, 250, 0)]
        result, _ = self.process(png((3, 2), expected), supersample=1, resampling='nearest')
        self.assertEqual(list(decoded(result).getdata()), expected)

    def test_filtered_edges_do_not_bleed_hidden_transparent_color(self):
        source = png((6, 4), [(255, 0, 0, 255) if x < 3 else (0, 0, 255, 0)
                              for y in range(4) for x in range(6)])
        result, _ = self.process(source, supersample=2, resampling='lanczos')
        edge = decoded(result).getpixel((1, 0))
        self.assertGreater(edge[3], 0)
        self.assertEqual(edge[:3], (255, 0, 0))

    def test_rejects_truncated_or_wrong_sized_png(self):
        valid = png((6, 4), [(1, 2, 3, 255)] * 24)
        for data in (valid[:-12], png((5, 4), [(1, 2, 3, 255)] * 20), b'not a png'):
            with self.subTest(prefix=data[:12]):
                with self.assertRaises(ValueError):
                    self.process(data, supersample=2)

    def test_processed_cells_bind_exact_bytes_in_atlas_receipt(self):
        source_pixels = [(240, 20, 30, 255)] * 24
        supplied = {('idle', index): png((6, 4), source_pixels) for index in range(2)}
        processed = {key: self.process(data)[0] for key, data in supplied.items()}
        frames = [{'index': index, 'time_ms': time,
                   'sha256': hashlib.sha256(processed[('idle', index)]).hexdigest()}
                  for index, time in enumerate((0, 20))]
        receipt = {
            'schema_version': 1, 'kind': 'bridge-sprite-sheet-receipt',
            'request_sha256': hash_object(self.request), 'source': copy.deepcopy(self.request['source']),
            'view_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'viewport': [0, 0, 3, 2],
            'rows': [{'state': 'idle', 'clip': 'idle-clip', 'frames': frames}],
        }
        atlas = assemble_atlas(self.request, receipt, self.profile, set(self.clips.values()), processed)
        self.assertEqual(atlas.size, (6, 2))
        self.assertEqual(atlas.getpixel((0, 0)), (240, 20, 30, 255))
        self.assertEqual(atlas.getpixel((3, 0)), (240, 20, 30, 255))


if __name__ == '__main__':
    unittest.main()
