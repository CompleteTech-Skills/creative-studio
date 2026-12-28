"""Portable inventory admission tests using independently declared PNG records."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video


class BlenderInventoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.names = ['frame-c.png', 'frame-a.png', 'frame-b.png']
        for name, color in zip(self.names, [(240, 10, 20), (10, 220, 30), (20, 30, 230)]):
            self.write_image(name, (8, 6), color)
        self.frames = [self.record(index, name) for index, name in enumerate(self.names)]
        self.manifest = {'schema_version': 1, 'kind': 'blender-frame-manifest',
                         'engine': 'CYCLES', 'fps': {'numerator': 30000, 'denominator': 1001},
                         'frames': deepcopy(self.frames)}

    def write_image(self, name, size, color):
        with Image.new('RGB', size, color) as image:
            image.save(self.root / name, format='PNG', compress_level=0)

    def record(self, index, name):
        data = (self.root / name).read_bytes()
        return {'index': index, 'path': name, 'sha256': hashlib.sha256(data).hexdigest(),
                'bytes': len(data)}

    def test_both_engines_preserve_order_request_and_inputs(self):
        original_files = {name: (self.root / name).read_bytes() for name in self.names}
        self.assertEqual(len({frame['sha256'] for frame in self.frames}), 3)
        for engine in ('CYCLES', 'BLENDER_EEVEE_NEXT'):
            with self.subTest(engine=engine):
                manifest = deepcopy(self.manifest)
                manifest['engine'] = engine
                original_manifest = deepcopy(manifest)
                source = video.source_from_blender_manifest(self.root, manifest)
                expected = {'schema_version': 1, 'kind': 'silent-frame-source',
                            'origin': 'blender3d', 'format': 'png', 'precision': 8,
                            'alpha': 'opaque', 'color': 'untagged-sdr', 'width': 8,
                            'height': 6, 'fps': {'numerator': 30000, 'denominator': 1001},
                            'frames': self.frames}
                self.assertEqual(source, expected)
                for profile in ('h264-mp4', 'vp9-webm'):
                    with self.subTest(profile=profile):
                        request = video.make_request(source, profile)
                        self.assertEqual(request['source'], expected)
                        self.assertEqual(request['profile'], profile)
                        self.assertEqual(request['audio'], {'policy': 'forbidden'})
                        self.assertEqual(source, expected)
                self.assertEqual(manifest, original_manifest)
                self.assertEqual({name: (self.root / name).read_bytes() for name in self.names},
                                 original_files)

    def test_stale_digest_on_equal_sized_replacement(self):
        old = (self.root / self.names[1]).read_bytes()
        self.write_image(self.names[1], (8, 6), (170, 50, 120))
        replacement = (self.root / self.names[1]).read_bytes()
        self.assertEqual(len(old), len(replacement))
        self.assertNotEqual(hashlib.sha256(old).digest(), hashlib.sha256(replacement).digest())
        with self.assertRaisesRegex(ValueError, 'inventory differs from actual bytes/order'):
            video.source_from_blender_manifest(self.root, self.manifest)

    def test_wrong_byte_count(self):
        self.manifest['frames'][1]['bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'inventory differs from actual bytes/order'):
            video.source_from_blender_manifest(self.root, self.manifest)

    def test_reordered_records_with_old_indices(self):
        self.manifest['frames'][0], self.manifest['frames'][1] = (
            self.manifest['frames'][1], self.manifest['frames'][0])
        with self.assertRaisesRegex(ValueError, 'inventory differs from actual bytes/order'):
            video.source_from_blender_manifest(self.root, self.manifest)

    def test_changed_raster_size_even_with_updated_record(self):
        self.write_image(self.names[1], (10, 6), (10, 220, 30))
        self.manifest['frames'][1] = self.record(1, self.names[1])
        with self.assertRaisesRegex(ValueError, 'frame dimensions differ'):
            video.source_from_blender_manifest(self.root, self.manifest)


if __name__ == '__main__':
    unittest.main()
