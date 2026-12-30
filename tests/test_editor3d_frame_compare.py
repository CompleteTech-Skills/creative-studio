"""Offline Editor3D preview and production frame comparison contracts."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from editor3d_frame_compare import compare_frames
from render3d_contracts import Render3DError


class EditorFrameCompareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.preview_path = self.root / 'preview.png'
        self.production_path = self.root / 'production.png'
        self.output_path = self.root / 'labeled.png'
        self.heatmap_path = self.root / 'difference.png'
        self.base = np.zeros((3, 4, 4), dtype=np.uint8)
        self.base[:, :, 0] = 80
        self.base[:, :, 1] = 20
        self.base[:, :, 2] = 10
        self.base[:, :, 3] = 255
        self.base[0, 0] = [200, 100, 50, 0]  # hidden RGB is still part of RGBA comparison
        self.preview = self.base.copy()
        self.production = self.base.copy()
        self.write_images()
        self.preview_metadata = self.metadata(self.preview_path)
        self.production_metadata = self.metadata(self.production_path)

    def metadata(self, path):
        return {
            'revision': 'saved-r17',
            'camera': 'camera-main',
            'frame': 12,
            'resolution': [4, 3],
            'color_encoding': 'srgb',
            'alpha_convention': 'straight',
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def write_images(self):
        Image.fromarray(self.preview, 'RGBA').save(self.preview_path)
        Image.fromarray(self.production, 'RGBA').save(self.production_path)

    def compare(self, **overrides):
        arguments = dict(
            preview_path=self.preview_path,
            production_path=self.production_path,
            preview_metadata=self.preview_metadata,
            production_metadata=self.production_metadata,
            output_path=self.output_path,
            heatmap_path=self.heatmap_path,
        )
        arguments.update(overrides)
        return compare_frames(**arguments)

    def test_identical_frames_write_labeled_pair_and_zero_heatmap_preserving_sources(self):
        preview_bytes = self.preview_path.read_bytes()
        production_bytes = self.production_path.read_bytes()

        report = self.compare()

        self.assertEqual(report['status'], 'compared')
        self.assertEqual(report['max_channel_delta'], 0)
        self.assertEqual(report['different_pixels'], 0)
        with Image.open(self.output_path) as image:
            self.assertEqual(image.size, (8, 3))
            self.assertEqual(image.mode, 'RGBA')
        with Image.open(self.heatmap_path) as image:
            self.assertEqual(image.size, (4, 3))
            self.assertEqual(image.mode, 'RGB')
            self.assertEqual(np.asarray(image).max(), 0)
        self.assertEqual(self.preview_path.read_bytes(), preview_bytes)
        self.assertEqual(self.production_path.read_bytes(), production_bytes)

    def test_changed_rgba_region_and_transparent_rgb_are_visible_in_heatmap(self):
        self.production[1, 2] = [20, 220, 30, 255]
        self.production[0, 0] = [10, 100, 50, 0]
        self.write_images()
        self.production_metadata = self.metadata(self.production_path)

        report = self.compare()

        self.assertEqual(report['different_pixels'], 2)
        self.assertGreater(report['max_channel_delta'], 0)
        with Image.open(self.heatmap_path) as image:
            heat = np.asarray(image)
        self.assertGreater(int(heat[1, 2].max()), 0)
        self.assertGreater(int(heat[0, 0].max()), 0)

    def test_stale_revision_camera_and_wrong_frame_refuse_with_actionable_diagnostics(self):
        for key, value in (('revision', 'saved-r16'), ('camera', 'camera-alt'), ('frame', 13)):
            with self.subTest(key=key):
                metadata = dict(self.preview_metadata)
                metadata[key] = value
                with self.assertRaises(Render3DError) as caught:
                    self.compare(preview_metadata=metadata)
                diagnostic = caught.exception.report
                self.assertTrue(diagnostic.get('message'))
                self.assertTrue(diagnostic.get('remediation'))
                self.assertFalse(self.output_path.exists())

    def test_color_alpha_and_resolution_mismatch_refuse_without_guessing(self):
        cases = (
            ('color_encoding', 'linear'),
            ('alpha_convention', 'premultiplied'),
            ('resolution', [3, 4]),
        )
        for key, value in cases:
            with self.subTest(key=key):
                metadata = dict(self.production_metadata)
                metadata[key] = value
                with self.assertRaises(Render3DError):
                    self.compare(production_metadata=metadata)

    def test_changed_file_bytes_are_rejected_even_if_metadata_claims_original_hash(self):
        old_digest = self.production_metadata['sha256']
        self.production_path.write_bytes(self.production_path.read_bytes() + b'changed')
        self.assertEqual(self.production_metadata['sha256'], old_digest)

        with self.assertRaises(Render3DError) as caught:
            self.compare()

        self.assertIn('hash', caught.exception.report['message'].lower())
        self.assertFalse(self.output_path.exists())

    def test_invalid_dimension_and_memory_budget_refuse_before_output(self):
        metadata = dict(self.preview_metadata)
        metadata['resolution'] = [100000, 100000]
        with self.assertRaises(Render3DError):
            self.compare(preview_metadata=metadata)
        with self.assertRaises(Render3DError):
            self.compare(limits={'memory_bytes': 1})
        self.assertFalse(self.output_path.exists())
        self.assertFalse(self.heatmap_path.exists())


if __name__ == '__main__':
    unittest.main()
