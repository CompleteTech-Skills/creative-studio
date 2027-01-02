"""Bounded PNG silhouette extrusion with retained source evidence."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_silhouette import silhouette_to_mesh
from model3d_interchange import export_mesh
from rig_import import load_character_model


def png_mask(rows):
    """Encode rows of 0/255 alpha values as a small RGBA PNG."""
    h, w = len(rows), len(rows[0])
    image = Image.new('RGBA', (w, h), (240, 20, 30, 0))
    image.putalpha(Image.frombytes('L', (w, h), bytes(v for row in rows for v in row)))
    import io
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def signed_volume(mesh):
    p = mesh.positions
    return sum(np.dot(p[a], np.cross(p[b], p[c])) for a, b, c in mesh.triangles) / 6


def assert_closed_winding(test, mesh):
    directed = Counter((int(a), int(b)) for face in mesh.triangles
                       for a, b in zip(face, list(face[1:]) + [face[0]]))
    test.assertTrue(directed)
    for (a, b), count in directed.items():
        test.assertEqual(count, 1)
        test.assertEqual(directed[(b, a)], 1)


def cap_covers(mesh, point, z):
    """Return whether any cap triangle contains a projected point."""
    p = mesh.positions
    x, y = point
    for face in mesh.triangles:
        tri = p[face]
        if not np.allclose(tri[:, 2], z):
            continue
        a, b, c = tri[:, :2]
        cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
        area = cross(b - a, c - a)
        if area == 0:
            continue
        weights = (cross(b - (x, y), c - (x, y)) / area,
                   cross(c - (x, y), a - (x, y)) / area,
                   cross(a - (x, y), b - (x, y)) / area)
        if min(weights) >= -1e-9:
            return True
    return False


class SilhouetteExtrusionTests(unittest.TestCase):
    def test_asymmetric_ring_roundtrips_as_open_through_hole(self):
        # The 7x6 outline has an asymmetric upper-right step and a 2x2 void.
        rows = [
            [0, 255, 255, 255, 255, 255, 255, 0],
            [0, 255, 255, 255, 255, 255, 255, 255],
            [0, 255, 255, 0, 0, 255, 255, 255],
            [0, 255, 255, 0, 0, 255, 255, 255],
            [0, 255, 255, 255, 255, 255, 255, 255],
            [0, 255, 255, 255, 255, 255, 255, 0],
        ]
        source = png_mask(rows)
        result = silhouette_to_mesh(source, mask_channel='alpha', meters_per_pixel=.01, thickness_m=.04)
        self.assertEqual(result['source']['bytes'], source)
        self.assertEqual(result['source']['sha256'], hashlib.sha256(source).hexdigest())
        self.assertEqual(result['source']['byte_count'], len(source))
        self.assertIn('measured', str(result['attribution']).lower())
        self.assertIn('inferred', str(result['attribution']).lower())

        geometry = result['geometry']
        mesh = geometry.meshes[0]
        self.assertAlmostEqual(np.ptp(mesh.positions[:, 0]), .07)
        self.assertAlmostEqual(np.ptp(mesh.positions[:, 1]), .06)
        self.assertAlmostEqual(np.ptp(mesh.positions[:, 2]), .04)
        # 36 foreground pixels: expected volume is pixel area times thickness.
        self.assertAlmostEqual(signed_volume(mesh), 36 * .01**2 * .04, places=10)
        # The missing central pixels remain a real through opening in both caps.
        self.assertFalse(cap_covers(mesh, (.035, -.025), 0))
        self.assertFalse(cap_covers(mesh, (.035, -.025), .04))
        assert_closed_winding(self, mesh)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'asset'
            export_mesh(geometry, destination)
            reopened = load_character_model(destination / 'model.glb').geometry.meshes[0]
        self.assertAlmostEqual(signed_volume(reopened), 36 * .01**2 * .04, places=9)
        self.assertAlmostEqual(np.ptp(reopened.positions[:, 0]), .07)
        self.assertAlmostEqual(np.ptp(reopened.positions[:, 1]), .06)
        self.assertAlmostEqual(np.ptp(reopened.positions[:, 2]), .04)
        self.assertGreater(signed_volume(reopened), 0)
        self.assertEqual(len(reopened.triangles), len(mesh.triangles))
        self.assertFalse(cap_covers(reopened, (.035, -.025), 0))
        self.assertFalse(cap_covers(reopened, (.035, -.025), .04))
        assert_closed_winding(self, reopened)

    def test_empty_and_invalid_scale_rejected(self):
        empty = png_mask([[0, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, 'empty|no foreground|outline'):
            silhouette_to_mesh(empty, mask_channel='alpha', meters_per_pixel=.01, thickness_m=.02)
        source = png_mask([[255]])
        for scale in (0, -1, float('nan'), float('inf'), True, '0.1'):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                silhouette_to_mesh(source, mask_channel='alpha', meters_per_pixel=scale, thickness_m=.02)
        for depth in (0, -1, float('nan'), True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                silhouette_to_mesh(source, mask_channel='alpha', meters_per_pixel=.01, thickness_m=depth)

    def test_bad_bytes_channel_and_work_limit_rejected(self):
        for data, channel in ((b'not png', 'alpha'), (png_mask([[255]]), 'rgb')):
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                silhouette_to_mesh(data, mask_channel=channel, meters_per_pixel=.01, thickness_m=.02)
        # Trace work is bounded even when a mask is technically below pixel cap.
        huge = png_mask([[255] * 1100 for _ in range(1100)])
        with self.assertRaisesRegex(ValueError, 'limit|work|pixel'):
            silhouette_to_mesh(huge, mask_channel='alpha', meters_per_pixel=.01, thickness_m=.02)


if __name__ == '__main__':
    unittest.main()
