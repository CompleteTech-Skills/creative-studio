"""Contracts and real geometry for the bounded procedural mug example."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_mug import build_mug, parse_description
from rig_gltf import export_geometry
from rig_import import load_character_model


def description(scale=1.0, material='ceramic'):
    return (f'diameter of {0.10 * scale:.6f} m; height of {0.12 * scale:.6f} m; '
            f'wall thickness of {0.004 * scale:.6f} m; base thickness of {0.006 * scale:.6f} m; '
            f'handle size of {0.07 * scale:.6f} m; material of {material}')


def section_radii(mesh, height):
    points = mesh.positions
    radii = []
    for triangle in mesh.triangles:
        corners = points[triangle]
        for first, second in ((corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[0])):
            if (first[1] - height) * (second[1] - height) <= 0 and first[1] != second[1]:
                fraction = (height - first[1]) / (second[1] - first[1])
                point = first + fraction * (second - first)
                radii.append(float(np.hypot(point[0], point[2])))
    return np.asarray(radii)


class MugDescriptionTests(unittest.TestCase):
    def test_bounded_description_seed_and_stable_parts(self):
        request = parse_description(description(), seed=37)
        self.assertEqual(request['seed'], 37)
        self.assertAlmostEqual(request['diameter'], .10)
        self.assertAlmostEqual(request['height'], .12)
        self.assertAlmostEqual(request['wall'], .004)
        self.assertAlmostEqual(request['base'], .006)
        self.assertAlmostEqual(request['handle'], .07)
        first, second = build_mug(request), build_mug(parse_description(description(), seed=37))
        self.assertEqual([m.id for m in first.meshes], ['mug-body', 'mug-handle'])
        for a, b in zip(first.meshes, second.meshes):
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.triangles, b.triangles)
        self.assertEqual([m.material for m in first.meshes], [0, 1])
        self.assertEqual([m['name'] for m in first.materials], ['ceramic', 'ceramic handle'])
        self.assertEqual(first.seed, 37)
        self.assertEqual(first.parts, ['mug-body', 'mug-handle'])
        self.assertEqual(first.parameters['material'], 'ceramic')
        for material in ('porcelain', 'steel'):
            with self.subTest(material=material):
                geometry = build_mug(parse_description(description(material=material)))
                self.assertEqual(geometry.materials[0]['name'], material)

    def test_rejects_contradictions_unknown_clauses_and_bounds(self):
        invalid = (
            'diameter of 100 mm; diameter of 110 mm',
            'diameter of 100 mm; height of 100 mm; wall thickness of 60 mm; base thickness of 5 mm; handle size of 40 mm',
            'diameter of 100 mm; height of 100 mm; wall thickness of 4 mm; base thickness of 100 mm; handle size of 40 mm',
            'diameter of 100 mm; height of 100 mm; wall thickness of 4 mm; base thickness of 5 mm; handle size of 40 mm; wood handle',
            'diameter of 100 mm; height of 100 mm; wall thickness of 4 mm; base thickness of 5 mm; handle size of 40 mm; material of titanium',
            'diameter of 100 mm; height of 100 mm; wall thickness of 4 mm; base thickness of 5 mm; handle size of 40 mm; material of wood',
        )
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_description(text)
        for seed in (True, -1, 2**32, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                parse_description(description(), seed=seed)

    def test_two_explicit_handle_attachment_locations(self):
        attachments = parse_description(description())['attachments']
        self.assertEqual(len(attachments), 2)
        self.assertEqual({point['id'] for point in attachments}, {'handle-upper', 'handle-lower'})
        self.assertNotEqual(attachments[0]['position'], attachments[1]['position'])


class MugGeometryTests(unittest.TestCase):
    def test_cavity_section_handle_clearance_and_attachments_at_sizes(self):
        for scale in (.7, 1., 1.6):
            with self.subTest(scale=scale):
                request = parse_description(description(scale), seed=19)
                geometry = build_mug(request, segments=32)
                body, handle = geometry.meshes
                y = body.positions[:, 1]
                radial = np.hypot(body.positions[:, 0], body.positions[:, 2])
                self.assertEqual([mesh.id for mesh in geometry.meshes], ['mug-body', 'mug-handle'])
                # Intersect mesh triangles with a horizontal plane through the cavity.
                radii = section_radii(body, .06 * scale)
                self.assertTrue(np.any(np.isclose(radii, .046 * scale, atol=1e-8)))
                self.assertTrue(np.any(np.isclose(radii, .05 * scale, atol=1e-8)))
                self.assertLess(float(radii.min()), .047 * scale)
                self.assertGreater(float(radii.max()), .049 * scale)
                self.assertAlmostEqual(float(y.min()), 0., places=6)
                self.assertAlmostEqual(float(y.max()), .12 * scale, places=6)
                # A sample in the loop's interior remains clear of the handle tube.
                tube = max(min(request['wall'] * .35, request['handle'] * .12), .0005)
                inside = np.array([request['diameter'] / 2 + request['handle'] / 2, 0., 0.])
                nearest_handle_vertex = np.linalg.norm(handle.positions - inside, axis=1).min()
                self.assertGreater(float(nearest_handle_vertex), request['handle'] * .25)
                self.assertGreater(float(handle.positions[:, 0].max()), request['diameter'] / 2 + request['handle'] * .8)
                self.assertTrue(np.isfinite(handle.positions).all())
                self.assertEqual(len(request['attachments']), 2)
                for location in request['attachments']:
                    position = np.asarray(location['position'])
                    self.assertTrue(np.isfinite(position).all())
                    self.assertLess(np.linalg.norm(position[[0, 2]]), request['diameter'] / 2)
                    self.assertLessEqual(np.linalg.norm(handle.positions - position, axis=1).min(), tube * 1.1)
                self.assertEqual([mesh.material for mesh in geometry.meshes], [0, 1])

    def test_glb_bytes_reopen_with_names_materials_and_extent(self):
        geometry = build_mug(parse_description(description(), seed=5), segments=24)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'mug.glb'
            export_geometry(geometry, path)
            payload = path.read_bytes()
            reopened_path = Path(temporary) / 'independent-reopen.glb'
            reopened_path.write_bytes(payload)
            reopened = load_character_model(reopened_path).geometry
        self.assertEqual([mesh.id for mesh in reopened.meshes], ['mug-body', 'mug-handle'])
        self.assertEqual([mesh.material for mesh in reopened.meshes], [0, 1])
        expected = np.concatenate([mesh.positions for mesh in geometry.meshes])
        actual = np.concatenate([mesh.positions for mesh in reopened.meshes])
        np.testing.assert_allclose(actual.min(axis=0), expected.min(axis=0), atol=1e-6)
        np.testing.assert_allclose(actual.max(axis=0), expected.max(axis=0), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
