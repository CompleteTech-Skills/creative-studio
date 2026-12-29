"""Offline acceptance of the M4 thread-to-DXF slice interface."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_dxf_slice import dxf_text, slice_geometry
from opencad_manifold import solid_measure_report
from opencad_threads import external_thread
from rig_models import Geometry


def read_dxf(text):
    """Read the units and LWPOLYLINE fields emitted by the ASCII writer."""
    lines = text.splitlines()
    if len(lines) % 2:
        raise ValueError('incomplete DXF record')
    records = [(int(lines[i]), lines[i + 1]) for i in range(0, len(lines), 2)]
    units = records[records.index((9, '$INSUNITS')) + 1]
    entities = []
    active = False
    for code, value in records:
        if code == 0:
            if value == 'LWPOLYLINE':
                entities.append([])
            active = value == 'LWPOLYLINE'
        elif active:
            entities[-1].append((code, value))
    return units, entities


def area(ring):
    return abs(sum(x * v - u * y for (x, y), (u, v) in
                   zip(ring, ring[1:] + ring[:1]))) / 2


class SheetmetalAcceptanceTests(unittest.TestCase):
    def test_m4_thread_slices_and_dxf_are_repeatable(self):
        pitch_mm, length_mm, resolution = 0.7, 4.2, 32
        heights = (0.001003, 0.001003 + pitch_mm / 1000)
        outputs = []
        meshes = []
        for _ in range(2):
            mesh = external_thread(4, pitch_mm, length_mm, resolution=resolution)
            meshes.append(mesh)
            solid = solid_measure_report(mesh)
            self.assertEqual(len(solid['components']), 1)
            self.assertEqual(solid['components'][0]['unavailable_reasons'], [])
            self.assertEqual(solid['components'][0]['euler_characteristic'], 2)
            self.assertGreater(solid['signed_volume_m3'], 0)
            self.assertFalse(solid['nonmanifold_vertices'])
            for key in ('boundary_edges', 'nonmanifold_edges', 'inconsistent_edges',
                        'degenerate_faces', 'duplicate_faces'):
                self.assertFalse(solid['topology'][key], key)
            self.assertEqual(mesh.positions[:, 1].min(), 0)
            self.assertAlmostEqual(mesh.positions[:, 1].max(), length_mm / 1000)
            geometry = Geometry([mesh])
            rings = []
            texts = []
            for height in heights:
                self.assertGreater(height, 0)
                self.assertLess(height, length_mm / 1000)
                loops = slice_geometry(geometry, height)
                self.assertEqual(len(loops), 1)
                ring = loops[0]
                self.assertGreaterEqual(len(ring), 3)
                self.assertEqual(len(ring), len(set(ring)))
                self.assertGreater(area(ring), 0)
                text = dxf_text(loops)
                units, entities = read_dxf(text)
                self.assertEqual(units, (70, '6'))  # DXF INSUNITS: metres
                self.assertEqual(len(entities), 1)
                entity = entities[0]
                self.assertEqual(int(next(v for c, v in entity if c == 90)), len(ring))
                self.assertEqual(int(next(v for c, v in entity if c == 70)) & 1, 1)
                xs = [float(v) for c, v in entity if c == 10]
                ys = [float(v) for c, v in entity if c == 20]
                self.assertEqual(len(xs), len(ring))
                self.assertEqual(len(ys), len(ring))
                self.assertEqual(list(zip(xs, ys)), ring)
                rings.append(ring)
                texts.append(text)
            # Chordal sampling permits radial error of one angular step's sagitta.
            tolerance = 0.002 * (1 - math.cos(math.pi / resolution))
            radii = [[math.hypot(x, y) for x, y in ring] for ring in rings]
            root = (2 - math.sqrt(3) * pitch_mm * 5 / 16) / 1000
            for values in radii:
                self.assertAlmostEqual(max(values), 0.002, delta=tolerance)
                self.assertAlmostEqual(min(values), root, delta=tolerance)
            for measure in (min, max):
                self.assertAlmostEqual(measure(radii[0]), measure(radii[1]), delta=tolerance)
            self.assertAlmostEqual(area(rings[0]), area(rings[1]),
                                   delta=2 * math.pi * 0.002 * tolerance)
            outputs.append((rings, texts))
        np.testing.assert_array_equal(meshes[0].positions, meshes[1].positions)
        np.testing.assert_array_equal(meshes[0].triangles, meshes[1].triangles)
        self.assertEqual(outputs[0], outputs[1])


if __name__ == '__main__':
    unittest.main()
