"""Round trips for static and animated exploded assembly exports."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import opencad_exploded_export
from rig_gltf import read_gltf
from rig_models import Mesh


class ExplodedExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def mesh(identifier, lo, hi):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        positions = np.asarray([[x0,y0,z0], [x1,y0,z0], [x0,y1,z0],
                                [x0,y0,z1], [x1,y1,z0], [x1,y0,z1],
                                [x0,y1,z1], [x1,y1,z1]], dtype=np.float32)
        triangles = np.asarray([[0,1,4], [0,4,2], [0,2,6], [0,6,3],
                                [0,3,5], [0,5,1], [7,4,1], [7,1,5],
                                [7,5,3], [7,3,6], [7,6,2], [7,2,4]], dtype=np.uint32)
        return Mesh(identifier, positions, triangles)

    def parts(self):
        return [
            {'id': 'bracket', 'bounds': [[-2,-2,-1], [2,2,1]], 'axis': [-1,0,0]},
            {'id': 'bracket_left', 'parent': 'bracket', 'mesh': self.mesh('bracket_left', [-2,-2,-1], [0,2,1])},
            {'id': 'bracket_right', 'parent': 'bracket', 'mesh': self.mesh('bracket_right', [0,-2,-1], [2,2,1])},
            {'id': 'pin', 'mesh': self.mesh('pin', [-.35,-.35,-2], [.35,.35,2]), 'axis': [0,0,1]},
            {'id': 'collar', 'mesh': self.mesh('collar', [-1,-1,-.4], [1,1,.4])},
        ]

    def test_static_and_animated_glbs_reopen_with_matching_motion(self):
        static_path, animated_path = self.root/'static.glb', self.root/'animated.glb'
        result = opencad_exploded_export.export_exploded(self.parts(), static_path, animated_path, samples=9)
        self.assertEqual(result['offsets']['bracket_left'], result['offsets']['bracket'])
        self.assertEqual(result['offsets']['bracket_right'], result['offsets']['bracket'])
        self.assertEqual(set(result['leaders']), {'bracket','bracket_left','bracket_right','pin','collar'})
        static = read_gltf(static_path)
        animated = read_gltf(animated_path)
        self.assertEqual(len(static.json['meshes']), len(animated.json['meshes']))
        static_nodes = {node['name']: node for node in static.json['nodes']}
        for ident, offset in result['offsets'].items():
            if ident in static_nodes:
                np.testing.assert_allclose(static_nodes[ident]['translation'], offset, atol=1e-6)

        def moved_bounds(identifiers):
            points = []
            for ident in identifiers:
                node = static_nodes[ident]
                primitive = static.json['meshes'][node['mesh']]['primitives'][0]
                vertices = static.accessor(primitive['attributes']['POSITION'])
                points.extend(vertices + np.asarray(node['translation']))
            points = np.asarray(points)
            return points.min(axis=0), points.max(axis=0)

        groups = [moved_bounds(('bracket_left', 'bracket_right')),
                  moved_bounds(('pin',)), moved_bounds(('collar',))]
        for index, (low, high) in enumerate(groups):
            for other_low, other_high in groups[:index]:
                self.assertTrue(any(np.all(high[axis] < other_low[axis]) or
                                    np.all(other_high[axis] < low[axis])
                                    for axis in range(3)))
        self.assertEqual(len(animated.json['animations']), 1)
        clip = animated.json['animations'][0]
        self.assertTrue(clip['channels'])
        for channel in clip['channels']:
            sampler = clip['samplers'][channel['sampler']]
            times = animated.accessor(sampler['input']).reshape(-1)
            values = animated.accessor(sampler['output'])
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertEqual(float(times[0]), 0.0)
            self.assertEqual(float(times[-1]), 2.0)
            self.assertEqual(len(values), len(times))
            self.assertEqual(values.shape[1], 3)
            node = animated.json['nodes'][channel['target']['node']]
            expected = np.asarray(result['offsets'][node['name']], dtype=float)
            np.testing.assert_allclose(values[len(values)//2], expected, atol=1e-6)
            np.testing.assert_array_equal(values[0], np.zeros(3))
            np.testing.assert_array_equal(values[-1], np.zeros(3))
            primitive = animated.json['meshes'][node['mesh']]['primitives'][0]
            source = animated.accessor(primitive['attributes']['POSITION'])
            static_node = static_nodes[node['name']]
            static_primitive = static.json['meshes'][static_node['mesh']]['primitives'][0]
            static_vertices = static.accessor(static_primitive['attributes']['POSITION'])
            np.testing.assert_array_equal(static_vertices, source)
            np.testing.assert_allclose(static_vertices + values[len(values)//2],
                                       source + expected, atol=1e-6)
        for doc in (static, animated):
            for mesh in doc.json['meshes']:
                for primitive in mesh['primitives']:
                    vertices = doc.accessor(primitive['attributes']['POSITION'])
                    self.assertTrue(np.isfinite(vertices).all())
                    self.assertGreater(len(vertices), 0)

    def test_missing_geometry_and_existing_output_are_refused(self):
        static_path, animated_path = self.root/'static.glb', self.root/'animated.glb'
        with self.assertRaises((ValueError, KeyError)):
            opencad_exploded_export.export_exploded([{'id': 'empty'}], static_path, animated_path)
        self.assertFalse(static_path.exists())
        self.assertFalse(animated_path.exists())
        static_path.write_bytes(b'keep')
        with self.assertRaises((ValueError, FileExistsError)):
            opencad_exploded_export.export_exploded(self.parts(), static_path, animated_path)
        self.assertEqual(static_path.read_bytes(), b'keep')
        self.assertFalse(animated_path.exists())


if __name__ == '__main__':
    unittest.main()
