"""Native low-poly crown mesh contracts and GLB export coverage."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from botany_tree import grow_tree, Segment
from botany_crown import build_crown
from rig_gltf import export_geometry, read_gltf
from rig_models import Geometry, Mesh


class BotanicalCrownTests(unittest.TestCase):
    def tree(self):
        return grow_tree(seed=7, depth=1, branching=3, segment_budget=4,
                         length=1.0, radius=.1, length_scale=.7,
                         variation=0, branch_angle=.72)

    def crown(self, segments=None, **changes):
        args = dict(segments=self.tree() if segments is None else segments,
                    leaf_length=.4, leaf_width=.16, leaves_per_twig=3,
                    phyllotaxis='alternate', twig_angle_deg=37)
        args.update(changes)
        return build_crown(**args)

    def test_forked_tree_is_repeatable_indexed_and_uv_aligned(self):
        a = self.crown()
        b = self.crown()
        self.assertEqual(a, b)
        self.assertEqual(a.leaf_count, 9)
        self.assertEqual(len(a.vertices), len(a.uvs))
        self.assertEqual(len(a.vertices), len(a.normals))
        self.assertTrue(a.triangles)
        self.assertTrue(all(0 <= index < len(a.vertices)
                            for face in a.triangles for index in face))
        self.assertTrue(all(math.isfinite(v) for p in a.vertices for v in p))
        self.assertTrue(all(math.isfinite(v) for uv in a.uvs for v in uv))
        # Leaf UVs run base to tip along V, and span the texture along U.
        for start in range(0, len(a.uvs), len(a.uvs) // a.leaf_count):
            uv = a.uvs[start:start + len(a.uvs) // a.leaf_count]
            self.assertAlmostEqual(min(v for _, v in uv), 0.0)
            self.assertAlmostEqual(max(v for _, v in uv), 1.0)
            self.assertAlmostEqual(min(u for u, _ in uv), 0.0)
            self.assertAlmostEqual(max(u for u, _ in uv), 1.0)

    def test_oblique_terminal_frame_and_outward_normals(self):
        tree = self.tree()
        oblique = tree[-1]
        self.assertGreater(abs(oblique.frame[2][0]), .1)
        mesh = self.crown(tree, leaves_per_twig=4)
        center = tuple(sum(p[i] for p in mesh.vertices) / len(mesh.vertices) for i in range(3))
        scores = []
        for p, n in zip(mesh.vertices, mesh.normals):
            radial = tuple(p[i] - center[i] for i in range(3))
            scores.append(sum(radial[i] * n[i] for i in range(3)))
        self.assertGreater(sum(scores) / len(scores), 0.0)
        self.assertTrue(all(abs(math.sqrt(sum(x*x for x in n)) - 1) < 1e-6
                            for n in mesh.normals))

    def test_nodes_are_spaced_and_zero_angle_starts_forward(self):
        upright = Segment(None, (0, 0, 0), (0, 1, 0), .1,
                          ((-1, 0, 0), (0, 0, 1), (0, 1, 0)))
        mesh = self.crown((upright,), leaves_per_twig=2, twig_angle_deg=90)
        first_base = tuple(sum(mesh.vertices[i][axis] for i in (0, 1)) / 2 for axis in range(3))
        second_base = tuple(sum(mesh.vertices[i][axis] for i in (4, 5)) / 2 for axis in range(3))
        self.assertAlmostEqual(first_base[1], 1/3)
        self.assertAlmostEqual(second_base[1], 2/3)
        first_tip = tuple(sum(mesh.vertices[i][axis] for i in (2, 3)) / 2 for axis in range(3))
        self.assertAlmostEqual(first_tip[0] - first_base[0], 0.0, places=6)
        self.assertAlmostEqual(first_tip[2] - first_base[2], .4, places=6)

    def test_opposite_leaves_share_a_node_and_face_away(self):
        upright = Segment(None, (0, 0, 0), (0, 1, 0), .1,
                          ((-1, 0, 0), (0, 0, 1), (0, 1, 0)))
        mesh = self.crown((upright,), leaves_per_twig=2,
                          phyllotaxis='opposite', twig_angle_deg=90)
        centers = [tuple(sum(mesh.vertices[start + i][axis] for i in (0, 1)) / 2
                         for axis in range(3)) for start in (0, 4)]
        tips = [tuple(sum(mesh.vertices[start + i][axis] for i in (2, 3)) / 2
                      for axis in range(3)) for start in (0, 4)]
        self.assertEqual(centers[0], centers[1])
        vectors = [tuple(tips[n][axis] - centers[n][axis] for axis in range(3))
                   for n in range(2)]
        self.assertAlmostEqual(sum(a*b for a, b in zip(*vectors)), -.16, places=6)

    def test_fibonacci_opposite_whorled_and_cross_spray_are_bounded(self):
        for kwargs in (dict(phyllotaxis='fibonacci'),
                       dict(phyllotaxis='opposite'),
                       dict(phyllotaxis='whorled', whorl_size=4),
                       dict(mode='spray')):
            with self.subTest(kwargs=kwargs):
                result = self.crown(**kwargs)
                self.assertGreater(result.leaf_count, 0)
                self.assertEqual(len(result.vertices), len(result.uvs))

    def test_leaf_budget_thins_crown_deterministically(self):
        a = self.crown(max_leaves=2)
        b = self.crown(max_leaves=2)
        self.assertEqual(a, b)
        self.assertEqual(a.leaf_count, 2)

    def test_degenerate_and_budget_inputs_rejected(self):
        self.assertEqual(self.crown(segments=()).leaf_count, 0)
        invalid = [dict(leaf_length=0), dict(leaf_width=float('nan')),
                   dict(leaves_per_twig=-1), dict(phyllotaxis='unknown'),
                   dict(mode='unknown'),
                   dict(max_vertices=1), dict(max_triangles=1)]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.crown(**changes)
        broken = Segment(None, (0, 0, 0), (0, 0, 0), .1,
                         ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        with self.assertRaises(ValueError):
            self.crown(segments=(broken,))

    def test_exported_glb_decodes_positions_and_uvs(self):
        crown = self.crown(leaves_per_twig=2)
        geometry = Geometry([Mesh('crown', np.asarray(crown.vertices, dtype=np.float32),
                                  np.asarray(crown.triangles, dtype=np.uint32),
                                  attributes={'NORMAL': np.asarray(crown.normals, dtype=np.float32),
                                              'TEXCOORD_0': np.asarray(crown.uvs, dtype=np.float32)})],
                            materials=[{'name': 'foliage'}])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'crown.glb'
            export_geometry(geometry, path)
            document = read_gltf(path)
            primitive = document.json['meshes'][0]['primitives'][0]
            positions = document.accessor(primitive['attributes']['POSITION'])
            uvs = document.accessor(primitive['attributes']['TEXCOORD_0'])
            self.assertEqual(positions.shape, (len(crown.vertices), 3))
            self.assertEqual(uvs.shape, (len(crown.uvs), 2))
            np.testing.assert_allclose(positions, crown.vertices, atol=1e-6)
            np.testing.assert_allclose(uvs, crown.uvs, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
