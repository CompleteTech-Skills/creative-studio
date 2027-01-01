"""Bounded surface crossing diagnostics for real rig pose geometry."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from rig_models import Geometry, RigAsset, SkinWeights
from rig_surface_crossings import analyze_surface_crossings
from rig_test_helpers import fixture
from rig_math import axis_angle
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone, skeleton_from_heads
from rig_skinning import evaluate_deformation
from rig_validation import test_motion_ranges


def mesh(identifier, positions, triangles):
    return Mesh(identifier, np.asarray(positions, dtype=float),
                np.asarray(triangles, dtype=np.int64))


class RigSurfaceCrossingsTests(unittest.TestCase):
    def test_proper_crossing_shared_edge_and_overlapping_bounds(self):
        crossing = mesh('crossing', [
            [-1, -1, 0], [1, -1, 0], [0, 1, 0],
            [0, -.5, -1], [0, -.5, 1], [0, .5, 0],
        ], [[0, 1, 2], [3, 4, 5]])
        result = analyze_surface_crossings([crossing], {'crossing': crossing.positions})
        self.assertEqual(result['posed']['count'], 1)
        self.assertEqual(result['posed']['examples'][0]['faces'], [0, 1])
        self.assertEqual(result['posed']['examples'][0]['mesh'], 'crossing')
        self.assertIn('pose', result['posed']['examples'][0])

        neighbors = mesh('neighbors', [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        ], [[0, 1, 2], [0, 2, 3]])
        adjacent = analyze_surface_crossings([neighbors], {'neighbors': neighbors.positions})
        self.assertEqual(adjacent['posed']['count'], 0)

        # Bounds overlap, but these triangle interiors are disjoint.
        boxes = mesh('boxes', [
            [0, 0, 0], [2, 0, 0], [0, 2, 0],
            [1.5, 1.5, -.5], [1.5, 1.5, .5], [2, 2, 0],
        ], [[0, 1, 2], [3, 4, 5]])
        separated = analyze_surface_crossings([boxes], {'boxes': boxes.positions})
        self.assertEqual(separated['posed']['count'], 0)

    def test_rest_crossing_is_separated_from_pose_introduced_crossing(self):
        value = mesh('two-surfaces', [
            [-1, -1, 0], [1, -1, 0], [0, 1, 0],
            [0, -.5, -1], [0, -.5, 1], [0, .5, 0],
            [3, 0, 0], [4, 0, 0], [3, 1, 0],
            [5.5, .2, -1], [5.5, .2, 1], [6, .8, 0],
        ], [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
        posed = value.positions.copy()
        posed[9:] += np.array([-2, 0, 0])
        result = analyze_surface_crossings([value], {'two-surfaces': posed},
                                           rest_positions={'two-surfaces': value.positions})
        self.assertEqual(result['rest']['count'], 1)
        self.assertEqual(result['posed']['count'], 2)
        self.assertEqual(result['introduced']['count'], 1)
        self.assertEqual(result['introduced']['examples'][0]['faces'], [2, 3])

    def test_weighted_strip_crosses_after_bone_rotation(self):
        # One fixed horizontal triangle and one vertical triangle skinned to
        # the rotating joint. The rest surfaces are separated; rotating the
        # latter 90 degrees sweeps it through the fixed face.
        positions = np.asarray([
            [-2.8, 1.3, 0], [-1.2, 1.3, 0], [-2, 2.7, 0],
            [2, 1, -1], [2, 3, -1], [2, 2, 1],
        ], dtype=float)
        strip = mesh('weighted-strip', positions, [[0, 1, 2], [3, 4, 5]])
        geometry = Geometry([strip])
        skeleton = skeleton_from_heads([
            dict(id='root', role='root', parent=None, head=[0, -1, 0], tail=[0, 0, 0], deform=True),
            dict(id='hinge', role='hinge', parent='root', head=[0, 0, 0], tail=[0, 1, 0], deform=True),
        ], source='procedural-fixture', reference='Surface crossing test strip', confidence=1.)
        world = evaluate_fk(skeleton)
        skin = SkinWeights('weighted-strip', ['root', 'hinge'],
                           np.asarray([[0], [0], [0], [1], [1], [1]], dtype=np.uint16),
                           np.ones((6, 1), dtype=float),
                           np.asarray([np.linalg.inv(world['root']), np.linalg.inv(world['hinge'])]))
        rig = RigAsset({'skeleton': skeleton}, geometry, {'weighted-strip': skin})
        pose = rotate_bone(skeleton, neutral_pose(skeleton), 'hinge', axis_angle([0, 0, 1], np.pi / 2))
        deformed = evaluate_deformation(rig, pose)['weighted-strip']['positions']
        rest = analyze_surface_crossings([strip], {'weighted-strip': positions},
                                         rest_positions={'weighted-strip': positions})
        rotated = analyze_surface_crossings([strip], {'weighted-strip': deformed},
                                            rest_positions={'weighted-strip': positions})
        self.assertEqual(rest['rest']['count'], 0)
        self.assertEqual(rotated['rest']['count'], 0)
        self.assertEqual(rotated['posed']['count'], 1)
        self.assertEqual(rotated['introduced']['count'], 1)

    def test_ambiguous_geometry_and_exhausted_pair_budget_are_incomplete(self):
        ambiguous = mesh('ambiguous', [
            [0, 0, 0], [1, 0, 0], [0, 1, 0],
            [0, 0, 0], [1, 0, 0], [0, 1, 0],
            [2, 0, 0], [2, 0, 0], [2, 0, 0],
        ], [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        partial = analyze_surface_crossings([ambiguous], {'ambiguous': ambiguous.positions})
        self.assertFalse(partial['coverage']['complete'])
        self.assertGreater(partial['coverage']['ambiguous_pairs'], 0)
        self.assertEqual(partial['coverage']['degenerate_faces'], 1)

        many = mesh('many', [
            [-1, -1, 0], [1, -1, 0], [0, 1, 0],
            [0, -.5, -1], [0, -.5, 1], [0, .5, 0],
            [3, 0, 0], [4, 0, 0], [3, 1, 0],
            [3.5, .2, -1], [3.5, .2, 1], [4, .8, 0],
        ], [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
        stopped = analyze_surface_crossings([many], {'many': many.positions}, max_pair_tests=1)
        self.assertFalse(stopped['coverage']['complete'])
        self.assertTrue(stopped['coverage']['budget_exhausted'])

    def test_examples_are_capped_and_diagnostic_is_opt_in(self):
        positions = []
        faces = []
        for offset in (0., 3., 6.):
            start = len(positions)
            positions.extend([[-1 + offset, -1, 0], [1 + offset, -1, 0], [offset, 1, 0],
                              [offset, -.5, -1], [offset, -.5, 1], [offset, .5, 0]])
            faces.extend([[start, start + 1, start + 2], [start + 3, start + 4, start + 5]])
        capped_mesh = mesh('capped', positions, faces)
        capped = analyze_surface_crossings([capped_mesh], {'capped': capped_mesh.positions}, example_limit=1)
        self.assertEqual(capped['posed']['count'], 3)
        self.assertEqual(len(capped['posed']['examples']), 1)
        self.assertEqual(capped['posed']['examples_omitted'], 2)

        with tempfile.TemporaryDirectory() as directory:
            rig = fixture(directory)
            default = test_motion_ranges(rig)
            # Default shape/status remains the established unavailable report.
            self.assertEqual(default['report']['checks'][-1]['name'], 'surface-intersections')
            self.assertEqual(default['report']['checks'][-1]['status'], 'unavailable')
            rig.manifest['controllers']['constraints'] = [dict(
                schema_version=1, id='fold-range', bone='b1', type='hinge',
                axis=[0, 0, 1], minimum=-.8, maximum=.8)]
            enabled = test_motion_ranges(rig, surface_crossings=True)
            self.assertNotEqual(enabled['report']['checks'][-1]['status'], 'unavailable')
            self.assertIn('surface_crossings', enabled)
            self.assertEqual(len(enabled['surface_crossings']['poses']), 2)


if __name__ == '__main__':
    unittest.main()
