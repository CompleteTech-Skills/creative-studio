"""Room extraction from the supported Scene3D environment recipe."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acoustic_scene_bridge import extract_room
from rig_errors import RigError
from rig_math import qmatrix
from scene3d_environment import plan


def recipe(**parameters):
    return dict(id='acoustic-room', version=1, seed=13, generator='rooms',
                parameters=parameters, budget=100)


class AcousticSceneBridgeTests(unittest.TestCase):
    def setUp(self):
        self.materials = {
            'oak': {'id': 'mat-oak', 'absorption': 0.18},
            'plaster': {'id': 'mat-plaster', 'absorption': 0.07},
            'tile': {'id': 'mat-tile', 'absorption': 0.03},
            'felt': {'id': 'mat-felt', 'absorption': 0.62},
            'concrete': {'id': 'mat-concrete', 'absorption': 0.04},
            'glass': {'id': 'mat-glass', 'absorption': 0.12},
        }

    def test_nonsquare_room_maps_asymmetric_assignments_to_stable_surfaces(self):
        assignments = {
            'floor': 'oak', 'ceiling': 'felt',
            'wall-x-negative': 'tile', 'wall-x-positive': 'plaster',
            'wall-z-negative': 'glass', 'wall-z-positive': 'concrete',
        }
        room = extract_room(recipe(width=8, depth=5, height=3.2, thickness=.24,
                                   rooms=1, windows=False), self.materials,
                            surface_materials=assignments)
        self.assertEqual(room['dimensions'], {'width': 7.76, 'depth': 4.76, 'height': 3.2})
        self.assertEqual(set(room['surfaces']), set(assignments))
        for surface, material in assignments.items():
            self.assertEqual(room['surfaces'][surface], self.materials[material])
        self.assertEqual(room['issues'], [])

    def test_interior_measurements_follow_generated_transformed_geometry(self):
        params = dict(width=7.4, depth=4.6, height=3.1, thickness=.2,
                      rooms=1, windows=False)
        generated = plan(recipe(**params))
        transformed = []
        for item in generated:
            rotation = item['rotation'] or [0, 0, 0, 1]
            vertices = np.asarray(item['mesh'].vertices) @ qmatrix(rotation).T
            transformed.append(vertices + np.asarray(item['position']))
        room = extract_room(recipe(**params), self.materials,
                            surface_materials={name: 'oak' for name in
                                               ('floor', 'ceiling', 'wall-x-negative',
                                                'wall-x-positive', 'wall-z-negative',
                                                'wall-z-positive')})
        # The partition meshes are emitted in their own rotated local frame. Their
        # transformed bounds must reach each interior end plane at +/- (width-t)/2.
        partitions = [v for item, v in zip(generated, transformed)
                      if '-partition-' in item['id']]
        x_ends = sorted(float(np.mean(v[:, 0])) for v in partitions)
        self.assertAlmostEqual(x_ends[0] + x_ends[1], 0, places=7)
        self.assertAlmostEqual(room['planes']['wall-x-negative'],
                               float(x_ends[0] + params['thickness'] / 2), places=7)
        self.assertAlmostEqual(room['planes']['wall-x-positive'],
                               float(x_ends[1] - params['thickness'] / 2), places=7)
        self.assertAlmostEqual(room['dimensions']['width'],
                               room['planes']['wall-x-positive'] - room['planes']['wall-x-negative'], places=7)
        negative_outer = next(vertices for item, vertices in zip(generated, transformed)
                              if item['id'].endswith('-outer-0--1'))
        positive_outer = next(vertices for item, vertices in zip(generated, transformed)
                              if item['id'].endswith('-outer-0-1'))
        floor = next(vertices for item, vertices in zip(generated, transformed)
                     if item['id'].endswith('-floor-0'))
        ceiling = next(vertices for item, vertices in zip(generated, transformed)
                       if item['id'].endswith('-ceiling-0'))
        self.assertAlmostEqual(room['planes']['wall-z-negative'], float(negative_outer[:, 2].max()), places=7)
        self.assertAlmostEqual(room['planes']['wall-z-positive'], float(positive_outer[:, 2].min()), places=7)
        self.assertAlmostEqual(room['planes']['floor'], float(floor[:, 1].max()), places=7)
        self.assertAlmostEqual(room['planes']['ceiling'], float(ceiling[:, 1].min()), places=7)
        self.assertAlmostEqual(room['dimensions']['depth'],
                               room['planes']['wall-z-positive'] - room['planes']['wall-z-negative'], places=7)
        self.assertAlmostEqual(room['dimensions']['height'],
                               room['planes']['ceiling'] - room['planes']['floor'], places=7)

    def test_missing_and_ambiguous_materials_are_reported(self):
        lookup = dict(self.materials)
        lookup['ambiguous'] = [self.materials['oak'], self.materials['tile']]
        room = extract_room(recipe(width=8, depth=5, rooms=1, windows=False), lookup,
                            surface_materials={'floor': 'not-in-lookup', 'ceiling': 'ambiguous'})
        problems = {(item['surface'], item['status']) for item in room['issues']}
        self.assertIn(('floor', 'missing'), problems)
        self.assertIn(('ceiling', 'ambiguous'), problems)

    def test_rejects_openings_and_multiple_rooms(self):
        for params in ({'rooms': 1, 'external_door': True, 'windows': False},
                       {'rooms': 1, 'windows': True}, {'rooms': 2, 'windows': False}):
            with self.subTest(params=params), self.assertRaises(RigError):
                extract_room(recipe(width=8, depth=5, **params), self.materials)


if __name__ == '__main__':
    unittest.main()
