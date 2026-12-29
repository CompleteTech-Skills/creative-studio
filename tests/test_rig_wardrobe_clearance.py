"""Clearance of fitted geometry against a closed, outward-oriented torso."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
from wardrobe_clearance import correct_clearance


def torso():
    vertices = np.array([[-.2,-.3,-.1],[.2,-.3,-.1],[.2,.3,-.1],[-.2,.3,-.1],
                         [-.2,-.3,.1],[.2,-.3,.1],[.2,.3,.1],[-.2,.3,.1]])
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return Geometry([Mesh('torso', vertices, faces)])


def combined_body(first, second):
    positions = np.vstack((first.positions, second.positions))
    faces = np.vstack((first.triangles, second.triangles + len(first.positions)))
    return Geometry([Mesh('combined', positions, faces)])


def vest():
    # A front panel, with one embedded vertex, a near neighbor and a distant bevel.
    vertices = np.array([[0,0,.08],[.08,0,.13],[.16,0,.22],
                         [0,.12,.08],[.08,.12,.13],[.16,.12,.22]])
    faces = np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]])
    return Geometry([Mesh('vest', vertices, faces)])


class ClearanceTests(unittest.TestCase):
    def test_overlapping_bodies_surface_does_not_hide_penetration(self):
        first = torso().meshes[0]
        first.positions = first.positions * [5, 10/3, 10]
        second = deepcopy(first)
        second.id = 'second'
        second.positions += [1, 0, 0]
        for body in (Geometry([first, second]), combined_body(first, second)):
            with self.subTest(meshes=len(body.meshes)):
                self.check_overlap(body, first, second)

    def check_overlap(self, body, first, second):
        point = np.array([[0., 0., 0.]])
        item = Geometry([Mesh('item', point, np.empty((0, 3), dtype=int))])

        _, report = correct_clearance(item, body, 0, max_iterations=0)
        self.assertEqual(len(report['unresolved']), 1)
        self.assertAlmostEqual(report['unresolved'][0]['clearance_m'], -1)

        result, report = correct_clearance(item, body, 0)
        self.assertEqual(report['unresolved'], [])
        # The corrected point must lie outside both boxes.
        p = result.meshes[0].positions[0]
        for mesh in (first, second):
            low, high = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
            self.assertTrue(np.any(p <= low) or np.any(p >= high))

    def test_inward_component_cannot_hide_in_larger_body(self):
        outer = torso().meshes[0]
        inner = torso().meshes[0]
        inner.positions *= .5
        inner.triangles = inner.triangles[:, ::-1]
        with self.assertRaisesRegex(ValueError, 'outward orientation'):
            correct_clearance(vest(), combined_body(outer, inner), 0)

    def test_clear_vertex_beyond_thin_triangle(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.],
                             [1., 1e-9, 0.], [0., 0., -1.]])
        faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
        body = Geometry([Mesh('body', vertices, faces)])
        point = np.array([[2., 0., .001]])
        item = Geometry([Mesh('item', point.copy(), np.empty((0, 3), dtype=int))])
        with np.errstate(invalid='raise', divide='raise'):
            result, report = correct_clearance(item, body, .02)
        np.testing.assert_array_equal(result.meshes[0].positions, point)
        self.assertEqual(report['unresolved'], [])

    def test_tight_vest_and_distant_bevel(self):
        item = vest(); before = deepcopy(item)
        result, report = correct_clearance(item, torso(), .02)
        points = result.meshes[0].positions
        self.assertGreaterEqual(points[:, 2].min(), .1 + .02 - 1e-4)
        np.testing.assert_array_equal(points[[2,5]], before.meshes[0].positions[[2,5]])
        np.testing.assert_array_equal(result.meshes[0].triangles, before.meshes[0].triangles)
        np.testing.assert_array_equal(item.meshes[0].positions, before.meshes[0].positions)
        self.assertGreater(points[1,2], before.meshes[0].positions[1,2])
        self.assertEqual(report['unresolved'], [])

    def test_clean_stability_and_padding_validation(self):
        item = vest(); item.meshes[0].positions[:,2] += .2
        result, report = correct_clearance(item, torso(), .02)
        np.testing.assert_array_equal(result.meshes[0].positions, item.meshes[0].positions)
        self.assertEqual(report['unresolved'], [])
        for padding in (-1, float('nan'), float('inf'), True, '0.1'):
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                correct_clearance(item, torso(), padding)

    def test_unresolved_and_invalid_surface(self):
        _, report = correct_clearance(vest(), torso(), .02, max_iterations=0)
        self.assertTrue(report['unresolved'])
        body = torso(); body.meshes[0].triangles = body.meshes[0].triangles[:-1]
        with self.assertRaises(ValueError):
            correct_clearance(vest(), body, .02)

if __name__ == '__main__':
    unittest.main()
