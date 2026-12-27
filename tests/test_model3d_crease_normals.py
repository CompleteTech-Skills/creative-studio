"""Angle-based normal splitting on real primitive, seamed and imported meshes."""
import contextlib
import copy
import io
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import model3d_topology
from model3d_interchange import export_mesh
from model3d_mesh import main
from model3d_primitives import primitive
from model3d_topology import shade_mesh, split_geometry_normals, split_normals_by_angle, topology_report
from rig_errors import RigError
from rig_import import load_character_model
from rig_models import Geometry, Mesh


def unwelded(mesh):
    """Give every face corner its own vertex, as an STL-style source does."""
    corners = mesh.triangles.reshape(-1)
    return Mesh(mesh.id, mesh.positions[corners], np.arange(len(corners)).reshape(-1, 3))


def dihedral(degrees):
    """Two unit faces hinged on the X axis with the given angle between normals."""
    turn = np.radians(degrees)
    return Mesh('hinge', np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -np.cos(turn), -np.sin(turn)]]),
                np.array([[0, 1, 2], [1, 0, 3]]))


class CreaseNormals(unittest.TestCase):
    def assertCode(self, code, operation):
        with self.assertRaises(RigError) as error:
            operation()
        self.assertEqual(error.exception.report['code'], code)

    def assertShaded(self, result, source):
        """Every triangle keeps its corners and every normal is a finite unit vector."""
        np.testing.assert_array_equal(result.positions[result.triangles], source.positions[source.triangles])
        normals = result.attributes['NORMAL']
        self.assertTrue(np.isfinite(normals).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-12)

    def test_cylinder_caps_are_flat_and_walls_stay_smooth(self):
        source = primitive('cylinder').mesh
        caps = np.ptp(source.positions[source.triangles][:, :, 1], axis=1) == 0
        # The shared vertices smear the cap: this is the defect being fixed.
        self.assertLess(np.abs(source.attributes['NORMAL'][source.triangles[caps]][:, :, 1]).min(), .95)
        result = split_normals_by_angle(source, crease_angle_deg=30.)
        self.assertShaded(result, source)
        corners = result.attributes['NORMAL'][result.triangles]
        side = np.sign(result.positions[result.triangles[caps]][:, :, 1])
        np.testing.assert_array_equal(corners[caps], np.stack((0*side, side, 0*side), axis=-1))
        np.testing.assert_allclose(corners[~caps][:, :, 1], 0, atol=1e-12)
        self.assertEqual((len(source.positions), len(result.positions)), (64, 128))

    def test_box_faces_are_flat(self):
        source = primitive('box', dict(width=2, height=3, depth=4)).mesh
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        points = result.positions[result.triangles]
        faces = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
        faces /= np.linalg.norm(faces, axis=1)[:, None]
        np.testing.assert_array_equal(result.attributes['NORMAL'][result.triangles], np.repeat(faces[:, None], 3, axis=1))
        self.assertEqual(len(result.positions), 24)

    def test_smooth_surfaces_keep_their_indexing(self):
        for kind in ('sphere', 'torus', 'plane'):
            with self.subTest(kind=kind):
                source = primitive(kind).mesh
                result = split_normals_by_angle(source, crease_angle_deg=30.)
                np.testing.assert_array_equal(result.positions, source.positions)
                np.testing.assert_array_equal(result.triangles, source.triangles)
                np.testing.assert_allclose(result.attributes['NORMAL'], source.attributes['NORMAL'], atol=1e-12)

    def test_hinge_angles_above_the_crease_split(self):
        for degrees, vertices in ((0, 4), (29.99, 4), (30, 4), (30.01, 6), (90, 6), (179, 6)):
            with self.subTest(degrees=degrees):
                source = dihedral(degrees)
                result = split_normals_by_angle(source, 30)
                self.assertShaded(result, source)
                self.assertEqual(len(result.positions), vertices)
        self.assertEqual(len(split_normals_by_angle(dihedral(179), 180).positions), 4)
        self.assertEqual(len(split_normals_by_angle(dihedral(1), 0).positions), 6)
        self.assertEqual(len(split_normals_by_angle(dihedral(0), 0).positions), 4)

    def test_faces_can_reconnect_around_a_sharp_edge_in_a_closed_fan(self):
        positions = np.array([[0., 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1]])
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        # Only edge (1, 2) exceeds 130 degrees. Each of its endpoints has
        # another incident face that links both sides of the sharp edge.
        self.assertGreater(np.degrees(np.arccos(-6 / 7)), 130)
        source = Mesh('tetrahedron', positions, triangles)
        result = split_normals_by_angle(source, 130)
        self.assertShaded(result, source)
        np.testing.assert_array_equal(result.triangles, triangles)

    def test_angle_equal_to_the_crease_survives_float32(self):
        # Neighbouring walls of twelve segments meet at exactly thirty degrees.
        source = primitive('cylinder', dict(segments=12)).mesh
        source = Mesh('walls', source.positions.astype(np.float32), source.triangles)
        self.assertEqual(len(split_normals_by_angle(source, 30).positions), 48)

    def test_unwelded_faces_become_compact(self):
        for kind, vertices in (('sphere', 482), ('cylinder', 128), ('box', 24)):
            with self.subTest(kind=kind):
                shared = primitive(kind).mesh
                source = unwelded(shared)
                result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                self.assertEqual(len(result.positions), vertices)
                expected = split_normals_by_angle(shared)
                np.testing.assert_allclose(result.attributes['NORMAL'][result.triangles],
                                           expected.attributes['NORMAL'][expected.triangles], atol=1e-12)

    def test_signed_zero_positions_still_meet(self):
        source = unwelded(dihedral(0))
        source.positions = np.where(source.positions == 0, 0., source.positions)
        source.positions[3:][source.positions[3:] == 0] = -0.
        self.assertEqual(len(split_normals_by_angle(source).positions), 4)

    def test_welding_compares_narrow_morphs_exactly(self):
        source = unwelded(dihedral(20))
        first = np.zeros((6, 3), dtype=np.float16)
        first[3:] = -0.
        second = first.copy()
        second[3, 0] = np.nextafter(np.float16(0), np.float16(1))
        source.morphs = {'first': {'POSITION': first}, 'second': {'POSITION': second}}
        result = split_normals_by_angle(source)
        self.assertEqual(len(result.positions), 5)
        self.assertEqual(result.triangles[0, 0], result.triangles[1, 1])
        self.assertNotEqual(result.triangles[0, 1], result.triangles[1, 0])
        for name, target in source.morphs.items():
            np.testing.assert_array_equal(result.morphs[name]['POSITION'][result.triangles],
                                          target['POSITION'][source.triangles])

    def test_uv_seam_shares_normals_but_not_vertices(self):
        source = unwelded(dihedral(20))
        source.attributes = dict(TEXCOORD_0=np.array([[0, 0], [1, 0], [0, 1], [.5, .5], [.2, .5], [.5, .9]]),
                                 COLOR_0=np.full((6, 4), .25))
        source.material = 3
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        self.assertEqual((len(result.positions), result.material), (6, 3))
        for name in ('TEXCOORD_0', 'COLOR_0'):
            np.testing.assert_array_equal(result.attributes[name][result.triangles], source.attributes[name][source.triangles])
        normals = result.attributes['NORMAL'][result.triangles]
        np.testing.assert_array_equal(normals[0, [0, 1]], normals[1, [1, 0]])

    def test_position_morph_values_follow_their_corners(self):
        source = primitive('box').mesh
        source = Mesh('box', source.positions, source.triangles, morph_defaults=dict(open=.5),
                      morphs=dict(open=dict(POSITION=np.arange(24.).reshape(8, 3))))
        result = split_normals_by_angle(source)
        self.assertEqual((len(result.positions), result.morph_defaults), (24, dict(open=.5)))
        np.testing.assert_array_equal(result.morphs['open']['POSITION'][result.triangles],
                                      source.morphs['open']['POSITION'][source.triangles])

    def test_degenerate_faces_have_unit_normals_and_do_not_bridge(self):
        # A zero-area sliver on the cap-to-wall edge must not smooth across it.
        source = primitive('box').mesh
        source = Mesh('box', np.concatenate((source.positions, [[9., 9., 9.]])),
                      np.concatenate((source.triangles, [[4, 5, 5], [4, 4, 4], [8, 8, 8]])))
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        self.assertEqual(len(result.positions), 25)
        np.testing.assert_array_equal(np.max(np.abs(result.attributes['NORMAL']), axis=1), 1)
        np.testing.assert_array_equal(result.attributes['NORMAL'][result.triangles[-1]], [[0, 1, 0]]*3)

        line = Mesh('line', np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]]), np.array([[0, 1, 2]]),
                    attributes=dict(NORMAL=np.array([[0., 0, 2], [0, 0, 0], [1, 0, 0]])))
        result = split_normals_by_angle(line)
        np.testing.assert_array_equal(result.attributes['NORMAL'], [[0, 0, 1], [0, 1, 0], [1, 0, 0]])

    def test_unused_vertex_is_kept(self):
        source = dihedral(90)
        source.positions = np.concatenate((source.positions, [[5., 5, 5]]))
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        self.assertEqual(topology_report(result)['isolated_vertices'], [6])

    def test_vertices_without_measurable_faces_keep_their_own_indices(self):
        source = Mesh('mixed', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0],
                                         [0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0]]),
                      np.array([[0, 1, 2], [3, 4, 5]]),
                      attributes=dict(NORMAL=np.array([[0., 0, -1]]*3 +
                                                      [[0, 0, 2], [0, 0, -3], [0, 0, 0], [5, 0, 0]])))
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        np.testing.assert_array_equal(result.triangles, source.triangles)
        np.testing.assert_array_equal(result.attributes['NORMAL'],
                                      [[0, 0, 1]]*4 + [[0, 0, -1], [0, 1, 0], [1, 0, 0]])

    def test_tiny_component_keeps_its_own_creases(self):
        box = primitive('box').mesh
        source = Mesh('two', np.concatenate((box.positions, box.positions*1e-9 + 3)),
                      np.concatenate((box.triangles, box.triangles + 8)))
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        self.assertEqual(len(result.positions), 48)

    def test_touching_closed_shells_stay_separate(self):
        box = primitive('box').mesh
        source = Mesh('two', np.concatenate((box.positions, box.positions + [1, 0, 0])),
                      np.concatenate((box.triangles, box.triangles + 8)))
        result = split_normals_by_angle(source)
        self.assertEqual(len(result.positions), 48)
        self.assertFalse(set(result.triangles[:12].flat) & set(result.triangles[12:].flat))

    def test_touching_closed_shells_with_split_indices_stay_separate(self):
        box = primitive('box').mesh
        for first, second in ((split_normals_by_angle(box), split_normals_by_angle(box)),
                              (box, split_normals_by_angle(box)), (unwelded(box), unwelded(box))):
            with self.subTest(input_vertices=(len(first.positions), len(second.positions))):
                source = Mesh('two', np.concatenate((first.positions, second.positions + [1, 0, 0])),
                              np.concatenate((first.triangles, second.triangles + len(first.positions))))
                result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                self.assertFalse(set(result.triangles[:12].flat) & set(result.triangles[12:].flat))
                if len(first.positions) == 24:
                    self.assertEqual(len(result.positions), 48)
                    np.testing.assert_array_equal(result.triangles, source.triangles)

    def test_open_seams_do_not_pair_over_an_existing_indexed_edge(self):
        hinge = dihedral(20)
        seam = unwelded(hinge)
        source = Mesh('overlap', np.concatenate((hinge.positions, seam.positions)),
                      np.concatenate((hinge.triangles, seam.triangles + len(hinge.positions))))
        # Keep only the hinge edge coincident, so it is the sole possible seam.
        source.positions[[6, 9], 0] = 0.5
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        np.testing.assert_array_equal(result.triangles, source.triangles)

    def test_nonmanifold_edge_smooths_only_its_flat_pair(self):
        # A fin stands on a flat plate; three faces share one edge.
        source = Mesh('fin', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]]),
                      np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            source.triangles = source.triangles[order]
            result = split_normals_by_angle(source)
            self.assertShaded(result, source)
            self.assertEqual(len(result.positions), 7)

    def test_skinny_valid_faces_keep_their_own_normal(self):
        for height in (1e-15, 1e-300, np.finfo(np.float64).smallest_subnormal):
            with self.subTest(height=height):
                source = Mesh('skinny', np.array([[0., 0, 0], [1, 0, 0], [1, height, 0]]), np.array([[0, 1, 2]]))
                self.assertEqual(topology_report(source)['degenerate_faces'], [])
                with np.errstate(over='raise'):
                    result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                np.testing.assert_array_equal(result.attributes['NORMAL'], [[0, 0, 1]]*3)

    def test_exact_area_survives_edge_scaling_and_weights_the_smoothed_normal(self):
        edge = np.array([3., 1.5000000000000002, 0.])
        step = np.spacing(edge[1])
        source = Mesh('skinny_hinge', np.array([[0., 0, 0], edge, edge + [0, step, 0],
                                                edge - [0, step, step / 4]]),
                      np.array([[0, 1, 2], [1, 0, 3]]))
        # Both edges of the first face round to the same vector when scaled.
        self.assertEqual(topology_report(source)['degenerate_faces'], [])
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        np.testing.assert_array_equal(result.triangles, source.triangles)
        first = np.cross(edge, [0, step, 0])
        second = np.cross(edge, [0, step, step / 4])
        expected = np.array([first + second, first + second, first, second])
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        np.testing.assert_allclose(result.attributes['NORMAL'], expected, atol=1e-12)

    def test_nearly_cancelling_fan_keeps_its_residual_in_every_face_order(self):
        triangles = np.array([[0, 1, 2], [3, 0, 1], [0, 4, 1]])
        for height in (2.**-60, np.finfo(np.float64).smallest_subnormal):
            positions = np.array([[0., 0, 0], [1, 0, 0], [0, 4, 0], [0, height, 0], [1, 4, 0]])
            for order in permutations(range(len(triangles))):
                with self.subTest(height=height, order=order):
                    source = Mesh('fan', positions, triangles[list(order)])
                    result = split_normals_by_angle(source, 180)
                    self.assertShaded(result, source)
                    np.testing.assert_array_equal(result.triangles, source.triangles)
                    np.testing.assert_array_equal(result.attributes['NORMAL'][:2], [[0, 0, 1]]*2)

    def test_nearly_cancelling_hinge_recovers_the_area_lost_in_edge_subtraction(self):
        height = 2.**-60
        positions = np.array([[0., height, 0], [1, height, 0], [0, 1, 0], [1, -1, height]])
        source = Mesh('hinge', positions, np.array([[0, 1, 2], [0, 1, 3]]))
        result = split_normals_by_angle(source, 180)
        self.assertShaded(result, source)
        # The two area vectors sum to (0, -height, -2*height).
        expected = np.tile(np.array([0, -1, -2]) / np.sqrt(5), (2, 1))
        np.testing.assert_allclose(result.attributes['NORMAL'][:2], expected, atol=1e-12)

    def test_nearly_cancelling_hinge_checks_the_direction_of_a_nonzero_sum(self):
        step, rise = 2.**-24, 2.**-42
        positions = np.array([[0., 0, 0], [3, 2, 1], [3, 2 + step, 1], [3, 2 - step, 1 + rise]])
        triangles = np.array([[0, 1, 2], [0, 1, 3]])
        # The sum clears the old zero-vector guard. Its direction is set by
        # the tiny residual, exactly rise * (2, -3, 0).
        expected = np.broadcast_to(np.array([2, -3, 0]) / np.sqrt(13), (2, 3))
        for order in (triangles, triangles[::-1]):
            with self.subTest(first_face=order[0, 2]):
                source = Mesh('hinge', positions, order)
                result = split_normals_by_angle(source, 180)
                self.assertShaded(result, source)
                np.testing.assert_array_equal(result.triangles, order)
                np.testing.assert_allclose(result.attributes['NORMAL'][:2], expected, rtol=0, atol=1e-12)

    def test_exactly_cancelling_fan_fails_even_when_rounded_sum_is_nonzero(self):
        height = 2.**-60
        positions = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, height, 0], [1, 1, 0], [1, height, 0]])
        triangles = np.array([[0, 1, 2], [0, 1, 3], [0, 4, 1], [0, 5, 1]])
        for order in permutations(range(len(triangles))):
            with self.subTest(order=order):
                source = Mesh('fan', positions, triangles[list(order)])
                self.assertCode('MODEL3D_TOPOLOGY_NORMAL', lambda: split_normals_by_angle(source, 180))

    def test_cancellation_does_not_create_a_false_crease(self):
        positions = np.array([[0., 0, 0], [3, 2, 1], [3, 2.0000000000000444, 1], [1.052, -2.739, 2.322]])
        triangles = np.array([[0, 1, 2], [1, 0, 3]])
        # The stored positions give 29.98777 degrees. The old scaled cross
        # product moved the angle to 30.02211 degrees, outside the tolerance.
        for faces in (triangles, np.concatenate((triangles, triangles[:, ::-1]))):
            with self.subTest(faces=len(faces)):
                source = Mesh('skinny_hinge', positions, faces)
                result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                self.assertEqual(result.triangles[0, 0], result.triangles[1, 1])
                self.assertEqual(result.triangles[0, 1], result.triangles[1, 0])
                np.testing.assert_allclose(result.attributes['NORMAL'][result.triangles[0, 2]],
                                           np.array([-1, 0, 3]) / np.sqrt(10), atol=1e-12)

    def test_small_direction_error_is_resolved_at_the_comparison_boundary(self):
        positions = np.array([[0., 0, 0], [3, 2, 1], [3, 2.0000001, 1], [1.052, -2.739, 2.322]])
        source = Mesh('near_threshold', positions, np.array([[0, 1, 2], [1, 0, 3]]))
        first = [-1, 0, 3]
        second = np.cross(-positions[1], positions[3])
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(first, second)), np.dot(first, second)))
        boundary = angle - model3d_topology.CREASE_TOLERANCE_DEG
        for offset, vertices in ((-5e-9, 6), (5e-9, 4)):
            with self.subTest(offset=offset):
                self.assertEqual(len(split_normals_by_angle(source, boundary + offset).positions), vertices)

    def test_overflowing_edge_subtraction_preserves_small_offsets(self):
        for angle, height, vertices in ((30, 1e-14, 4), (30.01, 1.2e-14, 6)):
            with self.subTest(angle=angle):
                rise = height * np.tan(np.radians(angle))
                positions = np.array([[-1.7e308, 0, 0], [1.7e308, 0, 0],
                                      [-1.7e308, height, rise], [1.7e308, -1, 0]])
                source = Mesh('wide_hinge', positions, np.array([[0, 1, 2], [1, 0, 3]]))
                result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                self.assertEqual(len(result.positions), vertices)

    def test_adjacent_large_integer_coordinates_still_form_a_face(self):
        origin = 2**60
        source = Mesh('integer', np.array([[origin, origin, 0], [origin + 1, origin, 0],
                                           [origin, origin + 1, 0]], dtype=np.int64),
                      np.array([[0, 1, 2]]))
        result = split_normals_by_angle(source)
        self.assertShaded(result, source)
        np.testing.assert_array_equal(result.attributes['NORMAL'], [[0, 0, 1]]*3)

    def test_faces_sharing_one_edge_pair_by_angle_not_by_order(self):
        # Stored neighbours are far apart; 0 with 20 and 180 with 200 degrees are close.
        turns = np.radians([0, 180, 20, 200])
        wings = np.stack((0*turns, np.cos(turns), np.sin(turns)), axis=1)
        source = Mesh('wings', np.concatenate(([[0., 0, 0], [1, 0, 0]], wings)),
                      np.array([[0, 1, 2 + i] for i in range(4)]))
        result = split_normals_by_angle(source, 30)
        self.assertShaded(result, source)
        self.assertEqual(len(result.positions), 8)
        shared = result.triangles[:, :2]
        np.testing.assert_array_equal(shared[0], shared[2])
        np.testing.assert_array_equal(shared[1], shared[3])
        self.assertFalse(set(shared[0]) & set(shared[1]))

    def test_coplanar_faces_meeting_at_one_vertex_keep_it_shared(self):
        xy = np.array([[0., 0], [1, 0], [0, 1], [-2, -1], [1, -3]])
        for tilt in ([0, 0], [3, 5]):
            with self.subTest(tilt=tilt):
                source = Mesh('bowtie', np.column_stack((xy, xy @ tilt)), np.array([[0, 1, 2], [0, 3, 4]]))
                result = split_normals_by_angle(source)
                self.assertShaded(result, source)
                np.testing.assert_array_equal(result.triangles, source.triangles)

    def test_distinct_near_coplanar_fans_meeting_at_one_vertex_stay_split(self):
        triangles = np.array([[0, 1, 2], [0, 3, 4]])
        for tilt in (4e-7, 2.**-50):
            positions = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 0, -tilt]])
            flat = np.array([0., 0, 1])
            tilted = np.array([tilt, 0, 1]) / np.hypot(tilt, 1)
            for order in ([0, 1], [1, 0]):
                with self.subTest(tilt=tilt, order=order):
                    source = Mesh('bowtie', positions, triangles[order])
                    result = split_normals_by_angle(source)
                    self.assertShaded(result, source)
                    shared_corners = result.triangles[:, 0]
                    self.assertNotEqual(shared_corners[0], shared_corners[1])
                    np.testing.assert_allclose(result.attributes['NORMAL'][shared_corners],
                                               np.array([flat, tilted])[order], rtol=1e-15, atol=0)

    def test_source_is_unchanged_and_result_is_repeatable(self):
        source = primitive('cylinder').mesh
        before = copy.deepcopy(source)
        result = split_normals_by_angle(source)
        np.testing.assert_array_equal(source.positions, before.positions)
        np.testing.assert_array_equal(source.triangles, before.triangles)
        np.testing.assert_array_equal(source.attributes['NORMAL'], before.attributes['NORMAL'])
        again = split_normals_by_angle(result)
        np.testing.assert_array_equal(again.triangles, result.triangles)
        np.testing.assert_allclose(again.attributes['NORMAL'], result.attributes['NORMAL'], atol=1e-12)

    def test_invalid_requests_fail(self):
        source = primitive('box').mesh
        for angle in (-1, 180.1, float('nan'), float('inf'), True, '30', None):
            with self.subTest(angle=angle):
                self.assertCode('MODEL3D_TOPOLOGY', lambda: split_normals_by_angle(source, angle))
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(source, limits=dict(vertices=23)))
        tangents = copy.deepcopy(source)
        tangents.attributes['TANGENT'] = np.tile([1., 0, 0, 1], (8, 1))
        self.assertCode('MODEL3D_TOPOLOGY_ATTRIBUTE', lambda: split_normals_by_angle(tangents))
        # Opposite sheets cancel once the crease angle lets them smooth together.
        sheets = Mesh('sheets', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2], [0, 2, 1]]))
        self.assertEqual(len(split_normals_by_angle(sheets).positions), 6)
        self.assertCode('MODEL3D_TOPOLOGY_NORMAL', lambda: split_normals_by_angle(sheets, 180))

    def test_geometry_input_vertex_budget_is_checked_before_any_split(self):
        geometry = Geometry([unwelded(primitive('plane', name=name).mesh) for name in ('a', 'b')], [{}])
        self.assertEqual(geometry.vertex_count, 12)
        self.assertEqual(split_geometry_normals(geometry, limits=dict(vertices=12)).vertex_count, 8)
        with patch.object(model3d_topology, '_split_normals_by_angle',
                          wraps=model3d_topology._split_normals_by_angle) as split:
            self.assertCode('RIG_LIMIT_VERTICES', lambda: split_geometry_normals(geometry, limits=dict(vertices=8)))
            split.assert_not_called()

    def test_geometry_rejects_non_array_attributes_before_native_validation(self):
        geometry = primitive('plane').geometry()
        geometry.meshes[0].attributes['NORMAL'] = [[0., 1., 0.]] * 4
        self.assertCode('MODEL3D_TOPOLOGY', lambda: split_geometry_normals(geometry))

    def test_geometry_total_vertex_budget(self):
        first, second = primitive('box', name='a').mesh, primitive('box', name='b').mesh
        geometry = Geometry([first, second], primitive('box').geometry().materials)
        self.assertEqual(split_geometry_normals(geometry).vertex_count, 48)
        with patch.object(model3d_topology, '_select', wraps=model3d_topology._select) as select:
            self.assertCode('RIG_LIMIT_VERTICES', lambda: split_geometry_normals(geometry, limits=dict(vertices=47)))
            select.assert_called_once()

    def test_geometry_total_triangle_budget_is_checked_before_any_split(self):
        first, second = primitive('box', name='a').mesh, primitive('box', name='b').mesh
        geometry = Geometry([first, second], [{}])
        with patch.object(model3d_topology, '_split_normals_by_angle',
                          wraps=model3d_topology._split_normals_by_angle) as split:
            for limit in (11, 20):
                with self.subTest(limit=limit):
                    self.assertCode('RIG_LIMIT_TRIANGLES', lambda: split_geometry_normals(
                        geometry, limits=dict(triangles=limit)))
            split.assert_not_called()
        self.assertEqual(split_geometry_normals(geometry, limits=dict(triangles=24)).triangle_count, 24)

    def test_expanded_morph_budget_is_checked_before_copying_vertices(self):
        t = np.arange(30) / 30
        positions = np.stack((t, t**2, t**3), axis=1)
        source = Mesh('fan', positions, np.array(list(combinations(range(len(t)), 3))),
                      morphs={f'morph{i}': {'POSITION': positions.copy()} for i in range(128)})
        with patch.object(model3d_topology, '_select', wraps=model3d_topology._select) as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(
                source, 0, limits=dict(memory_bytes=10_000_000)))
            self.assertEqual(select.call_count, 0)

    def test_crease_budget_includes_positions_and_widened_indices_before_selection(self):
        source = dihedral(90)
        source.triangles = source.triangles.astype(np.uint8)
        # Six positions and normals, two triangles with int64 indices.
        budget = 6 * (256 + 24 + 8*24) + 2 * (2048 + 24)
        with patch.object(model3d_topology, '_select', wraps=model3d_topology._select) as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(
                source, limits=dict(memory_bytes=budget - 1)))
            select.assert_not_called()
        result = split_normals_by_angle(source, limits=dict(memory_bytes=budget))
        self.assertEqual(result.triangles.dtype, np.int64)
        self.assertEqual(len(result.positions), 6)

    def test_small_morph_array_overhead_is_bounded_across_meshes(self):
        positions = np.eye(3, dtype=np.float16)
        morphs = {f'morph{i}': {'POSITION': np.zeros_like(positions)} for i in range(128)}
        meshes = [Mesh(f'tiny{i}', positions, np.array([[0, 1, 2]]), morphs=morphs) for i in range(20)]
        # Each copied target owns an array header and a dict for only 18 bytes of data.
        with patch.object(model3d_topology, '_select', wraps=model3d_topology._select) as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(
                meshes[0], limits=dict(memory_bytes=30_000)))
            select.assert_not_called()
        budget = 250_000
        tracemalloc.start()
        try:
            self.assertCode('RIG_LIMIT_MEMORY', lambda: split_geometry_normals(
                Geometry(meshes, [{}]), limits=dict(memory_bytes=budget)))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak, budget)

    def test_geometry_reserves_prior_copies_before_building_the_next_fan(self):
        positions = np.eye(3, dtype=np.float16)
        morphs = {f'morph{i}': {'POSITION': np.zeros_like(positions)} for i in range(128)}
        meshes = [Mesh(f'tiny{i}', positions, np.array([[0, 1, 2]]), morphs=morphs) for i in range(3)]
        fan = Mesh('fan', positions, np.tile([0, 1, 2], (96, 1)))
        limits = dict(memory_bytes=250_000)
        # The fan fits alone. Earlier outputs remain live during its edge sort.
        self.assertEqual(len(split_normals_by_angle(fan, limits=limits).positions), 3)
        with patch.object(model3d_topology, '_smooth_corners', wraps=model3d_topology._smooth_corners) as smooth:
            self.assertCode('RIG_LIMIT_MEMORY', lambda: split_geometry_normals(
                Geometry(meshes + [fan], [{}]), limits=limits))
            self.assertEqual(smooth.call_count, len(meshes))

    def test_isolated_vertices_with_wide_positions_stay_within_memory_budget(self):
        # Just past a dictionary resize on CPython. Only one triangle uses
        # the positions, but every isolated vertex survives selection.
        positions = np.zeros((87_382, 3), dtype=np.longdouble)
        positions[:, 0] = np.arange(len(positions))
        positions[2, 1] = 1
        source = Mesh('isolated', positions, np.array([[0, 1, 2]]))
        # The old 40 MB allowance omitted the position and index buffers.
        with patch.object(model3d_topology, '_select') as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(
                source, limits=dict(memory_bytes=40_000_000)))
            select.assert_not_called()
        # At the full projected limit, selection must still fit in memory.
        budget = len(positions) * (256 + 8*24) + positions.nbytes + 2048 + 24
        tracemalloc.start()
        try:
            result = split_normals_by_angle(source, limits=dict(memory_bytes=budget))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak, budget)
        np.testing.assert_array_equal(result.positions, positions)
        self.assertFalse(np.shares_memory(result.positions, positions))
        np.testing.assert_array_equal(result.attributes['NORMAL'][-1], [0, 1, 0])

    def test_rejected_disconnected_fans_stay_within_memory_budget(self):
        # Any two indices determine the third, so no edge repeats. On the
        # moment curve every fan at a shared vertex has a distinct normal.
        n = 86
        t = np.arange(257 + 3*n, dtype=np.float64)
        i, j = np.indices((n, n), dtype=np.int64).reshape(2, -1)
        triangles = 257 + np.column_stack((i, n + j, 2*n + (i + j) % n))
        source = Mesh('fans', np.column_stack((t, t**2, t**3)), triangles)
        # Admit all input rows and indices so rejection exercises the fan tables.
        budget = 15_300_000 + source.positions.nbytes + source.triangles.nbytes
        tracemalloc.start()
        try:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: split_normals_by_angle(
                source, limits=dict(memory_bytes=budget)))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak, budget)

    def test_weld_working_set_stays_within_budget_with_float16_morphs(self):
        offsets = np.arange(3333)[:, None, None] * [2, 0, 0]
        positions = (offsets + [[0., 0, 0], [1, 0, 0], [0, 1, 0]]).reshape(-1, 3)
        source = Mesh('disjoint', positions, np.arange(len(positions)).reshape(-1, 3),
                      morphs={f'morph{i}': {'POSITION': np.full(positions.shape, .5, dtype=np.float16)}
                              for i in range(128)})
        budget = 80_000_000
        tracemalloc.start()
        try:
            result = split_normals_by_angle(source, limits=dict(memory_bytes=budget))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(result.triangles, source.triangles)
        self.assertLessEqual(peak, budget)

    def test_geometry_expanded_morph_budget_is_checked_before_each_mesh_copy(self):
        source = primitive('box').mesh
        meshes = [Mesh(name, source.positions, source.triangles,
                       morphs={f'morph{i}': {'POSITION': np.zeros_like(source.positions)} for i in range(128)})
                  for name in ('first', 'second', 'third')]
        geometry = Geometry(meshes, [{}])
        with patch.object(model3d_topology, '_select', wraps=model3d_topology._select) as select:
            self.assertCode('RIG_LIMIT_MEMORY', lambda: split_geometry_normals(geometry, limits=dict(memory_bytes=700_000)))
            self.assertEqual(select.call_count, 2)


class CreaseExport(unittest.TestCase):
    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(args)
        return code, json.loads(out.getvalue() or err.getvalue())

    def test_crease_help_describes_closed_fan_behavior(self):
        for command in ('primitive', 'import'):
            with self.subTest(command=command), contextlib.redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as exit_code:
                    main([command, '--help'])
                self.assertEqual(exit_code.exception.code, 0)
                help_text = ' '.join(out.getvalue().split())
                self.assertIn('link neighboring faces in a smooth fan', help_text)
                self.assertIn('0.0001 degrees', help_text)
                self.assertIn('An isolated sharp edge can stay shared in a closed fan.', help_text)

    def test_primitive_and_import_flags_split_encoded_vertices(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for suffix in ('glb', 'gltf', 'obj'):
                with self.subTest(format=suffix):
                    base = ['primitive', '--kind', 'cylinder', '--format', suffix]
                    code, plain = self.invoke([*base, '--destination', str(root/(suffix+'-plain'))])
                    self.assertEqual((code, plain['export']['vertices']), (0, 64))
                    code, split = self.invoke([*base, '--destination', str(root/(suffix+'-split')), '--crease-angle-deg', '30'])
                    self.assertEqual((code, split['export']['vertices'], split['topology'][0]['vertices']), (0, 128, 128))
                    self.assertTrue(any('30 degrees' in text for text in split['export']['limitations']))
                    self.assertFalse(any('degrees' in text for text in plain['export']['limitations']))
                    encoded = load_character_model(root/(suffix+'-split')/('model.'+suffix)).geometry.meshes[0]
                    normals = np.abs(encoded.attributes['NORMAL'][:, 1])
                    self.assertTrue(np.all((normals < 1e-6) | (normals > 1-1e-6)))
                    editable = [json.loads((root/(suffix+kind)/'editable.json').read_text()) for kind in ('-plain', '-split')]
                    self.assertEqual(*editable)
            source = root/'glb-plain/model.glb'
            before = source.read_bytes()
            code, report = self.invoke(['import', '--file', str(source), '--destination', str(root/'copy'), '--crease-angle-deg', '30'])
            self.assertEqual((code, report['export']['vertices'], report['topology'][0]['vertices']), (0, 128, 128))
            self.assertEqual((root/'copy/source/model.glb').read_bytes(), before)

    def test_crease_topology_failure_allows_retry_with_one_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export_mesh(primitive('box').geometry(), root / 'source')
            for command in (['primitive', '--kind', 'box'], ['import', '--file', str(root / 'source/model.glb')]):
                with self.subTest(command=command[0]):
                    destination = root / command[0]
                    args = command + ['--destination', str(destination), '--crease-angle-deg', '30']
                    failure = RigError('MODEL3D_TOPOLOGY_LIMIT', 'Report exceeds budget.')
                    with patch.object(model3d_topology, 'topology_report', side_effect=failure):
                        code, report = self.invoke(args)
                    self.assertEqual((code, report['error']['code']), (2, 'MODEL3D_TOPOLOGY_LIMIT'))
                    self.assertFalse(destination.exists())
                    with patch.object(model3d_topology, 'split_geometry_normals', wraps=split_geometry_normals) as split:
                        code, report = self.invoke(args)
                        split.assert_called_once()
                    self.assertEqual(code, 0, report)
                    self.assertEqual(report['topology'][0]['vertices'], 24)

    def test_crease_export_rejects_non_array_attributes_before_native_validation(self):
        geometry = primitive('plane').geometry()
        geometry.meshes[0].attributes['NORMAL'] = [[0., 1., 0.]] * 4
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'out'
            with self.assertRaises(RigError) as error:
                export_mesh(geometry, destination, crease_angle_deg=30)
            self.assertEqual(error.exception.report['code'], 'MODEL3D_TOPOLOGY')
            self.assertFalse(destination.exists())

    def test_rejected_flags_publish_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)/'out'
            base = ['primitive', '--kind', 'box', '--destination', str(destination), '--crease-angle-deg']
            for extra, expected in ((['nan'], 'MODEL3D_TOPOLOGY'), (['181'], 'MODEL3D_TOPOLOGY'),
                                    (['30', '--normal-mode', 'flat'], 'MODEL3D_PARAMETER')):
                code, report = self.invoke([*base, *extra])
                self.assertEqual((code, report['error']['code']), (2, expected))
                self.assertFalse(destination.exists())

    def test_export_does_not_change_the_source_geometry(self):
        item = primitive('box')
        with tempfile.TemporaryDirectory() as temporary:
            manifest = export_mesh(item.geometry(), Path(temporary)/'out', editable=item, crease_angle_deg=30)
        self.assertEqual((manifest['vertices'], len(item.mesh.positions)), (24, 8))
        np.testing.assert_array_equal(shade_mesh(item.mesh).attributes['NORMAL'], item.mesh.attributes['NORMAL'])

    def test_export_keeps_coincident_vertices_of_a_zero_area_triangle(self):
        source = Mesh('line', np.array([[0., 0, 0], [0, 0, 0], [1, 0, 0]]), np.array([[0, 1, 2]]),
                      attributes=dict(NORMAL=np.array([[0., 0, 2], [0, 0, -3], [0, 1, 0]])))
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'out'
            manifest = export_mesh(Geometry([source], [{}]), destination, crease_angle_deg=30)
            self.assertEqual(manifest['vertices'], 3)
            encoded = load_character_model(destination / 'model.glb').geometry.meshes[0]
            np.testing.assert_array_equal(encoded.triangles, source.triangles)
            np.testing.assert_array_equal(encoded.attributes['NORMAL'], [[0, 0, 1], [0, 0, -1], [0, 1, 0]])

    def test_high_material_slot_survives_crease_export_and_cli_import(self):
        slot = 4096
        material = dict(name='last', pbrMetallicRoughness=dict(baseColorFactor=[.25, .5, .75, 1]))
        source = Mesh('triangle', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]),
                      np.array([[0, 1, 2]]), material=slot)
        geometry = Geometry([source], [{} for _ in range(slot)] + [material])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export_mesh(geometry, root / 'plain')
            for path in ('export', 'import'):
                with self.subTest(path=path):
                    destination = root / path
                    if path == 'export':
                        manifest = export_mesh(geometry, destination, crease_angle_deg=30)
                    else:
                        code, report = self.invoke(['import', '--file', str(root / 'plain' / 'model.glb'),
                                                    '--destination', str(destination), '--crease-angle-deg', '30'])
                        self.assertEqual(code, 0, report)
                        self.assertEqual(report['topology'][0]['vertices'], 3)
                        manifest = report['export']
                    self.assertEqual(manifest['exported_material_slots'], [dict(slot=slot, name='last')])
                    encoded = load_character_model(destination / 'model.glb').geometry
                    self.assertEqual(encoded.meshes[0].material, slot)
                    self.assertEqual(encoded.materials[slot], material)
                    np.testing.assert_array_equal(encoded.meshes[0].attributes['NORMAL'], [[0, 0, 1]] * 3)
        with self.assertRaises(RigError) as error:
            split_geometry_normals(Geometry([source], geometry.materials[:-1]))
        self.assertEqual(error.exception.report['code'], 'RIG_MATERIAL')

    def test_manifest_angle_round_trips_at_the_crease_boundary(self):
        source = dihedral(30.00012)
        geometry = Geometry([source], [{}])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = export_mesh(geometry, root / 'original', crease_angle_deg=30.000049)
            setting = next(text for text in manifest['limitations'] if text.startswith('Render vertices'))
            recorded_angle = float(setting.split(' degrees', 1)[0].split()[-1])
            repeated = export_mesh(geometry, root / 'repeated', crease_angle_deg=recorded_angle)
            self.assertEqual(recorded_angle, 30.000049)
            self.assertIn('0.0001 degrees', setting)
            self.assertEqual((manifest['vertices'], repeated['vertices']), (4, 4))
            self.assertEqual(manifest['files'], repeated['files'])


if __name__ == '__main__':
    unittest.main()
