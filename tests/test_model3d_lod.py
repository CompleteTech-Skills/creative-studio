"""Measured LOD tiers: real edge collapse, independent topology and distance checks."""
from collections import Counter
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import model3d_lod as lod
from model3d_lod import export_lods, generate_lods, split_normals_by_angle
from model3d_lod_contracts import triangle_target, validate_lods
from model3d_primitives import primitive
from model3d_topology import subdivide_mesh
from rig_errors import RigError
from rig_import import load_character_model
from rig_models import Geometry, Mesh, TextureImage

ROOT = Path(__file__).resolve().parents[1]
MATERIAL = dict(name='diffuse', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.65))


def sphere(**options):
    return primitive('sphere', {'segments': 48, 'rings': 24}, **options).geometry()


def grid(size, *, mesh_id='grid', offset=0., height=0., uv=False):
    """A flat or wavy open sheet of (size - 1)^2 quads."""
    points = np.array([[offset + i, height * math.sin(1.7 * i) * math.cos(1.3 * j), j]
                       for i in range(size) for j in range(size)], float)
    faces = []
    for i in range(size - 1):
        for j in range(size - 1):
            a = i * size + j
            faces += [[a, a + 1, a + size], [a + 1, a + size + 1, a + size]]
    return Mesh(mesh_id, points, np.array(faces), attributes={'TEXCOORD_0': points[:, [0, 2]] / size} if uv else {})


def channel_attributes(name, values):
    """Keep UV sets contiguous without adding seams or winding in the first set."""
    if name == 'TEXCOORD_1':
        return {'TEXCOORD_0': np.zeros((len(values), 2)), name: values}
    return {name: values}


def seamed_sphere(segments=32, rings=16):
    """A closed sphere whose UV chart opens along one meridian and at both poles."""
    points, charts, faces = [], [], []
    for j in range(rings + 1):
        for i in range(segments + 1):
            polar, turn = math.pi * j / rings, 2 * math.pi * (i % segments) / segments
            radius = 0. if j in (0, rings) else math.sin(polar)
            points.append([radius * math.cos(turn), math.cos(polar), radius * math.sin(turn)])
            charts.append([i / segments, j / rings])
    for j in range(rings):
        for i in range(segments):
            a = j * (segments + 1) + i
            if j > 0:
                faces.append([a, a + 1, a + segments + 1])
            if j < rings - 1:
                faces.append([a + 1, a + segments + 2, a + segments + 1])
    return Mesh('seamed', np.array(points), np.array(faces), attributes={'TEXCOORD_0': np.array(charts)})


def edge_uses(mesh):
    """Directed edges by position, counted without the code under test."""
    corners = [[tuple(point) for point in face] for face in (mesh.positions[mesh.triangles] + 0.).tolist()]
    return Counter((a, b) for face in corners for a, b in zip(face, face[1:] + face[:1]))


def open_edges(mesh):
    uses = edge_uses(mesh)
    return {edge for edge in uses if edge[::-1] not in uses}


def volume(mesh):
    a, b, c = (mesh.positions[mesh.triangles[:, i]] for i in range(3))
    return float(np.einsum('ij,ij->', a, np.cross(b, c)) / 6)


class LodCase(unittest.TestCase):
    def refuses(self, code, operation):
        with self.assertRaises(RigError) as caught:
            operation()
        self.assertEqual(caught.exception.report['code'], code)
        return caught.exception.report

    def assert_closed(self, mesh):
        uses = edge_uses(mesh)
        self.assertTrue(all(count == 1 and uses[(b, a)] == 1 for (a, b), count in uses.items()))
        self.assertTrue(np.allclose(np.linalg.norm(mesh.attributes['NORMAL'], axis=1), 1))


class SimplifyTests(LodCase):
    def test_uv_orientation_survives_cancellation(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.9, .9, 0]])
        faces = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
        t = 2.**-60
        uv = np.array([[1., 1], [0, 0], [-t, -2 * t], [-1, 0], [0, t]])
        for name in ('TEXCOORD_0', 'TEXCOORD_1'):
            for scale in (1., 2.**-600, 2.**600):
                with self.subTest(name=name, scale=scale):
                    mesh = Mesh('fan', points, faces, attributes=channel_attributes(name, uv * scale))
                    reduced = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,)).levels[1].meshes[0]
                    # All source faces wind clockwise. Check in exact integer units.
                    for face in reduced.attributes[name][reduced.triangles] / (t * scale):
                        (x, y), (u, v), (s, r) = [(int(a), int(b)) for a, b in face]
                        self.assertLess((u - x) * (r - y) - (v - y) * (s - x), 0)

    def test_small_uv_areas_do_not_block_a_valid_collapse(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.9, .9, 0]])
        faces = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
        mesh = Mesh('fan', points, faces, attributes={'TEXCOORD_0': points[:, :2] * 1e-100})
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,))
        self.assertEqual(chain.levels[1].triangle_count, 2)

    def test_interior_seam_tips_cannot_join(self):
        # Two short slits run inward from opposite corners. Joining the
        # closely spaced inner endpoints would cut the sheet in half.
        points = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [0, 1, 0],
                           [.99, .5, 0], [1.01, .5, 0], [0, 0, 0], [2, 1, 0]])
        faces = np.array([[0, 1, 6], [1, 7, 6], [1, 2, 7], [2, 3, 7],
                          [9, 4, 7], [4, 6, 7], [4, 5, 6], [5, 8, 6]])
        colors = np.ones((10, 4))
        colors[8:, 0] = 0.
        mesh = Mesh('slits', points, faces, attributes={'COLOR_0': colors})
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.75,), seam_weight=0.)
        self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_two_branch_seam_cannot_move_into_a_chart_interior(self):
        # The seam runs 0-6-5, with matching values at 6 and splits at 0 and 5.
        # The shortest edge is 6-7. Only removing 7 preserves the seam.
        points = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [0, 1, 0],
                           [.99, .5, 0], [1.01, .5, 0], [0, 0, 0], [0, 1, 0]])
        faces = np.array([[0, 1, 6], [1, 7, 6], [1, 2, 7], [2, 3, 7],
                          [3, 4, 7], [4, 6, 7], [4, 5, 6], [9, 8, 6]])

        def reduce(mesh):
            chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.75,), seam_weight=0.)
            reduced = chain.levels[1].meshes[0]
            self.assertEqual(len(reduced.triangles), 6)
            np.testing.assert_array_equal(reduced.positions[reduced.triangles[-1]], points[[5, 0, 6]])
            return reduced

        for name in lod.CARRIED:
            with self.subTest(name=name):
                values = np.ones((10, 4 if name == 'COLOR_0' else 2))
                values[8:, 0] = 0.
                reduced = reduce(Mesh('chart', points, faces, attributes=channel_attributes(name, values)))
                np.testing.assert_array_equal(reduced.attributes[name][reduced.triangles[-1]], values[faces[-1]])

        # Edge 6-7 is on the UV seam but off the color seam. Moving 7 onto
        # 6 can simplify the UV seam without moving the color seam off its path.
        mixed = faces.copy()
        upper = mixed[4:]
        upper[upper == 6] = 10
        upper[upper == 7] = 11
        colors, uv = np.ones((12, 4)), np.ones((12, 2))
        colors[8:10, 0] = uv[10:, 0] = 0.
        mesh = Mesh('mixed', np.vstack([points, points[[6, 7]]]), mixed,
                    attributes={'COLOR_0': colors, 'TEXCOORD_0': uv})
        reduced = reduce(mesh)
        for name, values in mesh.attributes.items():
            np.testing.assert_array_equal(reduced.attributes[name][reduced.triangles[-1]], values[mixed[-1]])

    def test_seam_tip_cannot_split_a_connected_chart(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.1, .1, 0], [1, 1, 0]])
        faces = np.array([[0, 1, 4], [1, 2, 4], [5, 3, 4], [3, 0, 4]])
        for name in lod.CARRIED:
            with self.subTest(name=name):
                values = np.ones((6, 4 if name == 'COLOR_0' else 2))
                values[5, 0] = 0.
                mesh = Mesh('tip', points, faces, attributes=channel_attributes(name, values))
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), seam_weight=0.)
                reduced = chain.levels[1].meshes[0]
                # Faces connect across an edge only if both corner values match.
                keys = np.column_stack((reduced.positions, reduced.attributes[name]))
                charts = [set(map(tuple, keys[face])) for face in reduced.triangles]
                reached = {0}
                for _ in charts:
                    reached |= {i for i, face in enumerate(charts)
                                if any(len(face & charts[j]) >= 2 for j in reached)}
                self.assertEqual(len(reached), len(charts))
                self.assertEqual(set(reduced.attributes[name][:, 0]), {0., 1.})

    def test_busy_hub_queue_stays_linear(self):
        count = 128
        points, faces = [], []
        hub = 2 * count
        for i in range(count):
            angle = math.tau * i / count
            middle = angle + math.pi / count
            points.extend([[math.cos(angle), math.sin(angle), 0.],
                           [.001 * math.cos(middle), .001 * math.sin(middle), 0.]])
            a, b, c = 2 * i, (2 * i + 2) % hub, 2 * i + 1
            faces.extend([[hub, a, c], [a, b, c], [b, hub, c]])
        mesh = Mesh('disk', np.array(points + [[0., 0., 0.]]), np.array(faces))
        peak = 0
        push = lod.heapq.heappush

        def track(heap, item):
            nonlocal peak
            push(heap, item)
            peak = max(peak, len(heap))

        with mock.patch.object(lod.heapq, 'heappush', track):
            result, _ = lod._collapse(lod._prepare(mesh, 0.), len(faces) // 2, 1., 0.)
        self.assertEqual(len(result), len(faces) // 2)
        self.assertLessEqual(peak, 4 * (5 * count))  # Five undirected edges per sector.

    def test_closed_sphere_reaches_half_and_a_fifth(self):
        geometry = sphere()
        before = copy.deepcopy(geometry.meshes[0])
        chain = generate_lods(geometry)
        self.assertIs(chain.levels[0], geometry)
        np.testing.assert_array_equal(geometry.meshes[0].positions, before.positions)
        np.testing.assert_array_equal(geometry.meshes[0].triangles, before.triangles)
        self.assertEqual([level.triangle_count for level in chain.levels], [2208, 1104, 442])
        source = set(map(tuple, before.positions.tolist()))
        for geometry, record in zip(chain.levels[1:], chain.record['levels'][1:]):
            mesh = geometry.meshes[0]
            self.assert_closed(mesh)
            self.assertLessEqual(set(map(tuple, mesh.positions.tolist())), source)
            self.assertGreater(volume(mesh), .94 * volume(before))
            self.assertTrue(record['target_met'])
            self.assertTrue(record['meshes'][0]['watertight'] and record['meshes'][0]['two_manifold'])
            # The sphere has radius .5, and points of a reduced sphere can only move inward.
            self.assertTrue(0 < record['max_error_m'] <= record['error_bound_m'] < .05)
        self.assertLess(chain.record['levels'][1]['max_error_m'], chain.record['levels'][2]['max_error_m'])

    def test_machined_cylinder_keeps_its_rims_and_flat_surfaces(self):
        geometry = primitive('cylinder', {'segments': 24}, normal_mode='flat').geometry()
        geometry.meshes = [subdivide_mesh(geometry.meshes[0], levels=2)]
        self.assertGreaterEqual(geometry.triangle_count * 2, 2000)
        original = volume(geometry.meshes[0])
        chain = generate_lods(geometry)
        for level, record in zip(chain.levels[1:], chain.record['levels'][1:]):
            mesh = level.meshes[0]
            self.assertTrue(record['target_met'])
            self.assert_closed(mesh)
            # Only coplanar points were removed, so the shape is unchanged.
            self.assertLess(record['max_error_m'], 1e-9)
            self.assertAlmostEqual(volume(mesh), original, places=9)
            # Caps stay flat up to the rim: their normals do not lean toward the side.
            normals = mesh.attributes['NORMAL']
            upright = np.abs(normals[:, 1]) > .5
            np.testing.assert_allclose(np.abs(normals[upright, 1]), 1, atol=1e-9)
            np.testing.assert_allclose(normals[~upright, 1], 0, atol=1e-9)

    def test_unwelded_facets_simplify_like_the_welded_surface(self):
        welded = generate_lods(sphere(), ratios=(.3,)).levels[1].meshes[0]
        flat = sphere(normal_mode='flat').meshes[0]
        corners = flat.positions[flat.triangles].reshape(-1, 3)
        # Give every facet its own vertices, slightly off, as a rounded STL export does.
        corners = corners + np.random.default_rng(4).uniform(-2e-7, 2e-7, corners.shape)
        facets = Geometry([Mesh('facets', corners, np.arange(len(corners)).reshape(-1, 3))], [MATERIAL])
        chain = generate_lods(facets, ratios=(.3,))
        before, after = (level['meshes'][0] for level in chain.record['levels'])
        self.assertEqual(before['boundary_edges'], len(corners))
        self.assertEqual(after['boundary_edges'], 0)
        self.assertFalse(after['open_boundary_preserved'])
        self.assertEqual(chain.levels[1].triangle_count, len(welded.triangles))
        self.assert_closed(chain.levels[1].meshes[0])
        # Without welding every facet is its own open boundary, so nothing may move.
        locked = generate_lods(facets, ratios=(.3,), weld_tolerance_m=0.)
        self.assertEqual(locked.levels[1].triangle_count, facets.triangle_count)
        self.assertFalse(locked.record['levels'][1]['target_met'])

    def test_weld_keeps_a_short_material_border(self):
        points = np.array([[0., 0, 0], [0, 0, 5e-7], [1, 0, 1], [1, 0, 0]])
        left = Mesh('left', points, np.array([[0, 1, 2], [0, 2, 3]]))
        right = Mesh('right', np.array([points[2], points[1], [0., 0, 1]]), np.array([[0, 1, 2]]), material=1)
        chain = generate_lods(Geometry([left, right], [MATERIAL, MATERIAL]))
        for geometry, record in zip(chain.levels, chain.record['levels']):
            for source, mesh, part in zip((left, right), geometry.meshes, record['meshes']):
                self.assertEqual(open_edges(mesh), open_edges(source))
                self.assertTrue(part['open_boundary_preserved'])
        changed = Mesh('left', points, left.triangles[1:])
        self.assertFalse(lod._measure(lod._prepare(left, 1e-6), changed, .05)['open_boundary_preserved'])

    def test_material_fans_cannot_create_a_four_sided_diagonal(self):
        faces = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.1, .1, .001]])
        top = Mesh('top', points, faces)
        bottom = Mesh('bottom', points * [1, 1, -1], faces[:, ::-1], material=1)
        chain = generate_lods(Geometry([top, bottom], [MATERIAL, MATERIAL]))
        for level in chain.levels:
            uses = edge_uses(level.meshes[0]) + edge_uses(level.meshes[1])
            for (a, b), count in uses.items():
                self.assertEqual((count, uses[b, a]), (1, 1))

    def test_split_tetrahedron_keeps_distinct_faces_and_volume(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [.25, .25, .01]])
        cap = Mesh('cap', points, np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]))
        base = Mesh('base', points[:3], np.array([[0, 2, 1]]), material=1)
        chain = generate_lods(Geometry([cap, base], [MATERIAL, MATERIAL]), ratios=(.5,))
        for level in chain.levels:
            faces = {frozenset(map(tuple, face)) for mesh in level.meshes
                     for face in mesh.positions[mesh.triangles]}
            self.assertEqual(len(faces), 4)
            self.assertGreater(sum(volume(mesh) for mesh in level.meshes), 0.)

    def test_shared_positions_do_not_enlarge_a_primitive_error_limit(self):
        faces = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.5, .5, .5]])
        shared = np.vstack([points, [[100., 0, 0], [101, 0, 0], [100, 1, 0]]])
        far = Mesh('far', shared, np.array([[5, 6, 7]]))
        alone = generate_lods(Geometry([Mesh('fan', points, faces)], [MATERIAL]), ratios=(.5,))
        chain = generate_lods(Geometry([Mesh('fan', shared, faces), far], [MATERIAL]), ratios=(.5,))
        self.assertIs(chain.levels[0].meshes[0].positions, shared)
        self.assertEqual(chain.record['levels'][0]['meshes'][0]['vertices'], len(shared))
        self.assertLessEqual(chain.record['levels'][1]['meshes'][0]['error_bound_m'], .075)
        self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(alone.levels[1].meshes[0]))

    def test_unused_position_cannot_block_a_facet_join(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5e-7, 0, 0], [2e-7, 0, 0]])
        faces = np.array([[4, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        chain = generate_lods(Geometry([Mesh('split', points, faces)], [MATERIAL]), ratios=(.9,))
        self.assert_closed(chain.levels[1].meshes[0])

    def test_thin_prism_keeps_both_material_rims(self):
        points = np.array([[x, y, z] for z in (0., 5e-7) for x, y in ((0, 0), (1, 0), (0, 1))])
        caps = Mesh('caps', points, np.array([[0, 2, 1], [3, 4, 5]]))
        sides = Mesh('sides', points, np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
                                                [2, 0, 3], [2, 3, 5]]), material=1)
        chain = generate_lods(Geometry([caps, sides], [MATERIAL, MATERIAL]))
        for level in chain.levels:
            uses = edge_uses(level.meshes[0]) + edge_uses(level.meshes[1])
            self.assertEqual(len(uses), 24)
            for (a, b), count in uses.items():
                self.assertEqual((count, uses[b, a]), (1, 1))

    def test_stitch_cannot_flatten_or_reverse_a_face(self):
        faces = np.array([[4, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        for y in (0., -2e-7):
            with self.subTest(y=y):
                points = np.array([[.5, y, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1], [.5, 5e-7, 0]])
                mesh = Mesh('split', points, faces)
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.9,))
                self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_stitch_cannot_reverse_a_thin_face(self):
        # The determinant changes from +1 to -0.2. Both products in
        # the original cross round to the same float64 value.
        n = 150000000
        points = np.array([[.6, -.6, 0], [n, n - 1, 0], [n + 1, n, 0], [0, 0, 4], [0, 0, 0]])
        faces = np.array([[4, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        mesh = Mesh('split', points, faces)
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.9,), weld_tolerance_m=1.)
        self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_mixed_scale_collapse_cannot_turn_a_face_over(self):
        # Only the move onto vertex 2 preserves the UV orientation, but
        # it would take the apex across edge 0-1. The distant triangle
        # makes the apex appear to lie on that edge at unit scale.
        points = np.array([[0., 0, 0], [1, 0, 0], [.5, 1, 0], [.5, -1e-8, 0],
                           [0, -2**28, 0], [1, -2**28, 0], [0, -2**28, 1]])
        uv = points[:, :2].copy()
        uv[3] = [.5, 2.]
        faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3], [4, 5, 6]])
        # Shrink just the fan until the product of its face areas underflows.
        for scale in (1., 1e-90):
            with self.subTest(scale=scale):
                scaled = points.copy()
                scaled[:4] *= scale
                mesh = Mesh('fan', scaled, faces, attributes={'TEXCOORD_0': uv})
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), weld_tolerance_m=0.)
                self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_close_shells_do_not_share_a_tip(self):
        points = np.vstack([np.zeros(3), np.eye(3)])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        mesh = Mesh('shells', np.vstack([points, -points - [5e-7, 0, 0]]),
                    np.vstack([faces, faces[:, ::-1] + 4]))
        chain = generate_lods(Geometry([mesh], [MATERIAL]))
        for geometry, level in zip(chain.levels, chain.record['levels']):
            self.assertTrue(level['meshes'][0]['two_manifold'])
            self.assertEqual(len(np.unique(geometry.meshes[0].positions, axis=0)), 8)

    def test_only_matching_fans_join(self):
        # One split corner on a tetrahedron, plus two unrelated nearby sheet tips.
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5e-7, 0, 0],
                           [2, 0, 0], [2, 1, 0], [2, 0, 1], [2.0000005, 0, 0], [2, -1, 0], [2, 0, -1]])
        faces = np.array([[4, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2], [5, 6, 7], [8, 9, 10]])
        mesh = Mesh('mixed', points, faces)
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.9,))
        record = chain.record['levels'][1]['meshes'][0]
        self.assertEqual(record['boundary_edges'], 6)
        self.assertEqual(record['pinch_vertices'], 0)
        self.assertFalse(record['open_boundary_preserved'])
        self.assertEqual(open_edges(chain.levels[1].meshes[0]), open_edges(Mesh('tips', points, faces[-2:])))

    def test_collapse_cannot_merge_color_wedges(self):
        points = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0], [.1, 0, .1], [.1, 0, .1]])
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 5], [3, 0, 5]])
        color = np.array([[1., 0, 0, 1]] * 4 + [[0., 1, 0, 1], [1., 0, 0, 1]])
        mesh = Mesh('fan', points, faces, attributes={'COLOR_0': color})
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), seam_weight=0.)
        reduced = chain.levels[1].meshes[0]
        self.assertEqual(len(reduced.triangles), 4)
        self.assertEqual(sum(reduced.attributes['COLOR_0'][reduced.triangles, 1].ravel()), 2)

    def test_alternating_sectors_keep_four_way_junction(self):
        points = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0],
                           [.1, 0, .1], [.1, 0, .1], [0, 0, 0]])
        faces = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 4], [3, 6, 5]])
        colors = np.array([[1., 0, 0, 1]] * 5 + [[0., 1, 0, 1]] * 2)
        for channel in lod.CARRIED:
            with self.subTest(channel=channel):
                attrs = channel_attributes(channel, colors if channel == 'COLOR_0' else colors[:, :2])
                mesh = Mesh('junction', points, faces, attributes=attrs)
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), seam_weight=0.)
                reduced = chain.levels[1].meshes[0]
                self.assertEqual(edge_uses(reduced), edge_uses(mesh))
                np.testing.assert_array_equal(reduced.attributes[channel][reduced.triangles],
                                              attrs[channel][faces])

    def test_disconnected_color_at_destination_cannot_replace_lost_sector(self):
        # The red corner of face 0 would disappear. Face 4 also has red
        # at the destination, but a green sector separates the two.
        points = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0],
                           [.1, 0, .1], [.1, 0, .1], [0, 0, 0], [0, 0, -1]])
        faces = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 5], [3, 6, 5], [0, 3, 7]])
        colors = np.array([[1., 0, 0, 1]] * 5 + [[0., 1, 0, 1]] * 2 + [[1., 0, 0, 1]])
        mesh = Mesh('rim', points, faces, attributes={'COLOR_0': colors})
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.6,), seam_weight=0.)
        self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_collapse_preserves_split_at_opposite_rim_corner(self):
        points = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0], [.1, 0, .1], [0, 0, 1]])
        faces = np.array([[0, 5, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        for name, values in [('COLOR_0', [[1., 0, 0, 1]] * 5 + [[0., 1, 0, 1]]),
                             ('TEXCOORD_0', [[0., 0]] * 5 + [[0., 1]])]:
            with self.subTest(name=name):
                mesh = Mesh('rim', points, faces, attributes={name: np.array(values)})
                reduced = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), seam_weight=0.).levels[1].meshes[0]
                rim = (reduced.positions == points[1]).all(axis=1)
                self.assertEqual(set(reduced.attributes[name][rim, 1]), {0., 1.})

    def test_collapse_keeps_split_confined_to_one_shared_face(self):
        points = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0], [.1, 0, .1]])
        faces = np.array([[5, 1, 6], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        color = np.array([[1., 0, 0, 1]] * 5 + [[0., 1, 0, 1]] * 2)
        mesh = Mesh('split', np.vstack([points, points[[0, 4]]]), faces, attributes={'COLOR_0': color})
        reduced = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), seam_weight=0.).levels[1].meshes[0]
        self.assertEqual(reduced.attributes['COLOR_0'][reduced.triangles, 1].sum(), 2)

    def test_retry_uses_the_bound_even_when_sampled_error_fits(self):
        data = lod._prepare(grid(3), 0.)
        high = dict(max_error_m=.01, error_bound_m=.2)
        low = dict(max_error_m=.01, error_bound_m=.02)
        with mock.patch.object(lod, '_measure', side_effect=[high, low]):
            _, result = lod._qem_level(data, .5, dict(max_error_ratio=.05, seam_weight=1., crease_angle_rad=.5))
        self.assertEqual(result, low)

    def test_welding_never_erases_a_tiny_part(self):
        tiny = sphere()
        tiny.meshes[0].positions = tiny.meshes[0].positions * 1e-6
        chain = generate_lods(tiny)
        self.assertEqual([level.triangle_count for level in chain.levels], [2208, 1104, 442])
        self.assert_closed(chain.levels[2].meshes[0])

    def test_open_boundaries_and_borders_between_materials_stay_exact(self):
        left, right = grid(12, mesh_id='left', height=.2), grid(12, mesh_id='right', offset=11., height=.2)
        right.positions[:12] = left.positions[-12:]
        right.material = 1
        chain = generate_lods(Geometry([left, right], [MATERIAL, MATERIAL]), ratios=(.6,))
        for source, reduced, record in zip((left, right), chain.levels[1].meshes, chain.record['levels'][1]['meshes']):
            self.assertLess(len(reduced.triangles), len(source.triangles) * .7)
            self.assertEqual(open_edges(reduced), open_edges(source))
            self.assertEqual(record['boundary_edges'], 44)
            self.assertTrue(record['open_boundary_preserved'])
            self.assertFalse(record['watertight'])
            self.assertEqual((reduced.id, reduced.material), (source.id, source.material))

    def test_uv_seams_stay_closed_and_keep_exact_values(self):
        mesh = seamed_sphere()
        mesh.attributes['TEXCOORD_1'] = 1 - mesh.attributes['TEXCOORD_0']
        chain = generate_lods(Geometry([mesh], [MATERIAL]))
        known = set(map(tuple, np.concatenate([mesh.positions + 0., mesh.attributes['TEXCOORD_0']], axis=1).tolist()))
        for level in chain.levels[1:]:
            reduced = level.meshes[0]
            chart = reduced.attributes['TEXCOORD_0']
            np.testing.assert_array_equal(reduced.attributes['TEXCOORD_1'], 1 - chart)
            self.assert_closed(reduced)
            pairs = np.concatenate([reduced.positions + 0., chart], axis=1).tolist()
            self.assertLessEqual(set(map(tuple, pairs)), known)
            # A triangle that jumped across the seam would span most of the chart or be mirrored.
            a, b, c = (chart[reduced.triangles[:, i]] for i in range(3))
            area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
            self.assertTrue((area < 0).all() or (area > 0).all())
            self.assertTrue({0., 1.} <= set(chart[:, 0].tolist()))
        self.assertTrue(chain.record['levels'][2]['target_met'])

    def test_seam_weight_holds_the_shape_of_a_seam(self):
        # Two charts on one flat sheet meet along a zigzag that only the seam planes can see.
        size, sheet = 17, grid(17, uv=True)
        column = np.repeat(np.arange(size), size)
        row = np.tile(np.arange(size), size)
        sheet.positions[:, 0] += np.where(column == 8, .4 * (-1.) ** row, 0)
        shifted = sheet.positions[sheet.triangles].mean(axis=1)[:, 0] > 8
        corners = sheet.positions[sheet.triangles].reshape(-1, 3)
        chart = corners[:, [0, 2]] / 40 + np.repeat(shifted, 3)[:, None] * .5
        geometry = Geometry([Mesh('charts', corners, np.arange(len(corners)).reshape(-1, 3),
                                  attributes={'TEXCOORD_0': chart})], [MATERIAL])

        def kept(weight):
            mesh = generate_lods(geometry, ratios=(.3,), seam_weight=weight).levels[1].meshes[0]
            uses = Counter(map(tuple, np.unique(np.concatenate(
                [mesh.positions, mesh.attributes['TEXCOORD_0']], axis=1), axis=0)[:, :3].tolist()))
            return sum(count == 2 for count in uses.values())

        self.assertEqual(kept(100.), size)
        self.assertLess(kept(0.), size)

    def test_error_limit_is_proven_and_stops_reduction(self):
        box = generate_lods(primitive('box').geometry())
        self.assertEqual([level.triangle_count for level in box.levels], [12, 12, 12])
        self.assertEqual([level['target_met'] for level in box.record['levels']], [True, False, False])
        geometry = Geometry([seamed_sphere()], [MATERIAL])
        chain = generate_lods(geometry, ratios=(.1,), max_error_ratio=.01)
        record = chain.record['levels'][1]
        self.assertFalse(record['target_met'])
        self.assertLess(record['triangles'], geometry.triangle_count)
        self.assertLessEqual(record['error_bound_m'], .01 * 2 * math.sqrt(3))
        self.assert_closed(chain.levels[1].meshes[0])

    def test_defects_are_measured_and_left_alone(self):
        sheet = grid(8)
        fin = Mesh('fin', np.concatenate([sheet.positions, [[3., 5., 3.5]]]),
                   np.concatenate([sheet.triangles, [[27, 28, 64]]]))
        bow_tie = Mesh('bow-tie', np.concatenate([sheet.positions, sheet.positions[1:] * [-1, 1, -1]]),
                       np.concatenate([sheet.triangles, np.where(sheet.triangles, sheet.triangles + 63, 0)]))
        turned = grid(8, mesh_id='turned')
        turned.triangles[40] = turned.triangles[40][::-1]
        chain = generate_lods(Geometry([fin, bow_tie, turned], [MATERIAL]), ratios=(.6,))
        before, after = (level['meshes'] for level in chain.record['levels'])
        for name, counts in (('nonmanifold_edges', [1, 0, 0]), ('pinch_vertices', [0, 1, 0]),
                             ('inconsistent_winding_edges', [0, 0, 3])):
            self.assertEqual([part[name] for part in before], counts)
            self.assertEqual([part[name] for part in after], counts)
        self.assertEqual([part['two_manifold'] for part in after], [False, False, True])
        self.assertTrue(all(part['open_boundary_preserved'] for part in after))
        self.assertTrue(all(a['triangles'] < b['triangles'] for a, b in zip(after, before)))

    def test_flipped_face_does_not_hide_or_create_a_pinch(self):
        points = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])
        tetra = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        flipped = tetra.copy()
        flipped[0] = flipped[0, ::-1]
        single = Mesh('single', points[:4], flipped)
        touching = Mesh('touching', points, np.vstack([flipped, np.where(tetra, tetra + 3, 0)]))
        chain = generate_lods(Geometry([single, touching], [MATERIAL]), ratios=(.5,))
        for level in chain.record['levels']:
            for mesh, pinches in zip(level['meshes'], (0, 1)):
                self.assertEqual(mesh['inconsistent_winding_edges'], 3)
                self.assertEqual(mesh['pinch_vertices'], pinches)
                self.assertEqual(mesh['two_manifold'], pinches == 0)

    def test_extreme_reduction_never_breaks_the_surface(self):
        # Rings of three or four vertices around a tube are not faces; collapsing along one would pinch it.
        for geometry, euler in ((primitive('torus', {'segments': 4, 'rings': 12}).geometry(), 0),
                                (primitive('torus', {'segments': 24, 'rings': 3}).geometry(), 0), (sphere(), 2)):
            chain = generate_lods(geometry, ratios=(.001,), max_error_ratio=1.)
            mesh = chain.levels[1].meshes[0]
            self.assert_closed(mesh)
            self.assertGreater(volume(mesh), 1e-4)  # Not two triangles back to back.
            self.assertLess(len(mesh.triangles), geometry.triangle_count / 2)
            points = len({tuple(point) for point in (mesh.positions + 0.).tolist()})
            self.assertEqual(points - len(mesh.triangles) // 2, euler)

    def test_flat_sheet_with_a_notch_does_not_fold(self):
        sheet = grid(12)
        inside = ((sheet.positions[:, [0, 2]] > 0) & (sheet.positions[:, [0, 2]] < 11)).all(axis=1)
        sheet.positions[:, [0, 2]] += np.random.default_rng(3).uniform(-.2, .2, (144, 2)) * inside[:, None]
        center = sheet.positions[sheet.triangles].mean(axis=1)
        sheet.triangles = sheet.triangles[(center[:, 0] < 5) | (np.abs(center[:, 2] - 5) > 2)]
        chain = generate_lods(Geometry([sheet], [MATERIAL]), ratios=(.01,), max_error_ratio=1.)
        mesh = chain.levels[1].meshes[0]
        corners = mesh.positions[mesh.triangles]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] / 2
        self.assertTrue((area > 0).all())
        original = sheet.positions[sheet.triangles]
        original = np.cross(original[:, 1] - original[:, 0], original[:, 2] - original[:, 0])[:, 1] / 2
        self.assertAlmostEqual(area.sum(), original.sum())
        self.assertLess(len(mesh.triangles), len(sheet.triangles) / 2)

    def test_values_never_cross_a_color_edge_or_its_open_end(self):
        sheet = grid(13)
        corners = sheet.positions[sheet.triangles]
        right = np.repeat(corners.mean(axis=1)[:, 0] > 6, 3)
        points = corners.reshape(-1, 3)
        for first in (0, 6):  # The color edge crosses the sheet, or ends in its middle.
            split = (points[:, 0] == 6) & (points[:, 2] > first)
            color = np.where((split & right)[:, None], [0., 1, 0, 1], [1., 0, 0, 1])
            geometry = Geometry([Mesh('paint', points, np.arange(len(points)).reshape(-1, 3),
                                      attributes={'COLOR_0': color})], [MATERIAL])
            mesh = generate_lods(geometry, ratios=(.4,), seam_weight=0.).levels[1].meshes[0]
            self.assertLess(len(mesh.triangles), len(corners) * .5)
            reduced = mesh.positions[mesh.triangles]
            green = mesh.attributes['COLOR_0'][mesh.triangles][:, :, 1] == 1
            # A triangle may reach around the open end; every other one lies on a single side.
            left, right_side = (reduced[:, :, 0] <= 6).all(axis=1), (reduced[:, :, 0] >= 6).all(axis=1)
            on_edge = (reduced[:, :, 0] == 6) & (reduced[:, :, 2] > first)
            self.assertFalse(green[left].any())
            np.testing.assert_array_equal(green[right_side], on_edge[right_side])
            self.assertLessEqual(int((~left & ~right_side).sum()), 3 if first else 0)

    def test_same_input_gives_the_same_arrays(self):
        first, second = (generate_lods(Geometry([seamed_sphere()], [MATERIAL])) for _ in range(2))
        self.assertEqual(first.record, second.record)
        for a, b in zip(first.levels[1:], second.levels[1:]):
            self.assertEqual(a.meshes[0].triangles.tobytes(), b.meshes[0].triangles.tobytes())
            self.assertEqual(a.meshes[0].positions.tobytes(), b.meshes[0].positions.tobytes())


class MeasurementTests(LodCase):
    def test_long_edge_weld_cannot_hide_endpoint_gap(self):
        length, gap = 2.**28, 1e-8
        points = np.array([[-length, 0, -length], [0, 0, 0], [0, 1, 0], [0, 0, gap]])
        mesh = Mesh('fold', points, np.array([[0, 1, 2], [0, 2, 3]]))
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,))
        reduced = chain.levels[1].meshes[0]
        np.testing.assert_array_equal(reduced.positions[:, 0], reduced.positions[:, 2])
        record = chain.record['levels'][1]
        # The welded surface lies in x = z and ends at z = 0.
        self.assertGreaterEqual(record['error_bound_m'], gap / math.sqrt(2))
        self.assertAlmostEqual(record['max_error_m'], gap, delta=gap * 1e-12)

    def test_long_edge_bound_covers_interior_projections(self):
        length, gap = 2.**28, 1e-8
        target = np.array([[[-length, 0, -length], [length, 0, length], [0, 1, 0]]])
        for y in (0., .25):
            with self.subTest(y=y):
                source = target.copy()
                source[0, 2] = [0, y, gap]
                _, bound = lod._directed(source, lod._Surface(target), 1.)
                self.assertGreaterEqual(bound, gap / math.sqrt(2))

    def test_mixed_scale_weld_uses_meter_distances(self):
        # Subtracting the minimum z rounds the first gap to zero and the
        # second to one unit in the last place, just below its tolerance.
        triangle = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        faces = np.array([[0, 1, 2], [3, 5, 4], [6, 7, 8]])
        for gap, tolerance in ((1e-8, 1e-10), (7e-8, 6e-8)):
            with self.subTest(gap=gap):
                points = np.vstack([triangle, triangle + [0, 0, gap], triangle - [0, 0, 2**28]])
                mesh = Mesh('sheets', points, faces)
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,), weld_tolerance_m=tolerance)
                self.assertEqual(edge_uses(chain.levels[1].meshes[0]), edge_uses(mesh))

    def test_mixed_scale_bound_covers_a_missing_sheet(self):
        triangle = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        gap = 1e-8
        points = np.vstack([triangle, triangle - [0, 0, 2**28], triangle + [0, 0, gap]])
        full = Mesh('sheets', points, np.array([[0, 1, 2], [3, 4, 5], [6, 8, 7]]))
        reduced = Mesh('sheets', points[:6], full.triangles[:2])
        for source, level in ((full, reduced), (reduced, full)):
            result = lod._measure(lod._prepare(source, 0.), level, .05)
            self.assertGreaterEqual(result['error_bound_m'], gap)

    def test_distance_matches_known_and_sampled_values(self):
        sheet = grid(6)
        corners = sheet.positions[sheet.triangles] / 10
        raised = corners + [0, .125, 0]
        found, bound = lod._directed(corners, lod._Surface(raised), .004)
        self.assertAlmostEqual(found, .125)
        self.assertLessEqual(bound, .125 + .004)
        # A spike in the middle of a triangle is far from every vertex of the flat sheet.
        flat = np.array([[[0, 0, 0], [1, 0, 0], [0, 0, 1.]]])
        spike = np.array([[[.3, .2, .3], [.31, .2, .3], [.3, .2, .31]]])
        self.assertAlmostEqual(lod._directed(spike, lod._Surface(flat), .004)[0], .2)
        found, bound = lod._directed(flat, lod._Surface(spike), .004)
        exact = math.dist((1, 0, 0), (.31, .2, .3))
        self.assertAlmostEqual(found, exact)
        self.assertLessEqual(bound, exact * 1.01)

    def test_a_gap_between_corners_is_found_and_bounded(self):
        # The corners of the triangle touch the tent; only its middle is far away.
        base, top = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.]]), np.array([.3, .4, .3])
        tent = np.array([[base[i], base[(i + 1) % 3], top] for i in range(3)])
        weights = np.array([[i, j, 60 - i - j] for i in range(61) for j in range(61 - i)]) / 60
        points = weights @ base
        exact = math.sqrt(np.min([lod._pair_distance(points, np.broadcast_to(face, (len(points), 3, 3)))
                                  for face in tent], axis=0).max())
        found, bound = lod._directed(base[None], lod._Surface(tent), .001)
        self.assertLess(abs(found - exact), .01)
        self.assertGreaterEqual(bound, exact)
        # A coarse search looks at the corners alone, and must still not promise too little.
        found, bound = lod._directed(base[None], lod._Surface(tent), .9)
        self.assertEqual(found, 0)
        self.assertGreaterEqual(bound, exact)

    def test_surface_added_by_a_level_counts_as_error(self):
        source = grid(4)
        data = lod._prepare(source, 0.)
        extra = Mesh('grid', np.concatenate([source.positions, [[1., 2., 1.]]]),
                     np.concatenate([source.triangles, [[5, 6, 16]]]))
        self.assertAlmostEqual(lod._measure(data, extra, .05)['max_error_m'], 2)
        self.assertAlmostEqual(lod._measure(lod._prepare(extra, 0.), source, .05)['max_error_m'], 2)

    def test_bound_holds_for_random_surface_points(self):
        geometry = Geometry([seamed_sphere(24, 12)], [MATERIAL])
        chain = generate_lods(geometry, ratios=(.2,))
        random = np.random.default_rng(7)
        source, reduced = geometry.meshes[0], chain.levels[1].meshes[0]
        for a, b in ((source, reduced), (reduced, source)):
            chosen = a.positions[a.triangles][random.integers(0, len(a.triangles), 400)]
            points = np.einsum('ij,ijk->ik', random.dirichlet([1, 1, 1], 400), chosen)
            nearest = np.min([lod._pair_distance(points, np.broadcast_to(face, (400, 3, 3)))
                              for face in b.positions[b.triangles]], axis=0)
            self.assertLessEqual(math.sqrt(nearest.max()), chain.record['levels'][1]['error_bound_m'])

    def test_tree_search_finds_the_nearest_triangle(self):
        random = np.random.default_rng(1)
        triangles = random.random((300, 1, 3)) + random.random((300, 3, 3)) * .1
        points = random.random((200, 3)) * 2 - .5
        squared, nearest = lod._Surface(triangles).query(points)
        exact = np.array([lod._pair_distance(np.broadcast_to(point, (300, 3)), triangles).min() for point in points])
        np.testing.assert_allclose(squared, exact, rtol=1e-12)
        self.assertEqual(len(nearest), 200)

    def test_normal_helper_accepts_uint64_indices(self):
        mesh = Mesh('triangle', np.eye(3), np.array([[0, 1, 2]], dtype=np.uint64))
        result = split_normals_by_angle(mesh)
        np.testing.assert_array_equal(result.positions, mesh.positions)
        np.testing.assert_allclose(result.attributes['NORMAL'], np.ones((3, 3)) / math.sqrt(3))

    def test_thin_triangle_normal_keeps_positive_determinant(self):
        n = 150000000
        points = np.array([[0., 0, 0], [n, n - 1, 0], [n + 1, n, 0]])
        mesh = Mesh('thin', points, np.array([[0, 1, 2]]))
        normals = split_normals_by_angle(mesh).attributes['NORMAL']
        np.testing.assert_allclose(normals, [[0., 0., 1.]] * 3)

    def test_mixed_scale_quadric_keeps_small_face_area(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1e-8, 0],
                           [0, -2**28, 0], [1, -2**28, 0], [0, -2**28, 1]])
        mesh = Mesh('thin', points, np.array([[0, 1, 2], [3, 4, 5]]))
        data = lod._prepare(mesh, 0.)
        matrices, *_ = lod._quadrics(data, 0.)
        np.testing.assert_allclose(matrices[:3, -1] * data.scale**2, 5e-9, atol=0.)

    def test_mixed_scale_corner_weights_use_local_edges(self):
        points = np.array([[0., 0, 0], [1e-8, 0, 0], [0, 1e-8, 0], [1e-8, 0, 1e-8],
                           [-2**28, 0, 0], [-2**28, 1, 0], [-2**28, 0, 1]])
        mesh = Mesh('fold', points, np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6]]))
        result = split_normals_by_angle(mesh, math.pi)
        # At the origin the +Z face spans 90 degrees and the +Y face 45.
        np.testing.assert_allclose(result.attributes['NORMAL'][0], np.array([0., 1., 2.]) / math.sqrt(5))

    def test_tiny_corner_normal_follows_the_face(self):
        mesh = Mesh('thin', np.array([[0., 0, 0], [1, 0, 0], [1, 0, 5e-10]]), np.array([[0, 1, 2]]))
        result = split_normals_by_angle(mesh)
        np.testing.assert_allclose(result.attributes['NORMAL'], [[0., -1., 0.]] * 3)

    def test_opposite_normals_split_below_180_degrees(self):
        mesh = Mesh('double', np.eye(3), np.array([[0, 1, 2], [0, 2, 1]]))
        expected = np.ones((3, 3)) / math.sqrt(3)
        for angle in (math.radians(179.999), math.nextafter(math.pi, 0.)):
            with self.subTest(angle=angle):
                result = split_normals_by_angle(mesh, angle)
                normals = result.attributes['NORMAL'][result.triangles]
                np.testing.assert_allclose(normals[0], expected)
                np.testing.assert_allclose(normals[1], -expected)

    def test_zero_crease_splits_a_shallow_fold(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 1e-5]])
        mesh = Mesh('fold', points, np.array([[0, 1, 2], [1, 0, 3]]))
        self.assertEqual(len(split_normals_by_angle(mesh, 0.).positions), 6)
        self.assertEqual(len(split_normals_by_angle(mesh, math.atan(1e-5)).positions), 4)

    def test_cancelled_normals_use_an_incident_face(self):
        mesh = Mesh('double', np.eye(3), np.array([[0, 1, 2], [0, 2, 1]]))
        result = split_normals_by_angle(mesh, math.pi)
        np.testing.assert_allclose(np.abs(result.attributes['NORMAL']), np.ones((3, 3)) / math.sqrt(3))

    def test_collinear_face_cannot_bridge_normal_fans(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        mesh = Mesh('bridge', points, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
        for angle in (0., math.pi):
            with self.subTest(angle=angle):
                result = split_normals_by_angle(mesh, angle)
                normals = result.attributes['NORMAL'][result.triangles]
                np.testing.assert_allclose(normals[0], [[0., 0., 1.]] * 3)
                np.testing.assert_allclose(normals[2], [[-1., 0., 0.]] * 3)
                np.testing.assert_allclose(np.linalg.norm(normals[1], axis=1), 1.)
                self.assertEqual(len(set(result.triangles[:, 0])), 3)

    def test_collinear_face_does_not_split_a_smooth_pair(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0]])
        mesh = Mesh('hinge', points, np.array([[0, 1, 2], [0, 1, 4], [1, 0, 3]]))
        result = split_normals_by_angle(mesh, math.pi)
        np.testing.assert_allclose(result.attributes['NORMAL'][result.triangles[0, 0]],
                                   np.array([0., 1., 1.]) / math.sqrt(2))

    def test_crease_angle_splits_only_sharp_edges(self):
        box = primitive('box').geometry().meshes[0]
        sharp = split_normals_by_angle(box)
        self.assertEqual((len(box.positions), len(sharp.positions)), (8, 24))
        np.testing.assert_allclose(np.sort(np.abs(sharp.attributes['NORMAL']), axis=1), [[0, 0, 1]] * 24, atol=1e-12)
        self.assertEqual(len(split_normals_by_angle(box, math.radians(91)).positions), 8)
        # Vertices split for UVs still shade as one surface.
        seamed = split_normals_by_angle(seamed_sphere(), math.radians(60))
        normals = {}
        for point, normal in zip((seamed.positions + 0.).tolist(), seamed.attributes['NORMAL']):
            np.testing.assert_allclose(normals.setdefault(tuple(point), normal), normal, atol=1e-12)
        points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.]])
        line = split_normals_by_angle(Mesh('line', points, np.array([[0, 1, 2]])))
        np.testing.assert_allclose(np.linalg.norm(line.attributes['NORMAL'], axis=1), 1)


class RefusalTests(LodCase):
    def test_non_string_mesh_ids_are_refused_before_geometry_validation(self):
        for mesh_id in (7, ['invalid']):
            with self.subTest(mesh_id=mesh_id):
                geometry = Geometry([grid(2), grid(2, mesh_id=mesh_id, uv=True)], [MATERIAL])
                error = self.refuses('MODEL3D_LOD_INPUT', lambda: generate_lods(geometry))
                self.assertIsNone(error['asset'])

    def test_repeated_position_cannot_hide_a_four_use_edge(self):
        points = np.vstack([np.zeros(3), np.eye(3), [1., 0., 0.]])
        tetra = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        for extra in ([0, 1, 1], [4, 0, 1]):
            with self.subTest(extra=extra):
                mesh = Mesh('tetra', points, np.vstack([tetra, extra]))
                geometry = Geometry([mesh], [MATERIAL])
                self.refuses('MODEL3D_LOD_INPUT', lambda: generate_lods(geometry, ratios=(.5,)))

    def test_data_that_cannot_be_carried_is_refused(self):
        geometry = sphere()
        mesh = geometry.meshes[0]
        mesh.morphs = {'smile': {'POSITION': np.zeros_like(mesh.positions)}}
        self.refuses('MODEL3D_LOD_ATTRIBUTE', lambda: generate_lods(geometry))
        mesh.morphs = {}
        mesh.attributes = {**mesh.attributes, 'TANGENT': np.tile([1., 0, 0, 1], (len(mesh.positions), 1))}
        self.refuses('MODEL3D_LOD_ATTRIBUTE', lambda: generate_lods(geometry))

    def test_normal_helper_refuses_dependent_attributes(self):
        for kind in ('morph', 'tangent'):
            with self.subTest(kind=kind):
                mesh = primitive('box').geometry().meshes[0]
                if kind == 'morph':
                    mesh.morphs = {'offset': {'POSITION': np.zeros_like(mesh.positions)}}
                else:
                    mesh.attributes['TANGENT'] = np.tile([1., 0, 0, 1], (len(mesh.positions), 1))
                self.refuses('MODEL3D_LOD_ATTRIBUTE', lambda: split_normals_by_angle(mesh))

    def test_bad_settings_are_refused(self):
        geometry = primitive('box').geometry()
        for options in (dict(ratios=()), dict(ratios=(.2, .5)), dict(ratios=(.5, .5)), dict(ratios=(1.,)),
                        dict(ratios=(0,)),
                        dict(ratios=(float('nan'),)), dict(ratios=(True,)), dict(ratios=.5), dict(ratios=(.9,) * 8),
                        dict(max_error_ratio=0), dict(max_error_ratio=float('inf')), dict(seam_weight=-1),
                        dict(weld_tolerance_m=float('nan')), dict(crease_angle_rad=4), dict(crease_angle_rad='1'),
                        dict(backend='other')):
            with self.subTest(options=options):
                self.refuses('MODEL3D_LOD_POLICY', lambda: generate_lods(geometry, **options))
        self.refuses('MODEL3D_LOD_INPUT', lambda: generate_lods(geometry.meshes[0]))
        self.refuses('RIG_LIMIT_MEMORY', lambda: generate_lods(geometry, limits=dict(memory_bytes=20_000)))
        with mock.patch.object(lod, 'MAX_TRIANGLES', 11):
            self.refuses('RIG_LIMIT_TRIANGLES', lambda: generate_lods(geometry))

    def test_inexact_float64_positions_are_refused(self):
        points = np.array([[2**54, 0, 0], [2**54 + 1, 0, 0], [2**54, 100000, 0]], dtype=np.int64)
        geometry = Geometry([Mesh('thin', points, np.array([[0, 1, 2]]))], [MATERIAL])
        self.refuses('MODEL3D_LOD_NUMERIC', lambda: generate_lods(geometry, weld_tolerance_m=0.))

    def test_second_uv_set_requires_the_first_on_the_same_mesh(self):
        first = grid(3, uv=True)
        second = grid(3, mesh_id='second', offset=4., uv=True)
        second.attributes['TEXCOORD_1'] = second.attributes.pop('TEXCOORD_0')
        geometry = Geometry([first, second], [MATERIAL])
        error = self.refuses('RIG_ATTRIBUTE', lambda: generate_lods(geometry))
        self.assertEqual(error['asset'], second.id)

    def test_inexact_float64_seam_is_refused_before_grouping(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 0]])
        faces = np.array([[0, 1, 2], [0, 4, 3]])
        values = {}
        for name, dtype in (('TEXCOORD_0', np.int64), ('TEXCOORD_1', np.uint64)):
            uv = np.zeros((5, 2), dtype=dtype)
            uv[2, 0], uv[4, 0] = 2**53, 2**53 + 1
            values[name] = uv
        if np.finfo(np.longdouble).eps < np.finfo(float).eps:
            color = np.ones((5, 4), dtype=np.longdouble)
            color[4, 0] -= np.finfo(np.longdouble).eps
            values['COLOR_0'] = color
        for name, channel in values.items():
            with self.subTest(name=name):
                mesh = Mesh('square', points, faces, attributes=channel_attributes(name, channel))
                geometry = Geometry([mesh], [MATERIAL])
                self.refuses('MODEL3D_LOD_NUMERIC', lambda: generate_lods(geometry, ratios=(.5,)))

    def test_shapes_without_a_usable_size_are_refused(self):
        face = np.array([[0, 1, 2]])
        for points, code in (([[0, 0, 0]] * 3, 'MODEL3D_LOD_NUMERIC'),
                             ([[1e200, 0, 0], [-1e200, 0, 0], [0, 1e200, 0]], 'MODEL3D_LOD_NUMERIC'),
                             ([[1.7e308, 0, 0], [-1.7e308, 0, 0], [0, 1, 0]], 'MODEL3D_LOD_NUMERIC'),
                             ([[1e9, 0, 0], [1e9 + 1e-6, 0, 0], [1e9, 1e-6, 0]], 'MODEL3D_LOD_NUMERIC'),
                             ([[0, 0, 0], [0, 0, 0], [1, 0, 0]], 'MODEL3D_LOD_EMPTY')):
            with self.subTest(points=points):
                geometry = Geometry([Mesh('odd', np.array(points, float), face)], [MATERIAL])
                self.refuses(code, lambda: generate_lods(geometry))


class PublishTests(LodCase):
    def test_export_refuses_rounded_uv_orientation_on_new_faces(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.1, .1, 0]])
        faces = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
        # The center collapses onto vertex 0. Float32 flattens the new UV
        # triangle (1, 2, 0) in the first case and reverses it in the second.
        for channel in ('TEXCOORD_0', 'TEXCOORD_1'):
            for fmt, a, b in (('glb', [.5, .49999999], [1., 1.]),
                              ('gltf', [.500000025, .5], [1., .99999996])):
                with self.subTest(channel=channel, fmt=fmt):
                    attrs = {'TEXCOORD_0': points[:, :2].copy()}
                    attrs[channel] = np.array([[0., 0.], a, b, [0., 1.], [.5, .75]])
                    mesh = Mesh('fan', points, faces, attributes=attrs)
                    chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,))
                    self.assertEqual(chain.levels[1].triangle_count, 2)
                    lod.export_mesh(chain.levels[0], self.root / (channel + fmt), format=fmt,
                                    preserve_coincidence=True)
                    destination = self.root / ('out-' + channel + fmt)
                    self.refuses('MODEL3D_EXPORT_ROUNDTRIP',
                                 lambda: export_lods(chain, destination, name='fan', format=fmt))
                    self.assertFalse(destination.exists())

    def test_crease_export_checks_uv_seams_after_splitting_normals(self):
        # Two faces meet at a right angle. One end of the hinge has a UV
        # seam and the other needs a new vertex for the sharp normal.
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
        uv = np.array([[0., 0], [1, 0], [0, 1], [0, 1], [.5, 0]])
        mesh = Mesh('hinge', points, np.array([[0, 1, 2], [0, 3, 4]]), attributes={'TEXCOORD_0': uv})
        geometry = Geometry([mesh], [MATERIAL])
        options = dict(crease_angle_deg=30, preserve_coincidence=True)
        manifest = lod.export_mesh(geometry, self.root / 'sharp', **options)
        self.assertEqual(manifest['vertices'], 6)
        self.assertEqual(geometry.vertex_count, 5)

        uv[4, 0] = 1. - 1e-8  # Float32 encoding would erase the seam.
        destination = self.root / 'rounded'
        self.refuses('MODEL3D_EXPORT_ROUNDTRIP', lambda: lod.export_mesh(geometry, destination, **options))
        self.assertFalse(destination.exists())

    def test_obj_uv_split_lost_to_rounding_is_refused(self):
        source = self.root / 'square.obj'
        source.write_text('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n'
                          'vt 0 0\nvt 1 0\nvt 1 1\nvt 1.00000001 1\nvt 0 1\n'
                          'f 1/1 2/2 3/3\nf 1/1 3/4 4/5\n', encoding='ascii')
        self.fails('MODEL3D_EXPORT_ROUNDTRIP', '--file', source, '--destination', self.root / 'out')
        self.assertFalse((self.root / 'out').exists())

    def test_rounding_each_channel_is_checked_independently(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 0]])
        for channel in lod.CARRIED:
            with self.subTest(channel=channel):
                attrs = {name: np.ones((5, 4 if name == 'COLOR_0' else 2)) for name in lod.CARRIED}
                for name, values in attrs.items():
                    values[4, 0] = 1. - 1e-8 if name == channel else 0.
                mesh = Mesh('square', points, np.array([[0, 1, 2], [0, 4, 3]]), attributes=attrs)
                chain = generate_lods(Geometry([mesh], [MATERIAL]))
                self.refuses('MODEL3D_EXPORT_ROUNDTRIP',
                             lambda: export_lods(chain, self.root / channel, name='square', format='gltf'))

    def triangle_gltf(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        mesh = Mesh('triangle', points, np.array([[0, 1, 2]]))
        lod.export_mesh(Geometry([mesh], [MATERIAL]), self.root / 'input', format='gltf')
        source = self.root / 'input/model.gltf'
        document = json.loads(source.read_text(encoding='utf-8'))
        part = document['meshes'][0]
        attributes = part['primitives'][0]['attributes']
        part['primitives'][0]['attributes'] = {'POSITION': attributes['POSITION']}
        return source, document

    def assert_private_failure(self, source, code, *options):
        destination = self.root / 'out'
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d_lod.py'),
                                 '--file', str(source), '--destination', str(destination), *options],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, '')
        report = json.loads(result.stderr)
        self.assertFalse(report['ok'])
        self.assertEqual(report['error']['code'], code)
        self.assertIsNone(report['error']['asset'])
        self.assertNotIn(self.root.name, result.stderr)
        self.assertFalse(destination.exists())
        return result.stderr

    def test_numeric_mesh_id_returns_private_json(self):
        source, document = self.triangle_gltf()
        document['meshes'][0]['extras']['hatchMeshId'] = 7
        source.write_text(json.dumps(document), encoding='utf-8')
        self.assert_private_failure(source, 'MODEL3D_LOD_INPUT')

    def test_surrogate_obj_names_return_private_json(self):
        source, document = self.triangle_gltf()
        for key, surrogate in (('meshes', '\ud800'), ('materials', '\udfff')):
            with self.subTest(key=key):
                modified = copy.deepcopy(document)
                modified[key][0]['name'] = 'private-name' + surrogate
                source.write_text(json.dumps(modified), encoding='utf-8')
                error = self.assert_private_failure(source, 'MODEL3D_EXPORT_NAME', '--format', 'obj')
                self.assertNotIn('private-name', error)

    def test_unicode_export_error_returns_private_json(self):
        source, _ = self.triangle_gltf()
        error = UnicodeEncodeError('utf-8', '\ud800', 0, 1, str(self.root))
        with mock.patch.object(lod, 'export_lods', side_effect=error):
            self.fails('MODEL3D_IO', '--file', source, '--destination', self.root / 'out')
        self.assertFalse((self.root / 'out').exists())

    def test_oversized_uv_returns_private_json(self):
        source = self.root / 'large.obj'
        source.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 1e40 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n',
                          encoding='ascii')
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d_lod.py'),
                                 '--file', str(source), '--destination', str(self.root / 'out')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'MODEL3D_LOD_NUMERIC')
        self.assertNotIn(self.root.name, result.stderr)
        self.assertFalse((self.root / 'out').exists())

    @classmethod
    def setUpClass(cls):
        cls.chain = generate_lods(Geometry([seamed_sphere(16, 8)], [MATERIAL]))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def invoke(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = lod.main([str(item) for item in arguments])
        return code, json.loads(out.getvalue() or err.getvalue())

    def fails(self, code, *arguments):
        status, result = self.invoke(*arguments)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code))
        self.assertNotIn(self.root.name, json.dumps(result))
        return result['error']

    def test_command_writes_hash_bound_levels_and_keeps_the_source(self):
        export_lods(self.chain, self.root / 'first', name='ball')
        source = self.root / 'first/lod0/model.glb'
        original = source.read_bytes()
        code, record = self.invoke('--file', source, '--destination', self.root / 'out', '--ratios', '.6', '.3')
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((self.root / 'out/lods.json').read_text(encoding='utf-8')), record)
        self.assertEqual((record['id'], record['backend'], record['settings']['seam_weight']), ('model', 'qem', 1.))
        self.assertEqual((self.root / 'out' / record['source']['path']).read_bytes(), original)
        self.assertEqual(source.read_bytes(), original)
        for level in record['levels']:
            data = (self.root / 'out' / level['file']['path']).read_bytes()
            self.assertEqual(level['file']['sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(level['file']['bytes'], len(data))
            decoded = load_character_model(self.root / 'out' / level['file']['path']).geometry
            self.assertEqual((decoded.vertex_count, decoded.triangle_count), (level['vertices'], level['triangles']))
            uses = edge_uses(decoded.meshes[0])
            self.assertTrue(all(uses[edge[::-1]] == 1 for edge in uses))
        self.assertEqual([level['target_ratio'] for level in record['levels']], [1., .6, .3])

    def test_export_refuses_rounding_that_joins_separate_meshes(self):
        points = np.vstack([np.zeros(3), np.eye(3)])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        left = Mesh('left', points + [16., 0, 0], faces)
        right = Mesh('right', -points + [16. - 1e-7, 0, 0], faces[:, ::-1], material=1)
        chain = generate_lods(Geometry([left, right], [MATERIAL, MATERIAL]))
        self.refuses('MODEL3D_EXPORT_ROUNDTRIP',
                     lambda: export_lods(chain, self.root / 'joined', name='joined'))

    def test_export_refuses_rounded_shell_pinch(self):
        points = np.vstack([np.zeros(3), np.eye(3)])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        mesh = Mesh('shells', np.vstack([points, -points - [1e-7, 0, 0]]) + [16., 0, 0],
                    np.vstack([faces, faces[:, ::-1] + 4]))
        chain = generate_lods(Geometry([mesh], [MATERIAL]))
        self.assertTrue(chain.record['levels'][0]['meshes'][0]['two_manifold'])
        for fmt in ('glb', 'gltf'):
            with self.subTest(fmt=fmt):
                destination = self.root / fmt
                self.refuses('MODEL3D_EXPORT_ROUNDTRIP',
                             lambda: export_lods(chain, destination, name='shells', format=fmt))
                self.assertEqual(list(self.root.iterdir()), [])

    def test_export_refuses_edits_since_measurement(self):
        for edit in ('source', 'level', 'record'):
            with self.subTest(edit=edit):
                geometry = primitive('box').geometry()
                chain = generate_lods(geometry, ratios=(.5,))
                if edit == 'source':
                    geometry.meshes[0].positions = geometry.meshes[0].positions + 10.
                elif edit == 'level':
                    chain.levels[1].meshes[0].triangles[:] = chain.levels[1].meshes[0].triangles[:, ::-1]
                else:
                    chain.record['levels'][1]['meshes'][0]['open_boundary_preserved'] = False
                destination = self.root / edit
                self.refuses('MODEL3D_LOD_INPUT', lambda: export_lods(chain, destination, name='box'))
                self.assertFalse(destination.exists())

    def test_export_refuses_level_appearance_and_identity_edits_before_staging(self):
        from PIL import Image

        def pixel(color):
            stream = io.BytesIO()
            Image.new('RGB', (1, 1), color).save(stream, format='PNG')
            return stream.getvalue()

        material = copy.deepcopy(MATERIAL)
        material['pbrMetallicRoughness']['baseColorTexture'] = dict(index=0)
        image = TextureImage('pixel', 'image/png', pixel('white'))
        geometry = Geometry([grid(3, uv=True)], [material], [image], [dict(source=0, sampler=0)],
                            [dict(wrapS=33071)])
        chain = generate_lods(geometry, ratios=(.5,))
        level = chain.levels[1]
        red = copy.deepcopy(level.materials)
        red[0]['pbrMetallicRoughness']['baseColorFactor'] = [1., 0., 0., 1.]
        edited = (
            (level, 'materials', red),
            (level, 'textures', [dict(source=0)]),
            (level, 'samplers', [dict(wrapS=10497)]),
            (level, 'extensions_used', ['KHR_materials_unlit']),
            (level, 'images', [TextureImage(image.name, image.mime_type, pixel('blue'))]),
            (level, 'images', [TextureImage('renamed', image.mime_type, image.data)]),
            (level, 'images', [TextureImage(image.name, 'image/jpeg', image.data)]),
            (level.meshes[0], 'name', 'renamed'),
            (level.meshes[0], 'region', 'other'),
            (level.meshes[0], 'source_node', 17),
        )
        destination = self.root / 'out'
        for index, (target, field, value) in enumerate(edited):
            with self.subTest(field=field, edit=index), mock.patch.object(target, field, value):
                with mock.patch.object(lod.tempfile, 'mkdtemp', side_effect=AssertionError('staging began')):
                    self.refuses('MODEL3D_LOD_INPUT', lambda: export_lods(chain, destination, name='sheet'))
        self.assertEqual(list(self.root.iterdir()), [])
        export_lods(chain, destination, name='sheet')

    def test_tiny_weld_tolerance_returns_private_json(self):
        mesh = Mesh('open', np.array([[0., 0, 0], [1, 1, 1], [.5, .2, .5]]), np.array([[0, 1, 2]]))
        lod.export_mesh(Geometry([mesh], [MATERIAL]), self.root / 'input')
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d_lod.py'),
                                 '--file', str(self.root / 'input/model.glb'), '--destination', str(self.root / 'out'),
                                 '--weld-tolerance', '1e-310'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'MODEL3D_LOD_POLICY')
        self.assertNotIn(self.root.name, result.stderr)

    def test_skill_links_to_lod_guide(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        models = next(line for line in skill.splitlines() if line.startswith('- **Models:**'))
        self.assertIn('(references/model3d/lod.md)', models)
        self.assertLess(len(skill), 15000)

    def test_parser_errors_are_private_json_and_help_still_works(self):
        source = self.root / 'part.glb'
        for option in ('--ratios', '--unknown'):
            with self.subTest(option=option):
                self.fails('MODEL3D_LOD_POLICY', '--file', source, '--destination', self.root / 'out',
                           option, source)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            lod.main(['--help'])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn('--ratios', out.getvalue())

    def test_command_fails_early_and_without_local_paths(self):
        export_lods(self.chain, self.root / 'first', name='ball')
        source = self.root / 'first/lod0/model.glb'
        with mock.patch.object(lod, 'generate_lods', side_effect=AssertionError('started before checking')):
            self.fails('MODEL3D_EXPORT_EXISTS', '--file', source, '--destination', self.root / 'first')
            self.fails('MODEL3D_IO', '--file', source, '--destination', self.root / 'missing/out')
            self.fails('MODEL3D_LOD_POLICY', '--file', source, '--destination', self.root / 'out', '--id', '../up')
            self.fails('RIG_SOURCE', '--file', self.root / 'missing.glb', '--destination', self.root / 'out')
            damaged = self.root / 'damaged.glb'
            damaged.write_bytes(source.read_bytes()[:200])
            self.fails('RIG_GLB_HEADER', '--file', damaged, '--destination', self.root / 'out')
            for loop in (RuntimeError, OSError):  # A link that points to itself, by Python version.
                with mock.patch.object(Path, 'resolve', side_effect=loop(str(self.root))):
                    self.fails('MODEL3D_IO', '--file', source, '--destination', self.root / 'out')
        with mock.patch.object(lod, 'generate_lods', side_effect=ImportError("No module named 'PIL'")):
            self.fails('MODEL3D_DEPENDENCY', '--file', source, '--destination', self.root / 'out')
        with mock.patch.object(lod, 'validate_lods', side_effect=RigError('MODEL3D_LOD_RECORD', 'broken')):
            self.fails('MODEL3D_LOD_RECORD', '--file', source, '--destination', self.root / 'out')
        self.assertEqual(sorted(item.name for item in self.root.iterdir()), ['damaged.glb', 'first'])

    def test_source_import_diagnostics_hide_worker_output_and_semantics(self):
        source = self.root / 'broken.blend'
        source.write_bytes(b'invalid')
        failure = subprocess.CompletedProcess([], 1, 'private-output', str(self.root))
        with mock.patch.object(subprocess, 'run', return_value=failure):
            error = self.fails('RIG_BLENDER_FAILED', '--file', source, '--blender', sys.executable,
                               '--destination', self.root / 'out')
        self.assertIsNone(error['preserved'])
        self.assertNotIn('private-output', json.dumps(error))
        export_lods(self.chain, self.root / 'first', name='ball', format='gltf')
        source = self.root / 'first/lod0/model.gltf'
        document = json.loads(source.read_text(encoding='utf-8'))
        document['meshes'][0]['primitives'][0]['attributes']['_PRIVATE_FIELD'] = 0
        source.write_text(json.dumps(document), encoding='utf-8')
        error = self.fails('RIG_ATTRIBUTE', '--file', source, '--destination', self.root / 'out')
        self.assertNotIn('_PRIVATE_FIELD', json.dumps(error))

    def test_skinned_models_are_refused(self):
        rigged = ROOT / 'examples/rig-3d/humanoid/exports/character.glb'
        with mock.patch.object(lod, 'generate_lods', side_effect=AssertionError('started before checking')):
            self.fails('MODEL3D_LOD_ATTRIBUTE', '--file', rigged, '--destination', self.root / 'out')
            for field in ('skeleton', 'clips', 'weights'):
                model = mock.Mock(skeleton=None, clips={}, weights={}, report={})
                setattr(model, field, {'item': 1})
                with mock.patch('rig_source_snapshot.import_snapshot') as snapshot:
                    snapshot.return_value.__enter__.return_value.model = model
                    self.fails('MODEL3D_LOD_ATTRIBUTE', '--file', rigged, '--destination', self.root / 'out')

    if os.environ.get('HATCH_BLENDER'):
        def test_packed_active_action_without_nla_is_refused(self):
            source = self.root / 'keyed.blend'
            static = self.root / 'static.blend'
            destination = self.root / 'out'
            script = """
import bpy, sys
cube = bpy.data.objects['Cube']
for frame in (1, 10):
    cube.location.x = frame
    cube.keyframe_insert(data_path='location', frame=frame)
assert cube.animation_data.action and not cube.animation_data.nla_tracks
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-2])
cube.animation_data.action.use_fake_user = True
cube.animation_data_clear()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
            subprocess.run([os.environ['HATCH_BLENDER'], '--background', '--factory-startup',
                            '--disable-autoexec', '--python-exit-code', '1', '--python-expr', script,
                            '--', str(source), str(static)], check=True, capture_output=True, timeout=120)
            self.fails('MODEL3D_LOD_ATTRIBUTE', '--file', source, '--destination', destination)
            self.assertFalse(destination.exists())
            # A saved but unassigned action does not animate the model.
            status, result = self.invoke('--file', static, '--destination', destination)
            self.assertEqual(status, 0, result)

    def test_coarser_levels_never_gain_triangles_per_mesh(self):
        for segments in (12, 16):
            geometry = primitive('torus', {'segments': segments, 'rings': 6}).geometry()
            if segments == 16:
                geometry.meshes.append(grid(16))
            chain = generate_lods(geometry)
            self.assertEqual([len(level.meshes[0].triangles) for level in chain.levels],
                             [12 * segments, 6 * segments, 6 * segments])
            fine, coarse = chain.record['levels'][1:]
            self.assertEqual(coarse['meshes'][0], dict(fine['meshes'][0], target_met=False))
            self.assertFalse(coarse['target_met'])
        self.assertLess(coarse['meshes'][1]['triangles'], fine['meshes'][1]['triangles'])
        record = export_lods(chain, self.root / 'out', name='pair')
        duplicate = copy.deepcopy(record)
        for level in duplicate['levels']:
            level['meshes'][1]['mesh'] = level['meshes'][0]['mesh']
        self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(duplicate))
        last = record['levels'][-1]
        last['meshes'][0]['triangles'] += 1
        last['triangles'] += 1
        last['triangle_ratio'] = last['triangles'] / geometry.triangle_count
        self.assertLess(last['triangles'], fine['triangles'])
        self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))

    def test_missing_numpy_is_reported_as_a_dependency(self):
        (self.root / 'numpy.py').write_text("raise ModuleNotFoundError('numpy')\n", encoding='utf-8')
        path = os.pathsep.join(filter(None, (str(self.root), os.environ.get('PYTHONPATH'))))
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d_lod.py'), '--file', 'a.glb',
                                 '--destination', 'b'], capture_output=True, text=True, timeout=60,
                                env=dict(os.environ, PYTHONPATH=path))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'MODEL3D_DEPENDENCY')

    def test_target_rounds_up_the_decimal_share(self):
        # 12 * .9166666667 = 11.0000000004, so the unchanged box meets its target.
        chain = generate_lods(primitive('box').geometry(), ratios=(.9166666667,))
        record = export_lods(chain, self.root / 'out', name='box')
        level = record['levels'][1]
        self.assertEqual(level['triangles'], 12)
        self.assertTrue(level['target_met'])
        self.assertTrue(level['meshes'][0]['target_met'])
        level['target_met'] = level['meshes'][0]['target_met'] = False
        self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))
        # Binary multiplication alone would round this exact share up to eight.
        self.assertEqual(triangle_target(100, .07), 7)

    def test_record_checks_boundary_preservation_against_source(self):
        chain = generate_lods(Geometry([grid(4), grid(4, mesh_id='second', offset=5.)], [MATERIAL]))
        record = export_lods(chain, self.root / 'sheets', name='sheets')
        source, fine, coarse = (level['meshes'][1] for level in record['levels'])
        with self.subTest(case='source compares with itself'):
            source['open_boundary_preserved'] = False
            self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))
        source['open_boundary_preserved'] = True
        # Even equal counts can describe different outlines.
        fine['open_boundary_preserved'] = False
        validate_lods(record)
        fine['boundary_edges'] = coarse['boundary_edges'] = source['boundary_edges'] - 2
        with self.subTest(case='preserved must match the source, not the preceding level'):
            self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))
        coarse['open_boundary_preserved'] = False
        validate_lods(record)

    def test_record_checks_edge_incidence_on_a_single_triangle(self):
        mesh = Mesh('triangle', np.eye(3), np.array([[0, 1, 2]]))
        chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,))
        valid = export_lods(chain, self.root / 'triangle', name='triangle')
        for claims in (dict(boundary_edges=0, watertight=True),
                       dict(boundary_edges=4),
                       dict(inconsistent_winding_edges=1),
                       dict(nonmanifold_edges=1, boundary_edges=2, two_manifold=False),
                       dict(nonmanifold_edges=1, boundary_edges=0, watertight=True, two_manifold=False)):
            with self.subTest(claims=claims):
                record = copy.deepcopy(valid)
                for level in record['levels']:
                    level['meshes'][0].update(claims)
                self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))

    def test_record_allows_nonmanifold_edges_with_more_than_three_uses(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]])
        for count in (3, 4):
            with self.subTest(count=count):
                mesh = Mesh('fan', points, np.array([[0, 1, i + 2] for i in range(count)]))
                chain = generate_lods(Geometry([mesh], [MATERIAL]), ratios=(.5,))
                record = export_lods(chain, self.root / str(count), name='fan')
                for level in record['levels']:
                    part = level['meshes'][0]
                    self.assertEqual((part['nonmanifold_edges'], part['boundary_edges']), (1, 2 * count))
                    if count == 3:
                        part['boundary_edges'] -= 1
                if count == 3:
                    self.refuses('MODEL3D_LOD_RECORD', lambda: validate_lods(record))

    def test_record_rejects_inconsistent_claims(self):
        valid = export_lods(self.chain, self.root / 'out', name='ball')
        self.assertIsNone(valid['source'])
        validate_lods(dict(copy.deepcopy(valid), extensions=[]))
        self.assertEqual([triangle_target(count, .5) for count in (1, 2, 2001)], [1, 1, 1001])

        def broken(code, change):
            record = copy.deepcopy(valid)
            change(record)
            return self.refuses(code, lambda: validate_lods(record))

        def part(**values):
            return lambda record: record['levels'][1]['meshes'][0].update(values)

        def level(**values):
            return lambda record: record['levels'][1].update(values)

        for change in (level(level=2), level(target_ratio=1.), level(target_ratio=.1), level(triangle_ratio=.9),
                       level(max_error_m=0.), level(target_met=False), level(vertices=3), level(meshes=[]),
                       part(mesh='other'), part(watertight=False), part(two_manifold=False), part(target_met=False),
                       part(error_bound_m=0.), part(pinch_vertices=1),
                       lambda record: record['levels'][0].update(max_error_m=1.),
                       lambda record: record['levels'][1].update(file=record['levels'][0]['file'])):
            record = copy.deepcopy(valid)
            change(record)
            with self.assertRaises(RigError) as caught:
                validate_lods(record)
            self.assertIn(caught.exception.report['code'], ('MODEL3D_LOD_RECORD', 'MODEL3D_LOD_SCHEMA'))
        with self.subTest(case='closed source gains a boundary'):
            broken('MODEL3D_LOD_RECORD', part(boundary_edges=3, watertight=False))
        with self.subTest(case='both boundaries are empty'):
            broken('MODEL3D_LOD_RECORD', part(open_boundary_preserved=False))
        broken('RIG_NONFINITE', part(max_error_m=float('nan')))
        report = broken('MODEL3D_LOD_SCHEMA', lambda record: record.update({'private-key': 1}))
        self.assertNotIn('private-key', json.dumps(report))
        broken('MODEL3D_LOD_SCHEMA', lambda record: record['levels'][1]['file'].update(path='../model.glb'))

    def test_blender_failures_are_reported_without_its_output(self):
        geometry = self.chain.levels[0]
        tool = self.root / 'blender'
        tool.write_bytes(b'not a program')
        run = lambda executable: generate_lods(geometry, backend='blender', blender=str(executable))
        self.refuses('MODEL3D_LOD_BLENDER', lambda: run(self.root / 'missing'))
        self.refuses('MODEL3D_LOD_BLENDER', lambda: run(tool))
        secret = subprocess.CompletedProcess([], 1, b'', str(self.root).encode())
        with mock.patch.object(lod.subprocess, 'run', return_value=secret):
            report = self.refuses('MODEL3D_LOD_BLENDER', lambda: run(tool))
        self.assertNotIn(self.root.name, json.dumps(report))
        with mock.patch.object(lod.subprocess, 'run', side_effect=subprocess.TimeoutExpired('blender', 1)):
            self.assertTrue(self.refuses('MODEL3D_LOD_BLENDER', lambda: run(tool))['retryable'])


if os.environ.get('HATCH_BLENDER'):  # Defined only where the optional backend can really run.
    class BlenderTests(LodCase):
        def test_decimate_levels_are_measured_like_any_other(self):
            chain = generate_lods(Geometry([seamed_sphere()], [MATERIAL]), backend='blender')
            self.assertEqual(chain.record['tool']['name'], 'blender')
            self.assertIsNone(chain.record['settings']['seam_weight'])
            for level, record in zip(chain.levels[1:], chain.record['levels'][1:]):
                self.assertTrue(record['target_met'])
                self.assert_closed(level.meshes[0])
                self.assertTrue(0 < record['max_error_m'] <= record['error_bound_m'] < .1)
                chart = level.meshes[0].attributes['TEXCOORD_0']
                self.assertTrue(chart.min() > -.1 and chart.max() < 1.1)

        def test_decimate_refuses_positions_merged_by_float32_rounding(self):
            # With a one-face target Blender keeps the indices, but the two
            # normalized x coordinates near 0.6 round to the same float32.
            points = np.array([[-3., 0, 0], [0, 4, 0], [1e-8, 4, 0]])
            mesh = Mesh('thin', points, np.array([[0, 1, 2]]))
            self.refuses('MODEL3D_LOD_BLENDER', lambda: generate_lods(
                Geometry([mesh], [MATERIAL]), ratios=(.5,), backend='blender'))

        def test_decimate_beyond_the_error_limit_is_refused(self):
            self.refuses('MODEL3D_LOD_QUALITY', lambda: generate_lods(
                primitive('box').geometry(), ratios=(.4,), backend='blender'))


if __name__ == '__main__':
    unittest.main()
