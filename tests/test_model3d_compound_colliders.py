"""Tests for bounded compound collision proxy generation."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import model3d_compound_colliders
from model3d_compound_colliders import MAX_COMPOUND_CHILDREN, build_compound_collider
from model3d_geometry import box
from model3d_topology import face_components
from opencad_manifold import solid_measure_report
from physics_contracts import validate_contract
from rig_models import Geometry, Mesh


def _translated_box(name, offset, size=1.0):
    mesh = box(size, size, size, name=name)
    positions = mesh.positions + np.asarray(offset, dtype=np.float64)
    return Mesh(name, positions, mesh.triangles.copy(), name=name,
                region=mesh.region, source_node=mesh.source_node)


def _merge_meshes(name, meshes):
    positions = []
    triangles = []
    offset = 0
    for mesh in meshes:
        positions.append(mesh.positions)
        triangles.append(mesh.triangles + offset)
        offset += len(mesh.positions)
    return Mesh(name, np.vstack(positions), np.vstack(triangles), name=name)


def _encloses(proxy_mesh, points):
    low = proxy_mesh.positions.min(axis=0)
    high = proxy_mesh.positions.max(axis=0)
    return bool(np.all(points >= low) and np.all(points <= high))


def _inside_box(proxy_mesh, point):
    low = proxy_mesh.positions.min(axis=0)
    high = proxy_mesh.positions.max(axis=0)
    p = np.asarray(point, dtype=np.float64)
    return bool(np.all(p >= low) and np.all(p <= high))


def _flat_quad(name, offset=(0.0, 0.0, 0.0)):
    ox, oy, oz = offset
    positions = np.array([
        [ox, oy, oz],
        [ox + 1.0, oy, oz],
        [ox + 1.0, oy + 1.0, oz],
        [ox, oy + 1.0, oz],
    ], dtype=np.float64)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return Mesh(name, positions, triangles, name=name)


class Model3DCompoundColliderTests(unittest.TestCase):
    def test_separated_assembly_preserves_sources_transforms_and_gap(self):
        left = _translated_box('left-wing', (-3.0, 0.0, 0.0), size=1.0)
        right = _translated_box('right-wing', (3.0, 0.0, 0.0), size=1.0)
        left.source_node = 2
        right.source_node = 5
        left.region = 'port'
        right.region = 'starboard'
        geometry = Geometry([left, right], materials=[{}])
        left_tf = {'translation': [0.5, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0]}
        right_tf = {'translation': [0.0, 1.0, 0.0], 'rotation': [0.0, 0.0, 1.0, 0.0]}
        transforms = {'left-wing': left_tf, 'right-wing': right_tf}

        result = build_compound_collider(geometry, mode='part', transforms=transforms)

        # Mutate caller input to confirm returned transforms are independent copies.
        left_tf['translation'][0] = 999.0

        self.assertEqual(result['hull_count'], 2)
        self.assertEqual(result['mode'], 'part')
        self.assertEqual(result['shape']['type'], 'compound')
        self.assertNotIn('hull_count', result['shape'])
        self.assertEqual(len(result['shape']['children']), 2)
        validate_contract(result['shape'], 'ColliderShape')

        by_source = {entry['source_id']: entry for entry in result['children']}
        self.assertEqual(set(by_source), {'left-wing', 'right-wing'})
        self.assertEqual(by_source['left-wing']['transform']['translation'], [0.5, 0.0, 0.0])
        self.assertEqual(by_source['right-wing']['transform']['rotation'], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(by_source['left-wing']['source_node'], 2)
        self.assertEqual(by_source['right-wing']['region'], 'starboard')

        for src, child in ((left, by_source['left-wing']), (right, by_source['right-wing'])):
            self.assertTrue(_encloses(child['mesh'], src.positions))
            self.assertFalse(_inside_box(child['mesh'], [0.0, 0.0, 0.0]))
            self.assertEqual(child['component_index'], None)
            measured = solid_measure_report(child['mesh'])
            self.assertEqual(measured['topology']['boundary_edges'], [])
            self.assertAlmostEqual(child['volume_m3'], 1.0)
            self.assertIn('inertia_approx', child)

        self.assertAlmostEqual(result['total_volume_m3'], 2.0)
        self.assertEqual(result['total_vertices'], 16)
        self.assertEqual(result['total_triangles'], 24)

    def test_two_islands_in_one_mesh_split_in_component_mode_and_keep_gap(self):
        a = _translated_box('island-a', (-2.5, 0.0, 0.0), size=1.0)
        b = _translated_box('island-b', (2.5, 0.0, 0.0), size=1.0)
        combined = _merge_meshes('two-island-part', [a, b])
        geometry = Geometry([combined], materials=[{}])

        part_result = build_compound_collider(geometry, mode='part')
        self.assertEqual(part_result['hull_count'], 1)
        self.assertTrue(_inside_box(part_result['children'][0]['mesh'], [0.0, 0.0, 0.0]))

        comp_result = build_compound_collider(geometry, mode='component')
        self.assertEqual(comp_result['hull_count'], 2)
        self.assertEqual(comp_result['mode'], 'component')
        validate_contract(comp_result['shape'], 'ColliderShape')

        components = face_components(combined)
        self.assertEqual(len(components), 2)
        for comp_idx, (face_ids, child) in enumerate(zip(components, comp_result['children'])):
            self.assertEqual(child['source_id'], 'two-island-part')
            self.assertEqual(child['component_index'], comp_idx)
            v_ids = np.unique(combined.triangles[face_ids].ravel())
            self.assertTrue(_encloses(child['mesh'], combined.positions[v_ids]))
            self.assertFalse(_inside_box(child['mesh'], [0.0, 0.0, 0.0]))
            self.assertAlmostEqual(child['volume_m3'], 1.0)

        child_ids = [c['id'] for c in comp_result['children']]
        self.assertEqual(len(set(child_ids)), 2)

    def test_coincident_independently_indexed_parts_and_islands_stay_separate(self):
        p1 = _translated_box('coincident-a', (0.0, 0.0, 0.0), size=1.0)
        p2 = _translated_box('coincident-b', (0.0, 0.0, 0.0), size=1.0)

        part_result = build_compound_collider(Geometry([p1, p2], materials=[{}]), mode='part')
        self.assertEqual(part_result['hull_count'], 2)
        self.assertEqual([c['source_id'] for c in part_result['children']], ['coincident-a', 'coincident-b'])

        merged = _merge_meshes('coincident-merged', [p1, p2])
        comp_result = build_compound_collider(Geometry([merged], materials=[{}]), mode='component')
        self.assertEqual(comp_result['hull_count'], 2)
        for child in comp_result['children']:
            self.assertEqual(child['source_id'], 'coincident-merged')
            self.assertTrue(_encloses(child['mesh'], p1.positions))

    def test_deterministic_ordering_independent_of_input_order(self):
        part_a = _translated_box('alpha', (0.0, 0.0, 0.0))
        part_b = _translated_box('beta', (3.0, 0.0, 0.0))
        part_c = _translated_box('gamma', (6.0, 0.0, 0.0))

        first = build_compound_collider(Geometry([part_c, part_a, part_b], materials=[{}]), mode='part')
        second = build_compound_collider(Geometry([part_b, part_c, part_a], materials=[{}]), mode='part')

        self.assertEqual([c['source_id'] for c in first['children']], ['alpha', 'beta', 'gamma'])
        self.assertEqual(first['shape'], second['shape'])
        self.assertEqual(first['hull_count'], second['hull_count'])

    def test_rejects_more_than_64_parts_before_hull_generation(self):
        meshes = [_translated_box(f'part-{i:03d}', (float(i) * 3.0, 0.0, 0.0))
                  for i in range(MAX_COMPOUND_CHILDREN + 1)]
        geometry = Geometry(meshes, materials=[{}])

        with patch.object(model3d_compound_colliders, 'build_convex_collider',
                          wraps=model3d_compound_colliders.build_convex_collider) as mock_build:
            with self.assertRaisesRegex(ValueError, '64|children|limit|bound'):
                build_compound_collider(geometry, mode='part')
            self.assertEqual(mock_build.call_count, 0)

    def test_rejects_more_than_64_components_before_hull_generation(self):
        islands = [_translated_box(f'isl-{i:03d}', (float(i) * 3.0, 0.0, 0.0))
                   for i in range(MAX_COMPOUND_CHILDREN + 1)]
        combined = _merge_meshes('many-islands', islands)
        geometry = Geometry([combined], materials=[{}])

        with patch.object(model3d_compound_colliders, 'build_convex_collider',
                          wraps=model3d_compound_colliders.build_convex_collider) as mock_build:
            with self.assertRaisesRegex(ValueError, '64|children|limit|bound'):
                build_compound_collider(geometry, mode='component')
            self.assertEqual(mock_build.call_count, 0)

    def test_aggregate_budgets_are_enforced_across_children(self):
        a = _translated_box('box-a', (-2.0, 0.0, 0.0))
        b = _translated_box('box-b', (2.0, 0.0, 0.0))
        geometry = Geometry([a, b], materials=[{}])

        with self.assertRaisesRegex(ValueError, 'budget|limit|bound|exceed'):
            build_compound_collider(geometry, mode='part', limits={'vertices': 15})

        with self.assertRaisesRegex(ValueError, 'budget|limit|bound|exceed'):
            build_compound_collider(geometry, mode='part', limits={'triangles': 20})

        with self.assertRaisesRegex(ValueError, 'budget|limit|bound|exceed'):
            build_compound_collider(geometry, mode='part', limits={'memory_bytes': 128})

        exact = build_compound_collider(geometry, mode='part', limits={'vertices': 16, 'triangles': 24})
        self.assertEqual(exact['total_vertices'], 16)
        self.assertEqual(exact['total_triangles'], 24)

    def test_degenerate_child_is_rejected(self):
        good = _translated_box('good-part', (-3.0, 0.0, 0.0))
        flat = _flat_quad('flat-part', (3.0, 0.0, 0.0))

        with self.assertRaisesRegex(ValueError, 'flat-part|flat|extent|degenerate|hull'):
            build_compound_collider(Geometry([good, flat], materials=[{}]), mode='part')

        merged = _merge_meshes('mixed-mesh', [good, flat])
        with self.assertRaisesRegex(ValueError, 'mixed-mesh|flat|extent|degenerate|hull'):
            build_compound_collider(Geometry([merged], materials=[{}]), mode='component')

    def test_invalid_inputs_are_rejected(self):
        box_a = _translated_box('box-a', (0.0, 0.0, 0.0))
        box_dup = _translated_box('box-a', (2.0, 0.0, 0.0))
        geometry = Geometry([box_a], materials=[{}])

        with self.assertRaises(ValueError):
            build_compound_collider('not-a-geometry', mode='part')

        with self.assertRaises(ValueError):
            build_compound_collider(Geometry([], materials=[{}]), mode='part')

        with self.assertRaises(ValueError):
            build_compound_collider(geometry, mode='automatic')

        with self.assertRaises(ValueError):
            build_compound_collider(Geometry([box_a, box_dup], materials=[{}]), mode='part')

        with self.assertRaises(ValueError):
            build_compound_collider(geometry, mode='part', transforms={'unknown': {
                'translation': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0]}})

        with self.assertRaises(Exception):
            build_compound_collider(geometry, mode='part', transforms={'box-a': {
                'translation': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 0.0]}})

        empty_tris = Mesh('empty-tris', box_a.positions.copy(),
                          np.empty((0, 3), dtype=np.int64), name='empty-tris')
        with self.assertRaises(ValueError):
            build_compound_collider(Geometry([empty_tris], materials=[{}]), mode='component')


if __name__ == '__main__':
    unittest.main()
