"""Preparation of mass-balanced fracture geometry; no solver is run here."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from model3d_geometry import box
from rig_models import Mesh
from physics_fracture import prepare_fracture
from vfx_particle_mesh import fracture_convex
from physics_contracts import validate_contract


def volume(mesh):
    p = mesh.positions[mesh.triangles]
    return float(np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def shifted_box():
    base = box(4, 2, 2)
    offset = np.array([7., -3., 5.])
    return Mesh('crate', base.positions + offset, base.triangles), offset


class PhysicsFracturePreparationTests(unittest.TestCase):
    def prepare(self, mesh=None, seeds=None, **kwargs):
        mesh = mesh or shifted_box()[0]
        seeds = seeds or [[6., -3., 5.], [8.5, -3., 5.]]
        return prepare_fracture(mesh, seeds, source_id='crate', total_mass=12., **kwargs)

    def test_asymmetric_split_preserves_world_geometry_mass_and_center(self):
        mesh, source_center = shifted_box()
        seeds = [[6., -3., 5.], [8.5, -3., 5.]]
        result = self.prepare(mesh, seeds)
        reference = fracture_convex(mesh, seeds, impulse=0.)
        fragments = result['fragments']
        self.assertEqual(len(fragments), 2)
        self.assertAlmostEqual(sum(f['mass'] for f in fragments), 12., places=10)
        self.assertNotAlmostEqual(fragments[0]['mass'], fragments[1]['mass'], places=5)
        total_volume = 0.
        weighted_center = np.zeros(3)
        for fragment in fragments:
            shard = fragment['mesh']
            translation = np.asarray(fragment['placement_transform']['translation'])
            world = shard.positions + translation
            total_volume += fragment['volume']
            weighted_center += fragment['volume'] * translation
            self.assertTrue(np.allclose(fragment['center_of_mass'], [0., 0., 0.], atol=1e-10))
            reference_vertices = np.asarray(reference[fragment['seed_index']].mesh.positions)
            self.assertEqual(world.shape, reference_vertices.shape)
            world_order = np.lexsort((world[:, 2], world[:, 1], world[:, 0]))
            reference_order = np.lexsort((reference_vertices[:, 2], reference_vertices[:, 1], reference_vertices[:, 0]))
            np.testing.assert_allclose(world[world_order], reference_vertices[reference_order], rtol=0, atol=1e-12)
            self.assertAlmostEqual(volume(shard), fragment['volume'], places=10)
            self.assertTrue(np.all(np.isfinite(world)))
            self.assertTrue(np.all(world >= np.array([5., -4., 4.]) - 1e-10))
            self.assertTrue(np.all(world <= np.array([9., -2., 6.]) + 1e-10))
            collider = fragment['collider']
            self.assertEqual(collider['type'], 'convex-hull')
            self.assertEqual(collider['source'], 'crate')
            validate_contract(collider, 'ColliderShape')
            self.assertGreaterEqual(len(collider['vertices']), 4)
            self.assertGreaterEqual(len(collider['triangles']), 4)
            self.assertTrue(np.all(np.isfinite(collider['vertices'])))
        self.assertAlmostEqual(total_volume, 16., places=8)
        self.assertTrue(np.allclose(weighted_center / total_volume, source_center, atol=1e-10))
        self.assertEqual(result['source_to_fragments'], [{'source': 'crate', 'fragments': [f['id'] for f in fragments]}])

    def test_ids_and_mapping_are_repeatable(self):
        first, second = self.prepare(), self.prepare()
        self.assertEqual([f['id'] for f in first['fragments']], [f['id'] for f in second['fragments']])
        self.assertEqual(first['source_to_fragments'], second['source_to_fragments'])

    def test_authored_velocity_is_distinct_from_break_evidence(self):
        result = self.prepare(initial_velocities=[[1, 0, 0], [0, 0, 0]])
        for fragment, expected in zip(result['fragments'], ([1, 0, 0], [0, 0, 0])):
            self.assertEqual(fragment['initial_linear_velocity'], expected)
            self.assertIsNone(fragment.get('break_evidence'))

        seeds = [[6., -3., 5.], [8.5, -3., 5.]]
        inferred = self.prepare(seeds=seeds, impulse=2.0)
        clipping_velocities = fracture_convex(shifted_box()[0], seeds, impulse=2.0)
        for fragment, piece in zip(inferred['fragments'], clipping_velocities):
            np.testing.assert_allclose(fragment['initial_linear_velocity'], piece.velocity)
            self.assertIsNone(fragment.get('break_evidence'))

    def test_invalid_mass_degenerate_mesh_and_budget_reject(self):
        mesh, _ = shifted_box()
        for mass in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                prepare_fracture(mesh, [[6., -3., 5.], [8.5, -3., 5.]], source_id='crate', total_mass=mass)
        flat = Mesh('flat', np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.]]),
                    np.array([[0, 1, 2], [1, 3, 2]]))
        with self.assertRaises(ValueError):
            prepare_fracture(flat, [[.25, .25, 0]], source_id='flat', total_mass=1.)
        with self.assertRaises(ValueError):
            prepare_fracture(mesh, [[6., -3., 5.], [8.5, -3., 5.]], source_id='crate',
                             total_mass=12., budgets={'fragments': 1})


if __name__ == '__main__':
    unittest.main()
