import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from retopo_quad import audit_quad_quality, optimize_quad_flow


def edge_uses(faces):
    uses = {}
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((a, b)))
            uses[edge] = uses.get(edge, 0) + 1
    return uses


def curved_grid(size=8):
    positions = [(float(x), float(y), 0.015*(x*x+y*y) + 0.004*x*y)
                 for y in range(size) for x in range(size)]
    triangles = []
    for y in range(size-1):
        for x in range(size-1):
            a, b = y*size+x, y*size+x+1
            d, c = (y+1)*size+x, (y+1)*size+x+1
            if (x+y) % 2:
                triangles.extend(((a,b,d), (b,c,d)))
            else:
                triangles.extend(((a,b,c), (a,c,d)))
    return positions, triangles


class QuadQualityTests(unittest.TestCase):
    def check_order(self, count, faces):
        result = audit_quad_quality(count, faces)
        self.assertEqual(result, audit_quad_quality(count, list(reversed(faces))))
        return result

    def test_open_grid(self):
        faces = [(y*3+x, y*3+x+1, (y+1)*3+x+1, (y+1)*3+x)
                 for y in range(2) for x in range(2)]
        r = self.check_order(9, faces)
        self.assertEqual((r['polygon_count'], r['quad_fraction']), (4, 1.0))
        self.assertEqual(r['boundary_vertices'], [0, 1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(r['interior_valence_four_ratio'], 1.0)
        self.assertEqual(r['singularity_poles'], [])
        self.assertEqual((r['nonmanifold_edge_count'], r['nonmanifold_vertex_count']), (0, 0))

    def test_cube_and_mixed(self):
        cube = [(0,1,2,3), (4,7,6,5), (0,4,5,1),
                (1,5,6,2), (2,6,7,3), (3,7,4,0)]
        r = self.check_order(8, cube)
        self.assertEqual(r['boundary_vertices'], [])
        self.assertEqual(r['interior_valence_four_ratio'], 0.0)
        self.assertEqual(r['singularity_poles'], list(range(8)))
        r = self.check_order(5, [(0,1,2,3), (1,4,2)])
        self.assertEqual(r['quad_fraction'], 0.5)
        self.assertEqual(r['interior_valence_four_ratio'], 0.0)
        self.assertEqual(r['singularity_poles'], [])

    def test_nonmanifold_and_bow_tie(self):
        r = self.check_order(5, [(0,1,2), (1,0,3), (0,1,4)])
        self.assertEqual(r['nonmanifold_edges'], [[0, 1]])
        self.assertEqual(r['nonmanifold_vertices'], [0, 1])
        r = self.check_order(5, [(0,1,2), (0,3,4)])
        self.assertEqual(r['nonmanifold_vertices'], [0])
        self.assertEqual(r['nonmanifold_edge_count'], 0)
        self.assertEqual(r['singularity_poles'], [])

    def test_closed_disconnected_fans(self):
        cube = [(0,1,2,3), (4,7,6,5), (0,4,5,1),
                (1,5,6,2), (2,6,7,3), (3,7,4,0)]
        second = [tuple(0 if v == 0 else v + 7 for v in face) for face in cube]
        r = self.check_order(15, cube + second)
        self.assertEqual(r['nonmanifold_vertices'], [0])
        self.assertEqual(r['boundary_vertices'], [])
        self.assertNotIn(0, r['singularity_poles'])
        self.assertEqual(len(r['singularity_poles']), 14)


    def test_curved_grid_optimization_is_stable_and_preserves_surface_contracts(self):
        positions, triangles = curved_grid()
        original_positions = [tuple(p) for p in positions]
        source_edges = edge_uses(triangles)
        boundary = {edge for edge, uses in source_edges.items() if uses == 1}
        protected = ((2, 10),)
        first = optimize_quad_flow(len(positions), positions, triangles,
                                   protected_edges=protected, work_budget=5000)
        second = optimize_quad_flow(len(positions), positions, triangles,
                                    protected_edges=protected, work_budget=5000)
        self.assertEqual(first, second)
        self.assertEqual(positions, original_positions)
        self.assertGreaterEqual(first['after']['quad_fraction'], 0.90)
        self.assertGreaterEqual(first['after']['interior_valence_four_ratio'], 0.80)
        self.assertEqual(first['after']['nonmanifold_edge_count'], 0)
        self.assertLessEqual(first['after']['nonmanifold_edge_count'],
                             first['before']['nonmanifold_edge_count'])
        self.assertLessEqual(first['work_used'], 5000)
        out_edges = edge_uses(first['faces'])
        self.assertEqual({edge for edge, uses in out_edges.items() if uses == 1}, boundary)
        self.assertIn(tuple(sorted(protected[0])), out_edges)

    def test_irregular_patch_improves_initial_pairing_metrics(self):
        positions, triangles = curved_grid(5)
        # Distort a small patch enough to perturb the greedy pairing scores.
        positions[12] = (2.0, 2.0, 0.37)
        positions[13] = (3.0, 2.0, -0.21)
        result = optimize_quad_flow(len(positions), positions, triangles, work_budget=5000)
        self.assertTrue(
            result['after']['quad_fraction'] > result['before']['quad_fraction']
            or result['after']['interior_valence_four_ratio'] >
            result['before']['interior_valence_four_ratio'])
        self.assertEqual(result['after']['nonmanifold_edge_count'], 0)
        self.assertLessEqual(result['work_used'], 5000)
        self.assertTrue(all(len(face) in (3, 4) for face in result['faces']))

    def test_optimization_rejects_invalid_work_budget(self):
        positions, triangles = curved_grid(2)
        for budget in (0, -1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                optimize_quad_flow(len(positions), positions, triangles, work_budget=budget)

    def test_budget(self):
        with self.assertRaises(ValueError):
            audit_quad_quality(3, [(0, 1, 2)] * 333334)

    def test_empty_and_invalid(self):
        r = audit_quad_quality(3, [])
        self.assertEqual((r['quad_fraction'], r['interior_valence_four_ratio']), (0.0, 0.0))
        self.assertEqual(r['isolated_vertices'], [0, 1, 2])
        for count, faces in [(3, [(0,1,3)]), (3, [(0,1,-1)]), (3, [(0,1,True)]),
                             (3, [(0,1,1)]), (3, [(0,1)]), (-1, []),
                             (10**12, []), (3, [tuple(range(257))])]:
            with self.subTest(count=count, faces=faces), self.assertRaises(ValueError):
                audit_quad_quality(count, faces)


if __name__ == '__main__':
    unittest.main()
