"""Analytic real-mesh tests for explicit bounded topology operations."""
import copy
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError
from rig_models import Geometry, Mesh, load_geometry, save_geometry
from model3d_topology import (clean_mesh, face_components, fill_planar_hole,
                              orient_mesh, shade_mesh, subdivide_mesh, topology_report)


def tetra():
    return Mesh('tetra', np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], float),
                np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]], np.int64),
                name='Authored shell', region='body', source_node=7)


def volume(mesh):
    p, t = mesh.positions, mesh.triangles
    return np.sum(p[t[:,0]] * np.cross(p[t[:,1]], p[t[:,2]])) / 6


class TopologyTests(unittest.TestCase):
    def assertCode(self, code, operation):
        with self.assertRaises(RigError) as error:
            operation()
        self.assertEqual(error.exception.report['code'], code)

    def test_closed_tetra_report(self):
        mesh = tetra(); result = topology_report(mesh)
        self.assertEqual(result['boundary_edges'], [])
        self.assertEqual(result['nonmanifold_edges'], [])
        self.assertEqual(result['inconsistent_edges'], [])
        self.assertEqual(result['face_components'], [[0,1,2,3]])
        self.assertEqual(result['duplicate_positions'], 0)
        self.assertEqual(result['degenerate_faces'], [])

    def test_open_boundary_duplicate_degenerate_and_isolated(self):
        mesh = tetra()
        mesh.positions = np.concatenate((mesh.positions, [[0,0,0], [8,9,10]]))
        mesh.triangles = np.array([[0,2,1],[1,2,0],[0,0,1]])
        result = topology_report(mesh)
        self.assertEqual(result['duplicate_positions'], 1)
        self.assertEqual(result['duplicate_faces'], 1)
        self.assertEqual(result['degenerate_faces'], [2])
        self.assertEqual(result['isolated_vertices'], [3,4,5])
        self.assertTrue(result['nonmanifold_edges'])

    def test_components_touching_at_vertex_remain_face_separate(self):
        mesh = Mesh('two', np.array([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]], float),
                    np.array([[0,1,2],[0,3,4]]))
        self.assertEqual([x.tolist() for x in face_components(mesh)], [[0],[1]])

    def test_crossing_at_shared_corner_is_not_a_topology_finding(self):
        mesh = Mesh('corner', np.array([[0,0,0], [4,0,0], [0,4,0],
                                        [2,2,1], [2,2,-1]], float),
                    np.array([[0,1,2], [0,3,4]]))
        result = topology_report(mesh)
        self.assertEqual(result['nonmanifold_edges'], [])
        self.assertEqual(result['inconsistent_edges'], [])
        self.assertEqual(result['duplicate_faces'], 0)
        self.assertEqual(result['duplicate_positions'], 0)
        self.assertEqual(result['degenerate_faces'], [])
        self.assertIn('unavailable', result['self_intersections'])

    def test_cleanup_requires_explicit_policy_and_keeps_semantics(self):
        mesh = tetra(); mesh.positions = np.concatenate((mesh.positions, [[4,5,6]]))
        mesh.triangles = np.concatenate((mesh.triangles, [[0,1,2],[0,0,1]]))
        baseline = copy.deepcopy(mesh)
        unchanged = clean_mesh(mesh)
        self.assertEqual(len(unchanged.triangles), 6)
        clean = clean_mesh(mesh, remove_degenerate=True, remove_duplicate_faces=True, remove_unused_vertices=True)
        np.testing.assert_array_equal(clean.triangles, tetra().triangles)
        np.testing.assert_array_equal(clean.positions, tetra().positions)
        np.testing.assert_array_equal(mesh.triangles, baseline.triangles)
        self.assertEqual((clean.name, clean.region, clean.source_node), ('Authored shell','body',7))
        clean.positions[0,0] = 44
        self.assertEqual(mesh.positions[0,0], 0)

    def test_cleanup_never_deletes_entire_mesh(self):
        mesh = Mesh('line', np.array([[0,0,0],[1,0,0],[2,0,0]], float), np.array([[0,1,2]]))
        self.assertCode('MODEL3D_TOPOLOGY_EMPTY', lambda: clean_mesh(mesh, remove_degenerate=True))

    def test_exact_weld_preserves_uv_and_morph_seams(self):
        mesh = Mesh('seams', np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[0,0,0]], float),
                    np.array([[0,1,2],[3,1,2],[4,1,2]]),
                    attributes={'TEXCOORD_0':np.array([[0,0],[1,0],[0,1],[1,1],[0,0]],float)},
                    morphs={'smile':{'POSITION':np.zeros((5,3))}}, morph_defaults={'smile':.5})
        result = clean_mesh(mesh, weld_exact_vertices=True)
        self.assertEqual(len(result.positions), 4)
        np.testing.assert_array_equal(result.triangles, [[0,1,2],[3,1,2],[0,1,2]])
        self.assertEqual(result.morph_defaults, {'smile':.5})
        result.morph_defaults['smile'] = 1
        self.assertEqual(mesh.morph_defaults, {'smile': .5})
        mesh.morphs['smile']['POSITION'][4] = [0,0,.1]
        self.assertEqual(len(clean_mesh(mesh,weld_exact_vertices=True).positions),5)

    def test_orient_repairs_one_flipped_face_and_outward(self):
        mesh = tetra(); mesh.triangles[2] = mesh.triangles[2,::-1]
        self.assertTrue(topology_report(mesh)['inconsistent_edges'])
        result = orient_mesh(mesh, outward=True)
        self.assertEqual(topology_report(result)['inconsistent_edges'], [])
        self.assertAlmostEqual(volume(result), 1/6)
        self.assertTrue(topology_report(mesh)['inconsistent_edges'])
        reversed_mesh = tetra(); reversed_mesh.triangles = reversed_mesh.triangles[:,::-1]
        self.assertGreater(volume(orient_mesh(reversed_mesh,outward=True)),0)

    def test_outward_preserves_volume_sign_below_binary64_range(self):
        import model3d_topology as topology

        mesh = tetra()
        mesh.positions[2, 1] = mesh.positions[3, 2] = 1e-170
        outward = mesh.triangles.copy()
        mesh.triangles = outward[:, [0, 2, 1]]
        self.assertEqual(topology_report(mesh)['degenerate_faces'], [])
        np.testing.assert_array_equal(orient_mesh(mesh, outward=True).triangles, outward)
        scaling = topology._scaled_positions
        with mock.patch.object(topology, '_scaled_positions',
                               side_effect=lambda p: scaling(p).astype(np.float64)):
            np.testing.assert_array_equal(orient_mesh(mesh, outward=True).triangles, outward)
        np.testing.assert_array_equal(mesh.triangles, outward[:, [0, 2, 1]])

    def test_outward_rejects_closed_nondegenerate_zero_volume(self):
        mesh = tetra()
        mesh.positions[3] = [0.25, 0.25, 0]
        self.assertEqual(topology_report(mesh)['degenerate_faces'], [])
        self.assertCode('MODEL3D_TOPOLOGY_ORIENTATION', lambda: orient_mesh(mesh, outward=True))

    def test_outward_rejects_coplanar_shell_at_subtraction_overflow(self):
        mesh = tetra()
        limit = np.finfo(np.longdouble).max * np.longdouble('0.8')
        spacing = np.spacing(limit)
        base = np.array([limit, limit, limit, -limit])
        x = base + spacing * np.array([14, 5, 0, -10])
        y = base + spacing * np.array([-8, -19, -17, -20])
        mesh.positions = np.stack((x, y, x - y), axis=-1)
        self.assertTrue(np.isfinite(mesh.positions).all())
        self.assertEqual(topology_report(mesh)['degenerate_faces'], [])
        self.assertCode('MODEL3D_TOPOLOGY_ORIENTATION', lambda: orient_mesh(mesh, outward=True))

    def test_outward_rejects_large_coplanar_shell_with_rounding_residual(self):
        mesh = tetra()
        mesh.positions[:] = [[0, 0, 0], [2, 0, 6], [0, 3, -6], [1, 1, 1]]
        mesh = subdivide_mesh(mesh, levels=2)
        report = topology_report(mesh)
        self.assertEqual(len(mesh.triangles), 64)
        self.assertEqual(report['degenerate_faces'], [])
        self.assertEqual(report['boundary_edges'], [])
        self.assertCode('MODEL3D_TOPOLOGY_ORIENTATION', lambda: orient_mesh(mesh, outward=True))

    def test_outward_accepts_large_anisotropic_shell_with_clear_sign(self):
        import model3d_topology as topology

        mesh = tetra()
        mesh.positions[2, 1] = mesh.positions[3, 2] = 1e-100
        mesh = subdivide_mesh(mesh, levels=2)
        outward = mesh.triangles.copy()
        mesh.triangles = outward[:, [0, 2, 1]]
        self.assertEqual(len(mesh.triangles), 64)
        scaling = topology._scaled_positions
        with mock.patch.object(topology, '_scaled_positions',
                               side_effect=lambda p: scaling(p).astype(np.float64)):
            np.testing.assert_array_equal(orient_mesh(mesh, outward=True).triangles, outward)

    def test_outward_resolves_large_thin_shell_with_binary64(self):
        mesh = tetra()
        # The positive determinant is width**2, from cancellation between
        # terms of order one. Dyadic coordinates keep subdivision exact.
        width = 2.0**-24
        mesh.positions[1:] = [[1, 1, 1], [1, 1 + width, 1], [1, 1, 1 + width]]
        mesh = subdivide_mesh(mesh, levels=3)
        outward = mesh.triangles.copy()
        inward = outward[:, [0, 2, 1]]
        self.assertEqual(len(outward), 256)

        with mock.patch.object(np, 'longdouble', np.float64):
            for winding in (outward, inward):
                mesh.triangles = winding.copy()
                result = orient_mesh(mesh, outward=True)
                np.testing.assert_array_equal(result.triangles, outward)
                np.testing.assert_array_equal(mesh.triangles, winding)

    def test_outward_translates_distant_integers_before_rounding(self):
        base = 2**60
        mesh = tetra()
        outward = mesh.triangles.copy()
        inward = outward[:, [0, 2, 1]]
        with mock.patch.object(np, 'longdouble', np.float64):
            for dtype, offset, a, b, determinant in (
                (np.int64, base, (base + 127, 1, 0), (base + 129, 2, 0), 125),
                (np.int64, base, (2 * base, base, base), (base + 2, 1, 0), -base),
                (np.uint64, 2**63 - 128, (2**63 - 1, 2, 0), (2**63 + 1, 1, 0), -131),
                (np.int64, -2**63, (2**63 - 1, 1, 0), (-2**63, 2, 0), 2 * (2**64 - 1)),
            ):
                with self.subTest(dtype=dtype, offset=offset, determinant=determinant):
                    mesh.positions = np.array([(offset, 0, 0), a, b, (offset, 0, 1)], dtype=dtype)
                    expected = outward if determinant > 0 else inward
                    for winding in (outward, inward):
                        mesh.triangles = winding.copy()
                        np.testing.assert_array_equal(orient_mesh(mesh, outward=True).triangles, expected)

    def test_open_or_nonmanifold_orientation_rejected(self):
        mesh=tetra();mesh.triangles=mesh.triangles[:3]
        self.assertCode('MODEL3D_TOPOLOGY_ORIENTATION', lambda: orient_mesh(mesh,outward=True))
        mesh.triangles=np.concatenate((mesh.triangles,mesh.triangles[:1]))
        self.assertCode('MODEL3D_TOPOLOGY_ORIENTATION', lambda: orient_mesh(mesh))

    def test_reorientation_rejects_directional_frames(self):
        mesh=tetra();mesh.triangles[0]=mesh.triangles[0,::-1]
        mesh.attributes['TANGENT']=np.tile([1.,0,0,1],(4,1))
        self.assertCode('MODEL3D_TOPOLOGY_ATTRIBUTE', lambda: orient_mesh(mesh))

    def test_tiny_geometry_does_not_use_absolute_degeneracy(self):
        mesh=tetra();mesh.positions *= 1e-200
        self.assertEqual(topology_report(mesh)['degenerate_faces'], [])
        oriented=orient_mesh(mesh,outward=True)
        self.assertEqual(topology_report(oriented)['inconsistent_edges'], [])
        self.assertTrue(np.isfinite(shade_mesh(mesh).attributes['NORMAL']).all())

    def test_subdivision_is_actual_four_faces_and_preserves_volume(self):
        mesh=tetra();mesh.attributes['TEXCOORD_0']=np.array([[0,0],[1,0],[0,1],[1,1]],float)
        result=subdivide_mesh(mesh,levels=1.0)
        self.assertEqual(len(result.positions),10)
        self.assertEqual(len(result.triangles),16)
        self.assertAlmostEqual(volume(result),volume(mesh))
        self.assertEqual(topology_report(result)['boundary_edges'],[])
        self.assertEqual(topology_report(result)['inconsistent_edges'],[])
        self.assertEqual(len(result.attributes['TEXCOORD_0']),10)
        self.assertEqual(len(mesh.positions),4)
        self.assertEqual(result.name,mesh.name)

    def test_subdivision_rebuilds_normals_from_children(self):
        mesh = tetra()
        mesh.attributes['NORMAL'] = np.tile([0., 0., 1.], (4, 1))
        result = subdivide_mesh(mesh)
        np.testing.assert_allclose(result.attributes['NORMAL'], shade_mesh(result).attributes['NORMAL'])
        np.testing.assert_allclose(result.attributes['NORMAL'][0], np.full(3, -1 / np.sqrt(3)))

    def test_large_finite_midpoints_do_not_overflow(self):
        mesh=tetra();mesh.positions=(mesh.positions*.05+.9)*1e308
        result=subdivide_mesh(mesh)
        self.assertTrue(np.isfinite(result.positions).all())

    def test_subdivision_widens_instead_of_reversing_subnormal_children(self):
        triangles = np.array([[0, 1, 2]])
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                unit = np.finfo(dtype).smallest_subnormal
                mesh = Mesh('subnormal', np.array([[0, 0, 0], [1, 2, 0], [6, 3, 0]], dtype) * unit,
                            triangles)
                with mock.patch.object(np, 'longdouble', np.float64):
                    if dtype == np.float64:
                        self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))
                        continue
                    result = subdivide_mesh(mesh)
                self.assertEqual(result.positions.dtype, np.dtype(np.float64))
                points = result.positions[result.triangles] / float(unit)
                a, b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
                np.testing.assert_array_equal(np.cross(a, b)[:, 2], [-2.25] * 4)
                self.assertEqual(subdivide_mesh(mesh).positions.dtype, np.dtype(np.float64))

    def test_subdivision_widens_when_a_child_is_perpendicular(self):
        unit = np.finfo(np.float32).smallest_subnormal
        # At float32 precision, rounding gives the third child a cross
        # of (1, -1, 0), perpendicular to the parent's (-1, -1, 1).
        mesh = Mesh('perpendicular', np.array([[0, 0, 0], [1, 1, 2], [1, 2, 3]], np.float32) * unit,
                    np.array([[0, 1, 2]]))
        result = subdivide_mesh(mesh)
        self.assertEqual(result.positions.dtype, np.dtype(np.float64))
        points = result.positions[result.triangles] / float(unit)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        np.testing.assert_array_equal(normals, np.tile([-0.25, -0.25, 0.25], (4, 1)))

    def test_subdivision_exact_boundary_budget_and_negative(self):
        self.assertEqual(len(subdivide_mesh(tetra(),limits={'vertices':10,'triangles':16}).positions),10)
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT',lambda:subdivide_mesh(tetra(),limits={'vertices':9}))
        for bad in (True,1.1,float('inf'),float('nan'),-1,9,10**1000):
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',lambda:subdivide_mesh(tetra(),levels=bad))
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT',lambda:topology_report(tetra(),limits={'memory_bytes':64}))
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT',lambda:topology_report(tetra(),limits={'vertices':True}))
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT',lambda:topology_report(tetra(),limits={'vertices':10**1000}))

    def test_subdivision_morph_tangent_not_silently_dropped(self):
        mesh=tetra();mesh.morphs={'x':{'POSITION':np.zeros((4,3))}}
        self.assertCode('MODEL3D_TOPOLOGY_ATTRIBUTE',lambda:subdivide_mesh(mesh))
        np.testing.assert_array_equal(subdivide_mesh(mesh,levels=0).morphs['x']['POSITION'],mesh.morphs['x']['POSITION'])

    def test_flat_and_smooth_normals_preserve_split_indices_and_values(self):
        mesh=tetra();mesh.attributes['TEXCOORD_0']=np.array([[0,0],[1,0],[0,1],[1,1]],float)
        flat=shade_mesh(mesh,mode='flat'); smooth=shade_mesh(mesh,mode='smooth')
        self.assertEqual(len(flat.positions),12)
        self.assertEqual(len(smooth.positions),4)
        for tri in flat.triangles:
            np.testing.assert_allclose(flat.attributes['NORMAL'][tri],np.tile(flat.attributes['NORMAL'][tri[0]],(3,1)))
        np.testing.assert_allclose(np.linalg.norm(smooth.attributes['NORMAL'],axis=1),1)
        np.testing.assert_array_equal(flat.attributes['TEXCOORD_0'],mesh.attributes['TEXCOORD_0'][mesh.triangles.reshape(-1)])
        self.assertNotIn('NORMAL',mesh.attributes)

    def test_hole_cap_is_explicit_planar_and_source_immutable(self):
        mesh=tetra();mesh.triangles=mesh.triangles[:3]
        result=fill_planar_hole(mesh,[1.,2.,3.])
        self.assertEqual(topology_report(result)['boundary_edges'],[])
        self.assertEqual(topology_report(result)['inconsistent_edges'],[])
        self.assertAlmostEqual(volume(result),1/6)
        self.assertEqual(len(mesh.triangles),3)
        self.assertEqual(len(result.positions),4)

    def test_hole_cap_preserves_one_unit_integer_plane_offset(self):
        mesh = tetra()
        mesh.triangles = mesh.triangles[:3]
        with mock.patch.object(np, 'longdouble', np.float64):
            for dtype, base in ((np.int64, 2**60), (np.uint64, 2**63 - 1)):
                with self.subTest(dtype=dtype):
                    mesh.positions = np.array([[base, 0, 0], [base + 1, 0, 0],
                                               [base + 1, 1, 0], [base + 1, 0, 1]], dtype=dtype)
                    result = fill_planar_hole(mesh, [1, 2, 3])
                    np.testing.assert_array_equal(result.triangles, tetra().triangles)
                    np.testing.assert_array_equal(result.positions, mesh.positions)
                    self.assertEqual(topology_report(result)['boundary_edges'], [])

    def test_hole_cap_preserves_other_open_component(self):
        mesh=tetra();mesh.triangles=mesh.triangles[:3]
        # An unrelated component below the cap plane stays open and untouched.
        mesh.positions=np.concatenate((mesh.positions,[[.1,.1,.1],[.2,.1,.1],[.1,.2,.1]]))
        mesh.triangles=np.concatenate((mesh.triangles,[[4,5,6]]))
        result=fill_planar_hole(mesh,[1,2,3])
        self.assertEqual(len(topology_report(result)['boundary_edges']),3)
        np.testing.assert_array_equal(result.triangles[3],[4,5,6])

    def test_hole_cap_rejects_nonboundary_nonplanar_and_crossing_plane(self):
        mesh=tetra()
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[0,1,2]))
        mesh.triangles=mesh.triangles[:3]
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[1,2,2]))
        mesh.positions=np.concatenate((mesh.positions,[[1,1,1]]))
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[1,2,3]))

    def test_quad_cap_convex_planarity_and_budget_boundaries(self):
        mesh=Mesh('open-box',np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                                     [0,0,1],[1,0,1],[1,1,1],[0,1,1]],float),
                  np.array([[0,2,1],[0,3,2],[0,1,5],[0,5,4],[1,2,6],[1,6,5],
                            [2,3,7],[2,7,6],[3,0,4],[3,4,7]]))
        capped=fill_planar_hole(mesh,[4,5,6,7],limits={'triangles':12})
        self.assertAlmostEqual(volume(capped),1)
        self.assertEqual(topology_report(capped)['boundary_edges'],[])
        with mock.patch('model3d_topology.copy.deepcopy') as copy_mesh:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: fill_planar_hole(mesh, [4, 5, 6, 7], limits={'triangles': 11}))
            copy_mesh.assert_not_called()
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[4,5,6,10**1000]))
        mesh.positions[6,2]=1.2
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[4,5,6,7]))
        mesh.positions[6]=[.25,.25,1]
        self.assertCode('MODEL3D_TOPOLOGY_HOLE',lambda:fill_planar_hole(mesh,[4,5,6,7]))

    def test_normals_do_not_fabricate_isolated_or_zero_surface_frames(self):
        mesh=tetra();mesh.positions=np.concatenate((mesh.positions,[[4,5,6]]))
        self.assertCode('MODEL3D_TOPOLOGY_NORMAL',lambda:shade_mesh(mesh))
        mesh=Mesh('zero',np.zeros((3,3)),np.array([[0,1,2]]))
        self.assertCode('MODEL3D_TOPOLOGY_NORMAL',lambda:shade_mesh(mesh))

    def test_smooth_normals_account_for_rounding_in_needle_faces(self):
        positions = np.array([
            [-0.8147856589556963, -0.8690582086433147, -0.913360358083056],
            [-0.3955349250325082, 0.8438842880411168, -0.3445077133529135],
            [-0.5525487775446615, 0.2023719975128297, -0.5575489603346203],
            [-0.5525487775446443, 0.20237199751289098, -0.5575489603345992],
        ])
        mesh = Mesh('needles', positions, np.array([[0, 1, 2], [1, 0, 3]]))
        # The sum of the crosses is the shared edge crossed with the tip
        # difference. The tips are close enough to subtract exactly.
        expected = np.cross(positions[1] - positions[0], positions[2] - positions[3])
        expected /= np.linalg.norm(expected)
        with mock.patch.object(np, 'longdouble', np.float64):
            normals = shade_mesh(mesh).attributes['NORMAL']
        np.testing.assert_allclose(normals[:2], np.tile(expected, (2, 1)), rtol=0, atol=1e-12)

    def test_smooth_normals_account_for_log_area_rounding(self):
        scale = 2.0**1000
        faces = np.array([[0, 1, 2], [0, 3, 1]])
        # Equal Z offsets cancel the Y components exactly. Include faces with
        # well-conditioned crosses to isolate error in the log-area weights.
        for a, relative_gap in ((2.0**-45, 100000 * 2.0**-52), (0.5, 2.0**-20)):
            c = a * (1 + relative_gap)
            positions = scale * np.array([[0, 0, 0], [1, 0, 0], [1, a, a/2], [1, c, a/2]])
            mesh = Mesh('large-faces', positions, faces)
            with mock.patch.object(np, 'longdouble', np.float64):
                normals = shade_mesh(mesh).attributes['NORMAL']
            np.testing.assert_array_equal(normals[:2], [[0, 0, -1]] * 2)

    def test_smooth_normals_use_full_area_weighted_integer_cross_products(self):
        # The two crosses are (0, 0, 2) and (6, -3, 0).
        positions = [[0, 0, 0], [1, 2, 0], [0, 2, 0], [0, 0, 3]]
        expected = np.array([6., -3., 2.]) / 7
        for dtype in (np.int64, np.float64):
            mesh = Mesh('weighted', np.array(positions, dtype), np.array([[0, 1, 2], [0, 1, 3]]))
            np.testing.assert_allclose(shade_mesh(mesh).attributes['NORMAL'][:2], [expected] * 2)

    def test_multiscale_disconnected_components_are_not_deleted(self):
        mesh=tetra(); tiny=tetra()
        tiny.positions=tiny.positions*1e-8+2
        mesh.positions=np.concatenate((mesh.positions,tiny.positions))
        mesh.triangles=np.concatenate((mesh.triangles,tiny.triangles+4))
        original_positions=mesh.positions.copy(); original_triangles=mesh.triangles.copy()
        self.assertEqual(topology_report(mesh)['degenerate_faces'],[])
        cleaned=clean_mesh(mesh,remove_degenerate=True,remove_unused_vertices=True)
        np.testing.assert_array_equal(cleaned.positions,original_positions)
        np.testing.assert_array_equal(cleaned.triangles,original_triangles)
        self.assertEqual(len(face_components(cleaned)),2)
        oriented=orient_mesh(mesh,outward=True)
        self.assertEqual(topology_report(oriented)['inconsistent_edges'],[])
        normals=shade_mesh(mesh).attributes['NORMAL']
        np.testing.assert_allclose(normals[:4],normals[4:],atol=1e-14)
        np.testing.assert_array_equal(mesh.positions,original_positions)
        np.testing.assert_array_equal(mesh.triangles,original_triangles)

    def test_degeneracy_does_not_delete_skinny_valid_triangle(self):
        mesh=Mesh('skinny',np.array([[0.,0,0],[1,0,0],[1,1e-300,0]]),np.array([[0,1,2]]))
        self.assertEqual(topology_report(mesh)['degenerate_faces'],[])
        self.assertEqual(len(clean_mesh(mesh,remove_degenerate=True).triangles),1)
        np.testing.assert_allclose(shade_mesh(mesh).attributes['NORMAL'],[[0,0,1]]*3)
        integer=Mesh('exact-int',np.array([[2**60,0,0],[2**60+1,0,0],[2**60+2,1,0]],np.int64),np.array([[0,1,2]]))
        self.assertEqual(topology_report(integer)['degenerate_faces'],[])
        integer.positions[2,1]=0
        self.assertEqual(topology_report(integer)['degenerate_faces'],[0])

    def test_many_components_orientation_scans_each_component_locally(self):
        import model3d_topology as topology
        base=tetra(); count=100
        mesh=Mesh('many',np.concatenate([base.positions+[i*2,0,0] for i in range(count)]),
                  np.concatenate([base.triangles+i*4 for i in range(count)]))
        original_edges=topology._edges
        visits=[]
        class CountedEdges(dict):
            def values(self):
                for refs in super().values():
                    visits.append(1)
                    yield refs
        with mock.patch.object(topology,'_edges',side_effect=lambda t:CountedEdges(original_edges(t))):
            with mock.patch.object(topology,'_scaled_positions',wraps=topology._scaled_positions) as scaling:
                result=orient_mesh(mesh,outward=True)
        self.assertEqual(len(result.triangles),count*4)
        self.assertLessEqual(len(visits),count*6*5)
        self.assertEqual(scaling.call_count,count)
        self.assertTrue(all(len(call.args[0])==4 for call in scaling.call_args_list))
        for faces in face_components(result):
            self.assertGreater(volume(Mesh('part',result.positions,result.triangles[faces])),0)

    def test_large_integer_offsets_preserve_subdivision_and_normals(self):
        for dtype, offset in ((np.int64, 2**60), (np.uint64, 2**63)):
            mesh = Mesh('offset', np.array([[offset + 1, 0, 0], [offset + 3, 0, 0],
                                            [offset + 1, 2, 0]], dtype=dtype),
                        np.array([[0, 1, 2]], dtype=dtype))
            np.testing.assert_array_equal(shade_mesh(mesh).attributes['NORMAL'], [[0, 0, 1]] * 3)
            subdivided = subdivide_mesh(mesh)
            self.assertEqual([int(x) for x in subdivided.positions[:, 0]],
                             [offset + 1, offset + 3, offset + 1, offset + 2, offset + 1, offset + 2])
            self.assertEqual(topology_report(subdivided)['degenerate_faces'], [])

    def test_integer_subdivision_preserves_representable_half_coordinates(self):
        offset = 2**60
        mesh = Mesh('offset', np.array([[offset, 0, 0], [offset + 1, 0, 0],
                                        [offset, 1, 0]], dtype=np.int64),
                    np.array([[0, 1, 2]], dtype=np.int64))
        if np.finfo(np.longdouble).nmant >= 61:
            subdivided = subdivide_mesh(mesh)
            np.testing.assert_array_equal(subdivided.positions[:, 0] - np.longdouble(offset),
                                          [0, 1, 0, .5, 0, .5])
            self.assertEqual(topology_report(subdivided)['degenerate_faces'], [])
        else:
            self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))
        mesh.positions = np.array([[2**64 - 2, 0, 0], [2**64 - 1, 0, 0],
                                   [2**64 - 2, 1, 0]], dtype=np.uint64)
        if np.finfo(np.longdouble).nmant >= 64:
            subdivided = subdivide_mesh(mesh)
            self.assertEqual(topology_report(subdivided)['degenerate_faces'], [])
        else:
            self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))

    def test_integer_subdivision_checks_mantissa_boundary_in_binary64(self):
        base = 2**52
        mesh = Mesh('midpoint', np.array([[base, 0, 0], [base - 1, 0, 0], [base, 1, 0]], np.int64),
                    np.array([[0, 1, 2]]))
        with mock.patch.object(np, 'longdouble', np.float64):
            result = subdivide_mesh(mesh)
            self.assertEqual(result.positions.dtype, np.dtype(np.float64))
            self.assertEqual(result.positions[3, 0] - base, -.5)
            mesh.positions[1, 0] = base + 1
            self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))

    def test_adjacent_float_midpoints_do_not_collapse_valid_children(self):
        for dtype in (np.float32, np.float64, np.longdouble):
            next_x = np.nextafter(dtype(1), dtype(2))
            mesh = Mesh('adjacent', np.array([[1, 0, 0], [next_x, 0, 0], [1, 1, 0]], dtype=dtype),
                        np.array([[0, 1, 2]]))
            if np.finfo(dtype).nmant < max(np.finfo(np.float64).nmant, np.finfo(np.longdouble).nmant):
                subdivided = subdivide_mesh(mesh)
                self.assertEqual(topology_report(subdivided)['degenerate_faces'], [])
                midpoint = subdivided.positions[3, 0]
                self.assertGreater(midpoint, 1)
                self.assertLess(midpoint, next_x)
            else:
                self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))
        mesh.positions = mesh.positions.astype(np.float32)
        mesh.positions[1, 0] = np.nextafter(np.float32(1), np.float32(2))
        self.assertCode('MODEL3D_TOPOLOGY_LIMIT', lambda: subdivide_mesh(mesh, limits={'memory_bytes': 9900}))

    def test_native_geometry_save_rejects_collapsed_subdivision(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                step = np.finfo(dtype).smallest_subnormal
                mesh = Mesh('subnormal', step * np.array([[0, 0, 0], [0, 2, 0], [2, 3, 0]], dtype=dtype),
                            np.array([[0, 1, 2]]))
                if dtype == np.float64 and np.finfo(np.longdouble).nmant == np.finfo(dtype).nmant:
                    self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))
                    continue
                subdivided = subdivide_mesh(mesh)
                self.assertEqual(len(subdivided.triangles), 4)
                self.assertEqual(topology_report(subdivided)['degenerate_faces'], [])
                root = Path(directory)
                geometry = Geometry([subdivided], [{}])
                if dtype == np.float64:
                    self.assertCode('RIG_GEOMETRY_PRECISION', lambda: save_geometry(root, geometry))
                    self.assertEqual(list(root.iterdir()), [])
                else:
                    descriptor = save_geometry(root, geometry)
                    restored, = load_geometry(root, descriptor).meshes
                    np.testing.assert_array_equal(restored.positions, subdivided.positions)
                    np.testing.assert_array_equal(restored.triangles, subdivided.triangles)
                    self.assertEqual(topology_report(restored)['degenerate_faces'], [])

    def test_native_geometry_save_rejects_reversed_winding(self):
        offset = 2**53
        positions = offset + np.array([[0, 1, 0], [1, 2, 0], [2, 4, 0]], dtype=np.int64)
        mesh = Mesh('winding', positions, np.array([[0, 1, 2], [0, 0, 1]]))
        geometry = Geometry([mesh], [{}])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertCode('RIG_GEOMETRY_PRECISION', lambda: save_geometry(root, geometry))
            self.assertEqual(list(root.iterdir()), [])

            # Rounded coordinates with the same winding and an existing
            # degenerate face can still be written and loaded.
            mesh.positions[1, :2] = [offset, offset + 3]
            descriptor = save_geometry(root, geometry)
            restored, = load_geometry(root, descriptor).meshes
            np.testing.assert_array_equal(restored.positions, mesh.positions.astype('<f8'))
            self.assertEqual(topology_report(restored)['degenerate_faces'], [1])

    def test_native_geometry_save_rejects_inexact_subdivision_uvs(self):
        offset = 2**60
        mesh = Mesh('uv', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]),
                    attributes={'TEXCOORD_0': np.array([[offset, 0], [offset + 1, 0], [offset, 1]],
                                                       dtype=np.int64)})
        if np.finfo(np.longdouble).nmant < 61:
            self.assertCode('MODEL3D_TOPOLOGY_PRECISION', lambda: subdivide_mesh(mesh))
            return
        subdivided = subdivide_mesh(mesh)
        self.assertEqual(subdivided.attributes['TEXCOORD_0'][3, 0] - offset, 0.5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            geometry = Geometry([subdivided], [{}])
            self.assertCode('RIG_GEOMETRY_PRECISION', lambda: save_geometry(root, geometry))
            self.assertEqual(list(root.iterdir()), [])

    def test_native_geometry_save_rejects_position_overflow(self):
        if np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp:
            self.skipTest('requires a floating dtype with greater range than float64')
        mesh = tetra()
        mesh.positions = mesh.positions.astype(np.longdouble)
        mesh.positions[0, 0] = np.finfo(np.longdouble).max
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertCode('RIG_GEOMETRY_PRECISION', lambda: save_geometry(root, Geometry([mesh], [{}])))
            self.assertEqual(list(root.iterdir()), [])

    def test_native_geometry_saves_exact_wide_vertex_data_as_float64(self):
        mesh = tetra()
        mesh.attributes['TEXCOORD_0'] = mesh.positions[:, :2].astype(np.longdouble)
        mesh.attributes['COLOR_0'] = np.ones((4, 4), dtype=np.float32)
        mesh.morphs['shape'] = {'POSITION': mesh.positions.astype(np.longdouble) * 0.5}
        geometry = Geometry([mesh], [{}])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            descriptor = save_geometry(root, geometry)
            restored, = load_geometry(root, descriptor).meshes
            for source, saved, dtype in (
                (mesh.attributes['TEXCOORD_0'], restored.attributes['TEXCOORD_0'], '<f8'),
                (mesh.attributes['COLOR_0'], restored.attributes['COLOR_0'], mesh.attributes['COLOR_0'].dtype),
                (mesh.morphs['shape']['POSITION'], restored.morphs['shape']['POSITION'], '<f8'),
            ):
                self.assertEqual(saved.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(saved, source)
            if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
                mesh.morphs['shape']['POSITION'][0, 0] = np.nextafter(np.longdouble(1), np.longdouble(2))
                self.assertCode('RIG_GEOMETRY_PRECISION', lambda: save_geometry(root, geometry))
                self.assertEqual(list((root / 'geometry').iterdir()), [root / descriptor['data']['path']])

    def test_cleanup_checks_widened_index_budget_before_selection(self):
        import model3d_topology as topology
        mesh = tetra()
        mesh.triangles = mesh.triangles.astype(np.uint8)
        with mock.patch.object(topology, '_select') as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: clean_mesh(mesh, limits={'memory_bytes': 9350}))
            select.assert_not_called()
        cleaned = clean_mesh(mesh, limits={'memory_bytes': 9408})
        self.assertEqual(cleaned.triangles.dtype, np.dtype(np.int64))

    def test_unsigned_hole_indices_remain_integer(self):
        mesh = tetra()
        mesh.triangles = mesh.triangles[:3].astype(np.uint64)
        capped = fill_planar_hole(mesh, [1, 2, 3])
        np.testing.assert_array_equal(capped.triangles, tetra().triangles)
        self.assertEqual(capped.triangles.dtype.kind, 'i')

    def test_degenerate_face_does_not_mask_smaller_incident_normals(self):
        mesh = Mesh('scales', np.array([[0, 0, 0], [1e200, 0, 0], [2e200, 0, 0],
                                        [0, 1e-200, 0], [1e-200, 0, 0], [0, 1e200, 0]]),
                    np.array([[0, 1, 2], [0, 4, 3], [1, 2, 5]]))
        self.assertEqual(topology_report(mesh)['degenerate_faces'], [0])
        np.testing.assert_array_equal(shade_mesh(mesh).attributes['NORMAL'], [[0, 0, 1]] * 6)

    def test_output_budget_checks_generated_and_expanded_arrays_before_allocation(self):
        import model3d_topology as topology
        mesh = tetra()
        with mock.patch.object(topology, '_normals') as normals:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: shade_mesh(mesh, limits={'memory_bytes': 9800}))
            normals.assert_not_called()
        mesh.morphs = {'shape': {'POSITION': np.zeros_like(mesh.positions)}}
        with mock.patch.object(topology, '_select') as select:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: shade_mesh(mesh, mode='flat', limits={'memory_bytes': 15000}))
            select.assert_not_called()
        mesh.morphs.clear()
        mesh.attributes['TEXCOORD_0'] = np.zeros((4, 2), dtype=np.int8)
        with mock.patch.object(topology, '_subdivided_values') as subdivided:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: subdivide_mesh(mesh, limits={'memory_bytes': 36500}))
            subdivided.assert_not_called()

    def test_orientation_checks_rebuilt_normal_budget_and_winding(self):
        mesh = tetra()
        inward = mesh.triangles = mesh.triangles[:, [0, 2, 1]]
        mesh.attributes['NORMAL'] = shade_mesh(mesh).attributes['NORMAL'].astype(np.float32)
        # Float32 normals fit, but the rebuilt float64 normals exceed this budget.
        with mock.patch('model3d_topology._normals') as normals:
            self.assertCode('MODEL3D_TOPOLOGY_LIMIT',
                            lambda: orient_mesh(mesh, outward=True, limits={'memory_bytes': 10000}))
            normals.assert_not_called()
        result = orient_mesh(mesh, outward=True)
        np.testing.assert_array_equal(result.triangles, tetra().triangles)
        np.testing.assert_allclose(result.attributes['NORMAL'], -mesh.attributes['NORMAL'])
        np.testing.assert_array_equal(mesh.triangles, inward)

    def test_invalid_native_arrays_fail_structured(self):
        for value in (np.array([[0,1,7]]),np.array([[0,-1,2]]),np.array([[0.,1.,2.]])):
            mesh=tetra();mesh.triangles=value
            with self.assertRaises(RigError):topology_report(mesh)
        mesh=tetra();mesh.positions[0,0]=np.nan
        with self.assertRaises(RigError):topology_report(mesh)
        mesh=tetra();mesh.attributes={'NORMAL':np.full((4,3),'x')}
        self.assertCode('MODEL3D_TOPOLOGY',lambda:topology_report(mesh))
        mesh=tetra();mesh.attributes={'NORMAL':None}
        self.assertCode('MODEL3D_TOPOLOGY',lambda:topology_report(mesh))


if __name__ == '__main__':unittest.main()
