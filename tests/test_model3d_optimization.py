import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from model3d_geometry import sphere,box
from model3d_optimization import (generate_lods,compare_meshes,repair_mesh,mesh_hash,
                                 invalidated_derivatives,export_lods,_TriangleBVH)
from rig_models import Geometry,Mesh
from rig_errors import RigError
from rig_import import load_character_model

class OptimizationDocumentationTests(unittest.TestCase):
    def test_models_entry_links_lod_command_and_guide(self):
        skill = (Path(__file__).resolve().parents[1] / "SKILL.md").read_text(encoding="utf-8")
        entries = [line for line in skill.splitlines() if line.startswith("- **Models:**")]
        self.assertEqual(len(entries), 1)
        models = entries[0]
        self.assertIn("](references/model3d/ply.md)", models)
        self.assertIn("](references/model3d/blender-named-parts.md)", models)
        self.assertIn("](references/model3d/collider-vertex-limit-status.md)", models)
        self.assertIn("python scripts/model3d_optimization.py", models)
        self.assertIn("](references/model3d/optimization.md)", models)
        guide = (Path(__file__).resolve().parents[1] / "references/model3d/optimization.md").read_text(encoding="utf-8")
        self.assertIn("surface_distance_max", guide)
        self.assertIn("--distance-budget", guide)
        self.assertIn("comparison.volume", guide)
        self.assertIn("CAD", guide)
        self.assertIn("`python examples/model3d-optimization/demo.py --destination NEW_DIRECTORY`", guide)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.mesh=sphere(.5,segments=24,rings=12,name='face')
        self.mesh.name='Face';self.mesh.region='head'
        self.geometry=Geometry([self.mesh],[dict(name='clay',pbrMetallicRoughness=dict(
            baseColorFactor=[.7,.2,.1,1],metallicFactor=0.,roughnessFactor=.65))])
    def generate(self,**kwargs):
        return generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='source-v1',
            regenerate_normals=True,max_distance=.15,min_silhouette_iou=.85,**kwargs)

    def test_projection_rejects_ill_conditioned_source_normal(self):
        sliver = np.array([[.5, .5, .5], [.65, .675, .7],
                           [.35 + 5e-16, .325, .3]])
        edge = sliver[1] - sliver[0]
        normal = np.cross(edge, sliver[2] - sliver[0])
        normal /= np.linalg.norm(normal)
        u = edge / np.linalg.norm(edge)
        v = np.cross(normal, u)
        # This face covers the source projection in the erroneously tilted plane.
        target = np.array([sliver[0] - 2*u - 2*v, sliver[0] + 4*u - 2*v,
                           sliver[0] + 4*v])
        bvh = _TriangleBVH(target, np.array([[0, 1, 2]]))
        self.assertTrue(np.isinf(bvh.projection_patch_bound(sliver.tolist(), 0, 1e-6)))

    def test_projection_disables_ill_conditioned_target_normal(self):
        vertices = np.array([[.5, .5, .5], [.65, .675, .7],
                             [.35 + 5e-16, .325, .3],
                             [0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        bvh = _TriangleBVH(vertices, np.array([[0, 1, 2], [3, 4, 5]]))
        bvh._ensure_adjacency()
        # A zero normal makes eval_face skip b2 for the sliver. Healthy
        # target faces retain their normal and the fast plane bound.
        np.testing.assert_array_equal(bvh._tri_n_list[0], [0., 0., 0.])
        np.testing.assert_allclose(bvh._tri_n_list[1], [0., 0., 1.])
    def test_actual_lods_material_identity_and_source_are_preserved(self):
        before=mesh_hash(self.mesh);result=self.generate()
        counts=[g.triangle_count for g in result.levels]
        self.assertEqual(counts,[528,464,254]);self.assertEqual(mesh_hash(self.mesh),before)
        for level in result.levels:
            self.assertEqual(level.materials,self.geometry.materials)
            self.assertEqual((level.meshes[0].id,level.meshes[0].name,level.meshes[0].region),('face','Face','head'))
        self.assertGreater(result.report['levels'][1]['parts'][0]['comparison']['surface_distance_max'],0)
        self.assertTrue(result.report['levels'][1]['parts'][0]['comparison']['volume']['available'])
        self.assertTrue(result.report['levels'][1]['volume']['available'])
        self.assertEqual(result.report['policy']['max_distance_m'],.15)
        self.assertEqual(result.report['policy']['min_silhouette_iou'],.85)
        self.assertTrue(result.report['policy']['regenerate_normals'])
    def test_distinct_parts_material_slots_and_attachment_vertices_survive(self):
        second=copy.deepcopy(self.mesh);second.id='body';second.name='Body';second.region='torso'
        second.material=1;second.positions=second.positions+np.array([2.,0.,0.])
        self.geometry.meshes.append(second);self.geometry.materials.append({'name':'metal'})
        result=self.generate(protected_vertices={'face':[0,1]})
        for level in result.levels:
            self.assertEqual([m.id for m in level.meshes],['face','body'])
            self.assertEqual([m.material for m in level.meshes],[0,1])
            for i in [0,1]:self.assertTrue(np.any(np.all(level.meshes[0].positions==self.mesh.positions[i],axis=1)))
    def test_dense_mesh_distance_budget(self):
        self.geometry.meshes[0]=sphere(.5,segments=128,rings=64,name='face')
        self.assertEqual(self.geometry.triangle_count,16128)
        # Dense meshes succeed with the default bounded spatial-index distance budget.
        result=self.generate()
        max_tests=0
        for level in result.report['levels']:
            comp=level['parts'][0]['comparison']
            self.assertGreater(comp['surface_distance_max'],0)
            self.assertLessEqual(comp['surface_distance_lower_bound'],comp['surface_distance_max'])
            max_tests=max(max_tests,max(comp['distance_tests']))
        self.assertGreater(max_tests,0)
        with self.assertRaises(RigError) as error:
            self.generate(distance_budget=max_tests-1)
        self.assertEqual(error.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')

    def test_unsampled_vertex_spike_on_dense_sphere_is_detected(self):
        base=sphere(.5,segments=128,rings=64,name='face')
        self.assertEqual(len(base.triangles),16128)
        # Pick a vertex strictly between the old 128 strided np.linspace indices.
        old_strided=set(np.unique(np.linspace(0,len(base.positions)-1,128,dtype=int)).tolist())
        # Choose an equatorial vertex far from poles and not in old_strided.
        candidates=[i for i in range(len(base.positions))
                    if i not in old_strided and abs(base.positions[i,1])<0.05]
        spike_idx=candidates[len(candidates)//2]
        spiked=copy.deepcopy(base)
        radial=spiked.positions[spike_idx]/np.linalg.norm(spiked.positions[spike_idx])
        spiked.positions[spike_idx]=spiked.positions[spike_idx]+0.06*radial
        self.geometry.meshes[0]=copy.deepcopy(base)
        clean=generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='v1',
                            regenerate_normals=True,max_distance=.05,min_silhouette_iou=.85)
        self.assertLessEqual(clean.report['levels'][0]['parts'][0]['comparison']['surface_distance_max'],.05)
        self.geometry.meshes[0]=spiked
        with self.assertRaises(RigError) as caught:
            generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='v1',
                          regenerate_normals=True,max_distance=.05,min_silhouette_iou=.85)
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_QUALITY')

    def test_interior_ridge_inside_coarse_triangle_is_detected(self):
        # Coarse square lies in z=0 (plus tiny non-flat thickness on a back face so 3D silhouettes have nonzero extent).
        # Every vertex of the coarse top face is ON the fine ridged surface (distance 0),
        # while the interior of the coarse triangles sits 0.25 m below a pyramid peak.
        base_v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,-1],[1,0,-1],[1,1,-1],[0,1,-1]])
        side_and_bot=[[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
        coarse=Mesh('box',base_v,np.array([[0,1,2],[0,2,3]]+side_and_bot))
        ridged_v=np.vstack([base_v,[[0.5,0.5,0.25]]])
        ridged=Mesh('box',ridged_v,np.array([[0,1,8],[1,2,8],[2,3,8],[3,0,8]]+side_and_bot))
        measured=compare_meshes(coarse,ridged)
        # Forward (coarse -> ridged): all coarse vertices have distance 0, yet interior distance is 1/sqrt(20) ~= 0.2236!
        self.assertGreater(measured['surface_distance_forward_max'],0.22)
        self.assertLess(measured['surface_distance_forward_max'],0.23)
        # Reverse (ridged -> coarse): peak at (0.5, 0.5, 0.25) is exactly 0.25 from the z=0 plane.
        self.assertAlmostEqual(measured['surface_distance_reverse_max'],0.25,places=3)
        self.assertAlmostEqual(measured['surface_distance_max'],0.25,places=3)
        # Symmetric call with arguments swapped must match!
        swapped=compare_meshes(ridged,coarse)
        self.assertAlmostEqual(swapped['surface_distance_max'],measured['surface_distance_max'],places=4)
        # Pinhole inside a flat face: ALL vertices of BOTH meshes lie on the other surface
        # (distance 0 at every vertex in both directions!), yet the missing interior triangle
        # creates a real interior gap that must be detected.
        from model3d_topology import subdivide_mesh
        flat_fine=subdivide_mesh(coarse,levels=2)
        # Remove one interior triangle on the z=0 top face (all 3 vertices have z==0 and none at corners).
        top_faces=[i for i,f in enumerate(flat_fine.triangles)
                   if np.all(flat_fine.positions[f,2]==0.0)
                   and np.all((flat_fine.positions[f,0]>0.0)&(flat_fine.positions[f,0]<1.0)
                              |(flat_fine.positions[f,1]>0.0)&(flat_fine.positions[f,1]<1.0))]
        self.assertTrue(top_faces)
        holey=copy.deepcopy(flat_fine)
        holey.triangles=np.delete(flat_fine.triangles,top_faces[0],axis=0)
        hole_measured=compare_meshes(coarse,holey)
        # Missing triangle on a 4x4 grid over [0,1]^2 has legs 0.25, hypotenuse 0.25*sqrt(2),
        # inradius = (0.25 + 0.25 - 0.25*sqrt(2))/2 ~= 0.07322!
        inradius=(0.25+0.25-0.25*np.sqrt(2.0))/2.0
        self.assertGreaterEqual(hole_measured['surface_distance_forward_max'],inradius)
        self.assertLess(hole_measured['surface_distance_forward_max'],0.08)
        self.assertLess(hole_measured['surface_distance_reverse_max'],1e-10)
        self.assertFalse(hole_measured['volume']['available'])

    def test_pruned_surface_distance_bounds_cover_sub_tolerance_hole_and_enforce_limit(self):
        # Cube in [1,2]^3 sets the scale factor to 4 (absolute tolerance 4e-7 m), while a separate
        # tiny right triangle at the origin has legs 2^-24 m. Splitting the tiny triangle at edge
        # midpoints and omitting the central triangle leaves all vertices on the opposite surface
        # and an analytic hole inradius of ~8.73e-9 m, well below the 4e-7 m search tolerance.
        cube=box(name='c');cube.attributes={}
        cube.positions=cube.positions+np.array([1.5,1.5,1.5])
        h=2.0**-24
        n0=len(cube.positions)
        src_pos=np.vstack([cube.positions,[[0.,0.,0.],[h,0.,0.],[0.,h,0.]]])
        src_tri=np.vstack([cube.triangles,[[n0,n0+1,n0+2]]])
        tgt_pos=np.vstack([cube.positions,[[0.,0.,0.],[h,0.,0.],[0.,h,0.],
                                           [h/2,0.,0.],[h/2,h/2,0.],[0.,h/2,0.]]])
        corner_tris=[[n0,n0+3,n0+5],[n0+3,n0+1,n0+4],[n0+5,n0+4,n0+2]]
        tgt_hole_tri=np.vstack([cube.triangles,corner_tris])
        tgt_full_tri=np.vstack([cube.triangles,corner_tris+[[n0+3,n0+4,n0+5]]])
        src=Mesh('src',src_pos,src_tri)
        tgt_hole=Mesh('tgt_hole',tgt_pos,tgt_hole_tri)
        tgt_full=Mesh('tgt_full',tgt_pos,tgt_full_tri)
        inradius=h/4.0*(2.0-float(np.sqrt(2.0)))

        # Unbounded comparison must preserve the pruned triangle's certified upper bound (>= inradius).
        measured=compare_meshes(src,tgt_hole)
        self.assertGreaterEqual(measured['surface_distance_forward_max'],inradius)
        self.assertGreaterEqual(measured['surface_distance_max'],inradius)
        self.assertLess(measured['surface_distance_reverse_max'],1e-12)
        # Reversed argument order covers the reverse direction equally.
        swapped=compare_meshes(tgt_hole,src)
        self.assertGreaterEqual(swapped['surface_distance_reverse_max'],inradius)
        self.assertGreaterEqual(swapped['surface_distance_max'],inradius)

        # When max_distance falls below the search tolerance (1e-9 m < 8.73e-9 m < 4e-7 m),
        # the search must refine instead of pruning the gap, rejecting the hole while accepting
        # the intact subdivided triangle.
        gated=compare_meshes(src,tgt_hole,_stop_above=1e-9)
        self.assertGreater(gated['surface_distance_max'],1e-9)
        self.assertGreaterEqual(gated['surface_distance_max'],inradius)
        intact=compare_meshes(src,tgt_full,_stop_above=1e-9)
        self.assertLessEqual(intact['surface_distance_max'],1e-9)

        # Relative-tolerance gap: a max_distance placed between lower and upper on a real LOD
        # is never accepted unless the certified upper bound is <= max_distance.
        base_res=self.generate()
        comp=base_res.report['levels'][0]['parts'][0]['comparison']
        tight_limit=comp['surface_distance_lower_bound']*(1.0-1e-6)
        with self.assertRaises(RigError) as caught:
            generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='source-v1',
                          regenerate_normals=True,max_distance=tight_limit,min_silhouette_iou=.85)
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_QUALITY')

    def test_distance_budget_counts_all_point_triangle_pairs(self):
        import math
        from unittest.mock import patch
        import model3d_optimization as opt

        orig_d2=opt._point_tri_d2
        count=[0]
        def counting_d2(p,a,b,c,**kwargs):
            count[0]+=math.prod(np.broadcast_shapes(p.shape[:-1],a.shape[:-1],b.shape[:-1],c.shape[:-1]))
            return orig_d2(p,a,b,c,**kwargs)

        # 1. Tetrahedron compared to itself: 4*8=32 BVH tests plus convexity tests on mixed-face triangles.
        tet_v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        tet_f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        tet=Mesh('tet',tet_v,tet_f)
        with patch.object(opt,'_point_tri_d2',side_effect=counting_d2):
            count[0]=0
            with self.assertRaises(RigError) as caught:
                compare_meshes(tet,tet,distance_budget=32)
            self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
            self.assertLessEqual(count[0],32)

            count[0]=0
            measured=compare_meshes(tet,tet,distance_budget=500)
            self.assertEqual(sum(measured['distance_tests']),count[0])
            self.assertGreater(measured['distance_tests'][0],32)

            limit=measured['distance_tests'][0]-1
            count[0]=0
            with self.assertRaises(RigError) as caught2:
                compare_meshes(tet,tet,distance_budget=limit)
            self.assertEqual(caught2.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
            self.assertLessEqual(count[0],limit)

        # 2. Coarse vs ridged box exercises BVH, initial compute_ub, centroid check, and subdivision compute_ub.
        base_v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,-1],[1,0,-1],[1,1,-1],[0,1,-1]])
        side_and_bot=[[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
        coarse=Mesh('box',base_v,np.array([[0,1,2],[0,2,3]]+side_and_bot))
        ridged_v=np.vstack([base_v,[[0.5,0.5,0.25]]])
        ridged=Mesh('box',ridged_v,np.array([[0,1,8],[1,2,8],[2,3,8],[3,0,8]]+side_and_bot))
        with patch.object(opt,'_point_tri_d2',side_effect=counting_d2):
            count[0]=0
            measured_r=compare_meshes(coarse,ridged)
            self.assertEqual(sum(measured_r['distance_tests']),count[0])
            fwd_limit=measured_r['distance_tests'][0]-1
            count[0]=0
            with self.assertRaises(RigError) as caught3:
                compare_meshes(coarse,ridged,distance_budget=fwd_limit)
            self.assertEqual(caught3.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
            self.assertLessEqual(count[0],fwd_limit)

    def test_overlapping_components_stay_within_memory_limit_during_bvh_query(self):
        import tracemalloc
        # Coincident independent regular tetrahedra at alternating corners of [0,1]^3:
        # every face AABB spans [0,1]^3, so breadth-first expansion would allocate tens of MiB
        # before ever checking leaf work. Batched depth-first traversal caps live arrays.
        base_v=np.array([[0.,0.,0.],[1.,1.,0.],[1.,0.,1.],[0.,1.,1.]])
        base_f=np.array([[0,1,2],[0,2,3],[0,3,1],[1,3,2]])
        n_comp=512
        ov_v=np.tile(base_v,(n_comp,1))
        ov_f=np.vstack([base_f+4*i for i in range(n_comp)])
        overlapping=Mesh('ov',ov_v,ov_f)
        mem_limit=8*1024*1024
        tracemalloc.start()
        try:
            with self.assertRaises(RigError) as caught:
                compare_meshes(overlapping,overlapping,distance_budget=50_000,
                               limits={'memory_bytes':mem_limit})
            _,peak=tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
        self.assertLess(peak,mem_limit)

        # Small overlapping set under a tight memory limit still returns exact zero distance.
        small_v=np.tile(base_v,(4,1))
        small_f=np.vstack([base_f+4*i for i in range(4)])
        small=Mesh('small_ov',small_v,small_f)
        res=compare_meshes(small,small,limits={'memory_bytes':256*1024})
        self.assertLess(res['surface_distance_max'],1e-12)
        self.assertFalse(res['volume']['available'])

        # Pre-allocation estimate rejects a mesh whose BVH exceeds a tiny memory budget.
        with self.assertRaises(RigError) as mem_err:
            compare_meshes(overlapping,overlapping,limits={'memory_bytes':1024})
        self.assertEqual(mem_err.exception.report['code'],'RIG_LIMIT_MEMORY')

    def test_subdivision_queue_respects_memory_limit(self):
        import tracemalloc
        vertices = np.array([[0.,0.,0.], [1.,0.,1.], [1.,1.,1.], [0.,1.,0.]])
        a = Mesh('square', vertices, np.array([[0,1,3], [1,2,3]]))
        b = Mesh('square', vertices, np.array([[0,1,2], [0,2,3]]))
        limit = 256 * 1024
        # The other diagonal crosses both faces. At zero tolerance the
        # projection margin leaves a growing frontier of unresolved children.
        tracemalloc.start()
        try:
            with self.assertRaises(RigError) as caught:
                compare_meshes(a, b, _stop_above=0., distance_budget=30_000,
                               limits={'memory_bytes': limit})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_MEMORY')
        self.assertIn('subdivision', str(caught.exception))
        self.assertLess(peak, limit)

    def test_shifted_corner_survives_long_triangle_offsets(self):
        length, gap = 2.**33, 2.**-22
        for face in ([0,1,2], [0,2,1], [1,2,0]):
            original = Mesh('triangle', np.array([[length,0.,0.], [0.,0.,0.],
                                                   [length,length,length]]), np.array([face]))
            moved = copy.deepcopy(original)
            moved.positions[1,0] = gap
            for src, tgt in ((original, moved), (moved, original)):
                with self.subTest(face=face, moved_first=src is moved):
                    result = compare_meshes(src, tgt, _stop_above=1e-8)
                    self.assertGreaterEqual(result['surface_distance_max'], gap)
                    self.assertLessEqual(result['surface_distance_lower_bound'], gap)
                    field = 'reverse' if src is moved else 'forward'
                    self.assertGreaterEqual(result[f'surface_distance_{field}_max'], gap)

    def test_edge_and_face_projection_roundoff(self):
        from model3d_optimization import _point_tri_d2
        gap = 2.**-56
        a, b, c = np.array([[.5,.5,0.], [gap,0.,0.], [.5,.5,.5]])
        # The plane is x - (1 - 2*gap)y = gap. Both points project
        # above the short end of AB, one on AB and one inside the face.
        for z in (0., gap):
            with self.subTest(z=z):
                p = np.array([2*gap, 2*gap, z])
                self.assertGreaterEqual(np.sqrt(_point_tri_d2(p, a, b, c)), .7*gap)

    def test_mixed_offset_gap_survives_distance_normalization(self):
        floor = -2.**33
        gap = 2.**-22
        xy = np.array([[0., 0.], [1., 0.], [0., 1.]])
        def layers(z):
            heights = np.repeat([floor, z], 3)
            return Mesh('layers', np.column_stack((np.tile(xy, (2, 1)), heights)),
                        np.array([[0, 1, 2], [3, 4, 5]]))

        for a, b in [(0., gap), (gap, 0.), (-gap, gap), (gap, 3*gap), (3*gap, 5*gap)]:
            with self.subTest(a=a, b=b):
                comparison = compare_meshes(layers(a), layers(b))
                self.assertLessEqual(comparison['surface_distance_lower_bound'], abs(a-b))
                for field in ('forward_max', 'reverse_max', 'max'):
                    self.assertGreaterEqual(comparison['surface_distance_'+field], abs(a-b))
                gated = compare_meshes(layers(a), layers(b), _stop_above=1e-8)
                self.assertGreater(gated['surface_distance_max'], 1e-8)
        self.assertEqual(compare_meshes(layers(0.), layers(0.))['surface_distance_max'], 0.)
        # Scaling by the full span would underflow this nonzero x coordinate.
        tiny = layers(0.)
        tiny.positions[0, 0] = np.finfo(float).smallest_subnormal
        with self.assertRaises(RigError) as caught:
            compare_meshes(tiny, layers(0.))
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_LOD_NUMERIC')

    def test_wide_metric_positions_must_round_trip(self):
        wide = copy.deepcopy(self.mesh)
        wide.positions = wide.positions.astype(np.longdouble)
        self.assertLess(compare_meshes(self.mesh, wide)['surface_distance_max'], 1e-12)
        if np.finfo(np.longdouble).eps == np.finfo(float).eps:
            return
        wide.positions[0, 1] = np.nextafter(wide.positions[0, 1], np.longdouble(1))
        with self.assertRaises(RigError) as caught:
            compare_meshes(self.mesh, wide)
        self.assertEqual(caught.exception.report['code'], 'RIG_GEOMETRY_PRECISION')

    def test_raster_memory_for_full_view_faces(self):
        import tracemalloc
        tetra = Mesh('tetra', np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.]]),
                     np.array([[0,1,2], [0,2,3], [0,3,1], [1,3,2]]))
        expected = compare_meshes(tetra, tetra, resolution=256)
        limit = 256 * 1024
        tracemalloc.start()
        try:
            actual = compare_meshes(tetra, tetra, resolution=256, limits={'memory_bytes': limit})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(actual, expected)
        self.assertLess(peak, limit)
        with self.assertRaises(RigError) as caught:
            compare_meshes(tetra, tetra, resolution=256, limits={'memory_bytes': 65536})
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_MEMORY')

    def test_surface_distance_bound_holds_across_shapes_scales_and_offsets(self):
        from model3d_topology import subdivide_mesh
        rng=np.random.default_rng(2026)

        def brute_point_mesh_dist(points,target):
            tri=target.positions[target.triangles]
            a,b,c=tri[:,0],tri[:,1],tri[:,2]
            ab=b-a;ac=c-a;n=np.cross(ab,ac);den=np.einsum('ij,ij->i',n,n)
            worst=0.0
            for p in points:
                ap=p-a;h=np.einsum('ij,ij->i',ap,n)
                inside=np.ones(len(tri),dtype=bool)
                best=np.full(len(tri),np.inf)
                for x,y in ((a,b),(b,c),(c,a)):
                    e=y-x;d=p-x
                    inside &= np.einsum('ij,ij->i',np.cross(e,d),n)>=0
                    t=np.clip(np.einsum('ij,ij->i',d,e)/np.einsum('ij,ij->i',e,e),0,1)
                    best=np.minimum(best,np.sum((d-t[:,None]*e)**2,axis=1))
                best[inside]=np.minimum(best[inside],h[inside]**2/den[inside])
                worst=max(worst,float(np.sqrt(best.min())))
            return worst

        def random_surface_points(mesh,count):
            tri=mesh.positions[mesh.triangles]
            areas=0.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
            probs=areas/areas.sum()
            idx=rng.choice(len(tri),size=count,p=probs)
            u=rng.uniform(size=count);v=rng.uniform(size=count)
            flip=u+v>1;u[flip]=1-u[flip];v[flip]=1-v[flip];w=1-u-v
            picked=tri[idx]
            return u[:,None]*picked[:,0]+v[:,None]*picked[:,1]+w[:,None]*picked[:,2]

        # 1. Coarse vs subdivided flat box (zero true distance, exercises projection-patch coverage)
        b0=box(name='b');b0.attributes={}
        b3=subdivide_mesh(b0,levels=3)
        flat=compare_meshes(b0,b3)
        self.assertLess(flat['surface_distance_max'],1e-10)
        self.assertAlmostEqual(flat['volume']['source_m3'],1.0,places=12)
        self.assertAlmostEqual(flat['volume']['target_m3'],1.0,places=12)

        # 2. Open bowl, wavy open sheet, and sphere across scales and far-from-origin offsets
        base_sphere=sphere(.5,segments=24,rings=12,name='s');base_sphere.attributes={}
        keep_bowl=np.all(base_sphere.positions[base_sphere.triangles,1]<=0.05,axis=1)
        u_b,inv_b=np.unique(base_sphere.triangles[keep_bowl],return_inverse=True)
        bowl=Mesh('bowl',base_sphere.positions[u_b].copy(),inv_b.reshape(-1,3))
        # Wavy open sheet (nonzero z extent)
        gx,gy=np.meshgrid(np.linspace(-0.5,0.5,11),np.linspace(-0.5,0.5,11))
        gz=0.12*np.sin(3.0*gx)*np.cos(2.5*gy)
        sv=np.column_stack([gx.ravel(),gy.ravel(),gz.ravel()])
        sf=[]
        for r in range(10):
            for c_i in range(10):
                i0=r*11+c_i;sf.append([i0,i0+1,i0+12]);sf.append([i0,i0+12,i0+11])
        sheet=Mesh('sheet',sv,np.array(sf,dtype=np.int64))

        for label,proto,scale,offset in [
            ('sphere-small',base_sphere,1e-4,np.array([0.,0.,0.])),
            ('sphere-large-offset',base_sphere,1e3,np.array([1e6,-2e6,3e6])),
            ('bowl-mid',bowl,1.0,np.array([50.,-25.,10.])),
            ('sheet-mid',sheet,10.0,np.array([-100.,200.,-50.])),
        ]:
            with self.subTest(case=label):
                m=copy.deepcopy(proto)
                m.positions=m.positions*scale+offset
                geom=Geometry([m],[dict(name='clay')])
                res=generate_lods(geom,cell_sizes=[0.12*scale,0.22*scale],source_version='v1',
                                  regenerate_normals=True,max_distance=0.25*scale,min_silhouette_iou=0.75)
                for lvl_idx,lvl in enumerate(res.levels[1:]):
                    comp=res.report['levels'][lvl_idx]['parts'][0]['comparison']
                    bound=comp['surface_distance_max']
                    self.assertLessEqual(comp['surface_distance_lower_bound'],bound)
                    # Check dense random interior points in BOTH directions against recorded bound.
                    pts_src=random_surface_points(m,200)
                    pts_tgt=random_surface_points(lvl.meshes[0],200)
                    d_fwd=brute_point_mesh_dist(pts_src,lvl.meshes[0])
                    d_rev=brute_point_mesh_dist(pts_tgt,m)
                    self.assertLessEqual(d_fwd,bound*(1.0+1e-9)+1e-12*scale)
                    self.assertLessEqual(d_rev,bound*(1.0+1e-9)+1e-12*scale)

        # 3. Scale invariance from 1e-9 to 5e9 m, and coordinates > 1e10 m refused.
        ref_counts=None
        for scale in (1e-9,1.0,5e9):
            with self.subTest(scale=scale):
                m=copy.deepcopy(base_sphere);m.positions=m.positions*scale
                res=generate_lods(Geometry([m],[dict(name='clay')]),
                                  cell_sizes=[0.08*scale,0.16*scale],source_version='v1',
                                  regenerate_normals=True,max_distance=0.15*scale,min_silhouette_iou=0.85)
                counts=[g.triangle_count for g in res.levels]
                if ref_counts is None:
                    ref_counts=counts
                else:
                    self.assertEqual(counts,ref_counts)
        too_big=copy.deepcopy(base_sphere);too_big.positions=too_big.positions*2.5e10
        with self.assertRaises(RigError) as caught:
            generate_lods(Geometry([too_big],[dict(name='clay')]),
                          cell_sizes=[0.08*2.5e10,0.16*2.5e10],source_version='v1',
                          regenerate_normals=True,max_distance=0.15*2.5e10,min_silhouette_iou=0.85)
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_NUMERIC')

    def test_large_shell_cancellation_in_volume_report(self):
        from model3d_optimization_remesh import closed_mesh_volume, compare_mesh_volumes
        count, gap = 32768, 2.**-22
        # Split BC and fan to A and D. Subtracting A loses every x offset
        # along BC, though the original samples have distinct coordinates.
        edge = np.column_stack((np.linspace(0., gap, count+1), np.ones(count+1), np.zeros(count+1)))
        vertices = np.vstack(([[2.**33,0.,0.], [0.,1.,1.]], edge))
        i = np.arange(2, count+2)
        faces = np.vstack((np.column_stack((np.zeros_like(i), i, i+1)),
                           np.column_stack((np.ones_like(i), i+1, i)),
                           [[0,1,2], [0,count+2,1]]))
        source = closed_mesh_volume(vertices, faces)
        vertices[1,2] = .5
        target = closed_mesh_volume(vertices, faces)
        report = compare_mesh_volumes(source, target)
        self.assertTrue(report['available'])
        self.assertEqual(report['source_m3'], gap/6)
        self.assertEqual(report['target_m3'], gap/12)
        self.assertEqual(report['delta_m3'], -gap/12)
        self.assertEqual(report['ratio'], .5)

    def test_thin_tetrahedron_volume_change_is_independent_of_vertex_order(self):
        from model3d_optimization_remesh import closed_mesh_volume, compare_mesh_volumes

        vertices = np.array([[2.**33, 0., 0.], [0., 1., 0.], [0., 1., 0.], [0., 1., 1.]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
        widths = np.array([257.49, 257.51]) * 2.**-20
        expected = widths / 6
        for order in ([0, 1, 2, 3], [1, 3, 0, 2]):
            with self.subTest(order=order):
                volumes = []
                for width in widths:
                    vertices[2, 0] = width
                    volumes.append(closed_mesh_volume(vertices[order], np.argsort(order)[faces]))
                report = compare_mesh_volumes(*volumes)
                self.assertTrue(report['available'])
                self.assertEqual(report['source_m3'], expected[0])
                self.assertEqual(report['target_m3'], expected[1])
                delta = expected[1] - expected[0]
                self.assertEqual(report['delta_m3'], delta)
                self.assertEqual(report['relative_change'], delta / expected[0])

    def test_nearly_filling_cavity_keeps_precision_in_enclosed_volume(self):
        from fractions import Fraction
        from model3d_optimization_remesh import closed_mesh_volume

        outer = box(name='outer')
        inner_side = 1. - 2.**-27
        vertices = np.vstack((outer.positions, outer.positions * inner_side))
        faces = np.vstack((outer.triangles, outer.triangles[:, ::-1] + len(outer.positions)))
        volume = closed_mesh_volume(vertices, faces)
        self.assertTrue(volume['available'], volume)
        exact = 1 - Fraction(inner_side)**3
        self.assertEqual(volume['volume_m3'], float(exact))

    def test_closed_mesh_volume_before_after_and_cad_shrinkage(self):
        from model3d_optimization_remesh import closed_mesh_volume
        # 1. Exact closed volume checks: unit cube, inward cube, hollow cube with cavity, far-from-origin, extreme scales
        unit=box(name='cube');unit.attributes={}
        self.assertAlmostEqual(closed_mesh_volume(unit.positions,unit.triangles)['volume_m3'],1.0,places=12)
        inward=copy.deepcopy(unit);inward.triangles=inward.triangles[:,[0,2,1]]
        self.assertAlmostEqual(closed_mesh_volume(inward.positions,inward.triangles)['volume_m3'],1.0,places=12)
        outer=copy.deepcopy(unit);outer.positions=outer.positions*2.0  # volume 8.0
        inner=copy.deepcopy(inward)  # volume -1.0 cavity
        hollow_v=np.vstack([outer.positions,inner.positions])
        hollow_f=np.vstack([outer.triangles,inner.triangles+len(outer.positions)])
        self.assertAlmostEqual(closed_mesh_volume(hollow_v,hollow_f)['volume_m3'],7.0,places=12)
        far=copy.deepcopy(unit);far.positions=far.positions+np.array([1e9,-1e9,1e9])
        self.assertAlmostEqual(closed_mesh_volume(far.positions,far.triangles)['volume_m3'],1.0,places=10)
        tiny=copy.deepcopy(unit);tiny.positions=tiny.positions*1e-9
        self.assertAlmostEqual(closed_mesh_volume(tiny.positions,tiny.triangles)['volume_m3']*1e27,1.0,places=12)
        huge=copy.deepcopy(unit);huge.positions=huge.positions*1e5
        self.assertAlmostEqual(closed_mesh_volume(huge.positions,huge.triangles)['volume_m3']/1e15,1.0,places=12)

        # 2. Closed convex sphere LODs record accurate before/after volume and measurable shrinkage
        res=self.generate()
        prev_vol=None
        for lvl in res.report['levels']:
            vol=lvl['parts'][0]['comparison']['volume']
            rem_vol=lvl['parts'][0]['remesh']['volume']
            lvl_vol=lvl['volume']
            for record in (vol,rem_vol,lvl_vol):
                self.assertTrue(record['available'])
                self.assertTrue(record['closed'])
                self.assertEqual(record['unit'],'cubic_meter')
                self.assertAlmostEqual(record['delta_m3'],record['target_m3']-record['source_m3'],places=12)
                self.assertAlmostEqual(record['ratio'],record['target_m3']/record['source_m3'],places=12)
                self.assertAlmostEqual(record['relative_change'],record['delta_m3']/record['source_m3'],places=12)
            self.assertLess(vol['target_m3'],vol['source_m3'])
            self.assertLess(vol['delta_m3'],0.0)
            self.assertLess(vol['ratio'],1.0)
            if prev_vol is not None:
                self.assertLess(vol['target_m3'],prev_vol)
            prev_vol=vol['target_m3']

        # 3. Closed filleted/rounded CAD-like plate loses notable volume under coarse cells while passing distance/silhouette
        # Build a dense rounded plate by mapping a subdivided sphere into a superellipsoid plate (0.10 x 0.10 x 0.02 m)
        plate=sphere(.5,segments=48,rings=24,name='plate');plate.attributes={}
        u=plate.positions/np.linalg.norm(plate.positions,axis=1)[:,None]
        # Superellipsoid (p=8) produces a closed manifold flat plate with fine smooth fillets on all edges.
        p_exp=0.25
        plate.positions=np.sign(u)*(np.abs(u)**p_exp)*np.array([0.05,0.05,0.01])
        plate_res=generate_lods(Geometry([plate],[dict(name='steel')]),
                                cell_sizes=[0.004,0.008],source_version='cad-v1',
                                regenerate_normals=True,max_distance=0.01,min_silhouette_iou=0.80)
        pvol=plate_res.report['levels'][1]['parts'][0]['comparison']['volume']
        self.assertTrue(pvol['available'])
        self.assertTrue(pvol['closed'])
        self.assertGreater(pvol['source_m3'],0.0)
        self.assertLess(pvol['target_m3'],pvol['source_m3'])
        self.assertLess(pvol['relative_change'],-0.02)

    def test_shell_crossing_without_interior_corners(self):
        from model3d_optimization import _aggregate_volume
        from model3d_optimization_remesh import closed_mesh_volume, vertex_cluster_remesh
        x, y = box(4, 1, 1), box(1, 4, 2)
        crossed = Mesh('crossed', np.vstack([x.positions, y.positions]),
                       np.vstack([x.triangles, y.triangles + len(x.positions)]))
        volume = closed_mesh_volume(crossed.positions, crossed.triangles)
        self.assertFalse(volume['available'])
        self.assertTrue(volume['closed'])
        self.assertIsNone(volume['volume_m3'])
        self.assertIn('intersect', volume['reason'])
        for src, dst in [(crossed, x), (y, crossed)]:
            comparison = compare_meshes(src, dst)
            level = _aggregate_volume([dict(comparison=comparison)])
            for report in (comparison['volume'], level):
                self.assertFalse(report['available'])
                self.assertIsNone(report['delta_m3'])
                self.assertTrue(report['closed'])
        remesh = vertex_cluster_remesh(crossed, cell_size=.1, source_version='v')
        self.assertFalse(remesh.report['volume']['available'])
        self.assertTrue(remesh.report['volume']['closed'])

    def test_shell_sweep_separation_and_budget(self):
        from unittest.mock import patch
        import model3d_optimization_remesh as remesh
        tetra = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.]])
        faces = np.array([[0,1,2], [0,2,3], [0,3,1], [1,3,2]])
        def measure(offsets):
            positions = (tetra + offsets[:, None, :]).reshape(-1, 3)
            triangles = (faces + 4*np.arange(len(offsets))[:, None, None]).reshape(-1, 3)
            return remesh.closed_mesh_volume(positions, triangles)

        # The diagonal faces have overlapping boxes. The shells separate
        # strictly at a half-unit shift but cross at a quarter-unit shift.
        separated = measure(np.array([[0.,0.,0.], [.5,.5,.5]]))
        self.assertAlmostEqual(separated['volume_m3'], 1/3)
        self.assertFalse(measure(np.array([[0.,0.,0.], [.25,.25,.25]]))['available'])
        with patch.object(remesh, '_MAX_SHELL_WORK', 20):
            self.assertIn('budget', measure(np.array([[0.,0.,0.], [.5,.5,.5]]))['reason'])

        # A long row has no candidate pairs on Y. A grid has candidates on
        # every axis, even though all pairs separate on at least one axis.
        with patch.object(remesh, '_MAX_SHELL_WORK', 1000):
            row = np.arange(10000)[:, None] * np.array([0., 2., 0.])
            self.assertAlmostEqual(measure(row)['volume_m3'], len(row)/6)
            grid = 2*np.indices((5, 5, 5)).reshape(3, -1).T
            exhausted = measure(grid)
            self.assertFalse(exhausted['available'])
            self.assertIn('budget', exhausted['reason'])
            self.assertIsNone(exhausted['volume_m3'])

    def test_closed_mesh_volume_disjoint_nested_and_pinched_shells(self):
        from model3d_optimization_remesh import closed_mesh_volume
        unit=box(name='cube');unit.attributes={}
        inward=copy.deepcopy(unit);inward.triangles=inward.triangles[:,[0,2,1]]

        # 1. Disjoint unit cubes with opposite windings add to 2 m^3 instead of cancelling to 0.
        shifted=unit.positions+np.array([3.,0.,0.])
        n=len(unit.positions)
        disjoint_opp_v=np.vstack([unit.positions,shifted])
        disjoint_opp_f=np.vstack([unit.triangles,inward.triangles+n])
        self.assertAlmostEqual(closed_mesh_volume(disjoint_opp_v,disjoint_opp_f)['volume_m3'],2.0,places=12)
        # Both inward and both outward disjoint cubes also report 2 m^3.
        self.assertAlmostEqual(
            closed_mesh_volume(disjoint_opp_v,np.vstack([inward.triangles,inward.triangles+n]))['volume_m3'],
            2.0,places=12,
        )
        self.assertAlmostEqual(
            closed_mesh_volume(disjoint_opp_v,np.vstack([unit.triangles,unit.triangles+n]))['volume_m3'],
            2.0,places=12,
        )
        # Separate indices and opposite winding do not make face, edge or point contact safe.
        for shift in ([1.,0.,0.], [0.,1.,0.], [0.,0.,1.], [1.,1.,0.], [1.,1.,1.]):
            touch_v=np.vstack([unit.positions,unit.positions+shift])
            touch=closed_mesh_volume(touch_v,disjoint_opp_f)
            self.assertFalse(touch['available'])
            self.assertIn('touch',touch['reason'])

        # 2. Nested cavities subtract in both global winding conventions, and combine cleanly with disjoint solids.
        outer=copy.deepcopy(unit);outer.positions=outer.positions*2.0  # +8
        outer_inv=copy.deepcopy(outer);outer_inv.triangles=outer_inv.triangles[:,[0,2,1]]  # -8
        hollow_inv_v=np.vstack([outer_inv.positions,unit.positions])
        hollow_inv_f=np.vstack([outer_inv.triangles,unit.triangles+n])  # outer -8, inner +1
        self.assertAlmostEqual(closed_mesh_volume(hollow_inv_v,hollow_inv_f)['volume_m3'],7.0,places=12)
        # Hollow cube (+8, -1) plus separate inverted cube (-1) = 8 m^3.
        combo_v=np.vstack([outer.positions,inward.positions,unit.positions+np.array([5.,0.,0.])])
        combo_f=np.vstack([outer.triangles,inward.triangles+n,inward.triangles+2*n])
        self.assertAlmostEqual(closed_mesh_volume(combo_v,combo_f)['volume_m3'],8.0,places=12)
        # Three-level nesting: outer +27, cavity -8, inner core +1 -> 20 m^3.
        outer3=copy.deepcopy(unit);outer3.positions=outer3.positions*3.0
        nest3_v=np.vstack([outer3.positions,outer_inv.positions,unit.positions])
        nest3_f=np.vstack([outer3.triangles,outer_inv.triangles+n,unit.triangles+2*n])
        self.assertAlmostEqual(closed_mesh_volume(nest3_v,nest3_f)['volume_m3'],20.0,places=12)

        # 3. Same-winding nested shell and intersecting/coincident shells mark volume unavailable.
        ambig_nest_v=np.vstack([outer.positions,unit.positions])
        ambig_nest_f=np.vstack([outer.triangles,unit.triangles+n])  # outer +8, inner +1
        ambig_res=closed_mesh_volume(ambig_nest_v,ambig_nest_f)
        self.assertFalse(ambig_res['available'])
        self.assertIsNone(ambig_res['volume_m3'])
        inter_v=np.vstack([unit.positions,unit.positions+np.array([0.5,0.5,0.5])])
        inter_f=np.vstack([unit.triangles,unit.triangles+n])
        self.assertFalse(closed_mesh_volume(inter_v,inter_f)['available'])
        coinc_v=np.vstack([unit.positions,unit.positions])
        self.assertFalse(closed_mesh_volume(coinc_v,inter_f)['available'])

        # 4. Before and after measurements in generate_lods preserve both disjoint shells with opposite windings.
        s1=sphere(.5,segments=24,rings=12,name='pair');s1.attributes={}
        single_vol=closed_mesh_volume(s1.positions,s1.triangles)['volume_m3']
        ns=len(s1.positions)
        pair=Mesh('pair',np.vstack([s1.positions,s1.positions+np.array([2.5,0.,0.])]),
                  np.vstack([s1.triangles,s1.triangles[:,[0,2,1]]+ns]))
        pair_res=generate_lods(Geometry([pair],[dict(name='clay')]),
                               cell_sizes=[.08,.16],source_version='v1',
                               regenerate_normals=True,max_distance=.15,min_silhouette_iou=.85)
        for lvl in pair_res.report['levels']:
            for rec in (lvl['parts'][0]['comparison']['volume'],lvl['parts'][0]['remesh']['volume'],lvl['volume']):
                self.assertTrue(rec['available'])
                self.assertAlmostEqual(rec['source_m3'],2.0*single_vol,places=10)
                self.assertGreater(rec['target_m3'],single_vol)
                self.assertLess(rec['target_m3'],rec['source_m3'])

        # 5. Pinched vertex fans (two tetrahedra sharing only vertex 0) and 2-face pillows are non-manifold.
        pinch_v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]])
        pinch_f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3],[0,5,4],[0,4,6],[0,6,5],[4,5,6]])
        pinch_same_f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3],[0,4,5],[0,6,4],[0,5,6],[4,6,5]])
        for faces in (pinch_f,pinch_same_f):
            pvol=closed_mesh_volume(pinch_v,faces)
            self.assertFalse(pvol['available'])
            self.assertFalse(pvol['closed'])
            self.assertIsNone(pvol['volume_m3'])
            self.assertIn('non-manifold',pvol['reason'])
        pinched=Mesh('pinch',pinch_v,pinch_f)
        comp_pinch=compare_meshes(pinched,pinched)['volume']
        self.assertFalse(comp_pinch['available'])
        self.assertFalse(comp_pinch['closed'])
        self.assertIsNone(comp_pinch['source_m3'])
        self.assertIsNone(comp_pinch['target_m3'])
        self.assertIn('non-manifold',comp_pinch['reason'])
        pillow_v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        pillow_f=np.array([[0,1,2],[0,2,1]])
        self.assertFalse(closed_mesh_volume(pillow_v,pillow_f)['available'])

    def test_open_mesh_and_mixed_parts_mark_volume_unavailable(self):
        base=sphere(.5,segments=24,rings=12,name='bowl');base.attributes={}
        keep=np.all(base.positions[base.triangles,1]<=0.05,axis=1)
        used,inv=np.unique(base.triangles[keep],return_inverse=True)
        bowl=Mesh('bowl',base.positions[used].copy(),inv.reshape(-1,3))
        # Open-only geometry
        open_res=generate_lods(Geometry([bowl],[dict(name='clay')]),
                               cell_sizes=[.08,.16],source_version='v1',
                               regenerate_normals=True,max_distance=.15,min_silhouette_iou=.85)
        for lvl in open_res.report['levels']:
            for rec in (lvl['parts'][0]['comparison']['volume'],lvl['parts'][0]['remesh']['volume'],lvl['volume']):
                self.assertFalse(rec['available'])
                self.assertFalse(rec['closed'])
                self.assertIsNone(rec['source_m3'])
                self.assertIsNone(rec['target_m3'])
                self.assertIsNone(rec['delta_m3'])
                self.assertIsNone(rec['ratio'])
                self.assertIsNone(rec['relative_change'])
                self.assertIn('reason',rec)
        # Mixed multi-part geometry: closed sphere + open bowl
        closed_part=copy.deepcopy(self.mesh);closed_part.id='closed';closed_part.attributes={}
        open_part=copy.deepcopy(bowl);open_part.id='open';open_part.positions=open_part.positions+np.array([2.,0.,0.])
        mixed=generate_lods(Geometry([closed_part,open_part],[dict(name='clay')]),
                            cell_sizes=[.08,.16],source_version='v1',
                            regenerate_normals=True,max_distance=.15,min_silhouette_iou=.85)
        lvl0=mixed.report['levels'][0]
        self.assertTrue(lvl0['parts'][0]['comparison']['volume']['available'])
        self.assertFalse(lvl0['parts'][1]['comparison']['volume']['available'])
        self.assertFalse(lvl0['volume']['available'])
        # Non-manifold / inconsistently wound mesh directly in compare_meshes
        flipped=copy.deepcopy(self.mesh);flipped.triangles=flipped.triangles.copy()
        flipped.triangles[0]=flipped.triangles[0,::-1]
        bad_vol=compare_meshes(self.mesh,flipped)['volume']
        self.assertFalse(bad_vol['available'])
        self.assertIsNotNone(bad_vol['source_m3'])
        self.assertIsNone(bad_vol['target_m3'])
        self.assertIn('non-manifold',bad_vol['reason'])

    def test_dense_pinned_and_irregular_lods_succeed(self):
        base=sphere(.5,segments=128,rings=64,name='face')
        rng=np.random.default_rng(19)
        pins=[int(i) for i in rng.choice(len(base.positions),size=10,replace=False)]
        self.geometry.meshes[0]=copy.deepcopy(base)
        pinned=self.generate(protected_vertices={'face':pins})
        pinned_counts=[level.triangle_count for level in pinned.levels]
        self.assertEqual(pinned_counts[0],16128)
        self.assertGreater(pinned_counts[0],pinned_counts[1])
        self.assertGreater(pinned_counts[1],pinned_counts[2])
        for level in pinned.levels:
            for vertex in pins:
                self.assertTrue(np.any(np.all(level.meshes[0].positions==base.positions[vertex],axis=1)))
        irregular=copy.deepcopy(base)
        a,b=.37,.51
        rx=np.array([[1.,0.,0.],[0.,np.cos(a),-np.sin(a)],[0.,np.sin(a),np.cos(a)]])
        ry=np.array([[np.cos(b),0.,np.sin(b)],[0.,1.,0.],[-np.sin(b),0.,np.cos(b)]])
        irregular.positions=(irregular.positions*(1.+rng.uniform(-.005,.005,size=(len(irregular.positions),1))))@(rx@ry).T
        self.geometry.meshes[0]=irregular
        noisy_rot=self.generate()
        irregular_counts=[level.triangle_count for level in noisy_rot.levels]
        self.assertEqual(irregular_counts[0],16128)
        self.assertGreater(irregular_counts[0],irregular_counts[1])
        self.assertGreater(irregular_counts[1],irregular_counts[2])

    def test_cli_distance_policy(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from model3d_interchange import export_mesh
        from model3d_optimization import main
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source'
            destination=Path(temp)/'out'
            export_mesh(self.geometry,source)
            args=['lod','--input',str(source/'model.glb'),'--destination',str(destination),
                  '--cells','.08','.16','--source-version','v','--regenerate-normals',
                  '--distance-budget','1000000','--pixel-budget','100000']
            with patch.object(sys,'argv',args),redirect_stdout(StringIO()) as output:
                status=main()
            self.assertEqual(status,0,output.getvalue())
            report=json.loads((destination/'lods.json').read_text())
            self.assertEqual(json.loads(output.getvalue()),report)
            self.assertEqual(report['encoded']['format'],'glb')
            self.assertEqual(report['policy']['pixel_budget'],100000)
            self.assertEqual(report['policy']['distance_budget'],1000000)
            self.assertTrue(report['levels'][0]['parts'][0]['comparison']['volume']['available'])
            self.assertGreater(report['levels'][0]['parts'][0]['comparison']['distance_tests'][0],0)

    def test_cli_rejects_obj_vertex_payloads_before_publishing(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from model3d_interchange import export_mesh
        from model3d_optimization import main
        from rig_source_snapshot import import_snapshot

        self.mesh.attributes = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            export_mesh(self.geometry, root/'source', format='obj')
            source = root/'source'/'model.obj'
            clean = source.read_text(encoding='utf-8')
            records = clean.splitlines()
            vertex = next(i for i, line in enumerate(records) if line.startswith('v '))
            destination = root/'lods'
            args = ['lod', '--input', str(source), '--destination', str(destination),
                    '--cells', '.08', '.16', '--source-version', 'v', '--max-distance', '.15']

            # The plain OBJ and its diffuse MTL stay within the profile.
            with patch.object(sys, 'argv', args), redirect_stdout(StringIO()) as output:
                self.assertEqual(main(), 0, output.getvalue())
            self.assertTrue((destination/'lods.json').is_file())

            for i, payload in enumerate((' 1', ' 1 0 0', ' 1 0 0 .5', '#MRGB ffff0000')):
                with self.subTest(payload=payload):
                    destination = root/f'rejected-{i}'
                    args[4] = str(destination)
                    extended = records.copy()
                    if payload.startswith('#'):
                        extended.insert(vertex, payload)
                    else:
                        extended[vertex] += payload + ' # trailing comment'
                    source.write_text('\n'.join(extended) + '\n', encoding='utf-8')
                    with patch.object(sys, 'argv', args), redirect_stdout(StringIO()) as output:
                        status = main()
                    self.assertEqual(status, 1, output.getvalue()[:200])
                    self.assertEqual(json.loads(output.getvalue())['code'], 'MODEL3D_LOD_ATTRIBUTE')
                    self.assertFalse(destination.exists())

            destination = root/'rejected-snapshot'
            with import_snapshot(source) as snapshot:
                result = generate_lods(snapshot.model.geometry, cell_sizes=[.08, .16],
                                       source_version='v', max_distance=.15)
                with self.assertRaises(RigError) as error:
                    export_lods(result, destination, source_snapshot=snapshot)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_LOD_ATTRIBUTE')
            self.assertFalse(destination.exists())

    def test_raster_work_budget_applies_to_generation(self):
        with self.assertRaises(RigError) as caught:
            self.generate(pixel_budget=1)
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
        self.assertEqual(caught.exception.report['expected'],1)

    def test_distance_to_triangle_interior_far_from_origin(self):
        # The closest point has three sub-ULP offsets from the apex vertex (0,0,0),
        # and the tent over triangle (a,b,c) makes 1/sqrt(3)*step the exact symmetric distance.
        origin=2.**32
        step=np.spacing(origin)
        a,b,c=[-1,-1,3],[2,-1,0],[-1,2,0]
        source=Mesh('tent',origin+step*np.array([[0,0,0],a,b,c]),
                    np.array([[0,1,2],[0,2,3],[0,3,1]]))
        target=Mesh('base',origin+step*np.array([a,b,c]),np.array([[0,1,2]]))
        measured=compare_meshes(source,target)
        self.assertAlmostEqual(measured['surface_distance_max']/step,1/np.sqrt(3),places=6)
        self.assertAlmostEqual(measured['surface_distance_forward_max']/step,1/np.sqrt(3),places=6)

    def test_metrics_use_native_precision_for_narrow_positions(self):
        mesh=copy.deepcopy(self.mesh)
        mesh.positions=(mesh.positions*200).astype(np.int8)
        reference=copy.deepcopy(mesh)
        reference.positions=mesh.positions.astype(float)
        self.assertEqual(compare_meshes(mesh,mesh),compare_meshes(reference,reference))

    def test_unused_positions_do_not_affect_surface_metrics(self):
        cube=box()
        expected=compare_meshes(cube,cube)
        for x in (10.,-1e11):
            loose=Mesh('cube',np.vstack([[x,0,0],cube.positions]),cube.triangles+1)
            for a,b in ((loose,loose),(cube,loose),(loose,cube)):
                with self.subTest(x=x,source=a is loose,target=b is loose):
                    self.assertEqual(compare_meshes(a,b),expected)
            np.testing.assert_array_equal(loose.triangles,cube.triangles+1)
            np.testing.assert_array_equal(loose.positions[0],[x,0,0])

    def test_metrics_compare_identity_and_known_displacement(self):
        same=compare_meshes(self.mesh,self.mesh)
        self.assertLess(same['surface_distance_max'],1e-12)
        self.assertEqual([x['iou'] for x in same['silhouettes'].values()],[1.,1.,1.])
        self.assertTrue(same['volume']['available'])
        self.assertEqual(same['volume']['delta_m3'],0.0)
        shifted=copy.deepcopy(self.mesh);shifted.positions[:,0]+=3
        self.assertGreater(compare_meshes(self.mesh,shifted)['surface_distance_max'],2)
    def test_quality_and_budget_failures_leave_source_intact(self):
        before=mesh_hash(self.mesh)
        for options in [dict(budgets={'triangles':100}),dict(per_part={'face':{'vertices':10}})]:
            with self.assertRaises(RigError):self.generate(**options)
        with self.assertRaises(RigError):generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='v',regenerate_normals=True,max_distance=0)
        self.assertEqual(mesh_hash(self.mesh),before)
    def test_attribute_loss_and_no_reduction_reject(self):
        self.mesh.attributes['TEXCOORD_0']=np.zeros((len(self.mesh.positions),2))
        with self.assertRaises(RigError):self.generate()
        del self.mesh.attributes['TEXCOORD_0']
        with self.assertRaises(RigError):generate_lods(self.geometry,cell_sizes=[.001,.002],source_version='v',regenerate_normals=True)
    def test_copy_repair_and_selective_dependency_invalidation(self):
        other=box(name='unrelated');g=copy.deepcopy(self.geometry);g.meshes.append(other)
        deps={'face-preview':{'face':mesh_hash(g.meshes[0])},'other-preview':{'unrelated':mesh_hash(other)}}
        changed=copy.deepcopy(g);changed.meshes[0].positions*=1.1
        deps['rebuilt']={'face':mesh_hash(changed.meshes[0])}
        deps['missing']={'removed':mesh_hash(other)}
        self.assertEqual(invalidated_derivatives(g,changed,deps),['face-preview','missing'])
        m=copy.deepcopy(self.mesh);m.triangles=np.concatenate([m.triangles,m.triangles[:1]])
        fixed,report=repair_mesh(m,policy={'remove_duplicate_faces':True})
        self.assertEqual(len(fixed.triangles)+1,len(m.triangles));self.assertEqual(report['after']['duplicate_faces'],0)
    def _tilted_fans(self):
        faces=np.array([[0,1,5],[1,2,5],[2,4,5],[2,3,4],[3,0,4],[0,5,4]])
        meshes=[]
        for name,dx in [('fine',2**-13),('coarse',1/8)]:
            xy=np.array([[-1.,-1],[1,-1],[1,1],[-1,1],[0,0],[dx,0]])
            meshes.append(Mesh(name,np.column_stack([xy,1024+xy.sum(axis=1)]),faces,name=name))
        return Geometry(meshes,self.geometry.materials)

    def test_encoded_distance_rejects_rounded_interior_of_planar_fan(self):
        result=generate_lods(self._tilted_fans(),cell_sizes=[1/16,1/4],source_version='v',
                             max_distance=1e-6)
        # All original coordinates fit float32. Only the first reduced fan
        # rounds its merged z coordinate down by half a float32 step.
        for fmt in ('glb','gltf'):
            with self.subTest(fmt=fmt),tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(RigError) as caught:
                    export_lods(result,Path(temp)/'lods',format=fmt)
                self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_QUALITY')
                self.assertEqual(caught.exception.report['asset'],'fine')
                self.assertEqual(list(Path(temp).iterdir()),[])

    def test_encoded_silhouette_rejects_rounded_lod0(self):
        geometry=self._tilted_fans()
        cube=box()
        cube.positions[:,0]+=1024+2**-15
        cube.attributes={}
        geometry.meshes.insert(0,cube)
        result=generate_lods(geometry,cell_sizes=[1/16,1/4],source_version='v',
                             max_distance=.01,min_silhouette_iou=.999)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RigError) as caught:
                export_lods(result,Path(temp)/'lods')
            self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_QUALITY')
            self.assertEqual(caught.exception.report['asset'],cube.id)
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_encoded_receipt_matches_each_reimport_against_native_source(self):
        geometry=self._tilted_fans()
        result=generate_lods(geometry,cell_sizes=[1/16,1/4],source_version='v',max_distance=.001)
        for fmt in ('glb','gltf','obj'):
            with self.subTest(fmt=fmt),tempfile.TemporaryDirectory() as temp:
                root=export_lods(result,Path(temp)/'lods',format=fmt)
                report=json.loads((root/'lods.json').read_bytes())
                encoded=report.pop('encoded')
                self.assertEqual(report,json.loads(result.receipt))
                self.assertEqual(encoded['format'],fmt)
                self.assertEqual([l['level'] for l in encoded['levels']],[0,1,2])
                for i,level in enumerate(encoded['levels']):
                    directory=root/f'lod{i}'
                    actual=load_character_model(directory/f'model.{fmt}').geometry
                    self.assertEqual(level['manifest_sha256'],hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest())
                    self.assertEqual(level['triangles'],actual.triangle_count)
                    self.assertEqual(level['vertices'],actual.vertex_count)
                    self.assertFalse(level['volume']['available'])
                    self.assertEqual([p['mesh'] for p in level['parts']],['fine','coarse'])
                    for source,target,part in zip(geometry.meshes,actual.meshes,level['parts']):
                        self.assertEqual(part['comparison'],compare_meshes(source,target,_stop_above=.001))
                distance=encoded['levels'][1]['parts'][0]['comparison']['surface_distance_max']
                if fmt=='obj':
                    self.assertLess(distance,1e-6)
                else:
                    self.assertGreater(distance,3.5e-5)

    def test_all_real_export_levels_independently_reimport_and_exclusive_publication(self):
        result=self.generate()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'lods';export_lods(result,root)
            encoded=json.loads((root/'lods.json').read_bytes())['encoded']
            for i,level in enumerate(result.levels):
                geometry=load_character_model(root/f'lod{i}'/'model.glb').geometry
                measured=compare_meshes(self.mesh,geometry.meshes[0],_stop_above=.15)
                self.assertEqual(encoded['levels'][i]['volume'],measured['volume'])
                self.assertEqual(geometry.triangle_count,level.triangle_count)
                self.assertEqual(len(geometry.meshes),1)
                np.testing.assert_allclose(geometry.meshes[0].positions.min(axis=0),level.meshes[0].positions.min(axis=0),atol=1e-6)
            before=(root/'lods.json').read_bytes()
            with self.assertRaises(Exception):export_lods(result,root)
            self.assertEqual((root/'lods.json').read_bytes(),before)
    def test_retained_native_source_keeps_preview_current(self):
        from unittest.mock import patch
        from rig_models import load_geometry,save_geometry
        self.mesh.positions=self.mesh.positions.astype(np.float32)
        result=self.generate(limits={'source_bytes':100000})
        with tempfile.TemporaryDirectory() as temp:
            with patch('model3d_optimization.save_geometry',wraps=save_geometry) as save:
                root=export_lods(result,Path(temp)/'lods')
            self.assertEqual(save.call_args.kwargs['limits'],result.report['policy']['native_limits'])
            published=json.loads((root/'lods.json').read_bytes())
            self.assertEqual(published.pop('encoded')['format'],'glb')
            self.assertEqual(published,json.loads(result.receipt))
            source=load_geometry(root,json.loads((root/'source.json').read_text()))
            deps={'preview':json.loads((root/'lods.json').read_text())['source_meshes']}
            self.assertEqual(invalidated_derivatives(self.geometry,source,deps),[])
            source.meshes[0].triangles[0]=source.meshes[0].triangles[0,::-1]
            self.assertEqual(invalidated_derivatives(self.geometry,source,deps),['preview'])

    def test_lods_preserve_isolated_positions_and_native_dependency_hash(self):
        from rig_models import load_geometry

        loose = np.array([[2.25, 0., 0.], [-3.125, 1., 0.]])
        self.mesh.attributes = {}
        self.mesh.positions = np.vstack((loose[:1], self.mesh.positions, loose[1:]))
        self.mesh.triangles += 1
        original_hash = mesh_hash(self.mesh)
        result = self.generate()
        self.assertEqual([level.triangle_count for level in result.levels], [528, 464, 254])
        for level in result.levels:
            mesh = level.meshes[0]
            used = np.unique(mesh.triangles)
            unused = np.setdiff1d(np.arange(len(mesh.positions)), used)
            np.testing.assert_array_equal(mesh.positions[unused], loose)
            if level is not result.levels[0]:
                np.testing.assert_array_equal(mesh.attributes['NORMAL'][unused], [[0., 1., 0.]] * 2)
                np.testing.assert_allclose(np.linalg.norm(mesh.attributes['NORMAL'][used], axis=1), 1.)
        self.assertEqual(mesh_hash(self.mesh), original_hash)

        with tempfile.TemporaryDirectory() as temp:
            root = export_lods(result, Path(temp)/'lods')
            source = load_geometry(root, json.loads((root/'source.json').read_text()))
            stored = source.meshes[0]
            np.testing.assert_array_equal(stored.positions[[0, -1]], loose)
            hashes = json.loads((root/'lods.json').read_text())['source_meshes']
            self.assertEqual(hashes, {'face': original_hash})
            self.assertEqual(mesh_hash(stored), original_hash)
            dependencies = {'preview': hashes}
            self.assertEqual(invalidated_derivatives(self.geometry, source, dependencies), [])
            stored.positions[-1, 0] += 1.
            self.assertEqual(invalidated_derivatives(self.geometry, source, dependencies), ['preview'])

    def test_export_rejects_native_source_that_recorded_archive_limits_cannot_load(self):
        for limit,value in (('archive_bytes',1),('archive_files',2)):
            with self.subTest(limit=limit),tempfile.TemporaryDirectory() as temp:
                result=self.generate(limits={limit:value})
                self.assertEqual(result.report['policy']['native_limits'][limit],value)
                with self.assertRaises(RigError) as error:
                    export_lods(result,Path(temp)/'lods')
                self.assertIn(error.exception.report['code'],('RIG_LIMIT_BINARY','RIG_BINARY'))
                self.assertEqual(list(Path(temp).iterdir()),[])
    def test_export_publishes_source_that_loads_under_recorded_archive_limits(self):
        from rig_models import load_geometry
        limits={'archive_bytes':1024**2,'archive_files':20}
        result=self.generate(limits=limits)
        with tempfile.TemporaryDirectory() as temp:
            root=export_lods(result,Path(temp)/'lods')
            source=load_geometry(root,json.loads((root/'source.json').read_text()),result.report['policy']['native_limits'])
            self.assertEqual([mesh_hash(m) for m in source.meshes],[mesh_hash(m) for m in result.levels[0].meshes])

    def test_export_rejects_added_images_and_textures_before_staging(self):
        from io import BytesIO
        from PIL import Image
        from model3d_interchange import export_mesh
        from rig_models import TextureImage
        from rig_source_snapshot import import_snapshot

        png=BytesIO()
        Image.new('RGB',(2,2)).save(png,format='PNG')
        image=TextureImage('added','image/png',png.getvalue())
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source'
            export_mesh(self.geometry,source)
            with import_snapshot(source/'model.glb') as snapshot:
                self.geometry=snapshot.model.geometry
                result=self.generate(budgets={'texture_pixels':1})
                for index,geometry in enumerate((*result.levels,self.geometry)):
                    for field,value in [('images',image),('textures',{'source':0})]:
                        with self.subTest(index=index,field=field):
                            destination=Path(temp)/f'output-{index}-{field}'/'lods'
                            resources=getattr(geometry,field)
                            resources.append(value)
                            try:
                                with self.assertRaises(RigError) as error:
                                    export_lods(result,destination,source_snapshot=snapshot)
                                self.assertEqual(error.exception.report['code'],'MODEL3D_LOD_CHANGED')
                                self.assertFalse(destination.parent.exists())
                            finally:
                                resources.pop()

    def test_export_checks_all_geometry_metadata_and_snapshot_profile(self):
        from model3d_interchange import export_mesh
        from rig_source_snapshot import import_snapshot
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source'
            export_mesh(self.geometry,source)
            with import_snapshot(source/'model.glb') as snapshot:
                self.geometry=snapshot.model.geometry
                result=self.generate()
                for index,geometry in enumerate((*result.levels,self.geometry)):
                    for field,value in [('samplers',[{'wrapS':10497}]),
                                        ('extensions_used',['KHR_materials_unlit']),
                                        ('materials',[{'name':'changed'}])]:
                        with self.subTest(index=index,field=field),patch.object(geometry,field,value):
                            destination=Path(temp)/f'{index}-{field}'/'lods'
                            with self.assertRaises(RigError) as caught:
                                export_lods(result,destination,source_snapshot=snapshot)
                            self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_CHANGED')
                            self.assertFalse(destination.parent.exists())
                for field in ('skeleton','weights','clips'):
                    with self.subTest(field=field),patch.object(snapshot.model,field,{'added':{}}):
                        destination=Path(temp)/field/'lods'
                        with self.assertRaises(RigError) as caught:
                            export_lods(result,destination,source_snapshot=snapshot)
                        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_ATTRIBUTE')
                        self.assertFalse(destination.parent.exists())

    def test_export_checks_measured_part_order(self):
        second=copy.deepcopy(self.mesh)
        second.id='body'
        self.geometry.meshes.append(second)
        result=self.generate()
        with tempfile.TemporaryDirectory() as temp:
            for i,level in enumerate(result.levels):
                with self.subTest(i=i):
                    destination=Path(temp)/str(i)/'lods'
                    level.meshes.reverse()
                    try:
                        with self.assertRaises(RigError) as caught:
                            export_lods(result,destination)
                        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_CHANGED')
                        self.assertFalse(destination.parent.exists())
                    finally:
                        level.meshes.reverse()

    def test_export_rejects_edits_hidden_by_native_casts(self):
        from unittest.mock import patch
        result=self.generate()
        mesh=result.levels[0].meshes[0]
        indices=mesh.triangles.astype(np.int64)
        indices[0,0]+=2**32
        positions=mesh.positions.astype(np.longdouble)
        positions[0,1]=np.nextafter(positions[0,1],np.longdouble(1))
        with tempfile.TemporaryDirectory() as temp:
            for field,edit in [('triangles',indices),('positions',positions)]:
                with self.subTest(field=field),patch.object(mesh,field,edit):
                    destination=Path(temp)/field/'lods'
                    with self.assertRaises(RigError) as caught:
                        export_lods(result,destination)
                    self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_CHANGED')
                    self.assertFalse(destination.parent.exists())
        deps={'preview':result.report['source_meshes']}
        with patch.object(mesh,'positions',positions):
            if np.finfo(np.longdouble).eps < np.finfo(float).eps:
                with self.assertRaises(RigError) as caught:
                    invalidated_derivatives(self.geometry,result.levels[0],deps)
                self.assertEqual(caught.exception.report['code'],'RIG_GEOMETRY_PRECISION')
            else:
                self.assertEqual(invalidated_derivatives(self.geometry,result.levels[0],deps),['preview'])

    def test_mesh_hash_rejects_lossy_integer_positions(self):
        cube=box()
        cube.positions=(cube.positions*2).astype(np.int64)
        cube.positions[0,0]=2**53
        mesh_hash(cube)
        cube.positions[0,0]+=1
        with self.assertRaises(RigError) as caught:
            mesh_hash(cube)
        self.assertEqual(caught.exception.report['code'],'RIG_GEOMETRY_PRECISION')

    def test_native_source_preserves_portable_metadata_and_attributes(self):
        from rig_models import load_geometry
        self.geometry.materials[0]['pbrMetallicRoughness']['baseColorFactor']=(.5,.5,.5,1.)
        self.geometry.samplers=[{'wrapS':10497}]
        self.mesh.attributes['NORMAL']=self.mesh.attributes['NORMAL'].astype(np.longdouble)
        result=self.generate()
        with tempfile.TemporaryDirectory() as temp:
            root=export_lods(result,Path(temp)/'lods')
            source=load_geometry(root,json.loads((root/'source.json').read_text()))
            self.assertEqual(source.samplers,self.geometry.samplers)
            deps={'preview':result.report['source_meshes']}
            self.assertEqual(invalidated_derivatives(self.geometry,source,deps),[])

    def test_export_rejects_edited_policy_and_measurements(self):
        result=self.generate(budgets={'triangles':500})
        comparison=result.report['levels'][0]['parts'][0]['comparison']
        for record,key,value in [(result.report['policy']['budgets'],'triangles',100),
                                 (comparison,'surface_distance_max',0.),
                                 (comparison['volume'],'target_m3',0.)]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temp:
                original=record[key]
                record[key]=value
                with self.assertRaises(RigError) as error:
                    export_lods(result,Path(temp)/'lods')
                self.assertEqual(error.exception.report['code'],'MODEL3D_LOD_CHANGED')
                self.assertEqual(list(Path(temp).iterdir()),[])
                record[key]=original

    def test_combined_glb_respects_source_limit_before_publication(self):
        for i in range(3):
            part=copy.deepcopy(self.mesh)
            part.id=f'part{i}'
            self.geometry.meshes.append(part)
        result=self.generate(limits={'source_bytes':30000})
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RigError) as error:
                export_lods(result,Path(temp)/'lods')
            self.assertEqual(error.exception.report['code'],'RIG_LIMIT_SOURCE')
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_pinned_feature_vertices_stay_exact_and_measured_export_rejects_tamper(self):
        from model3d_optimization_remesh import vertex_cluster_remesh
        m=copy.deepcopy(self.mesh);m.attributes={}
        reduced=vertex_cluster_remesh(m,cell_size=.16,source_version='v',protected_vertices=[0,1])
        for vertex in [0,1]:
            self.assertTrue(np.any(np.all(reduced.mesh.positions==m.positions[vertex],axis=1)))
        result=self.generate();result.levels[1].meshes[0].positions[0,0]+=.1
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RigError):export_lods(result,Path(temp)/'tampered')
            self.assertFalse((Path(temp)/'tampered').exists())
    def test_request_work_budgets_and_invalid_policies(self):
        for kwargs in [dict(resolution=True),dict(resolution=1000),dict(distance_budget=True),
                       dict(distance_budget=0),dict(distance_budget=1),dict(pixel_budget=1)]:
            with self.assertRaises(RigError):compare_meshes(self.mesh,self.mesh,**kwargs)
        with self.assertRaises(RigError):repair_mesh(self.mesh,policy={'orient':'yes'})
        for invalid in ([],False,0,''):
            with self.subTest(budgets=invalid),self.assertRaises(RigError):
                self.generate(budgets=invalid)
        with self.assertRaises(RigError):self.generate(budgets={'bogus':4})
        with self.assertRaises(RigError):self.generate(budgets={'triangles':10**5000})
        for options in [dict(cell_sizes=[1,10**1000]),dict(cell_sizes=[.08,.16],max_distance=10**1000)]:
            with self.assertRaises(RigError):generate_lods(self.geometry,source_version='v',**options)

if __name__=='__main__':unittest.main()
