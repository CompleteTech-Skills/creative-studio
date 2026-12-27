import copy
import json
from pathlib import Path
import tempfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from model3d_geometry import sphere,box
from model3d_optimization import (generate_lods,compare_meshes,repair_mesh,mesh_hash,
                                 invalidated_derivatives,export_lods)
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
        self.assertIn("](references/model3d/collider-vertex-limit-status.md)", models)
        self.assertIn("python scripts/model3d_optimization.py", models)
        self.assertIn("](references/model3d/optimization.md)", models)
        guide = (Path(__file__).resolve().parents[1] / "references/model3d/optimization.md").read_text(encoding="utf-8")
        self.assertIn("surface_distance_max", guide)
        self.assertIn("--distance-budget", guide)
        self.assertIn("comparison.volume", guide)
        self.assertIn("CAD", guide)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.mesh=sphere(.5,segments=24,rings=12,name='face')
        self.mesh.name='Face';self.mesh.region='head'
        self.geometry=Geometry([self.mesh],[dict(name='clay',pbrMetallicRoughness=dict(
            baseColorFactor=[.7,.2,.1,1],metallicFactor=0.,roughnessFactor=.65))])
    def generate(self,**kwargs):
        return generate_lods(self.geometry,cell_sizes=[.08,.16],source_version='source-v1',
            regenerate_normals=True,max_distance=.15,min_silhouette_iou=.85,**kwargs)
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
        self.assertGreater(hole_measured['surface_distance_forward_max'],0.07)
        self.assertLess(hole_measured['surface_distance_forward_max'],0.08)
        self.assertLess(hole_measured['surface_distance_reverse_max'],1e-10)
        self.assertFalse(hole_measured['volume']['available'])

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
            self.assertEqual(report['policy']['pixel_budget'],100000)
            self.assertEqual(report['policy']['distance_budget'],1000000)
            self.assertTrue(report['levels'][0]['parts'][0]['comparison']['volume']['available'])
            self.assertGreater(report['levels'][0]['parts'][0]['comparison']['distance_tests'][0],0)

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
    def test_all_real_export_levels_independently_reimport_and_exclusive_publication(self):
        result=self.generate()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'lods';export_lods(result,root)
            for i,level in enumerate(result.levels):
                geometry=load_character_model(root/f'lod{i}'/'model.glb').geometry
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
            self.assertEqual((root/'lods.json').read_bytes(),result.receipt)
            source=load_geometry(root,json.loads((root/'source.json').read_text()))
            deps={'preview':json.loads((root/'lods.json').read_text())['source_meshes']}
            self.assertEqual(invalidated_derivatives(self.geometry,source,deps),[])
            source.meshes[0].triangles[0]=source.meshes[0].triangles[0,::-1]
            self.assertEqual(invalidated_derivatives(self.geometry,source,deps),['preview'])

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
