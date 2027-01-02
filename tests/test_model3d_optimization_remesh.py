import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from model3d_optimization_remesh import vertex_cluster_remesh
from rig_demo import ellipsoid
from rig_errors import RigError
from rig_models import Mesh

class Remesh(unittest.TestCase):
    def sphere(self):
        mesh=ellipsoid('ball',[0,0,0],[1,1,1],0,latitudes=12,longitudes=24)
        mesh.attributes={};mesh.name='Semantic ball';mesh.region='head'
        return mesh
    def test_actual_remesh_reduces_real_surface_preserves_source(self):
        mesh=self.sphere();before=copy.deepcopy(mesh)
        result=vertex_cluster_remesh(mesh,cell_size=.3,source_version='asset-v1')
        self.assertLess(len(result.mesh.positions),len(mesh.positions));self.assertLess(len(result.mesh.triangles),len(mesh.triangles))
        self.assertGreater(result.report['max_vertex_displacement'],0)
        self.assertLessEqual(result.report['max_vertex_displacement'],np.sqrt(3)*.3)
        np.testing.assert_array_equal(mesh.positions,before.positions);np.testing.assert_array_equal(mesh.triangles,before.triangles)
        self.assertEqual(result.report['source_sha256'],hashlib.sha256(result.source_bytes).hexdigest())
        source=json.loads(result.source_bytes);np.testing.assert_array_equal(source['triangles'],mesh.triangles)
        self.assertEqual(result.mesh.name,'Semantic ball');self.assertEqual(result.mesh.region,'head')
        self.assertEqual(result.report['components'],1)
        self.assertTrue(result.report['volume']['available'])
        self.assertTrue(result.report['volume']['closed'])
        self.assertGreater(result.report['volume']['source_m3'],0)
        self.assertLess(result.report['volume']['target_m3'],result.report['volume']['source_m3'])
        np.testing.assert_allclose(np.linalg.norm(result.mesh.attributes['NORMAL'],axis=1),1)
    def test_identical_overlapping_components_never_merge(self):
        mesh=self.sphere();n=len(mesh.positions)
        mesh.positions=np.concatenate([mesh.positions,mesh.positions]);mesh.triangles=np.concatenate([mesh.triangles,mesh.triangles+n])
        result=vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
        self.assertEqual(result.report['components'],2)
        half=len(result.mesh.positions)//2
        np.testing.assert_allclose(result.mesh.positions[:half],result.mesh.positions[half:])
    def test_open_boundary_vertices_and_edges_preserved(self):
        # Fan with four protected boundary vertices and two close interior points.
        positions=np.array([[-1.,-1,0],[1,-1,0],[1,1,0],[-1,1,0],[0,0,0],[.01,0,0]])
        faces=np.array([[0,1,5],[1,2,5],[2,4,5],[2,3,4],[3,0,4],[0,5,4]])
        mesh=Mesh('patch',positions,faces)
        result=vertex_cluster_remesh(mesh,cell_size=.5,source_version='open')
        np.testing.assert_array_equal(result.mesh.positions[:4],positions[:4])
        self.assertEqual(result.report['protected_boundary_vertices'],4)
        self.assertFalse(result.report['volume']['available'])
        self.assertFalse(result.report['volume']['closed'])
        self.assertEqual(len(result.mesh.triangles),4)
    def test_subcell_handle_cannot_disappear_from_closed_shell(self):
        # Square tube with a hole through its center, all in one unit cell.
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        positions=[]
        for radius,z in [(.3,2.4),(.3,2.6),(.1,2.6),(.1,2.4),(2.5,1)]:
            positions.extend([[x,y,z] for x,y in .5+radius*corners])
        positions.append([.5,.5,0])
        faces=[]
        def quad(a,b,c,d):
            faces.extend([[a,b,c],[a,c,d]])
        for ring in range(4):
            for i in range(4):
                if ring==3 and i==0:
                    continue  # Leave one bottom quad open for the attachment.
                a,b=4*ring,4*((ring+1)%4)
                j=(i+1)%4
                quad(a+i,a+j,b+j,b+i)
        rim=[0,1,13,12]
        for i in range(4):
            j=(i+1)%4
            quad(16+i,16+j,rim[j],rim[i])
            faces.append([16+j,16+i,20])
        mesh=Mesh('handle',np.array(positions),np.array(faces))
        fine=vertex_cluster_remesh(mesh,cell_size=.01,source_version='v')
        self.assertEqual(fine.report['protected_boundary_vertices'],0)
        with self.assertRaisesRegex(RigError,'Euler'):
            vertex_cluster_remesh(mesh,cell_size=1,source_version='v')

    def test_rejects_attribute_and_morph_loss(self):
        for attribute in ['NORMAL','TEXCOORD_0','TANGENT']:
            mesh=self.sphere();mesh.attributes={attribute:np.zeros((len(mesh.positions),3))}
            with self.assertRaises(RigError):vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
        mesh=self.sphere();mesh.morphs={'move':{'POSITION':np.zeros_like(mesh.positions)}}
        with self.assertRaises(RigError):vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
    def test_rejects_unsafe_input_and_coarse_grid(self):
        for edit in ['duplicate','flip','nonfinite','invalid','degenerate','integerprecision']:
            mesh=self.sphere()
            if edit=='duplicate':mesh.triangles=np.vstack([mesh.triangles,mesh.triangles[0]])
            if edit=='flip':mesh.triangles[0]=mesh.triangles[0,::-1]
            if edit=='nonfinite':mesh.positions[0,0]=np.inf
            if edit=='invalid':mesh.triangles[0,0]=len(mesh.positions)
            if edit=='degenerate':mesh.triangles[0,0]=mesh.triangles[0,1]
            if edit=='integerprecision':mesh.positions=np.full_like(mesh.positions,2**60,dtype=np.int64)
            with self.subTest(edit=edit),self.assertRaises(RigError):vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
        with self.assertRaises(RigError):vertex_cluster_remesh(self.sphere(),cell_size=100,source_version='v1')
    def test_pinched_vertex_fans_rejected(self):
        positions=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]])
        faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3],[0,5,4],[0,4,6],[0,6,5],[4,5,6]])
        with self.assertRaises(RigError):vertex_cluster_remesh(Mesh('pinch',positions,faces),cell_size=.01,source_version='v1')
    def test_real_native_glb_roundtrip(self):
        import tempfile
        from rig_models import Geometry
        from rig_gltf import export_geometry
        from rig_import import load_character_model
        result=vertex_cluster_remesh(self.sphere(),cell_size=.3,source_version='v1')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'remeshed.glb';export_geometry(Geometry([result.mesh],[{}]),path)
            geometry=load_character_model(path).geometry
            self.assertEqual(geometry.triangle_count,len(result.mesh.triangles))
            np.testing.assert_allclose(geometry.meshes[0].positions,result.mesh.positions,atol=1e-7)
    def test_translated_tetra_normals_are_translation_and_scale_invariant(self):
        base=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        expected=np.array([[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
        expected/=np.linalg.norm(expected,axis=1)[:,None]
        for scale,offset in [(1.,2e6),(1.,1e9),(1e-9,2e-3),(1e9,1e15)]:
            with self.subTest(scale=scale,offset=offset):
                positions=base*scale+offset
                result=vertex_cluster_remesh(Mesh('tetra',positions,faces),cell_size=scale*.01,source_version='v1')
                np.testing.assert_array_equal(result.mesh.positions,positions)
                np.testing.assert_allclose(result.mesh.attributes['NORMAL'],expected,atol=1e-9)
                self.assertEqual(result.report['max_vertex_displacement'],0.)
    def test_protected_boundary_singletons_are_bit_exact(self):
        positions=np.array([[1e9+.1,.123456789,.2],[1e9+1.1,.123456789,.2],[1e9+.1,1.123456789,.2]])
        mesh=Mesh('boundary',positions,np.array([[0,1,2]]))
        result=vertex_cluster_remesh(mesh,cell_size=.01,source_version='v1')
        np.testing.assert_array_equal(result.mesh.positions,positions)
        np.testing.assert_array_equal(result.mesh.positions.view(np.uint64),positions.view(np.uint64))
        self.assertEqual(result.report['max_vertex_displacement'],0.)
        self.assertEqual(result.report['rms_vertex_displacement'],0.)
    def test_protected_positions_require_lossless_conversion(self):
        mesh=self.sphere()
        mesh.positions=mesh.positions.astype(np.longdouble)
        mesh.positions[0,1]=np.nextafter(np.longdouble(1),np.longdouble(2))
        if mesh.positions[0,1]!=np.longdouble(float(mesh.positions[0,1])):
            with self.assertRaisesRegex(RigError,'float64'):
                vertex_cluster_remesh(mesh,cell_size=.3,source_version='v',protected_vertices=[0])
        else:
            result=vertex_cluster_remesh(mesh,cell_size=.3,source_version='v',protected_vertices=[0])
            np.testing.assert_array_equal(mesh.positions[0],result.mesh.positions[0])

    def test_displacement_reports_actual_world_coordinate_differences(self):
        mesh=self.sphere();mesh.positions+=1e9
        result=vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
        # Recover the exact algorithm's component-local grid correspondence and
        # independently measure displacement from the actual stored coordinates.
        grid=np.floor((mesh.positions-mesh.positions.min(axis=0))/.3).astype(int)
        buckets={};mapping=[]
        for cell in grid:
            key=tuple(cell)
            if key not in buckets:buckets[key]=len(buckets)
            mapping.append(buckets[key])
        distances=np.hypot.reduce(mesh.positions-result.mesh.positions[mapping],axis=1)
        self.assertEqual(result.report['max_vertex_displacement'],float(distances.max()))
        self.assertEqual(result.report['rms_vertex_displacement'],float(np.hypot.reduce(distances/np.sqrt(len(distances)))))
        self.assertGreater(result.report['max_vertex_displacement'],0)
    def test_different_scale_components_keep_valid_normals(self):
        base=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        positions=np.vstack([base*.1,base*1e3+1e9])
        mesh=Mesh('multi',positions,np.vstack([faces,faces+4]))
        result=vertex_cluster_remesh(mesh,cell_size=.01,source_version='v1')
        self.assertEqual(result.report['components'],2)
        np.testing.assert_allclose(result.mesh.attributes['NORMAL'][:4],result.mesh.attributes['NORMAL'][4:])
        np.testing.assert_array_equal(result.mesh.positions,positions)
    def test_resource_numeric_boundaries(self):
        for size in [True,0,-1,float('nan'),10**5000]:
            with self.subTest(size=type(size)),self.assertRaises(RigError):vertex_cluster_remesh(self.sphere(),cell_size=size,source_version='v1')
        for limits in [{'memory_bytes':1},{'vertices':1},{'triangles':1},{'source_bytes':1},{'memory_bytes':True},{'vertices':3.5}]:
            with self.subTest(limits=limits),self.assertRaises(RigError):vertex_cluster_remesh(self.sphere(),cell_size=.3,source_version='v1',limits=limits)
        vertex_cluster_remesh(self.sphere(),cell_size=.3,source_version='v1',limits={'vertices':1000.0})
        for label in ['',True,'bad\nlabel']:
            with self.assertRaises(RigError):vertex_cluster_remesh(self.sphere(),cell_size=.3,source_version=label)
    def test_deterministic_and_fine_grid_identity(self):
        mesh=self.sphere()
        a=vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1');b=vertex_cluster_remesh(mesh,cell_size=.3,source_version='v1')
        np.testing.assert_array_equal(a.mesh.positions,b.mesh.positions);np.testing.assert_array_equal(a.mesh.triangles,b.mesh.triangles)
        fine=vertex_cluster_remesh(mesh,cell_size=.001,source_version='v1')
        np.testing.assert_allclose(fine.mesh.positions,mesh.positions,atol=1e-15)
        np.testing.assert_array_equal(fine.mesh.triangles,mesh.triangles)

    def test_dense_pinned_sphere_repairs_local_faults_across_cells(self):
        from model3d_geometry import sphere
        mesh=sphere(.5,segments=128,rings=64,name='dense')
        mesh.attributes={}
        rng=np.random.default_rng(42)
        pins2=[int(i) for i in rng.choice(len(mesh.positions),size=2,replace=False)]
        pins10=[int(i) for i in rng.choice(len(mesh.positions),size=10,replace=False)]
        # Clean dense sphere previously failed at 0.04 (duplicate faces) and 0.20 (leftover vertex).
        for cell in (.04,.20):
            clean=vertex_cluster_remesh(mesh,cell_size=cell,source_version='v1')
            self.assertLess(len(clean.mesh.triangles),len(mesh.triangles))
            self.assertEqual(clean.report['components'],1)
        for pins in (pins2,pins10):
            counts=[]
            for cell in (.04,.08,.16):
                result=vertex_cluster_remesh(mesh,cell_size=cell,source_version='v1',protected_vertices=pins)
                counts.append(len(result.mesh.triangles))
                self.assertEqual(result.report['components'],1)
                self.assertLessEqual(result.report['max_vertex_displacement'],np.sqrt(3)*cell+1e-12)
                for p in pins:
                    self.assertTrue(np.any(np.all(result.mesh.positions==mesh.positions[p],axis=1)))
            self.assertGreater(len(mesh.triangles),counts[0])
            self.assertGreater(counts[0],counts[1])
            self.assertGreater(counts[1],counts[2])
        # Determinism on a mesh that requires local cluster splitting.
        first=vertex_cluster_remesh(mesh,cell_size=.08,source_version='v1',protected_vertices=pins10)
        second=vertex_cluster_remesh(mesh,cell_size=.08,source_version='v1',protected_vertices=pins10)
        np.testing.assert_array_equal(first.mesh.positions,second.mesh.positions)
        np.testing.assert_array_equal(first.mesh.triangles,second.mesh.triangles)

    def test_dense_noisy_and_rotated_spheres_repair_locally(self):
        from model3d_geometry import sphere
        base=sphere(.5,segments=128,rings=64,name='dense')
        base.attributes={}
        rng=np.random.default_rng(7)
        noisy=copy.deepcopy(base)
        noisy.positions=noisy.positions*(1.+rng.uniform(-.005,.005,size=(len(noisy.positions),1)))
        a,b,g=.37,.51,.23
        rx=np.array([[1.,0.,0.],[0.,np.cos(a),-np.sin(a)],[0.,np.sin(a),np.cos(a)]])
        ry=np.array([[np.cos(b),0.,np.sin(b)],[0.,1.,0.],[-np.sin(b),0.,np.cos(b)]])
        rz=np.array([[np.cos(g),-np.sin(g),0.],[np.sin(g),np.cos(g),0.],[0.,0.,1.]])
        rotated=copy.deepcopy(base)
        rotated.positions=rotated.positions@(rx@ry@rz).T
        for label,mesh in (('noisy',noisy),('rotated',rotated)):
            with self.subTest(case=label):
                counts=[]
                for cell in (.04,.08,.16):
                    result=vertex_cluster_remesh(mesh,cell_size=cell,source_version='v1')
                    counts.append(len(result.mesh.triangles))
                    self.assertEqual(result.report['components'],1)
                    self.assertEqual(result.report['protected_boundary_vertices'],0)
                    self.assertLessEqual(result.report['max_vertex_displacement'],np.sqrt(3)*cell+1e-12)
                self.assertGreater(len(mesh.triangles),counts[0])
                self.assertGreater(counts[0],counts[1])
                self.assertGreater(counts[1],counts[2])

    def test_dense_open_bowl_with_pins_preserves_boundary_and_pins(self):
        from model3d_geometry import sphere
        base=sphere(.5,segments=96,rings=48,name='bowl')
        keep=np.all(base.positions[base.triangles,1]<=.05,axis=1)
        used,inverse=np.unique(base.triangles[keep],return_inverse=True)
        a,b=.41,.29
        rx=np.array([[1.,0.,0.],[0.,np.cos(a),-np.sin(a)],[0.,np.sin(a),np.cos(a)]])
        ry=np.array([[np.cos(b),0.,np.sin(b)],[0.,1.,0.],[-np.sin(b),0.,np.cos(b)]])
        bowl=Mesh('bowl',base.positions[used]@(rx@ry).T,inverse.reshape(-1,3))
        rng=np.random.default_rng(11)
        pins=[int(i) for i in rng.choice(len(bowl.positions),size=5,replace=False)]
        counts=[]
        for cell in (.08,.16):
            result=vertex_cluster_remesh(bowl,cell_size=cell,source_version='v1',protected_vertices=pins)
            counts.append(len(result.mesh.triangles))
            self.assertEqual(result.report['components'],1)
            self.assertGreater(result.report['protected_boundary_vertices'],0)
            for p in pins:
                self.assertTrue(np.any(np.all(result.mesh.positions==bowl.positions[p],axis=1)))
        self.assertGreater(len(bowl.triangles),counts[0])
        self.assertGreater(counts[0],counts[1])

    def test_collapsed_component_still_rejected(self):
        from model3d_geometry import sphere
        large=sphere(.5,segments=24,rings=12,name='large');large.attributes={}
        small=sphere(.02,segments=8,rings=4,name='small');small.attributes={}
        small.positions=small.positions+np.array([2.,0.,0.])
        combined=Mesh('two',np.vstack([large.positions,small.positions]),
                      np.vstack([large.triangles,small.triangles+len(large.positions)]))
        with self.assertRaises(RigError) as error:
            vertex_cluster_remesh(combined,cell_size=.1,source_version='v1')
        self.assertEqual(error.exception.report['code'],'MODEL3D_REMESH_TOPOLOGY')

    def test_remesh_volume_handles_disjoint_opposite_winding_shells(self):
        from model3d_optimization_remesh import closed_mesh_volume
        one=self.sphere()
        single_vol=closed_mesh_volume(one.positions,one.triangles)['volume_m3']
        n=len(one.positions)
        two=Mesh('pair',np.vstack([one.positions,one.positions+np.array([3.,0.,0.])]),
                 np.vstack([one.triangles,one.triangles[:,[0,2,1]]+n]))
        result=vertex_cluster_remesh(two,cell_size=.3,source_version='v1')
        self.assertEqual(result.report['components'],2)
        vol=result.report['volume']
        self.assertTrue(vol['available'])
        self.assertTrue(vol['closed'])
        self.assertAlmostEqual(vol['source_m3'],2.0*single_vol,places=10)
        self.assertGreater(vol['target_m3'],single_vol)
        self.assertLess(vol['target_m3'],vol['source_m3'])

if __name__=='__main__':unittest.main()
