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
        self.assertGreater(result.report['levels'][1]['parts'][0]['comparison']['sampled_surface_distance_max'],0)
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
        result=self.generate(samples=129,pair_budget=129*16128)
        for level in result.report['levels']:
            self.assertEqual(level['parts'][0]['comparison']['samples'],[129,129])
        with self.assertRaises(RigError) as error:
            self.generate(samples=129,pair_budget=129*16128-1)
        self.assertEqual(error.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')

    def test_dense_pinned_and_irregular_lods_succeed(self):
        base=sphere(.5,segments=128,rings=64,name='face')
        rng=np.random.default_rng(19)
        pins=[int(i) for i in rng.choice(len(base.positions),size=10,replace=False)]
        self.geometry.meshes[0]=copy.deepcopy(base)
        pinned=self.generate(samples=32,pair_budget=32*16128,protected_vertices={'face':pins})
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
        noisy_rot=self.generate(samples=32,pair_budget=32*16128)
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
                  '--samples','17','--pair-budget','8976','--pixel-budget','100000']
            with patch.object(sys,'argv',args),redirect_stdout(StringIO()) as output:
                status=main()
            self.assertEqual(status,0,output.getvalue())
            report=json.loads((destination/'lods.json').read_text())
            self.assertEqual(report['policy']['pixel_budget'],100000)
            self.assertEqual(report['policy']['samples'],17)
            self.assertEqual(report['policy']['pair_budget'],8976)
            self.assertEqual(report['levels'][0]['parts'][0]['comparison']['samples'],[17,17])

    def test_raster_work_budget_applies_to_generation(self):
        with self.assertRaises(RigError) as caught:
            self.generate(pixel_budget=1)
        self.assertEqual(caught.exception.report['code'],'MODEL3D_LOD_METRIC_BUDGET')
        self.assertEqual(caught.exception.report['expected'],1)

    def test_distance_to_triangle_interior_far_from_origin(self):
        # The closest point has three sub-ULP offsets from the sampled vertex.
        origin=2.**32
        step=np.spacing(origin)
        face=np.array([[0,1,2]])
        def triangle(points):
            return Mesh('patch',origin+step*np.array(points),face)
        a,b,c=[-1,-1,3],[2,-1,0],[-1,2,0]
        source=triangle([[0,0,0],a,b])
        target=triangle([a,b,c])
        measured=compare_meshes(source,target,samples=1)
        self.assertAlmostEqual(measured['sampled_surface_distance_max']/step,1/np.sqrt(3))

    def test_metrics_use_native_precision_for_narrow_positions(self):
        mesh=copy.deepcopy(self.mesh)
        mesh.positions=(mesh.positions*200).astype(np.int8)
        reference=copy.deepcopy(mesh)
        reference.positions=mesh.positions.astype(float)
        self.assertEqual(compare_meshes(mesh,mesh),compare_meshes(reference,reference))

    def test_metrics_compare_identity_and_known_displacement(self):
        same=compare_meshes(self.mesh,self.mesh)
        self.assertLess(same['sampled_surface_distance_max'],1e-12)
        self.assertEqual([x['iou'] for x in same['silhouettes'].values()],[1.,1.,1.])
        shifted=copy.deepcopy(self.mesh);shifted.positions[:,0]+=3
        self.assertGreater(compare_meshes(self.mesh,shifted)['sampled_surface_distance_max'],2)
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
                                 (comparison,'sampled_surface_distance_max',0.)]:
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
        result=self.generate(limits={'source_bytes':30000},samples=8)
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
        for kwargs in [dict(samples=True),dict(resolution=1000),dict(pair_budget=1),dict(pixel_budget=1)]:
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
