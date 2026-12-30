import hashlib, json, pathlib, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, canonical_bytes, default_surface
from lookdev_material_export import export_materials
from rig_errors import RigError
from rig_gltf import read_gltf
from rig_models import Geometry, Mesh
from test_lookdev_contracts import common, graph, policy, reference

class ExportTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
  p=np.asarray([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float); f=np.asarray([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
  self.geo=Geometry([Mesh('shell',p,f,name='Shell'),Mesh('trim',p+[2,0,0],f.copy(),name='Trim')])
  a=default_surface(); a.update(base_color=[.2,.4,.8,1],roughness=.25,ior=1.33,clearcoat={'weight':.4,'roughness':.2})
  b=default_surface(); b.update(base_color=[.05,.06,.07,1],roughness=.9)
  self.a=dict(**common('material3d','paint'),workflow='metallic-roughness',surface=a,texture_slots={},variants={},render_policy=policy())
  self.b=dict(**common('material3d','rubber'),workflow='metallic-roughness',surface=b,texture_slots={},variants={},render_policy=policy())
  self.reg=Registry([('paint.json',canonical_bytes(self.a)),('rubber.json',canonical_bytes(self.b))])
  self.pa=reference(self.a,'paint.json'); self.rb=reference(self.b,'rubber.json'); self.out=pathlib.Path(self.tmp.name)/'mesh.glb'

 def test_roundtrip_factors_assignment_and_loss_digest(self):
  report=export_materials(self.geo,self.reg,{'shell':self.pa,'trim':self.pa},self.out)
  digest=hashlib.sha256(self.out.read_bytes()).hexdigest(); self.assertEqual(report['output']['sha256'],digest)
  doc=read_gltf(self.out).json
  self.assertEqual([m['primitives'][0]['material'] for m in doc['meshes']],[0,0]); self.assertEqual(len(doc['materials']),1)
  mat=doc['materials'][0]; self.assertEqual(mat['pbrMetallicRoughness']['roughnessFactor'],.25)
  self.assertEqual(mat['extensions']['KHR_materials_ior']['ior'],1.33)
  self.assertEqual(doc['extensionsUsed'],['KHR_materials_clearcoat','KHR_materials_ior'])
  rd=read_gltf(self.out)
  np.testing.assert_allclose(rd.accessor(doc['meshes'][0]['primitives'][0]['attributes']['POSITION']),self.geo.meshes[0].positions,atol=1e-6)
  np.testing.assert_allclose(rd.accessor(doc['meshes'][1]['primitives'][0]['attributes']['POSITION']),self.geo.meshes[1].positions,atol=1e-6)
  sidecar=self.out.with_suffix('.glb.loss.json')
  self.assertTrue(sidecar.is_file())
  self.assertEqual(json.loads(sidecar.read_text()),report)
  self.assertEqual(report['output']['sha256'],digest)
  self.assertEqual(report['unsupported_features'],[])
  self.assertEqual(report['source_revisions'][0]['id'],'paint')

 def test_distinct_bindings(self):
  export_materials(self.geo,self.reg,{'shell':self.pa,'trim':self.rb},self.out)
  doc=read_gltf(self.out).json
  self.assertEqual([m['primitives'][0]['material'] for m in doc['meshes']],[0,1])
  self.assertEqual(len(doc['materials']),2)

 def test_missing_or_stale_pin_does_not_publish(self):
  for pins in ({'shell':self.pa},{'shell':self.pa,'trim':{**self.pa,'sha256':'0'*64}}):
   with self.assertRaises(RigError): export_materials(self.geo,self.reg,pins,self.out)
   self.assertFalse(self.out.exists()); self.assertFalse(self.out.with_suffix('.glb.loss.json').exists())

 def test_unsupported_graph_does_not_publish(self):
  g=graph(); gr=reference(g,'graph.json')
  self.a['graph']=gr; self.a['dependencies']=[gr]
  reg=Registry([('paint.json',canonical_bytes(self.a)),('graph.json',canonical_bytes(g))]); pin=reference(self.a,'paint.json')
  with self.assertRaises(RigError): export_materials(self.geo,reg,{'shell':pin,'trim':pin},self.out)
  self.assertFalse(self.out.exists()); self.assertFalse(self.out.with_suffix('.glb.loss.json').exists())

 def test_malformed_transform_does_not_publish(self):
  with self.assertRaises(RigError):
   export_materials(self.geo,self.reg,{'shell':self.pa,'trim':self.pa},self.out,mesh_to_world={'shell':[[1,0],[0,1]]})
  self.assertFalse(self.out.exists()); self.assertFalse(self.out.with_suffix('.glb.loss.json').exists())

 def test_rotated_transform_is_column_major_4x4(self):
  rotation=[[0,-1,0],[1,0,0],[0,0,1]]
  export_materials(self.geo,self.reg,{'shell':self.pa,'trim':self.rb},self.out,mesh_to_world={'shell':rotation})
  nodes={node['name']:node for node in read_gltf(self.out).json['nodes']}
  self.assertEqual(nodes['shell']['matrix'],[0,1,0,0,-1,0,0,0,0,0,1,0,0,0,0,1])

 def test_volume_thickness_conversion_is_per_mesh_transform(self):
  self.a['surface'].update(transmission=.9,volume={'thickness_meters':.08,'attenuation_distance_meters':2.,'attenuation_color':[.8,.9,1.]})
  reg=Registry([('paint.json',canonical_bytes(self.a))]); pin=reference(self.a,'paint.json')
  export_materials(self.geo,reg,{'shell':pin,'trim':pin},self.out,mesh_to_world={'shell':[[2,0,0],[0,2,0],[0,0,2]],'trim':[[4,0,0],[0,4,0],[0,0,4]]})
  doc=read_gltf(self.out).json
  self.assertEqual([m['primitives'][0]['material'] for m in doc['meshes']],[0,1])
  self.assertEqual(doc['materials'][0]['extensions']['KHR_materials_volume']['thicknessFactor'],.04)
  self.assertEqual(doc['materials'][1]['extensions']['KHR_materials_volume']['thicknessFactor'],.02)
  self.assertEqual([node['scale'] for node in doc['nodes']],[ [2,2,2], [4,4,4] ])

if __name__ == '__main__': unittest.main()
