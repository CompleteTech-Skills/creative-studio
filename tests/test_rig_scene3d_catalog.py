"""Actual catalog geometry, deterministic identities and portable project closure."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from rig_errors import RigError
from rig_math import qmatrix
from scene3d_catalog import PRESETS,catalog
from scene3d_environment import plan,create_environment,load_meshes
from scene3d_contracts import load_project


def recipe(preset,**parameters):
    return dict(id='catalog',version=1,seed=7,generator='template',parameters=dict(preset=preset,**parameters),budget=128)


class CatalogTests(unittest.TestCase):
    def test_all_declared_templates_emit_actual_bounded_meshes(self):
        self.assertEqual(len(catalog()),21)
        for preset in PRESETS:
            with self.subTest(preset=preset):
                objects=plan(recipe(preset))
                self.assertGreater(len(objects),3)
                self.assertEqual(len({o['id'] for o in objects}),len(objects))
                self.assertLessEqual(len(objects),128)
                for item in objects:
                    item['mesh'].validate()
                    rotation=qmatrix(item['rotation']) if item['rotation'] is not None else np.eye(3)
                    points=np.asarray(item['mesh'].vertices)@rotation.T+item['position']
                    self.assertTrue((points>=[-40,-5,-40]).all())
                    self.assertTrue((points<=[40,30,40]).all())
                    self.assertTrue(item['mesh'].obj().startswith(b'# Scene3D'))

    def test_catalog_is_deterministic_and_uniform_scale_is_explicit(self):
        a=plan(recipe('village'));b=plan(recipe('village'));scaled=plan(recipe('village',scale=2))
        self.assertEqual([o['id'] for o in a],[o['id'] for o in b])
        for x,y,z in zip(a,b,scaled):
            self.assertEqual(x['mesh'].obj(),y['mesh'].obj())
            np.testing.assert_allclose(z['mesh'].vertices,np.asarray(x['mesh'].vertices)*2)
            np.testing.assert_allclose(z['position'],np.asarray(x['position'])*2)
        self.assertEqual([o['mesh'].obj() for o in plan(recipe('village',detail=12.0))],[o['mesh'].obj() for o in a])
        low=plan(recipe('alien-landscape',detail=6));high=plan(recipe('alien-landscape',detail=24))
        self.assertLess(sum(len(o['mesh'].triangles) for o in low),sum(len(o['mesh'].triangles) for o in high))
        original=catalog();original[0]['input_schema']['properties']['scale']['maximum']=999
        self.assertEqual(catalog()[0]['input_schema']['properties']['scale']['maximum'],10)

    def test_modeled_cavern_is_hollow_and_not_a_heightfield_claim(self):
        cave=next(o for o in plan(recipe('cavern')) if 'modeled-cave' in o['id'])
        # Hollow pipe leaves every vertex away from its axis, including real open annular ends.
        vertices=np.asarray(cave['mesh'].vertices)
        radii=np.hypot(vertices[:,0],vertices[:,2])
        self.assertGreaterEqual(radii.min(),5-1e-8)
        self.assertGreater(radii.max(),5.9)
        self.assertAlmostEqual(np.ptp(vertices[:,1]),24)
        caps=[vertices[face] for face in cave['mesh'].triangles if np.ptp(vertices[face][:,1])<1e-8]
        self.assertTrue(caps)
        for cap in caps:
            p=cap[:,[0,2]];signs=[]
            for a,b in zip(p,np.roll(p,-1,axis=0)):
                edge=b-a;signs.append(edge[0]*(-a[1])-edge[1]*(-a[0]))
            self.assertFalse(all(v>=0 for v in signs) or all(v<=0 for v in signs),'An end cap fills the cave entrance.')
        self.assertTrue(any('modeled hollow tube' in text for entry in catalog() if entry['id']=='cavern' for text in entry['limitations']))

    def test_actual_template_assets_reopen_from_immutable_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            for preset in ('village','castle','cavern','control-room'):
                root=Path(temp)/preset;create_environment(root,recipe(preset))
                bundle=load_project(root);scene_path=bundle['project']['scenes'][-1]['path']
                meshes=load_meshes(root,scene_path)
                self.assertEqual(set(meshes),{o['id'] for o in plan(recipe(preset))})
                self.assertGreater(sum(len(m['triangles']) for m in meshes.values()),100)

    def test_invalid_catalog_inputs_and_output_budgets_fail(self):
        for p in ({'preset':'unknown'},{'preset':'castle','scale':0},{'preset':'castle','detail':3},
                  {'preset':'castle','unsupported':True},
                  {'preset':'castle','scale':10**400},{'preset':'castle','detail':10**400}):
            candidate=recipe('castle');candidate['parameters']=p
            with self.assertRaises(RigError):plan(candidate)
        with self.assertRaises(RigError):plan(dict(recipe('castle'),budget=3))
        with self.assertRaises(RigError):plan(dict(recipe('castle'),id='a'*25))


def equivalence_recipe(preset, *, seed=7, scale=1, detail=12, budget=128, **parameters):
    values = dict(preset=preset, scale=scale, detail=detail)
    values.update(parameters)
    return dict(id='equivalence', version=1, seed=seed, generator='template',
                parameters=values, budget=budget)


def mesh_value(mesh):
    return dict(vertices=mesh.vertices, triangles=mesh.triangles,
                texcoords=mesh.texcoords)


def object_value(item):
    return dict(id=item['id'], position=item['position'], rotation=item['rotation'],
                mesh=mesh_value(item['mesh']),
                lods=[mesh_value(lod) for lod in item.get('lods', [])])


def output_digest(objects):
    payload = json.dumps([object_value(item) for item in objects], sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


class CatalogEquivalenceTests(unittest.TestCase):
    def test_dispatch_is_one_flat_match_with_nineteen_sibling_cases(self):
        source = Path(__file__).resolve().parents[1] / 'scripts' / 'scene3d_catalog.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == 'template_objects')
        self.assertEqual(sum(isinstance(node, ast.If) for node in ast.walk(function)), 0)
        matches = [node for node in ast.walk(function) if isinstance(node, ast.Match)]
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(matches[0].cases), 19)

    def test_all_presets_and_seed_scale_detail_variants_are_complete_and_deterministic(self):
        self.assertEqual(len(PRESETS), 21)
        for name in PRESETS:
            for variant in ({}, {'seed': 42}, {'seed': 991, 'scale': 1.75, 'detail': 18}):
                with self.subTest(preset=name, variant=variant):
                    first = plan(equivalence_recipe(name, **variant))
                    second = plan(equivalence_recipe(name, **variant))
                    self.assertEqual(output_digest(first), output_digest(second))
                    self.assertGreater(len(first), 0)
                    self.assertEqual(len({item['id'] for item in first}), len(first))
                    self.assertTrue(all(item['mesh'].vertices and item['mesh'].triangles
                                        for item in first))

    def test_representative_ordered_geometry_values(self):
        village = plan(equivalence_recipe('village'))
        self.assertEqual([item['id'] for item in village[:3]],
                         ['equivalence-land-ground', 'equivalence-house-0-floor-0',
                          'equivalence-house-0-ceiling-0'])
        well = next(item for item in village if item['id'] == 'equivalence-well-mesh')
        self.assertEqual(well['position'], [0.0, 0.6, 0.0])
        self.assertEqual(well['mesh'].vertices[0], [1.4, -0.6, 0.0])
        self.assertEqual(well['mesh'].triangles[0], [0, 12, 13])
        self.assertIsNone(well['mesh'].texcoords)

        station = plan(equivalence_recipe('space-station'))
        ring = next(item for item in station if item['id'] == 'equivalence-technical-ring-0-mesh')
        self.assertEqual(ring['position'], [0.0, 1.5, 0.0])
        self.assertEqual(ring['rotation'], [0, 0, 0.7071067811865476, 0.7071067811865476])
        self.assertGreater(len(ring['mesh'].vertices), 90)

    def test_returned_geometry_and_catalog_schema_are_independent(self):
        original = plan(equivalence_recipe('castle'))
        expected_vertex = original[0]['mesh'].vertices[0][:]
        original[0]['mesh'].vertices[0][0] += 1234
        self.assertEqual(plan(equivalence_recipe('castle'))[0]['mesh'].vertices[0], expected_vertex)

        schemas = catalog()
        schemas[0]['input_schema']['properties']['scale']['maximum'] = 1234
        self.assertEqual(catalog()[0]['input_schema']['properties']['scale']['maximum'], 10)

    def test_unknown_preset_error_and_node_budget_failure(self):
        invalid = equivalence_recipe('castle')
        invalid['parameters']['preset'] = 'unknown'
        with self.assertRaises(RigError) as caught:
            plan(invalid)
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_EDIT')
        self.assertEqual(str(caught.exception), 'Unknown environment template.')

        with self.assertRaises(RigError) as caught:
            plan(equivalence_recipe('castle', budget=3))
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_LAYOUT')
        self.assertEqual(str(caught.exception), 'Template node budget exceeded.')


if __name__=='__main__':unittest.main()
