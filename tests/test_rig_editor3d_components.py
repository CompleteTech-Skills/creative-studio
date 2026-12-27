"""Actual canonical two-component import projected through the saved editor."""
import os
import json
from pathlib import Path
import threading
import unittest
import numpy as np

import test_rig_scene3d_service as scene_service_tests
from scene3d_example import build_example
from scene3d_graph import SceneGraph
from scene3d_import import add_import, evaluate_imported_vertices, materialize
from scene3d_snapshot import snapshot_project
from editor3d_repository import EditorRepository
from editor3d_viewer import EditorServer, preview_snapshot
from rig_math import transform_points


class EditorImportedComponentTests(unittest.TestCase):
    def setUp(self):
        case = scene_service_tests.RealSceneImportTests(); case.setUp()
        self.addCleanup(case.doCleanups)
        imported = case.do_import(case.source('gltf'))
        bundle = build_example(case.root/'project')
        graph = SceneGraph.from_bundle(bundle, 'example-scene.json')
        add_import(graph, imported, 'model')
        materialize(case.library, imported.library_reference, case.root/'materialized')
        self.imported = imported
        self.native_root = case.root/'materialized/imports/imported/1.0.0/native'
        self.expected = evaluate_imported_vertices(graph, imported,
            case.root/'materialized/imports/imported/1.0.0/native')['nodes']
        manifest = case.library.resolve(imported.library_reference)
        payloads = {record['path']:case.library.read_file(imported.library_reference, record['path'])
            for record in manifest['files'] if record['path'] != imported.asset_reference['path']}
        saved = snapshot_project(case.root/'project', case.root/'portable', graph,
            scene_path='example-scene.json', derived_documents={imported.asset_reference['path']:imported.asset},
            extra_payloads=payloads, expected_project_sha256=bundle['inventory']['project.json']['sha256'])
        self.repository = EditorRepository.create(case.root/'portable', case.root/'repo', scene_path=saved['active_scene']['path'])

    def test_exact_native_mesh_membership_and_world_vertices_survive_projection(self):
        value = preview_snapshot(self.repository, self.repository.snapshot())
        graph = SceneGraph(value['scene'])
        from unittest.mock import patch
        with patch('editor3d_viewer.MAX_PREVIEW_VERTICES', 9):
            bounded = preview_snapshot(self.repository, self.repository.snapshot())
        self.assertTrue(all(bounded['viewport_nodes'][identifier]['format'] == 'geometry' for identifier in self.expected))
        for identifier, expected_meshes in self.expected.items():
            projection = value['viewport_nodes'][identifier]
            self.assertEqual(projection['format'], 'geometry')
            self.assertEqual({mesh['id'] for mesh in projection['meshes']}, set(expected_meshes))
            self.assertEqual(len(projection['meshes']), 1)
            world = graph.evaluate_base(identifier)['world_matrix']
            for mesh in projection['meshes']:
                actual = transform_points(np.asarray(world), mesh['positions'])
                np.testing.assert_allclose(actual, expected_meshes[mesh['id']], atol=1e-6)

    def test_native_material_ownership_and_omissions_survive_projection(self):
        # The existing source has no primitive material; the native importer owns
        # its synthetic default, which the projection must preserve unchanged.
        value = preview_snapshot(self.repository, self.repository.snapshot())
        for identifier in self.expected:
            projection = value['viewport_nodes'][identifier]
            self.assertEqual(projection['materials'], [{'name': 'Default material'}])
            self.assertEqual(projection['meshes'][0]['material'], 0)

        # Import a separate real glTF with an authored material whose PBR
        # properties are partially omitted, then project the saved component.
        case = scene_service_tests.RealSceneImportTests(); case.setUp()
        self.addCleanup(case.doCleanups)
        source = case.source('gltf')
        document = json.loads(source.read_text())
        authored = {'name': 'Authored', 'pbrMetallicRoughness': {'metallicFactor': 0},
                    'emissiveFactor': [1, 0.25, 0]}
        document['materials'] = [authored]
        document['meshes'][0]['primitives'][0]['material'] = 0
        source.write_text(json.dumps(document))
        imported = case.do_import(source)
        bundle = build_example(case.root/'project')
        graph = SceneGraph.from_bundle(bundle, 'example-scene.json')
        add_import(graph, imported, 'model')
        manifest = case.library.resolve(imported.library_reference)
        payloads = {record['path']: case.library.read_file(imported.library_reference, record['path'])
                    for record in manifest['files'] if record['path'] != imported.asset_reference['path']}
        saved = snapshot_project(case.root/'project', case.root/'portable', graph,
            scene_path='example-scene.json', derived_documents={imported.asset_reference['path']: imported.asset},
            extra_payloads=payloads, expected_project_sha256=bundle['inventory']['project.json']['sha256'])
        repository = EditorRepository.create(case.root/'portable', case.root/'repo', scene_path=saved['active_scene']['path'])
        value = preview_snapshot(repository, repository.snapshot())
        components = [node for node in value['scene']['nodes'] if 'source_component' in node.get('metadata', {})]
        self.assertTrue(components)
        for node in components:
            projection = value['viewport_nodes'][node['id']]
            self.assertEqual(projection['format'], 'geometry')
            self.assertEqual(projection['materials'], [authored])
            self.assertEqual(projection['meshes'][0]['material'], 0)

    def test_unsupported_material_bindings_are_diagnosed(self):
        from editor3d_components import _require_projectable_material
        from rig_errors import RigError
        for name, material in (
            ('baseColorTexture', {'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}),
            ('metallicRoughnessTexture', {'pbrMetallicRoughness': {'metallicRoughnessTexture': {'index': 0}}}),
            ('normalTexture', {'normalTexture': {'index': 0}}),
            ('occlusionTexture', {'occlusionTexture': {'index': 0}}),
            ('emissiveTexture', {'emissiveTexture': {'index': 0}}),
            ('KHR_materials_emissive_strength', {'extensions': {'KHR_materials_emissive_strength': {'emissiveStrength': 2}}}),
        ):
            with self.subTest(name=name), self.assertRaises(RigError) as raised:
                _require_projectable_material(material)
            self.assertIn(name, str(raised.exception))

    def test_material_capability_failure_becomes_unavailable_component(self):
        from unittest.mock import patch
        from rig_errors import RigError
        with patch('editor3d_components._require_projectable_material',
                   side_effect=RigError('EDITOR3D_VIEW_MATERIAL', 'emissiveTexture unsupported')):
            value = preview_snapshot(self.repository, self.repository.snapshot())
        for identifier in self.expected:
            projection = value['viewport_nodes'][identifier]
            self.assertEqual(projection['format'], 'unavailable')
            self.assertIn('emissiveTexture unsupported', projection['message'])

    def test_shared_resource_payload_is_bounded_before_component_publication(self):
        from unittest.mock import patch
        value = preview_snapshot(self.repository, self.repository.snapshot())
        first = value['viewport_nodes'][next(iter(self.expected))]
        one_component = len(json.dumps(dict(materials=first['materials'], images=first['images']),
            separators=(',', ':'), allow_nan=False).encode('utf-8'))
        with patch('editor3d_viewer.MAX_COMPONENT_RESOURCE_BYTES', one_component):
            bounded = preview_snapshot(self.repository, self.repository.snapshot())
        projections = [bounded['viewport_nodes'][identifier] for identifier in self.expected]
        self.assertEqual(sum(value['format'] == 'geometry' for value in projections), 1)
        unavailable = [value for value in projections if value['format'] == 'unavailable']
        self.assertEqual(len(unavailable), 1)
        self.assertIn('payload budget', unavailable[0]['message'])

    def test_aggregate_decoded_budget_counts_full_sparse_assets_once(self):
        from unittest.mock import patch
        case = scene_service_tests.RealSceneImportTests(); case.setUp(); self.addCleanup(case.doCleanups)
        source = case.source('gltf')
        imports = [case.do_import(source, asset_id=name) for name in ('first', 'second')]
        bundle = build_example(case.root/'project'); graph = SceneGraph.from_bundle(bundle, 'example-scene.json')
        for index, imported in enumerate(imports): add_import(graph, imported, 'model-'+str(index))
        document = graph.document(); keep=[]; retained=[]
        for node in document['nodes']:
            if 'source_component' in node.get('metadata', {}):
                key = node['asset']['path']
                if key in keep: continue
                keep.append(key); retained.append(node['id'])
            # Each asset retains only one three-vertex component, but its
            # cached native geometry still contains six decoded vertices.
        document['nodes'] = [node for node in document['nodes'] if
            'source_component' not in node.get('metadata', {}) or node['id'] in retained]
        graph.replace_document(document, expected_revision=graph.revision)
        payloads={};documents={}
        for imported in imports:
            manifest=case.library.resolve(imported.library_reference)
            documents[imported.asset_reference['path']]=imported.asset
            payloads.update({record['path']:case.library.read_file(imported.library_reference,record['path'])
                for record in manifest['files'] if record['path'] != imported.asset_reference['path']})
        saved=snapshot_project(case.root/'project',case.root/'portable',graph,scene_path='example-scene.json',
            derived_documents=documents,extra_payloads=payloads, expected_project_sha256=bundle['inventory']['project.json']['sha256'])
        repository=EditorRepository.create(case.root/'portable',case.root/'repo',scene_path=saved['active_scene']['path'])
        # Projected vertices total nine; decoded vertices total fifteen:
        # original triangle three + two distinct six-vertex native assets.
        import rig_models
        original_load = rig_models.load_rig
        admissions, geometry_limits = [], []
        original_geometry = rig_models.load_geometry
        def observe_geometry(root, descriptor, limits, *args, **kwargs):
            geometry_limits.append(limits['vertices'])
            return original_geometry(root, descriptor, limits, *args, **kwargs)
        def bounded_load(root, *args, **kwargs):
            if kwargs.get('limits'):
                admissions.append(kwargs['limits']['vertices'])
            return original_load(root, *args, **kwargs)
        with patch('editor3d_viewer.MAX_PREVIEW_DECODED_VERTICES',14), \
             patch('rig_models.load_rig', side_effect=bounded_load), \
             patch('rig_models.load_geometry', side_effect=observe_geometry):
            value=preview_snapshot(repository,repository.snapshot())
        self.assertEqual(admissions, [11, 5])
        self.assertNotIn(5, geometry_limits)
        self.assertIn(11, geometry_limits)
        projections=[value['viewport_nodes'][identifier] for identifier in retained]
        self.assertEqual(sum(item['format']=='geometry' for item in projections),1)
        rejected=next(item for item in projections if item['format']=='unavailable')
        self.assertIn('decoded-vertex budget',rejected['message'])

    def test_generic_instance_does_not_poison_same_asset_component_projection(self):
        from copy import deepcopy
        snapshot=self.repository.snapshot()
        native=self.repository.native_snapshot(snapshot['revision'],snapshot['sha256'])
        graph=SceneGraph.from_bundle(snapshot,snapshot['scene_path'],source_root=native['root'])
        document=graph.document()
        imported=next(node for node in document['nodes'] if 'source_component' in node.get('metadata',{}))
        generic=deepcopy(next(node for node in document['nodes'] if node['id']=='mesh'))
        generic.update(id='whole-model',name='Independent whole-model instance',asset=deepcopy(imported['asset']),metadata={})
        generic['transform']['translation']=[10,0,0];document['nodes'].append(generic)
        graph.replace_document(document,expected_revision=graph.revision)
        saved=snapshot_project(native['root'],self.repository.root.parent/'mixed-portable',graph,
                               scene_path=snapshot['scene_path'],
                               expected_project_sha256=snapshot['inventory']['project.json']['sha256'])
        repository=EditorRepository.create(self.repository.root.parent/'mixed-portable',self.repository.root.parent/'mixed-repo',scene_path=saved['active_scene']['path'])
        value=preview_snapshot(repository,repository.snapshot())
        from editor3d_viewer import asset_identity
        self.assertEqual(value['viewport_assets'][asset_identity(imported['asset'])]['format'],'glb')
        self.assertTrue(all(value['viewport_nodes'][identifier]['format']=='geometry' for identifier in self.expected))

    def test_unknown_component_mapping_is_explicitly_unavailable(self):
        identifiers = list(self.expected)
        self.assertEqual(len(identifiers), 2)
        for mutated, sibling in ((identifiers[0], identifiers[1]), (identifiers[1], identifiers[0])):
            with self.subTest(mutated=mutated, sibling=sibling):
                snapshot = self.repository.snapshot()
                node = next(node for node in snapshot['scene']['nodes'] if node['id'] == mutated)
                node['metadata']['source_component'] = 'missing-native-component'
                value = preview_snapshot(self.repository, snapshot)
                self.assertEqual(value['viewport_nodes'][mutated]['format'], 'unavailable')
                self.assertIn('component', value['viewport_nodes'][mutated]['message'].lower())
                self.assertEqual(value['viewport_nodes'][sibling]['format'], 'geometry')
                self.assertEqual({mesh['id'] for mesh in value['viewport_nodes'][sibling]['meshes']},
                                 set(self.expected[sibling]))

    def test_per_node_component_failures_do_not_break_or_overbudget_valid_siblings(self):
        from unittest.mock import patch
        identifiers = list(self.expected)
        self.assertEqual(len(identifiers), 2)
        base_snapshot = self.repository.snapshot()
        source_nodes = {
            node['id']: node['metadata']['source_node']
            for node in base_snapshot['scene']['nodes']
            if node['id'] in self.expected
        }
        mutations = (
            ('pose_binding', lambda node, _sibling_id: node.__setitem__('pose_binding', {'clip': 'idle'}), 'pose-bound'),
            ('pose_bindings', lambda node, _sibling_id: node.__setitem__('pose_bindings', [{'clip': 'idle'}]), 'pose-bound'),
            ('stale_source_sha', lambda node, _sibling_id: node['metadata'].__setitem__('source_asset_sha256', '0' * 64), 'stale'),
            ('unknown_source_node', lambda node, _sibling_id: node['metadata'].__setitem__('source_node', 999), 'semantic node'),
            ('mismatched_source_node', lambda node, sibling_id: node['metadata'].__setitem__('source_node', source_nodes[sibling_id]), 'mismatch'),
            ('unhashable_component', lambda node, _sibling_id: node['metadata'].__setitem__('source_component', ['bad']), 'component'),
        )
        for mutated, sibling in ((identifiers[0], identifiers[1]), (identifiers[1], identifiers[0])):
            for label, mutate, expected_text in mutations:
                with self.subTest(label=label, mutated=mutated, sibling=sibling):
                    snapshot = self.repository.snapshot()
                    node = next(item for item in snapshot['scene']['nodes'] if item['id'] == mutated)
                    mutate(node, sibling)
                    # Budget holds only the example triangle (3) plus the single
                    # valid sibling component (3), so counting the ineligible
                    # node in planned vertices would reject the valid sibling.
                    with patch('editor3d_viewer.MAX_PREVIEW_VERTICES', 6):
                        value = preview_snapshot(self.repository, snapshot)
                    self.assertEqual(value['viewport_nodes'][mutated]['format'], 'unavailable')
                    self.assertIn(expected_text, value['viewport_nodes'][mutated]['message'].lower())
                    self.assertEqual(value['viewport_nodes'][sibling]['format'], 'geometry')
                    self.assertEqual({mesh['id'] for mesh in value['viewport_nodes'][sibling]['meshes']},
                                     set(self.expected[sibling]))

    @unittest.skipUnless(os.environ.get('HATCH_EDITOR_BROWSER_TEST') == '1', 'Enable actual component browser validation explicitly.')
    def test_actual_browser_matches_canonical_component_counts_and_all_world_vertices(self):
        from playwright.sync_api import sync_playwright
        from browser_runtime import launch_chromium
        server = EditorServer(self.repository)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with sync_playwright() as runtime:
                browser = launch_chromium(runtime)
                try:
                    page = browser.new_page(viewport={'width':1400,'height':900})
                    page.goto(server.url); page.wait_for_function('() => window.editorReady === true')
                    actual = page.evaluate('''ids => Object.fromEntries(ids.map(id => {
                        const object = window.hatchEditor.objects.get(id); object.updateWorldMatrix(true,true);
                        const meshes=[]; object.traverse(mesh=>{if(mesh.isMesh){
                            const position=mesh.geometry.attributes.position, vertices=[];
                            for(let i=0;i<position.count;i++) vertices.push(mesh.localToWorld(mesh.position.clone().set(position.getX(i),position.getY(i),position.getZ(i))).toArray());
                            meshes.push({id:mesh.userData.nativeMeshId,vertices});
                        }}); return [id,meshes];}))''', list(self.expected))
                    for identifier, expected_meshes in self.expected.items():
                        self.assertEqual(len(actual[identifier]), 1)
                        for mesh in actual[identifier]:
                            np.testing.assert_allclose(mesh['vertices'], expected_meshes[mesh['id']], atol=1e-6)
                    self.assertEqual(page.evaluate('() => window.hatchEditor.errors'), [])
                    # The browser must not fall back to the full GLB on a missing per-node mapping.
                    server.cache.clear()
                    original = server.snapshot
                    def missing_projection():
                        value = original()
                        value['viewport_nodes'][next(iter(self.expected))] = dict(format='unavailable',message='No exact native component mapping.')
                        return value
                    server.snapshot = missing_projection
                    page.goto('about:blank'); page.goto(server.url)
                    page.wait_for_function('() => window.editorReady === true')
                    count = page.evaluate('''id => {let count=0;window.hatchEditor.objects.get(id).traverse(node=>{if(node.isMesh)count++;});return count;}''', next(iter(self.expected)))
                    self.assertEqual(count, 0)
                    self.assertTrue(any('component mapping' in error for error in page.evaluate('() => window.hatchEditor.errors')))
                finally: browser.close()
        finally: server.shutdown(); server.server_close(); thread.join(timeout=5)
