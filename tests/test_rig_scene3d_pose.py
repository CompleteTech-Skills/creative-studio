"""Pose links of Scene3D nodes on real rigs, saved projects and real imports."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from asset_library import AssetLibrary
from rig_animation import save_pose
from rig_errors import RigError
from rig_gltf import export_gltf
from rig_jobs import save_rig
from rig_math import axis_angle, compose, transform_points
from rig_models import load_rig
from rig_operations import pose_operation
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone
from rig_skinning import evaluate_deformation
from rig_test_helpers import fixture
from scene3d_capture import capture_verified_files
from scene3d_contracts import canonical_bytes, load_project, validate_document
from scene3d_evaluate import evaluate_scene
from scene3d_example import build_example, node
from scene3d_graph import SceneGraph
from scene3d_import import (ImportedScene, add_import, component_placement, import_gltf, materialize,
                            project_imported_vertices)
from scene3d_math import evaluate_transforms
from scene3d_pose import pose_state
from scene3d_prefabs import PrefabLibrary
from scene3d_snapshot import snapshot_project

RIG_GATE = 'interoperability'
ROOT = Path(__file__).resolve().parents[1]
SOCKET = dict(translation=[.2, .3, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])
HINGE = dict(schema_version=1, id='knee', type='hinge', bone='b2', axis=[0, 0, 1], minimum=-.5, maximum=.5)


class PoseLinkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()/'project'
        self.documents = build_example(self.root)['documents']
        self.scene = self.documents['example-scene.json']
        self.shot = self.documents['example-shot.json']
        self.nodes = {item['id']: item for item in self.scene['nodes']}

    def pin(self, path):
        return dict(path=path, sha256=sha256((self.root/path).read_bytes()).hexdigest())

    def add_character(self, name='actor', animated=True):
        """Register a real rig as an asset and return the rig with its reference."""
        rig = fixture(self.root, name=name, animated=animated)
        rig.manifest['attachments'] = [dict(schema_version=1, id='hand', bone='b1', transform=SOCKET, role='tool',
                                            owner=rig.manifest['character']['id'])]
        rig.manifest['controllers']['constraints'] = [HINGE]
        save_rig(rig, operation='test-character')
        reference = dict(kind='hatch-3d-rig', id=rig.manifest['id'], version=rig.manifest['version'],
                         **self.pin(name+'/rig.json'))
        clips = [dict(kind='hatch-3d-animation', id=item['id'], version=item['version'], **self.pin(name+'/'+item['path']))
                 for item in rig.manifest['animations']]
        files = [dict(kind='evidence', id=f'{name}-{index}', version='1.0.0', **self.pin(path.relative_to(self.root).as_posix()))
                 for index, path in enumerate(sorted((self.root/name).rglob('*')))
                 if path.is_file() and not path.name.startswith('.')]
        asset = dict(deepcopy(self.documents['triangle.json']), id=name, asset_type='character', skeleton=reference,
                     animations=clips, dependencies=files)
        self.documents[name+'.json'] = asset
        return rig, reference

    def add_node(self, identifier, kind='skinned_character', parent='root', asset='actor', **fields):
        item = dict(node(identifier, kind, parent), **fields)
        if asset is not None:
            item['asset'] = dict(kind='scene3d-asset', id=asset, version='1.0.0', path=asset+'.json',
                                 sha256=sha256(canonical_bytes(self.documents[asset+'.json'])).hexdigest())
        self.scene['nodes'].append(item)
        self.nodes[identifier] = item
        return item

    def link(self, rig, reference, pose, path=None):
        path = path or 'poses/'+pose['id']+'.json'
        (self.root/path).parent.mkdir(exist_ok=True)
        save_pose(self.root/path, pose)
        return dict(rig=reference, pose=dict(id=pose['id'], rig_version=pose['rig_version'], file=self.pin(path)))

    def bent(self, rig, angle=.8, identifier='bent', bone='b1'):
        return rotate_bone(rig.skeleton, neutral_pose(rig.skeleton, identifier), bone, axis_angle([0, 0, 1], angle))

    def actors(self):
        """Place two instances of one character, in two different poses."""
        rig, reference = self.add_character()
        first = self.bent(rig)
        first['morphs'] = {rig.geometry.meshes[0].id: {'blink': .5}}
        self.add_node('one', pose_binding=self.link(rig, reference, first))
        self.add_node('two', pose_binding=self.link(rig, reference, neutral_pose(rig.skeleton, 'rest')))
        self.nodes['one']['transform'].update(translation=[7, 2, 3], rotation=axis_angle([0, 1, 0], .4).tolist())
        return rig, reference, first

    def save(self):
        """Write the edited documents as one complete project on disk."""
        def write(path):
            document = self.documents[path]
            (self.root/path).write_bytes(canonical_bytes(document))
            return dict(kind=document['kind'], id=document['id'], version=document['version'], **self.pin(path))
        project = self.documents['project.json']
        assets = [write(path) for path, document in self.documents.items() if document['kind'] == 'scene3d-asset']
        scene = self.shot['scene'] = write('example-scene.json')
        shot = self.documents['example-render.json']['shot'] = write('example-shot.json')
        project.update(scenes=[scene], shots=[shot], assets=assets,
                       characters=[ref for ref in assets if self.documents[ref['path']]['asset_type'] == 'character'])
        project['budgets'].update(max_files=512, max_bytes=64*1024*1024)
        written = [*assets, scene, shot, write('example-render.json')]
        changed = {ref['path'] for ref in written}
        extra = [ref for asset in self.documents.values() if asset['kind'] == 'scene3d-asset'
                 for ref in [asset['skeleton'], *asset['animations'], *asset['dependencies']] if ref]
        locked = {(ref['kind'], ref['id']): ref for ref in
                  [*(ref for ref in project['dependency_lock'] if ref['path'] not in changed), *written, *extra]}
        project['dependency_lock'] = list(locked.values())
        write('project.json')

    def evaluate(self, frame=0, **options):
        self.save()
        return evaluate_scene(self.root, 'example-scene', 'example-shot', frame, **options)

    def refuse(self, code, message='', **options):
        with self.assertRaisesRegex(RigError, message) as caught:
            self.evaluate(**options)
        self.assertEqual(caught.exception.report['code'], code)
        self.assertNotIn(str(self.root), str(caught.exception.report))

    def files(self):
        return {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}

    def test_two_instances_hold_their_own_pose(self):
        rig, _, pose = self.actors()
        self.save()
        before = self.files()
        out = evaluate_scene(self.root, 'example-scene', 'example-shot', 5, sample_geometry=True)
        self.assertEqual(self.files(), before)
        for name, expected in (('one', pose), ('two', neutral_pose(rig.skeleton, 'rest'))):
            state = out['nodes'][name]
            native = state['native_state']
            self.assertTrue(state['native_pose_evaluated'])
            self.assertEqual(state['native_pose'], self.nodes[name]['pose_binding'])
            self.assertEqual(native['pose']['id'], expected['id'])
            bones = evaluate_fk(rig.skeleton, expected)
            self.assertEqual(set(native['bone_matrices']), set(bones))
            for bone, matrix in bones.items():
                np.testing.assert_allclose(native['bone_matrices'][bone], matrix, atol=1e-12)
            hand = bones['b1'].copy()
            hand[:3, 3] += bones['b1'][:3, :3] @ SOCKET['translation']
            np.testing.assert_allclose(native['socket_matrices']['hand'], hand, atol=1e-12)
            self.assertEqual(native['world_from_rig'], state['world_matrix'])
            for mesh, value in evaluate_deformation(rig, expected).items():
                points = transform_points(np.asarray(state['world_matrix']), value['positions'])
                np.testing.assert_allclose(out['native_geometry'][name][mesh], points, atol=1e-12)
                np.testing.assert_allclose(state['own_world_bounds']['maximum'], points.max(axis=0), atol=1e-12)
        mesh = rig.geometry.meshes[0].id
        self.assertEqual([out['nodes'][name]['native_state']['morph_weights'][mesh]['blink'] for name in ('one', 'two')], [.5, 0])
        self.assertEqual(out['native_geometry_status'], 'sampled')
        self.assertNotIn('native_animation_evaluated', out['nodes']['one'])
        self.assertNotIn('native_pose', out['nodes']['mesh'])
        # The state does not depend on the frame or on the sampled vertices.
        cheap = evaluate_scene(self.root, 'example-scene', 'example-shot', 0)
        self.assertNotIn('native_geometry', cheap)
        self.assertEqual(cheap['native_geometry_status'], 'not_requested')
        self.assertEqual(cheap['nodes']['one']['native_state'], out['nodes']['one']['native_state'])
        self.assertEqual({name for name, state in cheap['nodes'].items() if not state['native_bounds_evaluated']},
                         {'root', 'one', 'two'})
        # Instances do not share the returned state.
        self.nodes['two']['pose_binding'] = self.nodes['one']['pose_binding']
        out = self.evaluate()
        out['nodes']['one']['native_state']['pose']['bones'].clear()
        self.assertTrue(out['nodes']['two']['native_state']['pose']['bones'])

    def test_morph_defaults_are_reported(self):
        rig, reference = self.add_character()
        self.add_node('one', pose_binding=self.link(rig, reference, neutral_pose(rig.skeleton, 'rest')))
        mesh = rig.geometry.meshes[0].id
        def load(*args, **options):
            result = load_rig(*args, **options)
            result.geometry.meshes[0].morph_defaults['blink'] = .25
            return result
        with patch('rig_models.load_rig', side_effect=load):
            out = self.evaluate()
        self.assertEqual(out['nodes']['one']['native_state']['morph_weights'], {mesh: {'blink': .25}})

    def test_joint_constraints_apply_as_in_playback(self):
        rig, reference = self.add_character()
        for angle, expected in ((.3, .3), (1.2, .5)):
            with self.subTest(angle=angle):
                pose = self.bent(rig, angle, bone='b2')
                self.scene['nodes'] = [item for item in self.scene['nodes'] if item['id'] != 'one']
                self.add_node('one', pose_binding=self.link(rig, reference, pose))
                solved = self.evaluate()['nodes']['one']['native_state']['pose']
                np.testing.assert_allclose(solved['bones']['b2']['rotation'],
                                           self.bent(rig, expected, bone='b2')['bones']['b2']['rotation'], atol=1e-12)
                self.assertEqual(solved, pose_operation(rig, {'pose': pose}))

    def test_broken_links_are_refused(self):
        rig, reference, pose = self.actors()
        good = self.nodes['one']['pose_binding']
        mesh = rig.geometry.meshes[0].id
        def raw(payload):
            path = 'poses/'+sha256(payload).hexdigest()+'.json'
            (self.root/path).write_bytes(payload)
            return dict(good, pose=dict(good['pose'], file=self.pin(path)))
        def changed(**fields):
            link = raw(json.dumps(dict(pose, **fields)).encode())
            link['pose']['rig_version'] = fields.get('rig_version', pose['rig_version'])
            return link
        cases = [
            ('another pose name', dict(good, pose=dict(good['pose'], id='other')), 'SCENE3D_POSE'),
            ('another pose version', dict(good, pose=dict(good['pose'], rig_version='9.9.9')), 'SCENE3D_POSE'),
            ('another file hash', dict(good, pose=dict(good['pose'], file=dict(good['pose']['file'], sha256='0'*64))), 'SCENE3D_CONTRACT'),
            ('missing file', dict(good, pose=dict(good['pose'], file=dict(path='poses/none.json', sha256='0'*64))), 'SCENE3D_CONTRACT'),
            ('another skeleton version', changed(rig_version='9.9.9'), 'RIG_POSE_VERSION'),
            ('missing bone', changed(bones={'tail': {}}), 'RIG_POSE_REFERENCE'),
            ('long quaternion', changed(bones={'b1': {'rotation': [0, 0, 0, 2]}}), 'RIG_QUATERNION'),
            ('missing mesh', changed(morphs={'hat': {}}), 'RIG_MORPH_REFERENCE'),
            ('missing morph', changed(morphs={mesh: {'smile': 1}}), 'RIG_MORPH_REFERENCE'),
            ('high morph weight', changed(morphs={mesh: {'blink': 2.1}}), 'RIG_MORPH_RANGE'),
            ('low morph weight', changed(morphs={mesh: {'blink': -2.1}}), 'RIG_MORPH_RANGE'),
            ('not a pose', raw(b'{"kind":"hatch-3d-animation"}'), 'RIG_SCHEMA'),
            ('a list', raw(b'[]'), 'RIG_SCHEMA'),
            ('not JSON', raw(b'{'), 'RIG_JSON'),
            ('repeated key', raw(b'{"id":1,"id":1}'), 'RIG_JSON_DUPLICATE'),
        ]
        for label, link, code in cases:
            for sampled in (False, True):
                with self.subTest(label, sampled=sampled):
                    self.nodes['one']['pose_binding'] = link
                    self.refuse(code, sample_geometry=sampled)
        self.nodes['one']['pose_binding'] = good
        self.evaluate()
        # A caller can pass a bundle that no longer fits its own file list.
        bundle = load_project(self.root)
        placed = next(item for item in bundle['documents']['example-scene.json']['nodes'] if item['id'] == 'one')
        placed['pose_binding']['pose']['file']['sha256'] = '0'*64
        with self.assertRaises(RigError) as caught:
            evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=self.root)
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_SOURCE_CHANGED')
        rig.manifest['attachments'][0]['bone'] = 'tail'
        with self.assertRaisesRegex(RigError, 'missing bone'):
            pose_state(rig, good['pose'], (self.root/good['pose']['file']['path']).read_bytes())
        rig.manifest['skeleton'] = None
        with self.assertRaisesRegex(RigError, 'rig with a skeleton'):
            pose_state(rig, good['pose'], (self.root/good['pose']['file']['path']).read_bytes())

    def test_a_rig_is_named_by_its_manifest(self):
        rig, reference, pose = self.actors()
        (self.root/'actor/copy.json').write_bytes((self.root/'actor/rig.json').read_bytes())
        wrong = self.documents['actor.json']['skeleton'] = dict(reference, path='actor/copy.json')
        for name in ('one', 'two'):
            self.scene['nodes'].remove(self.nodes[name])
        self.add_node('one', pose_binding=self.link(rig, wrong, pose))
        self.refuse('SCENE3D_CONTRACT', 'rig.json')

    def test_link_reaches_the_assets_of_its_rig_only(self):
        rig, reference, pose = self.actors()
        other, other_reference = self.add_character('robot', animated=False)
        del self.nodes['one']['pose_binding']
        self.add_node('crew', 'group', asset=None, pose_binding=self.link(rig, reference, pose))
        self.add_node('helper', parent='crew', asset='robot',
                      pose_binding=self.link(other, other_reference, self.bent(other, .2, 'lean')))
        for parent, reached in (('crew', True), ('helper', True), ('root', False)):
            self.nodes['one']['parent'] = parent
            with self.subTest(parent=parent):
                if not reached:
                    self.refuse('SCENE3D_POSE', 'reaches no asset')
                    continue
                states = self.evaluate()['nodes']
                self.assertEqual(states['one']['native_state']['pose']['id'], 'bent')
                self.assertEqual(states['helper']['native_state']['pose']['id'], 'lean')
                self.assertFalse(states['crew']['native_pose_evaluated'])
                states['one']['native_pose'].clear()
                self.assertTrue(states['crew']['native_pose'])
                self.assertNotIn('native_state', states['crew'])
        self.nodes['one'].update(parent='crew', pose_binding=self.nodes['two']['pose_binding'])
        self.refuse('SCENE3D_POSE', 'Two pose links')
        # An asset of the same rig in another version is another rig.
        del self.nodes['one']['pose_binding']
        self.nodes['crew']['pose_binding']['rig'] = dict(reference, version='1.0.99')
        bundle = load_project(self.root)
        bundle['documents']['example-scene.json'] = self.scene
        with self.assertRaisesRegex(RigError, 'reaches no asset') as caught:
            evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=self.root)
        self.assertEqual(caught.exception.report['asset'], 'crew')

    def test_active_clip_and_pose_do_not_mix(self):
        self.actors()
        clip = next(ref for ref in self.documents['actor.json']['animations'] if ref['id'] == 'bend')
        self.add_node('three')
        self.shot['bindings'] = [dict(target='one', clip=clip, start_frame=0, end_frame=6, speed=1, loop=False)]
        for sampled in (False, True):
            self.refuse('SCENE3D_CONTRACT', 'overlap', frame=5, sample_geometry=sampled)
            self.assertIn('native_state', self.evaluate(6, sample_geometry=sampled)['nodes']['one'])
        self.shot['bindings'][0]['target'] = 'three'
        out = self.evaluate(5, sample_geometry=True)
        self.assertEqual(set(out['native_geometry']), {'one', 'two', 'three'})
        self.assertTrue(out['nodes']['three']['native_animation_evaluated'])
        self.assertNotIn('native_state', out['nodes']['three'])

    def test_only_the_rig_and_its_poses_are_copied(self):
        self.actors()
        self.add_character('unused', animated=False)
        self.save()
        bundle = load_project(self.root)
        def capture(root, inventory):
            captured.append(set(inventory))
            return capture_verified_files(root, inventory)
        for sampled in (False, True):
            captured = []
            with patch('scene3d_capture.capture_verified_files', side_effect=capture), \
                    patch('rig_models.load_rig', wraps=load_rig) as loader:
                evaluate_scene(self.root, 'example-scene', 'example-shot', 0, sample_geometry=sampled)
            self.assertEqual(captured, [{path for path in bundle['inventory'] if path.startswith(('actor/', 'poses/'))}])
            self.assertEqual(loader.call_count, 1)
            self.assertFalse(loader.call_args.args[0].is_relative_to(self.root))
        # A file that changes after the project was read is noticed.
        path = self.root/'poses/bent.json'
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaises(RigError) as caught:
            evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=self.root)
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_SOURCE_CHANGED')
        with self.assertRaisesRegex(RigError, 'exact source root'):
            evaluate_scene(bundle, 'example-scene', 'example-shot', 0)

    def test_limits_hold_for_poses(self):
        rig, _, _ = self.actors()
        size = rig.geometry.vertex_count
        entries = 2*(len(rig.skeleton['bones'])+2)  # bones, one socket and one morph for each of two actors
        self.evaluate(sample_geometry=True, max_geometry_vertices=2*size)
        self.refuse('SCENE3D_EVALUATION_LIMIT', 'output vertex', sample_geometry=True, max_geometry_vertices=2*size-1)
        with patch('scene3d_evaluate.MAX_NATIVE_STATE_ENTRIES', entries):
            self.evaluate()
        with patch('scene3d_evaluate.MAX_NATIVE_STATE_ENTRIES', entries-1):
            self.refuse('SCENE3D_EVALUATION_LIMIT', 'state budget')
        with patch('scene3d_evaluate.MAX_NATIVE_CACHE_VERTICES', size):
            self.evaluate()
            self.refuse('SCENE3D_EVALUATION_LIMIT', 'deformation cache', sample_geometry=True)
        with patch('scene3d_evaluate.MAX_NATIVE_CACHE_VERTICES', size-1):
            self.refuse('RIG_LIMIT_VERTICES')
        # Equal links share one solved pose and one deformation.
        self.nodes['two']['pose_binding'] = self.nodes['one']['pose_binding']
        with patch('scene3d_evaluate.MAX_NATIVE_CACHE_VERTICES', size), \
                patch('rig_operations.pose_operation', wraps=pose_operation) as solver:
            self.evaluate(sample_geometry=True)
        self.assertEqual(solver.call_count, 1)

    def test_imported_group_holds_a_pose_and_leaves_the_other_instance(self):
        source = self.root/'original.glb'
        export_gltf(fixture(self.root, name='original'), source)
        (self.root/'license.txt').write_text('CC0-1.0 self-authored fixture')
        library = AssetLibrary(self.root/'library', create=True)
        imported = import_gltf(source, library, asset_id='imported', attribution='self-authored fixture',
                               license_file=self.root/'license.txt')
        copied = self.root.parent/'copied'
        materialize(library, imported.library_reference, copied)
        self.root = copied
        rig = load_rig((copied/imported.asset['skeleton']['path']).parent)
        pose = self.bent(rig, bone=rig.skeleton['bones'][1]['id'])
        graph = SceneGraph(self.scene)
        mapping = add_import(graph, imported, 'actor')['mapping']
        add_import(graph, imported, 'other')
        graph.set_transform('actor', dict(translation=[7, 0, 0], rotation=axis_angle([0, 1, 0], .4).tolist(), scale=[2, 2, 2]))
        graph.configure_node('actor', {'pose_binding': self.link(rig, imported.asset['skeleton'], pose)})
        scene = graph.document()
        documents = dict(self.documents, **{'example-scene.json': scene, imported.asset_reference['path']: imported.asset})
        inventory = {path.relative_to(copied).as_posix(): dict(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
                     for path in copied.rglob('*') if path.is_file()}
        bundle = dict(project=self.documents['project.json'], documents=documents, inventory=inventory)
        with patch('rig_models.load_rig', wraps=load_rig) as loader:
            out = evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=copied, sample_geometry=True)
            cheap = evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=copied)
        self.assertEqual(loader.call_count, 2)
        deformed = evaluate_deformation(rig, pose)
        expected = project_imported_vertices(SceneGraph(scene), imported, rig, deformed)['nodes']
        self.assertTrue(out['native_geometry'])
        self.assertEqual(out['native_geometry'], {name: value for name, value in expected.items() if name in mapping.values()})
        for name, meshes in out['native_geometry'].items():
            state = out['nodes'][name]['native_state']
            self.assertEqual(cheap['nodes'][name]['native_state'], state)
            for mesh, points in meshes.items():
                np.testing.assert_allclose(transform_points(np.asarray(state['world_from_rig']), deformed[mesh]['positions']),
                                           points, atol=1e-9)
        self.assertFalse(out['nodes']['actor']['native_pose_evaluated'])
        self.assertNotIn('native_pose', out['nodes']['other'])
        # Both ways check which source node a component comes from.
        component = next(item for item in scene['nodes'] if item['id'] in out['native_geometry'])
        for field, value in (('source_asset_sha256', '0'*64), ('source_node', 999), ('source_component', 'none'), ('source_component', None)):
            saved, component['metadata'][field] = component['metadata'][field], value
            for sampled in (False, True):
                with self.subTest(field, value=value, sampled=sampled), self.assertRaises(RigError):
                    evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=copied, sample_geometry=sampled)
            component['metadata'][field] = saved

    def test_placement_removes_the_original_transform_first(self):
        original = compose([1, 2, 3], axis_angle([1, 0, 0], .7), [1, 1, 1])
        world = compose([4, 0, -1], axis_angle([0, 1, 0], .5), [2, 2, 2])
        imported = ImportedScene({}, dict(sha256='pin'), dict(components={'body': []}), [],
                                 [dict(source_node=3, world_matrix=original.tolist())], {})
        component = dict(metadata=dict(source_asset_sha256='pin', source_node=3, source_component='body'))
        np.testing.assert_allclose(component_placement(component, imported, world) @ original, world, atol=1e-12)

    def test_links_in_and_on_prefabs(self):
        rig, reference, pose = self.actors()
        self.save()
        graph = SceneGraph(self.scene, external_references={})
        library = PrefabLibrary()
        prefab = library.create(graph, 'one', 'posed', '1.0.0')
        self.assertIn(reference, prefab['prefab']['dependencies'])
        library.instantiate(graph, prefab['reference'], 'copy', parent='root')
        graph.configure_node('one', {'pose_binding': None})
        plain = library.create(graph, 'one', 'plain', '1.0.0')
        library.instantiate(graph, plain['reference'], 'placed', parent='root')
        graph.configure_node('placed', {'pose_binding': self.nodes['one']['pose_binding']})
        expanded = library.expand(graph.document())
        bundle = load_project(self.root)
        bundle['documents'].update({'example-scene.json': expanded['scene']})
        states = evaluate_scene(bundle, 'example-scene', 'example-shot', 0, source_root=self.root)['nodes']
        for instance in ('copy', 'placed'):
            self.assertEqual(states[expanded['mappings'][instance]['one']]['native_state']['pose']['id'], 'bent')
        self.assertNotIn('native_pose', states['one'])

    def test_editing_and_copying_a_link(self):
        rig, reference, pose = self.actors()
        self.save()
        link = self.nodes['one'].pop('pose_binding')
        plain = canonical_bytes(self.scene)
        graph = SceneGraph(self.scene, external_references={})
        graph.configure_node('one', {'pose_binding': link})
        self.assertEqual(next(item for item in graph.document()['nodes'] if item['id'] == 'one')['pose_binding'], link)
        for wrong in ({}, dict(link, blend=1), dict(link, rig=self.documents['actor.json']['animations'][0]),
                      dict(link, pose=dict(link['pose'], file=dict(link['pose']['file'], path='../bent.json')))):
            with self.subTest(wrong), self.assertRaises(RigError):
                graph.configure_node('one', {'pose_binding': wrong})
        with self.assertRaises(RigError):
            validate_document(dict(self.scene, nodes=[dict(item, pose_binding=None) for item in self.scene['nodes']]))
        # The static evaluator knows no poses, so it refuses instead of showing the rest pose.
        with self.assertRaisesRegex(RigError, 'Static transform'):
            evaluate_transforms(graph.document())
        # A saved copy of the project carries a pose file that the project did not have.
        extra = dict(rig=reference, pose=dict(id='extra', rig_version=pose['rig_version'], file=dict(path='poses/extra.json', sha256='')))
        payload = json.dumps(dict(pose, id='extra')).encode()
        extra['pose']['file']['sha256'] = sha256(payload).hexdigest()
        graph.configure_node('one', {'pose_binding': extra})
        copy = self.root.parent/'copy'
        receipt = snapshot_project(self.root, copy, graph, scene_path='example-scene.json', extra_payloads={'poses/extra.json': payload},
                                   expected_project_sha256=self.pin('project.json')['sha256'])
        bundle = load_project(copy)
        shot = next(path for path, item in bundle['documents'].items()
                    if item['kind'] == 'scene3d-shot' and item['scene']['path'] == receipt['active_scene']['path'])
        out = evaluate_scene(copy, receipt['active_scene']['path'], shot, 0)
        self.assertEqual(out['nodes']['one']['native_state']['pose']['id'], 'extra')
        # Removing the link leaves the scene as it was, but for its revision.
        graph.configure_node('one', {'pose_binding': None})
        graph.configure_node('one', {'pose_binding': None})
        self.assertEqual(canonical_bytes(dict(graph.document(), revision=self.scene['revision'])), plain)

    def test_scenes_without_a_link_keep_their_bytes(self):
        for path in sorted((ROOT/'examples/scene3d-contracts').glob('*.json')):
            with self.subTest(path.name):
                self.assertEqual(canonical_bytes(json.loads(path.read_bytes())), path.read_bytes())
        self.assertNotIn('pose_binding', canonical_bytes(validate_document(self.scene)).decode())


if __name__ == '__main__':
    unittest.main()
