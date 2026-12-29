"""Real native source closure tests for the Director Scene3D adapter."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from rig_errors import sha256
from scene3d_evaluate import evaluate_scene

import numpy as np
from PIL import Image

from director_scene import KEY_IN_HAND
from director_scene_binding import bind_scene_project
from director_assets import _generate_assets
from rig_animation import clip_from_poses,evaluate_animation
from rig_skeleton import neutral_pose,evaluate_fk,rotate_bone
from rig_gltf import export_gltf
from rig_import import load_character_model
from rig_jobs import save_rig
from director_scene_helpers import change_rig_provenance, pin_fingers_to_pelvis
from rig_models import TextureImage, load_rig
from scene3d_contracts import load_project
from scene3d_example import node

ROOT=Path(__file__).resolve().parents[1]


def fixture(root):
    (root/'assets').mkdir()
    _generate_assets(root/'assets', seed=42)
    for actor in ('aster','moss'):
        shutil.copytree(root/'assets'/('rig-'+actor), root/('rig-'+actor))
        rig=load_rig(root/('rig-'+actor))
        for suffix,duration in [('investigation',5),('establish',2.5),('discovery',2.5)]:
            pose=neutral_pose(rig.skeleton)
            clip=clip_from_poses(rig,actor+'-'+suffix,[0.,duration],[pose,pose],fps=24)
            rig.clips[clip['id']]=clip
        save_rig(rig)
        export_gltf(rig,root/(actor+'-animated.glb'))
    scene=json.loads((ROOT/'examples/scene3d-contracts/example-scene.json').read_text())
    scene.update(id='laboratory',dependencies=[],shots=['establish','discovery'])
    camera=next(n for n in scene['nodes'] if n['type']=='camera')
    wide=deepcopy(camera);wide.update(id='wide',name='wide')
    close=deepcopy(camera);close.update(id='investigation',name='investigation')
    scene.update(nodes=[node('root'),node('aster',parent='root'),node('moss',parent='root'),wide,close],cameras=['wide','investigation'])
    (root/'scene.json').write_text(json.dumps(scene))
    rig=load_rig(root/'rig-aster')
    matrix=(evaluate_fk(rig.skeleton,evaluate_animation(rig,'aster-investigation',3.)['pose'])['hand.right'] @ KEY_IN_HAND).tolist()
    return [dict(frame=i,matrix=matrix) for i in range(121)]


class SceneBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temporary.name).resolve()
        cls.source=cls.root/'source';cls.source.mkdir()
        cls.frames=fixture(cls.source)

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def test_rebinding_rejects_substituted_prop(self):
        source = self.root/'replacement'
        shutil.copytree(self.source, source)
        shutil.copyfile(source/'assets/laboratory.glb', source/'assets/access-key.glb')
        target = self.root/'replacement-project'
        with self.assertRaisesRegex(ValueError, 'inventory'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_rebinding_rejects_production_approval(self):
        source = self.root / 'production'
        shutil.copytree(self.source, source)
        receipt = source / 'assets/assets.json'
        report = json.loads(receipt.read_bytes())
        report['production_approved'] = True
        receipt.write_text(json.dumps(report))
        target = self.root / 'production-project'
        with self.assertRaisesRegex(ValueError, 'production approval'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_actual_native_project_closure_and_two_local_shots(self):
        target=self.root/'bound'
        report=bind_scene_project(self.source,target,self.frames)
        self.assertEqual(report['status'],'hash-and-contract-verified')
        bundle=load_project(target)
        self.assertEqual(len(bundle['project']['characters']),2)
        for name in ('establish','discovery'):
            shot=bundle['documents'][name+'-shot.json']
            self.assertEqual(shot['duration_frames'],60)
            self.assertEqual(len(shot['bindings']),3)
            self.assertEqual(shot['bindings'][0]['clip']['id'],'aster-'+name)
        relocation=self.root/'relocated';shutil.copytree(target,relocation)
        self.assertEqual(load_project(relocation)['inventory'],bundle['inventory'])
        rigfile=relocation/'native/aster/rig.json'
        rigfile.write_bytes(rigfile.read_bytes()+b' ')
        with self.assertRaises(ValueError):load_project(relocation)

    def test_authored_scene_inherits_fixture_flag_without_changing_source(self):
        source = self.root / 'authored'
        shutil.copytree(self.source, source)
        path = source / 'scene.json'
        scene = json.loads(path.read_bytes())
        scene['provenance'].update(origin='authored', fixture=False,
                                   attribution='Independent scene artist', license='All rights reserved')
        original = json.dumps(scene, indent=2).encode('utf-8')
        path.write_bytes(original)

        target = self.root / 'authored-project'
        bind_scene_project(source, target, self.frames)
        bundle = load_project(target)
        bound = bundle['documents']['scene.json']
        self.assertIs(bundle['project']['provenance']['fixture'], True)
        self.assertIs(bound['provenance']['fixture'], True)
        self.assertEqual(bound['provenance']['origin'], 'authored')
        for field in ('attribution', 'license'):
            self.assertEqual(bound['provenance'][field], scene['provenance'][field])
        source_ref = dict(path='source-scene.json', sha256=sha256(path))
        for name in ('project.json', 'key-establish.json', 'key-discovery.json'):
            with self.subTest(document=name):
                provenance = bundle['documents'][name]['provenance']
                self.assertEqual(provenance['origin'], 'derived')
                self.assertIn(source_ref, provenance['inputs'])
                self.assertIn('Independent scene artist', provenance['attribution'])
                self.assertIn('All rights reserved', provenance['license'])
                self.assertIn('undetermined', provenance['license'].lower())
        self.assertEqual((target / 'source-scene.json').read_bytes(), original)
        self.assertEqual(path.read_bytes(), original)

    def test_edited_motion_has_separate_rights_from_fixture_geometry(self):
        source = self.root / 'edited-motion'
        shutil.copytree(self.source, source)
        rig = load_rig(source / 'rig-aster')
        rest = neutral_pose(rig.skeleton)
        turned = rotate_bone(rig.skeleton, rest, 'head', [0., .6, 0., .8])
        for name, times in [('aster-investigation', [0., 1., 2.5, 5.]), ('aster-establish', [0., 1., 2.5])]:
            rig.clips[name] = clip_from_poses(rig, name, times, [rest, turned, rest, rest][:len(times)])
        rig.clips['extra'] = clip_from_poses(rig, 'extra', [0., 1.], [rest, turned])
        save_rig(rig)
        export_gltf(rig, source / 'aster-animated.glb')
        target = self.root / 'motion-project'
        bind_scene_project(source, target, self.frames)
        documents = load_project(target)['documents']
        extra = next(clip for clip in rig.manifest['animations'] if clip['id'] == 'extra')
        extra_input = dict(path='native/aster/' + extra['path'], sha256=extra['sha256'])
        for name in ('project.json', 'aster-asset.json'):
            self.assertIn(extra_input, documents[name]['provenance']['inputs'])
        for name in ('laboratory', 'access-key'):
            self.assertEqual(documents[name + '-asset.json']['provenance']['license'], 'CC0-1.0')
        for actor in ('aster', 'moss'):
            asset = documents[actor + '-asset.json']
            provenance = asset['provenance']
            self.assertEqual(provenance['origin'], 'derived')
            self.assertIn(asset['source'], provenance['inputs'])
            for doc in (asset, documents['project.json']):
                self.assertIn('undetermined', doc['provenance']['license'].lower())
                for clip in asset['animations']:
                    self.assertIn(dict(path=clip['path'], sha256=clip['sha256']), doc['provenance']['inputs'])
        for shot in ('establish', 'discovery'):
            provenance = documents['key-' + shot + '.json']['provenance']
            self.assertNotIn(extra_input, provenance['inputs'])
            self.assertIn('undetermined', provenance['license'].lower())
            for clip in documents['aster-asset.json']['animations']:
                self.assertIn(dict(path=clip['path'], sha256=clip['sha256']), provenance['inputs'])

    def test_rejects_missing_source_clip_and_keeps_destination_absent(self):
        source=self.root/'missing';shutil.copytree(self.source,source)
        rig=load_rig(source/'rig-aster');del rig.clips['aster-discovery'];save_rig(rig)
        target=self.root/'no-publication'
        with self.assertRaisesRegex(ValueError,'shot clips'):
            bind_scene_project(source,target,self.frames)
        self.assertFalse(target.exists())

    def test_saved_full_clip_contact_must_match_shot(self):
        source = self.root / 'contact'
        shutil.copytree(self.source, source)
        rig = load_rig(source / 'rig-moss')
        clip = rig.clips['moss-investigation']
        clip['contacts'] = [dict(schema_version=1, id='reach', chain='arm.right',
                                 start=1., end=2., target=[.30, 1.10, .37], kind='hand')]
        self.assertTrue(evaluate_animation(rig, clip, 1.5)['contacts'][0]['reachable'])
        save_rig(rig)
        export_gltf(rig, source / 'moss-animated.glb')
        target = self.root / 'contact-project'
        with self.assertRaisesRegex(ValueError, 'moss establish pose differs'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_binder_rejects_changed_provenance_with_matching_export(self):
        for fixture, origin in [(False, 'import'), (False, 'procedural-fixture'), (True, 'import')]:
            with self.subTest(fixture=fixture, origin=origin):
                source = self.root / f'provenance-{fixture}-{origin}'
                shutil.copytree(self.source, source)
                change_rig_provenance(source / 'rig-aster', fixture=fixture, origin=origin)
                animated = source / 'aster-animated.glb'
                export_gltf(load_rig(source / 'rig-aster'), animated)
                self.assertIs(load_character_model(animated).report['fixture'], fixture)
                target = self.root / (source.name + '-project')
                with self.assertRaisesRegex(ValueError, 'rig provenance'):
                    bind_scene_project(source, target, self.frames)
                self.assertFalse(target.exists())

    def test_binder_rejects_artwork_approval_with_matching_export(self):
        source = self.root / 'approved'
        shutil.copytree(self.source, source)
        change_rig_provenance(source / 'rig-aster', approved_artwork=True)
        export_gltf(load_rig(source / 'rig-aster'), source / 'aster-animated.glb')
        target = self.root / 'approved-project'
        with self.assertRaisesRegex(ValueError, 'artwork approval'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_binder_rejects_saved_skin_edits_with_matching_export(self):
        for edit in ('fingers', 'inverse-bind'):
            with self.subTest(edit=edit):
                source = self.root / edit
                shutil.copytree(self.source, source)
                if edit == 'fingers':
                    rig = pin_fingers_to_pelvis(source / 'rig-aster')
                else:
                    rig = load_rig(source / 'rig-aster')
                    rig.weights['torso'].inverse_bind[0, 0, 3] += 1e-6
                    save_rig(rig)
                    rig = load_rig(source / 'rig-aster')
                export_gltf(rig, source / 'aster-animated.glb')
                target = self.root / (edit + '-project')
                with self.assertRaisesRegex(ValueError, 'rig skin'):
                    bind_scene_project(source, target, self.frames)
                self.assertFalse(target.exists())

    def test_saved_mesh_edit_with_matching_export_lacks_fixture_provenance(self):
        source = self.root / 'edited'
        shutil.copytree(self.source, source)
        rig = load_rig(source / 'rig-aster')
        rig.geometry.by_id()['torso'].positions[:, 0] += .1
        save_rig(rig)
        export_gltf(rig, source / 'aster-animated.glb')
        target = self.root / 'edited-project'
        with self.assertRaisesRegex(ValueError, 'rig geometry'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_extra_resources_with_matching_export_lack_fixture_provenance(self):
        png = BytesIO()
        Image.new('RGB', (2, 2), 'blue').save(png, format='PNG')
        for edit in ('image', 'sampler', 'extension', 'mesh-name'):
            with self.subTest(edit=edit):
                source = self.root / edit
                shutil.copytree(self.source, source)
                rig = load_rig(source / 'rig-aster')
                if edit == 'image':
                    rig.geometry.images.append(TextureImage('extra', 'image/png', png.getvalue()))
                elif edit == 'sampler':
                    rig.geometry.samplers.append({'wrapS': 33071})
                elif edit == 'extension':
                    rig.geometry.extensions_used.append('KHR_materials_unlit')
                else:
                    rig.geometry.by_id()['torso'].name = 'replacement'
                save_rig(rig)
                export_gltf(rig, source / 'aster-animated.glb')
                target = self.root / (edit + '-project')
                with self.assertRaisesRegex(ValueError, 'rig geometry'):
                    bind_scene_project(source, target, self.frames)
                self.assertFalse(target.exists())

    def test_default_morph_with_matching_export_lacks_fixture_provenance(self):
        source = self.root / 'morphed'
        shutil.copytree(self.source, source)
        rig = load_rig(source / 'rig-aster')
        torso = rig.geometry.by_id()['torso']
        delta = np.zeros_like(torso.positions)
        delta[:, 0] = .1
        torso.morphs['shift'] = {'POSITION': delta}
        torso.morph_defaults['shift'] = 1.
        save_rig(rig)
        export_gltf(rig, source / 'aster-animated.glb')
        target = self.root / 'morphed-project'
        with self.assertRaisesRegex(ValueError, 'rig geometry'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_unreferenced_working_files_stay_private(self):
        source = self.root / 'notes'
        shutil.copytree(self.source, source)
        for name in ('private-notes.txt', 'source/extra.txt'):
            (source / 'rig-aster' / name).write_text('unrelated')
        target = self.root / 'clean-project'
        bind_scene_project(source, target, self.frames)
        project = load_project(target)['project']
        for name in ('private-notes.txt', 'source/extra.txt'):
            self.assertFalse((target / 'native/aster' / name).exists())
            self.assertNotIn('native/aster/' + name, {r['path'] for r in project['dependency_lock']})
        load_rig(target / 'native/aster')

    def test_whole_actor_replaces_imported_component_binding(self):
        source = self.root / 'component'
        shutil.copytree(self.source, source)
        path = source / 'scene.json'
        scene = json.loads(path.read_bytes())
        actor = next(n for n in scene['nodes'] if n['id'] == 'aster')
        imported = dict(id='imported-aster', kind='scene3d-asset', version='1.0.0',
                        path='imported-aster.json', sha256='a' * 64)
        mesh = source / 'old-aster.glb'
        shutil.copyfile(source / 'assets/aster.glb', mesh)
        old_source = dict(path=mesh.name, sha256=sha256(mesh))
        material = dict(id='old-material', kind='material', version='1.0.0',
                        path='old-material.json', sha256='b' * 64)
        actor.update(type='mesh_instance', asset=imported, source=old_source,
                     material_overrides=[dict(slot='paint', material=material)])
        scene['provenance']['inputs'] = [old_source]
        scene['dependencies'].append(imported)
        actor['metadata'].update(source_component='torso', role='lead')
        path.write_text(json.dumps(scene))
        target = self.root / 'component-project'
        bind_scene_project(source, target, self.frames)
        self.assertEqual((target / 'source-scene.json').read_bytes(), path.read_bytes())
        self.assertNotIn(imported, load_project(target)['project']['dependency_lock'])
        result = evaluate_scene(target, 'scene.json', 'establish', 0, sample_geometry=True)
        self.assertEqual(set(result['native_geometry']['aster']),
                         set(load_rig(source / 'rig-aster').geometry.by_id()))
        bound = json.loads((target / 'scene.json').read_bytes())
        replaced = next(n for n in bound['nodes'] if n['id'] == 'aster')
        self.assertEqual(replaced['metadata']['role'], 'lead')
        self.assertIsNone(replaced['source'])
        self.assertEqual(replaced['material_overrides'], [])
        self.assertEqual(bound['provenance']['inputs'], [dict(path='source-scene.json', sha256=sha256(path))])
        self.assertFalse((target / mesh.name).exists())

    def test_rejects_another_actors_animated_glb(self):
        source = self.root / 'swapped'
        shutil.copytree(self.source, source)
        shutil.copyfile(source / 'moss-animated.glb', source / 'aster-animated.glb')
        target = self.root / 'wrong-actor'
        with self.assertRaisesRegex(ValueError, 'Animated GLB'):
            bind_scene_project(source, target, self.frames)
        self.assertFalse(target.exists())

    def test_rejects_inconsistent_exports_with_the_same_clip_names(self):
        source = self.root / 'inconsistent'
        shutil.copytree(self.source, source)
        for change in ('source', 'geometry', 'motion'):
            with self.subTest(change=change):
                rig = load_rig(source / 'rig-aster')
                if change == 'source':
                    rig.manifest['source']['sha256'] = '0' * 64
                elif change == 'geometry':
                    rig.geometry.meshes[0].positions[:, 0] += .1
                else:
                    clip = rig.clips['aster-discovery']
                    track = next(t for t in clip['tracks'] if t['path'] == 'rotation')
                    track['values'][-1] = [.6, 0., 0., .8]
                export_gltf(rig, source / 'aster-animated.glb')
                target = self.root / ('wrong-' + change)
                with self.assertRaisesRegex(ValueError, 'Animated GLB'):
                    bind_scene_project(source, target, self.frames)
                self.assertFalse(target.exists())

    def test_rejects_invalid_matrix_and_racing_existing_destination(self):
        target=self.root/'occupied';target.mkdir();(target/'mine').write_text('preserve')
        with self.assertRaises(ValueError):bind_scene_project(self.source,target,self.frames)
        self.assertEqual((target/'mine').read_text(),'preserve')
        frames=deepcopy(self.frames);frames[24]['matrix'][0][0]=float('nan')
        with self.assertRaises(ValueError):bind_scene_project(self.source,self.root/'invalid',frames)
        self.assertFalse((self.root/'invalid').exists())

    def test_rejects_key_motion_that_is_not_the_actual_native_hand(self):
        frames=deepcopy(self.frames)
        frames[80]['matrix'][0][3]+=1.0
        target=self.root/'wrong-key-motion'
        with self.assertRaisesRegex(ValueError,'native hand.right'):
            bind_scene_project(self.source,target,frames)
        self.assertFalse(target.exists())

    def test_saved_segments_must_match_full_clip_even_with_matching_export(self):
        for actor, shot, change in [('aster', 'discovery', 'pose'), ('moss', 'establish', 'pose'),
                                    ('aster', 'establish', 'timing'), ('moss', 'discovery', 'timing')]:
            with self.subTest(actor=actor, shot=shot):
                source = self.root / (actor + '-' + shot)
                shutil.copytree(self.source, source)
                rig = load_rig(source / ('rig-' + actor))
                clip = rig.clips[actor + '-' + shot]
                if change == 'timing':
                    clip['duration'] += .5
                else:
                    rest = neutral_pose(rig.skeleton)
                    moved = rotate_bone(rig.skeleton, rest, 'upper-arm.right', [.6, 0., 0., .8])
                    rig.clips[clip['id']] = clip_from_poses(
                        rig, clip['id'], [0., 1.5, 2.5], [rest, moved, rest], fps=24)
                save_rig(rig)
                export_gltf(rig, source / (actor + '-animated.glb'))
                target = self.root / ('rejected-' + actor + '-' + shot)
                with self.assertRaisesRegex(ValueError, change):
                    bind_scene_project(source, target, self.frames)
                self.assertFalse(target.exists())

    def test_translated_root_and_captured_scene_receipt(self):
        source = self.root / 'translated'
        shutil.copytree(self.source, source)
        original = source / 'scene.json'
        scene = json.loads(original.read_bytes())
        scene['nodes'][0]['transform']['translation'][0] = 1.
        scene['provenance'].update(attribution='a' * 4096, license='b' * 4096)
        original.write_text(json.dumps(scene))
        frames = [dict(frame=i, matrix=deepcopy(entry['matrix'])) for i, entry in enumerate(self.frames)]
        for entry in frames:
            entry['matrix'][0][3] += 1.

        def replace_input(stage):
            original.write_bytes(b'{}')
            return load_project(stage)

        target = self.root / 'translated-project'
        with patch('director_scene_binding.load_project', side_effect=replace_input):
            report = bind_scene_project(source, target, frames)
        self.assertEqual(report['source_scene_sha256'], sha256(target / 'source-scene.json'))
        documents = load_project(target)['documents']
        for field in ('attribution', 'license'):
            self.assertEqual(documents['scene.json']['provenance'][field], scene['provenance'][field])
            for name in ('project.json', 'key-establish.json', 'key-discovery.json'):
                self.assertIn('source-scene.json', documents[name]['provenance'][field])
        for shot, local in [('establish', 0), ('discovery', 12), ('discovery', 36)]:
            result = evaluate_scene(target, 'scene.json', shot, local)
            np.testing.assert_allclose(result['nodes']['access-key']['world_matrix'],
                                       frames[0]['matrix'], atol=1e-7)
