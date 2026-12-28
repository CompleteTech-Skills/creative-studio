"""Actual native skinned geometry and pure timeline checks for Director #29."""
from copy import deepcopy
import json
import os
import runpy
from pathlib import Path
import tempfile
import unittest
import shutil
from unittest.mock import patch
from asset_library import read_source_bytes
from atomic_publish import rename_no_replace_at
from director_scene_publish import publish_scene
from rig_demo import create_demo
from rig_errors import atomic_json, sha256, object_hash, RigError
from rig_import import load_character_model
from subprocess import CompletedProcess
import numpy as np
from director_assets import _generate_assets, LAB_PARTS, _bundle_inventory
from rig_math import axis_angle, transform_points
from scene3d_math import evaluate_transforms
from rig_skeleton import evaluate_fk
from director_scene import (KEY_IN_HAND, author_clip, scene_document, evaluate_frame, validate_visibility,
                            _blender_lights, _copy_assets, build_performance, _run_blender,
                            _verify_laboratory, _verify_lights, _verify_sources)
from rig_animation import evaluate_animation
from rig_models import load_rig
from rig_jobs import save_rig
from director_scene_helpers import change_rig_provenance, pin_fingers_to_pelvis


class PerformanceEvidenceTests(unittest.TestCase):
    def test_area_lights_aim_at_wide_shot_target(self):
        scene = scene_document()
        transforms = evaluate_transforms(scene)
        for name in scene['lights']:
            with self.subTest(light=name):
                world = np.asarray(transforms[name]['world_matrix'])
                aim = [.2, 1., -1.2] - world[:3, 3]
                np.testing.assert_allclose(-world[:3, 2], aim / np.linalg.norm(aim), atol=1e-12)

    def test_blender_lights_include_parent_rotation_and_reject_changed_aim(self):
        scene = scene_document()
        root = next(node for node in scene['nodes'] if node['id'] == 'root')
        root['transform']['rotation'] = axis_angle([0, 1, 0], .6).tolist()
        transforms = evaluate_transforms(scene)
        lights = _blender_lights(scene, transforms)
        state = {}
        for name in scene['lights']:
            world = np.asarray(transforms[name]['world_matrix'])
            x, y, z = world[:3, 3]
            dx, dy, dz = -world[:3, 2]
            state[name] = dict(position=[x, -z, y], direction=[dx, -dz, dy],
                               energy=lights[name]['energy'], color=lights[name]['color'])
        _verify_lights(lights, state)
        for name in scene['lights']:
            with self.subTest(light=name):
                wrong = deepcopy(state)
                wrong[name]['direction'] = [0., 0., -1.]
                with self.assertRaisesRegex(RigError, 'direction'):
                    _verify_lights(lights, wrong)

    def test_skill_links_performance_guide(self):
        root = Path(__file__).resolve().parents[1]
        entry = (root/'SKILL.md').read_text(encoding='utf-8')
        self.assertLess(len(entry.encode('utf-16-le')) // 2, 15000)
        self.assertIn('[Director laboratory performance](references/director-performance.md)', entry)
        self.assertTrue((root/'references/director-performance.md').is_file())

    @staticmethod
    def _assemble(stage):
        (stage / 'nested').mkdir()
        (stage / 'nested/verified').write_bytes(b'checked')
        return {'verified': True}

    @unittest.skipUnless(os.name == 'posix', 'POSIX permits renaming open directories')
    def test_stage_replacement_before_publication_and_during_failure_cleanup(self):
        for occupied in (False, True):
            with self.subTest(occupied=occupied), tempfile.TemporaryDirectory() as directory:
                parent = Path(directory).resolve()
                destination = parent / 'result'
                moved = parent / 'moved'
                sentinel = []

                def swap(stage_fd, payload, parent_fd, name):
                    wrapper, = parent.glob('.director-*')
                    wrapper.rename(moved)
                    wrapper.mkdir()
                    sentinel.append(wrapper / 'unrelated')
                    sentinel[0].write_bytes(b'keep')
                    if occupied:
                        destination.mkdir()
                    rename_no_replace_at(stage_fd, payload, parent_fd, name)

                with patch('director_scene_publish.rename_no_replace_at', side_effect=swap):
                    if occupied:
                        with self.assertRaises(FileExistsError):
                            publish_scene(destination, '.director-scene-bind-', self._assemble)
                        self.assertEqual(list(destination.iterdir()), [])
                    else:
                        publish_scene(destination, '.director-performance-', self._assemble)
                        self.assertEqual((destination / 'nested/verified').read_bytes(), b'checked')
                        self.assertFalse((destination / 'unrelated').exists())
                self.assertEqual(sentinel[0].read_bytes(), b'keep')
                self.assertEqual(list(moved.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'POSIX permits renaming open directories')
    def test_parent_replacement_during_assembly_prevents_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve() / 'original'
            parent.mkdir()
            moved = parent.with_name('moved')

            def swap_parent(stage):
                parent.rename(moved)
                parent.mkdir()
                return self._assemble(stage)

            with self.assertRaisesRegex(RigError, 'parent changed'):
                publish_scene(parent / 'project', '.director-scene-bind-', swap_parent)
            self.assertEqual(list(parent.iterdir()), [])
            self.assertFalse((moved / 'project').exists())

    def test_jobs_logs_and_errors_omit_private_paths(self):
        with tempfile.TemporaryDirectory(prefix='distinctive-parent-') as directory:
            stage = Path(directory)/'stage'
            stage.mkdir()
            jobs = []

            def run(command, **options):
                path = Path(command[-1])
                jobs.append(path)
                self.assertFalse(path.is_relative_to(stage))
                live = json.loads(path.read_bytes())
                self.assertEqual(Path(live['report']).parent, stage)
                if live['mode'] == 'create':
                    self.assertEqual(Path(live['actors']['aster']['source']), stage/'aster.glb')
                Path(live['report']).write_bytes(b'{}')
                return CompletedProcess(command, 0, directory, directory)

            create = dict(mode='create', output='laboratory.blend', report='created.json',
                          actors={'aster': dict(source='aster.glb')}, laboratory='assets/laboratory.glb',
                          key='assets/access-key.glb')
            reopen = dict(mode='reopen', input='laboratory.blend', report='reopened.json')
            with patch('director_scene.subprocess.run', side_effect=run):
                for payload in (create, reopen):
                    _run_blender(stage, 'blender', payload)
            self.assertTrue(all(not path.exists() for path in jobs))
            for name in ('creation', 'create', 'reopen'):
                self.assertEqual(json.loads((stage/(name+'-job.json')).read_bytes()),
                                 reopen if name == 'reopen' else create)
            with patch('director_scene.subprocess.run', return_value=CompletedProcess([], 1, directory, directory)):
                with self.assertRaises(RigError) as error:
                    _run_blender(stage, 'blender', reopen)
            self.assertNotIn('distinctive-parent-', json.dumps(error.exception.report))
            for path in stage.rglob('*'):
                if path.is_file():
                    self.assertNotIn(b'distinctive-parent-', path.read_bytes())


class DirectorSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name).resolve()
        (cls.root/'assets').mkdir()
        _generate_assets(cls.root/'assets', seed=0)
        cls.rigs={actor:load_rig(cls.root/'assets'/('rig-'+actor)) for actor in ['aster','moss']}
        for actor,rig in cls.rigs.items():author_clip(rig,actor)
        cls.scene=scene_document()

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_generated_scene_does_not_inherit_asset_license(self):
        self.assertEqual(self.scene['provenance']['license'], 'Undetermined')

    def test_nonsequential_actual_vertex_evaluation_is_deterministic(self):
        expected={frame:evaluate_frame(self.rigs,self.scene,frame) for frame in [0,60,72,119]}
        for frame in [119,0,72,60]:self.assertEqual(evaluate_frame(self.rigs,self.scene,frame),expected[frame])
        for actor in self.rigs:
            left=np.concatenate([np.asarray(v) for v in expected[0]['actors'][actor]['vertices'].values()])
            right=np.concatenate([np.asarray(v) for v in expected[119]['actors'][actor]['vertices'].values()])
            self.assertGreater(float(np.linalg.norm(right-left,axis=1).max()),.02)

    def test_exact_pickup_to_single_owner_and_camera_visibility(self):
        before=evaluate_frame(self.rigs,self.scene,71)
        pickup=evaluate_frame(self.rigs,self.scene,72)
        after=evaluate_frame(self.rigs,self.scene,96)
        self.assertIsNone(before['key_owner']);self.assertEqual(pickup['key_owner'],'aster')
        np.testing.assert_allclose(pickup['key_matrix'], pickup['actors']['aster']['bones']['hand.right'] @ KEY_IN_HAND)
        np.testing.assert_allclose(after['key_matrix'], after['actors']['aster']['bones']['hand.right'] @ KEY_IN_HAND)
        for frame in [0,59,60,72,119]:validate_visibility(evaluate_frame(self.rigs,self.scene,frame))
        self.assertEqual(before['camera'],'investigation')

    def test_live_hand_contact_moves_actor_and_initial_key(self):
        rigs = dict(self.rigs, aster=deepcopy(self.rigs['aster']))
        clip = rigs['aster'].clips['aster-investigation']
        clip['contacts'] = [dict(schema_version=1, id='lift', chain='arm.right',
                                 start=3., end=4., target=[.30, 1.35, .20], kind='hand')]
        before = evaluate_frame(rigs, self.scene, 0, include_vertices=False)
        pickup = evaluate_frame(rigs, self.scene, 72, include_vertices=False)
        hand = pickup['actors']['aster']['bones']['hand.right']
        np.testing.assert_allclose(before['key_matrix'], hand @ KEY_IN_HAND)
        self.assertAlmostEqual(hand[1][3], 1.35, delta=.01)

    def test_shot_segments_match_continuous_native_motion(self):
        for actor,rig in self.rigs.items():
            for segment,offset in [('establish',0),('discovery',2.5)]:
                for time in [0.,.5,2.5]:
                    full=evaluate_animation(rig,actor+'-investigation',time+offset)
                    part=evaluate_animation(rig,actor+'-'+segment,time)
                    # Endpoints return stored keys while interior samples normalize
                    # rotations during interpolation. Compare the resulting motion.
                    expected = evaluate_fk(rig.skeleton, full['pose'])
                    actual = evaluate_fk(rig.skeleton, part['pose'])
                    for bone in expected:
                        np.testing.assert_allclose(actual[bone], expected[bone], atol=1e-12, rtol=0)

    def test_bad_frame_and_source_links_rejected(self):
        for frame in [-1,121,True,.5]:
            with self.assertRaises(ValueError):evaluate_frame(self.rigs,self.scene,frame)
        link = self.root/'linked'
        try:
            link.symlink_to(self.root/'assets', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('Directory symlinks unavailable')
        with self.assertRaises(ValueError):_copy_assets(link,self.root/'copy')

    def test_actual_asset_copy_preserves_source_identities_and_bytes(self):
        source = self.root / 'extra-library-files'
        shutil.copytree(self.root / 'assets', source)
        (source / 'library/private-notes.txt').write_text('unrelated')
        (source / 'library/records/staging/draft').write_text('unpublished')
        destination=self.root/'snapshot'
        _copy_assets(source, destination)
        expected={p.relative_to(self.root/'assets'):p.read_bytes() for p in (self.root/'assets').rglob('*')
                  if p.is_file() and p.name not in {'.rig-aster.rig.lock','.rig-moss.rig.lock'}}
        actual={p.relative_to(destination):p.read_bytes() for p in destination.rglob('*') if p.is_file()}
        self.assertEqual(actual.keys(), expected.keys())
        for path, payload in expected.items():
            self.assertEqual(actual[path], payload, str(path))

    def test_reopened_laboratory_requires_every_world_vertex(self):
        geometry = load_character_model(self.root/'assets/laboratory.glb').geometry
        vertices = {m.id: m.positions.tolist() for m in geometry.meshes}
        sample = dict(laboratory=vertices)
        _verify_laboratory([sample], geometry)
        bench = vertices.pop('workbench-top')
        with self.assertRaisesRegex(ValueError, 'identities'):
            _verify_laboratory([sample], geometry)
        vertices['workbench-top'] = bench
        bench[0][1] += .02
        with self.assertRaisesRegex(ValueError, 'vertices'):
            _verify_laboratory([sample], geometry)

    def test_inventory_cannot_override_fixture_provenance(self):
        for change in ('inline', 'identity-hash', 'sealed', 'reference'):
            with self.subTest(change=change):
                root = self.root/change
                shutil.copytree(self.root/'assets', root)
                report = json.loads((root/'assets.json').read_bytes())
                key = report['assets']['access-key']
                if change == 'reference':
                    key['reference'] = report['assets']['laboratory']['reference']
                elif change == 'identity-hash':
                    key['identity_sha256'] = '0'*64
                else:
                    shutil.copyfile(root/'laboratory.glb', root/'access-key.glb')
                    key['identity']['source_sha256'] = sha256(root/'access-key.glb')
                    key['identity_sha256'] = object_hash(key['identity'])
                    if change == 'sealed':
                        (root/'access-key-identity.json').write_text(json.dumps(key['identity']))
                report['inventory'] = [item for item in _bundle_inventory(root)
                                       if item['path'] != 'assets.json' and not item['path'].startswith('library/')]
                (root/'assets.json').write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, 'identity|manifest'):
                    _copy_assets(root, self.root/(change+'-copy'))

    def test_hips_clear_bench_and_pickup_is_over_tabletop(self):
        _, center, size, _ = next(part for part in LAB_PARTS if part[0] == 'workbench-top')
        low, high = np.array(center) - np.array(size)/2, np.array(center) + np.array(size)/2
        key = load_character_model(self.root/'assets/access-key.glb').geometry.meshes[0]
        for frame in range(121):
            sample = evaluate_frame({'aster': self.rigs['aster']}, self.scene, frame)
            hips = np.asarray(sample['actors']['aster']['vertices']['hips'])
            self.assertGreater(hips[:, 2].min(), high[2])
            corners = transform_points(np.asarray(sample['key_matrix']), key.positions)
            if frame <= 72:
                self.assertTrue(np.all(low[[0, 2]] < corners[:, [0, 2]]))
                self.assertTrue(np.all(corners[:, [0, 2]] < high[[0, 2]]))
                self.assertAlmostEqual(corners[:, 1].min(), high[1], delta=1e-6)
                self.assertAlmostEqual(corners[:, 1].max(), high[1]+.06, delta=1e-6)
            else:
                self.assertGreater(corners[:, 1].min(), high[1])
            meshes = sample['actors']['aster']['vertices']
            for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                points = np.asarray(meshes['finger-'+finger+'-right'])
                over = np.all((points[:, [0, 2]] >= low[[0, 2]]) &
                              (points[:, [0, 2]] <= high[[0, 2]]), axis=1)
                self.assertTrue(np.all(points[over, 1] > high[1]), (frame, finger))
                if frame >= 72:
                    pad = points[points[:, 1].argmin()]
                    self.assertAlmostEqual(pad[1], corners[:, 1].max(), delta=.0001)
                    self.assertTrue(np.all(pad[[0, 2]] >= corners[:, [0, 2]].min(axis=0)))
                    self.assertTrue(np.all(pad[[0, 2]] <= corners[:, [0, 2]].max(axis=0)))

    def test_replaced_rig_rejected_even_with_updated_inventory(self):
        source = self.root / 'replaced'
        shutil.copytree(self.root / 'assets', source)
        shutil.rmtree(source / 'rig-aster')
        create_demo(source / 'rig-aster', 'humanoid', identifier='aster', animate=False)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            build_performance(source, self.root / 'bad-inventory')
        self._refresh_inventory(source)
        with self.assertRaisesRegex(ValueError, 'original actor GLB'):
            build_performance(source, self.root / 'bad-source')

    @staticmethod
    def _refresh_inventory(source):
        receipt = source / 'assets.json'
        report = json.loads(receipt.read_bytes())
        report['inventory'] = [item for item in _bundle_inventory(source)
                               if item['path'] != 'assets.json' and not item['path'].startswith('library/')]
        receipt.write_text(json.dumps(report))

    def test_builder_rejects_changed_provenance_with_updated_inventory(self):
        source = self.root / 'reclassified-assets'
        shutil.copytree(self.root / 'assets', source)
        change_rig_provenance(source / 'rig-moss', fixture=False, origin='import')
        self._refresh_inventory(source)
        target = self.root / 'reclassified-performance'
        with patch('director_scene.author_clip', side_effect=AssertionError('Started authoring')):
            with self.assertRaisesRegex(RigError, 'rig provenance'):
                build_performance(source, target)
        self.assertFalse(target.exists())

    def test_builder_rejects_artwork_approval_with_updated_inventory(self):
        source = self.root / 'approved-assets'
        shutil.copytree(self.root / 'assets', source)
        change_rig_provenance(source / 'rig-moss', approved_artwork=True)
        self._refresh_inventory(source)
        target = self.root / 'approved-performance'
        with patch('director_scene.author_clip', side_effect=AssertionError('Started authoring')):
            with self.assertRaisesRegex(RigError, 'artwork approval'):
                build_performance(source, target)
        self.assertFalse(target.exists())

    def test_builder_requires_explicit_false_production_approval(self):
        source = self.root / 'production-assets'
        shutil.copytree(self.root / 'assets', source)
        receipt = source / 'assets.json'
        report = json.loads(receipt.read_bytes())
        target = self.root / 'production-performance'
        for value in (True, 0, None):
            with self.subTest(value=value):
                if value is None:
                    del report['production_approved']
                else:
                    report['production_approved'] = value
                atomic_json(receipt, report)
                with patch('director_scene.author_clip', side_effect=AssertionError('Started authoring')):
                    with self.assertRaisesRegex(RigError, 'production approval'):
                        build_performance(source, target)
                self.assertFalse(target.exists())

    def test_captured_artwork_approval_must_be_explicitly_false(self):
        assets = self.root / 'assets'
        report = json.loads((assets / 'assets.json').read_bytes())
        report['assets']['aster']['identity']['artistic_approval'] = 0
        with self.assertRaisesRegex(RigError, 'artwork approval'):
            _verify_sources(assets, report)

        for name in ('aster', 'access-key'):
            with self.subTest(name=name):
                source = self.root / ('approval-' + name)
                source.mkdir()

                # Change the identity before the generator hashes and seals it.
                def write(path, value):
                    if path.name == name + '-identity.json':
                        if name == 'aster':
                            value['artistic_approval'] = True
                        else:
                            del value['artistic_approval']
                    atomic_json(path, value)

                with patch('director_assets.atomic_json', side_effect=write):
                    _generate_assets(source, seed=0)
                with self.assertRaisesRegex(RigError, 'artwork approval'):
                    _copy_assets(source, self.root / ('snapshot-' + name))

    def test_builder_rejects_saved_finger_weights_before_authoring(self):
        source = self.root / 'reweighted-assets'
        shutil.copytree(self.root / 'assets', source)
        pin_fingers_to_pelvis(source / 'rig-aster')
        self._refresh_inventory(source)
        target = self.root / 'reweighted-performance'
        with patch('director_scene.author_clip', side_effect=AssertionError('Started authoring')):
            with self.assertRaisesRegex(RigError, 'rig skin'):
                build_performance(source, target)
        self.assertFalse(target.exists())

    def test_builder_rejects_locked_arm_with_updated_inventory_before_authoring(self):
        for actor, bone in [('aster', 'upper-arm.right'), ('moss', 'upper-arm.left')]:
            with self.subTest(actor=actor):
                source = self.root / ('locked-' + actor)
                shutil.copytree(self.root / 'assets', source)
                rig = load_rig(source / ('rig-' + actor))
                rig.manifest['controllers']['constraints'].append(
                    dict(schema_version=1, id='lock-arm', bone=bone, type='locked'))
                atomic_json(rig.root / 'rig.json', rig.manifest)
                self._refresh_inventory(source)
                target = self.root / ('locked-performance-' + actor)
                with patch('director_scene.author_clip', side_effect=AssertionError('Started authoring')):
                    with self.assertRaisesRegex(RigError, 'rig signature'):
                        build_performance(source, target)
                self.assertFalse(target.exists())

    def test_reach_checks_playback_position_and_orientation(self):
        # Locking just the wrist leaves its position unchanged but tilts the key.
        for bone, error in [('upper-arm.right', 'position'), ('hand.right', 'orientation')]:
            with self.subTest(bone=bone):
                rig = load_rig(self.root / 'assets/rig-aster')
                rig.manifest['controllers']['constraints'].append(
                    dict(schema_version=1, id='lock', bone=bone, type='locked'))
                with self.assertRaisesRegex(RigError, error):
                    author_clip(rig, 'aster')
                self.assertFalse(rig.clips)

    def test_moss_points_at_screen_through_hold_and_stays_in_frame(self):
        lab = load_character_model(self.root / 'assets/laboratory.glb').geometry
        screen = lab.by_id()['console-screen'].positions.mean(axis=0)
        for frame in range(121):
            sample = evaluate_frame(self.rigs, self.scene, frame)
            validate_visibility(sample)
            if frame >= 96:
                bones = sample['actors']['moss']['bones']
                shoulder = np.asarray(bones['upper-arm.left'])[:3, 3]
                wrist = np.asarray(bones['hand.left'])[:3, 3]
                arm = wrist - shoulder
                target = screen - shoulder
                cosine = np.dot(arm, target) / (np.linalg.norm(arm) * np.linalg.norm(target))
                self.assertGreater(cosine, .99, frame)
                actor = np.asarray(sample['nodes']['moss']['world_matrix'])
                self.assertGreater(np.dot(actor[:3, 2], screen - actor[:3, 3]), 0.)

    def test_builder_rejects_saved_mesh_edit_with_updated_inventory(self):
        for edit in ('positions', 'normals'):
            with self.subTest(edit=edit):
                self._check_mesh_edit(edit)

    def _check_mesh_edit(self, edit):
        source = self.root / ('edited-assets-' + edit)
        shutil.copytree(self.root / 'assets', source)
        rig = load_rig(source / 'rig-moss')
        torso = rig.geometry.by_id()['torso']
        if edit == 'positions':
            torso.positions[:, 0] += .1
        else:
            torso.attributes['NORMAL'] *= -1
        save_rig(rig)
        self._refresh_inventory(source)
        target = self.root / 'edited-performance'
        with self.assertRaisesRegex(ValueError, 'rig geometry'):
            build_performance(source, target)
        self.assertFalse(target.exists())

    def test_growth_after_enumeration_spends_actual_budget(self):
        source = self.root / 'growth'
        source.mkdir()
        for name in ('a', 'b'):
            (source / name).write_bytes(b'x')
        limits = []

        def grow(path, limit):
            limits.append(limit)
            path.write_bytes(b'123456')
            return read_source_bytes(path, limit)

        with patch('director_scene.SNAPSHOT_BYTES', 10), patch('asset_library.read_source_bytes', grow):
            with self.assertRaisesRegex(ValueError, 'bounded regular file'):
                _copy_assets(source, self.root / 'bounded')
        self.assertEqual(limits, [10, 4])

    def test_native_round_trip_respects_opt_in_independent_of_path(self):
        for switch, executable in [('0', 'blender'), ('1', None)]:
            with self.subTest(switch=switch), patch.dict(os.environ, HATCH_RIG_BLENDER_TEST=switch), \
                    patch('shutil.which', return_value=executable):
                case = runpy.run_path(__file__)['DirectorSceneTests']
                method = case.test_build_preserves_inventory_and_captured_receipt
                self.assertEqual(getattr(method, '__unittest_skip__', False), switch != '1')

    @staticmethod
    def _replace_live_receipt_after_capture(source):
        def capture(original, destination):
            report = _copy_assets(original, destination)
            if original == source:
                (original / 'assets.json').write_bytes(b'{}')
            return report
        return capture

    def test_second_capture_preserves_staged_receipt(self):
        source = self.root / 'live-copy'
        shutil.copytree(self.root / 'assets', source)
        expected = sha256(source / 'assets.json')
        snapshot = self.root / 'staged-copy'
        capture = self._replace_live_receipt_after_capture(source)
        capture(source, snapshot)
        self.assertEqual((source / 'assets.json').read_bytes(), b'{}')
        capture(snapshot, self.root / 'binder-copy')
        self.assertEqual(sha256(snapshot / 'assets.json'), expected)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Requires Blender opt-in')
    def test_build_preserves_inventory_and_captured_receipt(self):
        source = self.root / 'live'
        shutil.copytree(self.root / 'assets', source)
        (source / 'library/private-notes.txt').write_text('unrelated')
        expected = sha256(source / 'assets.json')
        target = self.root / 'performance'

        with patch('director_scene._copy_assets', self._replace_live_receipt_after_capture(source)):
            report = build_performance(source, target)
        for name in self.scene['lights']:
            light = report['reopened']['light_state'][name]
            aim = np.array([.2, 1.2, 1.]) - light['position']
            np.testing.assert_allclose(light['direction'], aim / np.linalg.norm(aim), atol=1e-6)
        snapshot = target / 'assets'
        self.assertFalse((snapshot / 'library/private-notes.txt').exists())
        self.assertEqual((source / 'assets.json').read_bytes(), b'{}')
        self.assertEqual(sha256(snapshot / 'assets.json'), expected)
        self.assertEqual(report['source_assets_sha256'], expected)
        inventory = json.loads((snapshot / 'assets.json').read_bytes())['inventory']
        for item in inventory:
            if item['path'] not in {'.rig-aster.rig.lock', '.rig-moss.rig.lock'}:
                path = snapshot / item['path']
                self.assertEqual(path.stat().st_size, item['bytes'])
                self.assertEqual(sha256(path), item['sha256'])
        for actor in self.rigs:
            self.assertIn(actor+'-discovery', load_rig(target / ('rig-'+actor)).clips)
