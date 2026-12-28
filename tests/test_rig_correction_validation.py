"""Correction admission on real saved rigs, distinct from animation readiness."""
from copy import deepcopy
import tempfile
import unittest

from rig_test_helpers import fixture
from rig_corrections import apply_rig_corrections
from rig_errors import RigError, read_json, sha256, timestamp
from rig_models import load_rig, rig_signature
from rig_operations import mutate
from rig_ik import validate_controllers


class RigCorrectionValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def correction(self, edits):
        rig = self.rig
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=rig.manifest['id'], rig_version=rig.manifest['version'],
                    expected_sha256=rig_signature(rig.manifest), author='unit fixture',
                    reason='Controller admission regression', created_at=timestamp(), edits=edits)

    def protected_files(self):
        root = self.rig.root
        return {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob('*')
                if p.is_file() and p.relative_to(root).as_posix() not in ('job.json', '.rig.lock')}

    def invalid_edits(self):
        original = self.rig.manifest['controllers']['ik'][0]
        for fields, code in (({'bones': ['b0', 'missing-bone', 'b2']}, 'RIG_IK_CHAIN'),
                             ({'orientation': [0, 0, 0, 2]}, 'RIG_QUATERNION'),
                             ({'bones': ['b0', 'b2', 'b1']}, 'RIG_IK_CHAIN')):
            chain = deepcopy(original)
            chain.update(fields)
            yield [dict(operation='ik', target='arm', value=chain)], code
        yield [dict(operation='bone-update', target='b2', value={'parent': 'b0'})], 'RIG_IK_CHAIN'
        # Positive authored bone length, but zero evaluated joint-origin separation.
        yield [dict(operation='bone-update', target='b1', value={'head': [0, 0, 0]})], 'RIG_IK_LENGTH'

    def assert_rejected_without_revision(self, edits, code, *, dispatch=False, persist=True):
        files = self.protected_files()
        manifest = deepcopy(self.rig.manifest)
        weights = {key: value.weights.copy() for key, value in self.rig.weights.items()}
        clips = deepcopy(self.rig.clips)
        with self.assertRaises(RigError) as caught:
            if dispatch:
                mutate(self.rig.root, 'correct', {'correction': self.correction(edits)})
            else:
                apply_rig_corrections(self.rig, self.correction(edits), persist=persist)
        self.assertEqual(caught.exception.report['code'], code)
        self.assertEqual(files, self.protected_files())
        self.assertEqual(manifest, self.rig.manifest)
        self.assertEqual(clips, self.rig.clips)
        for key, value in weights.items():
            self.assertTrue((self.rig.weights[key].weights == value).all())
        self.assertEqual(manifest, load_rig(self.rig.root).manifest)
        if dispatch:
            step = read_json(self.rig.root/'job.json')['steps']['correct']
            self.assertEqual(step['status'], 'failed')
            self.assertIsNone(step['output_sha256'])

    def test_invalid_controller_corrections_preserve_saved_and_caller_state(self):
        for edits, code in self.invalid_edits():
            for persist in (False, True):
                with self.subTest(edits=edits, persist=persist):
                    self.assert_rejected_without_revision(edits, code, persist=persist)

    def test_real_dispatch_rejects_invalid_controllers_before_revision_writes(self):
        for edits, code in self.invalid_edits():
            with self.subTest(edits=edits):
                self.assert_rejected_without_revision(edits, code, dispatch=True)

    def test_valid_ik_edit_persists_without_discarding_skin_or_animation(self):
        chain = deepcopy(self.rig.manifest['controllers']['ik'][0])
        chain.update(pole=[0, 0, -1], orientation=[0, 0, 0, 1])
        result = mutate(self.rig.root, 'correct', {'correction': self.correction(
            [dict(operation='ik', target='arm', value=chain)])})
        updated = load_rig(self.rig.root)
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(updated.manifest['controllers']['ik'], [chain])
        self.assertTrue(updated.weights)
        self.assertTrue(updated.clips)
        self.assertTrue(list((updated.root/'rig/corrections').glob('*.json')))

    def test_rename_and_unbound_skeleton_corrections_remain_valid(self):
        edits = [dict(operation='bone-update', target='b1', value={'id': 'elbow', 'head': [.1, 1, 0]})]
        updated, report = apply_rig_corrections(self.rig, self.correction(edits))
        validate_controllers(updated.skeleton, updated.manifest['controllers'])
        self.assertEqual(updated.manifest['controllers']['ik'][0]['bones'], ['b0', 'elbow', 'b2'])
        self.assertFalse(updated.weights)
        self.assertFalse(updated.clips)
        self.assertIn('skins', report['invalidated'])
        self.assertIn('animations', report['invalidated'])
        self.assertEqual(load_rig(updated.root).manifest, updated.manifest)
        self.rig = updated
        # Subsequent correction of this intentionally unbound skeleton is admitted.
        updated, _ = apply_rig_corrections(updated, self.correction(
            [dict(operation='bone-update', target='elbow', value={'head': [.2, 1, 0]})]))
        self.assertFalse(updated.weights)
        self.assertFalse(updated.clips)
        self.assertEqual(load_rig(updated.root).manifest, updated.manifest)

    def test_rename_carries_only_anatomy_records_when_old_id_is_reused(self):
        from rig_jobs import save_rig
        evidence = dict(source='geometry-fit', reference='Synthetic fit', confidence=.5)
        records = [dict(element='b1', code='RIG_ANATOMY_UNCERTAIN', message='First', evidence=evidence, resolution='pending'),
                   dict(element='b2', code='RIG_ANATOMY_UNCERTAIN', message='Other bone', evidence=evidence, resolution='pending'),
                   dict(element='b1', code='OTHER', message='Other code', evidence=evidence, resolution='corrected'),
                   dict(element='b1', code='RIG_ANATOMY_UNCERTAIN', message='Second', evidence=evidence, resolution='pending')]
        self.rig.manifest['uncertainties'] = deepcopy(records)
        save_rig(self.rig, operation='test-uncertainty')
        edits = [dict(operation='bone-update', target='b1', value={'id': 'elbow'}),
                 dict(operation='bone-add', target='b1', value=dict(role='extra', parent='b0', head=[1, 0, 0], tail=[2, 0, 0], deform=False))]
        updated, _ = apply_rig_corrections(self.rig, self.correction(edits))
        expected = deepcopy(records)
        for index in (0, 3):
            expected[index].update(element='elbow', resolution='corrected')
        self.assertEqual(load_rig(updated.root).manifest['uncertainties'], expected)
        self.rig = load_rig(updated.root)
        updated, _ = apply_rig_corrections(self.rig, self.correction(
            [dict(operation='bone-update', target='elbow', value={'head': [.2, 1, 0]})]))
        self.assertEqual(load_rig(updated.root).manifest['uncertainties'], expected)

    def test_renamed_bone_does_not_block_review_gate(self):
        from rig_animation import clip_from_poses
        from rig_errors import atomic_json
        from rig_jobs import save_rig
        from rig_math import axis_angle
        from rig_review import apply_review
        from rig_skeleton import neutral_pose, rotate_bone
        from rig_skinning import generate_skin_weights
        from rig_validation import REVIEW_DIMENSIONS, validate_rig

        evidence = dict(source='geometry-fit', reference='Synthetic fit', confidence=.5)
        self.rig.manifest['uncertainties'] = [dict(element='b1', code='RIG_ANATOMY_UNCERTAIN',
            message='Inspect', evidence=evidence, resolution='pending')]
        save_rig(self.rig, operation='test-uncertainty')
        self.rig, _ = apply_rig_corrections(self.rig, self.correction(
            [dict(operation='bone-update', target='b1', value={'id':'elbow'})]))
        self.rig = load_rig(self.rig.root)
        self.rig, _ = apply_rig_corrections(self.rig, self.correction(
            [dict(operation='bone-update', target='elbow', value={'head':[0, 1, 0]})]))
        self.rig.weights = generate_skin_weights(self.rig.geometry, self.rig.skeleton)
        neutral = neutral_pose(self.rig.skeleton)
        bent = rotate_bone(self.rig.skeleton, neutral, 'elbow', axis_angle([0, 0, 1], .8))
        self.rig.clips['bend'] = clip_from_poses(self.rig, 'bend', [0., .5, 1.],
                                                 [neutral, bent, neutral], fps=12, loop=True)
        save_rig(self.rig, operation='test-rebind')
        rig = load_rig(self.rig.root)
        report = validate_rig(rig, require_animation=True)
        self.assertTrue(report['ok'], report)
        self.assertFalse(any(u['resolution']=='pending' for u in rig.manifest['uncertainties']))
        atomic_json(rig.root/'validation/test-evidence.json', {'fixture':True})
        receipt = dict(schema_version=1, kind='hatch-3d-rig-review', rig_id=rig.manifest['id'],
            rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
            author='test fixture', reviewer_kind='human', created_at=timestamp(), fixture=True,
            evidence=[dict(path='validation/test-evidence.json', sha256=sha256(rig.root/'validation/test-evidence.json'))],
            dimensions={k:dict(verdict='approved', note='Synthetic gate test only') for k in REVIEW_DIMENSIONS})
        self.assertEqual(apply_review(rig, receipt)['status'], 'approved')


class RigDirectAuthorityTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from rig_jobs import create_run, save_rig
        from test_rig_math import chain_skeleton
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        parent = Path(self.temp.name)
        source = parent / 'triangle.obj'
        source.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        rig = create_run(source, parent / 'run', identifier='authority')
        rig.manifest['skeleton'] = chain_skeleton(3)
        save_rig(rig, operation='test-skeleton')
        self.root = rig.root
        (self.root / 'unrelated.txt').write_bytes(b'keep this artifact\n')

    def correction(self, rig, role):
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=rig.manifest['id'], rig_version=rig.manifest['version'],
                    expected_sha256=rig_signature(rig.manifest), author='unit fixture',
                    reason='Authority regression', created_at=timestamp(),
                    edits=[dict(operation='bone-update', target='b1', value={'role': role})])

    def snapshot(self):
        return {p.relative_to(self.root).as_posix(): p.read_bytes()
                for p in self.root.rglob('*') if p.is_file()}

    def test_stale_public_handle_preserves_every_file_and_fresh_paths_work(self):
        from rig_api import apply_rig_corrections as public_apply
        first, stale = load_rig(self.root), load_rig(self.root)
        stale_edit = self.correction(stale, 'stale-role')
        updated, _ = public_apply(first, self.correction(first, 'fresh-role'))
        files = self.snapshot()
        with self.assertRaises(RigError) as caught:
            public_apply(stale, stale_edit)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_CORRECTION')
        self.assertEqual(files, self.snapshot())
        self.assertEqual(load_rig(self.root).skeleton['bones'][1]['role'], 'fresh-role')
        # A detached preview still uses the submitted handle and writes nothing.
        preview, _ = public_apply(stale, stale_edit, persist=False)
        self.assertEqual(preview.skeleton['bones'][1]['role'], 'stale-role')
        self.assertEqual(files, self.snapshot())
        result = mutate(self.root, 'correct', {'correction': self.correction(updated, 'dispatch-role')})
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(load_rig(self.root).skeleton['bones'][1]['role'], 'dispatch-role')

    def test_same_version_changed_signature_is_stale(self):
        from rig_errors import atomic_json
        handle = load_rig(self.root)
        edit = self.correction(handle, 'submitted')
        active = deepcopy(handle.manifest)
        active['skeleton']['bones'][1]['role'] = 'other'
        atomic_json(self.root / 'rig.json', active)
        files = self.snapshot()
        with self.assertRaises(RigError) as caught:
            apply_rig_corrections(handle, edit)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_CORRECTION')
        self.assertEqual(files, self.snapshot())

    def test_direct_writer_respects_native_lock(self):
        from rig_errors import job_lock
        handle = load_rig(self.root)
        edit = self.correction(handle, 'locked')
        with job_lock(self.root):
            files = self.snapshot()
            with self.assertRaises(RigError) as caught:
                apply_rig_corrections(handle, edit)
            self.assertEqual(caught.exception.report['code'], 'RIG_BUSY')
            self.assertEqual(files, self.snapshot())


class TemplateReplacementRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def correction(self, edit):
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=self.rig.manifest['id'], rig_version=self.rig.manifest['version'],
                    expected_sha256=rig_signature(self.rig.manifest), author='fixture',
                    reason='Replace fitted template', created_at=timestamp(), edits=[edit])

    def replace(self, template, landmarks=None):
        from rig_api import apply_rig_corrections as public_apply
        value = {'template': template}
        if landmarks is not None:
            value['landmarks'] = landmarks
        self.rig, _ = public_apply(self.rig, self.correction(
            dict(operation='template', target='skeleton', value=value)))
        self.rig = load_rig(self.rig.root)

    def test_replacements_advance_active_version_and_reject_saved_stale_pose(self):
        from pathlib import Path
        from rig_animation import save_pose, load_pose
        from rig_jobs import next_version
        from rig_operations import pose_operation
        from rig_skeleton import neutral_pose
        from rig_templates import load_rig_template
        template = load_rig_template('custom')
        template['id'] = 'authored-fixture'
        initial = self.rig.skeleton['version']
        self.replace(template, {'root': {'head': [0, 0, 0], 'tail': [0, 1, 0], 'approved': True}})
        first = deepcopy(self.rig.skeleton)
        self.assertEqual(first['version'], next_version(initial))
        pose_path = Path(self.temp.name) / 'saved-pose.json'
        save_pose(pose_path, neutral_pose(first))
        retained = {p: p.read_bytes() for p in self.rig.root.rglob('*')
                    if p.is_file() and ('revisions' in p.parts or 'corrections' in p.parts or 'source' in p.parts)}
        self.replace(template, {'root': {'head': [0, 0, 0], 'tail': [0, 2, 0], 'approved': True}})
        self.assertEqual(self.rig.skeleton['version'], next_version(first['version']))
        self.assertEqual(self.rig.manifest['archetype'], 'authored-fixture')
        self.assertNotEqual(first['bones'][0]['tail'], self.rig.skeleton['bones'][0]['tail'])
        with self.assertRaises(RigError) as caught:
            pose_operation(self.rig, {'pose': load_pose(pose_path)})
        self.assertEqual(caught.exception.report['code'], 'RIG_POSE_VERSION')
        fresh = neutral_pose(self.rig.skeleton)
        self.assertEqual(pose_operation(self.rig, {'pose': fresh})['rig_version'], self.rig.skeleton['version'])
        previous = self.rig.skeleton['version']
        self.rig, _ = apply_rig_corrections(self.rig, self.correction(
            dict(operation='bone-update', target='root', value={'tail': [0, 3, 0]})))
        self.assertEqual(self.rig.skeleton['version'], next_version(previous))
        for path, contents in retained.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_direct_quadruped_and_failed_fit_preserve_run(self):
        from pathlib import Path
        from rig_package import package_rig, restore_rig
        from rig_states import rig_capabilities
        from rig_retarget import build_retarget_profile
        self.replace('custom')
        before = {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file() and p.name != '.rig.lock'}
        with self.assertRaises(RigError):
            self.replace('custom', {'root': {'head': [0, 0, 0], 'tail': [0, 0, 0], 'approved': True}})
        self.assertEqual(before, {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file() and p.name != '.rig.lock'})
        self.replace('quadruped')
        self.assertEqual(self.rig.manifest['archetype'], 'quadruped')
        self.assertEqual(len(self.rig.skeleton['bones']), 27)
        archive = Path(self.temp.name) / 'direct.zip'
        dest = Path(self.temp.name) / 'restored'
        package_rig(self.rig.root, archive)
        restore_rig(archive, dest)
        restored = load_rig(dest)
        self.assertEqual(restored.manifest['archetype'], 'quadruped')
        self.assertIn('quadrupedal', rig_capabilities(restored))
        self.assertTrue(build_retarget_profile(self.rig, restored)['mapping'])
        other = deepcopy(restored)
        other.manifest['archetype'] = 'custom'
        with self.assertRaises(RigError) as caught:
            build_retarget_profile(other, restored)
        self.assertEqual(caught.exception.report['code'], 'RIG_RETARGET_ARCHETYPE')
