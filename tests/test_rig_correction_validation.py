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

    def import_nonuniform_chain(self, *, twist=0.):
        from pathlib import Path
        from rig_gltf import export_gltf
        from rig_jobs import create_run
        from rig_math import axis_angle
        from rig_skinning import generate_skin_weights

        parent = Path(self.temp.name)
        authored = fixture(parent, animated=False)
        root = authored.skeleton['bones'][0]
        root['rest']['scale'] = [2., 1., 1.]
        root['rest']['rotation'] = axis_angle([0, 1, 0], twist).tolist()
        authored.weights = generate_skin_weights(authored.geometry, authored.skeleton)
        source = parent / 'scaled.glb'
        export_gltf(authored, source, bake=False)
        return create_run(source, parent / 'scaled', identifier='scaled')

    def test_nonuniform_parent_allows_bend_and_preserves_descendant(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk

        rig = self.import_nonuniform_chain()
        before = evaluate_fk(rig.skeleton)
        np.testing.assert_allclose(before['b0'], np.diag([2., 1., 1., 1.]))
        correction = self.correction(rig, 'joint-1')
        # A bend within the equally scaled YZ plane needs no change to the root.
        correction['edits'][0]['value'] = {'tail': [0., 2., 1.]}
        preview, _ = apply_rig_corrections(rig, correction, persist=False)
        self.assertEqual(preview.skeleton['bones'][0]['rest'], rig.skeleton['bones'][0]['rest'])
        np.testing.assert_allclose(evaluate_fk(preview.skeleton)['b1'],
                                   bone_matrix([0, 1, 0], [0, 2, 1]), atol=1e-12)

        # The local shear can be below decompose's tolerance while the
        # recomposed world frame exceeds it under the parent's scale.
        tail = [6e-7, 2., 0.]
        correction['edits'][0]['value'] = {'tail': tail}
        preview, _ = apply_rig_corrections(rig, correction, persist=False)
        np.testing.assert_allclose(evaluate_fk(preview.skeleton)['b1'],
                                   bone_matrix([0, 1, 0], tail), atol=1e-12)

        correction['edits'][0]['value'] = {'tail': [1., 2., 0.]}
        updated, report = apply_rig_corrections(rig, correction)
        saved = load_rig(updated.root)
        self.assertIn('skins', report['invalidated'])
        self.assertFalse(saved.weights)
        after = evaluate_fk(saved.skeleton)
        np.testing.assert_allclose(after['b0'], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(after['b1'], bone_matrix([0, 1, 0], [1, 2, 0]), atol=1e-12)
        np.testing.assert_allclose(after['b2'], before['b2'], atol=1e-12)

    def test_small_bend_preserves_distant_descendant_under_uneven_scale(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk

        rig = self.import_nonuniform_chain()
        child = rig.skeleton['bones'][2]
        child['rest']['translation'] = [0., 2., 0.]
        child.update(head=[0., 3., 0.], tail=[0., 4., 0.], length=1.)
        before = evaluate_fk(rig.skeleton)
        correction = self.correction(rig, 'joint-1')
        # Both shear checks pass, but the basis error grows over two meters.
        tail = [4e-7, 2., 0.]
        correction['edits'][0]['value'] = {'tail': tail}
        preview, _ = apply_rig_corrections(rig, correction, persist=False)
        after = evaluate_fk(preview.skeleton)
        np.testing.assert_allclose(after['b1'], bone_matrix([0, 1, 0], tail), atol=1e-12)
        np.testing.assert_allclose(after['b2'], before['b2'], atol=1e-12)

    def test_scale_reset_preserves_descendants_of_slightly_sheared_sibling(self):
        import numpy as np
        from rig_jobs import save_rig
        from rig_math import axis_angle
        from rig_skeleton import evaluate_fk
        from test_rig_math import chain_skeleton

        for scale, angle in ((2., 4e-7), (4., 2e-7)):
            with self.subTest(scale=scale):
                rig = load_rig(self.root)
                rig.manifest['skeleton'] = chain_skeleton(4)
                root, sibling, child, tip = rig.skeleton['bones']
                root['rest']['scale'] = [scale, 1., 1.]
                sibling['rest']['rotation'] = axis_angle([0, 0, 1], angle).tolist()
                for bone in (child, tip):
                    bone['rest']['translation'] = [0., 4., 0.]
                before = evaluate_fk(rig.skeleton)
                for bone in (child, tip):
                    head = before[bone['id']][:3, 3]
                    bone.update(head=head.tolist(), tail=(head + [0., 1., 0.]).tolist())
                save_rig(rig, operation='test-skeleton')

                correction = self.correction(rig, 'joint-1')
                branch = dict(role='extra', parent='b0', head=[0, 0, 0], tail=[1, 1, 0], deform=False)
                correction['edits'] = [dict(operation='bone-add', target='branch', value=branch)]
                apply_rig_corrections(rig, correction)
                after = evaluate_fk(load_rig(self.root).skeleton)
                for name in ('b2', 'b3'):
                    np.testing.assert_allclose(after[name][:3, 3], before[name][:3, 3], rtol=0, atol=1e-12)

    def test_added_bone_keeps_rolled_frame_across_rename_and_rounded_move(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk

        rig = load_rig(self.root)
        d, x = 2.**-24, 2.**29
        branch = dict(role='extra', parent='b0', head=[0., 0., 0.], tail=[d, d, 0.],
                      roll=.4, deform=False)
        add = dict(operation='bone-add', target='branch', value=branch)
        rename = dict(operation='bone-update', target='branch', value={'id': 'moved'})
        move = dict(operation='bone-update', target='moved',
                    value=dict(head=[x, 0., 0.], tail=[x + d, d, 0.]))

        def apply(source, edits):
            correction = self.correction(source, 'joint-1')
            correction['edits'] = edits
            return apply_rig_corrections(source, correction, persist=False)[0]

        separate = apply(apply(rig, [add, rename]), [move])
        expected = evaluate_fk(separate.skeleton)['moved']
        np.testing.assert_allclose(expected[:3, :3], bone_matrix(branch['head'], branch['tail'], .4)[:3, :3],
                                   atol=1e-12)
        # Reusing the original name must not overwrite the renamed bone's frame.
        reuse = dict(add, value=dict(branch, tail=[0., 1., 0.]))
        batch = apply(rig, [add, rename, reuse, move])
        np.testing.assert_allclose(evaluate_fk(batch.skeleton)['moved'], expected, rtol=0, atol=1e-12)

    def test_nonuniform_inherited_scale_preserves_twist_and_existing_sibling(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk

        rig = self.import_nonuniform_chain(twist=.7)
        before = evaluate_fk(rig.skeleton)
        correction = self.correction(rig, 'joint-1')
        branch = dict(role='extra', parent='b1', head=[0, 1, 0], tail=[1, 2, 0], deform=False)
        correction['edits'] = [dict(operation='bone-add', target='branch', value=branch)]
        updated, _ = apply_rig_corrections(rig, correction, persist=False)
        after = evaluate_fk(updated.skeleton)
        np.testing.assert_allclose(after['b0'], before['b0'], atol=1e-12)
        np.testing.assert_allclose(after['b1'][:3, :3], before['b1'][:3, :3] / [2, 1, 1], atol=1e-12)
        np.testing.assert_allclose(after['b2'], before['b2'], atol=1e-12)
        np.testing.assert_allclose(after['branch'], bone_matrix(branch['head'], branch['tail']), atol=1e-12)

    def test_one_ulp_bend_rebuilds_rest_basis(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        x, d = 2.0 ** 29, 2.0 ** -23
        head = [x, 0., 0.]
        rig.manifest['skeleton'] = skeleton_from_heads([
            dict(id='b1', role='root', parent=None, head=head, tail=[x, d, 0.])])
        tail = [x+d, d, 0.]
        correction = self.correction(rig, 'root')
        correction['edits'][0]['value'] = {'tail': tail}
        bent, _ = apply_rig_corrections(rig, correction, persist=False)
        np.testing.assert_allclose(evaluate_fk(bent.skeleton)['b1'][:3, :3],
                                   bone_matrix(head, tail)[:3, :3], atol=1e-12)

    def test_rounding_tie_requires_both_endpoints_for_translation(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        x, d = 2.0 ** 29, 2.0 ** -23
        head, tail = [x+2*d, 0., 0.], [x+2*d, d, 0.]
        # Adding d/2 to either original X rounds to the same even value.
        for field in ('head', 'tail'):
            original = dict(head=head, tail=tail)
            original[field] = [x+d, original[field][1], 0.]
            rig.manifest['skeleton'] = skeleton_from_heads([
                dict(id='b1', role='root', parent=None, **original)])
            endpoints = dict(head=head, tail=tail)
            other = 'head' if field == 'tail' else 'tail'
            for both, prior_pair in ((False, False), (True, False), (False, True)):
                with self.subTest(field=field, both=both, prior_pair=prior_pair):
                    correction = self.correction(rig, 'root')
                    edits = correction['edits']
                    edits[0]['value'] = {field: endpoints[field]}
                    if prior_pair:
                        # A completed pair must not supply the missing endpoint of a later bend.
                        edits.insert(0, dict(operation='bone-update', target='b1', value=original))
                    edits.append(dict(operation='bone-update', target='b1', value={'id': 'renamed'}))
                    if both:
                        edits.append(dict(operation='bone-update', target='renamed',
                                          value={other: endpoints[other]}))
                    result, _ = apply_rig_corrections(rig, correction, persist=False)
                    expected = bone_matrix(**original) if both else bone_matrix(head, tail)
                    np.testing.assert_allclose(evaluate_fk(result.skeleton)['renamed'][:3, :3],
                                               expected[:3, :3], atol=1e-12)

    def test_batched_translations_match_separate_moves(self):
        import numpy as np
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        rig.manifest['skeleton'] = skeleton_from_heads([
            dict(id='b1', role='root', parent=None, head=[0., .1, 0.],
                 tail=[0., .2, 0.], roll=.7)])
        bone = rig.skeleton['bones'][0]
        bone['roll'] = 0.  # Imported twist is encoded only in the rest transform.
        authored = evaluate_fk(rig.skeleton)['b1'][:3, :3]

        def apply(source, edits):
            correction = self.correction(source, 'root')
            correction['edits'] = edits
            return apply_rig_corrections(source, correction, persist=False)[0]

        steps = []
        endpoints = {key: bone[key] for key in ('head', 'tail')}
        for delta in (1., -.75):
            endpoints = {key: [x, y+delta, z] for key, (x, y, z) in endpoints.items()}
            steps.append(dict(operation='bone-update', target='b1', value=endpoints))
        separate = apply(apply(rig, steps[:1]), steps[1:])
        expected = evaluate_fk(separate.skeleton)['b1']
        np.testing.assert_allclose(expected[:3, :3], authored, atol=1e-12)
        np.testing.assert_allclose(evaluate_fk(apply(rig, steps).skeleton)['b1'], expected, atol=1e-12)

        split = [steps[0], dict(operation='bone-update', target='b1', value={'head': endpoints['head']}),
                 dict(operation='bone-update', target='b1', value={'id': 'new'}),
                 dict(operation='bone-update', target='new', value={'tail': endpoints['tail']})]
        np.testing.assert_allclose(evaluate_fk(apply(rig, split).skeleton)['new'], expected, atol=1e-12)

    def test_roll_then_rounded_translation_matches_separate_corrections(self):
        import numpy as np
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        d, x = 2. ** -24, 2. ** 29
        rig.manifest['skeleton'] = skeleton_from_heads([
            dict(id='b1', role='root', parent=None, head=[0., 0., 0.], tail=[d, d, 0.])])
        roll = dict(operation='bone-update', target='b1', value={'roll': .4})
        move = dict(operation='bone-update', target='b1',
                    value=dict(head=[x, 0., 0.], tail=[x+d, d, 0.]))

        def apply(source, edits):
            correction = self.correction(source, 'root')
            correction['edits'] = edits
            return apply_rig_corrections(source, correction, persist=False)[0]

        separate = apply(apply(rig, [roll]), [move])
        batch = apply(rig, [roll, move])
        np.testing.assert_allclose(evaluate_fk(batch.skeleton)['b1'],
                                   evaluate_fk(separate.skeleton)['b1'], atol=1e-12)

    def test_bend_then_rounded_translation_matches_separate_corrections(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        rig.manifest['skeleton'] = skeleton_from_heads([
            dict(id='b1', role='root', parent=None, head=[0., 0., 0.], tail=[0., 1., 0.])])
        d, x = 2. ** -24, 2. ** 29
        tail_bend = dict(head=[0., 0., 0.], tail=[d, d, 0.])
        head_bend = dict(head=[d, 1.-d, 0.], tail=[0., 1., 0.])

        def apply(source, edits):
            correction = self.correction(source, 'root')
            correction['edits'] = edits
            return apply_rig_corrections(source, correction, persist=False)[0]

        for field, bent in (('both', tail_bend), ('tail', tail_bend), ('head', head_bend)):
            # The translation rounds away the bend's horizontal component.
            moved = {key: [px+x, y, z] for key, (px, y, z) in bent.items()}
            value = bent if field == 'both' else {field: bent[field]}
            bend = dict(operation='bone-update', target='b1', value=value)
            move = dict(operation='bone-update', target='b1', value=moved)
            separate = apply(apply(rig, [bend]), [move])
            expected = evaluate_fk(separate.skeleton)['b1']
            np.testing.assert_allclose(expected[:3, :3], bone_matrix(**bent)[:3, :3], atol=1e-12)
            for first in (None, 'head', 'tail'):
                with self.subTest(field=field, first=first):
                    second = 'tail' if first == 'head' else 'head'
                    edits = [bend, move] if first is None else [
                        bend, dict(operation='bone-update', target='b1', value={first: moved[first]}),
                        dict(operation='bone-update', target='b1', value={'id': 'renamed'}),
                        dict(operation='bone-update', target='renamed', value={second: moved[second]})]
                    actual = apply(rig, edits)
                    name = 'renamed' if first else 'b1'
                    np.testing.assert_allclose(evaluate_fk(actual.skeleton)[name], expected, atol=1e-12)

    def viewer_correction(self, rig, fields, *, translate=False):
        import json
        from pathlib import Path
        import shutil
        import subprocess

        node = shutil.which('node')
        if not node:
            self.skipTest('Node required for viewer correction download')
        # Run the download callback with form values and capture the JSON before Blob creation.
        viewer = Path(__file__).resolve().parents[1] / 'assets/rig-viewer/viewer.js'
        page = viewer.with_name('index.html').read_text(encoding='utf-8')
        self.assertRegex(page, r'<input\s+type="checkbox"\s+id="translate-bone"\s*>')
        source = viewer.read_text(encoding='utf-8')
        handler = source[source.index("$('download-correction').onclick"):source.index('let comparisonFile')]
        script = """
            const {config, form} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
            const $ = id => form[id], fail = error => { throw error; };
            const jsonDownload = (_, data) => process.stdout.write(JSON.stringify(data));
        """ + handler + "\n$('download-correction').onclick();"
        form = {'bone': {'value': 'b1'}, 'author': {'value': 'unit fixture'},
                'translate-bone': {'checked': translate}, 'download-correction': {},
                'correction-json': {'value': json.dumps(dict(parent=None, role='root', **fields))}}
        config = dict(rig=rig.manifest, rig_sha256=rig_signature(rig.manifest))
        return json.loads(subprocess.check_output(
            [node, '-e', script], input=json.dumps(dict(config=config, form=form)), text=True))

    def test_viewer_single_endpoint_export_matches_sparse_bend(self):
        import numpy as np
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        x, d = 2. ** 29, 2. ** -23
        for field in ('tail', 'head'):
            endpoints = dict(head=[x+2*d, 0., 0.], tail=[x+2*d, d, 0.])
            original = deepcopy(endpoints)
            original[field][0] = x+d
            rig.manifest['skeleton'] = skeleton_from_heads([
                dict(id='b1', role='root', parent=None, **original)])
            exported = self.viewer_correction(rig, endpoints)
            sparse = self.correction(rig, 'root')
            sparse['edits'][0]['value'] = {field: endpoints[field]}
            actual, _ = apply_rig_corrections(rig, exported, persist=False)
            expected, _ = apply_rig_corrections(rig, sparse, persist=False)
            np.testing.assert_allclose(evaluate_fk(actual.skeleton)['b1'], evaluate_fk(expected.skeleton)['b1'])
            self.assertEqual(set(exported['edits'][0]['value']) & {'head', 'tail'}, {field})

    def test_viewer_translation_keeps_rounded_endpoint_and_authored_twist(self):
        import numpy as np
        from rig_math import axis_angle, qmul
        from rig_skeleton import evaluate_fk, skeleton_from_heads

        rig = load_rig(self.root)
        x, d = 2. ** 29, 2. ** -23
        for unchanged in ('head', 'tail'):
            original = dict(head=[x+d, 0., 0.], tail=[x+d, 1., 0.])
            original[unchanged][0] = x
            rig.manifest['skeleton'] = skeleton_from_heads([
                dict(id='b1', role='root', parent=None, **original)])
            rest = rig.skeleton['bones'][0]['rest']
            rest['rotation'] = qmul(rest['rotation'], axis_angle([0, 1, 0], .7)).tolist()
            before = evaluate_fk(rig.skeleton)['b1']
            # Half a spacing rounds the even coordinate back to x and the odd one up.
            moved = {key: [p[0]+d/2, *p[1:]] for key, p in original.items()}
            for omit in (False, True):
                with self.subTest(unchanged=unchanged, omit=omit):
                    fields = moved.copy()
                    if omit:
                        del fields[unchanged]
                    exported = self.viewer_correction(rig, fields, translate=True)
                    result, _ = apply_rig_corrections(rig, exported, persist=False)
                    after = evaluate_fk(result.skeleton)['b1']
                    np.testing.assert_allclose(after[:3, :3], before[:3, :3], atol=1e-12, rtol=0)
                    self.assertEqual(exported['edits'][0]['value'], dict(parent=None, role='root', **moved))

    def test_translation_rounding_intervals(self):
        from rig_corrections import _same_translation

        x, d = 2.0 ** 29, 2.0 ** -23
        def endpoints(a, b):
            return dict(head=[a, 0., 0.], tail=[b, 1., 0.])

        # Adding half a step rounds opposite ways at adjacent even/odd inputs.
        old = endpoints(x, x+d)
        self.assertTrue(_same_translation(old, endpoints(x, x+2*d)))
        self.assertFalse(_same_translation(old, endpoints(x+d, x+3*d)))
        # Relocating near zero cannot hide a change to the original separation.
        self.assertFalse(_same_translation(old, endpoints(0., 2*d)))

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

    def test_template_frame_survives_rounded_move_in_same_correction(self):
        import numpy as np
        from rig_math import bone_matrix
        from rig_skeleton import evaluate_fk

        d, x = 2.**-24, 2.**29
        root = dict(head=[0., 0., 0.], tail=[d, d, 0.], approved=True)
        correction = self.correction(dict(operation='template', target='skeleton',
                                          value=dict(template='custom', landmarks={'root': root})))
        correction['edits'].append(dict(operation='bone-update', target='root',
                                        value=dict(head=[x, 0., 0.], tail=[x + d, d, 0.])))
        updated, _ = apply_rig_corrections(self.rig, correction, persist=False)
        np.testing.assert_allclose(evaluate_fk(updated.skeleton)['root'][:3, :3],
                                   bone_matrix(root['head'], root['tail'])[:3, :3], atol=1e-12)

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


class ImportedRestCorrectionTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from rig_gltf import export_gltf
        from rig_jobs import create_run
        from rig_math import axis_angle
        from rig_skinning import generate_skin_weights
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        authored = fixture(self.temp.name, name='authored')
        authored.manifest['skeleton']['bones'][-1]['rest']['rotation'] = axis_angle([0, 1, 0], .7).tolist()
        authored.weights = generate_skin_weights(authored.geometry, authored.skeleton)
        source = Path(self.temp.name) / 'skinned.glb'
        export_gltf(authored, source, bake=False)
        self.source = source
        self.rig = create_run(source, Path(self.temp.name) / 'imported', identifier='imported', scale=2)
        from rig_jobs import save_rig
        self.rig.manifest['uncertainties'] = [dict(element=self.rig.skeleton['bones'][-1]['id'],
            code='RIG_ANATOMY_UNCERTAIN', message='Independent evidence',
            evidence=dict(source='human-landmark', reference='Prior evidence', confidence=.8), resolution='pending')]
        self.rig.manifest['state_mapping'] = {
            'idle': dict(status='supported', clips=[next(iter(self.rig.clips))], reason='Fixture clip')}
        save_rig(self.rig, operation='test-prior-revision')
        self.rig = load_rig(self.rig.root)

    def correction(self, edits):
        return dict(schema_version=1, kind='hatch-3d-rig-correction',
                    rig_id=self.rig.manifest['id'], rig_version=self.rig.manifest['version'],
                    expected_sha256=rig_signature(self.rig.manifest), author='fixture',
                    reason='Imported rest regression', created_at=timestamp(), edits=edits)

    def snapshot(self):
        return {p: p.read_bytes() for p in self.rig.root.rglob('*')
                if p.is_file() and ('revisions' in p.parts or 'source' in p.parts or 'validation' in p.parts)}

    def test_invalid_equal_bone_values_are_rejected_without_writes(self):
        files = {p: p.read_bytes() for p in self.rig.root.rglob('*')
                 if p.is_file() and p.name != '.rig.lock'}
        bone = next(b for b in self.rig.skeleton['bones'] if b['deform'])
        for value in ({'deform': 1}, {'head': [False if x == 0 else x for x in bone['head']]},
                      {'roll': False}):
            # Only use an equal invalid value so equality alone cannot find it.
            if any(value[k] != bone[k] for k in value):
                continue
            with self.subTest(value=value), self.assertRaises(RigError):
                apply_rig_corrections(self.rig, self.correction([
                    dict(operation='bone-update', target=bone['id'], value={'role': 'new-role', **value})]))
            self.assertEqual(files, {p: p.read_bytes() for p in self.rig.root.rglob('*')
                                     if p.is_file() and p.name != '.rig.lock'})
            self.assertEqual(load_rig(self.rig.root).manifest['revision'], self.rig.manifest['revision'])

    def test_large_translation_preserves_authored_frame_but_bending_rebuilds(self):
        import numpy as np
        from rig_math import decompose
        from rig_skeleton import evaluate_fk
        bone = self.rig.skeleton['bones'][-1]
        world = evaluate_fk(self.rig.skeleton)
        authored = world[bone['id']].copy()
        authored[:3, 3] = [0., 0., 0.]
        bone['rest'] = decompose(np.linalg.inv(world[bone['parent']]) @ authored)
        bone['head'] = [0., 0., 0.]
        bone['tail'] = [0., 1.00000000001, 0.]
        bone['length'] = 1.00000000001
        self.assertFalse(np.allclose(authored[:3, :3], np.eye(3)))
        offset = np.array([0., 65535.5, 0.])
        head = (np.array(bone['head']) + offset).tolist()
        tail = (np.array(bone['tail']) + offset).tolist()
        def corrected(tail):
            return apply_rig_corrections(self.rig, self.correction([
                dict(operation='bone-update', target=bone['id'], value={'head': head, 'tail': tail})]),
                persist=False)[0]
        moved = corrected(tail)
        np.testing.assert_allclose(evaluate_fk(moved.skeleton)[bone['id']][:3, :3], authored[:3, :3], atol=1e-7)
        tail[0] += 1e-6
        bent = corrected(tail)
        self.assertFalse(np.allclose(evaluate_fk(bent.skeleton)[bone['id']][:3, :3], authored[:3, :3]))

    def test_new_root_preserves_existing_world_frames(self):
        import numpy as np
        from rig_skeleton import evaluate_fk
        before = deepcopy(self.rig.skeleton)
        old_world = evaluate_fk(before)
        root = next(b for b in before['bones'] if b['parent'] is None)
        updated, report = apply_rig_corrections(self.rig, self.correction([
            dict(operation='bone-add', target='new-root', value=dict(
                role='extra', parent=None, head=[1, 0, 0], tail=[1, 1, 0], deform=False)),
            dict(operation='bone-update', target=root['id'], value={'parent': 'new-root'}),
        ]))
        after = load_rig(updated.root).skeleton
        bones = {bone['id']: bone for bone in after['bones']}
        self.assertIsNone(bones['new-root']['parent'])
        self.assertEqual(bones[root['id']]['parent'], 'new-root')
        self.assertIn('skins', report['invalidated'])
        new_world = evaluate_fk(after)
        for name, world in old_world.items():
            np.testing.assert_allclose(new_world[name], world, atol=1e-7)

    def test_role_preserves_imported_rest_skin_and_evidence_after_reload(self):
        import numpy as np
        from rig_jobs import next_version
        from rig_skeleton import evaluate_fk
        before = self.rig
        skeleton = deepcopy(before.skeleton)
        fk = evaluate_fk(skeleton)
        files = self.snapshot()
        self.assertTrue(any('revisions' in path.parts for path in files))
        source = self.source.read_bytes()
        self.assertTrue(before.clips)
        self.assertTrue(before.manifest['state_mapping'])
        leaf = skeleton['bones'][-1]['id']
        self.assertEqual(skeleton['bones'][0]['rest']['scale'], [2., 2., 2.])
        self.assertNotEqual(skeleton['bones'][-1]['rest']['rotation'], [0., 0., 0., 1.])
        updated, report = apply_rig_corrections(before, self.correction(
            [dict(operation='bone-update', target=leaf, value={'role': 'new-role'})]))
        after = load_rig(updated.root)
        self.assertEqual(after.skeleton['version'], next_version(skeleton['version']))
        for old, new in zip(skeleton['bones'], after.skeleton['bones']):
            self.assertEqual(old['rest'], new['rest'])
            self.assertEqual(old['evidence'], new['evidence'])
            np.testing.assert_allclose(fk[old['id']], evaluate_fk(after.skeleton)[old['id']])
        self.assertEqual(after.skeleton['bones'][-1]['role'], 'new-role')
        self.assertNotIn('skins', report['invalidated'])
        self.assertEqual(set(report['invalidated']), {'animations', 'state_mapping', 'review', 'validation'})
        self.assertFalse(after.manifest['state_mapping'])
        self.assertFalse(after.clips)
        self.assertEqual(before.manifest['uncertainties'], after.manifest['uncertainties'])
        self.assertEqual(before.manifest['geometry']['data'], after.manifest['geometry']['data'])
        self.assertEqual(set(before.weights), set(after.weights))
        for key, skin in before.weights.items():
            other = after.weights[key]
            self.assertEqual(skin.joints, other.joints)
            for attr in ('indices', 'weights', 'inverse_bind', 'locked'):
                np.testing.assert_array_equal(getattr(skin, attr), getattr(other, attr))
        self.assertEqual(source, self.source.read_bytes())
        for path, contents in files.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_leaf_relocation_preserves_authored_orientation_and_roll_edit_changes_it(self):
        import numpy as np
        from rig_skeleton import evaluate_fk
        before = self.rig.skeleton
        leaf = before['bones'][-1]
        original = evaluate_fk(before)[leaf['id']]
        for distance in (.01, .5, 2., 10.):
            with self.subTest(distance=distance):
                offset = np.array([distance, 0., 0.])
                value = dict(role='relocated', head=(np.array(leaf['head'])+offset).tolist(),
                             tail=(np.array(leaf['tail'])+offset).tolist())
                moved, report = apply_rig_corrections(self.rig, self.correction(
                    [dict(operation='bone-update', target=leaf['id'], value=value)]), persist=False)
                world = evaluate_fk(moved.skeleton)[leaf['id']]
                np.testing.assert_allclose(world[:3, :3], original[:3, :3])
                np.testing.assert_allclose(world[:3, 3], original[:3, 3]+offset)
                self.assertIn('skins', report['invalidated'])
        changed, _ = apply_rig_corrections(self.rig, self.correction(
            [dict(operation='bone-update', target=leaf['id'], value={'roll': leaf['roll']+.4})]), persist=False)
        self.assertFalse(np.allclose(evaluate_fk(changed.skeleton)[leaf['id']][:3, :3], original[:3, :3]))

    def test_mixed_geometry_and_role_rebuilds_and_rejected_edit_is_atomic(self):
        import numpy as np
        from rig_skeleton import evaluate_fk
        before = deepcopy(self.rig.skeleton)
        fk = evaluate_fk(before)
        leaf = before['bones'][-1]
        new_tail = list(leaf['tail']); new_tail[0] += .3
        updated, report = apply_rig_corrections(self.rig, self.correction([
            dict(operation='bone-update', target=leaf['id'], value={'role': 'new-role', 'tail': new_tail})]))
        self.assertIn('skins', report['invalidated'])
        self.assertFalse(updated.weights)
        self.assertNotEqual(updated.skeleton['bones'][-1]['rest']['rotation'], leaf['rest']['rotation'])
        for old, new in zip(before['bones'][:-1], updated.skeleton['bones'][:-1]):
            self.assertEqual(old['rest'], new['rest'])
            np.testing.assert_allclose(fk[old['id']], evaluate_fk(updated.skeleton)[old['id']])
        self.rig = load_rig(updated.root)
        files = {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file() and p.name != '.rig.lock'}
        leaf = self.rig.skeleton['bones'][-1]
        with self.assertRaises(RigError):
            apply_rig_corrections(self.rig, self.correction([dict(operation='bone-update', target=leaf['id'],
                value={'head': leaf['tail']})]))
        self.assertEqual(files, {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file() and p.name != '.rig.lock'})
