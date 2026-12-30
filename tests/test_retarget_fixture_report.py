"""Fixture provenance stays visible when a clip is retargeted (#1197)."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_animation import clip_from_poses, evaluate_animation
from rig_gltf import export_geometry
from rig_jobs import create_run, save_rig
from rig_models import load_rig
from rig_operations import mutate
from rig_retarget import retarget_animation
from rig_skeleton import neutral_pose, rotate_bone
from rig_math import axis_angle
from rig_skinning import generate_skin_weights
from rig_test_helpers import test_geometry
from test_rig_math import chain_skeleton


def _rig(parent, name, *, fixture):
    """Create a fresh, compatible rig with source metadata set at import."""
    parent = Path(parent)
    geometry = test_geometry()
    delta = np.zeros_like(geometry.meshes[0].positions)
    delta[:, 2] = .2
    geometry.meshes[0].morphs['blink'] = {'POSITION': delta}
    source = parent / (name + '.glb')
    export_geometry(geometry, source, provenance={'fixture': fixture})
    rig = create_run(source, parent / name, identifier=name)
    rig.manifest['skeleton'] = chain_skeleton(3)
    rig.manifest['controllers']['ik'] = [dict(
        schema_version=1, id='arm', bones=['b0', 'b1', 'b2'], solver='two-bone',
        pole=[0, 0, 1], tolerance=1e-6, iterations=32)]
    rig.manifest['facial']['expressions'] = {
        'blink': dict(schema_version=1, morphs={'blink': 1.}, bones={}, incompatible=[])}
    rig.weights = generate_skin_weights(rig.geometry, rig.skeleton)
    poses = [neutral_pose(rig.skeleton),
             rotate_bone(rig.skeleton, neutral_pose(rig.skeleton), 'b1', axis_angle([0, 0, 1], .8)),
             neutral_pose(rig.skeleton)]
    rig.clips['bend'] = clip_from_poses(rig, 'bend', [0., .5, 1.], poses, fps=12, loop=True)
    rig.clips['neutral'] = clip_from_poses(rig, 'neutral', [0., 1.], [poses[0], poses[0]],
                                          fps=12, loop=True)
    save_rig(rig, operation='retarget-fixture-report-test')
    return rig


class RetargetFixtureReportTests(unittest.TestCase):
    def assert_report_and_clip(self, report, clip, target, source_fixture):
        self.assertIs(report['source_fixture'], source_fixture)
        self.assertGreater(len(clip['tracks']), 0)
        self.assertIn('source_contact_max_error_m', report)
        self.assertIn('target_contact_max_error_m', report)
        self.assertGreaterEqual(report['source_contact_max_error_m'], 0.)
        self.assertGreaterEqual(report['target_contact_max_error_m'], 0.)
        self.assertEqual(report['omissions'], [])
        self.assertIs(report['visual_review_required'], True)
        self.assertEqual(clip['rig_id'], target.manifest['id'])
        self.assertEqual(evaluate_animation(target, clip, .5)['pose']['rig_version'],
                         target.skeleton['version'])

    def test_function_reports_source_fixture_for_independent_rig_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, (source_fixture, target_fixture) in enumerate(
                    ((True, False), (False, True), (False, False))):
                with self.subTest(source_fixture=source_fixture, target_fixture=target_fixture):
                    source = _rig(directory, f'function-source-{index}', fixture=source_fixture)
                    target = _rig(directory, f'function-target-{index}', fixture=target_fixture)
                    result = retarget_animation(source, target, 'bend')
                    self.assert_report_and_clip(result['report'], result['clip'], target, source_fixture)

    def test_public_operation_saves_report_and_reopens_target_without_losing_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, (source_fixture, target_fixture) in enumerate(
                    ((True, False), (False, True), (False, False))):
                with self.subTest(source_fixture=source_fixture, target_fixture=target_fixture):
                    source = _rig(directory, f'operation-source-{index}', fixture=source_fixture)
                    target = _rig(directory, f'operation-target-{index}', fixture=target_fixture)
                    expected_id = target.manifest['id']
                    result = mutate(target.root, 'retarget', {'source': str(source.root), 'clip': 'bend'})
                    self.assertEqual(result['status'], 'succeeded')
                    reopened = load_rig(target.root)
                    self.assertEqual(reopened.manifest['id'], expected_id)
                    self.assertIs(reopened.manifest['source']['fixture'], target_fixture)
                    saved_clip = reopened.clips['bend-retargeted']
                    self.assert_report_and_clip(result['result'], saved_clip, reopened, source_fixture)
                    self.assertEqual(saved_clip['rig_id'], expected_id)
                    self.assertEqual(evaluate_animation(reopened, saved_clip, .5)['pose']['rig_version'],
                                     reopened.skeleton['version'])
                    report_path = target.root / result['artifact_paths'][0]
                    import json
                    self.assertEqual(json.loads(report_path.read_text()), result['result'])

