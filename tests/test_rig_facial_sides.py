"""Advisory checks for unilateral facial morphs against fitted eye joints."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from generate_rig_templates import build_templates
from rig_facial_sides import validate_facial_sides
from rig_gltf import GltfBuilder
from rig_import import load_character_model
from rig_models import Geometry, Mesh


ROOT = Path(__file__).resolve().parents[1]


def facial_rig(delta, *, offset=(0., 0., 0.), eye_left=(1., 0., 0.), eye_right=(-1., 0., 0.)):
    """Small rest-space fixture with explicitly assigned landmark positions."""
    positions = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]) + np.asarray(offset)
    displacement = np.asarray(delta, dtype=float)
    mesh = Mesh('face', positions, np.asarray([[0, 1, 2]]),
                morphs={'eyeBlinkLeft': {'POSITION': displacement}})
    bones = []
    for name, point in (('eye.left', eye_left), ('eye.right', eye_right)):
        bones.append(dict(id=name, role=name, parent=None, head=list(point), tail=[point[0], point[1], point[2] + .1],
                          rest=dict(translation=list(point), rotation=[0., 0., 0., 1.])))
    skeleton = dict(schema_version=1, id='face', version='1.0.0', bones=bones)
    return SimpleNamespace(geometry=Geometry([mesh]), skeleton=skeleton,
                           manifest={'skeleton': skeleton, 'facial': {}})


class FacialSideDiagnosticTests(unittest.TestCase):
    def check(self, rig):
        rows = validate_facial_sides(rig)
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_eye_blink_left_moving_right_is_advisory_warning(self):
        # Base vertices are on +X (left); their actual morph displacement is on -X.
        row = self.check(facial_rig([[-2., 0., 0.], [-2., 0., 0.], [-2., 0., 0.]]))
        self.assertEqual(row['name'], 'facial-side:wink-left')
        self.assertEqual(row['status'], 'warning')
        self.assertIn('eyeBlinkLeft', row['message'])
        self.assertIn('right', row['message'].lower())

    def test_aligned_unilateral_shape_has_no_warning(self):
        row = self.check(facial_rig([[2., 0., 0.], [2., 0., 0.], [2., 0., 0.]]))
        self.assertEqual(row['status'], 'passed')

    def test_translated_imported_gltf_reversed_and_aligned_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            for label, x_delta, expected in (('reversed', -2., 'warning'), ('aligned', 2., 'passed')):
                with self.subTest(label=label):
                    builder = GltfBuilder()
                    positions = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
                    delta = builder.accessor([[x_delta, 0, 0]] * 3, 'VEC3')
                    indices = builder.accessor([0, 1, 2], 'SCALAR', 5123)
                    builder.json['meshes'] = [{'primitives': [{'attributes': {'POSITION': positions}, 'indices': indices,
                                                               'targets': [{'POSITION': delta}]}],
                                               'weights': [0.], 'extras': {'targetNames': ['eyeBlinkLeft']}}]
                    builder.json['nodes'] = [{'mesh': 0, 'translation': [4, 0, 0]}]
                    builder.json['scenes'] = [{'nodes': [0]}]
                    path = Path(directory) / f'translated-{label}.glb'
                    builder.write(path)
                    imported = load_character_model(path)
                    self.assertGreater(imported.geometry.meshes[0].positions[:, 0].min(), 3.9)
                    rig = facial_rig([[x_delta, 0., 0.]] * 3, offset=(4., 0., 0.),
                                     eye_left=(5., 0., 0.), eye_right=(3., 0., 0.))
                    rig.geometry = imported.geometry
                    self.assertEqual(self.check(rig)['status'], expected)

    def test_bilateral_motion_is_inconclusive(self):
        row = self.check(facial_rig([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]],
                                    eye_left=(1., .5, 0.), eye_right=(-1., .5, 0.)))
        self.assertIn(row['status'], ('unavailable', 'inconclusive'))
        self.assertIn('ambiguous', row['message'].lower())

    def test_missing_eye_landmark_is_inconclusive(self):
        row = self.check(facial_rig([[2., 0., 0.]] * 3, eye_left=(0., 0., 0.), eye_right=(0., 0., 0.)))
        self.assertIn(row['status'], ('unavailable', 'inconclusive'))

    def test_negligible_delta_is_inconclusive(self):
        row = self.check(facial_rig([[1e-12, 0., 0.]] * 3))
        self.assertIn(row['status'], ('unavailable', 'inconclusive'))

    def test_existing_saved_humanoid_rig_remains_validatable(self):
        from rig_models import load_rig
        from rig_validation import validate_rig
        saved = ROOT / 'examples/rig-3d/humanoid'
        rig = load_rig(saved)
        # Legacy rigs without a paired facial shape remain readable and simply
        # have no side diagnostics to report.
        rows = validate_facial_sides(rig)
        self.assertIsInstance(rows, list)
        report = validate_rig(rig)
        self.assertTrue(report['ok'])
        self.assertFalse(any(c['name'].startswith('facial-side:') and c['status'] == 'warning'
                             for c in report['checks']))

    def test_validate_rig_reports_facial_warning_without_failing_rig(self):
        from rig_models import load_rig
        from rig_validation import validate_rig
        rig = load_rig(ROOT / 'examples/rig-3d/humanoid')
        # Isolate report plumbing from anatomy inference: the diagnostic is
        # advisory and must never flip the overall numerical result to failed.
        with patch('rig_facial_sides.validate_facial_sides', return_value=[
                dict(name='facial-side:wink-left', status='warning',
                     message='eyeBlinkLeft displacement is concentrated on the opposite side.')]):
            report = validate_rig(rig)
        check = next(c for c in report['checks'] if c['name'] == 'facial-side:wink-left')
        self.assertEqual(check['status'], 'warning')
        self.assertTrue(report['ok'])

    def test_paired_builtin_templates_keep_their_current_named_side_layout(self):
        templates = build_templates()
        for name in ('humanoid', 'quadruped', 'winged-creature'):
            template = templates[name]
            by_id = {bone['id']: bone for bone in template['bones']}
            left = [bone for bone in template['bones'] if bone['id'].endswith('.left')]
            self.assertTrue(left, name)
            for bone in left:
                with self.subTest(template=name, bone=bone['id']):
                    self.assertLess(bone['head'][0], 0.)
                    mirror = by_id[bone['mirror']]
                    self.assertGreater(mirror['head'][0], 0.)


if __name__ == '__main__':
    unittest.main()
