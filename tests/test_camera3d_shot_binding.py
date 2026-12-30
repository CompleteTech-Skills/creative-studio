import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_contracts
import camera3d_math
import camera3d_shot_binding


class Camera3DShotBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.documents = {}
        self.refs = []
        self.scene = self._external('scene', 'scene3d-scene')
        self.render = self._add(dict(
            schema_version=1, kind='camera3d-render', id='render', version='1.0.0',
            width=360, height=240, pixel_aspect={'numerator': 1, 'denominator': 1},
            overscan=1, gate_fit='crop', output='png', color_space='srgb',
            transparent=False, max_pixels=86400))
        self.optics1 = self._add(self._optics('optics', 1.0, 50))
        self.optics2 = self._add(self._optics('optics', 2.0, 35))
        self.camera1 = self._add(self._camera('1.0.0', self.optics1))
        self.camera2 = self._add(self._camera('2.0.0', self.optics2))

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, name, value):
        payload = camera3d_contracts.canonical_bytes(value)
        (self.root / name).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def _external(self, identifier, kind):
        if kind == 'hatch-production-shot':
            payload = camera3d_contracts.canonical_bytes(dict(id=identifier, duration_frames=24,
                cast_scale=1, instances=[], props=[], interactions=[], layers=[],
                camera=dict(position={'keys': [{'frame': 0, 'value': [0, 0]}], 'interpolation': 'linear'},
                    zoom={'keys': [{'frame': 0, 'value': 1}], 'interpolation': 'linear'},
                    bounds={'max_pan_per_frame': 10, 'min_zoom': .5, 'max_zoom': 2}),
                audio=[], lighting={'direction': 'ambient', 'color_treatment': 'unchanged'},
                explicit_requirements=[], inferred_choices=[]))
        else:
            payload = json.dumps({'fixture': identifier}, sort_keys=True).encode()
        name = identifier + '.json'
        (self.root / name).write_bytes(payload)
        ref = {'id': identifier, 'version': '1.0.0', 'path': name,
               'sha256': hashlib.sha256(payload).hexdigest(), 'kind': kind}
        self.refs.append(ref)
        return ref

    def _add(self, doc):
        name = doc['id'] + '-' + doc['version'] + '.json'
        ref = {'id': doc['id'], 'version': doc['version'], 'path': name,
               'sha256': self._write(name, doc), 'kind': doc['kind']}
        self.refs.append(ref)
        self.documents[(ref['kind'], ref['id'], ref['version'])] = doc
        return ref

    @staticmethod
    def _optics(identifier, version, focal):
        return dict(schema_version=1, kind='camera3d-optics', id=identifier,
                    version=f'{int(version)}.0.0', projection=dict(
                        type='perspective', focal_length_mm=focal, sensor_width_mm=36,
                        sensor_height_mm=24, sensor_fit='horizontal', shift_x=0, shift_y=0,
                        near_clip_m=.1, far_clip_m=100), depth_of_field=dict(
                        enabled=False, focus_distance_m=5, f_stop=2.8, aperture_blades=7,
                        aperture_rotation_rad=0, anamorphic_ratio=1))

    @staticmethod
    def _camera(version, optics):
        return dict(schema_version=1, kind='camera3d-camera', id='camera', version=version,
                    transform=dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1]),
                    parent=None, optics=optics, constraints=[], animation=None,
                    metadata=dict(name='Camera', description='Fixture', provenance=dict(
                        origin='procedural-fixture', fixture=True, attribution='Original fixture',
                        license='CC0-1.0', inputs=[])))

    def _shot(self, suffix, transform=None, optics=None, camera=None, rig=None, animation=None):
        overrides = {}
        if transform is not None:
            overrides['transform'] = transform
        if optics is not None:
            overrides['optics'] = optics
        binding = self._add(dict(schema_version=1, kind='camera3d-binding', id='binding-' + suffix,
            version='1.0.0', scene=self.scene, camera=camera or self.camera1,
            rig=rig, animation=animation, overrides=overrides, targets=[], constraints=[], render=self.render,
            metadata=dict(name='Binding', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        shot = self._add(dict(schema_version=1, kind='camera3d-shot', id='shot-' + suffix,
            version='1.0.0', shot=dict(render_mode='3d', scene=self.scene, binding=binding,
                duration_frames=24, fps={'numerator': 24, 'denominator': 1},
                transition=self._transition('cut-' + suffix), start_frame=0),
            metadata=dict(name='Shot', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        return shot

    def _registry(self):
        return dict(schema_version=1, kind='camera3d-registry', id='registry', version='1.0.0',
                    resources=self.refs, metadata=dict(name='Registry', description='Fixture',
                    provenance=dict(origin='procedural-fixture', fixture=True,
                    attribution='Original fixture', license='CC0-1.0', inputs=[])))

    def _transition(self, identifier):
        return self._add(dict(schema_version=1, kind='camera3d-transition', id=identifier,
            version='1.0.0', type='cut', duration_frames=0, overlap='none', color_rgba=[0, 0, 0, 1],
            direction='left', curve='linear'))

    def _resolve(self, shot, evaluated_scene=None):
        return camera3d_shot_binding.resolve_shot(self.root, self._registry(), shot,
                                                   evaluated_scene=evaluated_scene)

    def test_per_shot_overrides_are_local_and_project_landmarks_repeatably(self):
        first = self._shot('left', transform=dict(translation=[-1, 0, 0],
            rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        second = self._shot('right', transform=dict(translation=[1, 0, 0],
            rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
        source_before = copy.deepcopy(self.documents)
        # Resolve in both orders; neither binding may alter the shared source camera.
        a = self._resolve(first)
        b = self._resolve(second)
        b_reverse = self._resolve(second)
        a_reverse = self._resolve(first)
        self.assertNotEqual(a['world_matrix'], b['world_matrix'])
        self.assertEqual(a, a_reverse)
        self.assertEqual(b, b_reverse)
        landmark = [0, 0, -10]
        pa = camera3d_math.project(landmark, a['world_matrix'], a['projection_matrix'], 360, 240)
        pb = camera3d_math.project(landmark, b['world_matrix'], b['projection_matrix'], 360, 240)
        self.assertNotEqual(pa['pixel'], pb['pixel'])
        self.assertEqual(self.documents, source_before)

    def test_optics_override_and_exact_camera_version_are_pinned(self):
        shot = self._shot('version-two', optics=self.optics2, camera=self.camera2)
        evaluated = self._resolve(shot)
        self.assertEqual(evaluated['camera'], self.camera2)
        self.assertEqual(evaluated['projection']['focal_length_mm'], 35)
        np.testing.assert_allclose(evaluated['projection_matrix'], camera3d_math.projection_matrix(
            self.documents[('camera3d-optics', 'optics', '2.0.0')],
            self.documents[('camera3d-render', 'render', '1.0.0')]))

    def test_legacy_pixel_shot_is_rejected(self):
        legacy = self._external('legacy', 'hatch-production-shot')
        ref = self._add(dict(schema_version=1, kind='camera3d-shot', id='legacy-wrapper',
            version='1.0.0', shot=dict(render_mode='2d', legacy_shot=legacy,
                duration_frames=24, fps={'numerator': 24, 'denominator': 1},
                transition=self._transition('legacy-cut'), start_frame=0),
            metadata=dict(name='Legacy', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        with self.assertRaisesRegex(ValueError, 'legacy|2D|pixel'):
            self._resolve(ref)

    def test_forged_exact_shot_reference_is_rejected(self):
        shot = self._shot('forged')
        forged = dict(shot, sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'reference|registry|hash|exact'):
            self._resolve(forged)

    def test_active_rig_animation_and_enabled_constraint_inputs_are_rejected(self):
        # These authoring inputs have contracts, but this evaluator intentionally
        # admits static cameras only and must not imply their solvers ran.
        rig = self._add(dict(schema_version=1, kind='camera3d-rig', id='rig', version='1.0.0',
            nodes=[dict(id='mount', parent=None, transform=dict(translation=[0, 0, 0],
                rotation=[0, 0, 0, 1], scale=[1, 1, 1]), camera=self.camera1)],
            metadata=dict(name='Rig', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        with self.assertRaisesRegex(ValueError, 'rig|static|unsupported'):
            self._resolve(self._shot('active-rig', rig=rig))

        timeline = self._external('timeline', 'animation_project_3d')
        animation = self._add(dict(schema_version=1, kind='camera3d-animation', id='animation', version='1.0.0',
            duration_frames=24, fps={'numerator': 24, 'denominator': 1}, timeline=timeline, path=None,
            terminal_pose=None, metadata=dict(name='Animation', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        with self.assertRaisesRegex(ValueError, 'animation|static|unsupported'):
            self._resolve(self._shot('active-animation', animation=animation))

        constraint = self._add(dict(schema_version=1, kind='camera3d-constraint', id='constraint', version='1.0.0',
            type='horizon', targets=[], priority=1, enabled=True, weight=1, up=[0, 1, 0],
            safe_rect=[0, 0, 1, 1], distance_range_m=[1, 10], collision_radius_m=1, failure='reject',
            metadata=dict(name='Constraint', description='Fixture', provenance=dict(
                origin='procedural-fixture', fixture=True, attribution='Original fixture',
                license='CC0-1.0', inputs=[]))))
        constrained_camera = self._camera('4.0.0', self.optics1)
        constrained_camera['constraints'] = [constraint]
        constrained_camera_ref = self._add(constrained_camera)
        with self.assertRaisesRegex(ValueError, 'constraint|static|unsupported'):
            self._resolve(self._shot('active-constraint', camera=constrained_camera_ref))

    def test_parented_camera_requires_matching_evaluated_scene_node(self):
        parent = dict(scene=self.scene, node='mount')
        camera = self._camera('3.0.0', self.optics1)
        camera['parent'] = parent
        parent_camera = self._add(camera)
        shot = self._shot('parented', camera=parent_camera)
        with self.assertRaisesRegex(ValueError, 'evaluat|parent|scene|node'):
            self._resolve(shot)
        translated = np.eye(4)
        translated[0, 3] = 3
        state = {'scene': self.scene, 'node_transforms': {'mount': translated.tolist()}}
        result = self._resolve(shot, evaluated_scene=state)
        self.assertEqual(result['world_matrix'][0][3], 3)
        bad = {'scene': dict(self.scene, id='other'), 'node_transforms': {'mount': translated.tolist()}}
        with self.assertRaisesRegex(ValueError, 'scene|parent|match'):
            self._resolve(shot, evaluated_scene=bad)
        with self.assertRaisesRegex(ValueError, 'node|parent|evaluat'):
            self._resolve(shot, evaluated_scene={'scene': self.scene, 'node_transforms': {}})


if __name__ == '__main__':
    unittest.main()
