"""glTF 2.0 allows any JSON value in extras, so none of them may stop an import."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model3d_mesh_import import import_mesh
from rig_gltf import export_gltf, extras_object
from rig_import import load_character_model
from rig_jobs import create_run
from rig_test_helpers import fixture

NOT_OBJECTS = ('made by hand', '', ['notes', {'fixture': True}], [], None, 0, 7, .5, True, False)


class GltfExtrasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        # A skinned, animated character with one morph target.
        path = Path(temp.name) / 'character.gltf'
        export_gltf(fixture(temp.name), path)
        cls.document = json.loads(path.read_text(encoding='utf-8'))
        cls.expected = load_character_model(path)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, change):
        document = deepcopy(self.document)
        change(document)
        path = self.root / 'model.gltf'
        path.write_text(json.dumps(document), encoding='utf-8')
        return path

    def load(self, change):
        """Load a changed copy and check that the model itself is complete."""
        model = load_character_model(self.write(change))
        before, after = self.expected.geometry.meshes[0], model.geometry.meshes[0]
        np.testing.assert_array_equal(after.positions, before.positions)
        np.testing.assert_array_equal(after.triangles, before.triangles)
        self.assertEqual(len(model.geometry.meshes), len(self.expected.geometry.meshes))
        self.assertEqual([len(mesh.morphs) for mesh in model.geometry.meshes],
                         [len(mesh.morphs) for mesh in self.expected.geometry.meshes])
        np.testing.assert_array_equal(next(iter(after.morphs.values()))['POSITION'],
                                      before.morphs['blink']['POSITION'])
        self.assertEqual(len(model.skeleton['bones']), len(self.expected.skeleton['bones']))
        np.testing.assert_array_equal(model.weights[after.id].weights, self.expected.weights[before.id].weights)
        self.assertEqual(set(model.clips), set(self.expected.clips))
        return model

    def test_asset_extras_that_are_not_an_object_leave_the_model_unmarked(self):
        for value in NOT_OBJECTS:
            with self.subTest(extras=value):
                model = self.load(lambda document: document['asset'].update(extras=value))
                self.assertIs(model.report['fixture'], False)

    def test_either_hatch_record_marks_a_fixture_whatever_the_other_holds(self):
        for key, other in (('hatchSource', 'hatchRig'), ('hatchRig', 'hatchSource')):
            for value in NOT_OBJECTS:
                with self.subTest(key=key, value=value):
                    model = self.load(lambda document: document['asset'].update(extras={key: value}))
                    self.assertIs(model.report['fixture'], False)
                    model = self.load(lambda document: document['asset'].update(
                        extras={key: {'fixture': True}, other: value}))
                    self.assertIs(model.report['fixture'], True)
            for extras, marked in (({key: {'fixture': True}}, True), ({key: {'fixture': False}}, False),
                                   ({key: {'fixture': None}}, False), ({key: {}}, False), ({'fixture': True}, False)):
                with self.subTest(extras=extras):
                    model = self.load(lambda document: document['asset'].update(extras=extras))
                    self.assertIs(model.report['fixture'], marked)

    def test_only_boolean_true_marks_meshes_alongside_unrelated_metadata(self):
        for key, other in (('hatchSource', 'hatchRig'), ('hatchRig', 'hatchSource')):
            for value in ('true', 1, True):
                with self.subTest(key=key, value=value):
                    extras = {key: {'fixture': value}, other: ['notes']}
                    model = self.load(lambda document: document['asset'].update(extras=extras))
                    self.assertIs(model.report['fixture'], value is True)
                    for mesh in model.geometry.meshes:
                        self.assertIs(mesh.fixture, value is True)

    def test_model_and_rig_imports_accept_them_too(self):
        for index, extras in enumerate(('made by hand', None, {'hatchSource': None}, {'hatchRig': 'text'})):
            with self.subTest(extras=extras):
                path = self.write(lambda document: document['asset'].update(extras=extras))
                with import_mesh(path) as snapshot:
                    self.assertIs(snapshot.model.report['fixture'], False)
                rig = create_run(path, self.root / f'run-{index}', identifier='character')
                self.assertIs(rig.manifest['source']['fixture'], False)
                self.assertEqual((rig.root / rig.manifest['source']['path']).read_bytes(), path.read_bytes())

    def test_joint_extras_without_a_bone_record_use_generic_bone_names(self):
        joint = self.document['skins'][0]['joints'][1]
        bone = self.document['nodes'][joint]['extras']['hatchBone']['id']
        self.assertIn(bone, [item['id'] for item in self.expected.skeleton['bones']])
        for value in NOT_OBJECTS:
            for extras in (value, {'hatchBone': value}):
                with self.subTest(extras=extras):
                    model = self.load(lambda document: document['nodes'][joint].update(extras=extras))
                    names = [item['id'] for item in model.skeleton['bones']]
                    self.assertNotIn(bone, names)
                    self.assertIn(f'node-{joint}-{bone}', names)
                    self.assertIs(model.report['fixture'], True)

    def test_records_that_are_objects_are_still_read_in_full(self):
        joint = self.document['skins'][0]['joints'][1]

        def change(document):
            document['nodes'][joint]['extras']['hatchBone'].update(role='upper-arm', tail=[0, 5, 0], roll=.5)
            document['meshes'][0]['extras'].update(hatchRegion='body')
        model = self.load(change)
        bone = next(item for item in model.skeleton['bones'] if item['role'] == 'upper-arm')
        self.assertEqual((bone['tail'], bone['roll']), ([0., 5., 0.], .5))
        self.assertEqual(model.geometry.meshes[0].region, 'body')

    def test_mesh_extras_without_records_use_generic_mesh_and_morph_names(self):
        for value in NOT_OBJECTS:
            with self.subTest(extras=value):
                mesh = self.load(lambda document: document['meshes'][0].update(extras=value)).geometry.meshes[0]
                self.assertTrue(mesh.id.startswith('mesh-'), mesh.id)
                self.assertEqual((mesh.region, list(mesh.morphs)), ('', ['morph-0']))

    def test_target_names_that_are_not_a_list_are_ignored(self):
        for value in ('blink', None, 7, True, {'0': 'blink'}):
            with self.subTest(names=value):
                mesh = self.load(lambda document: document['meshes'][0]['extras'].update(
                    targetNames=value)).geometry.meshes[0]
                self.assertEqual(mesh.id, self.expected.geometry.meshes[0].id)
                self.assertEqual(list(mesh.morphs), ['morph-0'])
        mesh = self.load(lambda document: document['meshes'][0]['extras'].update(targetNames=['smile'])).geometry.meshes[0]
        self.assertEqual(list(mesh.morphs), ['smile'])

    def test_extras_object_never_returns_anything_but_the_record(self):
        record = {'fixture': True}
        self.assertIs(extras_object({'extras': {'hatchRig': record}}, 'hatchRig'), record)
        self.assertEqual(extras_object({'extras': {'hatchRig': record}}), {'hatchRig': record})
        self.assertEqual(extras_object({}), {})
        self.assertEqual(extras_object({'extras': {}}, 'hatchRig'), {})
        for value in NOT_OBJECTS:
            self.assertEqual(extras_object({'extras': value}), {})
            self.assertEqual(extras_object({'extras': value}, 'hatchRig'), {})
            self.assertEqual(extras_object({'extras': {'hatchRig': value}}, 'hatchRig'), {})


if __name__ == '__main__':
    unittest.main()
