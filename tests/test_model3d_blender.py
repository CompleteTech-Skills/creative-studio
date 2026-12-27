import base64
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from model3d_blender import roundtrip_named_part, _verify
from rig_errors import RigError, read_json, sha256
from rig_gltf import build_static_gltf, read_gltf
from rig_import import load_character_model
from rig_models import Geometry, Mesh


def fixture_geometry():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, .5]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return Geometry([Mesh('body', points, faces, name='Shell', region='central'),
                     Mesh('fin', points / 2 + [2, 0, 1], faces.copy(), name='Fin mesh', region='side')],
                    [{'name': 'Clay', 'pbrMetallicRoughness': {
                        'baseColorFactor': [.5, .25, .125, 1], 'metallicFactor': .2, 'roughnessFactor': .75}}])


def simulated_blender(geometry, *, recolor=True, mutate_export=None):
    """Write real GLBs, optionally changing an export independently of the scene."""
    scene = deepcopy(geometry)
    for mesh in scene.meshes:
        mesh.positions = mesh.positions.astype(np.float32).astype(np.float64)
    for material in scene.materials:
        pbr = material['pbrMetallicRoughness']
        pbr['baseColorFactor'] = np.float32(pbr['baseColorFactor']).tolist()

    def run(job, **kwargs):
        if 'output' in job:
            Path(job['output']).write_bytes(b'blend placeholder')
        if 'export' in job:
            exported = deepcopy(scene)
            if mutate_export:
                mutate_export(Path(job['export']).name, exported)
            builder = build_static_gltf(exported)
            for node in builder.json['nodes']:
                node['extras'] = {'hatchFixture': True}
            builder.write(job['export'])
        if job['mode'] == 'model3d-edit':
            target = scene.by_id()[job['part']]
            target.positions += job['offset']
            if job['copy_material']:
                scene.materials.append(deepcopy(scene.materials[target.material]))
                target.material = len(scene.materials) - 1
                scene.materials[target.material]['name'] = job['material_name']
            if recolor:
                scene.materials[target.material]['pbrMetallicRoughness']['baseColorFactor'] = job['color']
        return {'blender_version': '4.5.3'}

    return run


def mutate_glb(source, destination, mutate):
    """Change native-output JSON without re-exporting through the authoring code."""
    document = read_gltf(source)
    binary = bytearray(document.buffers[0])
    mutate(document.json, binary)
    document.json['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(document.json, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 4)
    binary += b'\0' * (-len(binary) % 4)
    payload = struct.pack('<II', len(encoded), 0x4E4F534A) + encoded
    payload += struct.pack('<II', len(binary), 0x004E4942) + binary
    destination.write_bytes(struct.pack('<4sII', b'glTF', 2, len(payload) + 12) + payload)


def material_for_part(document, part):
    node, = (n for n in document['nodes'] if n['name'] == part)
    primitive, = document['meshes'][node['mesh']]['primitives']
    return document['materials'][primitive['material']], primitive


def add_texture(document, binary, primitive):
    # A real decodable texture and vertex-aligned UVs ensure that rejection is
    # about this authoring profile, rather than a broken texture fixture.
    from PIL import Image
    image = io.BytesIO()
    Image.new('RGBA', (1, 1), (255, 0, 0, 255)).save(image, format='PNG')
    document['images'] = [{'uri': 'data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()}]
    document['textures'] = [{'source': 0}]
    for mesh in document['meshes']:
        for bound in mesh['primitives']:
            if bound['material'] != primitive['material']:
                continue
            count = document['accessors'][bound['attributes']['POSITION']]['count']
            binary += b'\0' * (-len(binary) % 4)
            view = len(document['bufferViews'])
            document['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': count * 8})
            binary += bytes(count * 8)
            bound['attributes']['TEXCOORD_0'] = len(document['accessors'])
            document['accessors'].append({'bufferView': view, 'componentType': 5126, 'count': count, 'type': 'VEC2'})
    return {'index': 0}


class NamedBlenderPartTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dest = Path(work.name) / 'result'
        self.geometry = fixture_geometry()
        self.args = dict(part='fin', offset_m=[.125, .25, -.5], base_color=[.25, .125, .75, 1], fixture=True)

    def test_invalid_edits_preserve_destination(self):
        for edit in (dict(part='absent'), dict(offset_m=[float('nan'), 0, 0]), dict(offset_m=[0, 0, 0]),
                     dict(offset_m=[True, 0, 0]), dict(base_color=[1, 1, 1, .5]),
                     dict(base_color=[.5, .25, .125, 1]), dict(fixture=1), dict(timeout=0)):
            with self.subTest(edit=edit), self.assertRaises(RigError):
                roundtrip_named_part(self.geometry, self.dest, **{**self.args, **edit})
            self.assertFalse(self.dest.exists())

    def test_profile_rejects_truncated_names_and_unsupported_attributes(self):
        self.geometry.meshes[0].name = 'é' * 32
        with self.assertRaisesRegex(RigError, '63 UTF-8 bytes'):
            roundtrip_named_part(self.geometry, self.dest, **self.args)
        self.geometry.meshes[0].name = 'body'
        self.geometry.meshes[0].attributes['TEXCOORD_0'] = np.zeros((4, 2))
        with self.assertRaisesRegex(RigError, 'triangle indices only'):
            roundtrip_named_part(self.geometry, self.dest, **self.args)
        self.assertFalse(self.dest.exists())

    def test_nearly_opaque_alpha_is_rejected_before_float32_rounding(self):
        self.args['base_color'][3] = 1 - 2**-26
        with self.assertRaisesRegex(RigError, 'opaque') as caught:
            roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent / 'absent', **self.args)
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_EDIT')

    def test_existing_destination_is_preserved(self):
        self.dest.mkdir()
        (self.dest/'retained').write_bytes(b'original')
        with self.assertRaisesRegex(RigError, 'new destination'):
            roundtrip_named_part(self.geometry, self.dest, **self.args)
        self.assertEqual((self.dest/'retained').read_bytes(), b'original')

    def test_missing_runtime_cannot_publish_a_partial_result(self):
        with self.assertRaisesRegex(RigError, 'Install Blender'):
            roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent/'absent', **self.args)
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_unusable_destination_parent_is_a_structured_refusal(self):
        blocker = self.dest.parent / 'file'
        blocker.write_bytes(b'kept')
        for destination in (self.dest.parent / 'absent' / 'result', blocker / 'result'):
            with self.subTest(destination=destination.parent.name):
                with self.assertRaises(RigError) as caught:
                    roundtrip_named_part(self.geometry, destination, **self.args)
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_EXPORT_PATH')
        self.assertEqual(blocker.read_bytes(), b'kept')

    def assert_parent_resolution_refused(self, parent):
        with mock.patch('model3d_blender.tempfile.TemporaryDirectory') as stage:
            with self.assertRaises(RigError) as caught:
                roundtrip_named_part(self.geometry, parent / 'result', **self.args)
            stage.assert_not_called()
        error = caught.exception
        self.assertEqual(error.report['code'], 'MODEL3D_EXPORT_PATH')
        self.assertNotIn(parent.name, json.dumps(error.report))
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__)

    def test_looping_destination_parent_is_a_structured_refusal(self):
        loop = self.dest.parent / 'private-loop'
        try:
            loop.symlink_to(loop.name, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f'Directory symlinks unavailable ({type(error).__name__})')
        self.addCleanup(loop.unlink)
        self.assert_parent_resolution_refused(loop)

    def test_parent_resolution_runtime_error_is_redacted(self):
        # Python 3.12 reports symlink loops as RuntimeError, newer versions as OSError.
        parent = self.dest.parent / 'private-loop'
        with mock.patch.object(Path, 'resolve', side_effect=RuntimeError(str(parent))):
            self.assert_parent_resolution_refused(parent)

    def test_nul_in_destination_is_rejected_before_staging(self):
        for destination in (self.dest.with_name('result\0suffix'),
                            self.dest.parent / 'parent\0suffix' / self.dest.name):
            with self.subTest(destination=destination), \
                    mock.patch('model3d_blender.tempfile.TemporaryDirectory',
                               side_effect=AssertionError('NUL path reached staging')) as stage:
                with self.assertRaises(RigError) as caught:
                    roundtrip_named_part(self.geometry, destination, **self.args)
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_EXPORT_PATH')
                stage.assert_not_called()
            self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_publication_failures_are_structured_and_leave_no_stage(self):
        import model3d_blender

        def racing_writer(stage, destination):
            destination.mkdir()
            (destination / 'other').write_bytes(b'theirs')
            raise FileExistsError(17, 'File exists')

        def unsupported(stage, destination):
            raise OSError(22, 'Invalid argument')

        for failure, code in ((racing_writer, 'MODEL3D_EXPORT_EXISTS'), (unsupported, 'MODEL3D_EXPORT_PUBLISH')):
            with self.subTest(code=code):
                shutil.rmtree(self.dest, ignore_errors=True)
                with mock.patch.object(model3d_blender, '_run', simulated_blender(self.geometry)), \
                        mock.patch.object(model3d_blender, '_rename_no_replace', failure), \
                        self.assertRaises(RigError) as caught:
                    roundtrip_named_part(self.geometry, self.dest, **self.args)
                self.assertEqual(caught.exception.report['code'], code)
                self.assertEqual([p.name for p in self.dest.parent.iterdir() if p.name.startswith('.model3d-')], [])
                if code == 'MODEL3D_EXPORT_EXISTS':
                    self.assertEqual((self.dest / 'other').read_bytes(), b'theirs')
                else:
                    self.assertFalse(self.dest.exists())

    def test_float32_rounding_rejects_reversed_source_and_edited_faces(self):
        for part, origin, offset in [('body', 8192., .125), ('fin', 0., 8192.)]:
            with self.subTest(part=part):
                geometry = fixture_geometry()
                mesh = geometry.by_id()[part]
                mesh.positions = np.array([[origin, 0, 0], [origin + 2**-11, 1, 0],
                                           [origin + 2**-10, 3, 0]])
                mesh.triangles = np.array([[0, 1, 2]])
                with self.assertRaisesRegex(RigError, 'face winding'):
                    roundtrip_named_part(geometry, self.dest, executable=self.dest.parent/'absent',
                                         **{**self.args, 'offset_m': [offset, 0, 0]})
                self.assertFalse(self.dest.exists())

    def test_edit_must_preserve_original_winding_across_both_roundings(self):
        # In units of u, the YZ components of the area vector go from (-.5, -.75)
        # through (-.5, 0) to (-.5, 2). Only the first and last normals oppose.
        u = 2**-13
        fin = self.geometry.by_id()['fin']
        fin.positions = np.array([[0, 1024, 0], [1, 1024 + 1.375*u, 0], [2, 1024 + 2*u, u/2]])
        fin.triangles = np.array([[0, 1, 2]])
        self.args['offset_m'] = [0, 1024, 0]
        with mock.patch('model3d_blender._run', side_effect=AssertionError('Blender started')) as run:
            with self.assertRaisesRegex(RigError, 'face winding') as caught:
                roundtrip_named_part(self.geometry, self.dest, **self.args)
            run.assert_not_called()
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_EDIT')
        self.assertEqual(caught.exception.report['asset'], 'fin')
        self.assertFalse(self.dest.exists())

    def test_source_normals_use_wide_arithmetic_on_interchange_positions(self):
        u = 2**-13
        s = 2**-21
        cases = [
            # A valid -Y face below the rig encoder's absolute area cutoff.
            ('body', np.float32, [[0, 0, 0], [s, 0, 0], [0, 0, s]], [0, -1, 0]),
            # Even float64 edge subtraction loses the short edge from this origin.
            ('body', np.float32, [[1, 1, 0], [0, 0, 0], [2**-60, 0, 0]], [0, 0, 1]),
            ('body', np.float16, [[0, 0, 0], [300, 0, 0], [0, 300, 0]], [0, 0, 1]),
            ('fin', np.int16, [[0, 0, 0], [200, 0, 0], [0, 200, 0]], [0, 0, 1]),
            # The two products differ by one, but round to the same float32.
            ('fin', np.float32, [[0, 0, 0], [4097, 4096, 0], [4098, 4097, 0]], [0, 0, 1]),
            # After rounding Y the cross product is (u/2) * (u, -1, 0).
            ('fin', np.float64, [[0, 1024, 0], [1, 1024 + 1.375*u, 0], [2, 1024 + 2*u, u/2]], [u, -1, 0]),
        ]
        self.args['offset_m'] = [1, 0, 0]
        for index, (part, dtype, points, normal) in enumerate(cases):
            with self.subTest(dtype=dtype, points=points):
                geometry = fixture_geometry()
                mesh = geometry.by_id()[part]
                mesh.positions = original = np.array(points, dtype=dtype)
                mesh.triangles = np.array([[0, 1, 2]])
                destination = self.dest.with_name(f'case-{index}')
                with mock.patch('model3d_blender._run', simulated_blender(geometry)):
                    roundtrip_named_part(geometry, destination, **self.args)
                document = read_gltf(destination / 'source.glb')
                _, primitive = material_for_part(document.json, part)
                attributes = primitive['attributes']
                np.testing.assert_array_equal(document.accessor(attributes['POSITION']), original.astype(np.float32))
                np.testing.assert_array_equal(document.accessor(attributes['NORMAL']), [normal] * 3)
                self.assertEqual(mesh.attributes, {})
                self.assertIs(mesh.positions, original)
                np.testing.assert_array_equal(mesh.positions, points)

    def test_source_omits_normals_only_on_mesh_with_cancelling_faces(self):
        body = self.geometry.by_id()['body']
        body.positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [-1, 0, 0]], float)
        body.triangles = np.array([[0, 1, 2], [0, 3, 4]])
        with mock.patch('model3d_blender._run', simulated_blender(self.geometry)):
            roundtrip_named_part(self.geometry, self.dest, **self.args)
        document = read_gltf(self.dest / 'source.glb')
        _, body_primitive = material_for_part(document.json, 'body')
        _, fin_primitive = material_for_part(document.json, 'fin')
        self.assertNotIn('NORMAL', body_primitive['attributes'])
        self.assertIn('NORMAL', fin_primitive['attributes'])

    @unittest.skipUnless(np.finfo(np.longdouble).nmant >= 55, 'Requires extended precision.')
    def test_longdouble_winding_is_checked_before_float64_rounding(self):
        # Twice the signed area is -2**-56, but positive in both float64 and float32.
        one = np.longdouble(1)
        body = self.geometry.by_id()['body']
        body.positions = np.array([[0, 0, 0], [1, one + 2**-25 - 2**-32, 0],
                                   [one + 2**-24, one + 3*2**-25 + 2**-49 - 2**-32 - 2**-55, 0]])
        body.triangles = np.array([[0, 1, 2]])
        with self.assertRaisesRegex(RigError, 'face winding') as caught:
            roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent / 'absent', **self.args)
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_PROFILE')
        self.assertEqual(caught.exception.report['asset'], 'body')

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, 'Requires extended precision.')
    def test_coordinate_limit_uses_original_precision(self):
        body = self.geometry.by_id()['body']
        body.positions = body.positions.astype(np.longdouble)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                body.positions[1, 0] = sign * np.nextafter(np.longdouble(10000), np.longdouble(10001))
                with self.assertRaisesRegex(RigError, '10000 meters'):
                    roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent / 'absent', **self.args)

    def test_complex_positions_cannot_silently_lose_the_imaginary_component(self):
        body = self.geometry.by_id()['body']
        body.positions = body.positions.astype(complex)
        body.positions[1, 0] += 1j
        with self.assertRaisesRegex(RigError, 'static positions') as caught:
            roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent / 'absent', **self.args)
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_PROFILE')

    def test_float32_scene_extent_is_checked_for_source_and_edit(self):
        above = np.float32(1e-7)
        below = np.nextafter(above, np.float32(0))
        points = np.array([[0, 0, 0], [0, 1e-8, 0], [0, 0, 1e-8]])
        faces = np.array([[0, 1, 2]])
        for span, stage in ((below, 'source'), (above, 'edited')):
            with self.subTest(stage=stage), mock.patch('model3d_blender._run',
                                                       side_effect=AssertionError('Blender started')) as run:
                self.geometry.meshes = [Mesh('body', points, faces),
                                        Mesh('fin', points + [span, 0, 0], faces)]
                with self.assertRaisesRegex(RigError, f'{stage} scene.*1e-0?7 meters') as caught:
                    roundtrip_named_part(self.geometry, self.dest,
                                         **{**self.args, 'offset_m': [-float(span), 0, 0]})
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_PROFILE')
                run.assert_not_called()
                self.assertFalse(self.dest.exists())
        with self.assertRaisesRegex(RigError, 'Install Blender'):
            roundtrip_named_part(self.geometry, self.dest, executable=self.dest.parent / 'absent',
                                 **{**self.args, 'offset_m': [float(above), 0, 0]})

    def test_reopened_exports_reject_unused_vertices(self):
        for filename in ('reopened-source.glb', 'edited.glb'):
            for part in ('body', 'fin'):
                with self.subTest(export=filename, part=part):
                    def add_unused_vertex(name, scene):
                        if name != filename:
                            return
                        mesh = scene.by_id()[part]
                        if part == 'body':
                            mesh.positions = np.vstack((mesh.positions, [100, 0, 0]))
                        else:
                            # Leave an unused interior index without changing the bounds.
                            mesh.positions = np.vstack((mesh.positions, mesh.positions[1]))
                            mesh.triangles[mesh.triangles == 1] = len(mesh.positions) - 1

                    run = simulated_blender(self.geometry, mutate_export=add_unused_vertex)
                    destination = self.dest.parent / f'{filename}-{part}'
                    with mock.patch('model3d_blender._run', run):
                        with self.assertRaisesRegex(RigError, 'unused') as caught:
                            roundtrip_named_part(self.geometry, destination, **self.args)
                    self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')
                    self.assertEqual(caught.exception.report['asset'], part)
                    self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_reopened_exports_allow_fully_referenced_normal_splits(self):
        def split_vertex(name, scene):
            body = scene.by_id()['body']
            # Give the first face its own copy of vertex zero and hence its own normal.
            body.positions = np.vstack((body.positions, body.positions[0]))
            body.triangles[0, 0] = len(body.positions) - 1

        with mock.patch('model3d_blender._run', simulated_blender(self.geometry, mutate_export=split_vertex)):
            receipt = roundtrip_named_part(self.geometry, self.dest, **self.args)
        self.assertEqual(receipt['verified_parts'], ['body', 'fin'])
        for filename in ('reopened-source.glb', 'edited.glb'):
            body = load_character_model(self.dest / filename).geometry.by_id()['body']
            np.testing.assert_array_equal(body.positions[0], body.positions[-1])
            self.assertFalse(np.array_equal(body.attributes['NORMAL'][0], body.attributes['NORMAL'][-1]))

    def test_reopened_target_rgb_must_change_even_when_color_tolerances_overlap(self):
        # Both exports can contain 0.5 after import even though the requested
        # change exceeds 1e-6. A real change to the requested red must pass.
        self.args['base_color'] = [.4999990165233612, .25, .125, 1]
        self.geometry.materials[0]['pbrMetallicRoughness']['baseColorFactor'][0] = .50000002

        for shared in (True, False):
            with self.subTest(shared=shared):
                shutil.rmtree(self.dest, ignore_errors=True)
                if not shared:
                    self.geometry.meshes = [self.geometry.by_id()['fin']]
                with mock.patch('model3d_blender._run', simulated_blender(self.geometry, recolor=False)), \
                        self.assertRaisesRegex(RigError, 'RGB') as caught:
                    roundtrip_named_part(self.geometry, self.dest, **self.args)
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')
                self.assertEqual(list(self.dest.parent.iterdir()), [])
                with mock.patch('model3d_blender._run', simulated_blender(self.geometry)):
                    receipt = roundtrip_named_part(self.geometry, self.dest, **self.args)
                self.assertEqual(receipt['edit']['color'], self.args['base_color'])

    def assert_fixture_exports(self, fixture):
        for filename in ('source.blend', 'edited.blend'):
            with self.subTest(filename=filename, fixture=fixture):
                imported = load_character_model(self.dest / filename)
                self.assertIs(imported.report['fixture'], fixture)
                self.assertIs(imported.report['blender']['fixture'], fixture)
        for filename in ('source.glb', 'reopened-source.glb', 'edited.glb'):
            with self.subTest(filename=filename, fixture=fixture):
                path = self.dest / filename
                asset = read_gltf(path).json['asset']
                self.assertIs(asset.get('extras', {}).get('hatchSource', {}).get('fixture'), fixture)
                self.assertIs(load_character_model(path).report['fixture'], fixture)

    def test_blend_import_preserves_asset_fixture_without_object_marker(self):
        from rig_gltf import export_geometry

        project = self.dest.with_suffix('.blend')
        project.write_bytes(b'placeholder')

        def fake_import(job, **kwargs):
            export_geometry(self.geometry, Path(job['export']), provenance={'fixture': True})
            return {'fixture': False}

        with mock.patch('rig_blender._run', fake_import):
            self.assertIs(load_character_model(project).report['fixture'], True)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_shared_material_and_mesh_coordinates_survive_both_reopens(self):
        original = fixture_geometry()
        report = roundtrip_named_part(self.geometry, self.dest, **self.args)
        self.assertEqual(read_json(self.dest/'receipt.json'), report)
        self.assertEqual(report['verified_parts'], ['body', 'fin'])
        self.assertEqual(report['triangles_per_export'], 8)
        self.assertTrue(report['edit']['copy_material'])
        self.assertEqual(len(set(report['files'].values())), 5)
        for filename, digest in report['files'].items():
            self.assertEqual(sha256(self.dest/filename), digest)
        self.assert_fixture_exports(True)
        for mesh in self.geometry.meshes:
            np.testing.assert_array_equal(mesh.positions, original.by_id()[mesh.id].positions)
        self.assertEqual(self.geometry.materials, original.materials)
        # The independent reader must reject the pre-edit artifact presented as the result.
        with self.assertRaisesRegex(RigError, 'oriented triangles'):
            _verify(self.dest/'reopened-source.glb', self.geometry, 'fin', np.array(self.args['offset_m']),
                    self.args['base_color'], 'edited.fin', True)
        for edit in ('reverse-body-face', 'recolor-body'):
            with self.subTest(edit=edit):
                changed = fixture_geometry()
                if edit == 'reverse-body-face':
                    face = changed.meshes[0].triangles[0]
                    face[:] = face[::-1].copy()
                else:
                    changed.materials[0]['pbrMetallicRoughness']['baseColorFactor'][0] = 0
                with self.assertRaises(RigError):
                    _verify(self.dest/'edited.glb', changed, 'fin', np.array(self.args['offset_m']),
                            self.args['base_color'], 'edited.fin', True)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_unshared_material_keeps_its_name(self):
        self.geometry.meshes = self.geometry.meshes[1:]
        result = roundtrip_named_part(self.geometry, self.dest, **{**self.args, 'fixture': False})
        self.assertFalse(result['edit']['copy_material'])
        self.assertEqual(result['edit']['material_name'], 'Clay')
        self.assert_fixture_exports(False)

        def mark_rig_fixture(document, binary):
            document['asset'].setdefault('extras', {}).setdefault('hatchRig', {})['fixture'] = True

        changed = self.dest.parent / 'changed.glb'
        mutate_glb(self.dest / 'edited.glb', changed, mark_rig_fixture)
        self.assertIs(load_character_model(changed).report['fixture'], True)
        with self.assertRaisesRegex(RigError, 'fixture provenance'):
            _verify(changed, self.geometry, 'fin', np.array(self.args['offset_m']),
                    self.args['base_color'], 'Clay', False)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_exports_require_visible_parts(self):
        roundtrip_named_part(self.geometry, self.dest, **self.args)
        changed = self.dest.parent / 'changed.glb'
        delta = np.array(self.args['offset_m'])
        for filename, edited_part in [('reopened-source.glb', None), ('edited.glb', 'fin')]:
            args = (changed, self.geometry, edited_part, delta, self.args['base_color'], 'edited.fin', True)
            for part in ('body', 'fin'):
                for visibility, allowed in (({'visible': False}, False), ({'visible': True}, True), ({}, True),
                                            ({'visible': 1}, False), (None, False)):
                    with self.subTest(export=filename, part=part, visibility=visibility):
                        def set_visibility(document, binary):
                            extension = 'KHR_node_visibility'
                            document.setdefault('extensionsUsed', []).append(extension)
                            node, = (n for n in document['nodes'] if n['name'] == part)
                            node.setdefault('extensions', {})[extension] = visibility

                        mutate_glb(self.dest / filename, changed, set_visibility)
                        if allowed:
                            _verify(*args)
                            continue
                        self.assertEqual(set(load_character_model(changed).geometry.by_id()), {'body', 'fin'})
                        with self.assertRaisesRegex(RigError, 'visible') as caught:
                            _verify(*args)
                        self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')
                        self.assertEqual(caught.exception.report['asset'], part)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_exports_reject_animation_skinning_and_instancing(self):
        roundtrip_named_part(self.geometry, self.dest, **self.args)
        changed = self.dest.parent / 'changed.glb'

        def add_accessor(document, binary, data, count, shape, component=5126, **bounds):
            binary.extend(bytes(-len(binary) % 4))
            view = len(document['bufferViews'])
            document['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
            binary.extend(data)
            document['accessors'].append(dict(bufferView=view, componentType=component, count=count,
                                              type=shape, **bounds))
            return len(document['accessors']) - 1

        def animate(document, binary):
            body = next(i for i, node in enumerate(document['nodes']) if node['name'] == 'body')
            times = add_accessor(document, binary, struct.pack('<2f', 0, 1), 2, 'SCALAR', min=[0], max=[1])
            values = add_accessor(document, binary, struct.pack('<6f', 0, 0, 0, 1, 0, 0), 2, 'VEC3')
            sampler = dict(input=times, output=values, interpolation='LINEAR')
            channel = dict(sampler=0, target=dict(node=body, path='translation'))
            document['animations'] = [dict(name='move', samplers=[sampler], channels=[channel])]

        def instance_body(document, binary):
            body = next(node for node in document['nodes'] if node['name'] == 'body')
            translations = add_accessor(document, binary, struct.pack('<6f', 0, 0, 0, 1, 0, 0), 2, 'VEC3')
            extension = 'EXT_mesh_gpu_instancing'
            document.setdefault('extensionsUsed', []).append(extension)
            body.setdefault('extensions', {})[extension] = {'attributes': {'TRANSLATION': translations}}

        def add_skin(document, binary):
            fin = next(i for i, node in enumerate(document['nodes']) if node['name'] == 'fin')
            document['skins'] = [dict(joints=[fin])]

        def add_binding(document, binary):
            body = next(node for node in document['nodes'] if node['name'] == 'body')
            body['skin'] = 0

        def add_attributes(document, binary):
            _, primitive = material_for_part(document, 'body')
            attributes = primitive['attributes']
            count = document['accessors'][attributes['POSITION']]['count']
            attributes['JOINTS_0'] = add_accessor(document, binary, bytes(4 * count), count, 'VEC4', 5121)
            weights = struct.pack('<4f', 1, 0, 0, 0) * count
            attributes['WEIGHTS_0'] = add_accessor(document, binary, weights, count, 'VEC4')

        def bind_skin(document, binary):
            add_skin(document, binary)
            add_binding(document, binary)
            add_attributes(document, binary)

        for filename, edited_part in [('reopened-source.glb', None), ('edited.glb', 'fin')]:
            for mutation in (animate, instance_body, bind_skin, add_skin, add_binding, add_attributes):
                with self.subTest(export=filename, mutation=mutation.__name__):
                    mutate_glb(self.dest / filename, changed, mutation)
                    if mutation is animate:
                        track, = load_character_model(changed).clips['move']['tracks']
                        self.assertTrue(track['target'].endswith('-body'))
                        self.assertEqual(track['path'], 'translation')
                        self.assertEqual(track['interpolation'], 'LINEAR')
                        self.assertEqual(track['times'], [0, 1])
                        self.assertEqual(track['values'], [[0, 0, 0], [1, 0, 0]])
                    elif mutation is instance_body:
                        self.assertEqual(set(load_character_model(changed).geometry.by_id()), {'body', 'fin'})
                    elif mutation is bind_skin:
                        joint, = load_character_model(changed).weights['body'].joints
                        self.assertTrue(joint.endswith('-fin'))
                    with self.assertRaises(RigError) as caught:
                        _verify(changed, self.geometry, edited_part, np.array(self.args['offset_m']),
                                self.args['base_color'], 'edited.fin', True)
                    self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_exports_reject_morph_targets_and_weights(self):
        roundtrip_named_part(self.geometry, self.dest, **self.args)
        changed = self.dest.parent / 'changed.glb'
        for filename, edited_part in [('reopened-source.glb', None), ('edited.glb', 'fin')]:
            for mutation in ('mesh', 'node', 'target-only', 'mesh-weights-only', 'node-weights-only'):
                with self.subTest(export=filename, mutation=mutation):
                    def add_morph(document, binary):
                        node, = (n for n in document['nodes'] if n['name'] == 'body')
                        mesh = document['meshes'][node['mesh']]
                        primitive, = mesh['primitives']
                        if mutation != 'target-only':
                            owner = node if mutation.startswith('node') else mesh
                            owner['weights'] = [1]
                        if mutation.endswith('weights-only'):
                            return
                        count = document['accessors'][primitive['attributes']['POSITION']]['count']
                        binary.extend(bytes(-len(binary) % 4))
                        view = len(document['bufferViews'])
                        document['bufferViews'].append(dict(buffer=0, byteOffset=len(binary),
                                                            byteLength=count * 12, target=34962))
                        binary.extend(struct.pack('<3f', 1, 0, 0) * count)
                        primitive['targets'] = [{'POSITION': len(document['accessors'])}]
                        document['accessors'].append(dict(bufferView=view, componentType=5126, count=count,
                                                          type='VEC3', min=[1, 0, 0], max=[1, 0, 0]))

                    mutate_glb(self.dest / filename, changed, add_morph)
                    if mutation in ('mesh', 'node'):
                        body = load_character_model(changed).geometry.by_id()['body']
                        name, = body.morphs
                        self.assertEqual(body.morph_defaults[name], 1)
                        np.testing.assert_array_equal(body.morphs[name]['POSITION'],
                                                      np.tile([1, 0, 0], (len(body.positions), 1)))
                    with self.assertRaisesRegex(RigError, 'morph') as caught:
                        _verify(changed, self.geometry, edited_part, np.array(self.args['offset_m']),
                                self.args['base_color'], 'edited.fin', True)
                    self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_exports_reject_split_shared_material(self):
        body = self.geometry.by_id()['body']
        self.geometry.meshes.append(Mesh('tail', body.positions + [4, 0, 0], body.triangles.copy(), name='Tail'))
        roundtrip_named_part(self.geometry, self.dest, **self.args)
        changed = self.dest.parent / 'changed.glb'
        for filename, edited_part, split_part in [('reopened-source.glb', None, 'fin'), ('edited.glb', 'fin', 'tail')]:
            with self.subTest(export=filename):
                def split_clay(document, binary):
                    clay, primitive = material_for_part(document, split_part)
                    self.assertEqual(clay['name'], 'Clay')
                    primitive['material'] = len(document['materials'])
                    document['materials'].append(clay.copy())

                mutate_glb(self.dest / filename, changed, split_clay)
                meshes = load_character_model(changed).geometry.by_id()
                self.assertNotEqual(meshes['body'].material, meshes[split_part].material)
                with self.assertRaisesRegex(RigError, 'material sharing') as caught:
                    _verify(changed, self.geometry, edited_part, np.array(self.args['offset_m']),
                            self.args['base_color'], 'edited.fin', True)
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_BLENDER_VERIFY')

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable pinned Blender integration.')
    def test_native_output_material_and_fixture_negative_controls(self):
        roundtrip_named_part(self.geometry, self.dest, **self.args)
        changed = self.dest.parent / 'changed.glb'
        delta = np.array(self.args['offset_m'])
        for filename, edited_part in [('reopened-source.glb', None), ('edited.glb', 'fin')]:
            source = self.dest / filename
            for part in ('body', 'fin'):
                for mutation in ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture',
                                 'occlusionTexture', 'emissiveTexture', 'doubleSided', 'unlit',
                                 'alphaMode', 'emissiveFactor', 'unknown-extension'):
                    with self.subTest(export=filename, part=part, mutation=mutation):
                        def mutate(document, binary):
                            material, primitive = material_for_part(document, part)
                            if mutation.endswith('Texture'):
                                target = material['pbrMetallicRoughness'] if mutation in (
                                    'baseColorTexture', 'metallicRoughnessTexture') else material
                                target[mutation] = add_texture(document, binary, primitive)
                            elif mutation == 'doubleSided':
                                material['doubleSided'] = True
                            elif mutation == 'alphaMode':
                                material['alphaMode'] = 'MASK'
                            elif mutation == 'emissiveFactor':
                                material['emissiveFactor'] = [1, 0, 0]
                            else:
                                extension = 'KHR_materials_unlit' if mutation == 'unlit' else 'TEST_material_appearance'
                                material['extensions'] = {extension: {}}
                                document['extensionsUsed'] = [extension]
                        mutate_glb(source, changed, mutate)
                        # The independent reader must actually admit each control.
                        self.assertEqual(set(load_character_model(changed).geometry.by_id()), {'body', 'fin'})
                        with self.assertRaisesRegex(RigError, 'material'):
                            _verify(changed, self.geometry, edited_part, delta,
                                    self.args['base_color'], 'edited.fin', True)

                with self.subTest(export=filename, part=part, mutation='COLOR_0'):
                    def add_black_vertex_colors(document, binary):
                        _, primitive = material_for_part(document, part)
                        count = document['accessors'][primitive['attributes']['POSITION']]['count']
                        binary.extend(b'\0' * (-len(binary) % 4))
                        size = count * 12
                        view = len(document['bufferViews'])
                        document['bufferViews'].append(dict(buffer=0, byteOffset=len(binary),
                                                            byteLength=size, target=34962))
                        binary.extend(bytes(size))
                        primitive['attributes']['COLOR_0'] = len(document['accessors'])
                        document['accessors'].append(dict(bufferView=view, componentType=5126,
                                                          count=count, type='VEC3'))

                    mutate_glb(source, changed, add_black_vertex_colors)
                    imported = load_character_model(changed)
                    colors = imported.geometry.by_id()[part].attributes['COLOR_0']
                    np.testing.assert_array_equal(colors, np.tile([0., 0., 0., 1.], (len(colors), 1)))
                    with self.assertRaisesRegex(RigError, 'vertex colors'):
                        _verify(changed, self.geometry, edited_part, delta,
                                self.args['base_color'], 'edited.fin', True)

            for marker in (None, 1, False):
                with self.subTest(export=filename, asset_fixture=marker):
                    def change_asset_fixture(document, binary):
                        provenance = document['asset'].setdefault('extras', {}).setdefault('hatchSource', {})
                        if marker is not None:
                            provenance['fixture'] = marker
                        else:
                            provenance.pop('fixture', None)

                    mutate_glb(source, changed, change_asset_fixture)
                    self.assertIs(load_character_model(changed).report['fixture'], marker == 1)
                    with self.assertRaisesRegex(RigError, 'fixture provenance'):
                        _verify(changed, self.geometry, edited_part, delta,
                                self.args['base_color'], 'edited.fin', True)

            for number, fixture in ((0, False), (1, True)):
                with self.subTest(export=filename, fixture=number):
                    def mutate(document, binary):
                        document['asset']['extras']['hatchSource']['fixture'] = fixture
                        for node in document['nodes']:
                            node['extras']['hatchFixture'] = number
                    mutate_glb(source, changed, mutate)
                    with self.assertRaisesRegex(RigError, 'fixture provenance'):
                        _verify(changed, self.geometry, edited_part, delta,
                                self.args['base_color'], 'edited.fin', fixture)

            def defaults(document, binary):
                for material in document['materials']:
                    material.update(alphaMode='OPAQUE', doubleSided=False,
                                    emissiveFactor=[0, 0, 0], alphaCutoff=.5, extras={'note': 'metadata'})
            mutate_glb(source, changed, defaults)
            _verify(changed, self.geometry, edited_part, delta, self.args['base_color'], 'edited.fin', True)
