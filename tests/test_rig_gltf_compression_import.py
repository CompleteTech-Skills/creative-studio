"""Quantized and compressed GLB admission, decoding and source identity."""
import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import rig_test_helpers  # Adds scripts/ to the import path.
from model3d_mesh_import import import_mesh
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, sha256
from rig_gltf import GltfBuilder, read_gltf
from rig_import import load_character_model

POINTS = np.array([[0, 0, 0], [1, 0, .25], [2, 0, 0], [0, 1, .5], [1, 1, 1], [2, 1, .5], [0, 2, 0], [1, 2, .25], [2, 2, 0]])
TRIANGLES = np.array([[a, a+1, a+4, a, a+4, a+3] for a in (0, 1, 3, 4)]).reshape(-1, 3)
# POINTS/TRIANGLES as encoded by glTF Transform 4.5.1 (``draco --method ...``).
STREAMS = dict(
    edgebreaker=base64.b64decode(
        'RFJBQ08CAgEBAAAACQgACAIAA3/aB/8BEQH/AAABAAkDAAACAQEBAA8DOQ4nOQ4DkSMELlqch/////////8AwP8HAPz//x8AAMD/AwAA'
        'wP8LAAAAAIABAAD+HwAAAAD/PwAAAAAAAAAAAAAAAAAAAAAAQA4='),
    sequential=base64.b64decode(
        'RFJBQ08CAgEAAAAICQEAAQIAAgMBBAUBBQIDAgYDBgcCBQgCCAYBAQAJAwAAAgABAQAPAzkOL8kxAxaQnfj/AQAACAD4/wHg/x8A+P8C'
        'gP///wMA/n8AsP/3//+f/x8A+H8CAAAAAP8/AAAAAAAAAAAAAAAAAAAAAABADg=='))
DRACO, MESHOPT, QUANTIZATION = 'KHR_draco_mesh_compression', 'EXT_meshopt_compression', 'KHR_mesh_quantization'


def corners(geometry):
    """Order-independent triangle corners; decoders may renumber vertices."""
    mesh = geometry.meshes[0]
    faces = np.round(mesh.positions[mesh.triangles], 3)+0.
    return sorted(sorted(map(tuple, face.tolist())) for face in faces)


def scene(builder, primitive, *extensions):
    builder.json.update(meshes=[dict(primitives=[primitive])], nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])])
    if extensions:builder.json.update(extensionsUsed=list(extensions), extensionsRequired=list(extensions))
    return builder


def attribute(builder, values, component, normalized):
    """Append a spec-aligned interleavable attribute with a padded stride."""
    values = np.asarray(values);item = np.dtype({5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2'}[component])
    stride = -(-values.shape[1]*item.itemsize//4)*4
    rows = np.zeros((len(values), stride//item.itemsize), item);rows[:, :values.shape[1]] = values
    view = builder.view(rows.tobytes(), 34962);builder.json['bufferViews'][view]['byteStride'] = stride
    builder.json['accessors'].append(dict(bufferView=view, componentType=component, count=len(values),
        type='VEC'+str(values.shape[1]), min=rows[:, :values.shape[1]].min(axis=0).tolist(), max=rows[:, :values.shape[1]].max(axis=0).tolist(), **({'normalized': True} if normalized else {})))
    return len(builder.json['accessors'])-1


def draco(method='edgebreaker', *, vertices=len(POINTS), elements=TRIANGLES.size, stream=None):
    builder = GltfBuilder();view = builder.view(stream or STREAMS[method])
    builder.json['accessors'] = [dict(componentType=5123, count=elements, type='SCALAR'),
                                 dict(componentType=5126, count=vertices, type='VEC3', min=[0, 0, 0], max=[2, 2, 1])]
    return scene(builder, dict(attributes=dict(POSITION=1), indices=0,
                 extensions={DRACO: dict(bufferView=view, attributes=dict(POSITION=0))}), DRACO)


class CompressionCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup);self.root = Path(temporary.name).resolve()
        environment = patch.dict(os.environ);environment.start();self.addCleanup(environment.stop)
        os.environ.pop('HATCH_GLTF_TRANSFORM', None)

    def write(self, builder, name='model.glb'):
        path = self.root/name;builder.write(path);return path

    def fails(self, code, function, *args, **kwargs):
        with self.assertRaises(RigError) as caught:function(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report


class QuantizationTests(CompressionCase):
    def quantized(self, positions, component, normalized):
        builder = GltfBuilder()
        return scene(builder, dict(attributes=dict(POSITION=attribute(builder, positions, component, normalized)),
                     indices=builder.accessor(TRIANGLES, 'SCALAR', 5123, target=34963)), QUANTIZATION)

    def test_every_component_type_decodes_through_both_importers(self):
        for component, maximum in ((5120, 127), (5121, 255), (5122, 32767), (5123, 65535)):
            for normalized in (False, True):
                with self.subTest(component=component, normalized=normalized):
                    stored = np.round(POINTS/2*maximum) if normalized else POINTS*4
                    path = self.write(self.quantized(stored, component, normalized))
                    expected = (stored/maximum if normalized else stored).astype(np.float32)
                    direct = load_character_model(path).geometry
                    np.testing.assert_array_equal(direct.meshes[0].positions, expected)
                    self.assertEqual(direct.extensions_used, [])
                    with import_mesh(path) as snapshot:
                        np.testing.assert_array_equal(snapshot.model.geometry.meshes[0].positions, expected)
                        np.testing.assert_array_equal(snapshot.model.geometry.meshes[0].triangles, TRIANGLES)
                        self.assertEqual(snapshot.source_records[0]['sha256'], sha256(path))

    def test_directions_texcoords_morphs_and_negative_limit(self):
        builder = self.quantized(POINTS*4, 5122, False);primitive = builder.json['meshes'][0]['primitives'][0]
        primitive['attributes'].update(
            NORMAL=attribute(builder, [[0, 0, 127]]*9, 5120, True),
            TANGENT=attribute(builder, [[-128, 0, 0, -127]]*9, 5120, True),
            TEXCOORD_0=attribute(builder, POINTS[:, :2]*100, 5123, False))
        primitive['targets'] = [dict(POSITION=attribute(builder, -POINTS*2, 5120, False))]
        mesh = load_character_model(self.write(builder)).geometry.meshes[0]
        np.testing.assert_array_equal(mesh.attributes['NORMAL'], [[0, 0, 1]]*9)
        np.testing.assert_array_equal(mesh.attributes['TANGENT'], [[-1, 0, 0, -1]]*9)
        np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'], POINTS[:, :2]*100)
        np.testing.assert_array_equal(mesh.morphs['morph-0']['POSITION'], np.trunc(-POINTS*2))

    def test_shared_accessor_keeps_its_integer_use(self):
        builder = GltfBuilder();shared = attribute(builder, [[0, 0]]*9, 5121, False)
        primitive = dict(attributes=dict(POSITION=attribute(builder, POINTS*4, 5123, False), TEXCOORD_0=shared, TEXCOORD_1=shared),
                         indices=builder.accessor(TRIANGLES, 'SCALAR', 5123))
        document = read_gltf(self.write(scene(builder, primitive, QUANTIZATION)))
        from rig_gltf_compression import dequantize
        before = deepcopy(document.json['accessors']);self.assertTrue(dequantize(document))
        attributes = document.json['meshes'][0]['primitives'][0]['attributes']
        self.assertEqual(document.json['accessors'][:len(before)], before)
        self.assertEqual(attributes['TEXCOORD_0'], attributes['TEXCOORD_1']);self.assertNotEqual(attributes['TEXCOORD_0'], shared)
        self.assertEqual(document.accessor(attributes['POSITION']).dtype, np.float32)
        self.assertEqual(document.json['extensionsUsed']+document.json['extensionsRequired'], [])
        self.assertFalse(dequantize(document))

    def test_disallowed_quantized_forms_fail(self):
        for component, normalized in ((5121, True), (5122, False)):
            builder = self.quantized(POINTS*4, 5122, False)
            builder.json['meshes'][0]['primitives'][0]['attributes']['NORMAL'] = attribute(builder, [[0, 0, 1]]*9, component, normalized)
            self.fails('RIG_GLTF_QUANTIZATION', load_character_model, self.write(builder))

    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST') == '1', 'Enable HATCH_RIG_INTEROP_TEST=1 for independent optional validators.')
    def test_scene_import_reports_no_loss_and_asset_library_still_declines(self):
        from asset_library import AssetLibrary
        from asset_library_import import ImportPipeline
        from rig_interop import validate_gltf
        from scene3d_import import import_gltf
        path = self.write(self.quantized(POINTS*4, 5122, False));self.assertTrue(validate_gltf(path)['ok'])
        license_file = self.root/'license.txt';license_file.write_text('Test fixture')
        library = AssetLibrary(self.root/'library', create=True)
        result = import_gltf(path, library, asset_id='quantized', attribution='Test author', license_file=license_file)
        self.assertEqual(result.report['losses'], [])
        self.assertEqual(result.report['geometry']['triangles'], len(TRIANGLES))
        self.fails('ASSET_IMPORT_EXTENSION', ImportPipeline(library).probe, path)

    def test_declared_expansion_is_rejected_before_any_accessor_is_read(self):
        # No buffer view: a few JSON bytes declare an arbitrarily large zero array.
        builder = self.quantized(POINTS*4, 5122, False)
        accessor = builder.json['accessors'][builder.json['meshes'][0]['primitives'][0]['attributes']['POSITION']]
        del accessor['bufferView'];accessor['count'] = DEFAULT_LIMITS['vertices']+1
        path = self.write(builder)
        with patch('rig_gltf.GltfDocument.accessor', side_effect=AssertionError('expanded before admission')):
            self.fails('RIG_LIMIT_VERTICES', load_character_model, path)
            self.fails('RIG_LIMIT_VERTICES', import_mesh, path)
            path = self.write(self.quantized(POINTS*4, 5122, False))
            self.fails('RIG_LIMIT_TRIANGLES', load_character_model, path, limits={**DEFAULT_LIMITS, 'triangles': 7})
            self.fails('RIG_LIMIT_MEMORY', load_character_model, path, limits={**DEFAULT_LIMITS, 'memory_bytes': 300})


class CompressedTests(CompressionCase):
    def decoder(self, *steps, exit_code=0):
        """Authorize a recording stand-in that runs ``steps``, then writes the known decoded grid."""
        builder = GltfBuilder()
        scene(builder, dict(attributes=dict(POSITION=builder.accessor(POINTS, 'VEC3', bounds=True)),
                            indices=builder.accessor(TRIANGLES, 'SCALAR', 5123)))
        plain = self.write(builder, 'plain.glb');log = self.root/'decoder.log';tool = self.root/'gltf-transform'
        tool.write_text('\n'.join(['#!'+sys.executable, 'import shutil, sys',
            f'open({str(log)!r}, "a").write(repr(sys.argv[1:]) + "\\n")',
            *steps, f'shutil.copy({str(plain)!r}, sys.argv[3])' if not exit_code else 'sys.stderr.write("cannot decode")',
            f'sys.exit({exit_code})']))
        tool.chmod(0o755);os.environ['HATCH_GLTF_TRANSFORM'] = str(tool)
        return log

    def test_missing_decoder_reports_an_actionable_extension_error(self):
        path = self.write(draco())
        with patch('subprocess.run', side_effect=AssertionError('unauthorized process')), \
                patch.dict(os.environ, HATCH_BLENDER=sys.executable):
            for function in (load_character_model, import_mesh):
                report = self.fails('RIG_GLTF_EXTENSION', function, path)
                self.assertIn('HATCH_GLTF_TRANSFORM', report['message']);self.assertIn('Blender', report['message'])
                self.assertEqual(report['observed'], [DRACO])
            self.fails('RIG_GLTF_EXTENSION', read_gltf, path)

    @unittest.skipIf(os.name == 'nt', 'The stand-in decoder is a POSIX script.')
    def test_authorized_decoder_preserves_original_source_identity(self):
        log = self.decoder();path = self.write(draco(), 'packed.glb');original = path.read_bytes()
        with import_mesh(path) as snapshot:
            self.assertEqual(corners(snapshot.model.geometry), sorted(sorted(map(tuple, face)) for face in POINTS[TRIANGLES].tolist()))
            self.assertEqual(snapshot.source_records, [dict(path='packed.glb', bytes=len(original), sha256=sha256(path))])
            self.assertEqual((snapshot.root/'packed.glb').read_bytes(), original)
            report = snapshot.model.report
            self.assertEqual((report['source_sha256'], report['import_format']), (sha256(path), '.glb'))
            self.assertEqual(report['decoded'], dict(tool='glTF Transform', extensions=[DRACO], decoded_sha256=sha256(self.root/'plain.glb')))
            self.assertEqual(len(log.read_text().splitlines()), 1)
        self.assertEqual(path.read_bytes(), original)

    @unittest.skipIf(os.name == 'nt', 'The stand-in decoder is a POSIX script.')
    def test_decoder_failures_are_typed(self):
        path = self.write(draco());self.decoder(exit_code=3)
        self.assertIn('cannot decode', self.fails('RIG_GLTF_DECODER_FAILED', load_character_model, path)['observed'])
        self.decoder()
        copy = shutil.copyfile
        with patch('rig_gltf_compression.shutil.copyfile', side_effect=lambda source, target: (
                copy(source, target), target.write_bytes(target.read_bytes().replace(b'POSITION', b'POSITIOM')))):
            self.fails('RIG_SOURCE_CHANGED', load_character_model, path)
        os.environ['HATCH_GLTF_TRANSFORM'] = str(self.root/'absent')
        self.fails('RIG_GLTF_DECODER_MISSING', load_character_model, self.write(draco()))

    @unittest.skipIf(os.name == 'nt', 'The stand-in decoder is a POSIX script.')
    def test_decoder_sees_only_a_private_copy_under_a_generated_name(self):
        path = self.write(draco(), 'chair&calc&.gltf');value = json.loads(path.read_text())
        data = base64.b64decode(value['buffers'][0]['uri'].split(',', 1)[1])
        value['buffers'][0]['uri'] = 'source.gltf';(self.root/'source.gltf').write_bytes(data)
        path.write_text(json.dumps(value));original = path.read_bytes()
        # The tool damages everything beside its input; the caller's files must not notice.
        log = self.decoder('import pathlib', 'root = pathlib.Path(sys.argv[2]).parent',
                           'assert sorted(p.name for p in root.iterdir()) == ["_source.gltf", "source.gltf"]',
                           '[p.write_bytes(b"x") for p in root.iterdir()]')
        for load in (load_character_model, import_mesh):
            loaded = load(path)
            model = loaded if load is load_character_model else loaded.model
            self.assertEqual(len(model.geometry.meshes[0].triangles), len(TRIANGLES))
            self.assertEqual([item.name for item in model.source_files], ['chair&calc&.gltf', 'source.gltf'])
            self.assertEqual(model.report['source_sha256'], sha256(path))
            if load is import_mesh:loaded.close()
        self.assertEqual((path.read_bytes(), (self.root/'source.gltf').read_bytes()), (original, data))
        self.assertNotIn('&', log.read_text());self.assertNotIn(str(self.root), log.read_text())

    @unittest.skipIf(os.name == 'nt', 'The stand-in decoder is a POSIX script.')
    def test_a_dependency_changed_after_admission_is_checked_again(self):
        path = self.write(draco(), 'model.gltf');value = json.loads(path.read_text())
        data = base64.b64decode(value['buffers'][0]['uri'].split(',', 1)[1]);faces = data.index(b'\x08', 11)
        value['buffers'][0]['uri'] = 'model.bin';path.write_text(json.dumps(value));(self.root/'model.bin').write_bytes(data)
        log = self.decoder();copy = shutil.copyfile
        def swap(source, target):
            copy(source, target)
            if target.name == 'model.bin':target.write_bytes(data[:faces]+b'\xff\xff\xff\x7f'+data[faces+4:])
        with patch('rig_gltf_compression.shutil.copyfile', side_effect=swap):
            self.fails('RIG_GLTF_DRACO', load_character_model, path)
        self.assertFalse(log.exists())

    @unittest.skipIf(os.name == 'nt', 'The stand-in decoder is a POSIX script.')
    def test_output_that_is_still_compressed_fails_after_one_start(self):
        for required in (True, False):
            with self.subTest(required=required):
                builder = draco()
                if not required:del builder.json['extensionsRequired']
                path = self.write(builder);log = self.decoder('shutil.copy(sys.argv[2], sys.argv[3])', 'sys.exit(0)')
                self.fails('RIG_GLTF_EXTENSION', load_character_model, path)
                self.assertEqual(len(log.read_text().splitlines()), 1);log.unlink()

    @unittest.skipUnless(sys.platform == 'linux' and Path('/usr/bin/prlimit').is_file(), 'Needs Linux prlimit.')
    def test_decoder_memory_is_capped(self):
        path = self.write(draco());self.decoder('data = bytearray(3*1024**3)')
        self.assertIn('MemoryError', self.fails('RIG_GLTF_DECODER_FAILED', load_character_model, path)['observed'])

    def test_blender_only_expansion_is_refused_before_it_starts(self):
        instanced = draco();instanced.json['nodes'][0]['extensions'] = {'EXT_mesh_gpu_instancing': dict(attributes={})}
        long = draco();times = long.accessor([0, DEFAULT_LIMITS['duration']+1], 'SCALAR')
        long.json['animations'] = [dict(channels=[], samplers=[dict(input=times, output=times)])]
        with patch('subprocess.run', side_effect=AssertionError('Blender started before admission')):
            self.fails('RIG_GLTF_EXTENSION', load_character_model, self.write(instanced), blender=sys.executable)
            self.fails('RIG_LIMIT_DURATION', load_character_model, self.write(long), blender=sys.executable)

    def test_limits_and_lying_streams_stop_before_a_decoder_starts(self):
        os.environ['HATCH_GLTF_TRANSFORM'] = sys.executable
        cases = [('RIG_LIMIT_VERTICES', draco(vertices=DEFAULT_LIMITS['vertices']+1), None),
                 ('RIG_LIMIT_TRIANGLES', draco(elements=3*(DEFAULT_LIMITS['triangles']+1)), None),
                 ('RIG_LIMIT_VERTICES', draco(), dict(vertices=8)), ('RIG_LIMIT_TRIANGLES', draco(), dict(triangles=7))]
        for method, stream in STREAMS.items():
            faces = stream.index(b'\x08', 11)
            # Declares 2**28-1 faces while its accessors stay small.
            cases.append(('RIG_GLTF_DRACO', draco(stream=stream[:faces]+b'\xff\xff\xff\x7f'+stream[faces+1:]), None))
            cases.append(('RIG_GLTF_DRACO', draco(method, vertices=8), None))
            cases.append(('RIG_GLTF_DRACO', draco(stream=stream[:10]+b'\x80'+stream[11:]), None))
        cases += [('RIG_GLTF_DRACO', draco(stream=b'DRACO\x02\x02\x01\x00\x00\x00\x08'), None),
                  ('RIG_GLTF_DRACO', draco(stream=b'NOTDRACO'*4), None)]
        unused = draco();unused.json['meshes'].append(deepcopy(unused.json['meshes'][0]))
        cases.append(('RIG_LIMIT_VERTICES', unused, dict(vertices=17)))
        # Vertex, triangle and morph counts are each allowed; together they are not.
        morphs = draco(vertices=DEFAULT_LIMITS['vertices'])
        morphs.json['meshes'][0]['primitives'][0]['targets'] = [dict(POSITION=1)]*DEFAULT_LIMITS['morphs']
        cases += [('RIG_LIMIT_MEMORY', morphs, None), ('RIG_LIMIT_MEMORY', draco(), dict(memory_bytes=600))]
        # Decoders also expand optional meshopt views and accessors that nothing uses.
        optional = draco();optional.json['extensionsUsed'].append(MESHOPT)
        for length, code in ((16, 'RIG_GLTF_MESHOPT'), (2**32, 'RIG_LIMIT_MEMORY')):
            view = deepcopy(optional);view.json['bufferViews'].append(dict(buffer=0, byteLength=length, extensions={MESHOPT: dict(
                buffer=0, byteLength=16, byteStride=256, count=2**24, mode='ATTRIBUTES')}))
            cases.append((code, view, None))
        for count, code in ((2**28, 'RIG_GLTF_COUNT'), (DEFAULT_LIMITS['keyframes']*128, 'RIG_LIMIT_MEMORY')):
            spare = draco();spare.json['accessors'].append(dict(componentType=5126, count=count, type='MAT4'))
            cases.append((code, spare, None))
        with patch('subprocess.run', side_effect=AssertionError('decoder started before admission')):
            for index, (code, builder, limits) in enumerate(cases):
                with self.subTest(case=index):
                    path = self.write(builder)
                    self.fails(code, load_character_model, path, limits={**DEFAULT_LIMITS, **(limits or {})})
                    self.fails(code, import_mesh, path, limits=limits)

    def test_meshopt_declared_expansion_is_bounded(self):
        def packed(count, length):
            builder = GltfBuilder();stored = builder.view(bytes(16))
            builder.json['bufferViews'].append(dict(buffer=1, byteLength=length, byteStride=12, extensions={MESHOPT: dict(
                buffer=0, byteOffset=0, byteLength=16, byteStride=12, count=count, mode='ATTRIBUTES')}))
            builder.json['accessors'] = [dict(bufferView=stored+1, componentType=5126, count=9, type='VEC3')]
            scene(builder, dict(attributes=dict(POSITION=0)), MESHOPT);path = self.root/'packed.gltf';builder.write(path)
            value = json.loads(path.read_text())
            value['buffers'].append(dict(byteLength=length, extensions={MESHOPT: dict(fallback=True)}))
            path.write_text(json.dumps(value));return path
        self.assertEqual(self.fails('RIG_GLTF_EXTENSION', load_character_model, packed(9, 108), blender=sys.executable)['observed'], [MESHOPT])
        self.fails('RIG_GLTF_MESHOPT', load_character_model, packed(10, 108))
        self.fails('RIG_LIMIT_MEMORY', load_character_model, packed(9, 108), limits={**DEFAULT_LIMITS, 'memory_bytes': 300})

    def real(self, *, blender=None):
        for method in STREAMS:
            with self.subTest(method=method):
                path = self.write(draco(method), method+'.glb')
                with import_mesh(path, blender=blender) as snapshot:
                    self.assertEqual(corners(snapshot.model.geometry),
                                     sorted(sorted(map(tuple, face)) for face in POINTS[TRIANGLES].tolist()))
                    self.assertEqual(snapshot.source_records[0]['sha256'], sha256(path))
                    self.assertEqual(snapshot.model.report['source_sha256'], sha256(path))

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1', 'Enable HATCH_RIG_BLENDER_TEST=1 with HATCH_BLENDER.')
    def test_real_blender_decodes_draco(self):self.real(blender=os.environ['HATCH_BLENDER'])

    @unittest.skipUnless(os.environ.get('HATCH_GLTF_TRANSFORM_TEST'), 'Set HATCH_GLTF_TRANSFORM_TEST to a real glTF Transform CLI.')
    def test_real_gltf_transform_decodes_draco(self):
        os.environ['HATCH_GLTF_TRANSFORM'] = os.environ['HATCH_GLTF_TRANSFORM_TEST'];self.real()


if __name__ == '__main__':unittest.main()
