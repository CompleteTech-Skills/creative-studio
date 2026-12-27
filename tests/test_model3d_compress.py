"""Offline compression gate tests with real GLBs and a local fake CLI."""
from contextlib import chdir
import io
import json
import os
import struct
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError, sha256
from rig_gltf import export_geometry
from rig_models import Geometry, Mesh, TextureImage
import model3d_compress
from model3d_compress import compress_glb


def validate_snapshot(path, *, timeout):
    return {'ok': True, 'asset_sha256': sha256(path)}


def make_glb(path, delta=0., triangles=((0, 1, 2),)):
    positions = np.array([[0., 0., 0.], [1. + delta, 0., 0.], [0., 1., 0.]])
    export_geometry(Geometry([Mesh('part', positions, np.array(triangles))], [{}]), path)


def edit_glb(path, edit):
    raw = path.read_bytes()
    length = struct.unpack_from('<I', raw, 12)[0]
    doc = json.loads(raw[20:20+length])
    edit(doc)
    payload = json.dumps(doc).encode()
    payload += b' ' * (-len(payload) % 4)
    tail = raw[20+length:]
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(payload) + len(tail)) +
                     struct.pack('<II', len(payload), 0x4e4f534a) + payload + tail)


def make_morph_glb(path, weight):
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    delta = np.array([[0., 0., .1], [0., 0., 0.], [0., 0., 0.]])
    mesh = Mesh('part', positions, np.array([[0, 1, 2]]),
                morphs={'move': {'POSITION': delta}}, morph_defaults={'move': weight})
    export_geometry(Geometry([mesh], [{}]), path)


@unittest.skipIf(os.name == 'nt', 'Executable script fixture requires POSIX')
class CompressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.glb'
        self.output = self.root / 'fixture.glb'
        make_glb(self.source)
        make_glb(self.output)
        self.tool = self.root / 'gltf-transform'
        self.tool.write_text('#!' + sys.executable + '\n'
            'import os, shutil, sys, time\n'
            'from pathlib import Path\n'
            'Path(os.environ["FAKE_LOG"]).write_text("\\n".join(sys.argv[1:]))\n'
            'mode = os.environ.get("FAKE_MODE", "copy")\n'
            'if mode == "sleep": time.sleep(3)\n'
            'if mode == "fail": sys.exit(7)\n'
            'if mode == "copy": shutil.copyfile(os.environ["FAKE_OUTPUT"], sys.argv[3])\n')
        self.tool.chmod(0o755)
        self.env = patch.dict(os.environ, {'FAKE_LOG': str(self.root/'args'), 'FAKE_OUTPUT': str(self.output), 'FAKE_MODE': 'copy'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.which = patch('model3d_compress.shutil.which', return_value=str(self.tool))
        self.which_mock = self.which.start(); self.addCleanup(self.which.stop)
        self.validation = patch('model3d_compress.validate_gltf', side_effect=validate_snapshot)
        self.validation_mock = self.validation.start(); self.addCleanup(self.validation.stop)

    def assert_code(self, code, **kwargs):
        with self.assertRaises(RigError) as error:
            compress_glb(self.source, **kwargs)
        self.assertEqual(error.exception.report['code'], code)

    def test_profiles_fixed_arguments_and_success(self):
        for profile in ('quantize', 'meshopt', 'draco'):
            with self.subTest(profile=profile):
                data, report = compress_glb(self.source, profile=profile)
                self.assertEqual(data, self.output.read_bytes())
                self.assertEqual(report['max_vertex_error_m'], 0.)
                args = (self.root/'args').read_text().splitlines()
                self.assertEqual(args[0], profile)
                self.assertEqual(len(args), 3)
                self.assertNotEqual(Path(args[1]), self.source)
                self.assertEqual(Path(args[1]).parent, Path(args[2]).parent)
                self.assertFalse(Path(args[2]).exists())

    def test_relative_path_tool_runs_in_isolated_directory(self):
        self.which.stop()
        with chdir(self.root), patch.dict(os.environ, PATH="."):
            data, _ = compress_glb(self.source)
        self.assertEqual(data, self.output.read_bytes())

    def test_missing_tool_and_invalid_profile(self):
        self.which_mock.return_value = None
        self.assert_code('MODEL3D_COMPRESS_TOOL_MISSING')
        self.assert_code('MODEL3D_COMPRESS_PROFILE', profile='--help')

    def test_timeout_failure_and_missing_output(self):
        for mode, code in [('sleep', 'MODEL3D_COMPRESS_TIMEOUT'), ('fail', 'MODEL3D_COMPRESS_FAILED'),
                           ('missing', 'MODEL3D_COMPRESS_OUTPUT')]:
            with self.subTest(mode=mode), patch.dict(os.environ, FAKE_MODE=mode):
                self.assert_code(code, timeout=.1 if mode == 'sleep' else 5)

    def test_validation_and_tolerance_gate(self):
        self.validation_mock.side_effect = [{'ok': False, 'asset_sha256': sha256(self.output)}]
        self.assert_code('MODEL3D_COMPRESS_VALIDATION')
        self.validation_mock.side_effect = validate_snapshot
        make_glb(self.output, delta=.01)
        self.assert_code('MODEL3D_COMPRESS_TOLERANCE')
        _, report = compress_glb(self.source, tolerance_m=.02)
        self.assertGreater(report['max_vertex_error_m'], .009)

    def test_tool_output_replaced_before_validation(self):
        make_glb(self.output, delta=.01)

        def replace_output(path, *, timeout):
            output = Path((self.root/'args').read_text().splitlines()[2])
            replacement = output.with_suffix('.new')
            replacement.write_bytes(self.source.read_bytes())
            replacement.replace(output)
            return validate_snapshot(path, timeout=timeout)

        self.validation_mock.side_effect = replace_output
        self.assert_code('MODEL3D_COMPRESS_TOLERANCE')
        snapshot = self.validation_mock.call_args.args[0]
        self.assertNotEqual(snapshot.parent, Path((self.root/'args').read_text().splitlines()[2]).parent)
        self.assertFalse(snapshot.exists())

    def test_validation_requires_matching_digest(self):
        for report in ({'ok': True}, {'ok': True, 'asset_sha256': '0' * 64}):
            with self.subTest(report=report):
                self.validation_mock.side_effect = [report]
                self.assert_code('MODEL3D_COMPRESS_VALIDATION')

    def test_preflight_and_import_require_matching_digests(self):
        for name in ('read_gltf', 'load_character_model'):
            real = getattr(model3d_compress, name)
            for side in ('input', 'output'):
                def wrong_digest(path, *args, **kwargs):
                    result = real(path, *args, **kwargs)
                    if (path.name == 'input.glb') == (side == 'input'):
                        if name == 'read_gltf':
                            result.source_sha256 = '0' * 64
                        else:
                            result.report['source_sha256'] = '0' * 64
                    return result

                with self.subTest(name=name, side=side), patch.object(
                        model3d_compress, name, side_effect=wrong_digest):
                    self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_unverifiable_correspondence_rejected(self):
        make_glb(self.output, triangles=((0, 2, 1),))
        self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_codec_fallback_is_not_mistaken_for_decoded_geometry(self):
        import json, struct
        raw = self.output.read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        doc = json.loads(raw[20:20+length])
        doc['meshes'][0]['primitives'][0]['extensions'] = {'KHR_draco_mesh_compression': {}}
        payload = json.dumps(doc).encode(); payload += b' ' * (-len(payload) % 4)
        tail = raw[20+length:]
        self.output.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(payload) + len(tail)) +
                                struct.pack('<II', len(payload), 0x4e4f534a) + payload + tail)
        self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_optional_meshopt_fallback_rejected_on_both_sides(self):
        for codec in ('EXT_meshopt_compression', 'KHR_meshopt_compression'):
            for side in ('source', 'output'):
                with self.subTest(codec=codec, side=side):
                    make_glb(self.source)
                    make_glb(self.output)
                    def add_codec(doc):
                        view = doc['bufferViews'][0]
                        view['extensions'] = {codec: {
                            'buffer': view['buffer'], 'byteOffset': view.get('byteOffset', 0),
                            'byteLength': view['byteLength'], 'byteStride': 12,
                            'count': 3, 'mode': 'ATTRIBUTES'}}
                        doc['extensionsUsed'] = [codec]
                    edit_glb(getattr(self, side), add_codec)
                    self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_morph_default_weight_change_rejected_on_both_sides(self):
        make_morph_glb(self.source, 1.)
        make_morph_glb(self.output, 0.)
        self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')
        make_glb(self.source)
        self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')
        make_glb(self.output)
        make_morph_glb(self.source, 1.)
        self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_extra_scene_or_unreachable_mesh_rejected_on_both_sides(self):
        def add_mesh(doc, extra_scene):
            doc['meshes'].append(doc['meshes'][0].copy())
            doc['nodes'].append({'mesh': 1})
            if extra_scene:
                doc['scenes'].append({'nodes': [len(doc['nodes']) - 1]})
        for extra_scene in (True, False):
            for side in ('source', 'output'):
                with self.subTest(extra_scene=extra_scene, side=side):
                    make_glb(self.source)
                    make_glb(self.output)
                    edit_glb(getattr(self, side), lambda doc: add_mesh(doc, extra_scene))
                    self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_optional_gpu_instances_rejected_on_both_sides(self):
        def add_instances(doc):
            node = next(node for node in doc['nodes'] if 'mesh' in node)
            position = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
            node['extensions'] = {'EXT_mesh_gpu_instancing': {'attributes': {'TRANSLATION': position}}}
            doc['extensionsUsed'] = ['EXT_mesh_gpu_instancing']
        for side in ('source', 'output'):
            with self.subTest(side=side):
                make_glb(self.source)
                make_glb(self.output)
                edit_glb(getattr(self, side), add_instances)
                self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')

    def test_shared_mesh_preflight_before_import_on_both_sides(self):
        def add_instances(doc):
            mesh_node = next(node for node in doc['nodes'] if 'mesh' in node)
            for _ in range(4):
                doc['nodes'].append({'mesh': mesh_node['mesh']})
                doc['scenes'][0]['nodes'].append(len(doc['nodes']) - 1)
        limits = {**model3d_compress.DEFAULT_LIMITS, 'vertices': 12}
        for side, calls in (('source', 0), ('output', 1)):
            with self.subTest(side=side):
                make_glb(self.source)
                make_glb(self.output)
                edit_glb(getattr(self, side), add_instances)
                with patch.object(model3d_compress, 'DEFAULT_LIMITS', limits), \
                     patch.object(model3d_compress, 'load_character_model', wraps=model3d_compress.load_character_model) as load:
                    self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')
                    self.assertEqual(load.call_count, calls)

    def test_shared_image_view_budget_before_each_import(self):
        from PIL import Image

        png = io.BytesIO()
        Image.new('RGB', (1, 1)).save(png, format='PNG')
        image = TextureImage('pixel', 'image/png', png.getvalue())
        mesh = Mesh('part', np.eye(3), np.array([[0, 1, 2]]))
        export_geometry(Geometry([mesh], [{}], [image]), self.source)
        edit_glb(self.source, lambda doc: doc['images'].extend([doc['images'][0]] * 3))
        self.output.write_bytes(self.source.read_bytes())

        limits = model3d_compress.DEFAULT_LIMITS
        document = model3d_compress.read_gltf(self.source, limits)
        preflight = model3d_compress.preflight_gltf(
            document, encoded_bytes=self.source.stat().st_size, limits=limits)
        per_model = preflight['estimated_memory_bytes'] + 4 * len(image.data)
        for side, calls in (('source', 0), ('output', 1)):
            budget = {**limits, 'memory_bytes': (calls + 1) * per_model - 1}
            with self.subTest(side=side), patch.object(model3d_compress, 'DEFAULT_LIMITS', budget), \
                 patch.object(model3d_compress, 'load_character_model', wraps=model3d_compress.load_character_model) as load:
                self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')
                self.assertEqual(load.call_count, calls)
                self.assertEqual(self.validation_mock.call_count, calls)

    def test_output_preflight_reserves_original_geometry(self):
        real_preflight = model3d_compress.preflight_gltf
        def preflight(document, *, encoded_bytes, limits):
            result = real_preflight(document, encoded_bytes=encoded_bytes, limits=limits)
            if preflight.calls == 0:
                result['estimated_memory_bytes'] = limits['memory_bytes'] - 1
            preflight.calls += 1
            return result
        preflight.calls = 0
        with patch.object(model3d_compress, 'preflight_gltf', side_effect=preflight), \
             patch.object(model3d_compress, 'load_character_model', wraps=model3d_compress.load_character_model) as load:
            self.assert_code('MODEL3D_COMPRESS_CORRESPONDENCE')
            self.assertEqual(load.call_count, 1)

    def test_invalid_parameters_rejected(self):
        for kwargs in ({'timeout': 0}, {'timeout': 121}, {'tolerance_m': float('nan')},
                       {'tolerance_m': True}):
            with self.subTest(kwargs=kwargs):
                self.assert_code('MODEL3D_COMPRESS_PARAMETER', **kwargs)

    def test_non_glb_and_external_resources_rejected(self):
        import json, struct
        doc = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': 4, 'uri': 'outside.bin'}]}
        payload = json.dumps(doc).encode(); payload += b' ' * (-len(payload) % 4)
        self.source.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(payload)) +
                                struct.pack('<II', len(payload), 0x4e4f534a) + payload)
        self.assert_code('MODEL3D_COMPRESS_INPUT')
        self.source.write_bytes(b'not glb')
        self.assert_code('MODEL3D_COMPRESS_INPUT')


if __name__ == '__main__':
    unittest.main()
