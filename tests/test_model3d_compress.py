"""Offline compression gate tests with real GLBs and a local fake CLI."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError
from rig_gltf import export_geometry
from rig_models import Geometry, Mesh
from model3d_compress import compress_glb


def make_glb(path, delta=0., triangles=((0, 1, 2),)):
    positions = np.array([[0., 0., 0.], [1. + delta, 0., 0.], [0., 1., 0.]])
    export_geometry(Geometry([Mesh('part', positions, np.array(triangles))], [{}]), path)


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
        self.validation = patch('model3d_compress.validate_gltf', return_value={'ok': True})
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
        self.validation_mock.return_value = {'ok': False}
        self.assert_code('MODEL3D_COMPRESS_VALIDATION')
        self.validation_mock.return_value = {'ok': True}
        make_glb(self.output, delta=.01)
        self.assert_code('MODEL3D_COMPRESS_TOLERANCE')
        _, report = compress_glb(self.source, tolerance_m=.02)
        self.assertGreater(report['max_vertex_error_m'], .009)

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
