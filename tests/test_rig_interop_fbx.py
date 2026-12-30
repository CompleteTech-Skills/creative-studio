"""Offline contracts for the bounded FBX-to-GLB bridge."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_errors import RigError
from rig_gltf import export_geometry
from rig_import import load_character_model
from rig_test_helpers import fixture
import interop_fbx
from interop_fbx import convert_fbx


@unittest.skipUnless(sys.platform.startswith('linux') and os.access('/usr/bin/prlimit', os.X_OK),
                     'conversion limits require Linux prlimit')
class FbxInteropTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.fbx'
        self.source_bytes = b'FBX fixture bytes\x00with binary content'
        self.source.write_bytes(self.source_bytes)
        self.template = self.root / 'template.glb'
        export_geometry(fixture(self.root).geometry, self.template)
        self.helper = self.root / 'fake_blender.py'
        self.observed = self.root / 'snapshot.bin'
        self.calls = []
        self.write_helper()

    def test_live_round_trip_uses_the_shared_blender_switch(self):
        code = ("import test_rig_interop_fbx as m; "
                "print(getattr(m.FbxInteropLiveTests, '__unittest_skip__', False))")
        for enabled in ('0', '1'):
            with self.subTest(enabled=enabled):
                env = dict(os.environ, HATCH_RIG_BLENDER_TEST=enabled)
                env.pop('HATCH_RIG_FBX_BLENDER_TEST', None)
                result = subprocess.run([sys.executable, '-c', code], cwd=ROOT / 'tests',
                                        env=env, check=True, capture_output=True, text=True)
                self.assertEqual(result.stdout.strip(), str(enabled != '1'))

    def write_helper(self, *, fail=False, delay=0, vertex_count=4):
        """A subprocess stand-in for Blender that consumes the worker CLI."""
        body = f'''import json
from pathlib import Path
import shutil
import sys
import time
args = sys.argv[sys.argv.index("--") + 1:]
opts = dict(zip(args[::2], args[1::2]))
source = Path(opts["--input"])
output = Path(opts["--output"])
report = Path(opts["--report"])
Path({str(self.observed)!r}).write_bytes(source.read_bytes())
time.sleep({delay!r})
output.write_bytes(b"partial conversion")
if {fail!r}:
    raise SystemExit(7)
shutil.copyfile({str(self.template)!r}, output)
report.write_text(json.dumps({{"vertex_count": {vertex_count!r}, "observed": {{"mesh_count": 1}}}}))
'''
        self.helper.write_text(body, encoding='utf-8')

    def run_helper(self, command, **kwargs):
        """Run the fake worker with Python while recording the Blender invocation."""
        self.calls.append((command, kwargs.copy()))
        return subprocess.run([*command[:4], sys.executable, str(self.helper), *command[5:]], **kwargs)

    def test_changed_source_is_rejected_before_conversion(self):
        original = interop_fbx.open_payload
        from contextlib import contextmanager

        @contextmanager
        def changing(*args, **kwargs):
            with original(*args, **kwargs) as (stream, info):
                yield stream, info
                self.source.write_bytes(b'changed while reading')

        with mock.patch.object(interop_fbx, 'open_payload', changing):
            with self.assertRaises(RigError) as caught:
                convert_fbx(self.source, self.root / 'changed.glb', blender=sys.executable, runner=self.run_helper)
        self.assertEqual(caught.exception.report['code'], 'RIG_PAYLOAD_CHANGED')
        self.assertFalse(self.calls)

    def test_replaced_source_is_rejected_before_conversion(self):
        original = interop_fbx.open_payload
        from contextlib import contextmanager

        @contextmanager
        def changing(*args, **kwargs):
            with original(*args, **kwargs) as (stream, info):
                yield stream, info
                self.source.unlink()
                self.source.symlink_to(self.template)

        with mock.patch.object(interop_fbx, 'open_payload', changing):
            with self.assertRaises(RigError):
                convert_fbx(self.source, self.root / 'redirected.glb', blender=sys.executable, runner=self.run_helper)
        self.assertFalse(self.calls)

    def test_unavailable_limits_fail_before_starting_blender(self):
        with mock.patch.object(interop_fbx.sys, 'platform', 'win32'):
            with self.assertRaises(RigError) as caught:
                convert_fbx(self.source, self.root / 'unlimited.glb', blender=sys.executable, runner=self.run_helper)
        self.assertEqual(caught.exception.report['code'], 'INTEROP_LIMIT_UNAVAILABLE')
        self.assertFalse(self.calls)

    def test_import_memory_and_output_are_limited(self):
        for body in ("x = bytearray(256 * 1024 * 1024)",
                     "open(opts['--output'], 'wb').write(b'x' * (2 * 1024 * 1024))"):
            with self.subTest(body=body):
                self.helper.write_text('import sys\nfrom pathlib import Path\n'
                    'args = sys.argv[sys.argv.index("--") + 1:]\n'
                    'opts = dict(zip(args[::2], args[1::2]))\n' + body + '\n')
                output = self.root / 'limited.glb'
                with mock.patch.object(interop_fbx, 'MAX_CONVERSION_MEMORY', 128 * 1024**2), \
                     mock.patch.object(interop_fbx, 'MAX_CONVERSION_FILE', 1024**2):
                    with self.assertRaises(RigError) as caught:
                        convert_fbx(self.source, output, blender=sys.executable, runner=self.run_helper)
                self.assertEqual(caught.exception.report['code'], 'INTEROP_CONVERSION')
                self.assertFalse(output.exists())

    def test_snapshot_is_byte_exact_and_report_has_digest(self):
        output = self.root / 'converted.glb'
        result = convert_fbx(self.source, output, blender=sys.executable, runner=self.run_helper)
        self.assertEqual(len(self.calls), 1)
        command, options = self.calls[0]
        self.assertEqual(Path(command[4]).resolve(), Path(sys.executable).resolve())
        self.assertEqual(command[5:11], ['--background', '--factory-startup', '--disable-autoexec',
                                         '--python-exit-code', '1', '--python'])
        self.assertEqual(Path(command[11]).name, 'interop_fbx_worker.py')
        self.assertEqual(command[12], '--')
        self.assertEqual(options['timeout'], 120)
        self.assertEqual(options['stdout'], subprocess.DEVNULL)
        self.assertEqual(options['stderr'], subprocess.DEVNULL)
        self.assertEqual(self.observed.read_bytes(), self.source_bytes)
        self.assertEqual(result['source_bytes'], len(self.source_bytes))
        self.assertEqual(result['source_sha256'], hashlib.sha256(self.source_bytes).hexdigest())
        self.assertEqual(result['source_snapshot'], self.source_bytes)
        self.assertEqual(result['vertex_count'], 4)
        self.assertTrue(output.is_file())
        self.assertIsNotNone(load_character_model(output))
        self.assertIn('loss_report', result)

    def test_input_byte_bound_is_checked_before_starting_blender(self):
        with self.assertRaises(RigError):
            convert_fbx(self.source, self.root / 'too-large.glb',
                        blender=sys.executable, runner=self.run_helper,
                        max_input_bytes=len(self.source_bytes) - 1)
        self.assertFalse(self.observed.exists())

    def test_vertex_bound_rejects_report_and_does_not_publish_output(self):
        output = self.root / 'too-many.glb'
        with self.assertRaises(RigError) as caught:
            convert_fbx(self.source, output, blender=sys.executable, runner=self.run_helper, max_vertices=3)
        self.assertEqual(caught.exception.report['code'], 'INTEROP_VERTEX_LIMIT')
        self.assertFalse(output.exists())

    def test_unsafe_or_nonfresh_destinations_are_rejected(self):
        with self.assertRaises(RigError):
            convert_fbx(self.source, self.source, blender=sys.executable, runner=self.run_helper)
        existing = self.root / 'existing.glb'
        existing.write_bytes(b'keep me')
        with self.assertRaises(RigError):
            convert_fbx(self.source, existing, blender=sys.executable, runner=self.run_helper)
        self.assertEqual(existing.read_bytes(), b'keep me')

    def test_symlink_input_and_output_are_rejected(self):
        linked_input = self.root / 'linked.fbx'
        linked_output = self.root / 'linked-output.glb'
        try:
            linked_input.symlink_to(self.source)
            linked_output.symlink_to(self.root / 'not-created.glb')
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f'symlinks unavailable: {type(exc).__name__}')
        with self.assertRaises(RigError):
            convert_fbx(linked_input, self.root / 'symlink-input.glb', blender=sys.executable, runner=self.run_helper)
        with self.assertRaises(RigError):
            convert_fbx(self.source, linked_output, blender=sys.executable, runner=self.run_helper)
        self.assertFalse((self.root / 'not-created.glb').exists())

    def test_actual_glb_vertices_are_bounded_even_if_worker_underreports(self):
        # The worker claims one vertex, while the independently decoded GLB
        # contains the fixture geometry. A report cannot bypass the API limit.
        self.write_helper(vertex_count=1)
        with self.assertRaises(RigError) as caught:
            convert_fbx(self.source, self.root / 'actual-over-limit.glb',
                        blender=sys.executable, runner=self.run_helper, max_vertices=3)
        self.assertIn('VERTEX', caught.exception.report['code'])
        self.assertFalse((self.root / 'actual-over-limit.glb').exists())

    def test_timeout_is_reported_and_no_output_is_published(self):
        self.write_helper(delay=1)
        output = self.root / 'timeout.glb'
        with self.assertRaises(RigError) as caught:
            convert_fbx(self.source, output, blender=sys.executable, runner=self.run_helper, timeout=0.05)
        self.assertIn('TIMEOUT', caught.exception.report['code'])
        self.assertEqual(self.calls[0][1]['timeout'], 0.05)
        self.assertFalse(output.exists())

    def test_missing_blender_has_stable_error_code(self):
        with self.assertRaises(RigError) as caught:
            convert_fbx(self.source, self.root / 'missing.glb', blender='no-such-blender-executable')
        self.assertEqual(caught.exception.report['code'], 'INTEROP_BLENDER_MISSING')

    def test_failed_conversion_cleans_partial_stage_and_keeps_destination_absent(self):
        self.write_helper(fail=True)
        output = self.root / 'failed.glb'
        with self.assertRaises(RigError) as caught:
            convert_fbx(self.source, output, blender=sys.executable, runner=self.run_helper)
        self.assertEqual(caught.exception.report['code'], 'INTEROP_CONVERSION')
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.failed.glb*')), [])


@unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST') == '1' and sys.platform.startswith('linux') and os.access('/usr/bin/prlimit', os.X_OK),
                     'set HATCH_RIG_BLENDER_TEST=1 to run the live Blender round trip')
class FbxInteropLiveTests(unittest.TestCase):
    def test_external_texture_is_rejected_before_publication(self):
        blender = os.environ.get('HATCH_BLENDER', 'blender')
        if not __import__('shutil').which(blender):
            self.skipTest('Blender executable is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input').mkdir()
            source = root / 'input' / 'textured.fbx'
            output = root / 'converted.glb'
            texture = root / 'external.png'
            create = root / 'create_textured.py'
            create.write_text('''import bpy, sys
source, texture = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
image = bpy.data.images.new("external", width=2, height=2)
image.filepath_raw = texture
image.file_format = "PNG"
image.save()
bpy.data.images.remove(image)
image = bpy.data.images.load(texture)
material = bpy.data.materials.new("textured")
material.use_nodes = True
nodes = material.node_tree.nodes
tex = nodes.new("ShaderNodeTexImage")
tex.image = image
material.node_tree.links.new(tex.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
bpy.context.object.data.materials.append(material)
bpy.ops.export_scene.fbx(filepath=source, path_mode="RELATIVE")
''', encoding='utf-8')
            subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                            '--python-exit-code', '1', '--python', str(create), '--',
                            str(source), str(texture)], check=True, timeout=120, capture_output=True)
            # Verify Blender resolves the reference from a staged copy, not merely
            # that conversion fails for some unrelated reason.
            stage = root / 'stage'
            stage.mkdir()
            snapshot = stage / 'snapshot.fbx'
            snapshot.write_bytes(source.read_bytes())
            probe = root / 'probe_texture.py'
            probe.write_text('''import bpy, sys
from pathlib import Path
source, texture = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=source)
assert any(image.source == "FILE" and not image.packed_file and
           Path(bpy.path.abspath(image.filepath)).resolve() == Path(texture).resolve()
           for image in bpy.data.images)
''', encoding='utf-8')
            subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                            '--python-exit-code', '1', '--python', str(probe), '--',
                            str(snapshot), str(texture)], check=True, timeout=120, capture_output=True)
            with self.assertRaises(RigError) as caught:
                convert_fbx(source, output, blender=blender)
            self.assertEqual(caught.exception.report['code'], 'INTEROP_CONVERSION')
            self.assertFalse(output.exists())

    def test_blender_round_trip_fixture(self):
        blender = os.environ.get('HATCH_BLENDER', 'blender')
        if not __import__('shutil').which(blender):
            self.skipTest('Blender executable is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'fixture.fbx'
            output = root / 'roundtrip.glb'
            # The live fixture is created by Blender itself, so this check
            # exercises both FBX export/import and the public bridge.
            create = root / 'create_fixture.py'
            create.write_text('''import bpy\nfrom pathlib import Path\nbpy.ops.object.select_all(action="SELECT")\nbpy.ops.object.delete(use_global=False)\nbpy.ops.mesh.primitive_cube_add()\nbpy.ops.export_scene.fbx(filepath=r"''' + str(source) + '''")\n''', encoding='utf-8')
            subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                            '--python', str(create)], check=True, timeout=120,
                           capture_output=True)
            result = convert_fbx(source, output, blender=blender)
            self.assertGreater(result['vertex_count'], 0)
            self.assertIsNotNone(load_character_model(output))


if __name__ == '__main__':
    unittest.main()
