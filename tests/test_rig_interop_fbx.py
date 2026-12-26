"""FBX import bridge: bounds and process handling offline, one real round trip in Blender."""
from collections import namedtuple
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import ModuleType
import unittest
from unittest.mock import patch
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import interop_fbx
from interop_fbx import MAGIC, PRLIMIT, _features, import_fbx, main
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_import import load_character_model

GLB = ROOT / 'examples/rig-3d/robotic/exports/character.glb'
FBX = MAGIC + (7400).to_bytes(4, 'little') + b'\0' * 64
REPORT = dict(ok=True, fbx_version=7400, blender='4.5.3 LTS', build='67807e1800cc', source={}, clips=[], losses={},
              meshes=0, triangles=0, bones=0, skins=0, morphs=0, embedded_images=[], fps=24.0)
BLENDER = os.environ.get('HATCH_BLENDER')
BOUNDED = sys.platform == 'linux' and PRLIMIT.is_file()
Element = namedtuple('Element', 'id props props_type elems')


def element(name, *props, children=()):
    return Element(name, list(props), b'', list(children))


class FbxCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        # Every private folder of the importer lands here, so leftovers are visible.
        self.private = self.root / 'private'
        self.private.mkdir()
        patcher = patch.object(tempfile, 'tempdir', str(self.private))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.source = self.root / 'hero.fbx'
        self.source.write_bytes(FBX)
        self.output = self.root / 'output'

    def rejects(self, code, source=None, destination=None, **options):
        before = sorted(os.listdir(self.root))
        with self.assertRaises(RigError) as raised:
            import_fbx(source or self.source, destination or self.output, **options)
        self.assertEqual(raised.exception.report['code'], code, raised.exception.report)
        self.assertEqual(sorted(os.listdir(self.root)), before, 'a failed import published something')
        self.assertEqual(os.listdir(self.private), [], 'a failed import left private files')
        return raised.exception.report

    def blender(self, body):
        """Write a stand-in program that runs in the worker's folder with its arguments."""
        program = self.root / 'fake-blender'
        program.write_text(f'#!{sys.executable}\nimport json, os, shutil, sys, time\nREPORT = {REPORT!r}\n'
                           f"def report(**changes):\n"
                           f"    open('report.json', 'w').write(json.dumps(dict(REPORT, **changes)))\n{body}\n")
        program.chmod(0o755)
        return str(program)


class AdmissionTests(FbxCase):
    def test_missing_blender_has_its_own_code_and_a_correction(self):
        with patch.dict(os.environ, {'PATH': str(self.root)}):
            os.environ.pop('HATCH_BLENDER', None)
            report = self.rejects('INTEROP_BLENDER_MISSING')
            self.assertIn('HATCH_BLENDER', report['correction'])
            os.environ['HATCH_BLENDER'] = str(self.root)  # A folder is not the program file.
            self.rejects('INTEROP_BLENDER_MISSING')

    def test_source_bounds_and_format_are_checked_before_blender_is_needed(self):
        cases = [(b'; FBX 7.4.0 project file\n', 'INTEROP_FBX_FORMAT'), (b'', 'INTEROP_FBX_FORMAT'),
                 (MAGIC + b'\xe8', 'INTEROP_FBX_FORMAT'),
                 (MAGIC + (6100).to_bytes(4, 'little') + b'\0' * 32, 'INTEROP_FBX_VERSION')]
        with patch.object(interop_fbx, '_blender', side_effect=AssertionError('Blender was looked up')):
            for payload, code in cases:
                with self.subTest(payload=payload[:30]):
                    self.source.write_bytes(payload)
                    self.rejects(code)
            self.source.write_bytes(FBX)
            for limits in (dict(source_bytes=len(FBX) - 1), dict(dependency_bytes=len(FBX) - 1)):
                self.rejects('RIG_LIMIT_SOURCE', limits=limits)
            for limits in (dict(timeout_seconds=0), dict(vertices=-1), dict(unknown=1), dict(triangles=True), []):
                with self.subTest(limits=limits):
                    self.rejects('RIG_LIMITS', limits=limits)

    def test_unsafe_sources_are_refused(self):
        other = self.root / 'hero.glb'
        other.write_bytes(FBX)
        link, folder = self.root / 'link.fbx', self.root / 'folder.fbx'
        link.symlink_to(self.source)
        folder.mkdir()
        with patch.object(interop_fbx, '_blender', side_effect=AssertionError('Blender was looked up')):
            self.rejects('INTEROP_FORMAT', other)
            self.rejects('RIG_SYMLINK', link)
            self.rejects('RIG_MISSING_ASSET', folder)
            self.rejects('RIG_MISSING_ASSET', self.root / 'absent.fbx')
            self.rejects('RIG_SOURCE', self.root / 'absent' / 'hero.fbx')
            self.rejects('RIG_PATH', self.root / 'con.fbx')

    def test_a_fifo_is_refused_without_waiting_for_a_writer(self):
        pipe = self.root / 'pipe.fbx'
        os.mkfifo(pipe)
        self.rejects('RIG_MISSING_ASSET', pipe)

    def test_destination_is_never_replaced(self):
        occupied = self.root / 'occupied'
        occupied.mkdir()
        dangling = self.root / 'dangling'
        dangling.symlink_to(self.root / 'nowhere')
        for destination in (occupied, dangling, self.source, self.root / 'absent' / 'output'):
            with self.subTest(destination=destination.name):
                self.rejects('INTEROP_DESTINATION', destination=destination)

    def test_unbounded_platforms_are_refused(self):
        program = self.blender('raise SystemExit("started")')
        with patch.object(interop_fbx, 'PRLIMIT', self.root / 'absent'):
            self.rejects('INTEROP_PLATFORM', blender=program)

    def test_command_line_prints_one_json_error(self):
        for arguments, code in (([], 'INTEROP_BLENDER_MISSING'), (['--timeout', '-1'], 'RIG_LIMITS')):
            errors = io.StringIO()
            with patch('sys.stderr', errors), patch.dict(os.environ, {'HATCH_BLENDER': str(self.root / 'absent')}):
                status = main([str(self.source), '--destination', str(self.output), *arguments])
            self.assertEqual(status, 2)
            result = json.loads(errors.getvalue())
            self.assertEqual((result['ok'], result['error']['code']), (False, code))


@unittest.skipUnless(BOUNDED, 'Requires Linux with prlimit')
class ProcessTests(FbxCase):
    def test_success_publishes_the_exact_source_the_glb_and_the_report(self):
        program = self.blender(f"""
shutil.copyfile({str(GLB)!r}, 'model.glb')
json.dump(dict(arguments=sys.argv[1:], environment=dict(os.environ)), open({str(self.root / 'seen.json')!r}, 'w'))
report(source={{'camera': 2}})""")
        with patch.dict(os.environ, {'STUDIO_SECRET': 'x'}):
            result = import_fbx(self.source, self.output, blender=program)
        self.assertEqual(sorted(os.listdir(self.output)), ['loss-report.json', 'model.glb', 'source.fbx'])
        self.assertEqual((self.output / 'source.fbx').read_bytes(), FBX)
        self.assertEqual((self.output / 'model.glb').read_bytes(), GLB.read_bytes())
        self.assertEqual(json.loads((self.output / 'loss-report.json').read_text()), result.loss_report)
        self.assertEqual(result.loss_report['source'],
                         dict(path='source.fbx', sha256=hashlib.sha256(FBX).hexdigest()))
        self.assertEqual(result.loss_report['target'],
                         dict(path='model.glb', sha256=hashlib.sha256(GLB.read_bytes()).hexdigest()))
        self.assertIn(dict(feature='camera', disposition='unsupported', count=2,
                           reason='Character import keeps no cameras.'), result.loss_report['features'])
        self.assertTrue(all(path.is_file() for path in result.model.source_files))
        self.assertEqual(os.listdir(self.private), [])
        json.dumps(result.result, allow_nan=False)
        seen = json.loads((self.root / 'seen.json').read_text())
        self.assertNotIn('STUDIO_SECRET', seen['environment'])
        self.assertTrue(seen['environment']['HOME'].startswith(str(self.private)))
        for flag in ('--background', '--factory-startup', '--disable-autoexec', '--offline-mode'):
            self.assertIn(flag, seen['arguments'])
        self.assertNotIn(str(self.source), seen['arguments'])

    def test_timeout_stops_the_whole_process_group(self):
        beat = self.root / 'beat'
        program = self.blender(f"""
if os.fork() == 0:
    while True:
        open({str(beat)!r}, 'a').write('.')
        time.sleep(.01)
time.sleep(60)""")
        beat.touch()
        report = self.rejects('INTEROP_BLENDER_TIMEOUT', blender=program, limits=dict(timeout_seconds=1))
        self.assertTrue(report['retryable'])
        size = beat.stat().st_size
        self.assertGreater(size, 0)
        time.sleep(.2)
        self.assertEqual(beat.stat().st_size, size, 'a child outlived the timeout')

    def test_memory_log_and_output_floods_are_stopped(self):
        limits = dict(memory_bytes=interop_fbx.MINIMUM_MEMORY)
        report = self.rejects('RIG_LIMIT_MEMORY', limits=limits, blender=self.blender(
            'hoard = [bytearray(b"x" * 2**20) for _ in range(900)]\ntime.sleep(60)'))
        self.assertGreater(report['observed'], limits['memory_bytes'])
        self.rejects('INTEROP_BLENDER_LOG', blender=self.blender('while True: print("x" * 10000, flush=True)'))
        report = self.rejects('INTEROP_FBX_IMPORT', limits=dict(source_bytes=2**16), blender=self.blender(
            'open("model.glb", "wb").write(bytes(2**20))'))
        self.assertNotEqual(report['observed']['exit_code'], 0)
        self.rejects('INTEROP_BLENDER_BUDGET', limits=dict(memory_bytes=1), blender=self.blender('pass'))

    def test_a_crash_reports_its_log_without_the_private_folder(self):
        report = self.rejects('INTEROP_FBX_IMPORT', blender=self.blender(
            'print("bad \\x1b[31mfile", os.getcwd() + "/source.fbx"); sys.exit(3)'))
        self.assertEqual(report['observed'], dict(exit_code=3, log='bad ?[31mfile <workspace>/source.fbx\n'))

    def test_worker_errors_and_unusable_reports_are_structured(self):
        error = RigError('RIG_LIMIT_VERTICES', 'Too many.', expected=1, observed=2).report
        report = self.rejects('RIG_LIMIT_VERTICES', blender=self.blender(f'report(ok=False, error={error!r})'))
        self.assertEqual((report['stage'], report['expected'], report['observed']), ('interop', 1, 2))
        for body in ('pass', 'report()', 'report(ok=False)', 'report(source=[])', 'report(source={"mesh": -1})',
                     'report(losses={"mesh": True})', 'report(clips=[1])', 'report(fps="24")',
                     'open("report.json", "w").write("[]")', 'os.symlink("limits.json", "report.json")'):
            with self.subTest(body=body):
                self.rejects('INTEROP_WORKER_REPORT', blender=self.blender(body))

    def test_a_glb_the_native_loader_refuses_is_not_published(self):
        self.rejects('RIG_GLB_HEADER', blender=self.blender('open("model.glb", "wb").write(bytes(64)); report()'))
        self.rejects('RIG_LIMIT_VERTICES', limits=dict(vertices=3), blender=self.blender(
            f'shutil.copyfile({str(GLB)!r}, "model.glb"); report()'))


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The counting code needs no Blender; only the module's import line does.
        spec = importlib.util.spec_from_file_location('interop_fbx_worker_offline', interop_fbx.WORKER)
        cls.worker = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'bpy': ModuleType('bpy')}), patch.object(sys, 'dont_write_bytecode', True):
            spec.loader.exec_module(cls.worker)

    def count(self, objects, links=(), **limits):
        numbered = [element(name, index + 1, b'n', kind, children=children)
                    for index, (name, kind, children) in enumerate(objects)]
        root = element(b'', children=[element(b'Objects', children=numbered),
                                      element(b'Connections', children=[element(b'C', *link) for link in links])])
        return self.worker.inventory(root, dict(DEFAULT_LIMITS, **limits))

    def rejects(self, code, *args, **kwargs):
        with self.assertRaises(RigError) as raised:
            self.count(*args, **kwargs)
        self.assertEqual(raised.exception.report['code'], code)

    def test_every_object_is_counted_or_named_as_unread(self):
        user = element(b'Properties70', children=[element(b'P', b'note', b'KString', b'', b'U', b'x'),
                                                  element(b'P', b'Lcl', b'', b'', b'A', 0.)])
        result = self.count([
            (b'Model', b'Mesh', [user]), (b'Model', b'LimbNode', []), (b'NodeAttribute', b'LimbNode', []),
            (b'Geometry', b'NurbsSurface', []), (b'Constraint', b'Character', []), (b'Texture', b'', []),
            (b'NodeAttribute', b'Camera', []), (b'AnimationStack', b'', []), (b'Cache', b'\xff odd/../class', []),
            (b'Geometry', b'Mesh', [element(b'LayerElementUV'), element(b'LayerElementTangent')])])
        self.assertEqual(result, {'scene.node': 1, 'custom-property': 1, 'skeleton.bone': 1, 'camera': 1, 'mesh': 1,
                                  'fbx.geometry.nurbssurface': 1, 'constraint': 1, 'animation.clip': 1,
                                  'fbx.cache.-odd-..-class': 1, 'mesh.layer-tangent': 1})
        for name in result:
            self.assertRegex(name, r'\A[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')

    def test_invented_object_kinds_cannot_grow_the_report_without_bound(self):
        result = self.count([(b'Kind%d' % index, b'x' * 5000, []) for index in range(1000)])
        self.assertLessEqual(len(result), self.worker.MAX_KINDS + 1)
        self.assertEqual(sum(result.values()), 1000)
        self.assertLessEqual(max(map(len, result)), 128)

    def test_ceilings_are_enforced_on_declared_geometry(self):
        quad = [element(b'Vertices', [0.] * 12), element(b'PolygonVertexIndex', [0, 1, 2, -4])]
        meshes = [(b'Geometry', b'Mesh', quad)] * 2
        self.assertEqual(self.count(meshes, vertices=8, triangles=4), {'mesh': 2})
        self.rejects('RIG_LIMIT_VERTICES', meshes, vertices=7)
        self.rejects('RIG_LIMIT_TRIANGLES', meshes, triangles=3)
        for kind, limit, code in (((b'Model', b'LimbNode', []), 'bones', 'RIG_LIMIT_BONES'),
                                  ((b'Deformer', b'BlendShapeChannel', []), 'morphs', 'RIG_LIMIT_MORPHS'),
                                  ((b'AnimationStack', b'', []), 'clips', 'RIG_LIMIT_CLIPS')):
            self.count([kind] * 2, **{limit: 2})
            self.rejects(code, [kind] * 3, **{limit: 2})

    def test_links_reveal_in_between_shapes_and_unsupported_animation(self):
        shapes = [(b'Geometry', b'Shape', []), (b'Geometry', b'Shape', []), (b'Deformer', b'BlendShapeChannel', [])]
        self.assertEqual(self.count(shapes[1:], [(b'OO', 1, 2)]), {'morph': 1})
        self.rejects('INTEROP_FBX_INBETWEEN', shapes, [(b'OO', 1, 3), (b'OO', 2, 3)])
        curves = [(b'AnimationCurveNode', b'', []), (b'NodeAttribute', b'Light', []), (b'Model', b'Null', [])]
        links = [(b'OP', 1, 2, b'Intensity'), (b'OP', 1, 3, b'Lcl Rotation'), (b'OP', 9, 9, b'?'), (b'OO',)]
        self.assertEqual(self.count(curves, links), {'light': 1, 'scene.node': 1, 'animation.property': 1})

    def test_malformed_records_are_refused(self):
        with self.assertRaises(RigError) as raised:
            self.worker.inventory(element(b''), DEFAULT_LIMITS)
        self.assertEqual(raised.exception.report['code'], 'INTEROP_FBX_CONTENT')
        self.rejects('INTEROP_FBX_CONTENT', [(b'Model', 5, [])])


class LossReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_character_model(GLB)
        cls.triangles = sum(len(mesh.triangles) for mesh in cls.model.geometry.meshes)

    def entries(self, document=None, **report):
        items = _features(dict(REPORT, triangles=self.triangles, **report), document or {}, self.model)
        self.assertEqual(len({(item['feature'], item['disposition']) for item in items}), len(items))
        for item in items:
            self.assertGreater(item['count'], 0)
            self.assertEqual('reason' in item, item['disposition'] != 'preserved', item)
        return {(item['feature'], item['disposition']): item['count'] for item in items}

    def test_only_what_the_glb_holds_is_called_preserved(self):
        document = dict(nodes=[dict(skin=0, mesh=0), {}, {}], skins=[dict(joints=[1, 2])], animations=[{}],
                        meshes=[dict(primitives=[dict(material=0, targets=[{}]), dict(material=0, targets=[{}])])])
        source = {'mesh': 3, 'skeleton.bone': 5, 'skin': 2, 'morph': 2, 'animation.clip': 2, 'material': 2,
                  'constraint': 1, 'fbx.cache': 4}
        self.assertEqual(self.entries(document, source=source, meshes=2, bones=4, skins=2, morphs=2,
                                      clips=['a', 'b'], losses={'mesh.polygon': 7}), {
            ('mesh', 'preserved'): 2, ('mesh', 'unsupported'): 1,
            ('mesh.triangle', 'preserved'): self.triangles,
            ('skeleton.bone', 'preserved'): 2, ('skeleton.bone', 'unsupported'): 3,
            ('skin', 'preserved'): 1, ('skin', 'unsupported'): 1,
            ('morph', 'approximated'): 1, ('morph', 'unsupported'): 1,
            ('animation.clip', 'approximated'): 1, ('animation.clip', 'unsupported'): 1,
            ('material', 'approximated'): 1, ('material', 'unsupported'): 1,
            ('constraint', 'unsupported'): 1, ('fbx.cache', 'unsupported'): 4, ('mesh.polygon', 'approximated'): 7})

    def test_embedded_images_are_matched_by_their_bytes(self):
        image = type('Image', (), dict(data=b'same'))()
        other = type('Image', (), dict(data=b'converted'))()
        digests = [hashlib.sha256(data).hexdigest() for data in (b'same', b'tga', b'unused')]
        with patch.object(self.model.geometry, 'images', [image, other]):
            result = self.entries(embedded_images=digests)
        self.assertEqual({name[1]: count for name, count in result.items() if name[0] == 'texture.embedded'},
                         dict(preserved=1, approximated=1, unsupported=1))
        # Two exported images made from one embedded image are still one approximated image.
        with patch.object(self.model.geometry, 'images', [other, type('Image', (), dict(data=b'more'))()]):
            result = self.entries(embedded_images=digests[1:2])
        self.assertEqual(result['texture.embedded', 'approximated'], 1)
        self.assertNotIn(('texture.embedded', 'unsupported'), result)


@unittest.skipUnless(BLENDER and BOUNDED, 'Requires HATCH_BLENDER (Blender 4.5) on Linux with prlimit')
class LiveBlenderTests(FbxCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.fixtures = Path(temporary.name).resolve()
        subprocess.run([BLENDER, '--background', '--factory-startup', '--python-exit-code', '1', '--python',
                        str(ROOT / 'tests/interop_fbx_fixture.py')], cwd=cls.fixtures, check=True, timeout=300,
                       stdout=subprocess.DEVNULL)

    def features(self, result):
        return {(item['feature'], item['disposition']): item['count'] for item in result.loss_report['features']}

    def test_exported_character_returns_as_a_canonical_glb(self):
        source = self.fixtures / 'fbx/embedded.fbx'
        result = import_fbx(source, self.output)
        self.assertEqual((self.output / 'source.fbx').read_bytes(), source.read_bytes())
        model = load_character_model(self.output / 'model.glb')
        mesh, = model.geometry.meshes
        # The arm is .4 x .4 x 1.5 m and stood along Blender's +Z, which is canonical +Y.
        np.testing.assert_allclose(mesh.positions.min(axis=0), [-.2, 0, -.2], atol=1e-5)
        np.testing.assert_allclose(mesh.positions.max(axis=0), [.2, 1.5, .2], atol=1e-5)
        np.testing.assert_allclose(np.abs(mesh.morphs['bulge']['POSITION']).max(axis=0), [.2, 0, 0], atol=1e-5)
        heads = {bone['id'].split('-')[-1]: bone['head'] for bone in model.skeleton['bones']}
        np.testing.assert_allclose(heads['lower'], [0, .75, 0], atol=1e-5)
        self.assertEqual({name: clip['duration'] for name, clip in model.clips.items()}, {'bend': .5, 'twist': 1.5})
        for name, angle in (('bend', 1.), ('twist', -.5)):
            rotation, = [track['values'] for track in model.clips[name]['tracks']
                         if track['target'].endswith('lower') and track['path'] == 'rotation']
            turn = 2 * np.arccos(min(1., abs(np.dot(rotation[0], rotation[-1]))))
            self.assertAlmostEqual(turn, abs(angle), places=4)
        self.assertEqual(self.features(result), {
            ('mesh', 'preserved'): 1, ('mesh.triangle', 'preserved'): 28, ('mesh.polygon', 'approximated'): 14,
            ('mesh.uv-set', 'unsupported'): 1, ('scene.node', 'approximated'): 4, ('skeleton.bone', 'preserved'): 2,
            ('skin', 'preserved'): 1, ('morph', 'approximated'): 1, ('animation.clip', 'approximated'): 2,
            ('animation.property', 'unsupported'): 6, ('material', 'approximated'): 1,
            ('texture.embedded', 'preserved'): 1, ('custom-property', 'unsupported'): 1,
            ('camera', 'unsupported'): 1, ('light', 'unsupported'): 1})
        report = result.loss_report
        self.assertEqual(set(report), {'schema_version', 'kind', 'id', 'version', 'direction', 'format', 'source',
                                       'target', 'features'})
        self.assertEqual((report['kind'], report['direction'], report['format'], report['id']),
                         ('interop-loss-report', 'import', 'fbx', 'embedded-fbx-loss'))
        self.assertTrue(re.fullmatch(r'4\.5\.\d+.*', result.result['blender']['version']))
        self.assertGreater(result.result['blender']['peak_memory_bytes'], 0)

    @unittest.skipUnless(importlib.util.find_spec('interop_contracts'), 'The shared interchange contract is not present')
    def test_report_satisfies_the_shared_contract(self):
        from interop_contracts import validate_document
        validate_document(import_fbx(self.fixtures / 'fbx/embedded.fbx', self.output).loss_report)

    def test_files_named_by_the_fbx_are_never_opened(self):
        # The FBX names ../media/checker.png, which is this pipe when read from the
        # importer's private folder. Opening it would block until the time limit.
        media = self.private / 'media'
        media.mkdir()
        os.mkfifo(media / 'checker.png')
        self.assertIn(b'../media/checker.png', (self.fixtures / 'fbx/external.fbx').read_bytes())
        result = import_fbx(self.fixtures / 'fbx/external.fbx', self.output, limits=dict(timeout_seconds=30))
        self.assertEqual(result.model.geometry.images, [])
        self.assertEqual(self.features(result)['texture.external', 'unsupported'], 1)
        self.assertNotIn(('texture.embedded', 'preserved'), self.features(result))

    def test_ceilings_hold_inside_blender(self):
        source = self.fixtures / 'fbx/embedded.fbx'
        report = self.rejects('RIG_LIMIT_DURATION', source, limits=dict(duration=1))
        # The loader has the same rule under stage "rig", but only after every frame was baked.
        self.assertEqual(report['stage'], 'interop')
        self.rejects('RIG_LIMIT_VERTICES', source, limits=dict(vertices=15))

    def test_damaged_and_exploding_files_fail_cleanly(self):
        payload = (self.fixtures / 'fbx/embedded.fbx').read_bytes()
        self.source.write_bytes(payload[:len(payload) // 2])
        self.rejects('INTEROP_FBX_IMPORT')
        # One array that claims 8 bytes and inflates to about 4 GiB of zeros.
        packer = zlib.compressobj(9)
        block = packer.compress(bytes(2**24)) + packer.flush(zlib.Z_FULL_FLUSH)
        repeat = packer.compress(bytes(2**24)) + packer.flush(zlib.Z_FULL_FLUSH)
        packed = block + repeat * 255
        value = b'd' + b''.join(number.to_bytes(4, 'little') for number in (1, 1, len(packed))) + packed
        start = len(MAGIC) + 4
        node = b''.join(number.to_bytes(4, 'little') for number in (start + 14 + len(value), 1, len(value)))
        self.source.write_bytes(FBX[:start] + node + b'\x01X' + value + bytes(13))
        self.rejects('RIG_LIMIT_MEMORY', limits=dict(memory_bytes=2**30))


if __name__ == '__main__':
    unittest.main()
