"""Compression is published only when a measured, validated and smaller GLB came back."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import model3d_compress
from model3d_compress import MANIFEST, MODEL, PROFILES, QUANTIZATION, SCHEMA, compress, main, schemas, validate_record
from rig_errors import RigError
from rig_gltf import GltfBuilder

DRACO, MESHOPT = 'KHR_draco_mesh_compression', 'EXT_meshopt_compression'
IMAGE = b'\x89PNG\r\n\x1a\n not decoded here'
SECRET = 'secret_field_name'
UPRIGHT, TURNED = [0, 0, 0, 1], [0, 1, 0, 0]
PLACEMENTS = ((0., UPRIGHT), (3., TURNED))


def surface(size=.2, count=24):
    """A bumpy sheet with 2 * count**2 triangles and one repeated vertex on a seam."""
    u, v = (axis.ravel() for axis in np.meshgrid(*[np.linspace(-1, 1, count + 1)] * 2, indexing='ij'))
    points = np.stack([u, .3 * np.sin(5 * u) * np.cos(4 * v), v], axis=1) * size / 2
    corner = (np.arange(count)[:, None] * (count + 1) + np.arange(count)).ravel()
    faces = np.concatenate([np.stack([corner, corner + 1, corner + count + 1], axis=1),
                            np.stack([corner + 1, corner + count + 2, corner + count + 1], axis=1)])
    faces[0, 0] = len(points)
    return np.vstack([points, points[:1]]).astype(np.float32), faces


def write(path, points, faces, *, bits=None, nodes=None, image=IMAGE, attributes=('NORMAL', 'TEXCOORD_0'), edit=None):
    """Write a GLB; ``bits`` stores positions the way glTF Transform's quantize does."""
    builder, nodes = GltfBuilder(), nodes or PLACEMENTS
    center, scale = np.zeros(3), 1.
    if bits is None:
        position = builder.accessor(points, 'VEC3', bounds=True)
    else:
        low, high = points.min(axis=0).astype(float), points.max(axis=0).astype(float)
        center, scale, steps = (low + high) / 2, (high - low).max() / 2, 2 ** (bits - 1) - 1
        position = builder.accessor(np.round(np.round((points - center) / scale * steps) / steps * 32767), 'VEC3', 5122)
        builder.json['accessors'][position]['normalized'] = True
        builder.json['extensionsUsed'] = builder.json['extensionsRequired'] = [QUANTIZATION]
    values = {'NORMAL': np.tile([0, 1, 0], (len(points), 1)), 'TEXCOORD_0': np.zeros((len(points), 2))}
    sites = {'POSITION': position, **{name: builder.accessor(
        values[name], 'VEC%d' % values[name].shape[1], 5126 if bits is None else 5120) for name in attributes}}
    primitive = dict(attributes=sites, material=0,
                     indices=builder.accessor(faces, 'SCALAR', 5125 if bits is None else 5123))
    builder.json.update(
        meshes=[dict(primitives=[primitive])], scenes=[dict(nodes=list(range(len(nodes))))],
        images=[dict(mimeType='image/png', bufferView=builder.view(image))], textures=[dict(source=0)],
        materials=[dict(name='paint', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))])
    for x, turn in nodes:
        # A half turn around Y makes the mesh's own center move the other way.
        shift = center * [turn[3] * 2 - 1, 1, turn[3] * 2 - 1]
        builder.json['nodes'].append(dict(mesh=0, translation=(shift + [x, 0, 0]).tolist(), rotation=turn,
                                          scale=[scale] * 3))
    if edit:
        edit(builder.json)
    builder.write(path)


def container(extensions):
    """The header of a compressed GLB; the module reads geometry only from the decoded copy."""
    body = json.dumps(dict(asset=dict(version='2.0'), extensionsRequired=extensions)).encode()
    body += b' ' * (-len(body) % 4)
    return struct.pack('<4sIIII', b'glTF', 2, 20 + len(body), len(body), 0x4E4F534A) + body


class FakeTransform:
    """Stands in for subprocess.run and records what the module asked for."""

    def __init__(self, points, faces, *, version='4.5.1\n', code=0, error=None, output=None, **options):
        self.points, self.faces, self.options = points, faces, options
        self.version, self.code, self.error, self.output, self.calls = version, code, error, output, []

    def __call__(self, command, *, cwd, stdin, stdout, stderr, timeout, check):
        self.calls.append(command[1:])
        action, root = command[1], Path(cwd)
        if action == '--version':
            stdout.write(self.version.encode())
            return subprocess.CompletedProcess(command, 0)
        if self.error:
            raise self.error
        stdout.write(str(root).encode())
        if self.output is not None and action != 'copy':
            if self.output:
                (root / 'output.glb').write_bytes(self.output)
        elif action in ('draco', 'meshopt'):
            (root / 'output.glb').write_bytes(container(sorted(PROFILES[action])))
        else:
            name = 'output.glb' if action == 'quantize' else 'decoded.glb'
            write(root / name, self.points, self.faces, **{'bits': 14, **self.options})
        return subprocess.CompletedProcess(command, self.code)


class CompressTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.target, self.tool = self.root / 'source.glb', self.root / 'out', self.root / 'tool'
        self.tool.write_bytes(b'')
        self.points, self.faces = surface()
        write(self.source, self.points, self.faces)

    def run_with(self, fake, *, report=None, **options):
        report = report or dict(ok=True, issues=dict(numErrors=0, numWarnings=2, truncated=False))
        validator = (dict(side_effect=report) if isinstance(report, Exception) else dict(return_value=report))
        with (patch('model3d_compress.subprocess.run', side_effect=fake),
              patch('rig_interop.validate_gltf', **validator)):
            return compress(self.source, self.target, **{'executable': self.tool, **options})

    def rejected(self, code, fake=None, **options):
        with self.assertRaises(RigError) as caught:
            self.run_with(fake or FakeTransform(self.points, self.faces), **options)
        report = caught.exception.report
        self.assertEqual(report['code'], 'MODEL3D_COMPRESS_' + code)
        self.assertNotIn(self.root.name, json.dumps(report))
        self.assertNotIn(SECRET, json.dumps(report))
        self.assertFalse((self.target / MODEL).exists())
        self.assertFalse(list(self.root.glob('.model3d-compress-*')))
        return report

    def test_quantized_model_is_measured_and_published_with_its_record(self):
        before = self.source.read_bytes()
        fake = FakeTransform(self.points, self.faces)
        record = self.run_with(fake, tolerance_m=.0001)
        self.assertEqual(fake.calls, [['--version'], ['quantize', 'source.glb', 'output.glb', '--quantize-position', '14']])
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(sorted(path.name for path in self.target.iterdir()), [MANIFEST, MODEL])
        self.assertEqual(json.loads((self.target / MANIFEST).read_text(encoding='utf-8')), record)
        model = (self.target / MODEL).read_bytes()
        self.assertEqual(record['output'], dict(path=MODEL, sha256=hashlib.sha256(model).hexdigest(), bytes=len(model)))
        self.assertEqual(record['source'], dict(sha256=hashlib.sha256(before).hexdigest(), bytes=len(before)))
        self.assertEqual((record['triangles'], record['mesh_instances'], record['collapsed_triangles']), (2304, 2, 0))
        self.assertEqual((record['tool']['version'], record['validator']['warnings']), ('4.5.1', 2))
        # Independent expectation: half a 14-bit step plus half a 16-bit step, on three axes.
        scale = float(np.ptp(self.points, axis=0).max()) / 2
        center = (self.points.min(axis=0).astype(float) + self.points.max(axis=0)) / 2
        stored = np.round(np.round((self.points - center) / scale * 8191) / 8191 * 32767) / 32767 * scale + center
        self.assertAlmostEqual(record['max_position_error_m'], np.linalg.norm(stored - self.points, axis=1).max(), delta=1e-9)

    def test_draco_and_meshopt_are_decoded_and_matched_in_any_order(self):
        points, faces = self.points, self.faces.copy()
        faces[faces == len(points) - 1] = 0  # The encoder merged the repeated vertex...
        order = np.random.default_rng(3).permutation(len(points) - 1)  # ...and renumbered the rest.
        faces = np.roll(np.argsort(order)[faces], 1, axis=1)[::-1]
        for profile in ('draco', 'meshopt'):
            with self.subTest(profile):
                self.target = self.root / profile
                fake = FakeTransform(points[:-1][order], faces)
                record = self.run_with(fake, profile=profile, position_bits=14)
                self.assertEqual(fake.calls[1][0], profile)
                self.assertEqual(fake.calls[2], ['copy', 'output.glb', 'decoded.glb'])
                self.assertEqual(record['extensions_required'], PROFILES[profile])
                self.assertEqual(record['source_vertices'] - record['output_vertices'], 2)
                self.assertGreater(record['max_position_error_m'], 0)

    def test_error_above_the_tolerance_is_rejected_with_the_measurement(self):
        self.points, self.faces = surface(size=100.)
        write(self.source, self.points, self.faces)
        report = self.rejected('TOLERANCE')
        self.assertEqual(report['expected'], .001)
        self.assertGreater(report['observed'], .003)
        self.assertLess(report['observed'], .008)
        # The same file passes once the caller accepts that error, or asks for enough precision.
        self.run_with(FakeTransform(self.points, self.faces), tolerance_m=report['observed'])
        self.target = self.root / 'precise'
        self.assertLess(self.run_with(FakeTransform(self.points, self.faces, bits=16), position_bits=16,
                                      tolerance_m=.002)['max_position_error_m'], .002)

    def test_moved_placement_counts_as_position_error(self):
        # In the second case both copies start in one place, and only one of them moves.
        for before, after in (([*PLACEMENTS, (6., UPRIGHT)], [PLACEMENTS[0], (3.005, TURNED), (6., UPRIGHT)]),
                              ([PLACEMENTS[0]] * 2, [PLACEMENTS[0], (.005, UPRIGHT)])):
            with self.subTest(after):
                write(self.source, self.points, self.faces, nodes=before)
                report = self.rejected('TOLERANCE', FakeTransform(self.points, self.faces, nodes=after))
                self.assertAlmostEqual(report['observed'], .005, delta=1e-4)

    def test_changed_surface_is_rejected_even_when_every_vertex_is_in_place(self):
        flipped, swapped, replaced, moved = *(self.faces.copy() for _ in range(3)), self.points.copy()
        flipped[5] = flipped[5, ::-1]
        swapped[5, 0] = 300
        replaced[5] = replaced[6]
        moved[100] += [0, .0005, 0]
        cases = dict(
            missing=dict(faces=self.faces[1:]), extra=dict(faces=np.vstack([self.faces, self.faces[:1]])),
            replaced=dict(faces=replaced), flipped=dict(faces=flipped),
            swapped=dict(faces=swapped), moved=dict(points=moved), image=dict(image=IMAGE + b'other'),
            attribute=dict(attributes=('NORMAL',)), placement=dict(edit=lambda body: body['scenes'][0]['nodes'].pop()))
        for name, change in cases.items():
            with self.subTest(name):
                self.rejected('MISMATCH', FakeTransform(**{'points': self.points, 'faces': self.faces, **change}))

        # Two copies of a face, of which one came back as a different face.
        self.faces = np.vstack([self.faces, self.faces[5:6]])
        write(self.source, self.points, self.faces)
        self.rejected('MISMATCH', FakeTransform(self.points, np.vstack([self.faces[:-1], swapped[5:6]])))

    def test_details_finer_than_a_grid_step_may_collapse_and_are_counted(self):
        tiny, faces = surface(size=2e-5, count=12)
        points = np.vstack([self.points, tiny + [.031, .02, .017]]).astype(np.float32)
        self.faces = np.vstack([self.faces, faces + len(self.points)])
        self.points = points
        write(self.source, self.points, self.faces)
        for bits in (8, 14, 15):
            with self.subTest(bits):
                self.target = self.root / str(bits)
                record = self.run_with(FakeTransform(self.points, self.faces, bits=bits), position_bits=bits,
                                       tolerance_m=.01)
                self.assertGreater(record['collapsed_triangles'], 0)
                self.assertLess(record['collapsed_triangles'], record['triangles'])

    def test_missing_tool_is_reported_before_anything_is_written(self):
        for value in (None, str(self.root / 'absent'), str(self.root), 'gltf-transform\0'):
            environment = {'PATH': '', **({'HATCH_GLTF_TRANSFORM': value} if value and '\0' not in value else {})}
            with self.subTest(value), patch.dict(os.environ, environment):
                if value is None:
                    os.environ.pop('HATCH_GLTF_TRANSFORM', None)
                report = self.rejected('TOOL_MISSING', executable=value if value and '\0' in value else None)
                self.assertIn('HATCH_GLTF_TRANSFORM', report['correction'])
        self.rejected('TOOL_MISSING', FakeTransform(self.points, self.faces, error=PermissionError(13, 'no', str(self.tool))))

    def test_tool_and_validator_failures_publish_nothing(self):
        def fake(**options):
            return FakeTransform(self.points, self.faces, **options)

        self.rejected('TIMEOUT', fake(error=subprocess.TimeoutExpired([str(self.tool)], 5)))
        self.assertEqual(self.rejected('TOOL_FAILED', fake(code=3))['observed'], 3)
        self.rejected('TOOL_FAILED', fake(output=b''))
        self.rejected('NO_GAIN', fake(output=self.source.read_bytes()))
        self.rejected('OUTPUT', fake(output=b'glTF'))
        self.rejected('OUTPUT', fake(output=container([DRACO])))
        self.rejected('OUTPUT', fake(output=container([SECRET])))
        self.rejected('INVALID', report=dict(ok=False, issues=dict(numErrors=1, numWarnings=0, truncated=False,
                                                                   messages=[dict(message=str(self.root))])))
        missing = RigError('RIG_VALIDATOR_MISSING', 'Install it.', observed=str(self.root))
        self.assertEqual(self.rejected('VALIDATOR', report=missing)['observed'], 'RIG_VALIDATOR_MISSING')
        with patch('model3d_compress._rename_no_replace', side_effect=FileExistsError(17, 'exists', str(self.target))):
            self.rejected('IO')
        self.assertIsNone(self.run_with(fake(version='unexpected text'))['tool']['version'])

    def test_unsupported_and_hostile_sources_are_rejected_before_the_tool_runs(self):
        def accessor(**fields):
            return lambda body: body['accessors'][0].update(fields)

        edits = dict(
            skin=lambda body: body.update(skins=[dict(joints=[0])]),
            animation=lambda body: body.update(animations=[dict(channels=[], samplers=[])]),
            morph=lambda body: body['meshes'][0]['primitives'][0].update(targets=[dict(POSITION=0)]),
            lines=lambda body: body['meshes'][0]['primitives'][0].update(mode=1),
            quantized=lambda body: body.update(extensionsUsed=[QUANTIZATION], extensionsRequired=[QUANTIZATION]),
            optional=lambda body: body.update(extensionsUsed=[SECRET]),
            required=lambda body: body.update(extensionsUsed=[SECRET], extensionsRequired=[SECRET]),
            external=lambda body: body['images'][0].update(uri=SECRET + '.png') or body['images'][0].pop('bufferView'),
            scenes=lambda body: body['scenes'].append(dict(nodes=[])),
            unplaced=lambda body: body['meshes'].append(body['meshes'][0]),
            cycle=lambda body: body['nodes'][0].update(children=[0]),
            count=accessor(count=2 ** 60), negative=accessor(count=-3), text=accessor(count=SECRET),
            normals=lambda body: body['meshes'][0].update(primitives=SECRET),
            floats=lambda body: body['meshes'][0]['primitives'][0].update(indices=0),
            range=lambda body: body['meshes'][0]['primitives'][0]['attributes'].update(POSITION=99),
            nodes=lambda body: body.pop('nodes'), scale=lambda body: body['nodes'][0].update(scale=[0, 1, 1]))
        (self.root / (SECRET + '.png')).write_bytes(IMAGE)
        fake = FakeTransform(self.points, self.faces)
        for name, edit in edits.items():
            with self.subTest(name):
                write(self.source, self.points, self.faces, edit=edit)
                self.rejected('SOURCE', fake)
        write(self.source, self.points, self.faces)
        whole = self.source.read_bytes()
        outside = self.faces.copy()
        outside[0] = 99999
        for name, payload in (('empty', b''), ('cut', whole[:-8]), ('text', b'not a model'),
                              ('duplicate', whole.replace(b'"asset"', b'"scene"', 1)),
                              ('nesting', struct.pack('<4sIIII', b'glTF', 2, 200020, 200000, 0x4E4F534A) + b'[' * 200000)):
            with self.subTest(name):
                self.source.write_bytes(payload)
                self.rejected('SOURCE', fake)
        for name, points, faces in (('index', self.points, outside), ('point', self.points * 0, self.faces)):
            with self.subTest(name):
                write(self.source, points, faces)
                self.rejected('SOURCE', fake)
        write(self.source, self.points, self.faces)
        for limits, code in ((dict(vertices=100), 'RIG_LIMIT_VERTICES'), (dict(triangles=100), 'RIG_LIMIT_TRIANGLES'),
                             (dict(source_bytes=100), 'RIG_LIMIT_SOURCE')):
            with self.subTest(code):
                self.assertEqual(self.rejected('SOURCE', fake, limits=limits)['observed'], code)
        for name in ('absent.glb', 'tool', '.', 'source.glb\0'):
            with self.subTest(name), patch.object(self, 'source', str(self.root / name)):
                self.rejected('SOURCE', fake)
        self.assertEqual(fake.calls, [])

    def test_invalid_arguments_and_destinations_are_rejected(self):
        for value in (0, -1., float('nan'), float('inf'), True, '1', None):
            self.rejected('TOLERANCE_VALUE', tolerance_m=value)
        for value in (7, 17, 14., True, '14'):
            self.rejected('POSITION_BITS', position_bits=value)
        for value in (SECRET, ['quantize'], None):
            self.rejected('PROFILE', profile=value)
        for name in ('absent/out', 'source.glb/out', 'out\0'):
            with self.subTest(name), patch.object(self, 'target', self.root / name):
                with self.assertRaises(RigError) as caught:
                    self.run_with(FakeTransform(self.points, self.faces))
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_COMPRESS_DESTINATION')
                self.assertNotIn(self.root.name, json.dumps(caught.exception.report))
        self.target.mkdir()
        self.rejected('EXISTS')
        self.assertEqual(list(self.target.iterdir()), [])

    if os.name == 'posix':  # Creating links needs a privilege on Windows.
        def test_links_are_never_followed_or_replaced(self):
            loop, real = self.root / 'loop', self.source
            loop.symlink_to(loop)
            for name, target in (('link.glb', real), ('loop.glb', self.root / 'loop.glb')):
                (self.root / name).symlink_to(target)
                self.source = self.root / name
                self.rejected('SOURCE')
            self.source = loop / 'model.glb'
            self.rejected('SOURCE')
            self.source = real
            self.target = loop
            self.rejected('EXISTS')
            self.target = loop / 'out'
            self.rejected('DESTINATION')

    def test_command_line_prints_the_record_or_one_error(self):
        arguments = ['compress', '--file', str(self.source), '--destination', str(self.target),
                     '--gltf-transform', str(self.tool)]
        report = dict(ok=True, issues=dict(numErrors=0, numWarnings=0, truncated=False))
        out, error = io.StringIO(), io.StringIO()
        with (patch('model3d_compress.subprocess.run', side_effect=FakeTransform(self.points, self.faces)),
              patch('rig_interop.validate_gltf', return_value=report),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(error)):
            self.assertEqual(main(arguments), 0)
            self.assertEqual(main(arguments), 2)
        self.assertEqual(json.loads(out.getvalue())['kind'], 'hatch-model3d-compression')
        self.assertEqual(json.loads(error.getvalue())['error']['code'], 'MODEL3D_COMPRESS_EXISTS')

    def test_missing_packages_give_the_module_error_and_discovery_still_works(self):
        code = ('import sys;sys.path.insert(0,sys.argv[1]);sys.modules[sys.argv[2]]=None;'
                'import model3d_compress as m;m.schemas();assert m.main(["capabilities"])==0;'
                'sys.exit(m.main(["compress","--file",sys.argv[3],"--destination","unused"]))')
        for package in ('numpy', 'jsonschema'):
            with self.subTest(package):
                result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), package, str(self.source)],
                                        capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(json.loads(result.stderr)['error']['code'], 'MODEL3D_DEPENDENCY')
                self.assertNotIn(self.root.name, result.stdout + result.stderr)

    def test_records_must_match_the_schema_and_agree_with_themselves(self):
        record = self.run_with(FakeTransform(self.points, self.faces))
        published = json.loads((ROOT / 'profiles' / SCHEMA).read_text(encoding='utf-8'))
        self.assertEqual(published, schemas()[SCHEMA])
        payload = dict(record['output'], path='notes.json')
        self.assertTrue(validate_record(dict(record, extensions=[dict(namespace='studio.note', payload=payload)])))
        for change in (dict(max_position_error_m=1.), dict(collapsed_triangles=9999), dict(extensions_required=[DRACO]),
                       dict(source=dict(record['source'], bytes=1))):
            with self.subTest(change), self.assertRaises(RigError) as caught:
                validate_record(dict(record, **change))
            self.assertEqual(caught.exception.report['code'], 'MODEL3D_COMPRESS_RECORD')
        for change in ({SECRET: 1}, dict(schema_version=2), dict(max_position_error_m=None), dict(profile=SECRET)):
            with self.subTest(change), self.assertRaises(RigError) as caught:
                validate_record(dict(record, **change))
            self.assertEqual(caught.exception.report['code'], 'MODEL3D_COMPRESS_SCHEMA')
            self.assertNotIn(SECRET, json.dumps(caught.exception.report))


if os.environ.get('HATCH_GLTF_TRANSFORM_TEST'):
    from PIL import Image

    class LiveTransformTests(unittest.TestCase):
        """Defined only where a real glTF Transform and the pinned Khronos validator are installed."""

        def test_real_profiles_shrink_a_dense_model_within_one_millimeter(self):
            points, faces = surface(size=.5, count=60)
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pixel = io.BytesIO()  # The independent validator inspects images.
                Image.new('RGB', (1, 1)).save(pixel, 'PNG')
                write(root / 'source.glb', points, faces, image=pixel.getvalue())
                for profile, ratio in (('quantize', .6), ('meshopt', .25), ('draco', .25)):
                    with self.subTest(profile):
                        record = compress(root / 'source.glb', root / profile, profile=profile,
                                          executable=os.environ['HATCH_GLTF_TRANSFORM_TEST'])
                        self.assertEqual(record['triangles'], 14400)
                        self.assertLess(record['output']['bytes'], record['source']['bytes'] * ratio)
                        self.assertLessEqual(record['max_position_error_m'], .001)
                        self.assertGreater(record['max_position_error_m'], 0)
                        self.assertEqual(record['validator']['errors'], 0)
                with self.assertRaises(RigError) as caught:
                    compress(root / 'source.glb', root / 'strict', tolerance_m=1e-6,
                             executable=os.environ['HATCH_GLTF_TRANSFORM_TEST'])
                self.assertEqual(caught.exception.report['code'], 'MODEL3D_COMPRESS_TOLERANCE')


if __name__ == '__main__':
    unittest.main()
