"""Contract tests for compiling standalone Animation3D bone clips to glTF."""
from copy import deepcopy
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_gltf_tracks import compile_clip
from animation3d_registry import TargetRegistry, sample_track
from rig_errors import RigError
from rig_gltf import export_gltf
from rig_test_helpers import fixture
from rig_models import rig_signature
from rig_errors import sha256


def decode_glb(path):
    """Read JSON and accessor bytes without using the production glTF reader."""
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from('<4sII', raw)
    if (magic, version, length) != (b'glTF', 2, len(raw)):
        raise AssertionError('bad GLB envelope')
    json_length, json_kind = struct.unpack_from('<II', raw, 12)
    if json_kind != 0x4E4F534A:
        raise AssertionError('missing JSON chunk')
    document = json.loads(raw[20:20 + json_length].decode('utf-8'))
    offset = 20 + json_length
    binary_length, binary_kind = struct.unpack_from('<II', raw, offset)
    if binary_kind != 0x004E4942:
        raise AssertionError('missing BIN chunk')
    binary = raw[offset + 8:offset + 8 + binary_length]
    widths = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

    def accessor(index):
        item = document['accessors'][index]
        view = document['bufferViews'][item['bufferView']]
        dtype = {5121: np.dtype('<u1'), 5123: np.dtype('<u2'),
                 5125: np.dtype('<u4'), 5126: np.dtype('<f4')}[item['componentType']]
        width = widths[item['type']]
        start = view.get('byteOffset', 0) + item.get('byteOffset', 0)
        stride = view.get('byteStride', width * dtype.itemsize)
        return np.asarray([np.frombuffer(binary, dtype=dtype, count=width,
                                         offset=start + i * stride).copy()
                           for i in range(item['count'])])
    return document, accessor


def make_track(identifier, prop, value_type, keys, default):
    return dict(id=identifier,
                target=dict(kind='bone', actor_id='actor', bone_id='b0', property=prop),
                value_type=value_type, default_value=default, keys=keys,
                extrapolation_before='hold', extrapolation_after='hold', enabled=True)


def make_clip(tracks, rig):
    return dict(schema_version=1, kind='animation_clip_3d', id='fractional-fps', version='1.0.0',
                name='Fractional FPS', fps=dict(numerator=24000, denominator=1001), duration_frames=6,
                rig_binding=dict(id=rig.manifest['id'], version=rig.manifest['version'],
                                 path='rig.json', sha256=sha256(rig.root / 'rig.json'), kind='rig'),
                skeleton_signature=rig_signature(rig.manifest),
                tags=[], categories=[], loop_mode='once', completion_mode='hold', default_speed=1,
                tracks=tracks, events=[], contacts=[],
                root_motion=dict(enabled=False, translation_axes=[True, True, True],
                                 extract_rotation=False, mode='in_place'),
                interruption_policy='any_frame',
                provenance=dict(origin='test fixture', kind='fixture', fixture=True, sources=[]),
                dependencies=[])


class Animation3DGltfTracksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(Path(self.temp.name), animated=False)
        self.registry = TargetRegistry.from_rig(self.rig.root, 'actor')

    def test_real_glb_accessors_and_subframe_sampling(self):
        move = make_track('cubic-move', 'translation', 'vec3', [
            dict(time=dict(frame=0), value=[0, 1, -1], interpolation='hermite', out_tangent=[2, -1, .5]),
            dict(time=dict(frame=3), value=[1, -.5, .5], interpolation='hermite',
                 in_tangent=[-1, .25, 1], out_tangent=[.25, .5, -.5]),
            dict(time=dict(frame=6), value=[.5, .25, 1], interpolation='hermite',
                 in_tangent=[.5, 1, -.25]),
        ], [0, 0, 0])
        turn = make_track('turn', 'rotation', 'quaternion', [
            dict(time=dict(frame=0), value=[0, 0, 0, 1], interpolation='quaternion-slerp'),
            dict(time=dict(frame=6), value=[0, 0, math.sin(math.pi/4), math.cos(math.pi/4)]),
        ], [0, 0, 0, 1])
        held = make_track('held-scale', 'scale', 'vec3', [
            dict(time=dict(frame=0), value=[1, 1, 1], interpolation='step'),
            dict(time=dict(frame=3), value=[2, 2, 2], interpolation='step'),
            dict(time=dict(frame=6), value=[3, 3, 3], interpolation='step'),
        ], [1, 1, 1])
        source = make_clip([move, turn, held], self.rig)
        detached = compile_clip(source, self.registry, self.rig)
        self.assertIsNot(detached, self.rig)
        self.assertNotIn(source['id'], self.rig.clips)
        native = detached.clips[source['id']]
        self.assertEqual([t['interpolation'] for t in native['tracks']], ['CUBICSPLINE', 'LINEAR', 'STEP'])
        fps = 24000 / 1001
        self.assertAlmostEqual(native['tracks'][0]['times'][1], 3 / fps, places=7)
        np.testing.assert_allclose(native['tracks'][0]['out_tangents'][0], np.asarray([2, -1, .5]) * fps,
                                   rtol=1e-7, atol=1e-5)
        np.testing.assert_allclose(native['tracks'][0]['in_tangents'][1], np.asarray([-1, .25, 1]) * fps,
                                   rtol=1e-7, atol=1e-5)

        output = Path(self.temp.name) / 'animated.glb'
        receipt = export_gltf(detached, output, bake=False)
        self.assertTrue(output.is_file())
        self.assertEqual(receipt['animations'], [source['id']])
        doc, accessor = decode_glb(output)
        animation = doc['animations'][0]
        samplers = {ch['target']['path']: animation['samplers'][ch['sampler']]
                    for ch in animation['channels']}
        self.assertEqual(samplers['translation']['interpolation'], 'CUBICSPLINE')
        self.assertEqual(samplers['rotation']['interpolation'], 'LINEAR')
        self.assertEqual(samplers['scale']['interpolation'], 'STEP')
        cubic = samplers['translation']
        times = accessor(cubic['input']).reshape(-1)
        packed = accessor(cubic['output']).reshape(-1, 3)
        self.assertEqual(len(packed), 3 * len(times))
        # glTF CUBICSPLINE output is in-tangent, value, out-tangent per key.
        np.testing.assert_allclose(packed[0], [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(packed[1], move['keys'][0]['value'], atol=1e-6)
        np.testing.assert_allclose(packed[2], np.asarray(move['keys'][0]['out_tangent']) * fps,
                                   rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(packed[3], np.asarray(move['keys'][1]['in_tangent']) * fps,
                                   rtol=1e-6, atol=1e-5)

        sources = {'translation': move, 'rotation': turn, 'scale': held}
        for path, sampler in samplers.items():
            input_times = accessor(sampler['input']).reshape(-1).astype(float)
            width = 4 if path == 'rotation' else 3
            values = accessor(sampler['output']).astype(float).reshape(-1, width)
            mode = sampler['interpolation']
            if mode == 'CUBICSPLINE':
                values = values.reshape(-1, 3, width)
            for frame, ticks in ((1, 125000), (2, 500000), (4, 750000)):
                expected = sample_track(sources[path], {'frame': frame, 'subframe_ticks': ticks}, self.registry)
                second = (frame + ticks / 1_000_000) / fps
                left = max(i for i, value in enumerate(input_times) if value <= second)
                if left == len(input_times) - 1 or mode == 'STEP':
                    actual = values[left, 1] if mode == 'CUBICSPLINE' else values[left]
                else:
                    right = left + 1
                    dt = input_times[right] - input_times[left]
                    u = (second - input_times[left]) / dt
                    if mode == 'CUBICSPLINE':
                        p0, p1 = values[left, 1], values[right, 1]
                        m0, m1 = values[left, 2], values[right, 0]
                        actual = ((2*u**3-3*u**2+1)*p0 + (u**3-2*u**2+u)*dt*m0
                                  + (-2*u**3+3*u**2)*p1 + (u**3-u**2)*dt*m1)
                    else:
                        a, b = values[left], values[right]
                        if path == 'rotation':
                            dot = float(np.dot(a, b))
                            if dot < 0:
                                b, dot = -b, -dot
                            angle = math.acos(min(1., dot))
                            actual = a if angle < 1e-12 else (math.sin((1-u)*angle)*a + math.sin(u*angle)*b) / math.sin(angle)
                        else:
                            actual = a*(1-u) + b*u
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)

    def test_mixed_modes_and_duplicate_targets_fail(self):
        mixed = make_track('mixed', 'translation', 'vec3', [
            dict(time=dict(frame=0), value=[0, 0, 0], interpolation='linear'),
            dict(time=dict(frame=3), value=[1, 0, 0], interpolation='hermite', in_tangent=[0, 0, 0]),
        ], [0, 0, 0])
        with self.assertRaises(RigError):
            compile_clip(make_clip([mixed], self.rig), self.registry, self.rig)
        first = make_track('first', 'translation', 'vec3', [
            dict(time=dict(frame=0), value=[0, 0, 0], interpolation='linear'),
            dict(time=dict(frame=6), value=[1, 0, 0]),
        ], [0, 0, 0])
        second = deepcopy(first)
        second['id'] = 'second'
        with self.assertRaises(RigError):
            compile_clip(make_clip([first, second], self.rig), self.registry, self.rig)

    def test_stale_saved_rig_fails(self):
        move = make_track('move', 'translation', 'vec3', [
            dict(time=dict(frame=0), value=[0, 0, 0], interpolation='linear'),
            dict(time=dict(frame=6), value=[1, 0, 0]),
        ], [0, 0, 0])
        manifest = self.rig.root / 'rig.json'
        manifest.write_text(manifest.read_text() + ' ')
        with self.assertRaises(RigError):
            compile_clip(make_clip([move], self.rig), self.registry, self.rig)


    def test_float32_colliding_times_fail(self):
        track = make_track('subframe-collision', 'translation', 'vec3', [
            dict(time=dict(frame=9_999_999), value=[0, 0, 0], interpolation='linear'),
            dict(time=dict(frame=9_999_999, subframe_ticks=1), value=[1, 0, 0]),
        ], [0, 0, 0])
        clip = make_clip([track], self.rig)
        clip['fps'] = dict(numerator=1000, denominator=1)
        clip['duration_frames'] = 10_000_000
        with self.assertRaises(RigError):
            compile_clip(clip, self.registry, self.rig)

if __name__ == '__main__':
    unittest.main()
