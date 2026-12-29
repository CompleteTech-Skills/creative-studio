"""Independent interpolation checks for normalized integer quaternion tracks."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_gltf import GltfBuilder, export_gltf
from rig_jobs import create_run
from rig_import import load_character_model


class QuantizedCubicQuaternionInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def oracle(left, right, outgoing, incoming, t0, t1, time):
        """glTF cubic Hermite interpolation, evaluated independently of rig code."""
        left, right, outgoing, incoming = map(np.asarray, (left, right, outgoing, incoming))
        dt = t1 - t0
        u = (time - t0) / dt
        value = ((2*u**3 - 3*u**2 + 1) * left
                 + (u**3 - 2*u**2 + u) * dt * outgoing
                 + (-2*u**3 + 3*u**2) * right
                 + (u**3 - u**2) * dt * incoming)
        return value / np.linalg.norm(value)

    def source(self, component):
        builder = GltfBuilder()
        maximum = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}.get(component)
        signed = component in (5120, 5122)
        keys = np.array([[.31, -.22, .47, .79], [-.18, .52, .63, .54]])
        if not signed:
            keys = np.array([[.31, .22, .47, .79], [.18, .52, .63, .54]])
        keys /= np.linalg.norm(keys, axis=1)[:, None]
        outgoing = np.array([.12, -.08, .04, .16])
        incoming = np.array([-.05, .14, .09, -.11])
        if not signed:
            outgoing = np.array([.12, .08, .04, .16])
            incoming = np.array([.05, .14, .09, .11])
        if maximum is None:
            raw = np.array([incoming, keys[0], outgoing, incoming, keys[1], outgoing])
            decoded_keys = raw[[1, 4]].astype(np.float32).astype(float)
            decoded_lengths = np.linalg.norm(decoded_keys, axis=1)
            decoded_out, decoded_in = outgoing, incoming
        else:
            raw = np.rint(np.array([incoming, keys[0], outgoing,
                                    incoming, keys[1], outgoing]) * maximum).astype(int)
            decoded_keys = raw[[1, 4]] / maximum
            decoded_lengths = np.linalg.norm(decoded_keys, axis=1)
            decoded_keys /= np.linalg.norm(decoded_keys, axis=1)[:, None]
            decoded_out = raw[2] / maximum
            decoded_in = raw[3] / maximum
        times = builder.accessor([.25, 2.75], 'SCALAR', bounds=True)
        output = builder.accessor(raw, 'VEC4', component)
        if maximum is not None:
            builder.json['accessors'][output]['normalized'] = True
        position = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
        builder.json.update(
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=position))])],
            nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])],
            animations=[dict(samplers=[dict(input=times, output=output, interpolation='CUBICSPLINE')],
                             channels=[dict(sampler=0, target=dict(node=0, path='rotation'))])])
        path = self.root / f'{component}.glb'
        builder.write(path)
        return path, decoded_keys, decoded_out, decoded_in, decoded_lengths

    def check_samples(self, rig, left, right, outgoing, incoming):
        from rig_animation import evaluate_track
        clip = next(iter(rig.clips.values()))
        track = clip['tracks'][0]
        self.assertEqual(track['interpolation'], 'CUBICSPLINE')
        np.testing.assert_allclose(track['times'], [.25, 2.75])
        # Derivatives are retained as derivatives, not normalized as quaternion values.
        np.testing.assert_allclose(track['out_tangents'][0], outgoing, atol=2e-6)
        np.testing.assert_allclose(track['in_tangents'][1], incoming, atol=2e-6)
        self.assertNotAlmostEqual(np.linalg.norm(track['out_tangents'][0]), 1., places=2)
        for time in (.61, 1.13, 1.94, 2.36):
            expected = self.oracle(left, right, outgoing, incoming, .25, 2.75, time)
            actual = evaluate_track(track, time)
            np.testing.assert_allclose(actual, expected, atol=3e-6, err_msg=f'time={time}')

    def test_quantized_integer_and_float_cubic_rotation_interpolation_roundtrip(self):
        for component in (5120, 5121, 5122, 5123, 5126):
            with self.subTest(component=component):
                source, expected_keys, outgoing, incoming, decoded_lengths = self.source(component)
                rig = create_run(source, self.root / f'run-{component}')
                track = next(iter(rig.clips.values()))['tracks'][0]
                # Integer keys are decoded then corrected to unit length; source tangents
                # remain their independently decoded accessor values.
                np.testing.assert_allclose(track['values'], expected_keys, atol=2e-7)
                if component != 5126:
                    self.assertGreater(np.max(np.abs(decoded_lengths - 1.)), 1e-8)
                self.check_samples(rig, expected_keys[0], expected_keys[1], outgoing, incoming)

                exported = self.root / f'roundtrip-{component}.glb'
                export_gltf(rig, exported, bake=False)
                reimported = load_character_model(exported)
                roundtrip = type('RigView', (), {'clips': reimported.clips})()
                exported_track = next(iter(reimported.clips.values()))['tracks'][0]
                # Export is float data; compute against exactly the values and derivatives it carries.
                self.check_samples(roundtrip, exported_track['values'][0], exported_track['values'][1],
                                   exported_track['out_tangents'][0], exported_track['in_tangents'][1])
