import math
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ocean_blender import MAX_SAMPLES, export_animated_prop
from rig_errors import RigError
from rig_gltf import read_gltf
from rig_models import Geometry, Mesh


def fixture_geometry():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return Geometry([Mesh('hull', points, faces, name='Hull', region='body'),
                     Mesh('mast', points * .25 + [1.5, 0, .5], faces.copy(), name='Mast', region='detail')],
                    [{'name': 'paint', 'pbrMetallicRoughness': {'baseColorFactor': [.2, .4, .6, 1]}}])


def poses_fixture():
    result = []
    for x, z, angle in [(0, 0, 0), (.5, .25, math.pi / 4), (1, 0, math.pi / 2)]:
        c, s = math.cos(angle), math.sin(angle)
        matrix = np.eye(4)
        matrix[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        matrix[:3, 3] = [x, 0, z]
        result.append(matrix)
    return result


MATERIAL = {'absorption': 0.12, 'foam_roughness': 0.9, 'wet_roughness': 0.28, 'wet_darkening': 0.35}


class OceanAnimationExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.destination = Path(temp.name) / 'vessel.glb'
        self.geometry = fixture_geometry()
        self.times = [0.0, 0.7, 2.0]

    def export(self, poses=None, times=None, material=None):
        return export_animated_prop(self.geometry, poses if poses is not None else poses_fixture(),
                                    times if times is not None else self.times, units='m',
                                    coordinate_convention='gltf-right-handed-y-up',
                                    material=dict(MATERIAL if material is None else material),
                                    destination=self.destination)

    def test_multimesh_fixture_roundtrips_world_motion_duration_and_digest(self):
        receipt = self.export()
        document = read_gltf(self.destination)
        self.assertEqual(len(document.json['meshes']), 2)
        animation, = document.json['animations']
        channels = {c['target']['path']: c for c in animation['channels']}
        self.assertEqual(set(channels), {'translation', 'rotation'})
        samplers = animation['samplers']
        translation = document.accessor(samplers[channels['translation']['sampler']]['output'])
        rotation = document.accessor(samplers[channels['rotation']['sampler']]['output'])
        times = document.accessor(samplers[channels['translation']['sampler']]['input']).ravel()
        np.testing.assert_allclose(times, self.times, atol=1e-6)
        self.assertAlmostEqual(float(times[-1] - times[0]), 2.0, places=6)
        np.testing.assert_allclose(translation, [[0, 0, 0], [.5, 0, .25], [1, 0, 0]], atol=1e-6)
        for actual, angle in zip(rotation, [0, math.pi / 4, math.pi / 2]):
            expected = [0, math.sin(angle / 2), 0, math.cos(angle / 2)]
            self.assertAlmostEqual(abs(float(np.dot(actual, expected))), 1.0, places=5)
        parent = channels['translation']['target']['node']
        self.assertEqual(set(document.json['nodes'][parent]['children']), {0, 1})
        self.assertEqual(receipt['water']['ior'], 1.333)
        self.assertEqual(receipt['water'], {'ior': 1.333, **MATERIAL})
        json.dumps(receipt, allow_nan=False)
        self.assertEqual(receipt['glb_sha256'], hashlib.sha256(self.destination.read_bytes()).hexdigest())

    def test_quaternion_signs_are_continuous(self):
        self.export()
        document = read_gltf(self.destination)
        animation = document.json['animations'][0]
        channel = next(c for c in animation['channels'] if c['target']['path'] == 'rotation')
        values = document.accessor(animation['samplers'][channel['sampler']]['output'])
        self.assertTrue(np.all(np.sum(values[:-1] * values[1:], axis=1) >= 0))

    def test_rejects_malformed_materials(self):
        for key, value in [('absorption', -1), ('absorption', float('nan')),
                           ('foam_roughness', 1.1), ('wet_roughness', float('inf')),
                           ('wet_darkening', -0.1)]:
            with self.subTest(key=key, value=value), self.assertRaises(RigError):
                self.export(material={**MATERIAL, key: value})
            self.assertFalse(self.destination.exists())

    def test_rejects_nonrigid_and_nonfinite_poses(self):
        for kind in ('scale', 'nonfinite', 'perspective'):
            poses = poses_fixture()
            if kind == 'scale': poses[1][0, 0] *= 2
            elif kind == 'nonfinite': poses[1][0, 3] = np.nan
            else: poses[1][3, 0] = .1
            with self.subTest(kind=kind), self.assertRaises(RigError):
                self.export(poses=poses)
            self.assertFalse(self.destination.exists())

    def test_rejects_float32_collapsed_times_and_excessive_samples(self):
        with self.assertRaises(RigError):
            self.export(poses=poses_fixture()[:2], times=[1.0, 1.0 + 1e-9])
        with self.assertRaises(RigError):
            self.export(poses=[np.eye(4)] * (MAX_SAMPLES + 1), times=list(range(MAX_SAMPLES + 1)))
        self.assertFalse(self.destination.exists())


if __name__ == '__main__':
    unittest.main()
