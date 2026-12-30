"""Offline preflight contracts for verified high-to-low bake inputs."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_errors import RigError
from rig_gltf import export_geometry
from rig_models import Geometry, Mesh
import uv_bake_blender as bake


def box_mesh(mesh_id='box', *, uv=True):
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    attributes = {'TEXCOORD_0': np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])} if uv else {}
    return Mesh(mesh_id, positions, triangles, attributes=attributes)


class BakePreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.high_path = self.root / 'high.glb'
        self.low_path = self.root / 'low.glb'
        export_geometry(Geometry([box_mesh('high-box')], materials=[{'name': 'mat'}]), self.high_path)
        export_geometry(Geometry([box_mesh('low-box')], materials=[{'name': 'mat'}]), self.low_path)
        self.high = self.descriptor(self.high_path, 'high-box')
        self.low = self.descriptor(self.low_path, 'low-box')

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def descriptor(path, geometry_id):
        return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'geometry_id': geometry_id}

    def prepare(self, **overrides):
        options = dict(output_dir='maps', outputs={'normal': 'normal.png', 'ao': 'ao.png',
                                                  'material_id': 'material-id.png'},
                       resolution=1024, margin_px=16, samples=16, cage_extrusion=0.01,
                       max_ray_distance=0.1)
        options.update(overrides)
        return bake.prepare_bake_job(self.high, self.low, **options)

    def test_prepared_pair_binds_roles_digests_geometry_and_actual_uv_report(self):
        job = self.prepare()
        self.assertEqual(job['inputs']['high']['sha256'], self.high['sha256'])
        self.assertEqual(job['inputs']['low']['sha256'], self.low['sha256'])
        self.assertEqual(job['inputs']['high']['geometry_id'], 'high-box')
        self.assertEqual(job['inputs']['low']['geometry_id'], 'low-box')
        self.assertEqual(job['uv_diagnostics']['status'], 'ok')
        self.assertEqual(job['uv_diagnostics']['id'], 'low-box')
        self.assertEqual(job['uv_diagnostics']['overlapping_triangle_pairs'], 0)
        self.assertEqual(job['normal']['space'], 'tangent')
        self.assertEqual(job['normal']['green_channel'], 'positive-y')
        json.dumps(job, allow_nan=False)

    def test_absent_uvs_are_rejected(self):
        export_geometry(Geometry([box_mesh('low-box', uv=False)], materials=[{'name': 'mat'}]), self.low_path)
        self.low = self.descriptor(self.low_path, 'low-box')
        with self.assertRaises(RigError):
            self.prepare()

    def test_degenerate_and_overlapping_target_uvs_are_rejected(self):
        degenerate = box_mesh('low-box')
        degenerate.attributes['TEXCOORD_0'][2] = degenerate.attributes['TEXCOORD_0'][1]
        export_geometry(Geometry([degenerate], materials=[{'name': 'mat'}]), self.low_path)
        self.low = self.descriptor(self.low_path, 'low-box')
        with self.assertRaises(RigError):
            self.prepare()
        overlap = Mesh('low-box', np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0],
                                            [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]]),
                       np.array([[0, 1, 2], [3, 4, 5]]), attributes={'TEXCOORD_0': np.array(
                           [[0., 0], [1, 0], [0, 1], [0., 0], [1, 0], [0, 1], [1, 1]])})
        export_geometry(Geometry([overlap], materials=[{'name': 'mat'}]), self.low_path)
        self.low = self.descriptor(self.low_path, 'low-box')
        with self.assertRaises(RigError):
            self.prepare()

    def test_incomplete_uv_inspection_is_explicit_and_rejected(self):
        with patch.object(bake, 'inspect_uvs', return_value={'id': 'low-box', 'status': 'incomplete',
                                                             'message': 'inspection incomplete'}):
            with self.assertRaises(RigError):
                self.prepare()

    def test_stale_or_swapped_descriptor_bindings_are_rejected(self):
        stale = copy.deepcopy(self.high)
        stale['sha256'] = '0' * 64
        with self.assertRaises(RigError):
            bake.prepare_bake_job(stale, self.low, output_dir='maps',
                                  outputs={'normal': 'normal.png'}, resolution=1024,
                                  margin_px=16, samples=16, cage_extrusion=0.01,
                                  max_ray_distance=0.1)
        swapped_high = {**self.high, 'path': self.low['path'], 'sha256': self.low['sha256']}
        swapped_low = {**self.low, 'path': self.high['path'], 'sha256': self.high['sha256']}
        with self.assertRaises(RigError):
            bake.prepare_bake_job(swapped_high, swapped_low, output_dir='maps',
                                  outputs={'normal': 'normal.png'}, resolution=1024,
                                  margin_px=16, samples=16, cage_extrusion=0.01,
                                  max_ray_distance=0.1)

    def test_output_names_and_parameter_boundaries(self):
        job = self.prepare(resolution=4096, margin_px=8, samples=1,
                           cage_extrusion=0.0, max_ray_distance=0.0)
        self.assertEqual(job['resolution'], [4096, 4096])
        for changes in (
            {'resolution': 4097}, {'resolution': 0}, {'margin_px': 7},
            {'samples': 0}, {'samples': 65537}, {'cage_extrusion': -0.01},
            {'max_ray_distance': -0.1}, {'cage_extrusion': float('nan')},
            {'max_ray_distance': float('inf')},
            {'outputs': {'normal': 'same.png', 'ao': 'same.png'}},
            {'outputs': {'normal': '../escape.png'}},
        ):
            with self.subTest(changes=changes), self.assertRaises(RigError):
                self.prepare(**changes)

    def test_total_output_work_is_bounded(self):
        with self.assertRaises(RigError):
            self.prepare(resolution=4096,
                         outputs={f'map-{i}': f'map-{i}.png' for i in range(64)})

    def test_strict_json_round_trip_and_rejects_nonfinite_or_duplicate_keys(self):
        job = self.prepare()
        payload = bake.encode_job(job)
        self.assertEqual(bake.decode_job(payload), job)
        self.assertEqual(json.loads(payload), job)
        for payload in (b'{"a":1,"a":2}', b'{"x":NaN}'):
            with self.subTest(payload=payload), self.assertRaises(RigError):
                bake.decode_job(payload)


if __name__ == '__main__':
    unittest.main()
