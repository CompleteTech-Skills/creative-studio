"""Evaluated Scene3D camera export preserves raster projection and provenance."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from rig_errors import RigError
from rig_math import axis_angle
from scene3d_example import build_example
from scene3d_evaluate import evaluate_scene


class CameraGltfExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = build_example(self.root / 'project')
        self.scene = self.bundle['documents']['example-scene.json']
        self.shot = self.bundle['documents']['example-shot.json']
        # The evaluated graph must include both an inherited transform and a turn.
        parent = next(item for item in self.scene['nodes'] if item['id'] == 'root')
        parent['transform']['translation'] = [1.25, -0.5, 2.0]
        parent['transform']['rotation'] = axis_angle([0, 1, 0], 0.37).tolist()
        camera = next(item for item in self.scene['nodes'] if item['id'] == 'camera')
        camera['transform']['translation'] = [0.5, 1.0, 3.0]
        camera['transform']['rotation'] = axis_angle([1, 0, 0], -0.21).tolist()

    def evaluation(self, projection='perspective'):
        camera = next(item for item in self.scene['nodes'] if item['id'] == 'camera')
        camera['camera']['projection'] = projection
        return evaluate_scene(self.bundle, 'example-scene', 'example-shot', 7)

    def export(self, projection='perspective', width=960, height=540):
        from camera3d_gltf import export_camera
        directory = self.root / ('out-' + projection)
        return export_camera(self.evaluation(projection), dict(width=width, height=height), directory)

    def test_perspective_json_reconstructs_rectangular_rays_and_sidecar_pins_frame(self):
        evaluation = self.evaluation('perspective')
        result = self.export('perspective', 960, 540)
        from scene3d_evaluate import camera_matrices
        mapped = camera_matrices(evaluation, dict(width=960, height=540))
        gltf_path = self.root / 'out-perspective' / 'camera.gltf'
        sidecar_path = self.root / 'out-perspective' / 'camera.json'
        gltf = json.loads(gltf_path.read_text())
        sidecar = json.loads(sidecar_path.read_text())
        camera = gltf['cameras'][0]['perspective']
        self.assertAlmostEqual(camera['yfov'], 0.8, places=7)
        self.assertAlmostEqual(camera['aspectRatio'], 960 / 540, places=7)
        self.assertAlmostEqual(camera['znear'], 0.1)
        self.assertAlmostEqual(camera['zfar'], 100)
        node = gltf['nodes'][gltf['scenes'][0]['nodes'][0]]
        matrix = np.asarray(node['matrix']).reshape((4, 4), order='F')
        self.assertTrue(np.allclose(matrix, evaluation['nodes']['camera']['world_matrix']))
        # Independently construct glTF camera-space rays and transform to world.
        for x, y in ((0, 0), (960, 540), (317, 221)):
            ndc_x, ndc_y = 2*x/960-1, 1-2*y/540
            local = np.array([ndc_x*camera['aspectRatio']*np.tan(camera['yfov']/2),
                              ndc_y*np.tan(camera['yfov']/2), -1., 0.])
            actual = matrix @ local
            # Compare against evaluator projection, not the export implementation.
            clip = np.asarray(mapped['projection_matrix']) @ np.linalg.inv(
                np.asarray(evaluation['nodes']['camera']['world_matrix'])) @ actual
            self.assertAlmostEqual(clip[0]/clip[3], ndc_x, places=6)
            self.assertAlmostEqual(clip[1]/clip[3], ndc_y, places=6)
        self.assertEqual(sidecar['frame'], evaluation['frame'])
        self.assertEqual(sidecar['camera'], 'camera')
        self.assertEqual(sidecar['scene'], evaluation['scene'])
        self.assertEqual(sidecar['shot'], evaluation['shot'])
        self.assertEqual(sidecar['gltf_sha256'], hashlib.sha256(gltf_path.read_bytes()).hexdigest())
        self.assertTrue(result)

    def test_orthographic_json_reconstructs_rays_and_projects_known_points(self):
        evaluation = self.evaluation('orthographic')
        from scene3d_evaluate import camera_matrices
        mapped = camera_matrices(evaluation, dict(width=800, height=400))
        self.export('orthographic', 800, 400)
        path = self.root / 'out-orthographic' / 'camera.gltf'
        gltf = json.loads(path.read_text())
        camera = gltf['cameras'][0]['orthographic']
        self.assertAlmostEqual(camera['xmag'], 4.0)
        self.assertAlmostEqual(camera['ymag'], 2.0)
        self.assertAlmostEqual(camera['znear'], 0.1)
        self.assertAlmostEqual(camera['zfar'], 100)
        node = gltf['nodes'][gltf['scenes'][0]['nodes'][0]]
        world = np.asarray(node['matrix']).reshape((4, 4), order='F')
        inverse = np.linalg.inv(world)
        projection = np.asarray(mapped['projection_matrix'])
        for x, y in ((0, 0), (800, 400), (451, 113)):
            nx, ny = 2*x/800-1, 1-2*y/400
            local_origin = np.array([nx*camera['xmag'], ny*camera['ymag'], -1., 1.])
            origin_world = world @ local_origin
            direction_world = world @ np.array([0., 0., -1., 0.])
            point = origin_world + direction_world * 3
            clip = projection @ inverse @ point
            self.assertAlmostEqual(clip[0]/clip[3], nx, places=6)
            self.assertAlmostEqual(clip[1]/clip[3], ny, places=6)

    def test_rejects_collision_invalid_raster_and_unrepresentable_camera(self):
        from camera3d_gltf import export_camera
        directory = self.root / 'collision'
        directory.mkdir()
        (directory / 'keep.txt').write_text('keep')
        with self.assertRaises(RigError):
            export_camera(self.evaluation(), dict(width=640, height=480), directory)
        self.assertEqual((directory / 'keep.txt').read_text(), 'keep')
        for render in (dict(width=0, height=400), dict(width=640, height=480.0),
                       dict(width=9000, height=480)):
            with self.subTest(render=render), self.assertRaises(RigError):
                export_camera(self.evaluation(), render, self.root / ('bad-' + str(len(render))))
        camera = next(item for item in self.scene['nodes'] if item['id'] == 'camera')
        camera['transform']['scale'] = [1, 2, 1]
        with self.assertRaises((RigError, ValueError)):
            export_camera(self.evaluation(), dict(width=640, height=480), self.root / 'scaled')


if __name__ == '__main__':
    unittest.main()
