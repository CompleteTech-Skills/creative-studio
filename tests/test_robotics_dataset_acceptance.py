"""Four deterministic, renderer-independent robotics dataset views."""
import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import camera3d_math
import synthetic_domain_rand
from synthetic_dataset_export import rasterize


class RoboticsDatasetAcceptanceTests(unittest.TestCase):
    width = 48
    height = 40
    near = 0.1
    far = 20.0
    labels = {1: 101, 2: 102, 3: 103, 20: 220, 21: 221}

    def setUp(self):
        self.spec = {
            'tabletop': {'min': [-2.0, 0.0, -2.0], 'max': [2.0, 0.0, 2.0]},
            'hero': {'min': [-0.8, 0.0, -0.2], 'max': [0.8, 1.5, 0.2]},
            'distractors': [
                {'id': 'left-box', 'size': [0.35, 0.5, 0.35]},
                {'id': 'right-box', 'size': [0.3, 0.4, 0.3]},
            ],
            'materials': {
                'arm': {'roughness': [0.3, 0.6],
                        'albedo': [[0.2, 0.4], [0.3, 0.5], [0.5, 0.7]]},
            },
            'camera': {'target': [0.0, 0.7, 0.0], 'radius': [4.0, 4.0],
                       'height': [2.0, 2.0]},
        }
        examples = Path(__file__).resolve().parents[1] / 'examples/camera3d'
        self.optics = json.loads((examples / 'optics.json').read_text())
        self.render = json.loads((examples / 'render.json').read_text())
        self.optics['projection']['near_clip_m'] = self.near
        self.optics['projection']['far_clip_m'] = self.far
        self.render.update(width=self.width, height=self.height)

    @staticmethod
    def _triangle(vertices, instance, semantic):
        return {'vertices': vertices, 'instance_id': instance, 'semantic_id': semantic}

    def _triangles(self, sample):
        # Thin articulated links and an offset upper link give the four views
        # overlap while keeping every labeled surface inside the hero bounds.
        triangles = []
        rectangles = [
            (1, [-0.55, 0.05, 0.02], [0.55, 0.28, 0.02]),
            (2, [-0.12, 0.22, 0.10], [0.12, 1.10, 0.10]),
            (3, [-0.10, 0.93, 0.16], [0.62, 1.18, 0.16]),
        ]
        for instance, low, high in rectangles:
            x0, y0, z = low
            x1, y1, _ = high
            corners = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
            triangles.extend((self._triangle([corners[0], corners[1], corners[2]], instance, self.labels[instance]),
                              self._triangle([corners[0], corners[2], corners[3]], instance, self.labels[instance])))

        # Add the sampled distractors as two top-face triangles apiece.
        for instance, distractor in zip((20, 21), sample['distractors']):
            bounds = distractor['bounds']
            x0, x1 = bounds['min'][0], bounds['max'][0]
            z0, z1 = bounds['min'][2], bounds['max'][2]
            y = bounds['max'][1]
            corners = [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]
            triangles.extend((self._triangle([corners[0], corners[1], corners[2]], instance, self.labels[instance]),
                              self._triangle([corners[0], corners[2], corners[3]], instance, self.labels[instance])))
        return triangles

    def _frame(self, seed, index, instances=None):
        sample = synthetic_domain_rand.sample_frame(self.spec, seed=seed, frame_index=index)
        world = camera3d_math.world_transform(sample['camera'])
        projection = camera3d_math.projection_matrix(self.optics, self.render)
        triangles = self._triangles(sample)
        if instances is not None:
            triangles = [triangle for triangle in triangles
                         if triangle['instance_id'] in instances]
        return rasterize(triangles, world, projection, self.width,
                         self.height, self.near, self.far)

    def test_four_randomized_views_have_exact_visible_pixel_annotations(self):
        # Independent reference labels are tied to geometry IDs, not the
        # rasterizer's returned boxes.
        outputs = [self._frame(7351, i) for i in range(4)]
        self.assertEqual(len(outputs), 4)
        visible_instances = set()
        for frame, output in enumerate(outputs):
            with self.subTest(frame=frame):
                self.assertGreater(np.count_nonzero(output['instance']), 0)
                self.assertTrue((output['depth'][output['instance'] != 0] > 0).all())
                np.testing.assert_array_equal(output['depth'][output['instance'] == 0], 0)
                np.testing.assert_array_equal(output['semantic'][output['instance'] == 0], 0)
                for instance in np.unique(output['instance']):
                    if instance == 0:
                        continue
                    mask = output['instance'] == instance
                    self.assertTrue((output['semantic'][mask] == self.labels[int(instance)]).all())
                    ys, xs = np.nonzero(mask)
                    xmin, xmax = int(xs.min()), int(xs.max())
                    ymin, ymax = int(ys.min()), int(ys.max())
                    # Inclusive extrema: the last occupied pixel contributes
                    # one to each COCO width and height.
                    expected = [xmin, ymin, xmax - xmin + 1, ymax - ymin + 1]
                    self.assertEqual(output['boxes'][int(instance)], expected)
                self.assertEqual(set(output['boxes']), set(np.unique(output['instance'])) - {0})
                visible_instances.update(output['boxes'])

        self.assertTrue({20, 21} <= visible_instances,
                        'both sampled distractors must be visible in the four-view set')

        # Compare the occluded upper link with its own full coverage to prove
        # it loses pixels while staying visible in the combined scene.
        partially_occluded = False
        for frame, output in enumerate(outputs):
            self.assertGreater(np.count_nonzero(output['instance'] == 2), 0)
            self.assertGreater(np.count_nonzero(output['instance'] == 3), 0)
            isolated = self._frame(7351, frame, instances={3})
            full_count = np.count_nonzero(isolated['instance'] == 3)
            visible_count = np.count_nonzero(output['instance'] == 3)
            self.assertGreater(full_count, 0)
            self.assertLessEqual(visible_count, full_count)
            partially_occluded |= visible_count < full_count
        self.assertTrue(partially_occluded, 'the four views must include partial occlusion')

    def test_seeded_recomputation_is_byte_identical_in_shuffled_order(self):
        original_spec = copy.deepcopy(self.spec)
        order_a = {i: self._frame(7351, i) for i in (0, 1, 2, 3)}
        order_b = {i: self._frame(7351, i) for i in (2, 0, 3, 1)}
        self.assertEqual(self.spec, original_spec)
        for i in range(4):
            for name in ('depth', 'instance', 'semantic'):
                self.assertEqual(order_a[i][name].tobytes(), order_b[i][name].tobytes())
            self.assertEqual(order_a[i]['boxes'], order_b[i]['boxes'])
        changed = [self._frame(7352, i) for i in range(4)]
        self.assertTrue(any(a['instance'].tobytes() != b['instance'].tobytes()
                            or a['depth'].tobytes() != b['depth'].tobytes()
                            for a, b in zip(order_a.values(), changed)))


if __name__ == '__main__':
    unittest.main()
