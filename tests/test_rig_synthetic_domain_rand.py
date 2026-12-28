import copy
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import synthetic_domain_rand as sampler
import camera3d_math


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            'tabletop': {'min': [-2, 0, -2], 'max': [2, 0, 2]},
            'hero': {'min': [-0.4, 0, -0.4], 'max': [0.4, 1, 0.4]},
            'distractors': [{'id': str(i), 'size': [0.3, 0.5, 0.4]} for i in range(8)],
            'materials': {'paint': {'roughness': [0.1, 0.9], 'albedo': [[0.1, 0.4], [0.2, 0.6], [0.3, 0.8]]}},
            'camera': {'target': [0, 0.5, 0], 'radius': [3, 5], 'height': [1.5, 3]},
        }

    def sample(self, frame):
        return sampler.sample_frame(self.spec, seed=42, frame_index=frame)

    def test_determinism_access_order_and_global_random(self):
        original = copy.deepcopy(self.spec)
        random.seed(991)
        state = random.getstate()
        frames = {i: self.sample(i) for i in [4, 0, 7, 2]}
        self.assertEqual(state, random.getstate())
        self.assertEqual(frames, {i: self.sample(i) for i in [2, 7, 0, 4]})
        self.assertEqual(original, self.spec)
        self.assertNotEqual(frames[0], sampler.sample_frame(self.spec, seed=43, frame_index=0))
        self.assertEqual(frames[0]['frame_index'], 0)
        self.assertEqual(frames[0]['seed'], 42)

    def test_camera_materials_and_collision(self):
        positions = set()
        for frame in range(20):
            result = self.sample(frame)
            cam = result['camera']
            positions.add(tuple(cam['translation']))
            expected = camera3d_math.look_at(cam['translation'], self.spec['camera']['target'])
            self.assertTrue(all(abs(a-b) < 1e-10 for a, b in zip(cam['rotation'], expected)))
            self.assertEqual(cam['scale'], [1, 1, 1])
            values = result['materials']['paint']
            self.assertTrue(0.1 <= values['roughness'] <= 0.9)
            for value, bounds in zip(values['albedo'], self.spec['materials']['paint']['albedo']):
                self.assertTrue(bounds[0] <= value <= bounds[1])
            boxes = [self.spec['hero']]
            for obj in result['distractors']:
                box = obj['bounds']
                self.assertEqual(box['min'][1], 0)
                self.assertTrue(all(-2 <= box[edge][axis] <= 2 for edge in ('min', 'max') for axis in (0, 2)))
                size = self.spec['distractors'][int(obj['id'])]['size']
                for i, center in enumerate(obj['translation']):
                    self.assertEqual(box['min'][i], center - size[i] / 2)
                    self.assertEqual(box['max'][i], center + size[i] / 2)
                for other in boxes:
                    self.assertTrue(any(box['max'][i] <= other['min'][i] or other['max'][i] <= box['min'][i] for i in range(3)))
                boxes.append(box)
        self.assertGreater(len(positions), 1)

    def test_camera_axes_at_small_radius(self):
        target = [0, 0, 0]
        self.spec['camera'].update(target=target, radius=[1e-12, 1e-12])
        for height in (1, -1, 0):
            self.spec['camera']['height'] = [height, height]
            for frame in range(4):
                with self.subTest(height=height, frame=frame):
                    camera = self.sample(frame)['camera']
                    x, y, z = camera['translation']
                    distance = math.hypot(x, y, z)
                    radius = math.hypot(x, z)
                    axes = camera3d_math.world_transform(camera)[:3, :3]
                    for actual, expected in zip(-axes[:, 2], (-x/distance, -y/distance, -z/distance)):
                        self.assertAlmostEqual(actual, expected, delta=1e-14)
                    for actual, expected in zip(axes[:, 0], (z/radius, 0, -x/radius)):
                        self.assertAlmostEqual(actual, expected, delta=1e-14)

    def test_camera_keeps_azimuth_when_horizontal_offset_rounds_away(self):
        orbit = self.spec['camera']
        orbit.update(target=[0, 0, 0], radius=[1e-9, 1e-9], height=[1, 1])
        x, _, z = self.sample(2)['camera']['translation']
        radius = math.hypot(x, z)

        orbit['target'] = [1e9, 0, 1e9]
        camera = self.sample(2)['camera']
        self.assertEqual(camera['translation'], [1e9, 1, 1e9])
        axes = camera3d_math.world_transform(camera)[:3, :3]
        for actual, expected in zip(-axes[:, 2], (0, -1, 0)):
            self.assertAlmostEqual(actual, expected, delta=1e-14)
        for actual, expected in zip(axes[:, 0], (z/radius, 0, -x/radius)):
            self.assertAlmostEqual(actual, expected, delta=1e-14)

        orbit['height'] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'coincides with target'):
            self.sample(2)

    def test_unrepresentable_placement_bounds(self):
        cases = [
            ([0, 1e9, 0], [1, 1e9, 1], [1, 1e-9, 1]),
            ([1e9, 0, 0], [1e9 + 1, 0, 1], [1e-9, 1, 1]),
            ([0, 0, 1e9], [1, 0, 1e9 + 1], [1, 1, 1e-9]),
            ([0, 1e308, 0], [1, 1e308, 1], [1, 1e308, 1]),
        ]
        for minimum, maximum, size in cases:
            with self.subTest(minimum=minimum, size=size):
                spec = copy.deepcopy(self.spec)
                spec['tabletop'] = {'min': minimum, 'max': maximum}
                spec['hero'] = {'min': [-2, -2, -2], 'max': [-1, -1, -1]}
                count = 1 if size[1] == 1e308 else 2
                spec['distractors'] = [{'id': str(i), 'size': size} for i in range(count)]
                with self.assertRaisesRegex(ValueError, 'could not place distractor'):
                    sampler.sample_frame(spec, seed=1, frame_index=0, max_attempts=4)

    def test_support_roundoff_preserves_reconstructed_faces(self):
        for surface, height in ((0.1, 0.5), (0.1, 0.4), (0.95, 0.2)):
            with self.subTest(surface=surface, height=height):
                self.spec['tabletop'] = {'min': [0, surface, 0], 'max': [1, surface, 1]}
                self.spec['hero'] = {'min': [0, -1, 0], 'max': [1, 0, 1]}
                self.spec['distractors'] = [{'id': 'box', 'size': [1, height, 1]}]
                result = sampler.sample_frame(self.spec, seed=1, frame_index=0, max_attempts=1)
                obj = result['distractors'][0]
                center = obj['translation'][1]
                bottom = obj['bounds']['min'][1]
                self.assertEqual(bottom, center - height / 2)
                self.assertAlmostEqual(bottom, surface, delta=math.ulp(center))
                self.assertEqual(obj['bounds']['max'][1], center + height / 2)

                # Even a one-float intrusion into the reconstructed box blocks placement.
                self.spec['hero']['max'][1] = math.nextafter(bottom, math.inf)
                with self.assertRaisesRegex(ValueError, 'within 1 attempts'):
                    sampler.sample_frame(self.spec, seed=1, frame_index=0, max_attempts=1)

    def test_center_must_be_inside_and_supported(self):
        for surface, height in ((1e9, 1.6e-7), (0.1, 1e16)):
            with self.subTest(surface=surface, height=height):
                self.spec['tabletop'] = {'min': [0, surface, 0], 'max': [1, surface, 1]}
                self.spec['hero'] = {'min': [-2, -2, -2], 'max': [-1, -1, -1]}
                self.spec['distractors'] = [{'id': 'box', 'size': [1, height, 1]}]
                with self.assertRaisesRegex(ValueError, 'within 4 attempts'):
                    sampler.sample_frame(self.spec, seed=1, frame_index=0, max_attempts=4)

    def test_reconstructed_faces_block_overlap_and_overhang(self):
        # The reconstructed far face is one float beyond surface + width.
        surface, width = 1e9, 3 * math.ulp(1e9)
        for axis in range(3):
            with self.subTest(axis=axis):
                minimum, maximum, size = [0, 0, 0], [1, 0, 1], [1, 1, 1]
                minimum[axis] = surface
                maximum[axis] = surface if axis == 1 else surface + width
                size[axis] = width
                self.spec['tabletop'] = {'min': minimum, 'max': maximum}
                self.spec['hero'] = {'min': [0, surface + width, 0], 'max': [1, surface + 1, 1]}
                self.spec['distractors'] = [{'id': 'box', 'size': size}]
                with self.assertRaisesRegex(ValueError, 'within 4 attempts'):
                    sampler.sample_frame(self.spec, seed=1, frame_index=0, max_attempts=4)

    def test_finite_camera_across_overflowing_height_span(self):
        self.spec['camera'].update(target=[0, 0, 0], radius=[1, 1], height=[-1e308, 1e308])
        for frame in range(4):
            camera = self.sample(frame)['camera']
            self.assertTrue(-1e308 <= camera['translation'][1] <= 1e308)
            self.assertTrue(all(map(math.isfinite, camera['rotation'])))

    def test_camera_aim_across_overflowing_vertical_offset(self):
        self.spec['camera'].update(target=[0, -1e308, 0], radius=[1, 1], height=[1e308, 1e308])
        camera = self.sample(0)['camera']
        axes = camera3d_math.world_transform(camera)[:3, :3]
        self.assertAlmostEqual(-axes[1, 2], -1)

    def test_finite_placement_across_overflowing_table_span(self):
        self.spec['tabletop'] = {'min': [-1e308, 0, -1e308], 'max': [1e308, 0, 1e308]}
        self.spec['distractors'] = [{'id': 'box', 'size': [1e307, 1, 1e307]}]
        obj = self.sample(0)['distractors'][0]
        for axis in (0, 2):
            self.assertTrue(-1e308 <= obj['bounds']['min'][axis] < obj['bounds']['max'][axis] <= 1e308)

    def test_large_finite_placement_center(self):
        for surface in (1e308, -1.1e308):
            with self.subTest(surface=surface):
                spec = copy.deepcopy(self.spec)
                spec['tabletop'] = {'min': [0, surface, 0], 'max': [1, surface, 1]}
                spec['hero'] = {'min': [-2, -2, -2], 'max': [-1, -1, -1]}
                spec['distractors'] = [{'id': 'large', 'size': [1, 1e307, 1]}]
                obj = sampler.sample_frame(spec, seed=1, frame_index=0)['distractors'][0]
                y = obj['translation'][1]
                self.assertTrue(math.isfinite(y))
                self.assertAlmostEqual(y / 1e308, (surface / 1e308) + 0.05)
                self.assertLessEqual(obj['bounds']['min'][1], y)
                self.assertLessEqual(y, obj['bounds']['max'][1])

    def test_rounded_fit_must_stay_on_table(self):
        for axis in (0, 2):
            with self.subTest(axis=axis):
                spec = copy.deepcopy(self.spec)
                minimum, maximum, size = [0, 0, 0], [1, 0, 1], [1, 1, 1]
                minimum[axis], maximum[axis], size[axis] = -1e16, 3, 10000000000000004
                spec['tabletop'] = {'min': minimum, 'max': maximum}
                spec['hero'] = {'min': [-2, -2, -2], 'max': [-1, -1, -1]}
                spec['distractors'] = [{'id': 'wide', 'size': size}]
                with self.assertRaisesRegex(ValueError, 'within 4 attempts'):
                    sampler.sample_frame(spec, seed=1, frame_index=0, max_attempts=4)

    def test_impossible_and_invalid(self):
        spec = copy.deepcopy(self.spec)
        spec['distractors'] = [{'id': 'huge', 'size': [10, 1, 10]}]
        with self.assertRaisesRegex(ValueError, 'place|fit'):
            sampler.sample_frame(spec, seed=1, frame_index=0, max_attempts=4)
        spec['distractors'] = [{'id': str(i), 'size': [4, 1, 4]} for i in range(2)]
        with self.assertRaisesRegex(ValueError, 'place|fit'):
            sampler.sample_frame(spec, seed=1, frame_index=0, max_attempts=4)
        for bad in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                sampler.sample_frame(self.spec, seed=1, frame_index=bad)
        spec = copy.deepcopy(self.spec)
        spec['materials']['paint']['roughness'] = [0.1, math.inf]
        with self.assertRaises(ValueError):
            sampler.sample_frame(spec, seed=1, frame_index=0)


if __name__ == '__main__':
    unittest.main()
