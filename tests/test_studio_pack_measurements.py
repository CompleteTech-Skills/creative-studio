"""Measured pack rows feed the existing pack comparator without invented data."""
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import studio_pack_measurements as measurements
import studio_pack_regression as regression
import studio_provenance_ledger as provenance


def profile():
    return {'schema_version': 1, 'id': 'pack-test',
            'layout': {'columns': 3, 'cell_width': 8, 'cell_height': 8},
            'states': [{'id': 'idle', 'frames': 2, 'durations': [100, 100], 'purpose': 'still'},
                       {'id': 'once', 'frames': 3, 'durations': [100, 100, 100], 'purpose': 'one shot',
                        'playback': {'mode': 'once'}}]}


def atlas(size=(4, 4), color=(255, 0, 0, 255), *, hidden_rgb=None):
    image = Image.new('RGBA', (24, 16))
    ImageDraw.Draw(image).rectangle((1, 1, size[0], size[1]), fill=color)
    ImageDraw.Draw(image).rectangle((9, 1, 8 + size[0], size[1]), fill=color)
    ImageDraw.Draw(image).rectangle((1, 9, size[0], 8 + size[1]), fill=color)
    ImageDraw.Draw(image).rectangle((9, 9, 8 + size[0], 8 + size[1]), fill=color)
    ImageDraw.Draw(image).rectangle((17, 9, 16 + size[0], 8 + size[1]), fill=color)
    if hidden_rgb is not None:
        image.putpixel((0, 0), (*hidden_rgb, 0))
    return image


class PackMeasurements(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ledger_root = self.root / 'lineage'
        self.ledger_root.mkdir()
        (self.ledger_root / 'source.bin').write_bytes(b'source')
        self.artifact = self.ledger_root / 'artifact.bin'
        self.artifact.write_bytes(b'output')
        self.ledger = self.root / 'ledger.jsonl'
        provenance.record(self.ledger, self.ledger_root, request={'task': 'pack'}, seed=1,
                          references=[{'path': 'source.bin', 'origin': 'fixture'}],
                          transforms={}, outputs=['artifact.bin'])
        self.rig = self.root / 'native-rig'
        self.rig.mkdir()

    def character(self, image=None, *, rubric_failures=None, rig_root=None):
        return {'identity': 'fox', 'atlas': image if image is not None else atlas(),
                'profile': profile(), 'reference_palette': [(255, 0, 0)],
                'rig_root': rig_root or self.rig, 'ledger': self.ledger,
                'provenance_root': self.ledger_root,
                'rubric_failures': list(rubric_failures or [])}

    @staticmethod
    def fake_rig(meshes=2, bones=3):
        return SimpleNamespace(geometry=SimpleNamespace(meshes=[object() for _ in range(meshes)]),
                               skeleton={'bones': [object() for _ in range(bones)]})

    def measure(self, records, inventories=None):
        inventory = iter(inventories or [self.fake_rig()] * len(records))
        with mock.patch.object(measurements, '_load_rig', side_effect=lambda *_a, **_k: next(inventory)):
            return measurements.measure_pack(records)

    def test_module_import_does_not_load_optional_rig_dependencies(self):
        script = """import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'rig_models':
        raise ImportError('rig dependency intentionally unavailable')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import studio_pack_measurements
"""
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT / 'scripts',
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_measured_rows_detect_regressions_and_stale_provenance(self):
        baseline = self.measure([self.character()])[0]
        cases = [(self.character(atlas((2, 2))), self.fake_rig(), 'bbox_area_ratio'),
                 (self.character(atlas(color=(0, 0, 255, 255))), self.fake_rig(), 'palette_distance'),
                 (self.character(), self.fake_rig(meshes=3), 'mesh_count')]
        tolerances = {'bbox_area_ratio': 0.01, 'palette_distance': 0.01,
                      'frame_diff_variance': 0, 'mesh_count': 0, 'bone_count': 0}
        for record, inventory, metric in cases:
            current = self.measure([record], [inventory])
            result = regression.compare_pack(current, [baseline], tolerances)
            self.assertEqual(result['status'], 'fail')
            self.assertIn(metric, result['rows'][0]['regressions'])
            self.assertIn(metric, regression.render_markdown(result))
        self.artifact.write_bytes(b'changed output')
        stale = self.measure([self.character()])[0]
        result = regression.compare_pack([stale], [baseline], tolerances)
        self.assertEqual(result['status'], 'fail')
        self.assertTrue(result['rows'][0]['provenance_failures'])
        self.assertIn('provenance:', regression.render_markdown(result))

    def test_rubric_findings_are_preserved(self):
        row = self.measure([self.character(rubric_failures=['silhouette review failed'])])[0]
        self.assertEqual(row['rubric_failures'], ['silhouette review failed'])
        limits = {key: 0 for key in regression.METRICS}
        result = regression.compare_pack([row], [row], limits)
        self.assertEqual(result['status'], 'fail')
        self.assertIn('silhouette review failed', regression.render_markdown(result))

    def test_incomplete_inputs_and_empty_pack_are_rejected(self):
        for key in ('atlas', 'profile', 'reference_palette', 'rig_root', 'ledger', 'provenance_root'):
            bad = self.character()
            del bad[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                measurements.measure_pack([bad])
        with self.assertRaises(ValueError):
            measurements.measure_pack([])
        no_motion_profile = profile()
        for state in no_motion_profile['states']:
            state['frames'] = 1
            state['durations'] = [100]
        with self.assertRaisesRegex(ValueError, 'frame comparisons'):
            measurements.measure_pack([{**self.character(), 'profile': no_motion_profile}])
        with self.assertRaisesRegex(ValueError, 'no visible pixels'):
            self.measure([self.character(Image.new('RGBA', (24, 16)))], [self.fake_rig()])

    def test_empty_profile_and_rig_paths_are_rejected(self):
        for key in ('profile', 'rig_root'):
            for value in ('', '   '):
                with self.subTest(key=key, value=value):
                    record = {**self.character(), key: value}
                    with mock.patch.object(measurements, '_load_rig', return_value=self.fake_rig()):
                        with self.assertRaisesRegex(ValueError, key):
                            measurements.measure_pack([record])

    def test_hidden_rgb_and_unused_cells_do_not_change_visible_metrics(self):
        clean = self.measure([self.character()])[0]['metrics']
        hidden = self.measure([self.character(atlas(hidden_rgb=(7, 19, 31)))])[0]['metrics']
        self.assertEqual(clean['bbox_area_ratio'], hidden['bbox_area_ratio'])
        self.assertEqual(clean['palette_distance'], hidden['palette_distance'])
        self.assertEqual(clean['frame_diff_variance'], hidden['frame_diff_variance'])
        unused_atlas = atlas()
        ImageDraw.Draw(unused_atlas).rectangle((17, 1, 23, 7), fill=(0, 255, 0, 255))
        unused = self.measure([self.character(unused_atlas)])[0]['metrics']
        self.assertEqual(clean['frame_diff_variance'], unused['frame_diff_variance'])
        self.assertEqual(clean['bbox_area_ratio'], unused['bbox_area_ratio'])

    def test_measurement_supports_pillow_without_flattened_data(self):
        image_class = Image.Image
        flattened_data = getattr(image_class, 'get_flattened_data', None)
        if flattened_data is not None:
            delattr(image_class, 'get_flattened_data')
        try:
            result = self.measure([self.character()])[0]
        finally:
            if flattened_data is not None:
                image_class.get_flattened_data = flattened_data
        self.assertGreater(result['metrics']['bbox_area_ratio'], 0)

    def test_one_shot_variance_uses_all_pairs_without_loop_wrap(self):
        image = atlas(color=(0, 0, 0, 255))
        draw = ImageDraw.Draw(image)
        for column, value in enumerate((0, 128, 255)):
            draw.rectangle((column * 8, 8, column * 8 + 7, 15),
                           fill=(value, value, value, 255))
        states = measurements.measure_atlas(image, profile())['states']
        temporal = states[1]['temporal']
        all_pairs = [item['delta'] for item in temporal['pairwise']]
        adjacent = temporal['adjacent_delta']
        self.assertEqual(len(all_pairs), 3)
        self.assertEqual(len(adjacent), 2)
        loop_deltas = states[0]['temporal']['adjacent_delta']
        expected = statistics.pvariance(loop_deltas + all_pairs)
        adjacent_only = statistics.pvariance(loop_deltas + adjacent)
        measured = self.measure([self.character(image)])
        self.assertEqual(measured[0]['metrics']['frame_diff_variance'], expected)
        self.assertNotEqual(expected, adjacent_only)


if __name__ == '__main__':
    unittest.main()
