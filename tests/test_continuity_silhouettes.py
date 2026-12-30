"""Offline pixel comparison tests for explicitly pinned silhouette masks."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from continuity_silhouettes import compare_masks


def write_pgm(root, name, rows):
    height, width = len(rows), len(rows[0])
    payload = bytes(value for row in rows for value in row)
    data = f'P5\n{width} {height}\n255\n'.encode('ascii') + payload
    (root / name).write_bytes(data)
    return dict(subject='char-A', frame=7, view='camera-main', width=width,
                height=height, path=name, sha256=hashlib.sha256(data).hexdigest())


def mask(width, height, points):
    rows = [[0] * width for _ in range(height)]
    for x, y in points:
        rows[y][x] = 255
    return rows


def read_ppm(path):
    data = path.read_bytes()
    header, pixels = data.split(b'\n255\n', 1)
    parts = header.split()
    if parts[0] != b'P6':
        raise AssertionError('expected a binary RGB PPM')
    width, height = map(int, parts[1:3])
    if len(pixels) != width * height * 3:
        raise AssertionError('PPM payload length does not match its dimensions')
    return width, height, [tuple(pixels[i:i + 3]) for i in range(0, len(pixels), 3)]


class SilhouetteComparison(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / 'out'

    def tearDown(self):
        self.temp.cleanup()

    def compare(self, left_rows, right_rows, *, left_meta=None, right_meta=None):
        left = write_pgm(self.root, 'left.pgm', left_rows)
        right = write_pgm(self.root, 'right.pgm', right_rows)
        if left_meta:
            left.update(left_meta)
        if right_meta:
            right.update(right_meta)
        return compare_masks(self.root, left, right, self.output)

    def test_identical_shapes_report_exact_overlap_and_original_bounds(self):
        points = {(1, 1), (2, 1), (1, 2), (2, 2)}
        result = self.compare(mask(5, 4, points), mask(5, 4, points))
        self.assertEqual(result['status'], 'comparable')
        metrics = result['metrics']
        self.assertEqual(metrics['iou'], 1.0)
        self.assertEqual(metrics['gained_pixels'], 0)
        self.assertEqual(metrics['lost_pixels'], 0)
        self.assertEqual(metrics['bounds'], {'left': [1, 1, 2, 2], 'right': [1, 1, 2, 2]})
        self.assertEqual(metrics['centroid_displacement'], [0.0, 0.0])

    def test_known_translation_reports_gained_lost_and_centroid_in_image_coordinates(self):
        left = mask(7, 5, {(1, 1), (2, 1), (1, 2), (2, 2)})
        right = mask(7, 5, {(2, 1), (3, 1), (2, 2), (3, 2)})
        metrics = self.compare(left, right)['metrics']
        self.assertAlmostEqual(metrics['iou'], 1 / 3)
        self.assertEqual(metrics['gained_pixels'], 2)
        self.assertEqual(metrics['lost_pixels'], 2)
        self.assertEqual(metrics['centroid_displacement'], [1.0, 0.0])

    def test_missing_limb_and_disjoint_silhouettes_are_measured_without_alignment(self):
        full = {(1, 1), (2, 1), (1, 2), (2, 2), (4, 2)}
        missing = full - {(4, 2)}
        metrics = self.compare(mask(6, 4, full), mask(6, 4, missing))['metrics']
        self.assertEqual(metrics['gained_pixels'], 0)
        self.assertEqual(metrics['lost_pixels'], 1)
        self.assertEqual(metrics['iou'], 0.8)

        disjoint = self.compare(mask(6, 4, {(0, 0)}), mask(6, 4, {(5, 3)}))['metrics']
        self.assertEqual(disjoint['iou'], 0.0)
        self.assertEqual(disjoint['centroid_displacement'], [5.0, 3.0])

    def test_empty_coverage_is_explicit_and_metrics_do_not_divide_by_zero(self):
        result = self.compare(mask(3, 2, set()), mask(3, 2, set()))
        self.assertEqual(result['status'], 'empty')
        self.assertIsNone(result['metrics']['iou'])

    def test_mismatched_dimensions_and_subject_or_view_are_incompatible(self):
        left = write_pgm(self.root, 'left.pgm', mask(3, 2, {(0, 0)}))
        other_size = write_pgm(self.root, 'other.pgm', mask(4, 2, {(0, 0)}))
        result = compare_masks(self.root, left, other_size, self.output)
        self.assertEqual(result['status'], 'incompatible')

        for field, value in [('subject', 'char-B'), ('view', 'camera-side')]:
            changed = dict(left)
            changed[field] = value
            result = compare_masks(self.root, left, changed, self.output)
            self.assertEqual(result['status'], 'incompatible', field)

    def test_frames_are_explicit_but_can_differ_for_a_temporal_pair(self):
        left = write_pgm(self.root, 'left.pgm', mask(3, 2, {(0, 0)}))
        right = write_pgm(self.root, 'right.pgm', mask(3, 2, {(1, 0)}))
        right['frame'] = 8
        result = compare_masks(self.root, left, right, self.output)
        self.assertEqual(result['status'], 'comparable')
        self.assertEqual(result['inputs']['left']['frame'], 7)
        self.assertEqual(result['inputs']['right']['frame'], 8)

    def test_changed_input_bytes_fail_the_hash_check(self):
        left = write_pgm(self.root, 'left.pgm', mask(3, 2, {(0, 0)}))
        right = write_pgm(self.root, 'right.pgm', mask(3, 2, {(0, 0)}))
        (self.root / 'right.pgm').write_bytes((self.root / 'right.pgm').read_bytes() + b'changed')
        with self.assertRaises(ValueError):
            compare_masks(self.root, left, right, self.output)

    def test_missing_mask_coverage_is_explicit(self):
        left = write_pgm(self.root, 'left.pgm', mask(3, 2, {(0, 0)}))
        missing = dict(left, available=False, path=None, sha256=None)
        result = compare_masks(self.root, left, missing, self.output)
        self.assertEqual(result['status'], 'missing')

    def test_overlay_side_by_side_and_report_hashes_match_independent_bytes(self):
        left_rows = mask(3, 2, {(0, 0), (1, 0)})
        right_rows = mask(3, 2, {(1, 0), (2, 1)})
        result = self.compare(left_rows, right_rows)
        report_path = self.output / 'report.json'
        persisted = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(result, persisted)
        artifacts = result['outputs']
        for key, filename in [('overlay', 'overlay.ppm'), ('side_by_side', 'side-by-side.ppm')]:
            path = self.output / filename
            self.assertEqual(artifacts[key]['path'], filename)
            self.assertEqual(artifacts[key]['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

        # Verify the overlay's actual RGB pixels independently from its PPM bytes.
        width, height, pixels = read_ppm(self.output / 'overlay.ppm')
        self.assertEqual((width, height), (3, 2))
        self.assertEqual(pixels, [
            (255, 0, 0),   # left-only
            (255, 255, 0), # shared
            (0, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (0, 0, 255),   # right-only
        ])

    def test_report_links_input_hashes_and_does_not_claim_identity(self):
        left = write_pgm(self.root, 'left.pgm', mask(2, 2, {(0, 0)}))
        right = write_pgm(self.root, 'right.pgm', mask(2, 2, {(0, 0)}))
        result = compare_masks(self.root, left, right, self.output)
        self.assertEqual(result['inputs']['left']['sha256'], left['sha256'])
        self.assertEqual(result['inputs']['right']['sha256'], right['sha256'])
        self.assertFalse(result['identity_approved'])


if __name__ == '__main__':
    unittest.main()
