"""Ownership conflict reports use source-space binary membership and source alpha."""
import json
import sys
from pathlib import Path
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_conflicts import analyze_conflicts
from character_decomposition import create_decomposition, recompose
from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture


def mask(size, points):
    result = Image.new('L', size)
    pixels = result.load()
    for x, y in points:
        pixels[x, y] = 255
    return result


class DecompositionConflictTests(unittest.TestCase):
    def test_three_way_overlap_counts_unique_contested_pixels_and_pairwise_regions(self):
        source = Image.new('RGBA', (8, 5), (20, 40, 60, 255))
        foreground = mask(source.size, {(x, y) for y in range(5) for x in range(8)})
        candidates = [
            {'id': 'a', 'z_index': 1, 'mask': mask(source.size, {(1, 1), (2, 1), (3, 1)})},
            {'id': 'b', 'z_index': 2, 'mask': mask(source.size, {(2, 1), (3, 1), (4, 1)})},
            {'id': 'c', 'z_index': 3, 'mask': mask(source.size, {(3, 1), (5, 1)})},
        ]
        result = analyze_conflicts(source, foreground, candidates)
        self.assertEqual(result['evidence'], 'ownership-evidence')
        self.assertEqual(result['ownership_rule'], 'frontmost-z-then-id')
        self.assertEqual(result['contested_pixels'], 2)  # union {2,1}, {3,1}, not pair sum 4
        self.assertEqual({tuple(pair['ids']): pair['contested_pixels'] for pair in result['pairs']},
                         {('a', 'b'): 2, ('a', 'c'): 1, ('b', 'c'): 1})
        self.assertEqual(result['regions'], [[2, 1, 4, 2]])

    def test_equal_priorities_use_id_tiebreak_and_report_fully_displaced_candidate(self):
        source = Image.new('RGBA', (4, 3), (100, 30, 5, 255))
        foreground = mask(source.size, {(1, 1), (2, 1)})
        candidates = [
            {'id': 'zeta', 'z_index': 7, 'mask': mask(source.size, {(1, 1)})},
            {'id': 'alpha', 'z_index': 7, 'mask': mask(source.size, {(1, 1)})},
        ]
        result = analyze_conflicts(source, foreground, candidates)
        by_id = {item['id']: item for item in result['candidates']}
        self.assertEqual(by_id['zeta']['effective_pixels'], 1)
        self.assertFalse(by_id['zeta']['fully_displaced'])
        self.assertEqual(by_id['alpha']['effective_pixels'], 0)
        self.assertTrue(by_id['alpha']['fully_displaced'])
        self.assertEqual(result['contested_pixels'], 1)

    def test_effective_totals_match_extraction_and_recompose_exactly(self):
        import tempfile
        import decomposition_masks
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            fixture = make_fixture(home / 'art', 'alpha')
            root = home / 'decomposition'
            manifest = create_decomposition(fixture.source, root, annotations=fixture.annotation,
                                            origin=FIXTURE_ORIGIN, fixture=True)
            annotation = json.loads(fixture.annotation.read_text(encoding='utf-8'))
            with Image.open(fixture.source) as opened:
                source = opened.convert('RGBA')
            with Image.open(root / manifest['foreground']['mask']['path']) as opened:
                foreground = opened.convert('L')
            report = analyze_conflicts(source, foreground, [
                {'id': item['id'], 'z_index': item['z_index'],
                 'mask': decomposition_masks.decode_mask(item['mask'], source.size, base=fixture.source.parent)}
                for item in annotation['components']
            ])
            extracted = {item['id']: item for item in manifest['components']}
            for candidate in report['candidates']:
                with Image.open(root / extracted[candidate['id']]['mask']['path']) as opened:
                    extracted_mask = opened.convert('L')
                self.assertEqual(candidate['effective_pixels'], extracted_mask.histogram()[255])
            unassigned_total = 0
            for item in manifest['components']:
                if item['category'] == 'unassigned':
                    with Image.open(root / item['mask']['path']) as opened:
                        unassigned_total += opened.convert('L').histogram()[255]
            self.assertEqual(report['unassigned_pixels'], unassigned_total)
            self.assertEqual(report['contested_pixels'],
                             manifest['extensions']['segmentation_diagnostics']['proposal_overlap_pixels'])
            with Image.open(root / 'foreground.png') as opened:
                expected = opened.convert('RGBA')
            self.assertEqual(recompose(root, manifest).tobytes(), expected.tobytes())

    def test_one_pixel_outline_and_disconnected_islands_keep_source_coordinates(self):
        source = Image.new('RGBA', (10, 8), (1, 2, 3, 255))
        foreground = mask(source.size, {(x, y) for y in range(8) for x in range(10)})
        outline = {(x, 2) for x in range(2, 7)}
        islands = {(4, 2), (8, 6)}
        result = analyze_conflicts(source, foreground, [
            {'id': 'outline', 'z_index': 0, 'mask': mask(source.size, outline)},
            {'id': 'islands', 'z_index': 1, 'mask': mask(source.size, islands)},
        ])
        pair = result['pairs'][0]
        self.assertEqual(pair['contested_pixels'], 1)
        self.assertEqual(pair['regions'], [[4, 2, 5, 3]])
        self.assertEqual(result['regions'], [[4, 2, 5, 3]])

    def test_outside_foreground_is_clipped_and_unassigned_is_separate_mask(self):
        source = Image.new('RGBA', (5, 3), (0, 0, 0, 255))
        foreground = mask(source.size, {(1, 1), (2, 1), (3, 1)})
        candidate = mask(source.size, {(0, 0), (1, 1)})
        result = analyze_conflicts(source, foreground, [
            {'id': 'edge', 'z_index': 0, 'mask': candidate},
        ])
        record = result['candidates'][0]
        self.assertEqual(record['proposed_pixels'], 2)
        self.assertEqual(record['foreground_clipped_pixels'], 1)
        self.assertEqual(record['effective_pixels'], 1)
        self.assertEqual(result['unassigned_pixels'], 2)
        self.assertEqual(result['unassigned_mask'].getpixel((2, 1)), 255)
        self.assertEqual(result['unassigned_mask'].getpixel((0, 0)), 0)

    def test_fractional_source_alpha_is_counted_separately_from_binary_membership(self):
        source = Image.new('RGBA', (3, 1))
        source.putdata([(30, 20, 10, 0), (30, 20, 10, 96), (30, 20, 10, 255)])
        foreground = mask(source.size, {(0, 0), (1, 0), (2, 0)})
        result = analyze_conflicts(source, foreground, [
            {'id': 'proposal', 'z_index': 0,
             'mask': mask(source.size, {(0, 0), (1, 0), (2, 0)})},
        ])
        record = result['candidates'][0]
        self.assertEqual(record['proposed_pixels'], 3)
        self.assertEqual(record['effective_pixels'], 3)
        self.assertEqual(record['source_alpha_fractional_pixels'], 1)
        self.assertEqual(result['unassigned_pixels'], 0)


if __name__ == '__main__':
    unittest.main()
