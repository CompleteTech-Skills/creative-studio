"""Offline sweep planning and contact-sheet checks."""
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geonodes_sweep import plan_sweep, compose_contact_sheet


class SweepTests(unittest.TestCase):
    def test_sorted_cartesian_product_and_cap(self):
        expected = [dict(a=a, z=z) for a in (1, 2) for z in (9, 8, 7)]
        self.assertEqual(plan_sweep({'z': [9, 8, 7], 'a': [1, 2]}), expected)
        self.assertEqual(plan_sweep({'a': [1, 2], 'z': [9, 8, 7]}), expected)
        for matrix, cap in (({'a': list(range(26))}, 25), ({'a': [1, 2], 'b': [1, 2, 3]}, 5),
                            ({'a': []}, 25), ({}, 25), ({'a': [float('nan')]}, 25),
                            ({'a': [[0, float('inf')]]}, 25), ({'a': [1]}, 26),
                            ({'a': [1, 1]}, 25), ({'a': [1]}, True)):
            with self.subTest(matrix=matrix, cap=cap), self.assertRaises(ValueError):
                plan_sweep(matrix, max_variants=cap)
        self.assertEqual(len(plan_sweep({'a': list(range(25))})), 25)

    def test_shuffled_results_grid_pixels_and_partial_row(self):
        plan = plan_sweep({'z': [9, 8, 7], 'a': [1, 2]})
        colors = [(20 + i * 30, 0, 0) for i in range(6)]
        results = [dict(parameters=p, triangles=100 + i, image=Image.new('RGB', (100, 32), colors[i]))
                   for i, p in enumerate(plan)]
        sheet, grid = compose_contact_sheet(plan, list(reversed(results)), columns=4)
        self.assertEqual(len(grid), 6)
        for i, cell in enumerate(grid):
            self.assertEqual(cell, dict(row=i // 4, column=i % 4, parameters=plan[i], triangles=100+i))
            self.assertEqual(sheet.getpixel(((i % 4)*100+50, (i // 4)*(sheet.height//2)+16)), colors[i])
        self.assertEqual(sheet.getpixel((350, sheet.height//2+16)), (255, 255, 255))
        self.assertTrue(any(pixel != (255, 255, 255)
                            for pixel in sheet.crop((0, 32, 100, 56)).get_flattened_data()))
        sheet.close()
        for result in results:
            result['image'].close()

    def test_missing_duplicate_bad_results_and_bounds(self):
        plan = plan_sweep({'x': [1, 2]})
        image = Image.new('RGB', (100, 32))
        results = [dict(parameters=p, triangles=i, image=image) for i, p in enumerate(plan)]
        for bad in (results[:1], [results[0], results[0]],
                    [results[0], dict(results[1], triangles=None)],
                    [results[0], dict(results[1], triangles=-1)],
                    [results[0], dict(results[1], image=None)],
                    [results[0], dict(results[1], image=Image.new('RGB', (99, 32)))],
                    results + [results[0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compose_contact_sheet(plan, bad)
        for columns in (0, 26, True):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                compose_contact_sheet(plan, results, columns=columns)
        image.close()

    def test_canvas_and_label_bounds(self):
        plan = plan_sweep({'x': [1]})
        for size, triangles in (((8193, 1), 1), ((100, 1), 10**100)):
            image = Image.new('RGB', size)
            with self.subTest(size=size, triangles=triangles), self.assertRaises(ValueError):
                compose_contact_sheet(plan, [dict(parameters=plan[0], image=image, triangles=triangles)])
            image.close()


if __name__ == '__main__':
    unittest.main()
