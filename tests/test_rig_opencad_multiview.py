"""Metric multi-view blueprint sheet contracts."""
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
import opencad_blueprint as blueprint

SVG = '{http://www.w3.org/2000/svg}'


def stepped_bracket():
    """Two asymmetric blocks in canonical metres."""
    vertices, faces = [], []
    boxes = [((0, 0, 0), (.006, .002, .002)),
             ((.002, .002, .001), (.004, .005, .004))]
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for lo, hi in boxes:
        base = len(vertices)
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        vertices.extend(((x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
                         (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)))
        for a, b, c, d in quads:
            faces.extend(((base+a, base+b, base+c), (base+a, base+c, base+d)))
    return Mesh('stepped', np.asarray(vertices), np.asarray(faces), name='Bracket')


def parse_sheet(**kwargs):
    source = blueprint.blueprint_sheet_svg(stepped_bracket(), **kwargs)
    return source, ET.fromstring(source)


class MultiViewBlueprintTests(unittest.TestCase):
    def test_large_cube_views_fit_their_cells_and_sheet(self):
        vertices = np.array([(x, y, z) for z in (0, .1)
                             for y in (0, .1) for x in (0, .1)])
        faces = np.array([(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6),
                          (0, 1, 5), (0, 5, 4), (1, 3, 7), (1, 7, 5),
                          (3, 2, 6), (3, 6, 7), (2, 0, 4), (2, 4, 6)])
        cube = Mesh('cube', vertices, faces, name='Cube')
        for projection in ('first-angle', 'third-angle'):
            with self.subTest(projection=projection):
                root = ET.fromstring(blueprint.blueprint_sheet_svg(cube, projection=projection))
                _, _, sheet_w, sheet_h = map(float, root.get('viewBox').split())
                groups = root.findall('./%sg' % SVG)
                origins = [tuple(map(float, g.get('transform')[10:-1].split())) for g in groups]
                xs, ys = sorted({x for x, _ in origins}), sorted({y for _, y in origins})
                cell_x, cell_y = xs[1] - xs[0], ys[1] - ys[0]
                bounds = []
                for group, (x, y) in zip(groups, origins):
                    lines = group.findall('./%sline' % SVG)
                    self.assertTrue(lines)
                    px = [x + float(line.get(k)) for line in lines for k in ('x1', 'x2')]
                    py = [y + float(line.get(k)) for line in lines for k in ('y1', 'y2')]
                    left, right, top, bottom = min(px), max(px), min(py), max(py)
                    for text in group.findall('./%stext' % SVG):
                        if text.get('class') == 'dimension':
                            bottom = max(bottom, y + float(text.get('y')) + float(text.get('font-size')))
                    self.assertGreaterEqual(left, x)
                    self.assertGreaterEqual(top, y)
                    self.assertLessEqual(right, x + cell_x)
                    self.assertLessEqual(bottom, y + cell_y)
                    self.assertLessEqual(right, sheet_w)
                    self.assertLessEqual(bottom, sheet_h)
                    bounds.append((left, right, top, bottom))
                for i, a in enumerate(bounds):
                    for b in bounds[i + 1:]:
                        self.assertTrue(a[1] <= b[0] or b[1] <= a[0] or
                                        a[3] <= b[2] or b[3] <= a[2])

    def test_unused_vertices_do_not_change_sheet(self):
        item = stepped_bracket()
        vertices = np.vstack((item.positions, [(10, 0, 1e12), (-1e9, 2e9, -3e9)]))
        with_unused = Mesh('stepped', vertices, item.triangles, name='Bracket')
        for projection in ('first-angle', 'third-angle'):
            with self.subTest(projection=projection):
                self.assertEqual(blueprint.blueprint_sheet_svg(item, projection=projection),
                                 blueprint.blueprint_sheet_svg(with_unused, projection=projection))

    def test_metric_views_and_first_third_angle_placement(self):
        _, third = parse_sheet(part_info={'title': 'Bracket'})
        _, first = parse_sheet(part_info={'title': 'Bracket'}, projection='first-angle')
        groups3 = {g.get('data-view'): g for g in third.findall('.//%sg' % SVG)}
        groups1 = {g.get('data-view'): g for g in first.findall('.//%sg' % SVG)}
        self.assertEqual(set(groups3), {'front', 'top', 'right', 'isometric'})
        self.assertEqual(set(groups1), set(groups3))

        def center(group):
            coords = [float(line.get(k)) for line in group.findall('.//%sline' % SVG)
                      for k in ('x1', 'x2', 'y1', 'y2')]
            tx, ty = map(float, group.get('transform')[len('translate('):-1].split())
            return ((min(coords[0::2]) + max(coords[0::2])) / 2 + tx,
                    (min(coords[1::2]) + max(coords[1::2])) / 2 + ty)
        t, f = ({key: center(value) for key, value in groups.items()} for groups in (groups3, groups1))
        self.assertLess(t['top'][1], t['front'][1])
        self.assertGreater(t['right'][0], t['front'][0])
        self.assertGreater(f['top'][1], f['front'][1])
        self.assertLess(f['right'][0], f['front'][0])
        self.assertTrue(all(g.findall('.//%sline' % SVG) for g in groups3.values()))
        cell = (float(groups3['right'].get('transform').split('(', 1)[1].split()[0]) -
                float(groups3['front'].get('transform').split('(', 1)[1].split()[0]))

        # The views use independent orthonormal bases: front is X by Z,
        # top is X by Y, and right is Y by Z, all at the same mm scale.
        def extents(group):
            points = [(float(line.get(k)), float(line.get(v)))
                      for line in group.findall('.//%sline' % SVG)
                      for k, v in (('x1','y1'), ('x2','y2'))]
            return (max(x for x, _ in points) - min(x for x, _ in points),
                    max(y for _, y in points) - min(y for _, y in points))
        self.assertEqual(extents(groups3['front']), (6.0, 4.0))
        self.assertEqual(extents(groups3['top']), (6.0, 5.0))
        self.assertEqual(extents(groups3['right']), (5.0, 4.0))
        for group in groups3.values():
            bottom = max(float(text.get('y')) + float(text.get('font-size'))
                         for text in group.findall('.//%stext' % SVG)
                         if text.get('class') == 'dimension')
            self.assertLess(bottom, cell)

        def has_length(group, length):
            return any(abs(((float(line.get('x2'))-float(line.get('x1')))**2 +
                            (float(line.get('y2'))-float(line.get('y1')))**2) ** .5 - length) < 1e-8
                       for line in group.findall('.//%sline' % SVG))
        self.assertTrue(has_length(groups3['front'], 6.0))
        self.assertTrue(has_length(groups3['top'], 6.0))
        self.assertTrue(has_length(groups3['right'], 3.0))

        labels = {e.text for e in third.findall('.//%stext' % SVG)}
        self.assertTrue({'FRONT', 'TOP', 'RIGHT', 'ISOMETRIC'} <= labels)
        dims = ' '.join(e.text or '' for e in third.findall('.//%stext' % SVG))
        self.assertIn('6 mm', dims)
        self.assertIn('5 mm', dims)
        self.assertIn('4 mm', dims)

    def test_visible_and_hidden_edges_and_legacy_entrypoint(self):
        _, root = parse_sheet()
        front = next(g for g in root.findall('.//%sg' % SVG) if g.get('data-view') == 'front')
        lines = front.findall('.//%sline' % SVG)
        self.assertTrue(any('stroke-dasharray' not in line.attrib for line in lines))
        self.assertTrue(any('stroke-dasharray' in line.attrib for line in lines))
        legacy = ET.fromstring(blueprint.blueprint_svg(stepped_bracket()))
        self.assertTrue(legacy.findall('.//%sline' % SVG))

    def test_title_escaping_long_labels_and_determinism(self):
        info = {'title': 'A very long bracket <front & top>', 'part_number': 'P&<42>',
                'material': 'Steel & alloy', 'revision': 'R<1>'}
        source, root = parse_sheet(part_info=info)
        self.assertEqual(source, blueprint.blueprint_sheet_svg(stepped_bracket(), part_info=info))
        title = next(e for e in root.findall('.//%stext' % SVG) if e.get('class') == 'title-block')
        self.assertIn(info['title'], title.text)
        self.assertIn(info['part_number'], title.text)
        self.assertIn('&amp;', source)
        self.assertIn('&lt;', source)
        self.assertLessEqual(float(title.get('x')) + float(title.get('textLength')),
                             float(root.get('width')[:-2]))

    def test_work_budget_is_applied_across_views(self):
        item = stepped_bracket()
        original = blueprint._MAX_PAIRS
        try:
            # The legacy +Z view has fewer than 1200 selected-edge pairs;
            # four full view passes over all indexed edges exceed the same cap.
            blueprint._MAX_PAIRS = 1200
            self.assertIsNotNone(ET.fromstring(blueprint.blueprint_svg(item)))
            with self.assertRaisesRegex(ValueError, 'work limit'):
                blueprint.blueprint_sheet_svg(item)
        finally:
            blueprint._MAX_PAIRS = original


if __name__ == '__main__':
    unittest.main()
