import sys
import unittest
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from opencad_blueprint import blueprint_svg


def mesh(vertices, triangles):
    return Mesh('test', np.array(vertices, dtype=float), np.array(triangles, dtype=int))


def segments(svg):
    root = ET.fromstring(svg)
    ns = {'s': 'http://www.w3.org/2000/svg'}
    result = []
    for line in root.findall('.//s:line', ns):
        if line.get('class') != 'edge':
            continue
        points = tuple(round(float(line.get(k)), 5) for k in ('x1', 'y1', 'x2', 'y2'))
        result.append((points, 'stroke-dasharray' in line.attrib))
        assert float(line.get('stroke-width')) <= 1
    return root, result


class BlueprintTests(unittest.TestCase):
    def test_box_dimensions_and_no_diagonal(self):
        vertices = [(0,0,0), (2,0,0), (2,1,0), (0,1,0),
                    (0,0,1), (2,0,1), (2,1,1), (0,1,1)]
        triangles = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),
                     (0,1,5),(0,5,4),(1,2,6),(1,6,5),
                     (2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        item = mesh(vertices, triangles)
        svg = blueprint_svg(item)
        self.assertEqual(svg, blueprint_svg(item))
        root, lines = segments(svg)
        text = ' '.join(root.itertext())
        self.assertIn('2000 mm', text)
        self.assertIn('1000 mm', text)
        self.assertTrue(lines)
        self.assertTrue(all(p[0] == p[2] or p[1] == p[3] for p, _ in lines))
        self.assertTrue(any(not hidden for _, hidden in lines))
        expected = {
            frozenset(((0, 0), (2000, 0))),
            frozenset(((0, 1000), (2000, 1000))),
            frozenset(((0, 0), (0, 1000))),
            frozenset(((2000, 0), (2000, 1000))),
        }
        for faces in (triangles, [tuple(reversed(f)) for f in triangles]):
            with self.subTest(reversed_winding=faces is not triangles):
                _, lines = segments(blueprint_svg(mesh(vertices, faces), crease_angle_deg=100))
                visible = {frozenset(((p[0], p[1]), (p[2], p[3])))
                           for p, hidden in lines if not hidden}
                self.assertEqual(visible, expected)

    def test_opposite_hidden_boundaries_share_one_dash_pattern(self):
        vertices = [(1,5,0), (9,5,0), (9,5,1), (1,5,1),
                    (0,0,2), (10,0,2), (10,10,2), (0,10,2)]
        faces = [(0,1,2), (0,2,3), (4,5,6), (4,6,7)]
        root, lines = segments(blueprint_svg(mesh(np.array(vertices) * .001, faces)))
        middle = [(p, hidden) for p, hidden in lines if p[1] == p[3] == 5]
        self.assertEqual(middle, [((1, 5, 9, 5), True)])
        dashed = root.findall("{*}line[@stroke-dasharray]")
        self.assertEqual(len(dashed), 1)
        self.assertEqual(dashed[0].get('stroke-dasharray'), '2,2')

    def test_subdivided_hidden_edge_has_continuous_dashes(self):
        vertices = [(1,5,0), (4,5,0), (9,5,0), (4,7,0),
                    (0,0,2), (10,0,2), (10,10,2), (0,10,2)]
        faces = [(0,1,3), (1,2,3), (4,5,6), (4,6,7)]
        _, lines = segments(blueprint_svg(mesh(np.array(vertices) * .001, faces)))
        middle = [(p, hidden) for p, hidden in lines if p[1] == p[3] == 5]
        self.assertEqual(middle, [((1, 5, 9, 5), True)])

    def test_overlapping_diagonals_give_visible_middle_priority(self):
        # Two overlapping rear edges under a square, with a shorter edge above it.
        vertices = [(1,1,0), (6,6,0), (1,6,0),
                    (9,9,1), (4,4,1), (9,4,1),
                    (0,0,2), (10,0,2), (10,10,2), (0,10,2),
                    (3,3,3), (5,5,3), (3,5,3)]
        faces = [(0,1,2), (3,4,5), (6,7,8), (6,8,9), (10,11,12)]
        _, lines = segments(blueprint_svg(mesh(np.array(vertices) * .001, faces)))
        diagonal = [(min(a,c), max(a,c), hidden) for (a,b,c,d), hidden in lines
                    if a + b == c + d == 10]
        self.assertCountEqual(diagonal, [(1,3,True), (3,5,False), (5,9,True)])

    def test_flat_grid_within_selected_pair_budget(self):
        size = 30
        vertices = [(x, y, 0) for y in range(size + 1) for x in range(size + 1)]
        faces = []
        for y in range(size):
            for x in range(size):
                a = y * (size + 1) + x
                b, c, d = a + 1, a + size + 1, a + size + 2
                faces.extend(((a, b, d), (a, d, c)))
        _, lines = segments(blueprint_svg(mesh(vertices, faces)))
        self.assertEqual(len(lines), 4 * size)
        self.assertTrue(all(not hidden for _, hidden in lines))

    def test_selected_pairs_over_budget_are_rejected(self):
        vertices = []
        faces = []
        for x in range(578):
            i = len(vertices)
            vertices.extend(((2*x, 0, 0), (2*x+1, 0, 0), (2*x, 1, 0)))
            faces.append((i, i+1, i+2))
        # 1,734 boundary edges times 578 faces exceeds one million.
        with self.assertRaisesRegex(ValueError, 'work limit'):
            blueprint_svg(mesh(vertices, faces))

    def test_tilted_coplanar_seam_at_zero_threshold(self):
        item = mesh([(0,0,0), (1,0,1), (1,1,1), (0,1,0)],
                    [(0,1,2), (0,2,3)])
        _, lines = segments(blueprint_svg(item, crease_angle_deg=0))
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(p[0] == p[2] or p[1] == p[3] for p, _ in lines))

    def test_narrow_mesh_label_fits_viewport_at_mm_scale(self):
        item = mesh([(0,0,0), (.01,0,0), (0,.02,0)], [(0,1,2)])
        root, _ = segments(blueprint_svg(item))
        text = root.find('{http://www.w3.org/2000/svg}text')
        x, y, width, height = map(float, root.get('viewBox').split())
        self.assertEqual(float(root.get('width')[:-2]), width)
        self.assertEqual(float(root.get('height')[:-2]), height)
        self.assertEqual(text.get('lengthAdjust'), 'spacingAndGlyphs')
        self.assertGreaterEqual(float(text.get('x')) + float(text.get('textLength')) + 2, 10)
        self.assertLessEqual(float(text.get('x')) + float(text.get('textLength')) + 2, x + width)
        self.assertIn('Width: 10 mm; Height: 20 mm', text.text)

    def test_wide_plate_strokes_fit_viewport_at_mm_scale(self):
        vertices = [(0,0,0), (.2,0,0), (.2,.1,0), (0,.1,0)]
        root, lines = segments(blueprint_svg(mesh(vertices, [(0,1,2), (0,2,3)])))
        left, top, width, height = map(float, root.get('viewBox').split())
        self.assertEqual(float(root.get('width')[:-2]), width)
        self.assertEqual(float(root.get('height')[:-2]), height)
        self.assertEqual(len(lines), 4)
        xs, ys = [], []
        for line in root.findall('{*}line'):
            radius = float(line.get('stroke-width')) / 2
            self.assertEqual(radius, .2)
            for end in ('1', '2'):
                x, y = float(line.get('x' + end)), float(line.get('y' + end))
                self.assertTrue(left + radius <= x <= left + width - radius)
                self.assertTrue(top + radius <= y <= top + height - radius)
                xs.append(x)
                ys.append(y)
        self.assertEqual(max(xs) - min(xs), 200)
        self.assertEqual(max(ys) - min(ys), 100)
        label = root.find('{*}text')
        self.assertGreater(float(label.get('y')) - float(label.get('font-size')), max(ys))
        self.assertLess(float(label.get('y')) + float(label.get('font-size')), top + height)

    def test_unused_positions_do_not_affect_drawing_or_visibility(self):
        vertices = [(0,0,0), (2,0,0), (2,1,0), (0,1,0),
                    (.5,.25,1), (1.5,.25,1), (1.5,.75,1), (.5,.75,1)]
        faces = [(0,1,2), (0,2,3), (4,5,6), (4,6,7)]
        self.assertEqual(blueprint_svg(mesh(vertices, faces)),
                         blueprint_svg(mesh(vertices + [(10,0,1e12)], faces)))

    def test_hidden_segment_survives_large_depth_translation(self):
        gap = 2 ** -18
        vertices = [(-1, 0, 0), (1, 0, 0), (0, -1, 0),
                    (0, -0.5, gap), (1/512, 0, gap), (0, 0.5, gap)]
        faces = [(0, 1, 2), (3, 4, 5)]
        _, lines = segments(blueprint_svg(mesh(vertices, faces)))
        self.assertIn(((1000, 500, 1001.95312, 500), True), lines)
        translated = [(x, y, z + 2 ** 30) for x, y, z in vertices]
        self.assertEqual(segments(blueprint_svg(mesh(translated, faces)))[1], lines)

        distant = [(2, 0, -8192), (3, 0, -8192), (2, 1, -8192)]
        _, extended = segments(blueprint_svg(mesh(vertices + distant, faces + [(6, 7, 8)])))
        self.assertIn(((1000, 1000, 1001.95312, 1000), True), extended)

    def test_depth_sign_under_cancellation(self):
        # At x=0 the tilted panel has depth zero. Its opposite depths
        # swamp the small edge offset in floating-point interpolation.
        slope = 2 ** 54
        panel = [(-1, 0, -slope), (0, 1, 0), (1, 0, slope)]
        gap = 2 ** -30
        for z, hidden in ((-gap, True), (0, False), (gap, False)):
            edge = [(0, .25, z), (0, .5, z), (.125, .25, z)]
            for face in ((3, 4, 5), (5, 4, 3)):
                with self.subTest(z=z, face=face):
                    _, lines = segments(blueprint_svg(mesh(edge + panel, [(0, 1, 2), face])))
                    self.assertIn(((1000, 750, 1000, 500), hidden), lines)

    def test_small_depth_crossing_splits_at_panel(self):
        gap = 2 ** -30
        vertices = [(1, 1, -gap), (3, 1, gap), (2, 2, gap),
                    (0, 0, 0), (5, 0, 0), (0, 5, 0)]
        _, lines = segments(blueprint_svg(mesh(vertices, [(0, 1, 2), (3, 4, 5)])))
        self.assertIn(((1000, 4000, 2000, 4000), True), lines)
        self.assertIn(((2000, 4000, 3000, 4000), False), lines)

    def test_split_position_survives_large_horizontal_translation(self):
        vertices = [(-1, 0, 0), (1, 0, 0), (0, -1, 0),
                    (0, -1, 1), (1, 2, 1), (0, 2, 1)]
        faces = [(0, 1, 2), (3, 4, 5)]
        translated = [(x + 2 ** 30, y, z) for x, y, z in vertices]
        self.assertEqual(blueprint_svg(mesh(translated, faces)),
                         blueprint_svg(mesh(vertices, faces)))

    def test_long_edge_narrow_occlusion(self):
        # The middle span must survive both clipping and SVG number formatting.
        for length in (1_000_000, 1_000_000_000, 10_000_000_000):
            with self.subTest(length=length):
                half = length / 2
                vertices = [(-half,0,0), (half,0,0), (0,-1,0),
                            (0,-1,1), (.0005,0,1), (0,1,1)]
                _, lines = segments(blueprint_svg(mesh(vertices, [(0,1,2), (3,4,5)])))
                middle = [(a, c, hidden) for (a,b,c,d), hidden in lines if b == d == 1000]
                x = half * 1000
                self.assertEqual(middle, [(0, x, False), (x, x+.5, True), (x+.5, 2*x, False)])

    def test_long_edge_visible_gaps_and_ends(self):
        # Each triangle hides an interval on y=0. The three solid spans
        # are all 0.5 mm long, including the ones at the edge endpoints.
        length = 1_000_000_000
        vertices = [(0,0,0), (length,0,0), (0,-1,0),
                    (.0005,-1,1), (1,0,1), (.0005,1,1),
                    (1.0005,-1,1), (length-.0005,0,1), (1.0005,1,1)]
        _, lines = segments(blueprint_svg(mesh(vertices, [(0,1,2), (3,4,5), (6,7,8)])))
        middle = [(a, c, hidden) for (a,b,c,d), hidden in lines if b == d == 1000]
        end = length * 1000
        self.assertEqual(middle, [(0, .5, False), (.5, 1000, True), (1000, 1000.5, False),
                                  (1000.5, end-.5, True), (end-.5, end, False)])

    def test_long_edge_reversed_near_endpoint(self):
        # Both cuts round to t=1 in binary64. Their drawing coordinates
        # near the origin are still distinct.
        vertices = [(10**14,0,0), (0,0,0), (0,-1,0),
                    (.001,-1,1), (.0015,0,1), (.001,1,1)]
        _, lines = segments(blueprint_svg(mesh(vertices, [(0,1,2), (3,4,5)])))
        self.assertIn(((1.5, 1000, 1, 1000), True), lines)

    def test_long_edge_distinct_svg_coordinates_beyond_float_precision(self):
        # The two absolute SVG x coordinates round to the same binary64 value.
        half = 10**14
        vertices = [(-half,0,0), (half,0,0), (0,-1,0),
                    (0,-1,1), (.0005,0,1), (0,1,1)]
        root = ET.fromstring(blueprint_svg(mesh(vertices, [(0,1,2), (3,4,5)])))
        middle = [line for line in root.findall('{*}line[@stroke-dasharray]')
                  if line.get('y1') == line.get('y2')]
        self.assertEqual(len(middle), 1)
        line = middle[0]
        self.assertEqual(Decimal(line.get('x1')), half * 1000)
        self.assertEqual(Decimal(line.get('x2')) - Decimal(line.get('x1')), Decimal('0.5'))
        self.assertEqual(line.get('stroke-dasharray'), '0.125,0.125')

    def test_partial_occlusion_splits_rear_boundary(self):
        # A rear plate and a raised panel joined along their lower edge.
        vertices = [(0,0,0),(4,0,0),(4,2,0),(0,2,0),
                    (1,1,0),(3,1,0),(1,1,1),(3,1,1),(3,3,1),(1,3,1)]
        triangles = [(0,1,5),(0,5,4),(0,4,3),(3,4,2),(4,5,2),(5,1,2),
                     (6,7,8),(6,8,9),(4,5,7),(4,7,6)]
        item = mesh(vertices, triangles)
        _, lines = segments(blueprint_svg(item))
        def contains(x1, x2, hidden):
            return any(h == hidden and abs(p[1]-1000) < 1e-5 and abs(p[3]-1000) < 1e-5
                       and abs(min(p[0],p[2])-x1) < 1e-5 and abs(max(p[0],p[2])-x2) < 1e-5
                       for p,h in lines)
        self.assertTrue(contains(0, 1000, False), lines)
        self.assertTrue(contains(1000, 3000, True), lines)
        self.assertTrue(contains(3000, 4000, False), lines)

        # At millimetre scale the hidden middle must still have a gap.
        small = mesh(np.array(vertices) * 0.001, triangles)
        root = ET.fromstring(blueprint_svg(small))
        middle = [line for line in root.findall("{*}line")
                  if float(line.get("y1")) == float(line.get("y2")) == 1
                  and {float(line.get("x1")), float(line.get("x2"))} == {1, 3}]
        self.assertEqual(len(middle), 1)
        dash, gap = map(float, middle[0].attrib["stroke-dasharray"].split(","))
        self.assertGreater(dash, 0)
        self.assertGreater(gap, 0)
        self.assertLess(dash + gap, 2)

    def test_crease_threshold_includes_exact_sixty_degree_fold(self):
        # Both normals face +Z and their cosine is exactly 1/2.
        item = mesh([(0,0,0), (-1,-1,-1), (0,-1,1), (-1,1,0)],
                    [(0,1,2), (1,0,3)])
        shared = (1000, 1000, 0, 2000)
        _, at_limit = segments(blueprint_svg(item, crease_angle_deg=60))
        _, above = segments(blueprint_svg(item, crease_angle_deg=60.00000001))
        self.assertIn((shared, False), at_limit)
        self.assertNotIn(shared, [points for points, _ in above])

    def test_crease_threshold(self):
        item = mesh([(0,0,0),(2,0,0),(0,1,0),(2,1,1)], [(0,1,2),(1,3,2)])
        _, sharp = segments(blueprint_svg(item, crease_angle_deg=20))
        _, smooth = segments(blueprint_svg(item, crease_angle_deg=100))
        def diagonal(lines):
            return any({(p[0],p[1]),(p[2],p[3])} == {(2000,1000),(0,0)} for p,_ in lines)
        self.assertTrue(diagonal(sharp))
        self.assertFalse(diagonal(smooth))

    def test_rejects_invalid_and_over_budget_meshes(self):
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(2,0,0)], [(0,1,2)]))
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,3)]))
        with self.assertRaises(ValueError):
            blueprint_svg(mesh([(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)]), -1)

    def test_int64_translation_preserves_dimensions(self):
        n = 2**53
        item = Mesh('test', np.array([(n,0,0), (n+3,0,0), (n,1,0)], dtype=np.int64),
                    np.array([(0,1,2)]))
        root, lines = segments(blueprint_svg(item))
        self.assertIn('Width: 3000 mm', ''.join(root.itertext()))
        self.assertIn(((0, 1000, 3000, 1000), False), lines)

    def test_int64_translation_preserves_depth(self):
        vertices = np.array([(1,1,0), (2,1,0), (1,2,0),
                             (0,0,1), (4,0,1), (0,4,1)], dtype=np.int64)
        faces = np.array([(0,1,2), (3,4,5)])
        item = Mesh('test', vertices + [0, 0, 2**53], faces)
        _, lines = segments(blueprint_svg(item))
        self.assertIn(((1000, 3000, 2000, 3000), True), lines)

    def test_sliver_survives_cross_product_cancellation(self):
        h = 2**-27
        item = mesh([(0,0,0), (1,1+h,0), (1-h,1,0)], [(0,1,2)])
        _, lines = segments(blueprint_svg(item))
        self.assertEqual(len(lines), 3)

    def test_small_fold_respects_threshold(self):
        for shift, limit in ((30, 5e-8), (50, 5e-14)):
            with self.subTest(shift=shift):
                item = mesh([(0,0,0), (1,0,0), (0,1,0), (0,-1,2**-shift)],
                            [(0,1,2), (1,0,3)])
                shared = ((0, 1000, 1000, 1000), False)
                self.assertIn(shared, segments(blueprint_svg(item, limit))[1])
                self.assertNotIn(shared, segments(blueprint_svg(item, 2*limit))[1])
