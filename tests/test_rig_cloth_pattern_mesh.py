"""Pre-drape mesh keeps paired boundaries and flat metric UVs."""
import math
import unittest

from test_cloth_pattern_contracts import panel, pattern, seam, validate_contract
from cloth_pattern_contracts import place_point
from cloth_pattern_mesh import mesh_pattern
from cloth_pattern_seams import sample_boundaries


def rectangle(name, width=1, height=1, target=.25):
    p = panel(name, [[0, 0], [width, 0], [width, height], [0, height]])
    p['triangle_target_edge_m'] = target
    return p


def area(points, tri):
    a, b, c = (points[i] for i in tri)
    return abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])) / 2


def area_3d(points, tri):
    a, b, c = (points[i] for i in tri)
    u = [b[i]-a[i] for i in range(3)]
    v = [c[i]-a[i] for i in range(3)]
    return math.hypot(u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]) / 2


class MeshTests(unittest.TestCase):
    def test_whole_turns_preserve_cylinder_positions(self):
        h = 1 / 256
        p = panel('a', [[0, 0], [h, 0], [0, h / 2]])
        placement = p['placement']
        placement.update(pattern_origin_m=[-h, 0], cylinder_radius_m=4 * h / math.tau)
        expected = [place_point(placement, point) for point in p['contour_m']]
        placement['pattern_origin_m'][0] -= 96  # 6144 whole turns
        self.assertEqual([place_point(placement, point) for point in p['contour_m']], expected)

    def test_distant_quarter_turn_projection(self):
        for h, shift in ((1 / 256, 96), (.004, 96)):
            with self.subTest(h=h):
                p = panel('a', [[0, 0], [h, 0], [0, h / 2]])
                p['placement'].update(anchor_role='torso', pattern_origin_m=[-shift - h, 0],
                                      cylinder_radius_m=4 * h / math.tau)
                value = pattern(p)
                validate_contract(value)
                matrix = [[1, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
                with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
                    mesh_pattern(value, anchors={'torso': matrix})
                matrix[0][2] = 1
                mesh = mesh_pattern(value, anchors={'torso': matrix})
                self.assertAlmostEqual(area_3d(mesh['positions'], (0, 1, 2)),
                                       h * p['placement']['cylinder_radius_m'] / 2, delta=1e-16)

    def test_anchor_product_cancellation(self):
        p = panel('a', [[0, 0], [.6, .5999], [.3, .3003]])
        p['triangle_target_edge_m'] = 1
        p['placement']['anchor_role'] = 'torso'
        value = pattern(p)
        validate_contract(value)
        for z in (0, 1):
            # The second row can be independent yet proportional on the panel.
            matrix = [[1, -1, 0, 0], [3, -3, z, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
            with self.subTest(z=z), self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
                mesh_pattern(value, anchors={'torso': matrix})
        matrix[1][1] = -2
        mesh = mesh_pattern(value, anchors={'torso': matrix})
        self.assertAlmostEqual(area_3d(mesh['positions'], (0, 1, 2)), .000105)

    def test_panels_seams_and_uv(self):
        a, b = rectangle('a'), rectangle('b', 2, 1, .18)
        value = pattern(a, b, seams=[seam('s', 'a', 1, 'b', 3)])
        validate_contract(value)
        sampled = sample_boundaries(value)
        m = mesh_pattern(value)
        self.assertEqual({name: item['grain_angle_deg'] for name, item in m['panels'].items()},
                         {item['id']: item['grain_angle_deg'] for item in value['panels']})
        self.assertEqual(len(m['stitch_pairs']), len(sampled['stitches'][0]['pairs']))
        for ((pa, ia), (pb, ib), rest), (x, y, r) in zip(sampled['stitches'][0]['pairs'], m['stitch_pairs']):
            self.assertEqual((x, y, r), (m['panels'][pa]['offset'] + ia, m['panels'][pb]['offset'] + ib, rest))
        edge = sampled['stitches'][0]['edges'][0]
        for ia, ib in zip(edge['a'], edge['b']):
            da = math.dist(sampled['panels']['a']['vertices'][edge['a'][0]], sampled['panels']['a']['vertices'][ia])
            db = math.dist(sampled['panels']['b']['vertices'][edge['b'][0]], sampled['panels']['b']['vertices'][ib])
            self.assertLess(abs(da-db), 1e-4)
        areas = []
        boxes = []
        for name in ('a', 'b'):
            p = m['panels'][name]
            self.assertGreater(p['count'], len(sampled['panels'][name]['vertices']))
            triangles = p['triangles']
            areas.append(sum(area(m['texcoord_0'], t) for t in triangles))
            uv = m['texcoord_0'][p['offset']:p['offset'] + p['count']]
            boxes.append((min(x for x,y in uv), max(x for x,y in uv)))
        self.assertAlmostEqual(areas[1]/areas[0], 2)
        self.assertLess(boxes[0][1], boxes[1][0])

    def test_cylinder_anchor_and_quality(self):
        p = rectangle('a', target=.2)
        p['placement']['cylinder_radius_m'] = 1
        p['placement']['anchor_role'] = 'torso'
        transform = [[1,0,0,2], [0,1,0,3], [0,0,1,4], [0,0,0,1]]
        m = mesh_pattern(pattern(p), anchors={'torso': transform})
        self.assertEqual(m['positions'][0], (2, 3, 5))
        self.assertTrue(all(area_3d(m['positions'], t) > 1e-12 for t in m['panels']['a']['triangles']))
        flat = m['pattern_coordinates']
        angles = []
        for tri in m['panels']['a']['triangles']:
            points = [flat[i] for i in tri]
            for j in range(3):
                a, b, c = points[j], points[(j+1)%3], points[(j+2)%3]
                u, v = (b[0]-a[0], b[1]-a[1]), (c[0]-a[0], c[1]-a[1])
                angles.append(math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), u[0]*v[0]+u[1]*v[1])))
        self.assertGreaterEqual(min(angles), 20 - 1e-7)

    def test_rejects_collapsed_placed_triangles(self):
        p = rectangle('a', .2, .05, .25)
        p['placement']['cylinder_radius_m'] = .2 / (2 * math.pi)
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value)

        p['placement']['cylinder_radius_m'] = None
        p['placement']['anchor_role'] = 'torso'
        matrix = [[0,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value, anchors={'torso': matrix})

    def test_rejects_narrow_full_cylinder_wrap(self):
        p = rectangle('a', 1, .002, 1)
        p['placement']['cylinder_radius_m'] = 1 / (2 * math.pi)
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value)

    def test_rejects_full_wrap_with_distant_pattern_origin(self):
        p = rectangle('a', .008, .002, .02)
        p['placement']['cylinder_radius_m'] = .008 / math.tau
        p['placement']['pattern_origin_m'] = [100, 0]
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value)

    def test_translated_contour_full_wrap_and_shorter_span(self):
        p = rectangle('a', .008, .002, .02)
        p['contour_m'] = [[90.002, 0], [90.010, 0], [90.010, .002], [90.002, .002]]
        p['placement']['cylinder_radius_m'] = .008 / math.tau
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value)
        p['contour_m'] = [[90.002, 0], [90.009, 0], [90.009, .002], [90.002, .002]]
        validate_contract(value)
        self.assertTrue(mesh_pattern(value)['panels']['a']['triangles'])

    def test_wrap_on_each_triangle_edge(self):
        for start in range(3):
            with self.subTest(start=start):
                right = [90.010, 0]
                contour = [[90.006, .005], [90.002, 0], right]
                p = panel('a', contour[start:] + contour[:start])
                p['placement']['cylinder_radius_m'] = .008 / math.tau
                value = pattern(p)
                validate_contract(value)
                with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
                    mesh_pattern(value)
                right[0] = 90.009
                validate_contract(value)
                self.assertEqual(len(mesh_pattern(value)['panels']['a']['triangles']), 1)

    def test_projection_after_rotated_placement_translation(self):
        p = panel('a', [[0, 0], [.004, 0], [0, .002]])
        p['placement'].update(anchor_role='torso', translation_m=[100, 0, -40],
                              rotation=[0, math.sin(math.pi/8), 0, math.cos(math.pi/8)])
        matrix = [[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value, anchors={'torso': matrix})
        matrix[0][2] = .5
        self.assertEqual(len(mesh_pattern(value, anchors={'torso': matrix})['panels']['a']['triangles']), 1)

    def test_projection_of_translated_quarter_turn(self):
        p = panel('a', [[0, 0], [.004, 0], [0, .002]])
        # From pi/2 to pi, the chord loses one radius in both x and z.
        p['placement'].update(anchor_role='torso', translation_m=[100, 0, -40],
                              pattern_origin_m=[-.004, 0], cylinder_radius_m=.008 / math.pi)
        matrix = [[1, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        value = pattern(p)
        validate_contract(value)
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value, anchors={'torso': matrix})
        matrix[0][2] = 1
        self.assertEqual(len(mesh_pattern(value, anchors={'torso': matrix})['panels']['a']['triangles']), 1)

    def test_rejects_translated_rank_one_anchor(self):
        p = panel('a', [[0, 0], [.002, 0], [0, .001]])
        p['triangle_target_edge_m'] = .02
        p['placement']['anchor_role'] = 'torso'
        value = pattern(p)
        validate_contract(value)
        matrix = [[1, 1, 0, 100], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        with self.assertRaisesRegex(ValueError, 'collapsed.*triangle'):
            mesh_pattern(value, anchors={'torso': matrix})

    def test_smooth_panel_minimum_angle(self):
        points = [[math.cos(2*math.pi*i/20), math.sin(2*math.pi*i/20)] for i in range(20)]
        p = panel('round', points)
        p['triangle_target_edge_m'] = .25
        value = pattern(p)
        validate_contract(value)
        m = mesh_pattern(value)
        angles = []
        for tri in m['panels']['round']['triangles']:
            for i in range(3):
                a, b, c = (m['pattern_coordinates'][tri[(i+j)%3]] for j in range(3))
                u, v = (b[0]-a[0], b[1]-a[1]), (c[0]-a[0], c[1]-a[1])
                angles.append(math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), u[0]*v[0]+u[1]*v[1])))
        self.assertGreaterEqual(min(angles), 20)

    def test_concave_outline_and_limits(self):
        p = rectangle('a', target=.2)
        p['contour_m'] = [[0,0],[1,0],[1,.4],[.4,.4],[.4,1],[0,1]]
        value = pattern(p)
        validate_contract(value)
        m = mesh_pattern(value)
        self.assertAlmostEqual(sum(area(m['pattern_coordinates'], t) for t in m['panels']['a']['triangles']), .64)
        with self.assertRaisesRegex(ValueError, 'limit'):
            mesh_pattern(value, max_vertices=20)
        p['placement']['anchor_role'] = 'torso'
        with self.assertRaisesRegex(ValueError, 'anchor'):
            mesh_pattern(value)

    def test_unsupported_outlines(self):
        p = rectangle('a')
        p['cutouts'] = [dict(id='hole', contour_m=[[.2,.2],[.4,.2],[.4,.4],[.2,.4]])]
        with self.assertRaisesRegex(ValueError, 'cutouts'):
            mesh_pattern(pattern(p))
        p['cutouts'] = []
        p['darts'] = [dict(id='dart', contour_m=[[.3,.2],[.4,.5],[.3,.8],[.2,.5]])]
        with self.assertRaisesRegex(ValueError, 'darts'):
            mesh_pattern(pattern(p))
