import copy
from decimal import Decimal
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from typography_contracts import CONVENTIONS, LAYOUT, validate_contract
from typography_layout import layout, _Path, _geometry, _triangles_overlap


def spec(text='A8O&B'):
    return dict(schema_version=1, kind=LAYOUT, id='test', version='1.0.0',
                conventions=copy.deepcopy(CONVENTIONS[LAYOUT]), text=text,
                font=dict(source='builtin:geometric-sans', file=None), size_m=1,
                tracking_em=0, leading_em=1.2, alignment='left',
                line_width_m=None, curve=dict(type='none'))


def straight_segments(kind, corners):
    points = [corners[0]]
    for start, end in zip(corners, corners[1:]):
        if kind == 'cubic_bezier':
            points.extend([a+(b-a)*i/3 for a, b in zip(start, end)] for i in (1, 2))
        points.append(end)
    return dict(type=kind, glyph_fit='rigid', points_m=points)


class LayoutTests(unittest.TestCase):
    def test_geometry_and_determinism(self):
        for text in ('A8O&B', 'STUDIO-01'):
            result = layout(spec(text))
            self.assertEqual(result, layout(spec(text)))
            self.assertEqual(len(result['glyphs']), len(text))
            for glyph in result['glyphs']:
                ink = sum(sum(x*v-u*y for (x,y),(u,v) in zip(r,r[1:]+r[:1]))/2 for r in glyph['contours'])
                mesh = sum(((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/2 for a,b,c in glyph['triangles'])
                self.assertAlmostEqual(ink, mesh)
                for a, b, c in glyph['triangles']:
                    self.assertGreater((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]), 0)
            self.assertIn('Z', result['svg_path'])
        self.assertTrue(any(sum(x*v-u*y for (x,y),(u,v) in zip(r,r[1:]+r[:1])) < 0 for r in layout(spec('O'))['glyphs'][0]['contours']))

    def test_all_printable_glyphs(self):
        for code in range(32, 127):
            self.assertEqual(len(layout(spec(chr(code)))['glyphs']), 1)

    def test_spacing_and_lines(self):
        s = spec('AV\n A ')
        r = layout(s)
        self.assertLess(r['glyphs'][1]['origin'][0], .6)
        self.assertEqual(r['glyphs'][2]['contours'], [])
        self.assertAlmostEqual(r['glyphs'][2]['origin'][1], -1.2)
        s = spec('A B C'); s['line_width_m'] = 1.6
        self.assertEqual([g['line'] for g in layout(s)['glyphs']], [0, 0, 0, 1])
        s = spec('A B C'); s['line_width_m'] = 1.8; s['alignment'] = 'justify'
        r = layout(s); self.assertAlmostEqual(r['glyphs'][2]['origin'][0], 1.2)
        s = spec('   '); self.assertIsNone(layout(s)['bounds'])
        s = spec('AA'); s['alignment'] = 'center'
        self.assertAlmostEqual(layout(s)['glyphs'][0]['origin'][0], -.6)
        s['alignment'] = 'right'
        self.assertAlmostEqual(layout(s)['glyphs'][0]['origin'][0], -1.2)


    def test_word_width_with_negative_tracking(self):
        for text in ('A ', ' A', '  A  ', 'I\nAV '):
            with self.subTest(text=text):
                s = spec(text)
                s.update(tracking_em=-.5, line_width_m=.55)
                with self.assertRaisesRegex(ValueError, 'word exceeds'):
                    layout(s)
        # Both tracking and AV kerning count within the word.
        s = spec('AV ')
        s.update(tracking_em=-.5, line_width_m=.62)
        self.assertEqual(len(layout(s)['glyphs']), 3)

    def test_cubic_edge_contact_and_overlap(self):
        for handles in ((1, 2), (.01, .05)):
            with self.subTest(handles=handles):
                s = spec('||')
                s['curve'] = dict(type='cubic_bezier', glyph_fit='rigid',
                                  points_m=[[0, 0], [handles[0], 0], [handles[1], 0], [3, 0]])
                s['tracking_em'] = -.1
                first, second = layout(s)['glyphs']
                self.assertAlmostEqual(first['bounds'][2], second['bounds'][0], delta=1e-13)
                s['tracking_em'] = -.1000000001
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    layout(s)

    def test_justified_returning_path(self):
        # After the loop, the bars should touch at x = .0001. Exercise
        # both a short last leg and a long one ending near the first bar.
        for kind in ('cubic_bezier', 'polyline'):
            for side, start in ((300, 0), (75.00001, 0), (300, -300)):
                with self.subTest(kind=kind, side=side, start=start):
                    corners = [[0, 0], [side, 0], [side, side], [start, side], [start, 0], [.0003, 0]]
                    s = spec('||')
                    s.update(size_m=.001, alignment='justify', curve=straight_segments(kind, corners))
                    first, second = layout(validate_contract(s))['glyphs']
                    self.assertAlmostEqual(second['center'][0], .0002, delta=1e-16)
                    self.assertAlmostEqual(first['bounds'][2], .0001, delta=1e-16)
                    self.assertAlmostEqual(second['bounds'][0], .0001, delta=1e-16)
                    if kind == 'cubic_bezier':
                        corners[-1][0] = .00029999999999
                        s['curve'] = straight_segments(kind, corners)
                        with self.assertRaisesRegex(ValueError, 'overlap'):
                            layout(validate_contract(s))

    def test_distant_cubic_contact_and_overlap(self):
        # The path doubles back. Both bars lie about 600 m from the
        # start, with their edges meeting at x = 600.00025.
        for joins in (True, False):
            with self.subTest(joins=joins):
                def curve(end):
                    xs = [0, 600.00025, 900, 600.000375, 600.0005, end]
                    if not joins:
                        xs = [0, 900, 600.000375, end]
                    return straight_segments('cubic_bezier', [[x, 0] for x in xs])

                s = spec(' ||')
                s.update(size_m=.0025, alignment='justify', curve=curve(600.00075))
                _, first, second = layout(validate_contract(s))['glyphs']
                self.assertEqual(first['bounds'][2], 600.00025)
                self.assertEqual(second['bounds'][0], 600.00025)
                # Shortening the last leg moves the last bar twice as
                # far as the middle one. Their overlap is below one ulp.
                s['curve'] = curve(600.0007499999999)
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    layout(validate_contract(s))

    def test_curved_returning_path_overlap_and_clearance(self):
        # The first bar's right edge is within 1e-14 m of x = 576.
        # The bend moves it by less than 1e-19 m. Both reverse distances
        # round to 192, even though the bars overlap in only one case.
        for size, height, overlap in ((.002499999999975, .0001000000000125, True),
                                      (.002500000000025, .0000999999999875, False)):
            with self.subTest(overlap=overlap):
                corners = [[0, 0], [768, 0], [480.0006, 0], [480.0006, height],
                           [480.0006, 0], [576.0005, 0]]
                curve = straight_segments('cubic_bezier', corners)
                curve['points_m'][1][1] = 1e-15
                s = spec(' ||')
                s.update(size_m=size, alignment='justify', curve=curve)
                record = validate_contract(s)
                if overlap:
                    with self.assertRaisesRegex(ValueError, 'overlap'):
                        layout(record)
                else:
                    _, first, second = layout(record)['glyphs']
                    self.assertEqual(first['bounds'][2], 576)
                    self.assertEqual(second['bounds'][0], 576)

    def test_centered_cubic_inversion(self):
        # The bend has speed 900.3*(1+t**2). At t=.3 its length is
        # 278.1927 out of 1200.4 m. The straight leg puts that point
        # at the path midpoint, translated to (0, 0) to expose rounding.
        points = [[-906.0019, -81.027], [-700, -81.027], [-500, -81.027],
                  [-261.9873, -81.027], [38.1127, -81.027],
                  [338.2127, 219.073], [338.2127, 819.273]]
        for controls in (points, points[::-1]):
            with self.subTest(start=controls[0]):
                s = spec('A')
                s.update(alignment='center', curve=dict(
                    type='cubic_bezier', glyph_fit='rigid', points_m=controls))
                g, = layout(validate_contract(s))['glyphs']
                self.assertLess(math.hypot(*g['center']), 1e-18)

    def test_justified_returning_path_corner(self):
        # At a long path distance, distinguish a midpoint 1e-14 m before
        # a corner from one exactly on it after 255 justified gaps.
        for kind in ('polyline', 'cubic_bezier'):
            for gaps, tail in ((1, .00009999999999), (255, .0001)):
                with self.subTest(kind=kind, gaps=gaps):
                    corners = [[0, 0], [600, 0], [0, 0], [.0002, 0], [.0002, -tail]]
                    s = spec(' '*gaps + '|')
                    s.update(size_m=.001, alignment='justify', curve=straight_segments(kind, corners))
                    last = layout(validate_contract(s))['glyphs'][-1]
                    if tail < .0001:
                        self.assertEqual(last['origin'][1], 0)
                        self.assertAlmostEqual(last['center'][0], .00019999999999, delta=1e-16)
                    else:
                        self.assertEqual(last['center'], (.0002, 0))
                        self.assertEqual(last['origin'], (.0002, .0001))

    def test_cubic_coincident_simpson_estimates(self):
        points = [[0, 0], [1, 1], [2, 3.2478063019683763], [3, 0]]
        s = spec('A')
        s.update(size_m=7.85, curve=dict(type='cubic_bezier', glyph_fit='rigid', points_m=points))
        # 64 inscribed chords already span more than the 4.71 m advance.
        self.assertGreater(_Path(s['curve']).length, 4.7168)
        self.assertAlmostEqual(layout(s)['glyphs'][0]['advance'], 4.71)
        s['size_m'] = 7.87
        with self.assertRaisesRegex(ValueError, 'exceeds the curve'):
            layout(s)

    def test_translated_cubic_contact_and_overlap(self):
        s = spec('||')
        points = [[x, -500] for x in (500, 500.0002, 500.0004, 500.0006)]
        s.update(size_m=.0015000000000497948, tracking_em=-.1,
                 curve=dict(type='cubic_bezier', glyph_fit='rigid', points_m=points))
        result = layout(s)
        first, second = result['glyphs']
        self.assertEqual(first['origin'], (500, -500))
        self.assertAlmostEqual(second['center'][0], 500.0003, delta=1e-13)
        self.assertAlmostEqual(first['bounds'][2], second['bounds'][0], delta=1e-13)
        self.assertEqual(result['bounds'][0], first['bounds'][0])
        self.assertTrue(all(x >= 500 and y >= -500 for face in first['triangles'] for x, y in face))
        self.assertIn('500.', result['svg_path'])
        s['tracking_em'] = -.1000000001
        with self.assertRaisesRegex(ValueError, 'overlap'):
            layout(s)

    def test_translated_cubic_contact_across_join(self):
        for alignment in ('left', 'right', 'center'):
            with self.subTest(alignment=alignment):
                points = [[x, -500] for x in (500, 500.0001, 500.0002, 500.0003,
                                               500.0004, 500.0005, 500.0006)]
                s = spec('||')
                s.update(size_m=.0015, tracking_em=-.1, alignment=alignment,
                         curve=dict(type='cubic_bezier', glyph_fit='rigid', points_m=points))
                first, second = layout(s)['glyphs']
                self.assertAlmostEqual(first['bounds'][2], second['bounds'][0], delta=math.ulp(500.))
                if alignment != 'center':
                    at_join = second if alignment == 'left' else first
                    self.assertEqual(at_join['center'], (500.0003, -500))
                # The overlap is smaller than one ulp in world coordinates.
                s['tracking_em'] = -.10000000001
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    layout(s)

    def test_translated_diagonal_tangent(self):
        points = [[500, 500], [500.0001, 500.0002], [500.0002, 500.0004], [500.0003, 500.0006]]
        for kind, controls in (('polyline', points[:2]), ('cubic_bezier', points)):
            for alignment in ('left', 'center', 'right'):
                with self.subTest(kind=kind, alignment=alignment):
                    path = _Path(dict(type=kind, points_m=controls), alignment)
                    _, tangent = path.sample(0)
                    self.assertAlmostEqual(tangent[0], 1/math.sqrt(5), delta=1e-15)
                    self.assertAlmostEqual(tangent[1], 2/math.sqrt(5), delta=1e-15)

    def test_midpoint_roundoff_at_endpoints(self):
        for text, alignment, tracking, endpoint in (
                ('A'*100 + ' i', 'right', -.4, 60),
                ('A i', 'right', -.4, 3), ('i A', 'left', math.nextafter(-.4, -1), 0)):
            with self.subTest(alignment=alignment):
                s = spec(text)
                s.update(alignment=alignment, tracking_em=tracking,
                         curve=dict(type='polyline', points_m=[[0, 0], [endpoint or 3, 0]], glyph_fit='rigid'))
                self.assertEqual(layout(s)['glyphs'][text.index(' ')]['center'], (endpoint, 0))
                s['tracking_em'] = -.400000001
                with self.assertRaisesRegex(ValueError, 'midpoint is outside'):
                    layout(s)

    def test_long_path_corner(self):
        path = _Path(dict(type='polyline', points_m=[[0, 0], [1000, 0], [1000, 1]]))
        self.assertEqual(path.sample(1000 - 5e-10)[1], (1, 0))
        self.assertEqual(path.sample(1000 - 4*math.ulp(1000.))[1], (1, 0))
        self.assertEqual(path.sample(math.nextafter(1000, 0))[1], (0, 1))
        for tail in (.0002999995, .0003):
            with self.subTest(tail=tail):
                s = spec('A')
                s.update(size_m=.001, alignment='right',
                         curve=dict(type='polyline', glyph_fit='rigid',
                                    points_m=[[0, 0], [1000, 0], [1000, tail]]))
                g = layout(s)['glyphs'][0]
                if tail < .0003:
                    self.assertLess(g['center'][0], 1000)
                    self.assertEqual(g['origin'][1], 0)
                else:
                    self.assertEqual(g['center'], (1000, 0))
                    self.assertAlmostEqual(g['origin'][1], -.0003)

    def test_centered_corner_tangent(self):
        # The unequal halves put the midpoint eight float steps before
        # the corner. Only the exact join uses the outgoing tangent.
        for kind in ('polyline', 'cubic_bezier'):
            for tail in (767.9999999999982, 768):
                with self.subTest(kind=kind, tail=tail):
                    points = [[0, 0], [768, 0], [768, tail]]
                    if kind == 'cubic_bezier':
                        points[1:1] = [[256, 0], [512, 0]]
                        points[-1:-1] = [[768, 256], [768, 512]]
                    s = spec('A')
                    s.update(alignment='center', curve=dict(
                        type=kind, glyph_fit='rigid', points_m=points))
                    g = layout(s)['glyphs'][0]
                    self.assertEqual(g['center'], ((768+tail)/2, 0))
                    if tail < 768:
                        self.assertEqual(g['origin'][1], 0)
                    else:
                        self.assertEqual(g['origin'], (768, -.3))

    def test_centered_corner_away_from_midpoint(self):
        # The second A sits .3 m beyond the midpoint. Keep the decimal
        # difference between the halves even when both are hundreds of metres.
        for tail in (767.3999999999982, 767.4):
            with self.subTest(tail=tail):
                s = spec('AA')
                s.update(alignment='center', curve=dict(
                    type='polyline', glyph_fit='rigid',
                    points_m=[[0, 0], [256, 0], [768, 0], [768, tail]]))
                g = layout(s)['glyphs'][1]
                if tail < 767.4:
                    self.assertLess(g['center'][0], 768)
                    self.assertEqual(g['origin'][1], 0)
                else:
                    self.assertEqual(g['center'], (768, 0))
                    self.assertEqual(g['origin'], (768, -.3))

    def test_arc_overlap_is_independent_of_rotation(self):
        for alignment in ('left', 'center', 'right'):
            for start in (0, 135, 270, 360):
                with self.subTest(alignment=alignment, start=start):
                    s = spec('||')
                    s.update(size_m=.001, tracking_em=-.1, alignment=alignment,
                             curve=dict(type='arc', radius_m=1000, start_deg=start,
                                        sweep_deg=-90, glyph_fit='rigid'))
                    # The bars are separated by 1e-7 radians, just above
                    # the angle at which their inner edges would touch.
                    result = layout(s)
                    s['curve']['start_deg'] -= 360
                    self.assertEqual(layout(s), result)
                    s['tracking_em'] = -.10000000001
                    with self.assertRaisesRegex(ValueError, 'overlap'):
                        layout(s)

    def test_arc_world_geometry(self):
        for sweep in (-90, 90):
            with self.subTest(sweep=sweep):
                s = spec('A')
                s.update(alignment='center', curve=dict(
                    type='arc', radius_m=2, start_deg=45-sweep/2,
                    sweep_deg=sweep, glyph_fit='rigid'))
                result = layout(s)
                g, = result['glyphs']
                root = math.sqrt(2)
                offset = math.copysign(.3/root, sweep)
                for actual, expected in zip((g['center'], g['origin']),
                                            ((root, root), (root+offset, root-offset))):
                    self.assertAlmostEqual(actual[0], expected[0])
                    self.assertAlmostEqual(actual[1], expected[1])
                # Rotating the whole arc by a quarter turn moves all ink.
                s['curve']['start_deg'] += 90
                rotated = layout(s)
                other, = rotated['glyphs']
                for key in ('contours', 'triangles'):
                    for ring, turned in zip(g[key], other[key]):
                        for (x, y), (u, v) in zip(ring, turned):
                            self.assertAlmostEqual(u, -y)
                            self.assertAlmostEqual(v, x)
                x0, y0, x1, y1 = result['bounds']
                self.assertEqual(other['bounds'], rotated['bounds'])
                for actual, expected in zip(rotated['bounds'], (-y1, x0, -y0, x1)):
                    self.assertAlmostEqual(actual, expected)

    def test_small_bars_on_long_cubic(self):
        for alignment, controls in (
                ('right', (0, 256, 512, 768)),
                ('right', (0, 100, 200, 300, 500, 760, 768)),
                ('center', (0, 256, 512, 768)),
                ('center', (0, 8, 512, 768))):
            with self.subTest(alignment=alignment, controls=controls):
                s = spec('||')
                s.update(size_m=.001, tracking_em=-.1, alignment=alignment,
                         curve=dict(type='cubic_bezier', glyph_fit='rigid',
                                    points_m=[[x, 0] for x in controls]))
                first, second = layout(s)['glyphs']
                anchor = 768 if alignment == 'right' else 384
                self.assertAlmostEqual(first['bounds'][2], second['bounds'][0], delta=math.ulp(anchor))
                self.assertAlmostEqual(second['center'][0], anchor + (-.0001 if alignment == 'right' else .00005))
                s['tracking_em'] = -.1000000001
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    layout(s)

    def test_cubic_arc_length_at_small_scale(self):
        # The parabola (t, t**2) has a closed-form arc length.
        scale = .001
        points = [(x*scale, y*scale) for x, y in [(0, 0), (1/3, 0), (2/3, 1/3), (1, 1)]]
        path = _Path(dict(type='cubic_bezier', points_m=points))
        expected = scale * (math.sqrt(5)/2 + math.asinh(2)/4)
        self.assertAlmostEqual(path.length, expected, delta=scale*1e-13)

    def test_cubic_parabola_inversion(self):
        # Translate 900*(t, t**2) so that t=2/3 is at the origin.
        # Integrating 900*sqrt(1+4*t**2) to that point gives 500+225*ln(3).
        points = [[-600, -400], [-300, -400], [0, -100], [300, 500]]
        path = _Path(dict(type='cubic_bezier', points_m=points))
        center, tangent = path.sample(500 + 225*Decimal(3).ln())
        self.assertLess(math.hypot(*center), 1e-18)
        self.assertEqual(tangent, (.6, .8))

    def test_centered_cubic_just_before_join(self):
        # The midpoint precedes the corner by less than half an ulp at x=768.
        # Rounding the split controls can erase just the x component or both.
        for rise in (0., .125):
            with self.subTest(rise=rise):
                step = math.hypot(.25, rise)
                tail = step - 2**-47
                points = [[768-i*.25, -i*rise] for i in (3, 2, 1, 0)]
                points.extend([[768, i*tail] for i in (1, 2, 3)])
                s = spec('A')
                s.update(alignment='center', curve=dict(
                    type='cubic_bezier', glyph_fit='rigid', points_m=points))
                g = layout(s)['glyphs'][0]
                self.assertAlmostEqual(g['center'][0], 768, delta=math.ulp(768.))
                for origin, center, component in zip(g['origin'], g['center'], (.25, rise)):
                    self.assertAlmostEqual(center-origin, g['advance']/2 * component/step,
                                           delta=math.ulp(768.))

    def test_cubic_exact_endpoints_and_join(self):
        points = [[0, 0], [1e-8, 0], [3e-6, 1000], [6e-6, 0]]
        s = spec('A')
        s['curve'] = dict(type='cubic_bezier', glyph_fit='rigid',
                          points_m=[[-.3, 0], [-.2, 0], [-.1, 0]] + points)
        g = layout(s)['glyphs'][0]
        self.assertEqual(g['center'], (0, 0))
        self.assertEqual(g['origin'], (-.3, 0))
        path = _Path(dict(type='cubic_bezier', points_m=points[::-1]))
        self.assertEqual(path.sample(path.length), ((0, 0), (-1, 0)))

    def test_justify_retained_spaces_at_wrap(self):
        s = spec('A B  C'); s['line_width_m'] = 2.2; s['alignment'] = 'justify'
        glyphs = layout(s)['glyphs']
        first = [g for g in glyphs if g['line'] == 0]
        self.assertEqual(''.join(g['character'] for g in first), 'A B ')
        for space in (first[1], first[3]):
            self.assertAlmostEqual(space['advance'], .5)
            self.assertAlmostEqual(space['center'][0], space['origin'][0] + .25)
        self.assertAlmostEqual(first[-1]['origin'][0] + first[-1]['advance'], 2.2)
        self.assertEqual(glyphs[-1]['character'], 'C')
        self.assertEqual(glyphs[-1]['line'], 1)

    def test_translated_decimal_join(self):
        for kind in ('polyline', 'cubic_bezier'):
            for alignment, start, corner, height in (
                    ('left', 10, 10.3, 1),
                    ('right', 9, 10, .3),
                    ('center', 768, 768.3, .3)):
                with self.subTest(kind=kind, alignment=alignment):
                    y = 768 if alignment == 'right' else 0
                    points = [[start, y], [corner, y], [corner, y+height]]
                    if kind == 'cubic_bezier':
                        points[1:1] = [[start+.1, y], [start+.2, y]]
                        points[-1:-1] = [[corner, y+.1], [corner, y+.2]]
                    s = spec('A')
                    s.update(alignment=alignment, curve=dict(
                        type=kind, glyph_fit='rigid', points_m=points))
                    g = layout(s)['glyphs'][0]
                    self.assertEqual(g['center'], (corner, y))
                    self.assertEqual(g['origin'], (corner, y-.3))

    def test_measured_cubic_join(self):
        # Speed .3*(1+t**2) gives the curved piece length .4 exactly.
        bend = [[0, 0], [.1, 0], [.2, .1], [.2, .3]]
        tail = [[.4, .3], [.6, .3], [.8, .3]]
        for alignment, text, size, points, origin in (
                ('left', '|', 4, bend + tail, (-.2, .3)),
                ('justify', '| ', 4, bend + [[1, .3], [2, .3], [3, .3]], (-.2, .3)),
                ('center', '|', 4, bend + [[.3, .3], [.5, .3], [.6, .3]], (-.2, .3)),
                ('right', '|', 4, (bend + tail)[::-1], (.2, .7))):
            with self.subTest(alignment=alignment, text=text):
                s = spec(text)
                s.update(alignment=alignment, size_m=size, curve=dict(
                    type='cubic_bezier', glyph_fit='rigid', points_m=points))
                bar = layout(validate_contract(s))['glyphs'][text.index('|')]
                self.assertEqual(bar['center'], (.2, .3))
                self.assertEqual(bar['origin'], origin)

        # The speed is quadratic, so Simpson's rule is exact apart from
        # roundoff. A smaller advance can still land just before the join.
        s = spec('|')
        s.update(size_m=3.999999999999997, curve=dict(
            type='cubic_bezier', glyph_fit='rigid', points_m=bend + tail))
        bar = layout(validate_contract(s))['glyphs'][0]
        self.assertLess(bar['center'][1], .3)
        self.assertLess(bar['origin'][1], 0)

    def test_justified_join_uncertainty(self):
        # The middle bar includes half the length of the bend after the
        # join. The incoming straight segment adds no measurement error.
        points = [[0, -.4], [0, -.3], [0, -.1],
                  [0, 0], [.1, 0], [.2, .1], [.2, .3]]
        s = spec(' | ')
        s.update(alignment='justify', size_m=.5, curve=dict(
            type='cubic_bezier', glyph_fit='rigid', points_m=points))
        bar = layout(validate_contract(s))['glyphs'][1]
        self.assertEqual(bar['center'], (0, 0))
        self.assertEqual(bar['origin'], (-.05, 0))

        # The measured bend contributes equally to the last bar's distance
        # and to the join, so a real 1e-17 m shortfall still matters.
        points = [[0, -.3], [.1, -.3], [.2, -.2], [.2, 0],
                  [.4, 0], [.6, 0], [.8, 0],
                  [.8, .00003], [.8, .00007], [.8, .00009999999999999]]
        s = spec(' |')
        s.update(alignment='justify', size_m=.001, curve=dict(
            type='cubic_bezier', glyph_fit='rigid', points_m=points))
        bar = layout(validate_contract(s))['glyphs'][-1]
        self.assertEqual(bar['origin'][1], 0)

    def test_join_uses_outgoing_tangent(self):
        curves = [
            dict(type='polyline', points_m=[[0, 0], [.9, 0], [.9, 2]], glyph_fit='rigid'),
            dict(type='cubic_bezier', points_m=[[0, 0], [.3, 0], [.6, 0], [.9, 0],
                                                [.9, -.5], [.9, -1], [.9, -2]], glyph_fit='rigid'),
        ]
        for curve in curves:
            with self.subTest(curve=curve['type']):
                s = spec('AA'); s['curve'] = curve
                g = layout(s)['glyphs'][1]
                self.assertAlmostEqual(g['center'][0], .9, places=9)
                self.assertAlmostEqual(g['center'][1], 0, places=9)
                self.assertAlmostEqual(g['origin'][0], .9, places=9)
                self.assertAlmostEqual(g['origin'][1], -.3 if curve['type'] == 'polyline' else .3, places=9)

    def test_tracking_cancellation_at_corner(self):
        # The final midpoint is .3 + tracking for ii and
        # 1.5 - .08 + 3 * tracking for AVii, including the kerned pair.
        for text, tracking, corner in (('ii', -.2997, .0003), ('AVii', -.4733, .0001)):
            with self.subTest(text=text):
                s = spec(text)
                s.update(tracking_em=tracking, curve=dict(
                    type='polyline', glyph_fit='rigid', points_m=[[0, 0], [corner, 0], [corner, 1]]))
                last = layout(s)['glyphs'][-1]
                self.assertEqual(last['center'], (corner, 0))
                self.assertEqual(last['origin'], (corner, -.1))
                s['tracking_em'] = math.nextafter(tracking, -1)
                last = layout(s)['glyphs'][-1]
                self.assertLess(last['center'][0], corner)
                self.assertEqual(last['origin'][1], 0)

    def test_justified_gap_rounding_at_corner(self):
        # The first 23 gaps add 2.5 m in both lines. The i lands at
        # -.1 * 23 + 2.5 + .1 = .3 m, either last or halfway through.
        for kind in ('polyline', 'cubic_bezier'):
            for trailing, height in ((0, .1), (23, .3)):
                for tail in (height, math.nextafter(height, 0)):
                    with self.subTest(kind=kind, trailing=trailing, tail=tail):
                        s = spec(' '*23 + 'i' + ' '*trailing)
                        corners = [[0, 0], [.3, 0], [.3, tail]]
                        s.update(alignment='justify', tracking_em=-.5,
                                 curve=straight_segments(kind, corners))
                        letter = layout(validate_contract(s))['glyphs'][23]
                        if tail == height:
                            self.assertEqual(letter['center'], (.3, 0))
                            self.assertEqual(letter['origin'], (.3, -.1))
                        else:
                            self.assertEqual(letter['origin'][1], 0)
                            self.assertAlmostEqual(letter['origin'][0], .2)

    def test_justified_diagonal_join(self):
        # The diagonal uses the full precision of the measured path.
        # Negative tracking makes the adjustment over 20 m on a short path.
        for kind in ('polyline', 'cubic_bezier'):
            with self.subTest(kind=kind):
                s = spec(' '*211 + 'i')
                corners = [[0, 0], [.3, .3], [.3, .2]]
                s.update(alignment='justify', tracking_em=-.5,
                         curve=straight_segments(kind, corners))
                last = layout(validate_contract(s))['glyphs'][-1]
                self.assertEqual(last['origin'], (.3, .4))

    def test_justified_tracking_at_corner(self):
        # With advances .2, .2, .6 the second midpoint is (length - .4)/2.
        # Both totals round to .4002, hiding the difference between an
        # exact join and a midpoint just before the join.
        for height, width in ((.00010000000000001, .00010000000000001),
                              (.0001, .00009999999999999)):
            # Use the same advances with disjoint ink on the cubic.
            for text, kind, points in (
                    ('iiA', 'polyline', [[0, -height], [0, 0], [width, 0], [width, .4]]),
                    ("'i_", 'cubic_bezier', [[0, -height], [0, -.00007], [0, -.00003], [0, 0],
                                            [.00003, 0], [.00007, 0], [width, 0],
                                            [width, -.1], [width, -.3], [width, -.4]])):
                with self.subTest(kind=kind, width=width):
                    s = spec(text)
                    s.update(alignment='justify', tracking_em=-.3, curve=dict(
                        type=kind, glyph_fit='rigid', points_m=points))
                    second = layout(s)['glyphs'][1]
                    if width == height:
                        self.assertEqual(second['origin'], (-.1, 0))
                        self.assertEqual(second['center'], (0, 0))
                    else:
                        self.assertLess(second['center'][1], 0)
                        self.assertEqual(second['origin'][0], 0)

    def test_wrap_leading_and_repeated_spaces(self):
        for text, expected in [('A  B', [0, 2]), (' B', [1]), ('  B', [0, 1])]:
            with self.subTest(text=text):
                s = spec(text); s['line_width_m'] = .6
                self.assertEqual([g['line'] for g in layout(s)['glyphs']], expected)

    def test_curved_ink_overlap_and_holes(self):
        s = spec('HH')
        s['curve'] = dict(type='arc', radius_m=1.01, start_deg=0, sweep_deg=90, glyph_fit='rigid')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            layout(s)
        s['curve'] = dict(type='cubic_bezier', points_m=[[0, 0], [.3, 0], [.6, 0], [.9, 0],
                                                          [.9, .3], [.9, .6], [.9, 2]], glyph_fit='rigid')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            layout(s)
        # A triangle inside O's counter does not intersect its filled triangles.
        _, _, faces = _geometry('O')
        hole = ((.25, .3), (.3, .3), (.275, .35))
        self.assertFalse(any(_triangles_overlap(hole, face) for face in faces))
        self.assertFalse(_triangles_overlap(((0, 0), (1, 0), (0, 1)),
                                            ((1, 0), (1, 1), (0, 1))))

    def test_svg_nonzero_winding_for_overlaps_and_counter(self):
        def winding(rings, x, y):
            count = 0
            for ring in rings:
                for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
                    cross = (x2-x1)*(y-y1) - (x-x1)*(y2-y1)
                    if y1 <= y < y2 and cross > 0: count += 1
                    if y2 <= y < y1 and cross < 0: count -= 1
            return count
        s = spec('ii'); s['tracking_em'] = -.2
        glyphs = layout(s)['glyphs']
        rings = [ring for g in glyphs for ring in g['contours']]
        ink_point = glyphs[0]['triangles'][0]
        x, y = (sum(p[i] for p in ink_point)/3 for i in (0, 1))
        self.assertEqual(abs(winding(rings, x, y)), 2)
        rings = layout(spec('O'))['glyphs'][0]['contours']
        self.assertEqual(winding(rings, .3, .35), 0)
        guide = (pathlib.Path(__file__).resolve().parents[1] / 'references/typography-contracts.md').read_text()
        self.assertIn('use the nonzero fill rule', guide)

    def test_curves_and_errors(self):
        s = spec('AA'); s['tracking_em'] = .2; s['curve'] = dict(type='arc', radius_m=2, start_deg=0, sweep_deg=90, glyph_fit='rigid')
        r = layout(s)
        for i, g in enumerate(r['glyphs']):
            theta = (.3 + .8*i)/2
            self.assertAlmostEqual(g['center'][0], 2*math.cos(theta))
            self.assertAlmostEqual(g['center'][1], 2*math.sin(theta))
        s['tracking_em'] = 0
        s['curve'] = dict(type='cubic_bezier', points_m=[[0,0],[.1,0],[.2,0],[4,0]], glyph_fit='rigid')
        r = layout(s)
        self.assertAlmostEqual(r['glyphs'][1]['center'][0] - r['glyphs'][0]['center'][0], .6, places=5)
        s['curve'] = dict(type='polyline', points_m=[[0,0],[.6,0],[.6,2]], glyph_fit='rigid')
        r = layout(s)
        self.assertAlmostEqual(r['glyphs'][1]['center'][0], .6)
        self.assertAlmostEqual(r['glyphs'][1]['center'][1], .3)
        s['curve'] = dict(type='polyline', points_m=[[0,0],[.5,0]], glyph_fit='rigid')
        with self.assertRaises(ValueError): layout(s)
        s['curve'] = dict(type='arc', radius_m=2, start_deg=0, sweep_deg=90, glyph_fit='bent')
        with self.assertRaises(ValueError): layout(s)
        s = spec(); s['font'] = dict(source='file', file=None)
        with self.assertRaises(ValueError): layout(s)
