import copy
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from typography_contracts import CONVENTIONS, LAYOUT
from typography_layout import layout


def spec(text='A8O&B'):
    return dict(schema_version=1, kind=LAYOUT, id='test', version='1.0.0',
                conventions=copy.deepcopy(CONVENTIONS[LAYOUT]), text=text,
                font=dict(source='builtin:geometric-sans', file=None), size_m=1,
                tracking_em=0, leading_em=1.2, alignment='left',
                line_width_m=None, curve=dict(type='none'))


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

    def test_curves_and_errors(self):
        s = spec('AA'); s['curve'] = dict(type='arc', radius_m=2, start_deg=0, sweep_deg=90, glyph_fit='rigid')
        r = layout(s)
        for i, g in enumerate(r['glyphs']):
            theta = (.3 + .6*i)/2
            self.assertAlmostEqual(g['center'][0], 2*math.cos(theta))
            self.assertAlmostEqual(g['center'][1], 2*math.sin(theta))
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
