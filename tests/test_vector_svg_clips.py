import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_svg import parse_svg, rasterize, omitted


def document(body):
    return parse_svg(('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">' + body + '</svg>').encode())


class ClipTests(unittest.TestCase):
    def test_frame_and_empty(self):
        doc = document('<defs><clipPath id="c"><rect x="2" y="2" width="4" height="4"/></clipPath><clipPath id="e"/></defs><g clip-path="url(#c)"><rect width="10" height="10" fill="red"/><rect width="10" height="10" fill="blue"/></g><rect width="10" height="10" clip-path="url(#e)"/>')
        self.assertFalse(omitted(doc))
        image = rasterize(doc)
        self.assertEqual(image.getpixel((3, 3)), (0, 0, 255, 255))
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertIsNotNone(doc.layers[0].node.clip)

    def test_evenodd_transform_and_nested(self):
        doc = document('<defs><clipPath id="inner"><rect width="5" height="10"/></clipPath><clipPath id="c" transform="translate(1 0)" clip-path="url(#inner)"><path clip-rule="evenodd" d="M0 0H8V8H0Z M2 2H6V6H2Z"/></clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((1, 1))[3], 255)
        self.assertEqual(image.getpixel((3, 3))[3], 0)
        self.assertEqual(image.getpixel((7, 1))[3], 0)

    def test_bad_references_are_reported(self):
        for defs, ref in [('', 'missing'), ('<rect id="x"/>', 'x'), ('<clipPath id="a" clip-path="url(#b)"/><clipPath id="b" clip-path="url(#a)"/>', 'a'), ('<clipPath id="x"><text>hi</text></clipPath>', 'x'), ('<clipPath id="x" clipPathUnits="objectBoundingBox"/>', 'x')]:
            with self.subTest(ref=ref, defs=defs):
                doc = document(f'<defs>{defs}</defs><rect width="10" height="10" clip-path="url(#{ref})"/>')
                self.assertIn('clip-path', [item.feature for item in omitted(doc)])

    def test_nested_edges_intersect_before_coverage(self):
        doc = document('<defs><clipPath id="a"><rect x="0.5" width="9" height="10"/></clipPath><clipPath id="b"><rect x="0.5" width="9" height="10"/></clipPath></defs><g clip-path="url(#a)"><rect width="10" height="10" clip-path="url(#b)"/></g>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((0, 2))[3], 128)
        self.assertEqual(image.getpixel((9, 2))[3], 128)

    def test_union_and_css_shape_diagnostic(self):
        doc = document('<defs><clipPath id="c"><rect width="3" height="3"/><rect x="6" width="3" height="3"/></clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
        image = rasterize(doc)
        self.assertEqual([image.getpixel((x, 1))[3] for x in (1, 4, 7)], [255, 0, 255])
        doc = document('<rect width="10" height="10" style="clip-path:circle(30%)"/>')
        self.assertEqual(omitted(doc)[0].feature, 'clip-path')

    def test_repeated_references_are_bounded(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        definitions = '<clipPath id="c0"><rect width="10" height="10"/></clipPath>'
        for i in range(1, 8):
            definitions += f'<clipPath id="c{i}"><g clip-path="url(#c{i-1})"/><g clip-path="url(#c{i-1})"/></clipPath>'
        doc = document(f'<defs>{definitions}</defs><rect width="10" height="10" clip-path="url(#c7)"/>')
        with patch.dict(vector_svg.LIMITS, elements=30):
            with self.assertRaises(RigError) as caught:
                rasterize(doc)
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')
