import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_svg import parse_svg, rasterize, omitted


def document(body):
    return parse_svg(('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">' + body + '</svg>').encode())


class ClipTests(unittest.TestCase):
    def test_clipped_opacity_chain_shares_live_span_budget(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        rect = '<rect width="10" height="10"/>'
        frame = f'<defs><clipPath id="c">{rect}</clipPath></defs><g clip-path="url(#c)">'
        depth = 50
        chain = '<g opacity=".99">' * depth + rect + '</g>' * depth
        branches = ('<g opacity=".99">' + rect) * depth + rect + '</g>' * depth
        with patch.dict(vector_svg.LIMITS, live_spans=12):
            image = rasterize(document(frame + chain + '</g>'))
            self.assertEqual(image.getpixel((5, 5))[3], round(255 * .99 ** depth))
            with self.assertRaises(RigError) as caught:
                rasterize(document(frame + branches + '</g>'))
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_live_span_limit_includes_merge_output_and_lookahead(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        # Two single-span siblings. A single sample needs both inputs and
        # the result. A second sample keeps both next inputs live as well.
        for height, limit in (('.0625', 2), ('.125', 4)):
            with self.subTest(height=height), patch.dict(vector_svg.LIMITS, live_spans=limit):
                doc = document('<g>' + f'<rect width="10" height="{height}"/>' * 2 + '</g>')
                canvas = vector_svg._Canvas(10, 10)
                with self.assertRaises(RigError) as caught:
                    next(canvas.node_samples(doc.layers[0].node, vector_svg.IDENTITY, 1))
                self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_live_span_limit_includes_clip_masks(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        doc = document('<defs><clipPath id="c"><path d="M0 0h2v1H0Z M4 0h2v1H4Z"/></clipPath></defs>'
                       '<rect width="1" height=".0625" clip-path="url(#c)"/>')
        # The paint and final intersection each have just one interval.
        with patch.dict(vector_svg.LIMITS, live_spans=2):
            with self.assertRaises(RigError) as caught:
                rasterize(doc)
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_cumulative_span_work_limits_nested_overlays(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError

        bars = '<path d="' + ' '.join(f'M{x} 0h1v1H{x}Z' for x in (0, 2, 4, 6)) + '"/>'
        frame = ('<defs><clipPath id="c"><rect width="8" height="1"/></clipPath></defs>'
                 '<g clip-path="url(#c)">')
        overlay = '<rect width="8" height="1" fill="red" fill-opacity=".5"/>'
        shallow = document(frame + bars + overlay + '</g>')
        deep = document(frame + '<g>' * 6 + bars + (overlay + '</g>') * 6 + '</g>')
        with patch.dict(vector_svg.LIMITS, live_spans=128, crossings=1000):
            self.assertEqual(rasterize(deep).getpixel((0, 0)), (251, 0, 0, 255))
            with patch.dict(vector_svg.LIMITS, span_operations=600):
                for _ in range(2):
                    self.assertEqual(rasterize(shallow).getpixel((0, 0)), (128, 0, 0, 255))
                with self.assertRaises(RigError) as caught:
                    rasterize(deep)
                self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')
                self.assertIn('span operations', str(caught.exception))

    def test_cumulative_span_work_counts_opacity_scaling(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError

        doc = document('<g opacity=".5">' + '<rect width="1" height=".0625"/>' * 2 + '</g>')
        canvas = vector_svg._Canvas(10, 10)
        # The two input intervals use up the budget before the opacity pass.
        with patch.dict(vector_svg.LIMITS, span_operations=2):
            with self.assertRaises(RigError) as caught:
                next(canvas.node_samples(doc.layers[0].node, vector_svg.IDENTITY, 0.5))
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_cumulative_span_work_counts_empty_intersections(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError

        canvas = vector_svg._Canvas(10, 10)
        # Disjoint intervals still require comparisons despite producing no output.
        with patch.dict(vector_svg.LIMITS, span_operations=2):
            with self.assertRaises(RigError) as caught:
                canvas.intersect([(0, 1), (2, 3), (4, 5)], [(6, 7)])
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_hidden_clip_children_do_not_resolve_references(self):
        for attr in ('visibility="hidden"', 'display="none"'):
            with self.subTest(attr=attr):
                doc = document('<defs><clipPath id="c"><rect width="5" height="10"/>'
                               f'<circle {attr} clip-path="url(#missing)" r="2"/>'
                               '</clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
                self.assertFalse(omitted(doc))
                self.assertEqual([rasterize(doc).getpixel((x, 5))[3] for x in (2, 7)], [255, 0])

        doc = document('<defs><clipPath id="c"><g visibility="hidden"><rect visibility="visible" '
                       'width="5" height="10"/></g></clipPath></defs>'
                       '<rect width="10" height="10" clip-path="url(#c)"/>')
        self.assertEqual(rasterize(doc).getpixel((2, 5))[3], 255)

    def test_clip_metadata_does_not_change_silhouette(self):
        def make(extra):
            return document(f'<defs><clipPath id="c">{extra}<rect width="5" height="10"/>'
                            '</clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
        plain = make('')
        decorated = make('<title>Frame</title><desc>description</desc><metadata>data</metadata>')
        self.assertEqual(omitted(decorated), omitted(plain))
        self.assertEqual(rasterize(decorated).tobytes(), rasterize(plain).tobytes())
        for extra in ('<text>text</text>', '<use href="#x"/>'):
            self.assertIn('clip-path', [item.feature for item in omitted(make(extra))])

    def test_fill_and_stroke_share_clipped_coverage(self):
        doc = document('<defs><clipPath id="c"><rect x="0.5" width="9.5" height="10"/>'
                       '</clipPath></defs><rect width="10" height="10" stroke="black" '
                       'stroke-width="2" clip-path="url(#c)"/>')
        self.assertEqual(rasterize(doc).getpixel((0, 5)), (0, 0, 0, 128))

    def test_clipped_paints_mix_in_order_before_averaging(self):
        doc = document('<defs><clipPath id="c"><rect x="0.5" width="9.5" height="10"/>'
                       '</clipPath></defs><rect width="10" height="10" fill="red" '
                       'stroke="blue" stroke-opacity="0.5" stroke-width="2" clip-path="url(#c)"/>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((0, 5)), (128, 0, 128, 128))
        self.assertEqual(image.getpixel((2, 5)), (255, 0, 0, 255))
        self.assertEqual(image.getpixel((9, 5)), (128, 0, 128, 255))

    def test_clipped_disjoint_fill_and_stroke_are_averaged(self):
        doc = document('<defs><clipPath id="c"><rect width="10" height="10"/>'
                       '</clipPath></defs><rect x="1" y="1" width="5" height="8" fill="red" '
                       'stroke="blue" stroke-width="1" clip-path="url(#c)"/>')
        self.assertEqual(rasterize(doc).getpixel((1, 5)), (128, 0, 128, 255))

    def test_clipped_group_rounds_after_combining_colors(self):
        for opacity, alpha in (('.3', 77), ('.2999999999999999', 76), ('.29999999999999999', 76)):
            with self.subTest(opacity=opacity):
                doc = document('<defs><clipPath id="c"><rect width="10" height="10"/></clipPath></defs>'
                               f'<g clip-path="url(#c)" opacity="{opacity}">'
                               '<rect width="1.5" height="1" fill="red"/>'
                               '<rect x="1.5" width="1.5" height="1" fill="blue"/></g>')
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 0)) for x in range(4)],
                                 [(255, 0, 0, alpha), (128, 0, 128, alpha),
                                  (0, 0, 255, alpha), (0, 0, 0, 0)])

    def test_clipped_stroke_rounds_after_paint_and_group_opacity(self):
        # Ten alpha units at half strength and 70% opacity give 3.5.
        for outer, inner in (('70%', '1'), ('1', '70%')):
            with self.subTest(outer=outer):
                doc = document('<defs><clipPath id="c"><rect width="10" height="10"/></clipPath></defs>'
                               f'<g opacity="{outer}"><g clip-path="url(#c)" opacity="{inner}">'
                               '<path d="M0 1H10" stroke="#ff00000a" stroke-opacity=".5" stroke-width="2"/>'
                               '</g></g>')
                self.assertEqual(rasterize(doc).getpixel((0, 0)), (255, 0, 0, 4))

    def test_clipped_pixels_round_after_parent_fade(self):
        body = ('<defs><clipPath id="c"><rect width="1" height="1"/></clipPath></defs>'
                '<rect width="1" height="1" fill="#ff000032" clip-path="url(#c)"/>'
                '<rect x="1" width="1" height="1"/>')
        group = document(f'<g opacity="29%">{body}</g>')
        root = parse_svg(('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" opacity="29%">'
                          f'{body}</svg>').encode())
        for doc in (group, root):
            self.assertEqual(rasterize(doc).getpixel((0, 0)), (255, 0, 0, 15))

    def test_parent_fade_composites_nested_clip_before_averaging(self):
        body = ('<defs><clipPath id="c"><rect width=".5" height="1"/></clipPath></defs>'
                '<rect width=".5" height="1" fill="red"/>'
                '<g id="front"><rect width="1" height="1" fill="blue" clip-path="url(#c)"/></g>')
        group = document(f'<g opacity="40%">{body}</g>')
        root = parse_svg(('<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" opacity="40%">'
                          f'{body}</svg>').encode())
        # Blue covers every red sample, even when the parent has no fade.
        for name, doc, selection, alpha in (
                ('group', group, None, 51), ('root', root, None, 51), ('layer', root, 'front', 51),
                ('opaque group', document(f'<g>{body}</g>'), None, 128),
                ('opaque root', document(body), None, 128)):
            with self.subTest(name=name):
                self.assertEqual(rasterize(doc, selection).getpixel((0, 0)), (0, 0, 255, alpha))

    def test_root_fade_preserves_fractional_clipped_alpha(self):
        doc = parse_svg(b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" opacity="40%">'
                        b'<defs><clipPath id="c"><rect width=".6875" height="1"/></clipPath></defs>'
                        b'<rect width="1" height="1" fill="#ff000002" clip-path="url(#c)"/></svg>')
        self.assertEqual(rasterize(doc).getpixel((0, 0)), (255, 0, 0, 1))

    def test_clipped_overlay_rounds_color_channels_after_blending(self):
        doc = document('<defs><clipPath id="c"><rect width="10" height="10"/></clipPath></defs>'
                       '<g clip-path="url(#c)"><rect width="1" height="1"/>'
                       '<rect width="1" height="1" fill="rgba(50,0,0,29%)"/></g>')
        self.assertEqual(rasterize(doc).getpixel((0, 0)), (15, 0, 0, 255))

    def test_group_composites_before_averaging_clip_edges(self):
        for edge in ('x="0.5"', 'y="0.5"'):
            with self.subTest(edge=edge):
                doc = document(f'<defs><clipPath id="c"><rect {edge} width="10" height="10"/>'
                               '</clipPath></defs><g clip-path="url(#c)">'
                               '<rect width="10" height="10" fill="red"/>'
                               '<rect width="10" height="10" fill="blue"/></g>')
                self.assertEqual(rasterize(doc).getpixel((0, 0)), (0, 0, 255, 128))

    def test_partial_overlap_in_clipped_group_preserves_paint_order(self):
        doc = document('<defs><clipPath id="c"><rect x=".25" width="9" height="10"/></clipPath></defs>'
                       '<g clip-path="url(#c)"><rect width="10" height="10" fill="red"/>'
                       '<rect width="10" height="10" fill="blue"/>'
                       '<rect transform="translate(.75 0)" width="5" height="10" fill="lime"/></g>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((0, 5)), (0, 85, 170, 191))
        self.assertEqual(image.getpixel((3, 5)), (0, 255, 0, 255))
        self.assertEqual(image.getpixel((5, 5)), (0, 191, 64, 255))

    def test_nested_clipped_group_fades_after_compositing(self):
        doc = document('<defs><clipPath id="c"><rect x=".5" width="9" height="10"/></clipPath>'
                       '<clipPath id="d"><rect x=".75" width="9" height="10"/></clipPath></defs>'
                       '<g clip-path="url(#c)" opacity=".5"><rect width="10" height="10" fill="red"/>'
                       '<g clip-path="url(#d)" opacity=".5"><rect width="10" height="10" fill="lime"/>'
                       '<rect width="10" height="10" fill="blue"/></g></g>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((0, 5)), (191, 0, 64, 64))
        self.assertEqual(image.getpixel((1, 5)), (128, 0, 128, 128))

    def test_clip_animations_leave_base_state_unchanged(self):
        def make(extra):
            return document(f'<defs><clipPath id="c">{extra}<rect width="5" height="10"/>'
                            '</clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')

        plain = make('')
        for extra in ('<animateTransform attributeName="transform" type="translate" to="5 0" dur="1s"/>',
                      '<g><animate/><animateMotion/><animateColor/><set/><discard/></g>'):
            with self.subTest(extra=extra):
                animated = make(extra)
                self.assertEqual(omitted(animated), omitted(plain))
                self.assertEqual(rasterize(animated).tobytes(), rasterize(plain).tobytes())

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

    def test_clip_transform_boxes_in_nested_definitions(self):
        for definition in ('<clipPath id="c" transform-box="stroke-box"/>',
                           '<clipPath id="c"><g style="transform-box:content-box"/></clipPath>',
                           '<clipPath id="c"><circle class="box" r="4"/></clipPath>'):
            with self.subTest(definition=definition):
                doc = document('<style>.box {transform-box:BORDER-BOX}</style>'
                               f'<defs>{definition}<clipPath id="outer" clip-path="url(#c)"/></defs>'
                               '<g id="a" clip-path="url(#outer)"/><rect id="b" clip-path="url(#c)"/>')
                self.assertEqual([(item.feature, item.layer) for item in omitted(doc)],
                                 [('clip-path', 'a'), ('clip-path', 'b')])

    def test_clip_transform_errors_remain_fatal(self):
        from rig_errors import RigError
        for attr, code in (('transform-box="invalid"', 'SVG_TRANSFORM'),
                           ('transform-box="fill-box" transform="rotate()"', 'SVG_TRANSFORM'),
                           ('transform-box="fill-box" transform-origin="left left"', 'SVG_TRANSFORM'),
                           ('transform="scale(1000000) scale(1000000) scale(10)"', 'SVG_TRANSFORM'),
                           ('transform="translate(1000001)"', 'SVG_NUMBER'),
                           ('transform-box="' + 'x' * 2049 + '"', 'SVG_LIMIT')):
            with self.subTest(attr=attr), self.assertRaises(RigError) as caught:
                document(f'<defs><clipPath id="c"><rect {attr}/></clipPath></defs>'
                         '<rect clip-path="url(#c)"/>')
            self.assertEqual(caught.exception.report['code'], code)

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

    @staticmethod
    def branching_document(width=5, branch_tag='rect width="10" height="10"'):
        definitions = f'<clipPath id="c0"><rect width="{width}" height="10"/></clipPath>'
        for i in range(1, 8):
            branch = f'<{branch_tag} clip-path="url(#c{i-1})"/>'
            definitions += f'<clipPath id="c{i}">{branch}{branch}</clipPath>'
        shape = '<rect width="10" height="10" clip-path="url(#c7)"/>'
        return document(f'<defs>{definitions}</defs><g>{shape}{shape}</g>{shape}')

    def test_shared_clip_repr_is_short(self):
        doc = self.branching_document()
        self.assertFalse(omitted(doc))
        description = repr(doc.layers[1].node.clip)
        self.assertIn('c7', description)
        self.assertLess(len(description), 100)
        self.assertLess(len(repr(doc)), 4096)

    def test_shared_clip_hash_visits_each_path_once(self):
        import pickle
        from unittest.mock import patch
        from vector_svg import Subpath
        first, second = self.branching_document(), self.branching_document()
        serialized = pickle.dumps(first)
        # 15 clip rectangles and three painted rectangles, across two layers.
        with patch.object(Subpath, '__hash__', autospec=True, side_effect=Subpath.__hash__) as visits:
            result = hash(first)
            self.assertLessEqual(visits.call_count, 18)
            self.assertEqual(hash(first), result)
            self.assertLessEqual(visits.call_count, 21)
        self.assertEqual(hash(second), result)
        # A process-specific cached hash must not travel with the document.
        self.assertEqual(pickle.dumps(first), serialized)

    def test_shared_clip_equality_visits_each_path_pair_once(self):
        from unittest.mock import patch
        from vector_svg import Subpath
        first, second = self.branching_document(), self.branching_document()
        group = first.layers[0].node
        clip = first.layers[1].node.clip
        for left, right, limit in ((first, second, 18), (group, second.layers[0].node, 17),
                                   (clip, second.layers[1].node.clip, 15)):
            with self.subTest(limit=limit), patch.object(
                    Subpath, '__eq__', autospec=True, side_effect=Subpath.__eq__) as visits:
                self.assertEqual(left, right)
                self.assertLessEqual(visits.call_count, limit)
        # Compare clips directly so the document digest cannot mask a missed difference.
        self.assertNotEqual(clip, self.branching_document(width=4).layers[1].node.clip)

    def test_repeated_references_are_bounded(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        doc = self.branching_document()
        image = rasterize(doc)
        self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])
        for drawing in (doc, self.branching_document(branch_tag='g')):
            with patch.dict(vector_svg.LIMITS, elements=30):
                with self.assertRaises(RigError) as caught:
                    rasterize(drawing)
                self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_definition_ancestors_supply_inherited_styles(self):
        doc = document('<style>.holes {clip-rule: evenodd} .hidden {visibility:hidden}</style>'
                       '<defs class="holes"><g><clipPath id="c"><path d="M0 0H10V10H0Z M2 2H8V8H2Z"/></clipPath></g>'
                       '<g class="hidden"><clipPath id="h"><rect width="10" height="10"/>'
                       '<rect x="4" y="4" width="2" height="2" visibility="visible"/></clipPath></g></defs>'
                       '<rect width="10" height="10" clip-path="url(#c)"/>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((1, 1))[3], 255)
        self.assertEqual(image.getpixel((3, 3))[3], 0)
        hidden = document('<defs visibility="hidden"><clipPath id="h"><rect width="10" height="10"/>'
                          '<rect x="4" y="4" width="2" height="2" visibility="visible"/></clipPath></defs>'
                          '<rect width="10" height="10" clip-path="url(#h)"/>')
        image = rasterize(hidden)
        self.assertEqual(image.getpixel((1, 1))[3], 0)
        self.assertEqual(image.getpixel((4, 4))[3], 255)

    def test_display_on_clip_root_and_child(self):
        doc = document('<defs><clipPath id="c" display="none"><rect width="5" height="10"/>'
                       '<rect x="5" width="5" height="10" display="none"/></clipPath></defs>'
                       '<rect width="10" height="10" clip-path="url(#c)"/>')
        image = rasterize(doc)
        self.assertEqual(image.getpixel((2, 2))[3], 255)
        self.assertEqual(image.getpixel((7, 2))[3], 0)

    def test_conditional_clip_is_reported_per_layer(self):
        from rig_errors import RigError
        for attr in ('systemLanguage', 'requiredFeatures', 'requiredExtensions'):
            with self.subTest(attr=attr):
                doc = document(f'<defs><clipPath id="c"><rect width="10" height="10" {attr}="fr"/>'
                               '</clipPath></defs><rect id="a" width="10" height="10" clip-path="url(#c)"/>'
                               '<rect id="b" width="10" height="10" clip-path="url(#c)"/>')
                self.assertEqual([(item.feature, item.layer) for item in omitted(doc)],
                                 [('clip-path', 'a'), ('clip-path', 'b')])
                for layer in ('a', 'b'):
                    with self.assertRaises(RigError) as caught:
                        rasterize(doc, layer)
                    self.assertEqual(caught.exception.report['code'], 'SVG_UNSUPPORTED')

    def test_hidden_shape_does_not_resolve_clip_but_group_does(self):
        doc = document('<g><rect width="10" height="10"/><circle visibility="hidden" '
                       'clip-path="url(#missing)" r="2"/></g>')
        self.assertFalse(omitted(doc))
        self.assertEqual(rasterize(doc).getpixel((1, 1))[3], 255)
        doc = document('<g visibility="hidden" clip-path="url(#missing)">'
                       '<rect visibility="visible" width="10" height="10"/></g>')
        self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])

    def test_repeated_degenerate_clip_segments_are_bounded(self):
        from unittest.mock import patch
        import vector_svg
        from rig_errors import RigError
        doc = document('<defs><clipPath id="c"><path d="M0 0' + ' L0 0' * 10 + '"/>'
                       '</clipPath></defs>' + '<rect width="1" height="1" clip-path="url(#c)"/>' * 3)
        with patch.dict(vector_svg.LIMITS, clip_segments=25):
            with self.assertRaises(RigError) as caught:
                rasterize(doc)
            self.assertEqual(caught.exception.report['code'], 'SVG_LIMIT')

    def test_display_none_skips_unsupported_clip_subtrees(self):
        for child in ('<text class="off">label</text>',
                      '<rect display="none" systemLanguage="fr"/>',
                      '<g style="display:none" transform="invalid"><use href="#x"/></g>'):
            with self.subTest(child=child):
                doc = document('<style>.off {display:none}</style>'
                               f'<defs><clipPath id="c">{child}<rect width="5" height="10"/>'
                               '</clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
                self.assertFalse(omitted(doc))
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])
        for child in ('<text>label</text>', '<rect systemLanguage="fr"/>'):
            doc = document(f'<defs><clipPath id="c">{child}</clipPath></defs>'
                           '<rect width="10" height="10" clip-path="url(#c)"/>')
            self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])

    def test_hidden_conditional_clip_shapes_preserve_visible_siblings(self):
        for attr in ('systemLanguage', 'requiredFeatures', 'requiredExtensions'):
            with self.subTest(attr=attr):
                doc = document('<defs><clipPath id="c"><rect width="5" height="10"/>'
                               f'<circle visibility="hidden" {attr}="fr" r="10"/>'
                               '</clipPath></defs><rect width="10" height="10" clip-path="url(#c)"/>')
                self.assertFalse(omitted(doc))
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])
        doc = document('<defs><clipPath id="c"><g visibility="hidden" systemLanguage="fr">'
                       '<rect visibility="visible" width="5" height="10"/></g></clipPath></defs>'
                       '<rect width="10" height="10" clip-path="url(#c)"/>')
        self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])

    def test_clip_ancestor_shares_layer_declaration_budget(self):
        from unittest.mock import patch
        import vector_svg
        with patch.dict(vector_svg.LIMITS, css_declarations=1):
            doc = document('<g style="fill:red"><clipPath id="c"><rect width="5" height="10"/>'
                           '</clipPath><rect width="10" height="10" clip-path="url(#c)"/></g>')
        self.assertFalse(omitted(doc))
        self.assertEqual(rasterize(doc).getpixel((2, 5)), (255, 0, 0, 255))

    def test_clip_retries_charge_source_geometry_and_styles_once(self):
        from unittest.mock import patch
        import vector_svg
        prefix = ''.join(f'<clipPath id="c{i}" clip-path="url(#c{i+1})"/>' for i in range(62))
        definitions = (f'<defs>{prefix}<clipPath id="c62" style="clip-rule:evenodd">'
                       '<rect width="5" height="10" style="visibility:visible"/>'
                       '<rect width="10" height="10" clip-path="url(#empty)"/>'
                       '</clipPath><clipPath id="empty"/></defs>')
        for order in ((0, 62), (62, 0)):
            layers = ''.join(f'<rect id="r{i}" width="10" height="10" clip-path="url(#c{i})"/>'
                             for i in order)
            for budget in (dict(segments=16), dict(css_declarations=2)):
                with self.subTest(order=order, budget=budget), patch.dict(vector_svg.LIMITS, **budget):
                    doc = document(definitions + layers)
                    self.assertEqual([(item.layer, item.feature) for item in omitted(doc)],
                                     [('r0', 'clip-path')])
                    image = rasterize(doc, 'r62')
                    self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])

    def test_clip_depth_is_independent_of_layer_order(self):
        definitions = ''.join(f'<clipPath id="c{i}" clip-path="url(#c{i+1})"/>'
                              for i in range(1, 64))
        definitions += ('<clipPath id="c64" clip-path="url(#c65)">'
                        '<rect width="10" height="10"/></clipPath>')
        definitions += '<clipPath id="c65"><rect width="5" height="10"/></clipPath>'
        for order in ((1, 64, 2, 3), (64, 3, 2, 1)):
            with self.subTest(order=order):
                layers = ''.join(f'<rect id="r{i}" width="10" height="10" clip-path="url(#c{i})"/>'
                                 for i in order)
                doc = document(f'<defs>{definitions}</defs>{layers}')
                self.assertEqual(sorted((item.layer, item.feature) for item in omitted(doc)),
                                 [('r1', 'clip-path'), ('r2', 'clip-path')])
                image = rasterize(doc, 'r64')
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])
                self.assertIsNotNone(doc.layers[order.index(3)].node.clip)

    def test_nonbreaking_space_is_part_of_clip_id(self):
        short = '<clipPath id="c"/>'
        full = '<clipPath id="c&#160;"><rect width="5" height="10"/></clipPath>'
        for ref in ('url(#c&#160;)', 'url(#c%C2%A0)', "url('#c&#160;')", 'url(&quot;#c&#160;&quot;)'):
            shape = f'<rect width="10" height="10" clip-path="{ref}"/>'
            with self.subTest(ref=ref, present=False):
                doc = document(f'<defs>{short}</defs>{shape}')
                self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])
            with self.subTest(ref=ref, present=True):
                doc = document(f'<defs>{short}{full}</defs>{shape}')
                self.assertFalse(omitted(doc))
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])

    def test_quoted_clip_fragments(self):
        for ref in ("url('#frame(1)')", "url(&quot;#frame(1)&quot;)", 'url(#frame%281%29)'):
            with self.subTest(ref=ref):
                doc = document('<defs><clipPath id="frame(1)"><rect width="5" height="10"/>'
                               f'</clipPath></defs><rect width="10" height="10" clip-path="{ref}"/>')
                self.assertFalse(omitted(doc))
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])

    def test_unpaired_clip_quotes_are_unsupported(self):
        for ref in ("url('#c)", "url(#c')", "url('#c&quot;)"):
            with self.subTest(ref=ref):
                doc = document(f'<defs><clipPath id="c"/></defs><rect clip-path="{ref}"/>')
                self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])

    def test_duplicate_ids_resolve_in_document_order(self):
        first_wins = (
            ('clip before shape',
             '<defs><clipPath id="c"><rect width="5" height="10"/></clipPath></defs>'
             '<rect id="c" width="10" height="10" clip-path="url(#c)"/>'),
            ('two clipPaths',
             '<defs><clipPath id="c"><rect width="5" height="10"/></clipPath>'
             '<clipPath id="c"><rect x="5" width="5" height="10"/></clipPath></defs>'
             '<rect width="10" height="10" clip-path="url(#c)"/>'),
            ('nested clipPath before sibling clipPath',
             '<defs><g><clipPath id="c"><rect width="5" height="10"/></clipPath></g>'
             '<clipPath id="c"><rect x="5" width="5" height="10"/></clipPath></defs>'
             '<rect width="10" height="10" clip-path="url(#c)"/>'),
        )
        for name, body in first_wins:
            with self.subTest(case=name):
                doc = document(body)
                self.assertFalse(omitted(doc))
                image = rasterize(doc)
                self.assertEqual([image.getpixel((x, 5))[3] for x in (2, 7)], [255, 0])

        with self.subTest(case='shape before clip'):
            doc = document('<rect id="c" width="10" height="10" clip-path="url(#c)"/>'
                           '<defs><clipPath id="c"><rect width="5" height="10"/></clipPath></defs>')
            self.assertEqual([item.feature for item in omitted(doc)], ['clip-path'])
