"""Hardened SVG layers and their transparent PNGs. Every fixture is a synthetic document."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import vector_svg
from rig_errors import RigError
from vector_svg import Group, Paint, Shape, load_svg, omitted, parse_svg, rasterize

XMLNS = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
INKSCAPE = 'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"'
CHARACTER = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg {XMLNS} {INKSCAPE} width="40" height="40" viewBox="0 0 40 40">
  <title>Synthetic fixture</title>
  <metadata><x:note xmlns:x="urn:example" resource="http://example.invalid/">ignored</x:note></metadata>
  <style>.ink {{ fill: #102030 }}</style>
  <g id="torso" inkscape:label="Torso"><rect x="10" y="20" width="20" height="15" fill="#c04020"/></g>
  <g id="head" transform="translate(20 12)"><circle r="8" fill="#ffcc99"/>
    <g id="eyes"><rect class="ink" x="-4" y="-2" width="2" height="2"/><rect class="ink" x="2" y="-2" width="2" height="2"/></g></g>
  <g id="hat" style="display:none"><polygon points="12,6 28,6 20,0" fill="blue"/></g>
  <path d="M0 38h40v2H0z" fill="green"/>
</svg>'''


def svg(body, attributes='width="20" height="20"'):
    return f'<svg {XMLNS} {attributes}>{body}</svg>'.encode()


def draw(body, attributes='width="20" height="20"', **options):
    return rasterize(parse_svg(svg(body, attributes)), **options)


class VectorSvgTests(unittest.TestCase):
    def refuses(self, code, action, *args, **options):
        with self.assertRaises(RigError) as caught:
            action(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        return caught.exception

    def same(self, first, second):
        self.assertEqual(first.size, second.size)
        self.assertIsNone(ImageChops.difference(first, second).getbbox(alpha_only=False))

    # ---- CSS, references and work limits

    def test_css_whitespace_in_properties_and_values_is_ascii_only(self):
        rect = '<rect width="4" height="4" class="ink" {}/>'
        for style in ('&#160;display:none', 'display&#160;:none'):
            for body in (rect.format(f'style="{style}"'), f'<style>.ink{{{style}}}</style>' + rect.format('')):
                with self.subTest(body=body):
                    self.assertEqual(draw(body).getbbox(), (0, 0, 4, 4))
        for code, attr in (('SVG_STYLE', 'display="none&#160;"'),
                           ('SVG_STYLE', 'style="visibility:&#160;hidden"'),
                           ('SVG_LENGTH', 'transform-origin="2&#160;3"'),
                           ('SVG_COLOR', 'fill="rgb(255&#160;0 0)"'),
                           ('SVG_LENGTH', 'stroke="red" stroke-dasharray="0&#160;0"')):
            with self.subTest(attr=attr):
                self.refuses(code, parse_svg, svg(rect.format(attr)))
        self.refuses('SVG_STYLE', parse_svg, svg('<style media="screen&#160;">rect{display:none}</style>'))

    def test_css_geometry_cannot_bypass_root_size_or_transform_checks(self):
        for declaration in ('min-width:40px', 'max-height:2px', 'inline-size:40px', 'block-size:2px',
                            '-webkit-transform-origin-x:10px', '-webkit-transform-origin-y:10px'):
            for data in (svg('', f'viewBox="0 0 20 20" style="{declaration}"'),
                         svg(f'<style>svg{{{declaration}}}</style>')):
                with self.subTest(declaration=declaration):
                    self.refuses('SVG_STYLE', parse_svg, data)

    def test_css_string_sources_and_animated_sources_are_checked(self):
        for body in ("""<rect style="background:src('other.svg')"/>""",
                     "<style>rect{mask-image:image('other.png')}</style>",
                     '<image><set attributeName="src" to="other.png"/></image>'):
            with self.subTest(body=body):
                code = 'SVG_SCRIPT' if '<set ' in body else 'SVG_EXTERNAL_REFERENCE'
                self.refuses(code, parse_svg, svg(body))

    def test_css_declaration_budget_is_shared_with_inline_styles(self):
        body = '<style>g{fill:red}</style><g style="fill:blue"><rect style="fill:green"/></g>'
        with patch.dict(vector_svg.LIMITS, css_declarations=3):
            parse_svg(svg(body))
        with patch.dict(vector_svg.LIMITS, css_declarations=2):
            self.refuses('SVG_LIMIT', parse_svg, svg(body))

    def test_collapsed_stroke_curves_charge_samples_before_filtering(self):
        # A wide stroke requests many samples, but all are closer than the
        # tolerance and a butt cap at a single point produces no edges.
        path = '<path d="M0 0C.000001 0 -.000001 0 0 0" fill="none" stroke="red" stroke-width="1000000"/>'
        self.assertIsNone(draw(path).getbbox())
        with patch.dict(vector_svg.LIMITS, curve_points=5000):
            self.assertIsNone(draw(path).getbbox())
            self.refuses('SVG_LIMIT', draw, path * 2)

    def test_crossing_limit_precedes_scanline_allocation(self):
        canvas = vector_svg._Canvas(20, 20)
        image = canvas.new()
        edges = canvas.edges([[(0, 0), (10, 0), (10, 1), (0, 1)]], vector_svg.IDENTITY)
        with patch.dict(vector_svg.LIMITS, crossings=31), patch.object(
                vector_svg, 'int', wraps=int, create=True) as convert:
            self.refuses('SVG_LIMIT', canvas.paint, image, edges, 'nonzero', (0, 0, 0), 1)
            convert.assert_not_called()

    def test_dense_crossings_are_batched_without_changing_coverage(self):
        path = 'M0 0L14 1V4L0 3zM1 1L5 2V3L1 2z'
        for rule in ('evenodd', 'nonzero'):
            body = f'<path d="{path}" fill-rule="{rule}"/>'
            expected = draw(body)
            with patch.dict(vector_svg.LIMITS, crossing_batch=8), patch.object(
                    vector_svg, '_spans', wraps=vector_svg._spans) as batches:
                self.same(draw(body), expected)
            self.assertGreater(batches.call_count, 4)
            self.assertLessEqual(max(len(call.args[0]) for call in batches.call_args_list), 8)

    def test_fill_box_refused_even_at_default_origin(self):
        for origin in ('', ';transform-origin:0 0'):
            with self.subTest(origin=origin):
                self.refuses('SVG_TRANSFORM', parse_svg, svg(
                    '<rect x="10" y="10" width="4" height="2" transform="rotate(180)" '
                    f'style="transform-box:fill-box{origin}"/>'))

    def test_display_contents_refused_on_layers_and_children(self):
        rect = '<rect width="10" height="10" style="display:CoNtEnTs"/>'
        for body in (rect, f'<g>{rect}</g>'):
            with self.subTest(body=body):
                self.refuses('SVG_STYLE', parse_svg, svg(body))

    def test_nonbreaking_space_is_not_trimmed_from_class_selector(self):
        body = '<style>.hidden&#160;{display:none}</style><rect class="hidden" width="5" height="5"/>'
        self.refuses('SVG_STYLE', parse_svg, svg(body))

    def test_class_tokens_use_ascii_whitespace(self):
        body = ('<style>.hidden{display:none}</style>'
                '<rect width="5" height="5" class="hidden&#160;part"/>'
                '<rect x="5" width="5" height="5" class="hidden part"/>'
                '<rect x="10" width="5" height="5" class="part&#9;hidden"/>')
        self.assertEqual(draw(body).getbbox(), (0, 0, 5, 5))

    def test_local_link_cannot_ping(self):
        link = '<a href="#head" ping="{}"><rect id="head" width="5" height="5"/></a>'
        self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg(link.format('https://example.invalid/audit')))
        self.assertEqual(draw(link.format(' &#9; ')).getbbox(), (0, 0, 5, 5))
        self.refuses('SVG_SCRIPT', parse_svg, svg('<a><set attributeName="ping" to="audit"/></a>'))

    def test_zigzag_coverage_is_composited_in_bounded_strips(self):
        bands = ''.join(f'M{x} 1l8 4 -8 4 8 4 -8 4h3l8 -4 -8 -4 8 -4 -8 -4z' for x in (0, 4, 8))
        body = f'<path d="{bands}" opacity=".6"/>'
        expected = draw(body)
        self.assertEqual(expected.getbbox(), (0, 1, 19, 17))
        with patch.dict(vector_svg.LIMITS, strip_pixels=60), patch.object(
                Image, 'frombytes', wraps=Image.frombytes) as masks:
            self.same(draw(body), expected)
        sizes = [call.args[1] for call in masks.call_args_list if call.args[0] == 'L']
        self.assertGreater(len(sizes), 1)
        self.assertTrue(all(width * height <= 60 for width, height in sizes))

    def test_unresolved_visibility_is_refused(self):
        rect = '<rect width="10" height="10"/>'
        for body in ('<rect width="10" height="10" style="visibility:var(--state, visible)"/>',
                     f'<g visibility="var(--state, visible)">{rect}</g>',
                     '<style>g{visibility:unknown}</style><g>' + rect + '</g>'):
            with self.subTest(body=body):
                self.refuses('SVG_STYLE', parse_svg, svg(body))
        self.assertEqual(draw('<g visibility="hidden"><rect width="10" height="10" '
                              'visibility="ViSiBlE"/></g>').getbbox(), (0, 0, 10, 10))

    def test_css_declaration_boundaries(self):
        for value in ("'a;display:none;b:c'", '"a;display:none;b:c"', 'f(g(a);display:none;b:c)'):
            rule = f'--note:{value};fill:red'
            inline = rule.replace('"', '&quot;')
            for body in (f'<rect width="10" height="10" style="{inline}"/>',
                         f'<style>.a{{{rule}}}</style><rect class="a" width="10" height="10"/>'):
                with self.subTest(body=body):
                    self.assertEqual(draw(body).getpixel((2, 2)), (255, 0, 0, 255))
        for value in ("'a;display:none", "'a&#10;b'", 'f(a;display:none', 'a);display:none'):
            self.refuses('SVG_STYLE', parse_svg, svg(f'<rect style="--note:{value}"/>'))

    def test_image_sets_are_checked_before_property_filtering(self):
        for body in ('<rect style="background-image:image-set(&quot;other.png&quot; 1x)"/>',
                     "<style>.a{mask-image:-WEBKIT-image-set('other.png' 2x)}</style><rect class='a'/>",
                     "<rect mask-image=\"image-set('other.png' 1x)\"/>",
                     "<style media='print'>rect{background:image-set('other.png')}</style>"):
            with self.subTest(body=body):
                self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg(body))

    def test_css_resets_and_prefixed_transforms_are_refused(self):
        for rule in ('display:none;all:initial', 'fill:red;ALL:unset', '-webkit-transform:translateX(10px)'):
            for body in (f'<rect style="{rule}"/>', f'<style>.a{{{rule}}}</style><rect class="a"/>'):
                with self.subTest(body=body):
                    self.refuses('SVG_STYLE', parse_svg, svg(body))

    def test_prefixed_transform_origin_uses_the_same_cascade(self):
        rect = '<rect class="a" width="4" height="2" transform="rotate(180)"'
        rule = 'transform-origin:0 0;-webkit-transform-origin:center'
        for body in (f'{rect} style="{rule}"/>', f'<style>.a{{{rule}}}</style>{rect}/>'):
            with self.subTest(body=body):
                self.assertEqual(draw(body).getbbox(), (16, 18, 20, 20))

    def test_url_whitespace_is_ascii_only(self):
        for body in ('<a href="&#160;#part"/>', '<image xlink:href="&#8195;#part"/>',
                     '<image src="&#160;"/>', '<g xml:base="&#160;"/>',
                     '<rect fill="url(&#160;#part)"/>', """<rect style="fill:url('&#160;#part')"/>""",
                     '<style>rect{mask:url( "&#160;#part" )}</style>'):
            with self.subTest(body=body):
                self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg(body))
        parse_svg(svg("""<a href=" #part "><rect fill="url( '#part' )"/></a>"""))

    def test_empty_contours_charge_the_full_row_span(self):
        path = '<path d="M0 0v1 M0 99v1"/>'
        with patch.dict(vector_svg.LIMITS, rows=150):
            self.assertIsNone(draw(path, 'width="1" height="100"').getbbox())
            self.refuses('SVG_LIMIT', draw, path * 2, 'width="1" height="100"')

    def test_report_budget_counts_escaped_shared_ids_before_output(self):
        def artwork(name):
            return svg('<style>path{mask:url(#m);filter:blur(1px)}</style>'
                       f'<g id="{name}">' + '<path d="M0 0h1"/>' * 10 + '</g>')

        with patch.dict(vector_svg.LIMITS, report_bytes=12000), tempfile.TemporaryDirectory() as folder:
            self.assertEqual(len(parse_svg(artwork('x' * 100)).unsupported), 20)
            data = artwork('画' * 100)
            source, output = Path(folder, 'in.svg'), Path(folder, 'out.png')
            source.write_bytes(data)
            self.refuses('SVG_LIMIT', vector_svg.render_file, source, output, allow_unsupported=True)
            self.assertFalse(output.exists())
            self.refuses('SVG_LIMIT', parse_svg, data)
            self.refuses('SVG_LIMIT', parse_svg, svg('<g><text id="' + '画' * 2100 + '"/></g>'))
            self.refuses('SVG_LIMIT', parse_svg, svg(f'<g {INKSCAPE} inkscape:label="' + '画' * 2100 + '"/>'))

    # ---- layers

    def test_layers_keep_their_ids_order_labels_and_visibility(self):
        document = parse_svg(CHARACTER.encode())
        self.assertEqual([(layer.id, layer.svg_id, layer.label, layer.tag, layer.visible) for layer in document.layers],
                         [('torso', 'torso', 'Torso', 'g', True), ('head', 'head', None, 'g', True),
                          ('hat', 'hat', None, 'g', False), ('layer-4', None, None, 'path', True)])
        self.assertEqual((document.width, document.height, document.view_box), (40, 40, (0, 0, 40, 40)))
        self.assertEqual(document.unsupported, ())
        self.assertEqual(document.sha256, hashlib.sha256(CHARACTER.encode()).hexdigest())
        head = document.layers[1].node
        self.assertEqual(head.matrix, (1, 0, 0, 1, 20, 12))
        self.assertIsInstance(head.children[1], Group)
        self.assertEqual(head.children[1].svg_id, 'eyes')
        self.assertIsInstance(head.children[0], Shape)

    def test_separate_layers_share_the_canvas_and_stack_to_the_composite(self):
        document = parse_svg(CHARACTER.encode())
        for options in ({}, {'dpi': 240}, {'width': 97}):
            with self.subTest(options=options):
                whole = rasterize(document, **options)
                stacked = Image.new('RGBA', whole.size)
                for name in ('torso', 'head', 'layer-4'):
                    layer = rasterize(document, name, **options)
                    self.assertEqual(layer.size, whole.size)
                    stacked.alpha_composite(layer)
                self.same(stacked, whole)
        self.assertEqual(rasterize(document, 'torso').getbbox(), (10, 20, 30, 35))
        self.assertEqual(rasterize(document, 'torso', dpi=192).getbbox(), (20, 40, 60, 70))
        self.assertEqual(rasterize(document, 'head').getbbox(), (12, 4, 28, 20))
        self.assertEqual(rasterize(document, 'head').getpixel((17, 11)), (0x10, 0x20, 0x30, 255))

    def test_hidden_layers_are_left_out_unless_named(self):
        document = parse_svg(CHARACTER.encode())
        self.assertEqual(rasterize(document).getpixel((20, 3)), (0, 0, 0, 0))
        self.assertEqual(rasterize(document, 'hat').getpixel((20, 3)), (0, 0, 255, 255))
        nested = draw('<g id="a"><rect width="9" height="9" display="none"/>'
                      '<g visibility="hidden"><rect width="5" height="5"/><rect x="9" width="5" height="5" visibility="visible"/></g></g>')
        self.assertEqual(nested.getbbox(), (9, 0, 14, 5))

    def test_named_layers_paint_in_document_order(self):
        body = '<g id="a"><rect width="9" height="9" fill="red"/></g><g id="b"><rect width="9" height="9" fill="blue"/></g>'
        image = draw(body, layer_ids=iter(['b', 'a']))
        self.assertEqual(image.getpixel((4, 4)), (0, 0, 255, 255))

    def test_display_keywords_ignore_case_at_every_level(self):
        body = ('<style>.hidden{display:NoNe}</style><rect id="a" class="hidden" width="5" height="5"/>'
                '<g id="b"><rect width="5" height="5" display="NoNe"/>'
                '<rect x="10" width="5" height="5" fill="blue"/></g>')
        document = parse_svg(svg(body))
        self.assertEqual([layer.visible for layer in document.layers], [False, True])
        self.assertEqual(rasterize(document).getbbox(), (10, 0, 15, 5))
        self.assertEqual(rasterize(document, 'a').getbbox(), (0, 0, 5, 5))
        hidden = parse_svg(svg(body, 'width="20" height="20" style="display:NoNe"'))
        self.assertEqual([layer.visible for layer in hidden.layers], [False, False])
        self.assertIsNone(rasterize(hidden).getbbox())
        self.same(rasterize(hidden, 'b'), rasterize(document, 'b'))

    def test_unresolved_display_is_refused_at_every_level(self):
        rect = '<rect width="10" height="10"/>'
        style = 'style="--state:none;display:var(--state)"'
        for data in (svg(rect, 'width="20" height="20" ' + style),
                     svg(f'<g {style}>{rect}</g>'),
                     svg(f'<g><g {style}>{rect}</g></g>'),
                     svg('<style>rect{display:var(--state, none)}</style>' + rect)):
            with self.subTest(data=data):
                self.refuses('SVG_STYLE', parse_svg, data)

    def test_root_opacity_is_reported_and_applied_after_compositing(self):
        body = '<rect id="a" width="9" height="9"/><rect id="b" width="9" height="9"/>'
        document = parse_svg(svg(body, 'width="20" height="20" style="opacity:50%"'))
        report = vector_svg.describe(document)
        self.assertEqual(report['opacity'], .5)
        self.assertEqual([layer['opacity'] for layer in report['layers']], [1, 1])
        self.assertEqual(rasterize(document).getpixel((4, 4))[3], 128)
        stacked = Image.alpha_composite(rasterize(document, 'a'), rasterize(document, 'b'))
        self.assertEqual(stacked.getpixel((4, 4))[3], 192)

    def test_layer_names_are_unique(self):
        self.refuses('SVG_LAYER_ID', parse_svg, svg('<g id="a"/><g id="a"/>'))
        document = parse_svg(svg('<path/><g id="layer-1"/><g id=""/>'))
        self.assertEqual([layer.id for layer in document.layers], ['layer-1_', 'layer-1', 'layer-3'])
        self.refuses('SVG_LAYER_ID', rasterize, document, 'missing')
        self.refuses('SVG_LAYER_ID', rasterize, document, [])

    def test_empty_artwork_is_a_transparent_canvas(self):
        self.assertIsNone(draw('<defs><rect width="9" height="9"/></defs><title>x</title>').getbbox())

    def test_skill_links_to_the_svg_workflow(self):
        root = Path(__file__).resolve().parents[1]
        guide = 'references/vector-svg.md'
        self.assertIn(f']({guide})', (root / 'SKILL.md').read_text(encoding='utf-8'))
        self.assertTrue((root / guide).is_file())

    # ---- hostile input

    def test_doctypes_and_entities_are_refused_in_every_encoding(self):
        root = f'<svg {XMLNS} width="1" height="1">%s</svg>'
        payloads = ('<!DOCTYPE svg>', '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://example.invalid/svg11.dtd">',
                    '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]>', '<!DOCTYPE svg [<!ENTITY a "aaaa">]>')
        for encoding in ('utf-8', 'utf-16'):
            header = f'<?xml version="1.0" encoding="{encoding}"?>'
            self.assertEqual(parse_svg((header + root % '').encode(encoding)).width, 1)
            for payload in payloads:
                with self.subTest(encoding=encoding, payload=payload):
                    self.refuses('SVG_DOCTYPE', parse_svg, (header + payload + root % '&x;').encode(encoding))
        self.refuses('SVG_XML', parse_svg, (root % '&x;').encode())

    def test_scripts_are_refused_wherever_they_hide(self):
        for body in ('<script>alert(1)</script>', '<defs><script/></defs>', '<SCRIPT/>',
                     '<metadata><h:script xmlns:h="http://www.w3.org/1999/xhtml"/></metadata>',
                     '<foreignObject/>', '<g><foreignObject><p/></foreignObject></g>', '<rect onclick="x()"/>',
                     '<g ONLOAD="x()"/>', '<rect onpointerenter="x()"/>', '<rect><set attributeName="href" to="#a"/></rect>',
                     '<rect><animate attributeName="xlink:href" values="#a"/></rect>',
                     '<rect><set attributeName="onclick" to="x()"/></rect>'):
            with self.subTest(body=body):
                self.refuses('SVG_SCRIPT', parse_svg, svg(body))

    def test_references_may_not_leave_the_document(self):
        for body in ('<image href="http://example.invalid/a.png"/>', '<image xlink:href="file:///etc/passwd"/>',
                     '<image xlink:href="data:image/png;base64,AAAA"/>', '<use href="other.svg#a"/>',
                     '<a href="javascript:alert(1)"><rect/></a>', '<defs><use xlink:href="//example.invalid/#a"/></defs>',
                     '<rect fill="url(http://example.invalid/#a)"/>', '<rect style="mask: URL( \'x.svg#a\' )"/>',
                     '<rect style="fill:url(/* */x.svg#a)"/>', '<style>.a{fill:url("http://example.invalid/")}</style>',
                     '<style>@import "x.css";</style>', '<h:style xmlns:h="http://www.w3.org/1999/xhtml">@import "x.css";</h:style>',
                     '<g xml:base="http://example.invalid/"/>', '<h:iframe xmlns:h="http://www.w3.org/1999/xhtml" src="x"/>'):
            with self.subTest(body=body):
                self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg(body))
        self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, b'<?xml-stylesheet href="x.css"?>' + svg(''))
        for body in (r'<rect style="fill:u\72l(x)"/>', r'<rect fill="u\72l(x)"/>', r'<style>.a{fill:\75rl(x)}</style>'):
            with self.subTest(body=body):
                self.refuses('SVG_STYLE', parse_svg, svg(body))
        self.assertEqual(len(parse_svg(svg('<a href="#b"><rect/></a><rect fill="url(#g)"/>')).layers), 2)

    def test_comment_delimiters_in_urls_are_path_characters(self):
        for target in ('"/*art*/#paint"', "'/*art*/#paint'", '/*art*/#paint'):
            rule = f'fill:url({target})'
            inline = rule.replace('"', '&quot;')
            for body in (f'<rect style="{inline}"/>', f'<style>rect{{{rule}}}</style>'):
                with self.subTest(body=body):
                    self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg(body))
        draw('<style>rect{/* " url(other) */fill:red}</style><rect style="/* x */fill:blue"/>')

    def test_errors_give_the_line_and_never_the_value(self):
        error = self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg, svg('\n<image href="file:///private/secret.png"/>'))
        self.assertIn('(line 2)', str(error))
        self.assertNotIn('secret', json.dumps(error.report))
        self.assertEqual(error.report['stage'], 'vector-svg')

    def test_malformed_documents_are_refused(self):
        for data in (b'', b'<svg', b'\x1f\x8b\x08', svg('<g>'), b'<?xml version="1.0" encoding="nope"?><svg/>'):
            with self.subTest(data=data):
                self.refuses('SVG_XML', parse_svg, data)
        for data in (b'<svg width="1" height="1"/>', b'<html xmlns="http://www.w3.org/1999/xhtml"/>'):
            with self.subTest(data=data):
                self.refuses('SVG_ROOT', parse_svg, data)
        with self.assertRaises(TypeError):
            parse_svg('<svg/>')

    def test_invalid_values_are_refused(self):
        cases = {
            'SVG_PATH': ('<path d="10 10"/>', '<path d="L1 1"/>', '<path d="M1"/>', '<path d="M0 0L1 1 2"/>',
                         '<path d="M0 0a1 1 0 2 0 1 1"/>', '<path d="M0 0zz1"/>', '<path d="M0 0 X"/>'),
            'SVG_NUMBER': ('<path d="M0 1e999"/>', '<path d="M2000000 0"/>', '<polygon points="a"/>', '<g opacity="x"/>'),
            'SVG_TRANSFORM': ('<g transform="rotate()"/>', '<g transform="spin(4)"/>', '<g transform="matrix(1 2 3)"/>',
                              '<g transform="translate(1),"/>', '<g transform="scale(1000000)scale(1000000)scale(10)"/>',
                              '<g transform-origin="left left"/>', '<g transform-origin=","/>',
                              '<g transform-origin="1 1" style="transform-box:fill-box"/>'),
            'SVG_LENGTH': ('<rect width="1em" height="1"/>', '<circle r="x"/>'),
            'SVG_GEOMETRY': ('<rect width="-1" height="1"/>', '<circle r="-1"/>', '<polygon points="1 2 3"/>'),
            'SVG_COLOR': ('<rect fill="nope"/>', '<rect fill="#12345"/>', '<rect fill="rgb(1,2)"/>', '<rect fill="var(--x)"/>'),
            'SVG_STYLE': ('<rect style="fill"/>', '<rect style="fill:red!important"/>', '<g style="transform:none"/>',
                          '<style>g rect{fill:red}</style>', '<style>.a{fill:red</style>', '<style>@media print{}</style>',
                          '<style>/* open</style>', '<rect stroke="red" stroke-linecap="odd"/>', '<rect fill-rule="odd"/>',
                          '<rect stroke="red" stroke-width="-1"/>'),
        }
        for code, bodies in cases.items():
            for body in bodies:
                with self.subTest(body=body):
                    self.refuses(code, parse_svg, svg(body))
        for attributes in ('', 'width="5"', 'viewBox="0 0 0 9"', 'viewBox="0 0 9"', 'width="0" height="5"',
                           'viewBox="0 0 9 9" preserveAspectRatio="middle"'):
            with self.subTest(attributes=attributes):
                self.refuses('SVG_CANVAS', parse_svg, svg('', attributes))

    def test_size_limits_and_work_budgets_stop_hostile_files(self):
        self.refuses('SVG_LIMIT', parse_svg, svg('<g>' * 64 + '</g>' * 64))
        self.refuses('SVG_LIMIT', parse_svg, f'<a:svg xmlns:a="{"x" * 2000}"/>'.encode())
        lines = svg('<path d="M0 0' + 'L20 20L0 0' * 20 + '" stroke="red"/>')
        fades = svg('<g opacity=".5">' * 6 + '<path/><path/>' + '</g><path/>' * 6)
        for limit, value, data in (('file_bytes', 10, svg('')), ('elements', 1, svg('<g/>')), ('segments', 9, lines),
                                   ('edges', 60, lines), ('shape_edges', 20, lines), ('crossings', 99, lines),
                                   ('painted_pixels', 500, lines), ('buffer_pixels', 2400, fades), ('pixels', 399, lines),
                                   ('pixels_per_side', 19, lines)):
            with self.subTest(limit=limit), patch.dict(vector_svg.LIMITS, {limit: value}):
                self.refuses('SVG_LIMIT', lambda: rasterize(parse_svg(data)))
        for data in (lines, fades):
            rasterize(parse_svg(data))
        # Only nested groups add up. The next group reuses the space of the last one.
        with patch.dict(vector_svg.LIMITS, buffer_pixels=800):
            draw('<g opacity=".5"><path/><path/></g>' * 5)

    def test_round_strokes_check_remaining_edges_before_sampling(self):
        body = '<line fill="none" x2="1" stroke="red" stroke-linecap="round"/>'
        document = parse_svg(svg(body))
        with patch.dict(vector_svg.LIMITS, edges=8), patch.object(math, 'cos', wraps=math.cos) as cosine:
            self.refuses('SVG_LIMIT', rasterize, document)
            cosine.assert_not_called()

    def test_excessive_round_cap_returns_json_limit(self):
        with tempfile.TemporaryDirectory(prefix='vector-svg-private-') as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            source.write_bytes(svg('<line x2="1" stroke="red" stroke-linecap="round" '
                                   'stroke-width="1000000" transform="scale(1000000) scale(1000000)"/>'))
            status, output, errors = self.run_main('render', '--file', source, '--output', target)
            self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'SVG_LIMIT'))
            self.assertNotIn('vector-svg-private-', errors)
            self.assertFalse(target.exists())

    def test_pixel_budget_counts_rounded_dimensions(self):
        document = parse_svg(svg('', 'width="4095.5" height="4096.5"'))
        self.refuses('SVG_LIMIT', vector_svg._viewport, document, None, None, None)

    def test_property_limit_precedes_sibling_conversions(self):
        siblings = '<path/>' * 20
        name_part = 'a' * 26
        target = f'url(#{name_part})'
        with patch.dict(vector_svg.LIMITS, property_characters=len(target)):
            document = parse_svg(svg(f'<g fill="{target}">{siblings}</g>'))
            self.assertEqual([item.feature for item in document.unsupported], ['gradient'] * 20)
            for name in ('fill', 'stroke', 'marker', 'marker-end'):
                with self.subTest(name=name):
                    data = svg(f'<g {name}="url(#a{name_part})">{siblings}</g>')
                    self.refuses('SVG_LIMIT', parse_svg, data)

            color = 'rgb(1,' + ' ' * 32 + '2,3)'
            for body in (f'<g style="color:{color};fill:currentColor">{siblings}</g>',
                         f'<style>path{{opacity:0.{"5" * 32}}}</style>{siblings}'):
                with self.subTest(body=body), patch.object(vector_svg, '_color', wraps=vector_svg._color) as convert:
                    self.refuses('SVG_LIMIT', parse_svg, svg(body))
                    self.assertEqual(convert.call_count, 0)

    def test_inherited_dashes_are_classified_once_per_document(self):
        zeros = '0% ' * 50
        lines = '<line x2="2"/>' * 20
        data = svg(f'<g stroke="red" stroke-dasharray="{zeros}">{lines}'
                   f'<g stroke-dasharray="{zeros}1">{lines}</g></g>')
        with patch.object(vector_svg, '_to_pixels', wraps=vector_svg._to_pixels) as convert:
            document = parse_svg(data)
            self.assertEqual(sum(call.args[0] == '0%' for call in convert.call_args_list), 100)
        self.assertEqual([item.feature for item in document.unsupported], ['dash-pattern'] * 20)

    def test_long_values_are_refused_in_linear_time(self):
        # Each of these took minutes with a pattern that can match the same text in two ways.
        size = 300_000
        self.refuses('SVG_PATH', parse_svg, svg('<path d="M0 0' + ' ' * size + '!"/>'))
        self.refuses('SVG_LENGTH', parse_svg, svg('<rect width="' + '9' * size + '!"/>'))
        self.refuses('SVG_STYLE', parse_svg, svg('<style>' + '/*' * size + '</style>'))

    def test_stylesheet_work_is_bounded_across_blocks_and_sheets(self):
        with patch.dict(vector_svg.LIMITS, css_selectors=3):
            self.assertEqual(draw('<style>g,rect{fill:red}</style><style>#a{fill:blue}</style>'
                                  '<rect id="a" width="9" height="9"/>').getpixel((2, 2)), (0, 0, 255, 255))
            self.refuses('SVG_LIMIT', parse_svg, svg('<style>g,rect{fill:red}</style><style>.a,#a{fill:blue}</style>'))
        with patch.dict(vector_svg.LIMITS, css_declarations=3):
            self.refuses('SVG_LIMIT', parse_svg, svg('<style>g{fill:blue;foo:x}rect{foo:y}</style>'
                                                  '<style>#a{foo:z}</style>'))
            self.refuses('SVG_LIMIT', parse_svg, svg('<rect style="fill:blue;foo:x;foo:y;foo:z"/>'))

    def test_geometry_stops_at_the_remaining_segment_budget(self):
        preceding = '<line x2="1"/>'
        for tag, attr, accepted, excess in (
                ('path', 'd', 'M0 0h1M1 0z', 'M0 0h1M1 0zM2 0zM3 0z'),
                ('path', 'd', 'M0 0h1v1', 'M0 0h1v1h-1'),
                ('path', 'd', 'M0 0h1v1', 'M0 0A1 1 0 0 1 2 0'),
                ('polygon', 'points', '0 0 1 0 1 1', '0 0 1 0 1 1 0 1'),
                ('polyline', 'points', '0 0 1 0 1 1', '0 0 1 0 1 1 0 1')):
            with self.subTest(tag=tag, excess=excess), patch.dict(vector_svg.LIMITS, segments=5):
                parse_svg(svg(preceding + f'<{tag} {attr}="{accepted}"/>'))
                self.refuses('SVG_LIMIT', parse_svg,
                             svg(preceding + f'<{tag} {attr}="{excess} invalid"/>'))
        with patch.dict(vector_svg.LIMITS, segments=0):
            parse_svg(svg('<path d="M0 0"/><polygon points="0 0"/><circle/>'))
            self.refuses('SVG_LIMIT', parse_svg, svg('<path d="M0 0z"/>'))

    # ---- drawing

    def test_unsupported_artwork_is_refused_or_listed(self):
        cases = {'gradient': '<linearGradient id="p"/><rect id="x" fill="url(#p)" width="9" height="9"/>',
                 'pattern': '<defs><pattern id="p"/></defs><rect id="x" stroke="url(#p)" width="9" height="9"/>',
                 'text': '<text id="x">a</text>', 'image': '<image id="x" href="#a"/>', 'use': '<use id="x" href="#a"/>',
                 'switch': '<switch id="x"><rect/></switch>', 'nested-svg': '<svg id="x"/>',
                 'clip-path': '<g id="x" clip-path="url(#c)"/>', 'mask': '<g id="x" style="mask:url(#c)"/>',
                 'filter': '<rect id="x" filter="blur(2px)"/>', 'blend-mode': '<g id="x" style="mix-blend-mode:multiply"/>',
                 'marker': '<path id="x" style="marker:url(#m)"/>', 'conditional': '<g id="x" systemLanguage="en"/>',
                 'dash-pattern': '<path id="x" stroke="red" stroke-dasharray="4 0"/>',
                 'paint-order': '<path id="x" stroke="red" paint-order="stroke"/>',
                 'vector-effect': '<path id="x" stroke="red" vector-effect="non-scaling-stroke"/>'}
        self.assertEqual({*cases, 'root-transform'}, set(vector_svg.UNSUPPORTED_FEATURES))
        for feature, body in cases.items():
            with self.subTest(feature=feature):
                document = parse_svg(svg('<g id="ok"><rect width="5" height="5"/></g>' + body))
                self.assertEqual([(item.feature, item.layer, item.svg_id) for item in document.unsupported],
                                 [(feature, 'x', 'x')])
                self.assertIn(feature, str(self.refuses('SVG_UNSUPPORTED', rasterize, document)))
                self.assertEqual(rasterize(document, 'ok').getbbox(), (0, 0, 5, 5))
                self.assertEqual(rasterize(document, allow_unsupported=True).getpixel((2, 2)), (0, 0, 0, 255))
        rooted = parse_svg(svg('<g id="ok"/>', 'width="9" height="9" transform="scale(2)"'))
        self.assertEqual([item.feature for item in omitted(rooted, 'ok')], ['root-transform'])
        # What is never drawn, or has no effect, is no obstacle.
        self.assertEqual(parse_svg(svg('<text display="none"/><rect stroke-dasharray="4"/><g><text style="display:none"/></g>'
                                       '<path stroke="red" stroke-dasharray="0 0" marker-end="none"/>'
                                       '<defs><linearGradient id="a"/><text/></defs>')).unsupported[1:], ())

    def test_percent_encoded_pattern_references_report_pattern_in_both_reports(self):
        cases = (
            ('<defs><pattern id="tiles"/></defs><rect id="box" fill="url(#%74iles)" width="9" height="9"/>', 'pattern'),
            ('<defs><pattern id="tiles"/></defs><rect id="box" stroke="url(#%74iles)" width="9" height="9"/>', 'pattern'),
            ("<defs><pattern id='tiles'/></defs><rect id='box' style=\"fill:url('#%74iles')\" width='9' height='9'/>", 'pattern'),
            ('<defs><pattern id="画"/></defs><rect id="box" fill="url(#%E7%94%BB)" width="9" height="9"/>', 'pattern'),
            ('<defs><pattern id="tiles"/></defs><rect id="box" fill="url(#%2574iles)" width="9" height="9"/>', 'gradient'),
            ('<defs><pattern id="%74iles"/></defs><rect id="box" fill="url(#%2574iles)" width="9" height="9"/>', 'pattern'),
            ('<defs><pattern id="tiles"/></defs><rect id="box" fill="url(#%FF)" width="9" height="9"/>', 'gradient'),
        )
        with tempfile.TemporaryDirectory() as folder:
            for index, (body, feature) in enumerate(cases):
                with self.subTest(body=body):
                    source = Path(folder) / f'art-{index}.svg'
                    target = Path(folder) / f'art-{index}.png'
                    source.write_bytes(svg(body))
                    expected = [dict(feature=feature, layer='box', svg_id='box', line=1)]
                    status, output, errors = self.run_main('inspect', '--file', source)
                    self.assertEqual((status, errors), (0, ''))
                    self.assertEqual(json.loads(output)['unsupported'], expected)
                    status, output, errors = self.run_main('render', '--file', source, '--output', target)
                    self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'SVG_UNSUPPORTED'))
                    self.assertIn(feature, json.loads(errors)['error']['message'])
                    self.assertFalse(target.exists())
                    status, output, errors = self.run_main('render', '--file', source, '--output', target,
                                                           '--allow-unsupported')
                    self.assertEqual((status, errors), (0, ''))
                    self.assertEqual(json.loads(output)['omitted'], expected)
        self.refuses('SVG_EXTERNAL_REFERENCE', parse_svg,
                     svg('<defs><pattern id="tiles"/></defs><rect fill="url(%23tiles)" width="9" height="9"/>'))

    def test_flowed_text_is_reported_and_refused_at_both_levels(self):
        for text in ('<flowRoot id="box"><flowRegion><rect width="8" height="8"/></flowRegion>'
                     '<flowPara>Name</flowPara></flowRoot>',
                     '<textArea id="box" width="8" height="8">Name</textArea>'):
            for layer, body in (('box', text), ('label', f'<g id="label">{text}</g>')):
                with self.subTest(body=body):
                    document = parse_svg(svg(body))
                    self.assertEqual([item.id for item in document.layers], [layer])
                    self.assertEqual([(item.feature, item.layer, item.svg_id) for item in document.unsupported],
                                     [('text', layer, 'box')])
                    self.assertEqual(omitted(document, layer), document.unsupported)
                    self.refuses('SVG_UNSUPPORTED', rasterize, document, layer)
                    self.assertIsNone(rasterize(document, layer, allow_unsupported=True).getbbox())

    def test_conditional_attributes_are_reported_even_when_empty(self):
        for attribute in ('requiredFeatures', 'requiredExtensions', 'systemLanguage'):
            with self.subTest(attribute=attribute):
                document = parse_svg(svg(f'<g id="layer"><g id="conditional" {attribute}="">'
                                         '<rect width="9" height="9"/></g></g>'))
                self.assertEqual([(entry.feature, entry.layer, entry.svg_id) for entry in document.unsupported],
                                 [('conditional', 'layer', 'conditional')])
                self.refuses('SVG_UNSUPPORTED', rasterize, document, 'layer')

    def test_markers_on_basic_shapes_refuse_strict_renders(self):
        for shape in ('<rect width="9" height="9"/>', '<circle r="5"/>', '<ellipse rx="5" ry="4"/>'):
            with self.subTest(shape=shape):
                document = parse_svg(svg('<style>.marked{marker-start:url(#m)}</style>'
                                         '<g id="layer" class="marked">' + shape + '</g>'))
                self.assertEqual([entry.feature for entry in omitted(document, 'layer')], ['marker'])
                self.refuses('SVG_UNSUPPORTED', rasterize, document, 'layer')
        document = parse_svg(svg('<rect width="9" height="9" marker="url(#m)" marker-start="none"/>'))
        self.assertEqual([entry.feature for entry in omitted(document)], ['marker'])

    def test_css_effect_aliases_are_reported_after_the_cascade(self):
        for prop, feature in (('mask-image', 'mask'), ('-webkit-mask', 'mask'), ('-webkit-mask-image', 'mask'),
                              ('-webkit-clip-path', 'clip-path'), ('-webkit-filter', 'filter')):
            with self.subTest(prop=prop):
                style = f'<style>.effect{{{prop}:url(#m)}}</style>'
                body = '<rect id="a" class="effect" width="9" height="9"/>'
                document = parse_svg(svg(style + body))
                self.assertEqual([entry.feature for entry in omitted(document, 'a')], [feature])
                self.refuses('SVG_UNSUPPORTED', rasterize, document, 'a')
                cleared = body.replace('/>', f' style="{feature}:NoNe"/>')
                self.assertEqual(parse_svg(svg(style + cleared)).unsupported, ())

    def test_basic_shapes_and_their_paths_agree(self):
        pairs = {
            '<rect x="2" y="3" width="10.5" height="9.25"/>': '<path d="M2 3h10.5v9.25H2z"/>',
            '<rect x="2" y="3" width="14" height="12" rx="4"/>':
                '<path d="M6 3h6a4 4 0 0 1 4 4v4a4 4 0 01-4 4H6a4 4 0 0 1-4-4V7a4 4 0 0 1 4-4z"/>',
            '<circle cx="10" cy="9" r="7"/>': '<path d="M3 9a7 7 0 1 0 14 0a7 7 0 1 0-14 0"/>',
            '<ellipse cx="10" cy="9" rx="7" ry="4"/>': '<path d="M3 9A7 4 0 0 0 17 9 7 4 0 0 0 3 9"/>',
            '<polygon points="1,1 15,2 8,17"/>': '<path d="M1 1 15 2 8 17Z"/>',
            '<polyline points="1 1 15 2 8 17"/>': '<path d="m1 1 14 1-7 15"/>',
            '<line x1="2" y1="2" x2="15" y2="9" stroke="red"/>': '<path d="M2 2L15 9" stroke="red"/>',
            '<path d="M1 9Q5 1 10 9T19 9"/>': '<path d="M1 9q4-8 9 0q5 8 9 0"/>',
            '<path d="M1 9C1 1 9 1 10 9S18 17 19 9"/>': '<path d="M1 9c0-8 8-8 9 0c1 8 8 8 9 0"/>',
            '<path d="M1 9S9 1 10 9"/>': '<path d="M1 9C1 9 9 1 10 9"/>',
            '<path d="M1 1.5.5 9 9 9"/>': '<path d="M1,1.5L.5,9L9,9"/>',
            '<path d="M1 1h5v5zl9 9h-5"/>': '<path d="M1 1h5v5zM1 1l9 9h-5"/>',
        }
        for shape, path in pairs.items():
            with self.subTest(shape=shape):
                first, second = draw(shape), draw(path)
                self.assertGreater(sum(first.getchannel('A').histogram()[1:]), 10)
                # An arc may be split at other places, so allow the last rounding step.
                self.assertLessEqual(max(high for _, high in ImageChops.difference(first, second).getextrema()), 1)

    def test_tiny_rotated_arc_renders_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            source.write_bytes(svg('<path d="M0 0 A1 1 45 0 1 2e-155 0"/>'))
            status, output, errors = self.run_main('render', '--file', source, '--output', target)
            self.assertEqual((status, errors), (0, ''))
            with Image.open(target) as image:
                self.assertIsNone(image.getbbox())

    def test_extreme_arc_geometry_reports_the_source_line(self):
        for radius in ('1e-310', '1e-305', '1e-300'):
            with self.subTest(radius=radius):
                error = self.refuses('SVG_NUMBER', parse_svg, svg(
                    f'\n<path d="M0 0 A{radius} 1000000 0 0 1 10 0"/>'))
                self.assertIn('(line 2)', str(error))

    def test_nearly_coincident_arc_endpoints_respect_both_flags(self):
        for distance in ('1e-18', '1e-180'):
            for sweep, y in ((0, 5), (1, 15)):
                for large in (0, 1):
                    with self.subTest(distance=distance, sweep=sweep, large=large):
                        body = f'<path transform="translate(10 {y})" d="M0 0 A5 5 0 {large} {sweep} {distance} 0"/>'
                        self.assertEqual(draw(body).getbbox(), (5, 5, 15, 15) if large else None)

    def test_arc_flags_choose_the_right_arc(self):
        for flags, box in {'01': (6, 8, 14, 10), '11': (5, 2, 15, 10), '00': (6, 10, 14, 12), '10': (5, 10, 15, 18)}.items():
            with self.subTest(flags=flags):
                self.assertEqual(draw(f'<path d="M6 10A5 5 0 {flags}14 10"/>').getbbox(), box)
        # Radii that are too small grow until the arc fits.
        self.assertEqual(draw('<path d="M6 10A1 1 0 0 1 14 10"/>').getbbox(), (6, 6, 14, 10))
        self.same(draw('<path d="M6 10A-5 -5 0 0 1 14 10"/>'), draw('<path d="M6 10A5 5 0 0 1 14 10"/>'))
        self.same(draw('<path d="M6 10A0 5 0 0 1 14 10" stroke="red"/>'),
                  draw('<path d="M6 10L14 10" stroke="red"/>'))

    def test_omitted_and_oversized_corner_radii(self):
        self.same(draw('<ellipse cx="10" cy="10" rx="4"/>'), draw('<circle cx="10" cy="10" r="4"/>'))
        self.same(draw('<rect x="2" y="2" width="12" height="8" rx="9" ry="8"/>'),
                  draw('<rect x="2" y="2" width="12" height="8" rx="6" ry="4"/>'))

    def test_coverage_matches_the_exact_area(self):
        def area(body, **options):
            return sum(draw(body, **options).getchannel('A').tobytes()) / 255

        self.assertAlmostEqual(area('<circle cx="10" cy="10" r="7.3"/>', width=400), math.pi * 146 ** 2, delta=60)
        self.assertAlmostEqual(area('<path d="M2 2 17 5 6 18z"/>'), 114, delta=.1)
        self.assertAlmostEqual(area('<circle cx="10" cy="10" r="6" fill="none" stroke="red" stroke-width="3"/>', width=200),
                               36 * math.pi * 100, delta=20)
        half = draw('<rect x="2.5" y="3" width="4" height="4" fill="#fff"/>')
        self.assertEqual([half.getpixel((x, 5))[3] for x in (1, 2, 3, 6, 7)], [0, 128, 255, 128, 0])
        self.assertEqual(draw('<rect x="2" y="3.25" width="4" height="4"/>').getpixel((3, 3))[3], 191)

    def test_fill_rules_and_holes(self):
        star = 'd="M10 1 15.5 17.5 1.5 7H18.5L4.5 17.5z"'
        ring = 'd="M2 2h16v16H2z M6 6h8v8H6z"'
        self.assertEqual(draw(f'<path {star}/>').getpixel((10, 10))[3], 255)
        self.assertEqual(draw(f'<path {star} fill-rule="evenodd"/>').getpixel((10, 10))[3], 0)
        self.assertEqual(draw(f'<path {ring}/>').getpixel((10, 10))[3], 255)
        self.assertEqual(draw(f'<path {ring} style="fill-rule:evenodd"/>').getpixel((10, 10))[3], 0)
        self.assertEqual(draw('<path d="M2 2h16v16H2z M6 6v8h8V6z"/>').getpixel((10, 10))[3], 0)

    def test_transforms_apply_right_to_left(self):
        box = '<rect width="4" height="2"/>'
        cases = {'translate(5 6)': (5, 6, 9, 8), 'translate(5)': (5, 0, 9, 2), 'scale(2)': (0, 0, 8, 4),
                 'scale(2 3)': (0, 0, 8, 6), 'translate(9 1) rotate(90)': (7, 1, 9, 5), 'rotate(90 8 8)': (14, 0, 16, 4),
                 'translate(9,3),scale(2)': (9, 3, 17, 7), 'scale(2) translate(4 1)': (8, 2, 16, 6),
                 'matrix(1 0 0 1 3 4)': (3, 4, 7, 6), 'translate(9)scale(-1 1)': (5, 0, 9, 2), 'skewX(45)': (0, 0, 6, 2),
                 'skewY(-45) translate(1 9)': (1, 4, 5, 10), 'none': (0, 0, 4, 2)}
        for transform, box_drawn in cases.items():
            with self.subTest(transform=transform):
                self.assertEqual(draw(f'<g transform="{transform}">{box}</g>').getbbox(), box_drawn)
        self.assertIsNone(draw(f'<g transform="scale(0)">{box}</g>').getbbox())
        self.assertEqual(parse_svg(svg('<g transform="rotate(-270)"/>')).layers[0].node.matrix, (0, 1, -1, 0, 0, 0))
        self.refuses('SVG_TRANSFORM', draw, '<g transform="scale(1000000)">' * 3 + box + '</g>' * 3)

    def test_transform_origin_is_applied_and_reported(self):
        for origin in ('10 10', '10px,10px', '50% 50%', 'center', 'center center', '10 10 0'):
            with self.subTest(origin=origin):
                body = f'<g id="a" transform="rotate(180)" style="transform-origin:{origin.replace(",", " ")}"><rect width="4" height="2"/></g>'
                self.assertEqual(draw(body).getbbox(), (16, 18, 20, 20))
                self.assertEqual(parse_svg(svg(body)).layers[0].node.transform_origin, (10, 10))
        for origin, point in (('top', (10, 0)), ('left', (0, 10)), ('bottom right', (20, 20)), ('center left', (0, 10))):
            with self.subTest(origin=origin):
                self.assertEqual(parse_svg(svg(f'<g transform-origin="{origin}"/>')).layers[0].node.transform_origin, point)
        self.assertIsNone(parse_svg(svg('<g/>')).layers[0].node.transform_origin)

    def test_viewbox_origin_uses_the_coordinate_system_zero(self):
        body = ('<g transform="rotate(180)" transform-origin="center">'
                '<rect x="27" y="23" width="4" height="2"/></g>')
        document = parse_svg(svg(body, 'viewBox="-5 -10 40 30"'))
        self.assertEqual(document.layers[0].node.transform_origin, (20, 15))
        self.assertEqual(rasterize(document).getbbox(), (14, 15, 18, 17))

    def test_colors_and_opacity(self):
        colors = {'#f00': (255, 0, 0, 255), '#00ff0080': (0, 255, 0, 128), '#00f8': (0, 0, 255, 136),
                  'rebeccapurple': (102, 51, 153, 255), 'RGB(1, 2,3)': (1, 2, 3, 255), 'rgb(100% 0% 20% / 50%)': (255, 0, 51, 128),
                  'rgb(50%, 10%, 90%)': (128, 26, 230, 255),
                  'rgba(9,8,7,.2)': (9, 8, 7, 51), 'hsl(120, 100%, 25%)': (0, 128, 0, 255), 'transparent': (0, 0, 0, 0),
                  'currentColor': (255, 165, 0, 255), 'none': (0, 0, 0, 0)}
        for color, pixel in colors.items():
            with self.subTest(color=color):
                self.assertEqual(draw(f'<g color="orange"><rect width="9" height="9" fill="{color}"/></g>').getpixel((4, 4)), pixel)
        self.assertEqual(draw('<rect width="9" height="9" opacity="50%" fill-opacity=".5"/>').getpixel((4, 4)), (0, 0, 0, 64))
        self.assertEqual(draw('<rect width="9" height="9"/>', 'width="9" height="9" opacity=".2"').getpixel((4, 4)), (0, 0, 0, 51))

    def test_group_opacity_fades_overlapping_parts_together(self):
        parts = '<rect width="9" height="9" fill="red"/><rect width="9" height="9" fill="blue"/>'
        self.assertEqual(draw(f'<g opacity=".5">{parts}</g>').getpixel((4, 4)), (0, 0, 255, 128))
        both = draw('<rect x="4" y="4" width="9" height="9" fill="red" stroke="blue" stroke-width="4" opacity=".5"/>')
        self.assertEqual(both.getpixel((5, 8)), (0, 0, 255, 128))

    def test_css_precedence_and_inheritance(self):
        style = '<style>*{fill:#010101} rect{fill:#020202} .b{fill:#040404}.a{fill:#030303} #x, #y {fill:#050505}</style>'
        cases = (('<rect {} fill="red"/>', 2), ('<circle {} r="9" fill="red"/>', 1), ('<rect {} class="a"/>', 3),
                 ('<rect {} class="a b"/>', 3), ('<rect {} class="b" id="y"/>', 5), ('<rect {} id="x" style="fill:#060606"/>', 6))
        for body, value in cases:
            with self.subTest(body=body):
                image = draw(style + body.format('width="9" height="9"'))
                self.assertEqual(image.getpixel((2, 2)), (value, value, value, 255))
        many = ''.join(f'.c{index}{{fill:#0{index}0000}}' for index in range(10))
        image = draw(f'<style>{many}</style><rect width="9" height="9" class="{" ".join(f"c{index}" for index in range(10))}"/>')
        self.assertEqual(image.getpixel((2, 2)), (9, 0, 0, 255))
        for body, pixel in (('<g fill="red"><rect width="9" height="9"/></g>', (255, 0, 0, 255)),
                            ('<g fill="red"><rect width="9" height="9" fill="inherit"/></g>', (255, 0, 0, 255)),
                            ('<g fill="red"><rect width="9" height="9" fill="initial"/></g>', (0, 0, 0, 255)),
                            ('<g fill="red"><rect width="9" height="9" fill=""/></g>', (255, 0, 0, 255)),
                            ('<rect width="9" height="9" style="visibility:collapse"/>', (0, 0, 0, 0)),
                            ('<style media="print">rect{fill:red}</style><rect width="9" height="9"/>', (0, 0, 0, 255))):
            with self.subTest(body=body):
                self.assertEqual(draw(body).getpixel((2, 2)), pixel)

    def test_css_selectors_require_valid_identifier_starts(self):
        rect = '<rect id="123" class="1" width="10" height="10"/>'
        for selector in ('.1', '.1, rect', 'rect, .1', '#123', '#123, rect', '1, rect',
                         '.-1, rect', '#-1, rect', '.-, rect', '#-, rect'):
            with self.subTest(selector=selector):
                self.refuses('SVG_STYLE', parse_svg, svg(f'<style>{selector}{{display:none}}</style>' + rect))
        for selector, attrs in (('.a1', 'class="a1"'), ('#id123', 'id="id123"'), ('._1', 'class="_1"'),
                                ('.-a1', 'class="-a1"'), ('.--1', 'class="--1"'), ('#--2', 'id="--2"')):
            with self.subTest(selector=selector):
                body = f'<style>{selector}{{fill:red}}</style><rect {attrs} width="9" height="9"/>'
                self.assertEqual(draw(body).getpixel((2, 2)), (255, 0, 0, 255))

    def test_repeated_classes_apply_a_matching_rule_once(self):
        class CountingRule(dict):
            applications = 0

            def items(self):
                self.applications += 1
                return super().items()

        rule = CountingRule(fill=(1, 'red'))
        attributes = {'class': 'a absent ' * 100}
        element = vector_svg._Element(vector_svg.SVG_NS, 'rect', attributes, None, 1)
        style, _ = vector_svg._style(element, vector_svg.INHERITED, {'.a': rule}, iter(()))
        self.assertEqual((style['fill'], rule.applications), ('red', 1))

    def test_empty_css_declarations_preserve_earlier_values(self):
        body = '<rect width="9" height="9" fill="blue" style="fill: "/>'
        self.assertEqual(draw(body).getpixel((2, 2)), (0, 0, 255, 255))
        for style in ('<style>rect{fill:red;fill: }</style>', '<style>rect{fill:red}rect{fill: }</style>'):
            self.assertEqual(draw(style + body).getpixel((2, 2)), (255, 0, 0, 255))
        self.assertEqual(draw(body.replace('fill: ', 'fill:red;fill: ')).getpixel((2, 2)), (255, 0, 0, 255))

    def test_stylesheet_types_and_media(self):
        rect = '<rect width="9" height="9"/>'
        for attributes, red in (('media="print, SCREEN"', 255), ('media=" all , print "', 255),
                                ('media="print"', 0), ('type="text/plain"', 0), ('type=" TEXT/CSS "', 255),
                                ('type=""', 255), ('type="text/plain" media="unknown"', 0)):
            with self.subTest(attributes=attributes):
                self.assertEqual(draw(f'<style {attributes}>rect{{fill:red}}</style>' + rect)
                                 .getpixel((2, 2)), (red, 0, 0, 255))
        for media in ('screen and (min-width:1px)', 'speech', 'screen,'):
            with self.subTest(media=media):
                self.refuses('SVG_STYLE', parse_svg, svg(f'<style media="{media}">rect{{fill:red}}</style>'))

    def test_stroke_caps_joins_and_miter_limit(self):
        def line(cap, d='M6 10H14'):
            return draw(f'<path d="{d}" stroke="red" stroke-width="4" stroke-linecap="{cap}"/>')

        self.assertEqual([line(cap).getbbox() for cap in ('butt', 'square', 'round')],
                         [(6, 8, 14, 12), (4, 8, 16, 12), (4, 8, 16, 12)])
        self.assertEqual((line('square').getpixel((4, 8))[3], line('round').getpixel((4, 8))[3] < 128), (255, True))
        # A path of no length is a dot, unless its ends are flat. A move alone draws nothing.
        self.assertEqual([line(cap, 'M10 10z').getbbox() for cap in ('butt', 'square', 'round')],
                         [None, (8, 8, 12, 12), (8, 8, 12, 12)])
        self.assertIsNone(line('round', 'M10 10').getbbox())

        def corner(join, limit=4):
            image = draw(f'<path d="M4 18V6H18" fill="none" stroke="red" stroke-width="4" stroke-linejoin="{join}" '
                         f'stroke-miterlimit="{limit}"/>')
            return image.getpixel((2, 4))[3]

        self.assertEqual((corner('miter'), corner('bevel'), corner('miter', 1.4)), (255, 0, 0))
        self.assertTrue(0 < corner('round') < 255)
        self.assertEqual(corner('miter', 1.42), 255)
        self.assertEqual((corner('miter', 0), corner('miter', .5), corner('miter', .99)), (0, 0, 0))
        self.refuses('SVG_STYLE', corner, 'miter', -3)

    def test_smooth_curves_get_no_join(self):
        # The ends of a thin ellipse turn sharply, but they are curves and not corners.
        for join in ('miter', 'bevel', 'round'):
            with self.subTest(join=join):
                image = draw(f'<ellipse cx="10" cy="10" rx="6" ry=".05" stroke="red" stroke-width="6" stroke-linejoin="{join}"/>', width=200)
                self.assertEqual(image.getbbox(), (10, 69, 190, 131))
                self.assertLess(image.getpixel((14, 80))[3], 10)

    def test_overlapping_stroke_parts_never_cancel(self):
        body = '<g transform="scale({} 1) translate({} 0)"><path d="M3 10C3-6 17-6 17 10S3 26 3 10" fill="none" stroke="#000" stroke-width="{}"/></g>'
        for flip, shift in ((1, 0), (-1, -20)):
            with self.subTest(flip=flip):
                self.assertEqual(draw(body.format(flip, shift, 16)).getchannel('A').crop((2, 4, 18, 16)).getextrema(), (255, 255))

        for corner in ('M4 18V6H18', 'M18 6H4V18'):
            with self.subTest(corner=corner):
                image = draw(f'<path d="{corner}M0 6H8" fill="none" stroke="#000" stroke-width="4"/>')
                self.assertEqual(image.getchannel('A').crop((2, 4, 8, 8)).getextrema(), (255, 255))

    def test_a_rounding_gap_at_the_end_of_a_path_is_no_corner(self):
        closed = '<path d="M4 10a6 6 0 0 1 12 0a6 6 0 0 1-12 {}z" stroke="red" stroke-width="4" stroke-miterlimit="99"/>'
        self.same(draw(closed.format('0'), width=200), draw(closed.format('.000000001'), width=200))

    def test_strokes_scale_with_their_transform(self):
        image = draw('<path transform="scale(1 4)" d="M4 3H16" stroke="red" stroke-width="2"/>')
        self.assertEqual(image.getbbox(), (4, 8, 16, 16))

    def test_canvas_size_units_and_aspect(self):
        for attributes, size in (('width="1in" height="2.54cm"', (96, 96)), ('width="72pt" height="25.4mm"', (96, 96)),
                                 ('width="1pc" height="101.6Q"', (16, 96)),
                                 ('viewBox="0 0 30 20"', (30, 20)), ('viewBox="0 0 30 20" width="60"', (60, 40)),
                                 ('viewBox="0 0 30 20" width="100%" height="100%"', (30, 20)), ('width="9.2" height="3"', (10, 3))):
            with self.subTest(attributes=attributes):
                self.assertEqual(draw('', attributes).size, size)
        document = parse_svg(svg('<rect x="10" y="10" width="20" height="10"/>', 'viewBox="10 10 20 10"'))
        for options, box in (({}, (0, 0, 20, 10)), ({'dpi': 144}, (0, 0, 30, 15)), ({'height': 30}, (0, 0, 60, 30)),
                             ({'width': 20, 'height': 20}, (0, 5, 20, 15))):
            with self.subTest(options=options):
                self.assertEqual(rasterize(document, **options).getbbox(), box)
        for aspect, box in (('xMinYMin', (0, 0, 20, 10)), ('xMaxYMax meet', (0, 10, 20, 20)), ('none', (0, 0, 20, 20)),
                            ('xMidYMid slice', (0, 0, 20, 20))):
            with self.subTest(aspect=aspect):
                fitted = draw('<rect width="20" height="10"/>', f'viewBox="0 0 20 10" preserveAspectRatio="{aspect}"', width=20, height=20)
                self.assertEqual(fitted.getbbox(), box)
        for options in ({'width': 0}, {'width': 2.5}, {'width': True}, {'dpi': 0}, {'dpi': math.nan}, {'dpi': 96, 'width': 9}):
            with self.subTest(options=options):
                self.refuses('SVG_CANVAS', rasterize, document, **options)

    def test_percentage_lengths_use_the_matching_axis_or_normalized_diagonal(self):
        canvas = 'viewBox="0 0 80 20"'
        self.assertEqual(draw('<rect x="25%" y="10%" width="50%" height="20%"/>', canvas).getbbox(), (20, 2, 60, 6))
        document = parse_svg(svg('<circle cx="50%" cy="50%" r="10%" stroke="red" stroke-width="5%"/>', canvas))
        circle = document.layers[0].node
        diagonal = math.hypot(80, 20) / math.sqrt(2)
        self.assertAlmostEqual(circle.subpaths[0].start[0], 40 + diagonal * .1)
        self.assertAlmostEqual(circle.stroke.width, diagonal * .05)

    def test_aspect_alignment_and_stretch_with_an_offset_viewbox(self):
        rectangle = '<rect x="10" y="12" width="20" height="10"/>'
        attributes = 'viewBox="10 12 20 10" preserveAspectRatio="{}"'
        for aspect, size, box in (('xMaxYMin', (30, 30), (0, 0, 30, 15)),
                                  ('xMinYMax', (60, 20), (0, 0, 40, 20)),
                                  ('xMaxYMin', (60, 20), (20, 0, 60, 20)),
                                  ('none', (30, 30), (0, 0, 30, 30))):
            with self.subTest(aspect=aspect, size=size):
                self.assertEqual(draw(rectangle, attributes.format(aspect), width=size[0], height=size[1]).getbbox(), box)

    def test_transparent_pixels_have_no_color(self):
        image = draw('<g opacity=".004"><circle cx="9" cy="9" r="7" fill="red"/><circle cx="9" cy="9" r="5" fill="red"/></g>'
                     '<circle cx="9" cy="9" r="6.5" fill="blue" opacity=".5"/>', 'width="20" height="20" opacity=".01"')
        data = image.tobytes()
        self.assertEqual({data[index:index + 3] for index in range(0, len(data), 4) if not data[index + 3]}, {bytes(3)})

    def test_the_drawing_is_the_same_on_every_run_and_platform(self):
        body = ('<g transform="rotate(17 10 10)"><path d="M2 9C2 1 18 1 18 9S10 19 6 15" fill="#c83" stroke="#123456" '
                'stroke-width="1.5" stroke-linejoin="round"/></g><circle cx="13" cy="7" r="3.3" fill="teal" opacity=".6"/>')
        image = draw(body, width=64)
        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), '40a279645198242b33235e84e7e79e720801414c23dad6b8fb305b8d90aa15f1')

    def test_parsed_shapes_expose_paint_and_geometry(self):
        shape = parse_svg(svg('<path id="p" d="M1 2L3 4C5 6 7 8 9 9z" fill="#010203" fill-opacity=".5"/>')).layers[0].node
        self.assertEqual((shape.svg_id, shape.fill, shape.stroke), ('p', Paint((1, 2, 3), .5), None))
        subpath, = shape.subpaths
        self.assertEqual((subpath.start, subpath.segments, subpath.closed),
                         ((1, 2), (((3, 4),), ((5, 6), (7, 8), (9, 9))), True))

    # ---- files and commands

    def run_main(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = vector_svg.main(list(map(str, arguments)))
        return status, output.getvalue(), errors.getvalue()

    def test_commands_inspect_and_render(self):
        with tempfile.TemporaryDirectory(prefix='vector-svg-') as folder:
            source, target = Path(folder) / 'hero.svg', Path(folder) / 'hero.png'
            source.write_bytes(CHARACTER.encode())
            status, output, _ = self.run_main('inspect', '--file', source)
            report = json.loads(output)
            self.assertEqual(status, 0)
            self.assertEqual([(layer['id'], layer['shapes']) for layer in report['layers']],
                             [('torso', 1), ('head', 3), ('hat', 1), ('layer-4', 1)])
            status, output, _ = self.run_main('render', '--file', source, '--output', target, '--layer', 'head', '--dpi', 192)
            report = json.loads(output)
            self.assertEqual((status, report['layers'], report['width'], report['height'], report['omitted']), (0, ['head'], 80, 80, []))
            self.assertEqual(report['png_sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
            with Image.open(target) as image:
                self.same(image, rasterize(load_svg(source), 'head', dpi=192))
            before = target.read_bytes()
            status, output, errors = self.run_main('render', '--file', source, '--output', target)
            self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'SVG_OUTPUT'))
            self.assertEqual(target.read_bytes(), before)

    def test_clip_transform_box_is_reported_only_for_the_affected_layer(self):
        body = ('<defs><clipPath id="frame"><rect width="3" height="3" style="transform-box:fill-box"/>'
                '</clipPath></defs><g id="art"><rect id="tile" width="10" height="10" fill="red" '
                'clip-path="url(#frame)"/></g><rect id="other" width="2" height="2" fill="blue"/>')
        expected = [dict(feature='clip-path', layer='art', svg_id='tile', line=1)]
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            source.write_bytes(svg(body))
            status, output, errors = self.run_main('inspect', '--file', source)
            self.assertEqual((status, errors), (0, ''))
            self.assertEqual(json.loads(output)['unsupported'], expected)
            self.refuses('SVG_UNSUPPORTED', vector_svg.render_file, source, target, 'art')
            self.assertFalse(target.exists())

            other = Path(folder) / 'other.png'
            status, output, errors = self.run_main('render', '--file', source, '--output', other, '--layer', 'other')
            self.assertEqual((status, errors), (0, ''))
            self.assertEqual(json.loads(output)['omitted'], [])
            with Image.open(other) as image:
                self.assertEqual(image.getbbox(), (0, 0, 2, 2))

            status, output, errors = self.run_main('render', '--file', source, '--output', target,
                                                   '--allow-unsupported')
            self.assertEqual((status, errors), (0, ''))
            self.assertEqual(json.loads(output)['omitted'], expected)
            with Image.open(target) as image:
                self.assertEqual(image.getpixel((8, 8)), (255, 0, 0, 255))

    def test_root_inline_css_sets_the_reported_canvas_and_png_size(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            source.write_bytes(svg('<rect width="20" height="20"/>',
                                   'viewBox="0 0 20 20" width="30" height="50" style="width:40px;height:20px"'))
            status, output, errors = self.run_main('inspect', '--file', source)
            self.assertEqual((status, errors), (0, ''))
            canvas = json.loads(output)['canvas']
            self.assertEqual((canvas['width'], canvas['height']), (40, 20))
            status, output, errors = self.run_main('render', '--file', source, '--output', target)
            self.assertEqual((status, errors), (0, ''))
            report = json.loads(output)
            self.assertEqual((report['width'], report['height']), (40, 20))
            with Image.open(target) as image:
                self.assertEqual((image.size, image.getbbox()), ((40, 20), (10, 0, 30, 20)))
        for style, size in (('width:auto;height:100%', (20, 20)), ('width:initial;height:2pc', (32, 32)),
                            ('width:;height:20px', (30, 20))):
            with self.subTest(style=style):
                self.assertEqual(draw('', f'viewBox="0 0 20 20" width="30" style="{style}"').size, size)
        self.refuses('SVG_LENGTH', draw, '', 'viewBox="0 0 20 20" style="width:50vw"')
        self.refuses('SVG_STYLE', draw, '<rect style="width:12px"/>')

    def test_extreme_sizes_return_json_errors(self):
        with tempfile.TemporaryDirectory(prefix='vector-svg-private-') as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            runs = [('inspect', 'viewBox="0 0 1e-300 1e6" width="1e6"', ()),
                    ('inspect', 'viewBox="0 0 1e6 1e-300" height="1e6"', ())]
            for side in ('--width', '--height'):
                for value in ('9' * 400, '9' * 5000):
                    runs.append(('render', 'viewBox="0 0 20 20"', ('--output', target, side, value)))
            for command, attributes, arguments in runs:
                with self.subTest(command=command, attributes=attributes, option=arguments[2:3]):
                    source.write_bytes(svg('', attributes))
                    status, output, errors = self.run_main(command, '--file', source, *arguments)
                    self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'SVG_CANVAS'))
                    self.assertNotIn('vector-svg-private-', errors)
                    self.assertNotIn('9999999', errors)
                    self.assertFalse(target.exists())

    def test_render_report_uses_the_same_layers_and_omissions_as_the_png(self):
        body = ('<g id="back"><rect width="9" height="9" fill="red"/></g>'
                '<g id="front"><rect width="9" height="9" fill="blue"/><text id="label"/></g>'
                '<g id="other"><image href="#picture"/></g>')
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'art.svg', Path(folder) / 'art.png'
            source.write_bytes(svg(body))
            layers = ['front', 'back']
            self.refuses('SVG_UNSUPPORTED', vector_svg.render_file, source, target, iter(layers))
            self.assertFalse(target.exists())
            status, output, errors = self.run_main('render', '--file', source, '--output', target,
                                                   '--layer', 'front', '--layer', 'back', '--allow-unsupported')
            self.assertEqual((status, errors), (0, ''))
            report = json.loads(output)
            self.assertEqual(report['layers'], ['back', 'front'])
            self.assertEqual(report['omitted'], [dict(feature='text', layer='front', svg_id='label', line=1)])
            with Image.open(target) as image:
                self.assertEqual(image.getpixel((4, 4)), (0, 0, 255, 255))
            target.unlink()
            self.assertEqual(vector_svg.render_file(source, target, iter(layers), allow_unsupported=True), report)

    def test_non_utf8_paths_are_refused_before_filesystem_access(self):
        for path in (Path('invalid-\udcff.svg'), Path('invalid-\udcff') / 'valid.svg'):
            with self.subTest(path=path):
                with patch.object(vector_svg.os.path, 'realpath', side_effect=AssertionError('accessed input path')):
                    self.refuses('SVG_FILE', load_svg, path)
                with patch.object(vector_svg.Path, 'open', side_effect=AssertionError('accessed output path')):
                    self.refuses('SVG_OUTPUT', vector_svg._write_new, path.with_suffix('.png'), b'')

    def test_os_error_details_and_short_writes_do_not_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder, 'art.png')
            for method, code, action, args in (('is_symlink', 'SVG_FILE', load_svg, (target,)),
                                               ('open', 'SVG_OUTPUT', vector_svg._write_new, (target, b'png'))):
                with self.subTest(method=method), patch.object(Path, method, side_effect=OSError(5, 'private-name')):
                    error = self.refuses(code, action, *args)
                    self.assertNotIn('private-name', json.dumps(error.report))

            class ShortWrite(io.FileIO):
                def write(self, data):
                    return super().write(data[:1])

            with patch.object(Path, 'open', lambda path, mode: ShortWrite(path, mode[0])):
                self.refuses('SVG_OUTPUT', vector_svg._write_new, target, b'png')
            self.assertFalse(target.exists())

    def test_argument_errors_return_json_without_echoing_input(self):
        for arguments in (('inspect', '--file', 'private-name', '--unknown'),
                          ('render', '--file', 'private-name', '--output', 'out.png', '--dpi', '-1e3')):
            with self.subTest(arguments=arguments):
                status, output, errors = self.run_main(*arguments)
                self.assertEqual((status, output, json.loads(errors)['ok']), (2, '', False))
                self.assertNotIn('private-name', errors)

    def test_fractional_canvas_rounding_preserves_small_remainders(self):
        self.assertEqual(draw('', 'width="4.0000001" height="5.0000001"').size, (5, 6))
        self.assertEqual(draw('', 'width="100pt" height="25.100001pt"', width=1000).size, (1000, 252))
        with patch.dict(vector_svg.LIMITS, pixels=20):
            self.refuses('SVG_LIMIT', draw, '', 'width="4.0000001" height="5"')
        exact_cases = (
            ('width="100pt" height="25.1pt"', {'width': 1000}, (1000, 251)),
            ('width="25.1pt" height="100pt"', {'height': 1000}, (251, 1000)),
            ('width="100mm" height="25.1mm"', {'width': 1000}, (1000, 251)),
            ('width="100pt" height="25.1pt"', {'dpi': 720}, (1000, 251)),
            ('viewBox="0 0 0.3 0.1"', {'width': 3}, (3, 1)),
        )
        with tempfile.TemporaryDirectory() as folder:
            for index, (attributes, options, expected) in enumerate(exact_cases):
                with self.subTest(attributes=attributes, options=options):
                    source = Path(folder) / f'size-{index}.svg'
                    target = Path(folder) / f'size-{index}.png'
                    source.write_bytes(svg('', attributes))
                    report = vector_svg.render_file(source, target, **options)
                    self.assertEqual((report['width'], report['height']), expected)
                    with Image.open(target) as image:
                        self.assertEqual(image.size, expected)

    def test_file_errors_hide_the_local_path(self):
        with tempfile.TemporaryDirectory(prefix='vector-svg-private-') as folder:
            root = Path(folder)
            (root / 'bad.svg').write_bytes(svg('<script/>'))
            (root / 'good.svg').write_bytes(svg('<rect/><text id="t"/>'))
            commands = {'SVG_FILE': (('inspect', '--file', root / 'missing.svg'), ('inspect', '--file', root),
                                     ('inspect', '--file', root / 'missing' / 'a.svg'), ('inspect', '--file', 'a\0b.svg')),
                        'SVG_SCRIPT': (('inspect', '--file', root / 'bad.svg'),),
                        'SVG_UNSUPPORTED': (('render', '--file', root / 'good.svg', '--output', root / 'a.png'),),
                        'SVG_OUTPUT': (('render', '--file', root / 'good.svg', '--output', root / 'missing' / 'a.png',
                                        '--allow-unsupported'),)}
            for code, runs in commands.items():
                for arguments in runs:
                    with self.subTest(arguments=arguments):
                        status, output, errors = self.run_main(*arguments)
                        self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', code))
                        self.assertNotIn('vector-svg-private-', errors)
            with patch.object(vector_svg.Path, 'is_symlink', return_value=True):
                self.refuses('SVG_FILE', load_svg, root / 'good.svg')

            class FullDisk(io.FileIO):
                def write(self, _):
                    raise OSError(28, 'No space left on device', 'vector-svg-private-')

            with patch.object(vector_svg.Path, 'open', lambda path, mode: FullDisk(path, mode[0])):
                error = self.refuses('SVG_OUTPUT', vector_svg.render_file, root / 'good.svg', root / 'full.png', 'layer-1')
            self.assertNotIn('vector-svg-private-', json.dumps(error.report))
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['bad.svg', 'good.svg'])

            with patch.object(vector_svg.Path, 'open', lambda path, mode: FullDisk(path, mode[0])), \
                    patch.object(Path, 'unlink', side_effect=PermissionError(13, 'Denied', str(root / 'full.png'))):
                status, output, errors = self.run_main('render', '--file', root / 'good.svg', '--layer', 'layer-1',
                                                       '--output', root / 'full.png')
            self.assertEqual((status, output, json.loads(errors)['error']['code']), (2, '', 'SVG_OUTPUT'))
            self.assertIn('partial PNG', errors)
            self.assertNotIn('vector-svg-private-', errors)
            self.assertTrue((root / 'full.png').exists())


if __name__ == '__main__':
    unittest.main()
