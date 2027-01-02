"""Approved decomposition to SVG integration checks using authored local fixtures."""
from pathlib import Path
import sys
import tempfile
import unittest
import math
import json
import shutil
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from character_decomposition import _image, component_signature, create_decomposition, save_manifest
from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture
from decomposition_package import export_decomposition
import vector_svg
from vector_trace_decomposition import trace_decomposition
from asset_contracts import sha
from PIL import Image, ImageDraw


class VectorTraceDecompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # The authored creature has different component offsets, overlapping
        # component bounds and disconnected marking pixels.
        fixture = make_fixture(self.root / 'art', 'creature')
        annotation = json_read(fixture.annotation)
        # Add a real binary donut crop with a transparent hole to the source
        # and annotation so this route exercises hole topology end to end.
        ring = Image.new('L', fixture.size)
        draw = ImageDraw.Draw(ring)
        draw.rectangle((119, 84, 139, 105), fill=255)
        draw.rectangle((124, 89, 134, 100), fill=0)
        with Image.open(fixture.source) as opened:
            source = opened.convert('RGBA')
        source.paste((190, 80, 120, 255), (0, 0, *fixture.size), ring)
        source.save(fixture.source)
        ring_path = fixture.root / 'truth-masks' / 'ring-mark.png'
        ring.save(ring_path)
        annotation['source_sha256'] = sha(fixture.source)
        annotation['components'].append({'id': 'ring-mark', 'name': 'Ring mark', 'category': 'detail/marking',
            'z_index': 100, 'mask': {'path': ring_path.relative_to(fixture.root).as_posix()},
            'pivot': [129, 94], 'attachments': [], 'confidence': 1,
            'notes': ['Authored binary ring used to exercise hole topology.']})
        fixture.annotation.write_text(json.dumps(annotation, indent=2) + '\n', encoding='utf-8')
        self.run = self.root / 'run'
        manifest = create_decomposition(fixture.source, self.run,
            annotations=fixture.annotation, origin=FIXTURE_ORIGIN, fixture=True)
        for component in manifest['components']:
            component['review'] = {'status': 'approved', 'author': 'Synthetic test',
                'note': 'Authored fixture geometry verifies the mechanics of tracing.',
                'signature': component_signature(component)}
        save_manifest(self.run, manifest)
        self.package = self.root / 'approved-package'
        export_decomposition(self.run, self.package, require_approved=True)

    def test_approved_crops_trace_at_source_offsets_in_draw_order(self):
        destination = self.root / 'result.svg'
        trace_decomposition(self.package, destination, epsilon_px=0.75)
        document = vector_svg.parse_svg(destination.read_bytes())
        manifest = json_read(self.package / 'decomposition.json')
        ordered = sorted(manifest['components'], key=lambda c: (c['z_index'], c['id']))
        self.assertEqual([layer.id for layer in document.layers], [c['id'] for c in ordered])
        self.assertEqual(document.view_box, (0, 0, manifest['canvas']['width'], manifest['canvas']['height']))
        self.assertFalse(document.unsupported)
        boxes = [c['bbox'] for c in ordered]
        self.assertGreater(len({(b[0], b[1]) for b in boxes}), 1)
        self.assertTrue(any(max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
                            for i, a in enumerate(boxes) for b in boxes[i + 1:]))
        marks = next(c for c in ordered if c['id'] == 'ring-mark')
        rendered = vector_svg.rasterize(document, marks['id'])
        self.assertGreater(sum(rendered.getchannel('A').histogram()[128:]), 0)
        source_mask = _image(self.package, marks['mask'])
        self.assertEqual(rendered.getchannel('A').getbbox(), source_mask.getbbox())
        self.assertEqual(rendered.getpixel((129, 94))[3], 0)
        source_edges = boundary(source_mask)
        traced_edges = []
        layer = next(layer for layer in document.layers if layer.id == marks['id'])
        for path in layer.node.subpaths:
            points = [path.start] + [segment[-1] for segment in path.segments]
            traced_edges.extend(zip(points, points[1:] + points[:1]))
        self.assertLessEqual(symmetric_contour_error(source_edges, traced_edges), 1.5)

    def test_rejects_rejected_and_stale_approval(self):
        manifest = json_read(self.run / 'decomposition.json')
        component = manifest['components'][0]
        component['review']['status'] = 'rejected'
        component['review']['signature'] = component_signature(component)
        save_manifest(self.run, manifest)
        rejected = self.root / 'rejected-package'
        export_decomposition(self.run, rejected)
        with self.assertRaisesRegex(ValueError, 'approved'):
            trace_decomposition(rejected, self.root / 'rejected.svg')

        stale = self.root / 'stale-package'
        shutil.copytree(self.package, stale)
        manifest_path = stale / 'decomposition.json'
        stale_manifest = json_read(manifest_path)
        stale_manifest['components'][0]['bbox'][0] += 1
        manifest_path.write_text(json.dumps(stale_manifest), encoding='utf-8')
        with self.assertRaises(ValueError):
            trace_decomposition(stale, self.root / 'stale.svg')

    def test_output_is_reparsed_and_destination_is_not_overwritten(self):
        output = self.root / 'once.svg'
        trace_decomposition(self.package, output)
        vector_svg.parse_svg(output.read_bytes())
        with self.assertRaises(ValueError):
            trace_decomposition(self.package, output)

    def test_aggregate_full_canvas_masks_are_bounded_before_allocation(self):
        with patch('vector_trace_decomposition.MAX_MASK_PIXELS', 1):
            with self.assertRaisesRegex(ValueError, 'aggregate mask memory'):
                trace_decomposition(self.package, self.root / 'too-large.svg')


def json_read(path):
    import json
    return json.loads(Path(path).read_text(encoding='utf-8'))


def boundary(image):
    width, height = image.size
    pixels = image.load()
    edges = []
    for y in range(height):
        for x in range(width):
            if pixels[x, y] < 128:
                continue
            for dx, dy, a, b in ((0, -1, (x, y), (x + 1, y)),
                (1, 0, (x + 1, y), (x + 1, y + 1)), (0, 1, (x + 1, y + 1), (x, y + 1)),
                (-1, 0, (x, y + 1), (x, y))):
                if not (0 <= x + dx < width and 0 <= y + dy < height) or pixels[x + dx, y + dy] < 128:
                    edges.append((a, b))
    return edges


def symmetric_contour_error(source, traced):
    def distance(point, edge):
        a, b = edge
        dx, dy = b[0] - a[0], b[1] - a[1]
        scale = max(0, min(1, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) /
                           (dx * dx + dy * dy))) if dx or dy else 0
        return math.dist(point, (a[0] + scale * dx, a[1] + scale * dy))
    def samples(edges):
        for a, b in edges:
            count = max(1, math.ceil(math.dist(a, b) * 4))
            for index in range(count + 1):
                yield (a[0] + (b[0] - a[0]) * index / count,
                       a[1] + (b[1] - a[1]) * index / count)
    return max(max(min(distance(p, target) for target in b) for p in samples(a))
               for a, b in ((source, traced), (traced, source)))


if __name__ == '__main__':
    unittest.main()
