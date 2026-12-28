"""Offline vector review generation and pixel sampling."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib

from PIL import Image, ImageCms
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import rig_errors
from vector_rig2d_preview import generate_review
from vector_nineslice import stretch
from vector_multidpi_bake import bake_multidpi
from test_vector_multidpi_bake import fixture
from test_vector_nineslice import chunk


def launch_browser(chromium):
    from playwright.sync_api import Error
    try:
        return chromium.launch(headless=True)
    except Error as exc:
        if "Executable doesn't exist" in str(exc) and os.environ.get('HATCH_DECOMPOSITION_BROWSER_TEST') != '1':
            raise unittest.SkipTest('Chromium is unavailable') from exc
        raise


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.manifest = {'version': 1, 'rig_id': 'test', 'sheets': {}}
        for scale in (1, 2, 4):
            name = f'sheet@{scale}x.png'
            Image.new('RGBA', (5*scale, 4*scale), (20*scale, 30, 40, 255)).save(self.path / name)
            self.manifest['sheets'][str(scale)] = {'file': name, 'cell': {'x': 0, 'y': 0, 'width': 5*scale, 'height': 4*scale}}
        self.frame = self.path / 'frame.png'
        image = Image.new('RGBA', (5, 4))
        image.putdata([(x*31, y*53, x+y, 255) for y in range(4) for x in range(5)])
        image.save(self.frame)
        self.write_manifest()

    def write_manifest(self):
        (self.path / 'multidpi-manifest.json').write_text(json.dumps(self.manifest), encoding='utf8')

    def generate(self):
        return generate_review(self.path / 'multidpi-manifest.json', self.frame, (1, 1, 1, 1))

    def test_deterministic_standalone(self):
        a = self.generate()
        self.assertEqual(a, self.generate())
        self.assertIn(b'data:image/png;base64,', a)
        self.assertNotIn(b'<script src=', a)
        self.assertNotIn(b'http://', a)
        self.assertNotIn(b'https://', a)
        self.assertIn(b'<canvas', a)
        self.assertRegex(a, rb"#nine\s*\{[^}]*max-width:\s*none")
        self.assertIn(b'<div class="nine-scroll"><canvas id="nine"', a)
        self.assertRegex(a, rb"\.nine-scroll\s*\{[^}]*overflow-x:\s*auto")

    def test_accepts_baker_output(self):
        destination = self.path / 'baked'
        destination.mkdir()
        bake_multidpi(fixture(), [4, 1, 2], destination)
        html = generate_review(destination / 'multidpi-manifest.json', self.frame, (1, 1, 1, 1))
        self.assertIn(b'"size":[24,24]', html)

    def test_rejects_mismatched_sheets_and_paths(self):
        for mutate in ('dimensions', 'cell', 'path', 'missing'):
            with self.subTest(mutate=mutate):
                original = json.loads(json.dumps(self.manifest))
                if mutate == 'dimensions':
                    Image.new('RGBA', (9, 8)).save(self.path / 'sheet@2x.png')
                elif mutate == 'cell':
                    self.manifest['sheets']['2']['cell']['x'] = 1
                elif mutate == 'path':
                    self.manifest['sheets']['1']['file'] = '../frame.png'
                else:
                    del self.manifest['sheets']['4']
                self.write_manifest()
                with self.assertRaises(ValueError):
                    self.generate()
                self.manifest = original
                Image.new('RGBA', (10, 8)).save(self.path / 'sheet@2x.png')

    def test_rejects_sheet_replaced_after_path_check(self):
        sheet = self.path / 'sheet@2x.png'
        replacement = self.path / 'replacement.png'
        Image.new('RGBA', (10, 8), 'red').save(replacement)
        safe_path = rig_errors.safe_path
        sheet_checks = 0

        def replace_after_open(root, name, **kwargs):
            nonlocal sheet_checks
            target = safe_path(root, name, **kwargs)
            if name == sheet.name:
                sheet_checks += 1
                if sheet_checks == 2:
                    # Simulate the path now naming a different file after open.
                    return replacement
            return target

        with mock.patch.object(rig_errors, 'safe_path', replace_after_open):
            with self.assertRaisesRegex(ValueError, 'Payload changed while opening'):
                self.generate()
        self.assertEqual(sheet_checks, 2)

    def test_rejects_rgb_profile_on_grayscale_png(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        for mode, path in [('L', self.frame), ('LA', self.path / 'sheet@1x.png')]:
            with self.subTest(mode=mode):
                Image.new(mode, (5, 4)).save(path, icc_profile=profile)
                with self.assertRaisesRegex(ValueError, 'ICC profile must match'):
                    self.generate()
                Image.new('RGBA', (5, 4)).save(path)

    def test_margins(self):
        for margins in ((3, 1, 2, 1), (-1, 1, 1, 1), (1.5, 1, 1, 1)):
            with self.subTest(margins=margins), self.assertRaises(ValueError):
                generate_review(self.path / 'multidpi-manifest.json', self.frame, margins)

    def payload(self):
        html = self.generate().decode()
        return json.JSONDecoder().raw_decode(html.split('const data=', 1)[1])[0]

    def embedded_frame(self):
        payload = self.payload()
        return Image.frombytes('RGBA', tuple(payload['frameSize']), base64.b64decode(payload['frame']))

    def test_transparency_matches_nineslice_pngs(self):
        for depth, key in ((2, 2), (4, 15)):
            with self.subTest(depth=depth):
                header = struct.pack('>IIBBBBB', 4, 4, depth, 0, 0, 0, 0)
                row = bytes((0, key << (8 - depth))) + bytes(depth // 2 - 1)
                self.frame.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                    + chunk(b'tRNS', struct.pack('>H', key))
                    + chunk(b'IDAT', zlib.compress(row * 4)) + chunk(b'IEND', b''))
                with self.embedded_frame() as image:
                    self.assertEqual(image.getpixel((0, 0))[3], 0)
                    self.assertEqual(image.getpixel((1, 0))[3], 255)
        image = Image.new('P', (4, 4), 0)
        image.putpalette([20, 40, 60, 80, 100, 120])
        image.putpixel((0, 0), 1)
        image.save(self.frame, transparency=bytes([0, 10]))
        with self.embedded_frame() as result:
            self.assertEqual(result.getpixel((0, 0)), (80, 100, 120, 10))
            self.assertEqual(result.getpixel((1, 0)), (20, 40, 60, 0))

    def test_embedded_png_strips_text_and_converts_icc(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('LAB')).tobytes()
        # Incompatible profiles must be rejected, not silently discarded.
        Image.new('RGB', (5, 4), 'red').save(self.frame, icc_profile=profile)
        with self.assertRaises(ValueError):
            self.embedded_frame()
        profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
        count, = struct.unpack_from('>I', profile, 128)
        for index in range(count):
            name, offset, size = struct.unpack_from('>4sII', profile, 132 + 12 * index)
            if name in (b'rTRC', b'gTRC', b'bTRC'):
                profile[offset:offset + size] = (b'curv' + bytes(4) + struct.pack('>IH', 1, 256)).ljust(size, b'\0')
        profile = bytes(profile)
        info = PngInfo()
        info.add_text('icc_profile', 'description')
        Image.new('RGBA', (5, 4), (25, 50, 75, 10)).save(self.frame, icc_profile=profile, pnginfo=info)
        image = self.embedded_frame()
        expected = ImageCms.profileToProfile(Image.new('RGBA', (1, 1), (25, 50, 75, 10)),
            ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile('sRGB'), outputMode='RGBA')
        self.assertEqual(image.getpixel((0, 0)), expected.getpixel((0, 0)))
        self.assertNotEqual(image.getpixel((0, 0))[:3], (25, 50, 75))

        sheet = self.path / 'sheet@1x.png'
        sheet.write_bytes(self.frame.read_bytes())
        data = base64.b64decode(self.payload()['sheets']['1'])
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(image.getpixel((0, 0)), expected.getpixel((0, 0)))
            self.assertEqual(image.info, {})
        kinds, offset = [], 8
        while offset < len(data):
            length, kind = struct.unpack_from('>I4s', data, offset)
            kinds.append(kind)
            offset += length + 12
        self.assertEqual(kinds[0], b'IHDR')
        self.assertEqual(kinds[-1], b'IEND')
        self.assertTrue(all(kind == b'IDAT' for kind in kinds[1:-1]))
        Image.new('RGB', (5, 4), 'red').save(sheet, pnginfo=info)
        data = sheet.read_bytes()
        sheet.write_bytes(data[:-12] + chunk(b'tEXt', b'icc_profile\0description') + data[-12:])
        with Image.open(io.BytesIO(base64.b64decode(self.payload()['sheets']['1']))) as image:
            self.assertEqual(image.info, {})

    def test_unsupported_png_color_declaration_is_rejected(self):
        info = PngInfo()
        info.add(b'gAMA', struct.pack('>I', 100000))
        Image.new('RGB', (5, 4), 'red').save(self.frame, pnginfo=info)
        with self.assertRaisesRegex(ValueError, 'color declaration'):
            self.embedded_frame()

    def test_browser_resolution_and_missing_browser_policy(self):
        from playwright.sync_api import Error
        chromium = mock.Mock()
        launch_browser(chromium)
        chromium.launch.assert_called_once_with(headless=True)
        chromium.launch.side_effect = Error("Executable doesn't exist at browser path")
        with mock.patch.dict(os.environ, {'HATCH_DECOMPOSITION_BROWSER_TEST': '0'}):
            with self.assertRaises(unittest.SkipTest):
                launch_browser(chromium)
        with mock.patch.dict(os.environ, {'HATCH_DECOMPOSITION_BROWSER_TEST': '1'}):
            with self.assertRaises(Error):
                launch_browser(chromium)
        chromium.launch.side_effect = Error('missing system libraries')
        with self.assertRaises(Error):
            launch_browser(chromium)

    def test_page_uses_playwright_browser_resolution(self):
        with mock.patch('playwright.sync_api.sync_playwright') as start:
            chromium = start.return_value.__enter__.return_value.chromium
            chromium.launch.side_effect = RuntimeError('launch reached')
            with self.assertRaisesRegex(RuntimeError, 'launch reached'):
                self.test_page_in_browser()
            chromium.launch.assert_called_once_with(headless=True)

    def test_page_in_browser(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            if os.environ.get('HATCH_DECOMPOSITION_BROWSER_TEST') == '1':
                raise
            self.skipTest('Playwright is unavailable')
        page_path = self.path / 'review_vector2d.html'
        page_path.write_bytes(self.generate())
        with sync_playwright() as playwright:
            browser = launch_browser(playwright.chromium)
            page = browser.new_page()
            requests, errors = [], []
            page.on('request', lambda request: requests.append(request.url))
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(page_path.as_uri())
            page.wait_for_function("document.getElementById('nine').width === 5")
            page.locator('#overview').hover(position={'x': 2, 'y': 2})
            self.assertIn('Logical point:', page.locator('#point').inner_text())
            for scale in (1, 2, 4):
                pixel = page.locator('#loupe' + str(scale)).evaluate("c => Array.from(c.getContext('2d').getImageData(90,90,1,1).data)")
                self.assertEqual(pixel, [20*scale, 30, 40, 255])
            page.locator('#width').fill('3')
            page.locator('#height').fill('3')
            page.locator('#height').press('Tab')
            pixels = page.locator('#nine').evaluate("c => Array.from(c.getContext('2d').getImageData(0,0,c.width,c.height).data)")
            self.assertEqual(pixels, list(stretch(Image.open(self.frame), (1, 1, 1, 1), (3, 3)).tobytes()))
            page.set_viewport_size({"width": 640, "height": 480})
            page.locator("#height").fill("200")
            nine = page.locator("#nine")
            for width in (500, 1200):
                page.locator("#width").fill(str(width))
                page.locator("#width").press("Tab")
                box = nine.bounding_box()
                self.assertEqual((box["width"], box["height"]), (width, 200))
            self.assertTrue(nine.evaluate("""canvas => {
                const pane = canvas.parentElement;
                pane.scrollLeft = 100;
                return pane.scrollLeft === 100 &&
                    document.documentElement.scrollWidth <= window.innerWidth;
            }"""))
            # Capture straight RGBA before the destination canvas premultiplies it.
            frame = Image.new('RGBA', (5, 4))
            frame.putdata([(80+x, 100+y, 120, 10) for y in range(4) for x in range(5)])
            frame.putpixel((2, 1), (20, 40, 60, 0))
            frame.save(self.frame)
            page_path.write_bytes(self.generate())
            page.add_init_script("""
                const put = CanvasRenderingContext2D.prototype.putImageData;
                CanvasRenderingContext2D.prototype.putImageData = function(image, ...args) {
                    if (this.canvas.id === 'nine') window.nineBytes = Array.from(image.data);
                    return put.call(this, image, ...args);
                };
            """)
            page.reload()
            page.wait_for_function("window.nineBytes !== undefined")
            page.locator('#width').fill('8')
            page.locator('#height').fill('7')
            page.locator('#height').press('Tab')
            expected = stretch(frame, (1, 1, 1, 1), (8, 7))
            self.assertEqual(page.evaluate("window.nineBytes"), list(expected.tobytes()))
            self.assertFalse([url for url in requests if url.startswith(('http:', 'https:'))])
            self.assertEqual(errors, [])
            browser.close()

    def test_browser_sampling_matches_stretch(self):
        # The Playwright package carries Node even when it is absent from PATH.
        try:
            import playwright
            node = str(Path(playwright.__file__).parent / 'driver' / ('node.exe' if sys.platform == 'win32' else 'node'))
        except ImportError:
            node = shutil.which('node')
        if not node or not Path(node).is_file():
            self.skipTest('Node is unavailable')
        with Image.open(self.frame) as source:
            image = source.convert('RGBA')
        image.putalpha(10)
        image.save(self.frame)
        html = self.generate().decode()
        script = html.split('<script>')[1].split('</script>')[0]
        frame = json.dumps(self.payload()['frame'])
        margins = (1, 1, 1, 1)
        cases = [(size, margins) for size in ((3, 3), (8, 7), (4, 3), (5, 4), (5, 9))]
        # Expand two pixels to seven along both axes to exercise midpoint rounding.
        cases.append(((10, 9), (1, 1, 2, 1)))
        for size, margins in cases:
            with self.subTest(size=size, margins=margins):
                args = json.dumps([*image.size, margins, *size])
                js = script + f'\nconsole.log(JSON.stringify(Array.from(ninePixels(decodeFrame({frame}), ...{args}))));'
                result = subprocess.run([node, '-e', js], check=True, capture_output=True, text=True)
                self.assertEqual(json.loads(result.stdout), list(stretch(image, margins, size).tobytes()))
        js = script + '\nconsole.log(JSON.stringify([logicalPoint(0,0,100,80,5,4),logicalPoint(100,80,100,80,5,4),sheetPoint(4.9,3.9,4,20,16)]));'
        result = subprocess.run([node, '-e', js], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout), [[0, 0], [4.999999, 3.999999], [19, 15]])
